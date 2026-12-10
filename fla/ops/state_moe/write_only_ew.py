# Copyright (c) 2026, State MoE GDN Round 2 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-overhead Decoupled Erase-Write (State-MoE-EW) compact WY/UT forward kernels.

Implements the exact GDN2-inspired decoupled matrix recurrence on a compact
write-only expert stream:

    S_t = (I - beta_erase_t * k_t k_t^T) * exp(g_t) * S_{t-1} + k_t * v_write_t^T

where ``v_write_t = omega_write_t * v_t`` is already pre-gated per value channel
(so key-axis erasure ``beta_erase_t in (0, 2)`` and value-channel write gating
``omega_write_t in (0, 2)^V`` are completely decoupled with ZERO division by
``beta_erase_t``, supporting pure targeted erasure ``omega_write -> 0`` AND pure
additive accumulation ``beta_erase -> 0`` stably).

Algebraic WY/UT identity (exact):
    Let ``A = (I + L)^{-1}`` where ``L_{ij} = beta_erase_i * exp(g_i - g_j) * (k_i^T k_j)``
    for ``j < i``. Then:
        w = A @ (beta_erase * exp(g) * k)
        u = A @ v_write     (NO multiplication by beta_erase!)
        u_new = u - w @ h_0
    leaves ``S_t = exp(g_t) h_0 + sum_{j<=t} exp(g_t - g_j) k_j u_new_j^T``
    100% invariant, so chunk_gated_delta_rule_fwd_h, exact_dual_chunk,
    sparse_readout_tc, and chunk_bwd_dhu_write_only require ZERO changes.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:  # pragma: no cover
    triton = None
    tl = None

from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.ops.gated_delta_rule.chunk_fwd_intra import (
    SOLVE_TRIL_DOT_PRECISION,
    chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk,
)
from fla.ops.utils import prepare_chunk_indices, solve_tril
from fla.ops.utils.op import exp2, unflatten_program_id


if triton is not None:

    @triton.jit(do_not_specialize=["B", "T"])
    def _chunk_ew_fwd_kernel_inter_solve(
        k,
        v_pre,
        g,
        beta,
        A,
        Ai,
        w,
        u,
        cu_seqlens,
        chunk_indices,
        B,
        T,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        USE_G: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        """Merge bottom-left (BT/2)x(BT/2) block of (I+A)^{-1} and compute w and pre-gated u = A @ v_pre."""
        i_bh, i_t = unflatten_program_id(B * HV)
        i_b, i_hv = i_bh // HV, i_bh % HV
        i_h = i_hv // (HV // H)

        if IS_VARLEN:
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
            i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = eos - bos
        else:
            bos = i_b * T

        BC: tl.constexpr = BT // 2
        i_tc0 = i_t * BT
        if i_tc0 >= T:
            return
        i_tc2 = i_tc0 + BC

        k += (bos * H + i_h) * K
        v_pre += (bos * HV + i_hv) * V
        beta += bos * HV + i_hv
        A += (bos * HV + i_hv) * BT
        Ai += (bos * HV + i_hv) * BC
        w += (bos * HV + i_hv) * K
        u += (bos * HV + i_hv) * V
        if USE_G:
            g += bos * HV + i_hv

        o_i = tl.arange(0, BC)
        o_c01 = i_tc0 + o_i
        o_c23 = i_tc2 + o_i
        m_tc01 = o_c01 < T
        m_tc23 = o_c23 < T

        b_b01 = tl.load(beta + o_c01 * HV, mask=m_tc01, other=0.0)
        p_Ai01 = Ai + o_c01[:, None] * (HV * BC) + o_i[None, :]
        b_Ai01 = tl.load(p_Ai01, mask=m_tc01[:, None], other=0.0)
        if USE_G:
            b_g01 = tl.load(g + o_c01 * HV, mask=m_tc01, other=0.0)

        if i_tc2 >= T:
            b_A01 = b_Ai01.to(k.dtype.element_ty)
            if USE_G:
                b_g01_exp = exp2(b_g01)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_ck01 = m_tc01[:, None] & (o_k[None, :] < K)
                p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
                p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
                b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
                b_kb01 = b_k01 * b_b01[:, None]
                if USE_G:
                    b_kb01 *= b_g01_exp[:, None]
                b_w01 = tl.dot(b_A01, b_kb01.to(b_k01.dtype))
                tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_cv01 = m_tc01[:, None] & (o_v[None, :] < V)
                p_v01 = v_pre + o_c01[:, None] * (HV * V) + o_v[None, :]
                p_u01 = u + o_c01[:, None] * (HV * V) + o_v[None, :]
                b_v01 = tl.load(p_v01, mask=m_cv01, other=0.0)
                b_u01 = tl.dot(b_A01, b_v01, allow_tf32=False)
                tl.store(p_u01, b_u01.to(p_u01.dtype.element_ty), mask=m_cv01)
            return

        b_b23 = tl.load(beta + o_c23 * HV, mask=m_tc23, other=0.0)
        if USE_G:
            b_g23 = tl.load(g + o_c23 * HV, mask=m_tc23, other=0.0)

        if K <= BK:
            o_k = tl.arange(0, BK)
            m_k = o_k < K
            m_ck01 = m_tc01[:, None] & m_k[None, :]
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
            p_k23 = k + o_c23[:, None] * (H * K) + o_k[None, :]
            b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
            b_k23 = tl.load(p_k23, mask=m_ck23, other=0.0)
            b_A20 = tl.dot(b_k23, tl.trans(b_k01))
        else:
            b_A20 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_ck01 = m_tc01[:, None] & m_k[None, :]
                m_ck23 = m_tc23[:, None] & m_k[None, :]
                p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
                p_k23 = k + o_c23[:, None] * (H * K) + o_k[None, :]
                b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
                b_k23 = tl.load(p_k23, mask=m_ck23, other=0.0)
                b_A20 = tl.dot(b_k23, tl.trans(b_k01), b_A20)

        if USE_G:
            b_A20 *= tl.where(
                m_tc23[:, None] & m_tc01[None, :],
                exp2(b_g23.to(tl.float32)[:, None] - b_g01.to(tl.float32)[None, :]),
                0.0,
            )
        else:
            b_A20 = tl.where(m_tc23[:, None] & m_tc01[None, :], b_A20, 0.0)
        b_A20 = b_A20 * b_b23.to(tl.float32)[:, None]

        p_Ai23 = Ai + o_c23[:, None] * (HV * BC) + o_i[None, :]
        b_Ai23 = tl.load(p_Ai23, mask=m_tc23[:, None], other=0.0)
        b_A20 = tl.dot(b_Ai23, b_A20, input_precision=SOLVE_TRIL_DOT_PRECISION)
        b_Ai20 = -tl.dot(b_A20, b_Ai01, input_precision=SOLVE_TRIL_DOT_PRECISION)
        p_A20 = A + o_c23[:, None] * (HV * BT) + o_i[None, :]
        tl.store(p_A20, b_Ai20.to(p_A20.dtype.element_ty), mask=m_tc23[:, None])

        b_A01 = b_Ai01.to(k.dtype.element_ty)
        b_A23 = b_Ai23.to(k.dtype.element_ty)
        b_A20 = b_Ai20.to(k.dtype.element_ty)
        if USE_G:
            b_g01_exp = exp2(b_g01)
            b_g23_exp = exp2(b_g23)

        if K <= BK:
            p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
            p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
            b_kb01 = b_k01 * b_b01[:, None]
            b_kb23 = b_k23 * b_b23[:, None]
            if USE_G:
                b_kb01 *= b_g01_exp[:, None]
                b_kb23 *= b_g23_exp[:, None]
            b_w01 = tl.dot(b_A01, b_kb01.to(b_k01.dtype))
            b_w23 = tl.dot(b_A23, b_kb23.to(b_k23.dtype), tl.dot(b_A20, b_kb01.to(b_k01.dtype)))
            tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
            tl.store(p_w23, b_w23.to(p_w23.dtype.element_ty), mask=m_ck23)
        else:
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_ck01 = m_tc01[:, None] & m_k[None, :]
                m_ck23 = m_tc23[:, None] & m_k[None, :]
                p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
                p_k23 = k + o_c23[:, None] * (H * K) + o_k[None, :]
                p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
                p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
                b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
                b_k23 = tl.load(p_k23, mask=m_ck23, other=0.0)
                b_kb01 = b_k01 * b_b01[:, None]
                b_kb23 = b_k23 * b_b23[:, None]
                if USE_G:
                    b_kb01 *= b_g01_exp[:, None]
                    b_kb23 *= b_g23_exp[:, None]
                b_w01 = tl.dot(b_A01, b_kb01.to(b_k01.dtype))
                b_w23 = tl.dot(b_A23, b_kb23.to(b_k23.dtype), tl.dot(b_A20, b_kb01.to(b_k01.dtype)))
                tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
                tl.store(p_w23, b_w23.to(p_w23.dtype.element_ty), mask=m_ck23)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_cv01 = m_tc01[:, None] & m_v[None, :]
            m_cv23 = m_tc23[:, None] & m_v[None, :]
            p_v01 = v_pre + o_c01[:, None] * (HV * V) + o_v[None, :]
            p_v23 = v_pre + o_c23[:, None] * (HV * V) + o_v[None, :]
            p_u01 = u + o_c01[:, None] * (HV * V) + o_v[None, :]
            p_u23 = u + o_c23[:, None] * (HV * V) + o_v[None, :]
            b_v01 = tl.load(p_v01, mask=m_cv01, other=0.0)
            b_v23 = tl.load(p_v23, mask=m_cv23, other=0.0)
            b_u01 = tl.dot(b_A01, b_v01, allow_tf32=False)
            b_u23 = tl.dot(b_A23, b_v23, tl.dot(b_A20, b_v01, allow_tf32=False), allow_tf32=False)
            tl.store(p_u01, b_u01.to(p_u01.dtype.element_ty), mask=m_cv01)
            tl.store(p_u23, b_u23.to(p_u23.dtype.element_ty), mask=m_cv23)

    @triton.jit(do_not_specialize=["T"])
    def _chunk_ew_fwd_kernel_wy(
        k,
        v_pre,
        beta,
        w,
        u,
        A,
        g,
        cu_seqlens,
        chunk_indices,
        T,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        USE_G: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        i_b, i_h = i_bh // HV, i_bh % HV
        if IS_VARLEN:
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
            i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = eos - bos
        else:
            bos = i_b * T
        o_t = i_t * BT + tl.arange(0, BT)
        o_A = tl.arange(0, BT)
        m_t = o_t < T
        m_A = m_t[:, None] & (o_A[None, :] < BT)
        p_b = beta + bos * HV + i_h + o_t * HV
        b_b = tl.load(p_b, mask=m_t, other=0.0)
        p_A = A + (bos * HV + i_h) * BT + o_t[:, None] * (HV * BT) + o_A[None, :]
        b_A = tl.load(p_A, mask=m_A, other=0.0)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = m_t[:, None] & (o_v[None, :] < V)
            p_v = v_pre + (bos * HV + i_h) * V + o_t[:, None] * (HV * V) + o_v[None, :]
            p_u = u + (bos * HV + i_h) * V + o_t[:, None] * (HV * V) + o_v[None, :]
            b_v = tl.load(p_v, mask=m_v, other=0.0)
            b_u = tl.dot(b_A, b_v, allow_tf32=False)
            tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)

        if USE_G:
            p_g = g + (bos * HV + i_h) + o_t * HV
            b_g = exp2(tl.load(p_g, mask=m_t, other=0.0))

        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = m_t[:, None] & (o_k[None, :] < K)
            p_k = k + (bos * H + i_h // (HV // H)) * K + o_t[:, None] * (H * K) + o_k[None, :]
            p_w = w + (bos * HV + i_h) * K + o_t[:, None] * (HV * K) + o_k[None, :]
            b_k = tl.load(p_k, mask=m_k, other=0.0)
            b_kb = b_k * b_b[:, None]
            if USE_G:
                b_kb *= b_g[:, None]
            b_w = tl.dot(b_A, b_kb.to(b_k.dtype))
            tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_k)


def chunk_ew_fwd_intra(
    k: torch.Tensor,
    v_pre: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decoupled Erase-Write intra-chunk WY/UT solve: w uses beta_erase, u = A @ v_pre."""
    if chunk_size not in (16, 32, 64):
        raise ValueError(f"chunk_size must be 16, 32, or 64, got {chunk_size}.")
    B, T, H, K, HV, V = *k.shape, v_pre.shape[2], v_pre.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)

    if BT in (32, 64):
        BC = 16
        NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
        NC = BT // (2 * BC)
        A = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
        Ai = torch.empty(B, T, HV, 2 * BC, device=k.device, dtype=torch.float32) if BT > 2 * BC else None
        chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk[(B * HV * NC * NT,)](
            k=k,
            g=g,
            beta=beta,
            A=A,
            Ai=Ai,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            B=B,
            T=T,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
            BC=BC,
            USE_GRAPH=False,
        )
        if BT > 2 * BC:
            w = k.new_empty(B, T, HV, K)
            u = torch.empty_like(v_pre)
            bk = min(64, max(32, triton.next_power_of_2(K)))
            bv = min(128, max(64, triton.next_power_of_2(V)))
            _chunk_ew_fwd_kernel_inter_solve[(B * HV * NT,)](
                k=k,
                v_pre=v_pre,
                g=g,
                beta=beta,
                A=A,
                Ai=Ai,
                w=w,
                u=u,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                B=B,
                T=T,
                H=H,
                HV=HV,
                K=K,
                V=V,
                BT=BT,
                BK=bk,
                BV=bv,
                USE_G=g is not None,
                IS_VARLEN=cu_seqlens is not None,
                num_warps=4,
                num_stages=2 if k.dtype != torch.float32 else 1,
            )
            return w, u, A
    else:
        A = chunk_scaled_dot_kkt_fwd(
            k=k,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=BT,
            output_dtype=torch.float32,
            use_graph=False,
        )
        A = solve_tril(
            A=A,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=k.dtype,
            use_graph=False,
        )

    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    w = k.new_empty(B, T, HV, K)
    u = torch.empty_like(v_pre)
    _chunk_ew_fwd_kernel_wy[(NT, B * HV)](
        k=k,
        v_pre=v_pre,
        beta=beta,
        w=w,
        u=u,
        A=A,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        BK=64,
        BV=64,
        USE_G=g is not None,
        IS_VARLEN=cu_seqlens is not None,
        num_warps=4,
        num_stages=2,
    )
    return w, u, A


if triton is not None:

    @triton.jit
    def _fused_ew_pregate_fwd_kernel(
        v_ptr,
        w_logits_ptr,
        wg_ptr,
        out_ptr,
        wg_scale,
        D_TOT: tl.constexpr,
        BD: tl.constexpr,
    ):
        """Fused single-pass v_pre = v * sigmoid(w_logits) * (wg_scale * write_gate)."""
        tok = tl.program_id(0).to(tl.int64)
        wg = tl.load(wg_ptr + tok).to(tl.float32) * wg_scale
        base = tok * D_TOT
        for d0 in range(0, D_TOT, BD):
            off = d0 + tl.arange(0, BD)
            m = off < D_TOT
            v = tl.load(v_ptr + base + off, mask=m, other=0.0).to(tl.float32)
            wl = tl.load(w_logits_ptr + base + off, mask=m, other=0.0).to(tl.float32)
            sig = tl.sigmoid(wl)
            out = v * (sig * wg)
            tl.store(out_ptr + base + off, out.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _fused_ew_pregate_bwd_kernel(
        dout_ptr,
        v_ptr,
        w_logits_ptr,
        wg_ptr,
        dv_ptr,
        dwl_ptr,
        dwg_ptr,
        wg_scale,
        D_TOT: tl.constexpr,
        BD: tl.constexpr,
    ):
        """Fused single-pass backward for v_pre = v * sigmoid(w_logits) * (wg_scale * write_gate)."""
        tok = tl.program_id(0).to(tl.int64)
        wg_raw = tl.load(wg_ptr + tok).to(tl.float32)
        wg = wg_raw * wg_scale
        base = tok * D_TOT
        dwg_acc = tl.zeros((), dtype=tl.float32)
        for d0 in range(0, D_TOT, BD):
            off = d0 + tl.arange(0, BD)
            m = off < D_TOT
            dout = tl.load(dout_ptr + base + off, mask=m, other=0.0).to(tl.float32)
            v = tl.load(v_ptr + base + off, mask=m, other=0.0).to(tl.float32)
            wl = tl.load(w_logits_ptr + base + off, mask=m, other=0.0).to(tl.float32)
            sig = tl.sigmoid(wl)
            dv = dout * (sig * wg)
            dv_sig = dout * v * sig
            dwl = dv_sig * (wg * (1.0 - sig))
            dwg_acc += tl.sum(tl.where(m, dv_sig, 0.0), axis=0)
            tl.store(dv_ptr + base + off, dv.to(dv_ptr.dtype.element_ty), mask=m)
            tl.store(dwl_ptr + base + off, dwl.to(dwl_ptr.dtype.element_ty), mask=m)
        tl.store(dwg_ptr + tok, (dwg_acc * wg_scale).to(dwg_ptr.dtype.element_ty))


class _FusedEWPregateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v_r: torch.Tensor, w_logits: torch.Tensor, write_gate: torch.Tensor, wg_scale: float):
        B, T, H, V = v_r.shape
        v_c = v_r.contiguous()
        wl_c = w_logits.contiguous()
        wg_c = write_gate.contiguous()
        out = torch.empty_like(v_c)
        d_tot = H * V
        bd = min(1024, max(64, triton.next_power_of_2(d_tot)))
        _fused_ew_pregate_fwd_kernel[(B * T,)](
            v_c, wl_c, wg_c, out, float(wg_scale), D_TOT=d_tot, BD=bd, num_warps=4
        )
        ctx.save_for_backward(v_c, wl_c, wg_c)
        ctx.wg_scale = float(wg_scale)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        v_c, wl_c, wg_c = ctx.saved_tensors
        B, T, H, V = v_c.shape
        do_c = grad_out.contiguous()
        dv = torch.empty_like(v_c)
        dwl = torch.empty_like(wl_c)
        dwg = torch.empty_like(wg_c)
        d_tot = H * V
        bd = min(1024, max(64, triton.next_power_of_2(d_tot)))
        _fused_ew_pregate_bwd_kernel[(B * T,)](
            do_c, v_c, wl_c, wg_c, dv, dwl, dwg, ctx.wg_scale, D_TOT=d_tot, BD=bd, num_warps=4
        )
        return dv, dwl, dwg, None


def fused_ew_pregate(
    v_r: torch.Tensor,
    w_logits: torch.Tensor,
    write_gate: torch.Tensor,
    *,
    half_scale: bool = False,
) -> torch.Tensor:
    """Zero-intermediate-HBM fused per-channel value write gate: v_pre = v_r * sigmoid(w_logits) * (s * write_gate)."""
    wg_scale = 0.5 if half_scale else 1.0
    if triton is not None and v_r.is_cuda:
        return _FusedEWPregateFn.apply(v_r, w_logits, write_gate, wg_scale)
    w_s = (0.5 * write_gate.float()) if half_scale else write_gate.float()
    return (v_r.float() * (torch.sigmoid(w_logits.float()) * w_s[:, :, None, None])).to(v_r.dtype)


__all__ = ["chunk_ew_fwd_intra", "fused_ew_pregate"]
