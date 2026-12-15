# Copyright (c) 2026, State MoE Round 3 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Production Write-Only Compact Key-Channel Decay (gk) Transition for KDA-EW and GDN2.

Unifies compact write-only expert-stream transitions under key-channel log-decay
``g in R^{K}`` for both Round 3 families:
  - ``mode="kda_ew"``: Key-channel decay ``g [B,T,H,K]``, head-wise erase
    ``b [B,T,H]``, head-wise independent write ``w [B,T,H]`` (zero-broadcast WY).
  - ``mode="gdn2"``: Key-channel decay ``g [B,T,H,K]``, key-channel erase
    ``b [B,T,H,K]``, value-channel independent write ``w [B,T,H,V]`` (reusing
    FLA native ``fla.ops.gdn2`` WY/intra kernels).

Both families share:
  1. Single-pass compact gather / scatter along expert write streams.
  2. Exact base-2 local cumsum ``gk = chunk_local_cumsum(g, scale=RCP_LN2)``.
  3. FLA native ``chunk_gated_delta_rule_fwd_h(..., gk=gk)`` inter-chunk scan.
  4. Write-only ``chunk_bwd_dhu_gk_write_only`` folding sparse-readout and
     projected-index cotangents directly in registers without Q or dO loads.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:  # pragma: no cover
    triton = None
    tl = None

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2
from fla.utils import IS_TF32_SUPPORTED

DOT_PREC = tl.constexpr("tf32" if IS_TF32_SUPPORTED else "ieee") if tl is not None else None


if triton is not None:

    @triton.jit
    def _gather_compact_gk_kernel(
        k_ptr,
        v_ptr,
        g_ptr,
        b_ptr,
        w_ptr,
        sorted_ids_ptr,
        out_k_ptr,
        out_v_ptr,
        out_g_ptr,
        out_b_ptr,
        out_w_ptr,
        num_events,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        B_IS_VEC_K: tl.constexpr,
        W_IS_VEC_V: tl.constexpr,
    ):
        ev = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if ev >= num_events:
            return
        tid = tl.load(sorted_ids_ptr + ev).to(tl.int64)
        k_off = tl.arange(0, BK)
        v_off = tl.arange(0, BV)
        mk = k_off < K
        mv = v_off < V

        src_k = (tid * H + h) * K + k_off
        dst_k = (ev * H + h) * K + k_off
        tl.store(out_k_ptr + dst_k, tl.load(k_ptr + src_k, mask=mk, other=0.0), mask=mk)
        tl.store(out_g_ptr + dst_k, tl.load(g_ptr + src_k, mask=mk, other=0.0).to(tl.float32), mask=mk)

        src_v = (tid * H + h) * V + v_off
        dst_v = (ev * H + h) * V + v_off
        tl.store(out_v_ptr + dst_v, tl.load(v_ptr + src_v, mask=mv, other=0.0), mask=mv)

        if B_IS_VEC_K:
            tl.store(out_b_ptr + dst_k, tl.load(b_ptr + src_k, mask=mk, other=0.0), mask=mk)
        else:
            tl.store(out_b_ptr + ev * H + h, tl.load(b_ptr + tid * H + h).to(tl.float32))

        if W_IS_VEC_V:
            tl.store(out_w_ptr + dst_v, tl.load(w_ptr + src_v, mask=mv, other=0.0), mask=mv)
        else:
            tl.store(out_w_ptr + ev * H + h, tl.load(w_ptr + tid * H + h).to(tl.float32))

    @triton.jit
    def _unpack_compact_gk_kernel(
        dk_ptr,
        dv_ptr,
        dg_ptr,
        db_ptr,
        dw_ptr,
        sorted_ids_ptr,
        out_dk_ptr,
        out_dv_ptr,
        out_dg_ptr,
        out_db_ptr,
        out_dw_ptr,
        num_events,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        B_IS_VEC_K: tl.constexpr,
        W_IS_VEC_V: tl.constexpr,
    ):
        ev = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        if ev >= num_events:
            return
        tid = tl.load(sorted_ids_ptr + ev).to(tl.int64)
        k_off = tl.arange(0, BK)
        v_off = tl.arange(0, BV)
        mk = k_off < K
        mv = v_off < V

        src_k = (ev * H + h) * K + k_off
        dst_k = (tid * H + h) * K + k_off
        tl.store(out_dk_ptr + dst_k, tl.load(dk_ptr + src_k, mask=mk, other=0.0).to(out_dk_ptr.dtype.element_ty), mask=mk)
        tl.store(out_dg_ptr + dst_k, tl.load(dg_ptr + src_k, mask=mk, other=0.0).to(out_dg_ptr.dtype.element_ty), mask=mk)

        src_v = (ev * H + h) * V + v_off
        dst_v = (tid * H + h) * V + v_off
        tl.store(out_dv_ptr + dst_v, tl.load(dv_ptr + src_v, mask=mv, other=0.0).to(out_dv_ptr.dtype.element_ty), mask=mv)

        if B_IS_VEC_K:
            tl.store(out_db_ptr + dst_k, tl.load(db_ptr + src_k, mask=mk, other=0.0).to(out_db_ptr.dtype.element_ty), mask=mk)
        else:
            tl.store(out_db_ptr + tid * H + h, tl.load(db_ptr + ev * H + h).to(out_db_ptr.dtype.element_ty))

        if W_IS_VEC_V:
            tl.store(out_dw_ptr + dst_v, tl.load(dw_ptr + src_v, mask=mv, other=0.0).to(out_dw_ptr.dtype.element_ty), mask=mv)
        else:
            tl.store(out_dw_ptr + tid * H + h, tl.load(dw_ptr + ev * H + h).to(out_dw_ptr.dtype.element_ty))

    @triton.jit
    def _wo_gk_fwd_diag_solve_kernel(
        k,
        g,
        b,
        Akkd,
        cu_seqlens,
        chunk_indices,
        H: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
        BK: tl.constexpr,
        B_IS_VEC_K: tl.constexpr,
    ):
        """Write-only kk-only diagonal sub-chunk Akk + in-register triangular inverse (zero Q/Aqk)."""
        i_tg = tl.program_id(0).to(tl.int64)
        i_i = tl.program_id(1).to(tl.int64)
        i_h = tl.program_id(2).to(tl.int64)

        i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos

        i_ti = i_t * BT + i_i * BC
        if i_ti >= T:
            return

        o_i = tl.arange(0, BC)
        o_c = i_ti + o_i
        m_c = o_c < T
        valid_len = min(BC, T - i_ti)

        k += (bos * H + i_h) * K
        g += (bos * H + i_h) * K
        if B_IS_VEC_K:
            b += (bos * H + i_h) * K
        else:
            b += bos * H + i_h
        Akkd += (bos * H + i_h) * BC

        if not B_IS_VEC_K:
            b_bh = tl.load(b + o_c * H, mask=m_c, other=0.0).to(tl.float32)

        b_Akk = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_kc = m_c[:, None] & m_k[None, :]
            b_k = tl.load(k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
            b_g = tl.load(g + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
            if B_IS_VEC_K:
                b_b = tl.load(b + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
                b_bk = b_b * b_k
            else:
                b_bk = b_bh[:, None] * b_k

            for j in range(0, valid_len):
                kj = tl.load(k + (i_ti + j) * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
                gj = tl.load(g + (i_ti + j) * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
                dec = exp2(tl.minimum(b_g - gj[None, :], 0.0))
                col = tl.sum(b_bk * kj[None, :] * dec, axis=1)
                b_Akk = tl.where((o_i[None, :] == j) & (o_i[:, None] > j), b_Akk + col[:, None], b_Akk)

        m_Akk = m_c[:, None] & (o_i[None, :] < BC)
        p_Akkd = Akkd + o_c[:, None] * (H * BC) + o_i[None, :]
        tl.store(p_Akkd, b_Akk, mask=m_Akk)
        tl.debug_barrier()

        b_Ai = -b_Akk
        for i in range(2, valid_len):
            b_a = -tl.load(Akkd + (i_ti + i) * (H * BC) + o_i, mask=o_i < BC, other=0.0)
            b_a = tl.where(o_i < i, b_a, 0.0)
            b_a += tl.sum(b_a[:, None] * b_Ai, axis=0)
            b_Ai = tl.where((o_i == i)[:, None], b_a, b_Ai)
        b_Ai += (o_i[:, None] == o_i[None, :])
        tl.store(p_Akkd, b_Ai, mask=m_Akk)

    @triton.jit
    def _wo_gk_fwd_inter_solve_kernel(
        k,
        g,
        b,
        Akkd,
        Akk,
        cu_seqlens,
        chunk_indices,
        H: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
        BK: tl.constexpr,
        B_IS_VEC_K: tl.constexpr,
    ):
        """Write-only kk-only inter-subchunk Akk + 64x64 block-triangular solve (zero Q/Aqk)."""
        i_tg = tl.program_id(0).to(tl.int64)
        i_h = tl.program_id(1).to(tl.int64)

        i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        if i_t * BT >= T:
            return

        i_tc0 = i_t * BT
        i_tc1 = i_t * BT + BC
        i_tc2 = i_t * BT + 2 * BC
        i_tc3 = i_t * BT + 3 * BC

        k += (bos * H + i_h) * K
        g += (bos * H + i_h) * K
        if B_IS_VEC_K:
            b += (bos * H + i_h) * K
        else:
            b += bos * H + i_h
        Akk += (bos * H + i_h) * BT
        Akkd += (bos * H + i_h) * BC

        o_i = tl.arange(0, BC)
        m_tc0 = (i_tc0 + o_i) < T
        m_tc1 = (i_tc1 + o_i) < T
        m_tc2 = (i_tc2 + o_i) < T
        m_tc3 = (i_tc3 + o_i) < T

        if not B_IS_VEC_K:
            b_bh1 = tl.load(b + (i_tc1 + o_i) * H, mask=m_tc1, other=0.0).to(tl.float32)
            b_bh2 = tl.load(b + (i_tc2 + o_i) * H, mask=m_tc2, other=0.0).to(tl.float32)
            b_bh3 = tl.load(b + (i_tc3 + o_i) * H, mask=m_tc3, other=0.0).to(tl.float32)

        b_Akk10 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk20 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk21 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk30 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk31 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk32 = tl.zeros([BC, BC], dtype=tl.float32)

        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K

            b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_tc0[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_tc0[:, None] & m_k[None, :], other=0.0).to(tl.float32)

            if i_tc1 < T:
                b_k1 = tl.load(k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_tc1[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                b_g1 = tl.load(g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_tc1[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                b_gn1 = tl.load(g + i_tc1 * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_gqn1 = tl.where(m_tc1[:, None], exp2(tl.minimum(b_g1 - b_gn1[None, :], 0.0)), 0.0)
                if B_IS_VEC_K:
                    b_b1 = tl.load(b + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_tc1[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                    b_bk1 = b_b1 * b_k1
                else:
                    b_bk1 = b_bh1[:, None] * b_k1
                b_kgt = tl.trans(b_k0 * exp2(tl.minimum(b_gn1[None, :] - b_g0, 0.0)))
                b_Akk10 = tl.dot(b_bk1 * b_gqn1, b_kgt, b_Akk10, input_precision=DOT_PREC)

                if i_tc2 < T:
                    b_k2 = tl.load(k + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_tc2[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                    b_g2 = tl.load(g + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_tc2[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                    b_gn2 = tl.load(g + i_tc2 * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
                    b_gqn2 = tl.where(m_tc2[:, None], exp2(tl.minimum(b_g2 - b_gn2[None, :], 0.0)), 0.0)
                    if B_IS_VEC_K:
                        b_b2 = tl.load(b + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_tc2[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                        b_bkg2 = (b_b2 * b_k2) * b_gqn2
                    else:
                        b_bkg2 = (b_bh2[:, None] * b_k2) * b_gqn2
                    b_kgt = tl.trans(b_k0 * exp2(tl.minimum(b_gn2[None, :] - b_g0, 0.0)))
                    b_Akk20 = tl.dot(b_bkg2, b_kgt, b_Akk20, input_precision=DOT_PREC)
                    b_kgt = tl.trans(b_k1 * exp2(tl.minimum(b_gn2[None, :] - b_g1, 0.0)))
                    b_Akk21 = tl.dot(b_bkg2, b_kgt, b_Akk21, input_precision=DOT_PREC)

                    if i_tc3 < T:
                        b_k3 = tl.load(k + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_tc3[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                        b_g3 = tl.load(g + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_tc3[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                        b_gn3 = tl.load(g + i_tc3 * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
                        b_gqn3 = tl.where(m_tc3[:, None], exp2(tl.minimum(b_g3 - b_gn3[None, :], 0.0)), 0.0)
                        if B_IS_VEC_K:
                            b_b3 = tl.load(b + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_tc3[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                            b_bkg3 = (b_b3 * b_k3) * b_gqn3
                        else:
                            b_bkg3 = (b_bh3[:, None] * b_k3) * b_gqn3
                        b_kgt = tl.trans(b_k0 * exp2(tl.minimum(b_gn3[None, :] - b_g0, 0.0)))
                        b_Akk30 = tl.dot(b_bkg3, b_kgt, b_Akk30, input_precision=DOT_PREC)
                        b_kgt = tl.trans(b_k1 * exp2(tl.minimum(b_gn3[None, :] - b_g1, 0.0)))
                        b_Akk31 = tl.dot(b_bkg3, b_kgt, b_Akk31, input_precision=DOT_PREC)
                        b_kgt = tl.trans(b_k2 * exp2(tl.minimum(b_gn3[None, :] - b_g2, 0.0)))
                        b_Akk32 = tl.dot(b_bkg3, b_kgt, b_Akk32, input_precision=DOT_PREC)

        b_Ai00 = tl.load(Akkd + (i_tc0 + o_i)[:, None] * (H * BC) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
        b_Ai11 = tl.load(Akkd + (i_tc1 + o_i)[:, None] * (H * BC) + o_i[None, :], mask=m_tc1[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
        b_Ai22 = tl.load(Akkd + (i_tc2 + o_i)[:, None] * (H * BC) + o_i[None, :], mask=m_tc2[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
        b_Ai33 = tl.load(Akkd + (i_tc3 + o_i)[:, None] * (H * BC) + o_i[None, :], mask=m_tc3[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)

        b_Ai10 = -tl.dot(tl.dot(b_Ai11, b_Akk10, input_precision=DOT_PREC), b_Ai00, input_precision=DOT_PREC)
        b_Ai21 = -tl.dot(tl.dot(b_Ai22, b_Akk21, input_precision=DOT_PREC), b_Ai11, input_precision=DOT_PREC)
        b_Ai32 = -tl.dot(tl.dot(b_Ai33, b_Akk32, input_precision=DOT_PREC), b_Ai22, input_precision=DOT_PREC)

        b_Ai20 = -tl.dot(
            b_Ai22,
            tl.dot(b_Akk20, b_Ai00, input_precision=DOT_PREC) + tl.dot(b_Akk21, b_Ai10, input_precision=DOT_PREC),
            input_precision=DOT_PREC,
        )
        b_Ai31 = -tl.dot(
            b_Ai33,
            tl.dot(b_Akk31, b_Ai11, input_precision=DOT_PREC) + tl.dot(b_Akk32, b_Ai21, input_precision=DOT_PREC),
            input_precision=DOT_PREC,
        )
        b_Ai30 = -tl.dot(
            b_Ai33,
            tl.dot(b_Akk30, b_Ai00, input_precision=DOT_PREC)
            + tl.dot(b_Akk31, b_Ai10, input_precision=DOT_PREC)
            + tl.dot(b_Akk32, b_Ai20, input_precision=DOT_PREC),
            input_precision=DOT_PREC,
        )

        tl.store(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai00.to(Akk.dtype.element_ty), mask=m_tc0[:, None] & (o_i[None, :] < BT))
        if i_tc1 < T:
            tl.store(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai10.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
            tl.store(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai11.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT))
        if i_tc2 < T:
            tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai20.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
            tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai21.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))
            tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], b_Ai22.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))
        if i_tc3 < T:
            tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai30.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
            tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai31.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))
            tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], b_Ai32.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))
            tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], b_Ai33.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))

    @triton.jit
    def _wo_gk_fwd_wy_kernel(
        k,
        v,
        b,
        w_gate,
        A,
        gk,
        w_out,
        u_out,
        kg_out,
        cu_seqlens,
        chunk_indices,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        B_IS_VEC_K: tl.constexpr,
        W_IS_VEC_V: tl.constexpr,
    ):
        """Unified write-only WY forward for KDA-EW & GDN2: produces (w, u, kg) in one pass."""
        i_tg = tl.program_id(0).to(tl.int64)
        i_h = tl.program_id(1).to(tl.int64)
        i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        if T <= 0:
            return

        o_t = i_t * BT + tl.arange(0, BT)
        o_A = tl.arange(0, BT)
        m_t = o_t < T
        m_A = m_t[:, None] & (o_A[None, :] < BT)
        last_idx = tl.minimum((i_t + 1) * BT, T) - 1

        b_A = tl.load(A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :], mask=m_A, other=0.0)
        if not W_IS_VEC_V:
            b_wh = tl.load(w_gate + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
        if not B_IS_VEC_K:
            b_bh = tl.load(b + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = m_t[:, None] & (o_v[None, :] < V)
            p_v = v + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
            p_u = u_out + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
            b_v = tl.load(p_v, mask=m_v, other=0.0).to(tl.float32)
            if W_IS_VEC_V:
                p_wg = w_gate + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
                b_wg = tl.load(p_wg, mask=m_v, other=0.0).to(tl.float32)
                b_vw = (b_v * b_wg).to(b_A.dtype)
            else:
                b_vw = (b_v * b_wh[:, None]).to(b_A.dtype)
            b_u = tl.dot(b_A, b_vw)
            tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)

        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_kk = m_t[:, None] & m_k[None, :]
            p_k = k + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
            p_gk = gk + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
            b_k = tl.load(p_k, mask=m_kk, other=0.0).to(tl.float32)
            b_gk = tl.load(p_gk, mask=m_kk, other=0.0).to(tl.float32)
            if B_IS_VEC_K:
                p_b = b + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
                b_b = tl.load(p_b, mask=m_kk, other=0.0).to(tl.float32)
                b_kb = (b_k * b_b * exp2(tl.minimum(b_gk, 0.0))).to(b_A.dtype)
            else:
                b_kb = (b_k * b_bh[:, None] * exp2(tl.minimum(b_gk, 0.0))).to(b_A.dtype)
            b_w = tl.dot(b_A, b_kb)
            tl.store(w_out + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :], b_w.to(w_out.dtype.element_ty), mask=m_kk)

            b_gn = tl.load(gk + ((bos + last_idx) * H + i_h) * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_kg = b_k * tl.where(m_t[:, None], exp2(tl.minimum(b_gn[None, :] - b_gk, 0.0)), 0.0)
            tl.store(kg_out + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :], b_kg.to(kg_out.dtype.element_ty), mask=m_kk)

    @triton.jit
    def _chunk_bwd_dhu_gk_write_only_kernel(
        kg,
        w,
        gk,
        dht,
        dht_chunks,
        dh0,
        dv,
        dv2,
        dh,
        dv_r_ext,
        dht_chunks_r_ext,
        dv_r_orig_ext,
        sorted_token_ids,
        cu_seqlens,
        chunk_offsets,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        R: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        USE_FINAL_STATE_GRADIENT: tl.constexpr,
        USE_CHUNK_STATE_GRADIENT: tl.constexpr,
        HAS_DV_R_EXT: tl.constexpr,
        HAS_DHT_R_EXT: tl.constexpr,
        HAS_DV_R_ORIG_EXT: tl.constexpr,
    ):
        """Write-only dhu backward recurrence for key-channel base-2 log-decay gk."""
        pid = tl.program_id(0).to(tl.int64)
        NV = tl.cdiv(V, BV)
        i_v = pid % NV
        i_nh = pid // NV
        i_n = i_nh // H
        i_h = i_nh % H

        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)

        b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_dh2 = tl.zeros([64, BV], dtype=tl.float32)

        kg += (bos * H + i_h).to(tl.int64) * K
        w += (bos * H + i_h).to(tl.int64) * K
        gk += (bos * H + i_h).to(tl.int64) * K
        dv += (bos * H + i_h).to(tl.int64) * V
        dv2 += (bos * H + i_h).to(tl.int64) * V
        dh += (boh * H + i_h).to(tl.int64) * (K * V)
        if HAS_DV_R_EXT:
            dv_r_ext += (bos * H + i_h).to(tl.int64) * R
        if USE_INITIAL_STATE:
            dh0 += i_nh * (K * V)
        if USE_FINAL_STATE_GRADIENT:
            dht += i_nh * (K * V)
        if USE_CHUNK_STATE_GRADIENT:
            dht_chunks += (boh * H + i_h).to(tl.int64) * (K * V)
        if HAS_DHT_R_EXT:
            dht_chunks_r_ext += (boh * H + i_h).to(tl.int64) * (K * R)

        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_k1 = tl.arange(0, 64)
        m_k1 = o_k1 < K
        o_k2 = 64 + o_k1
        m_k2 = o_k2 < K
        need_r = (i_v * BV) < R
        m_r = o_v < R

        if USE_FINAL_STATE_GRADIENT:
            b_dh1 += tl.load(dht + o_k1[:, None] * V + o_v[None, :], mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
            if K > 64:
                b_dh2 += tl.load(dht + o_k2[:, None] * V + o_v[None, :], mask=m_k2[:, None] & m_v[None, :], other=0.0).to(tl.float32)

        for i_t in range(NT - 1, -1, -1):
            i_t64 = i_t.to(tl.int64)
            o_t = i_t64 * BT + tl.arange(0, BT)
            m_t = o_t < T

            p_dh1 = dh + i_t64 * (H * K * V) + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
            if K > 64:
                p_dh2 = dh + i_t64 * (H * K * V) + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])

            last_idx = tl.minimum((i_t64 + 1) * BT, T) - 1
            b_gk_last1 = tl.load(gk + last_idx * (H * K) + o_k1, mask=m_k1, other=0.0).to(tl.float32)

            b_kg1 = tl.load(kg + o_t[:, None] * (H * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0.0)
            b_dv = tl.dot(b_kg1, b_dh1.to(b_kg1.dtype))
            if K > 64:
                b_gk_last2 = tl.load(gk + last_idx * (H * K) + o_k2, mask=m_k2, other=0.0).to(tl.float32)
                b_kg2 = tl.load(kg + o_t[:, None] * (H * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :], other=0.0)
                b_dv = tl.dot(b_kg2, b_dh2.to(b_kg2.dtype), b_dv)

            b_dv += tl.load(dv + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0).to(tl.float32)
            if HAS_DV_R_EXT and need_r:
                b_dv += tl.load(dv_r_ext + o_t[:, None] * (H * R) + o_v[None, :], mask=m_t[:, None] & m_r[None, :], other=0.0).to(tl.float32)
            if HAS_DV_R_ORIG_EXT and need_r:
                tid = tl.load(sorted_token_ids + bos + o_t, mask=m_t, other=0).to(tl.int64)
                b_dv += tl.load(dv_r_orig_ext + (tid[:, None] * H + i_h) * R + o_v[None, :], mask=m_t[:, None] & m_r[None, :], other=0.0).to(tl.float32)

            p_dv2 = dv2 + o_t[:, None] * (H * V) + o_v[None, :]
            tl.store(p_dv2, b_dv.to(p_dv2.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

            b_dv_neg = (-b_dv).to(w.dtype.element_ty)
            b_w1 = tl.load(w + o_k1[:, None] + o_t[None, :] * (H * K), mask=m_k1[:, None] & m_t[None, :], other=0.0)
            b_dh1 *= exp2(b_gk_last1)[:, None]
            b_dh1 = tl.dot(b_w1, b_dv_neg, b_dh1)
            if K > 64:
                b_w2 = tl.load(w + o_k2[:, None] + o_t[None, :] * (H * K), mask=m_k2[:, None] & m_t[None, :], other=0.0)
                b_dh2 *= exp2(b_gk_last2)[:, None]
                b_dh2 = tl.dot(b_w2, b_dv_neg, b_dh2)

            if USE_CHUNK_STATE_GRADIENT:
                b_dh1 += tl.load(dht_chunks + i_t64 * (H * K * V) + o_k1[:, None] * V + o_v[None, :], mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
                if K > 64:
                    b_dh2 += tl.load(dht_chunks + i_t64 * (H * K * V) + o_k2[:, None] * V + o_v[None, :], mask=m_k2[:, None] & m_v[None, :], other=0.0).to(tl.float32)
            if HAS_DHT_R_EXT and need_r:
                b_dh1 += tl.load(dht_chunks_r_ext + i_t64 * (H * K * R) + o_k1[:, None] * R + o_v[None, :], mask=m_k1[:, None] & m_r[None, :], other=0.0).to(tl.float32)
                if K > 64:
                    b_dh2 += tl.load(dht_chunks_r_ext + i_t64 * (H * K * R) + o_k2[:, None] * R + o_v[None, :], mask=m_k2[:, None] & m_r[None, :], other=0.0).to(tl.float32)

        if USE_INITIAL_STATE:
            p_dh0 = dh0 + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
            if K > 64:
                p_dh02 = dh0 + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_dh02, b_dh2.to(p_dh02.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])

    @triton.jit
    def _wo_gk_bwd_wy_kernel(
        k,
        v,
        v_new,
        g,
        b,
        w_gate,
        A,
        h,
        dh,
        dv,
        dk_out,
        dv_out,
        dg_out,
        db_out,
        dw_out,
        dA_out,
        cu_seqlens,
        chunk_indices,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        B_IS_VEC_K: tl.constexpr,
        W_IS_VEC_V: tl.constexpr,
    ):
        """Unified write-only WY backward for KDA-EW & GDN2 (zero Q/dO/dQ): dk, dv, dg, db, dw, dA."""
        i_tg = tl.program_id(0).to(tl.int64)
        i_h = tl.program_id(1).to(tl.int64)
        i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        if T <= 0:
            return

        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        last_idx = tl.minimum((i_t + 1) * BT, T) - 1
        m_last = o_t == last_idx
        o_A = tl.arange(0, BT)
        m_AT = (o_A[:, None] < BT) & m_t[None, :]
        m_dA = m_t[:, None] & (o_A[None, :] < BT)

        k += (bos * H + i_h) * K
        v += (bos * H + i_h) * V
        v_new += (bos * H + i_h) * V
        g += (bos * H + i_h) * K
        if B_IS_VEC_K:
            b += (bos * H + i_h) * K
            db_out += (bos * H + i_h) * K
        else:
            b += bos * H + i_h
            db_out += bos * H + i_h
        if W_IS_VEC_V:
            w_gate += (bos * H + i_h) * V
            dw_out += (bos * H + i_h) * V
        else:
            w_gate += bos * H + i_h
            dw_out += bos * H + i_h
        A += (bos * H + i_h) * BT
        h += (i_tg * H + i_h) * (K * V)
        dh += (i_tg * H + i_h) * (K * V)
        dv += (bos * H + i_h) * V
        dk_out += (bos * H + i_h) * K
        dv_out += (bos * H + i_h) * V
        dg_out += (bos * H + i_h) * K
        dA_out += (bos * H + i_h) * BT

        b_A = tl.load(A + o_A[:, None] + o_t[None, :] * (H * BT), mask=m_AT, other=0.0)
        if not B_IS_VEC_K:
            b_bh = tl.load(b + o_t * H, mask=m_t, other=0.0).to(tl.float32)
            b_db_h = tl.zeros([BT], dtype=tl.float32)
        if not W_IS_VEC_V:
            b_wh = tl.load(w_gate + o_t * H, mask=m_t, other=0.0).to(tl.float32)
            b_dw_h = tl.zeros([BT], dtype=tl.float32)

        b_dA = tl.zeros([BT, BT], dtype=tl.float32)

        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_kk = m_t[:, None] & m_k[None, :]
            b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_kk, other=0.0)
            b_g = tl.load(g + o_t[:, None] * (H * K) + o_k[None, :], mask=m_kk, other=0.0).to(tl.float32)
            b_gn = tl.load(g + last_idx * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
            if B_IS_VEC_K:
                b_b = tl.load(b + o_t[:, None] * (H * K) + o_k[None, :], mask=m_kk, other=0.0).to(tl.float32)

            b_dk = tl.zeros([BT, BK], dtype=tl.float32)
            b_dw_flow = tl.zeros([BT, BK], dtype=tl.float32)
            b_dgk = tl.zeros([BK], dtype=tl.float32)

            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_vv = m_t[:, None] & (o_v[None, :] < V)
                m_hv = (o_v[:, None] < V) & m_k[None, :]
                b_vn = tl.load(v_new + o_t[:, None] * (H * V) + o_v[None, :], mask=m_vv, other=0.0)
                b_dv = tl.load(dv + o_t[:, None] * (H * V) + o_v[None, :], mask=m_vv, other=0.0)
                b_h_t = tl.load(h + o_v[:, None] + o_k[None, :] * V, mask=m_hv, other=0.0)
                b_dh_t = tl.load(dh + o_v[:, None] + o_k[None, :] * V, mask=m_hv, other=0.0)

                b_dgk += tl.sum(b_h_t.to(tl.float32) * b_dh_t.to(tl.float32), axis=0)
                b_dk = tl.dot(b_vn, b_dh_t.to(b_vn.dtype), b_dk)
                b_dw_flow = tl.dot(b_dv.to(b_vn.dtype), b_h_t.to(b_vn.dtype), b_dw_flow)

                if i_k == 0:
                    b_v = tl.load(v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_vv, other=0.0).to(tl.float32)
                    if W_IS_VEC_V:
                        b_wg = tl.load(w_gate + o_t[:, None] * (H * V) + o_v[None, :], mask=m_vv, other=0.0).to(tl.float32)
                        b_vw = (b_v * b_wg).to(b_A.dtype)
                        b_dA = tl.dot(b_dv.to(b_A.dtype), tl.trans(b_vw), b_dA)
                        b_dvb = tl.dot(b_A, b_dv.to(b_A.dtype))
                        b_dv_ev = b_dvb * b_wg
                        b_dw_gate = b_dvb * b_v
                        tl.store(dw_out + o_t[:, None] * (H * V) + o_v[None, :], b_dw_gate.to(dw_out.dtype.element_ty), mask=m_vv)
                    else:
                        b_vw = (b_v * b_wh[:, None]).to(b_A.dtype)
                        b_dA = tl.dot(b_dv.to(b_A.dtype), tl.trans(b_vw), b_dA)
                        b_dvb = tl.dot(b_A, b_dv.to(b_A.dtype))
                        b_dv_ev = b_dvb * b_wh[:, None]
                        b_dw_h += tl.sum(b_dvb * b_v, axis=1)
                    tl.store(dv_out + o_t[:, None] * (H * V) + o_v[None, :], b_dv_ev.to(dv_out.dtype.element_ty), mask=m_vv)

            b_gk_exp = exp2(tl.minimum(b_g, 0.0))
            b_dgk *= exp2(tl.minimum(b_gn, 0.0))
            b_dk = b_dk * tl.where(m_t[:, None], exp2(tl.minimum(b_gn[None, :] - b_g, 0.0)), 0.0)
            b_kg = b_k.to(tl.float32) * b_gk_exp

            b_dw_neg = (-b_dw_flow).to(b_A.dtype)
            if B_IS_VEC_K:
                b_dA = tl.dot(b_dw_neg, tl.trans((b_kg * b_b).to(b_A.dtype)), b_dA)
                b_dkgb = tl.dot(b_A, b_dw_neg)
                tl.store(db_out + o_t[:, None] * (H * K) + o_k[None, :], (b_dkgb * b_kg).to(db_out.dtype.element_ty), mask=m_kk)
                b_kdk = b_k.to(tl.float32) * b_dk
                b_dgk += tl.sum(b_kdk, axis=0)
                b_dg = -b_kdk + m_last[:, None] * b_dgk[None, :] + b_kg * b_dkgb * b_b
                b_dk_tot = b_dk + b_dkgb * (b_gk_exp * b_b)
            else:
                b_dA = tl.dot(b_dw_neg, tl.trans((b_kg * b_bh[:, None]).to(b_A.dtype)), b_dA)
                b_dkgb = tl.dot(b_A, b_dw_neg)
                b_db_h += tl.sum(b_dkgb * b_kg, axis=1)
                b_kdk = b_k.to(tl.float32) * b_dk
                b_dgk += tl.sum(b_kdk, axis=0)
                b_dg = -b_kdk + m_last[:, None] * b_dgk[None, :] + b_kg * b_dkgb * b_bh[:, None]
                b_dk_tot = b_dk + b_dkgb * (b_gk_exp * b_bh[:, None])

            tl.store(dk_out + o_t[:, None] * (H * K) + o_k[None, :], b_dk_tot.to(dk_out.dtype.element_ty), mask=m_kk)
            tl.store(dg_out + o_t[:, None] * (H * K) + o_k[None, :], b_dg.to(dg_out.dtype.element_ty), mask=m_kk)

        if not B_IS_VEC_K:
            tl.store(db_out + o_t * H, b_db_h.to(db_out.dtype.element_ty), mask=m_t)
        if not W_IS_VEC_V:
            tl.store(dw_out + o_t * H, b_dw_h.to(dw_out.dtype.element_ty), mask=m_t)

        m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
        b_dA = tl.where(m_A, b_dA, 0.0)
        b_dA = tl.dot(b_dA.to(b_A.dtype), b_A)
        b_dA = tl.dot(b_A, b_dA.to(b_A.dtype))
        b_dA = tl.where(m_A, -b_dA, 0.0)
        tl.store(dA_out + o_t[:, None] * (H * BT) + o_A[None, :], b_dA.to(dA_out.dtype.element_ty), mask=m_dA)

    @triton.jit
    def _wo_gk_bwd_intra_kernel(
        k,
        g,
        b,
        dAkk,
        dk,
        dg,
        db,
        db_part,
        cu_seqlens,
        chunk_indices,
        num_events,
        H: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
        BK: tl.constexpr,
        NC: tl.constexpr,
        NK: tl.constexpr,
        B_IS_VEC_K: tl.constexpr,
    ):
        """Write-only kk-only intra-chunk backward (zero Q/dAqk/dQ, in-place dk/dg/db)."""
        i_kc = tl.program_id(0).to(tl.int64)
        i_tgh = tl.program_id(1).to(tl.int64)
        i_k = i_kc // NC
        i_i = i_kc % NC
        i_tg = i_tgh // H
        i_h = i_tgh % H

        i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos

        i_ti = i_t * BT + i_i * BC
        if i_ti >= T:
            return

        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        o_i = tl.arange(0, BC)
        o_c = i_ti + o_i
        m_c = o_c < T
        m_kc = m_c[:, None] & m_k[None, :]

        k += (bos * H + i_h) * K
        g += (bos * H + i_h) * K
        if B_IS_VEC_K:
            b += (bos * H + i_h) * K
            db += (bos * H + i_h) * K
        else:
            b += bos * H + i_h
            db += bos * H + i_h
            db_part += (i_k * num_events + bos) * H + i_h
        dAkk += (bos * H + i_h) * BT
        dk += (bos * H + i_h) * K
        dg += (bos * H + i_h) * K

        b_g = tl.load(g + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
        b_k = tl.load(k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
        if B_IS_VEC_K:
            b_b = tl.load(b + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
        else:
            b_bh = tl.load(b + o_c * H, mask=m_c, other=0.0).to(tl.float32)

        # Part 1: row i_i accumulating from j < i (strictly earlier sub-chunks + diagonal)
        b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)
        if i_i > 0:
            b_gn = tl.load(g + i_ti * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
            for i_j in range(0, i_i):
                o_j = i_t * BT + i_j * BC + o_i
                m_j = o_j < T
                m_jk = m_j[:, None] & m_k[None, :]
                m_dj = m_c[:, None] & ((i_j * BC + o_i)[None, :] < BT)
                b_kj = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
                b_gk = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
                b_kg = b_kj * exp2(tl.minimum(b_gn - b_gk, 0.0))
                b_dA = tl.load(dAkk + o_c[:, None] * (H * BT) + (i_j * BC + o_i)[None, :], mask=m_dj, other=0.0).to(tl.float32)
                b_dk2 = tl.dot(b_dA, b_kg, b_dk2, input_precision=DOT_PREC)
            b_dk2 *= exp2(tl.minimum(b_g - b_gn, 0.0))

        valid_len = min(BC, T - i_ti)
        for j in range(0, valid_len):
            b_dA_j = tl.load(dAkk + o_c * (H * BT) + (i_i * BC + j), mask=m_c, other=0.0).to(tl.float32)
            b_kj = tl.load(k + (i_ti + j) * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_gkj = tl.load(g + (i_ti + j) * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_gqk = exp2(tl.minimum(b_g - b_gkj[None, :], 0.0))
            b_dk2 += tl.where(o_i[:, None] > j, b_dA_j[:, None] * b_kj[None, :] * b_gqk, 0.0)

        b_db_tile = b_dk2 * b_k
        if B_IS_VEC_K:
            p_db = db + o_c[:, None] * (H * K) + o_k[None, :]
            tl.store(p_db, tl.load(p_db, mask=m_kc, other=0.0).to(tl.float32) + b_db_tile, mask=m_kc)
            b_dk2 = b_dk2 * b_b
        else:
            b_db_row = tl.sum(b_db_tile, axis=1)
            if NK == 1:
                p_db = db + o_c * H
                tl.store(p_db, tl.load(p_db, mask=m_c, other=0.0).to(tl.float32) + b_db_row, mask=m_c)
            else:
                tl.store(db_part + o_c * H, b_db_row, mask=m_c)
            b_dk2 = b_dk2 * b_bh[:, None]

        # Part 2: column i_i accumulating from j > i (strictly later sub-chunks + diagonal)
        b_dkt = tl.zeros([BC, BK], dtype=tl.float32)
        nc_eff = min(NC, tl.cdiv(T - i_t * BT, BC))
        if i_i < nc_eff - 1:
            b_gn = tl.load(g + (tl.minimum(i_ti + BC, T) - 1) * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
            for i_j in range(i_i + 1, nc_eff):
                o_j = i_t * BT + i_j * BC + o_i
                m_j = o_j < T
                m_jk = m_j[:, None] & m_k[None, :]
                m_dj = ((i_i * BC + o_i)[:, None] < BT) & m_j[None, :]
                b_kj = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
                if B_IS_VEC_K:
                    b_bj = tl.load(b + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
                    b_kbj = b_kj * b_bj
                else:
                    b_bj = tl.load(b + o_j * H, mask=m_j, other=0.0).to(tl.float32)
                    b_kbj = b_kj * b_bj[:, None]
                b_gk = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
                b_kbg = b_kbj * tl.where(m_j[:, None], exp2(tl.minimum(b_gk - b_gn, 0.0)), 0.0)
                b_dA_T = tl.load(dAkk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (H * BT), mask=m_dj, other=0.0).to(tl.float32)
                b_dkt = tl.dot(b_dA_T, b_kbg, b_dkt, input_precision=DOT_PREC)
            b_dkt *= exp2(tl.minimum(b_gn - b_g, 0.0))

        for j in range(0, valid_len):
            b_dA_col = tl.load(dAkk + (i_ti + j) * (H * BT) + (i_i * BC + o_i), mask=(o_i < BC) & m_c, other=0.0).to(tl.float32)
            b_kj = tl.load(k + (i_ti + j) * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
            if B_IS_VEC_K:
                b_bj = tl.load(b + (i_ti + j) * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_kbj = b_kj * b_bj
            else:
                b_bj_s = tl.load(b + (i_ti + j) * H).to(tl.float32)
                b_kbj = b_kj * b_bj_s
            b_gkj = tl.load(g + (i_ti + j) * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_gkq = exp2(tl.minimum(b_gkj[None, :] - b_g, 0.0))
            b_dkt += tl.where(o_i[:, None] < j, b_dA_col[:, None] * b_kbj[None, :] * b_gkq, 0.0)

        p_dk = dk + o_c[:, None] * (H * K) + o_k[None, :]
        p_dg = dg + o_c[:, None] * (H * K) + o_k[None, :]
        b_dg_tot = (b_dk2 - b_dkt) * b_k + tl.load(p_dg, mask=m_kc, other=0.0).to(tl.float32)
        b_dk_tot = b_dk2 + b_dkt + tl.load(p_dk, mask=m_kc, other=0.0).to(tl.float32)
        tl.store(p_dk, b_dk_tot.to(dk.dtype.element_ty), mask=m_kc)
        tl.store(p_dg, b_dg_tot.to(dg.dtype.element_ty), mask=m_kc)


def gather_compact_gk(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    sorted_token_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather (k, v, g_k, b_erase, w_write) into compact [1, N, H, ...] expert streams."""
    batch, length, heads, key_dim = k.shape
    val_dim = v.shape[-1]
    num_events = int(sorted_token_ids.numel())
    b_is_vec = b.ndim == 4
    w_is_vec = w.ndim == 4
    out_k = torch.empty((1, num_events, heads, key_dim), device=k.device, dtype=k.dtype)
    out_v = torch.empty((1, num_events, heads, val_dim), device=v.device, dtype=v.dtype)
    out_g = torch.empty((1, num_events, heads, key_dim), device=g.device, dtype=torch.float32)
    out_b = torch.empty(
        (1, num_events, heads, key_dim) if b_is_vec else (1, num_events, heads),
        device=b.device,
        dtype=b.dtype if b_is_vec else torch.float32,
    )
    out_w = torch.empty(
        (1, num_events, heads, val_dim) if w_is_vec else (1, num_events, heads),
        device=w.device,
        dtype=w.dtype if w_is_vec else torch.float32,
    )
    if k.is_cuda and triton is not None:
        bk = max(16, triton.next_power_of_2(key_dim))
        bv = max(16, triton.next_power_of_2(val_dim))
        _gather_compact_gk_kernel[(num_events, heads)](
            k.contiguous(),
            v.contiguous(),
            g.float().contiguous(),
            b.contiguous() if b_is_vec else b.float().contiguous(),
            w.contiguous() if w_is_vec else w.float().contiguous(),
            sorted_token_ids.contiguous(),
            out_k,
            out_v,
            out_g,
            out_b,
            out_w,
            num_events,
            H=heads,
            K=key_dim,
            V=val_dim,
            BK=bk,
            BV=bv,
            B_IS_VEC_K=b_is_vec,
            W_IS_VEC_V=w_is_vec,
            num_warps=4,
        )
    else:
        idx = sorted_token_ids.long()
        out_k[0] = k.reshape(-1, heads, key_dim).index_select(0, idx)
        out_v[0] = v.reshape(-1, heads, val_dim).index_select(0, idx)
        out_g[0] = g.float().reshape(-1, heads, key_dim).index_select(0, idx)
        out_b[0] = (b.reshape(-1, heads, key_dim) if b_is_vec else b.float().reshape(-1, heads)).index_select(0, idx)
        out_w[0] = (w.reshape(-1, heads, val_dim) if w_is_vec else w.float().reshape(-1, heads)).index_select(0, idx)
    return out_k, out_v, out_g, out_b, out_w


def unpack_compact_gk(
    dk: torch.Tensor,
    dv: torch.Tensor,
    dg: torch.Tensor,
    db: torch.Tensor,
    dw: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    batch: int,
    length: int,
    *,
    k_dtype: torch.dtype,
    v_dtype: torch.dtype,
    g_dtype: torch.dtype,
    b_dtype: torch.dtype,
    w_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scatter compact expert-stream gradients back to original [B, T, H, ...] order."""
    _, num_events, heads, key_dim = dk.shape
    val_dim = dv.shape[-1]
    b_is_vec = db.ndim == 4
    w_is_vec = dw.ndim == 4
    out_dk = torch.empty((batch, length, heads, key_dim), device=dk.device, dtype=k_dtype)
    out_dv = torch.empty((batch, length, heads, val_dim), device=dv.device, dtype=v_dtype)
    out_dg = torch.empty((batch, length, heads, key_dim), device=dg.device, dtype=g_dtype)
    out_db = torch.empty(
        (batch, length, heads, key_dim) if b_is_vec else (batch, length, heads),
        device=db.device,
        dtype=b_dtype,
    )
    out_dw = torch.empty(
        (batch, length, heads, val_dim) if w_is_vec else (batch, length, heads),
        device=dw.device,
        dtype=w_dtype,
    )
    if dk.is_cuda and triton is not None:
        bk = max(16, triton.next_power_of_2(key_dim))
        bv = max(16, triton.next_power_of_2(val_dim))
        _unpack_compact_gk_kernel[(num_events, heads)](
            dk.contiguous(),
            dv.contiguous(),
            dg.contiguous(),
            db.contiguous(),
            dw.contiguous(),
            sorted_token_ids.contiguous(),
            out_dk,
            out_dv,
            out_dg,
            out_db,
            out_dw,
            num_events,
            H=heads,
            K=key_dim,
            V=val_dim,
            BK=bk,
            BV=bv,
            B_IS_VEC_K=b_is_vec,
            W_IS_VEC_V=w_is_vec,
            num_warps=4,
        )
    else:
        idx = sorted_token_ids.long()
        out_dk.reshape(-1, heads, key_dim).index_copy_(0, idx, dk[0].to(k_dtype))
        out_dv.reshape(-1, heads, val_dim).index_copy_(0, idx, dv[0].to(v_dtype))
        out_dg.reshape(-1, heads, key_dim).index_copy_(0, idx, dg[0].to(g_dtype))
        (out_db.reshape(-1, heads, key_dim) if b_is_vec else out_db.reshape(-1, heads)).index_copy_(0, idx, db[0].to(b_dtype))
        (out_dw.reshape(-1, heads, val_dim) if w_is_vec else out_dw.reshape(-1, heads)).index_copy_(0, idx, dw[0].to(w_dtype))
    return out_dk, out_dv, out_dg, out_db, out_dw


def write_only_gk_fwd(
    event_k: torch.Tensor,
    event_v: torch.Tensor,
    event_g: torch.Tensor,
    event_b: torch.Tensor,
    event_w: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_pad: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_offsets_h: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    mode: str = "kda_ew",
    chunk_size: int = 64,
):
    """Forward compact write-only transition for key-channel decay (KDA-EW or GDN2)."""
    if mode not in ("kda_ew", "gdn2"):
        raise ValueError(f"Unsupported write_only_gk mode: {mode}")
    _, num_events, heads, key_dim = event_k.shape
    val_dim = event_v.shape[-1]

    gk_cumsum = chunk_local_cumsum(
        g=event_g.float(),
        chunk_size=chunk_size,
        scale=RCP_LN2,
        cu_seqlens=cu_seqlens_pad,
        chunk_indices=chunk_indices,
        output_dtype=torch.float32,
        use_gate=False,
    )

    b_is_vec = mode == "gdn2"
    w_is_vec = mode == "gdn2"
    nt = int(chunk_indices.shape[0])
    bc = 16
    bk_diag = min(64, max(16, triton.next_power_of_2(key_dim)))
    bk_wy = min(64, max(16, triton.next_power_of_2(key_dim)))
    bv_wy = min(64, max(16, triton.next_power_of_2(val_dim)))

    Akkd = torch.empty((1, num_events, heads, bc), device=event_k.device, dtype=torch.float32)
    Akk = torch.zeros((1, num_events, heads, chunk_size), device=event_k.device, dtype=event_k.dtype)
    w_wy = torch.empty_like(event_k)
    u_wy = torch.empty_like(event_v)
    kg = torch.empty_like(event_k)

    k_c = event_k.contiguous()
    v_c = event_v.contiguous()
    gk_c = gk_cumsum.float().contiguous()
    b_c = event_b.contiguous() if b_is_vec else event_b.float().contiguous()
    w_c = event_w.to(event_v.dtype).contiguous() if w_is_vec else event_w.float().contiguous()
    cu_pad_c = cu_seqlens_pad.contiguous()
    ci_c = chunk_indices.contiguous()

    _wo_gk_fwd_diag_solve_kernel[(nt, chunk_size // bc, heads)](
        k_c,
        gk_c,
        b_c,
        Akkd,
        cu_pad_c,
        ci_c,
        H=heads,
        K=key_dim,
        BT=chunk_size,
        BC=bc,
        BK=bk_diag,
        B_IS_VEC_K=b_is_vec,
        num_warps=2,
        num_stages=2,
    )
    _wo_gk_fwd_inter_solve_kernel[(nt, heads)](
        k_c,
        gk_c,
        b_c,
        Akkd,
        Akk,
        cu_pad_c,
        ci_c,
        H=heads,
        K=key_dim,
        BT=chunk_size,
        BC=bc,
        BK=bk_wy,
        B_IS_VEC_K=b_is_vec,
        num_warps=2,
        num_stages=2,
    )
    _wo_gk_fwd_wy_kernel[(nt, heads)](
        k_c,
        v_c,
        b_c,
        w_c,
        Akk,
        gk_c,
        w_wy,
        u_wy,
        kg,
        cu_pad_c,
        ci_c,
        H=heads,
        K=key_dim,
        V=val_dim,
        BT=chunk_size,
        BK=bk_wy,
        BV=bv_wy,
        B_IS_VEC_K=b_is_vec,
        W_IS_VEC_V=w_is_vec,
        num_warps=4,
        num_stages=2,
    )

    chunk_states, event_v_new, compact_final = chunk_gated_delta_rule_fwd_h(
        k=kg,
        w=w_wy,
        u=u_wy,
        gk=gk_cumsum,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets_h,
    )
    return gk_cumsum, Akk, w_wy, u_wy, kg, chunk_states, event_v_new, compact_final


def chunk_bwd_dhu_gk_write_only(
    *,
    kg: torch.Tensor,
    w: torch.Tensor,
    gk: torch.Tensor,
    dv: torch.Tensor,
    h0: torch.Tensor | None,
    dht: torch.Tensor | None,
    dht_chunks: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    chunk_offsets: torch.Tensor,
    chunk_size: int = 64,
    dv_r_ext: torch.Tensor | None = None,
    dht_chunks_r_ext: torch.Tensor | None = None,
    dv_r_orig_ext: torch.Tensor | None = None,
    sorted_token_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Write-only dhu backward for key-channel decay gk without Q or dO."""
    _, num_events, heads, key_dim = kg.shape
    val_dim = dv.shape[-1]
    num_streams = int(cu_seqlens.numel()) - 1
    num_chunks = int(chunk_offsets[-1].item())
    if key_dim > 128:
        raise ValueError(f"chunk_bwd_dhu_gk_write_only supports K<=128, got K={key_dim}")

    bv = 64 if val_dim >= 64 else max(16, triton.next_power_of_2(val_dim))
    dh = torch.empty((num_chunks, heads, key_dim, val_dim), device=kg.device, dtype=kg.dtype)
    dh0 = torch.empty((num_streams, heads, key_dim, val_dim), device=kg.device, dtype=torch.float32) if h0 is not None else None
    dv2 = torch.empty_like(dv)

    has_dv_r = dv_r_ext is not None
    has_dht_r = dht_chunks_r_ext is not None
    has_dv_r_orig = dv_r_orig_ext is not None and sorted_token_ids is not None
    r_dim = (
        int(dv_r_ext.shape[-1])
        if has_dv_r
        else (int(dht_chunks_r_ext.shape[-1]) if has_dht_r else (int(dv_r_orig_ext.shape[-1]) if has_dv_r_orig else 1))
    )

    nv = triton.cdiv(val_dim, bv)
    _chunk_bwd_dhu_gk_write_only_kernel[(num_streams * heads * nv,)](
        kg.contiguous(),
        w.contiguous(),
        gk.float().contiguous(),
        dht.contiguous() if dht is not None else dh,
        dht_chunks.contiguous() if dht_chunks is not None else dh,
        dh0 if dh0 is not None else dh,
        dv.contiguous(),
        dv2,
        dh,
        dv_r_ext.contiguous() if has_dv_r else dv,
        dht_chunks_r_ext.contiguous() if has_dht_r else dh,
        dv_r_orig_ext.contiguous() if has_dv_r_orig else dv,
        sorted_token_ids.contiguous() if has_dv_r_orig else cu_seqlens,
        cu_seqlens.contiguous(),
        chunk_offsets.contiguous(),
        H=heads,
        K=key_dim,
        V=val_dim,
        R=r_dim,
        BT=chunk_size,
        BV=bv,
        USE_INITIAL_STATE=h0 is not None,
        USE_FINAL_STATE_GRADIENT=dht is not None,
        USE_CHUNK_STATE_GRADIENT=dht_chunks is not None,
        HAS_DV_R_EXT=has_dv_r,
        HAS_DHT_R_EXT=has_dht_r,
        HAS_DV_R_ORIG_EXT=has_dv_r_orig,
        num_warps=4,
        num_stages=2,
    )
    return dh, dh0, dv2


def write_only_gk_bwd(
    *,
    event_k: torch.Tensor,
    event_v: torch.Tensor,
    event_v_new: torch.Tensor,
    gk_cumsum: torch.Tensor,
    event_b: torch.Tensor,
    event_w: torch.Tensor,
    Akk: torch.Tensor,
    w_wy: torch.Tensor,
    kg: torch.Tensor,
    chunk_states: torch.Tensor,
    compact_initial: torch.Tensor | None,
    d_final: torch.Tensor | None,
    d_h_chunks: torch.Tensor | None,
    d_eu: torch.Tensor,
    d_ek_ext: torch.Tensor | None,
    d_egk_ext: torch.Tensor | None,
    dv_r_ext: torch.Tensor | None,
    dht_chunks_r_ext: torch.Tensor | None,
    dv_r_orig_ext: torch.Tensor | None,
    sorted_token_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_pad: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_offsets_h: torch.Tensor,
    mode: str = "kda_ew",
    chunk_size: int = 64,
):
    """Exact compact write-only transition backward for KDA-EW or GDN2."""
    _, num_events, heads, key_dim = event_k.shape
    val_dim = event_v.shape[-1]

    dh, d_init_fla, dv_new = chunk_bwd_dhu_gk_write_only(
        kg=kg,
        w=w_wy,
        gk=gk_cumsum,
        dv=d_eu,
        h0=compact_initial,
        dht=d_final,
        dht_chunks=d_h_chunks,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets_h,
        chunk_size=chunk_size,
        dv_r_ext=dv_r_ext,
        dht_chunks_r_ext=dht_chunks_r_ext,
        dv_r_orig_ext=dv_r_orig_ext,
        sorted_token_ids=sorted_token_ids,
    )

    b_is_vec = mode == "gdn2"
    w_is_vec = mode == "gdn2"
    nt = int(chunk_indices.shape[0])
    bk = min(64, max(16, triton.next_power_of_2(key_dim)))
    bv = min(64, max(16, triton.next_power_of_2(val_dim)))
    bc = 16
    nc = chunk_size // bc
    nk = triton.cdiv(key_dim, bk)

    dk_ev = torch.empty((1, num_events, heads, key_dim), device=event_k.device, dtype=torch.float32)
    dv_ev = torch.empty((1, num_events, heads, val_dim), device=event_v.device, dtype=event_v.dtype)
    dg_ev = torch.empty((1, num_events, heads, key_dim), device=event_k.device, dtype=torch.float32)
    db_ev = torch.empty(
        (1, num_events, heads, key_dim) if b_is_vec else (1, num_events, heads),
        device=event_b.device,
        dtype=torch.float32,
    )
    dw_ev = torch.empty(
        (1, num_events, heads, val_dim) if w_is_vec else (1, num_events, heads),
        device=event_w.device,
        dtype=torch.float32,
    )
    dA = torch.empty_like(Akk, dtype=torch.float32)

    k_c = event_k.contiguous()
    v_c = event_v.contiguous()
    vn_c = event_v_new.contiguous()
    gk_c = gk_cumsum.float().contiguous()
    b_c = event_b.contiguous() if b_is_vec else event_b.float().contiguous()
    w_c = event_w.to(event_v.dtype).contiguous() if w_is_vec else event_w.float().contiguous()
    A_c = Akk.contiguous()
    cu_pad_c = cu_seqlens_pad.contiguous()
    ci_c = chunk_indices.contiguous()

    _wo_gk_bwd_wy_kernel[(nt, heads)](
        k_c,
        v_c,
        vn_c,
        gk_c,
        b_c,
        w_c,
        A_c,
        chunk_states.contiguous(),
        dh.contiguous(),
        dv_new.contiguous(),
        dk_ev,
        dv_ev,
        dg_ev,
        db_ev,
        dw_ev,
        dA,
        cu_pad_c,
        ci_c,
        H=heads,
        K=key_dim,
        V=val_dim,
        BT=chunk_size,
        BK=bk,
        BV=bv,
        B_IS_VEC_K=b_is_vec,
        W_IS_VEC_V=w_is_vec,
        num_warps=4,
        num_stages=2,
    )

    need_db_part = (not b_is_vec) and (nk > 1)
    db_part = torch.zeros((nk, num_events, heads), device=event_b.device, dtype=torch.float32) if need_db_part else db_ev
    _wo_gk_bwd_intra_kernel[(nk * nc, nt * heads)](
        k_c,
        gk_c,
        b_c,
        dA,
        dk_ev,
        dg_ev,
        db_ev,
        db_part,
        cu_pad_c,
        ci_c,
        num_events,
        H=heads,
        K=key_dim,
        BT=chunk_size,
        BC=bc,
        BK=bk,
        NC=nc,
        NK=nk,
        B_IS_VEC_K=b_is_vec,
        num_warps=4,
        num_stages=2,
    )
    if need_db_part:
        db_ev = db_ev + db_part.sum(dim=0, keepdim=True)

    if d_ek_ext is not None:
        dk_ev = dk_ev.float() + d_ek_ext.float()
    if d_egk_ext is not None:
        dg_ev = dg_ev.float() + d_egk_ext.float()

    # Exact reverse chunk cumsum: dg_ev is already in natural-log units (d/dg_nat exp2(g_nat / ln2) = exp2(...))
    dg_ev_orig = chunk_local_cumsum(
        g=dg_ev.float(),
        chunk_size=chunk_size,
        reverse=True,
        cu_seqlens=cu_seqlens_pad,
        chunk_indices=chunk_indices,
        output_dtype=torch.float32,
        use_gate=False,
    )
    return dk_ev, dv_ev, dg_ev_orig, db_ev, dw_ev, d_init_fla


# ----------------------------------------------------------------------
# Pass #4E: Fused Routed GK Decay Prep & Fused Sigmoid-Gate Scaling
# ----------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _fused_routed_gk_decay_fwd_kernel(
        d_lin_ptr,
        dt_bias_ptr,
        a_log_ptr,
        edt_bias_ptr,
        write_idx_ptr,
        g_out_ptr,
        BT_TOTAL,
        dt_scale,
        H: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        BT_BLK: tl.constexpr,
        BK: tl.constexpr,
        HAS_EDT: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        bt_off = pid_t * BT_BLK + tl.arange(0, BT_BLK).to(tl.int64)
        k_off = tl.arange(0, BK)
        m_bt = bt_off < BT_TOTAL
        mk = k_off < K

        a_eff = tl.exp(tl.load(a_log_ptr + h).to(tl.float32)) * dt_scale
        dt_h = tl.load(dt_bias_ptr + h * K + k_off, mask=mk, other=0.0).to(tl.float32)

        addr = (bt_off[:, None] * H + h) * K + k_off[None, :]
        mask2 = m_bt[:, None] & mk[None, :]
        x = tl.load(d_lin_ptr + addr, mask=mask2, other=0.0).to(tl.float32) + dt_h[None, :]
        if HAS_EDT:
            e_bt = tl.load(write_idx_ptr + bt_off, mask=m_bt, other=0).to(tl.int64)
            edt = tl.load(edt_bias_ptr + h * E + e_bt, mask=m_bt, other=0.0).to(tl.float32)
            x = x + edt[:, None]

        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))
        g_val = -a_eff * sp
        tl.store(g_out_ptr + addr, g_val, mask=mask2)

    @triton.jit
    def _fused_routed_gk_decay_bwd_kernel(
        d_lin_ptr,
        dt_bias_ptr,
        a_log_ptr,
        edt_bias_ptr,
        write_idx_ptr,
        dg_ptr,
        dd_lin_ptr,
        ddt_part_ptr,
        da_part_ptr,
        dedt_ptr,
        BT_TOTAL,
        dt_scale,
        H: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        BT_BLK: tl.constexpr,
        BK: tl.constexpr,
        HAS_EDT: tl.constexpr,
        NEED_EDT_GRAD: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        bt_off = pid_t * BT_BLK + tl.arange(0, BT_BLK).to(tl.int64)
        k_off = tl.arange(0, BK)
        m_bt = bt_off < BT_TOTAL
        mk = k_off < K

        a_eff = tl.exp(tl.load(a_log_ptr + h).to(tl.float32)) * dt_scale
        dt_h = tl.load(dt_bias_ptr + h * K + k_off, mask=mk, other=0.0).to(tl.float32)

        addr = (bt_off[:, None] * H + h) * K + k_off[None, :]
        mask2 = m_bt[:, None] & mk[None, :]
        x = tl.load(d_lin_ptr + addr, mask=mask2, other=0.0).to(tl.float32) + dt_h[None, :]
        e_bt = tl.zeros((BT_BLK,), dtype=tl.int64)
        if HAS_EDT:
            e_bt = tl.load(write_idx_ptr + bt_off, mask=m_bt, other=0).to(tl.int64)
            edt = tl.load(edt_bias_ptr + h * E + e_bt, mask=m_bt, other=0.0).to(tl.float32)
            x = x + edt[:, None]

        dg = tl.load(dg_ptr + addr, mask=mask2, other=0.0).to(tl.float32)
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))
        sig = tl.sigmoid(x)
        g_val = -a_eff * sp
        dx = tl.where(mask2, (-a_eff * dg) * sig, 0.0)

        tl.store(dd_lin_ptr + addr, dx.to(dd_lin_ptr.dtype.element_ty), mask=mask2)
        ddt_k = tl.sum(dx, axis=0)
        tl.store(ddt_part_ptr + (pid_t * H + h) * K + k_off, ddt_k, mask=mk)
        da_val = tl.sum(tl.where(mask2, dg * g_val, 0.0))
        tl.store(da_part_ptr + pid_t * H + h, da_val)
        if HAS_EDT and NEED_EDT_GRAD:
            dx_bt = tl.sum(dx, axis=1)
            tl.atomic_add(dedt_ptr + h * E + e_bt, dx_bt, mask=m_bt)

    @triton.jit
    def _fused_sigmoid_mul_gate_fwd_kernel(
        x_ptr,
        gate_ptr,
        y_ptr,
        BT_TOTAL,
        scale,
        H: tl.constexpr,
        D: tl.constexpr,
        BT_BLK: tl.constexpr,
        BD: tl.constexpr,
        HAS_GATE: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        bt_off = pid_t * BT_BLK + tl.arange(0, BT_BLK).to(tl.int64)
        d_off = tl.arange(0, BD)
        m_bt = bt_off < BT_TOTAL
        md = d_off < D
        addr = (bt_off[:, None] * H + h) * D + d_off[None, :]
        mask2 = m_bt[:, None] & md[None, :]
        x = tl.load(x_ptr + addr, mask=mask2, other=0.0).to(tl.float32)
        s = tl.sigmoid(x)
        if HAS_GATE:
            g_bt = tl.load(gate_ptr + bt_off, mask=m_bt, other=0.0).to(tl.float32)
            y = s * (scale * g_bt[:, None])
        else:
            y = s * scale
        tl.store(y_ptr + addr, y.to(y_ptr.dtype.element_ty), mask=mask2)

    @triton.jit
    def _fused_sigmoid_mul_gate_bwd_kernel(
        x_ptr,
        gate_ptr,
        dy_ptr,
        dx_ptr,
        dgate_part_ptr,
        BT_TOTAL,
        scale,
        H: tl.constexpr,
        D: tl.constexpr,
        BT_BLK: tl.constexpr,
        BD: tl.constexpr,
        HAS_GATE: tl.constexpr,
        NEED_GATE_GRAD: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        bt_off = pid_t * BT_BLK + tl.arange(0, BT_BLK).to(tl.int64)
        d_off = tl.arange(0, BD)
        m_bt = bt_off < BT_TOTAL
        md = d_off < D
        addr = (bt_off[:, None] * H + h) * D + d_off[None, :]
        mask2 = m_bt[:, None] & md[None, :]
        x = tl.load(x_ptr + addr, mask=mask2, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + addr, mask=mask2, other=0.0).to(tl.float32)
        s = tl.sigmoid(x)
        if HAS_GATE:
            g_bt = tl.load(gate_ptr + bt_off, mask=m_bt, other=0.0).to(tl.float32)
            dx = dy * (scale * g_bt[:, None]) * s * (1.0 - s)
            if NEED_GATE_GRAD:
                dg = tl.sum(tl.where(mask2, dy * (scale * s), 0.0), axis=1)
                tl.store(dgate_part_ptr + bt_off * H + h, dg, mask=m_bt)
        else:
            dx = dy * scale * s * (1.0 - s)
        tl.store(dx_ptr + addr, dx.to(dx_ptr.dtype.element_ty), mask=mask2)


class _FusedRoutedGkDecayPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        d_lin: torch.Tensor,
        dt_bias: torch.Tensor,
        A_log: torch.Tensor,
        expert_dt_bias: torch.Tensor | None,
        write_idx: torch.Tensor,
        dt_scale: float,
    ) -> torch.Tensor:
        d_lin_c = d_lin.contiguous()
        dt_c = dt_bias.float().contiguous()
        a_c = A_log.float().contiguous()
        has_edt = expert_dt_bias is not None
        edt_c = expert_dt_bias.float().contiguous() if has_edt else a_c
        widx_c = write_idx.contiguous()
        B, T, H, K = d_lin_c.shape
        bt_total = B * T
        E = int(expert_dt_bias.shape[-1]) if has_edt else 1
        g_out = torch.empty((B, T, H, K), device=d_lin.device, dtype=torch.float32)
        bt_blk = 64
        bk = max(16, triton.next_power_of_2(K))
        grid = (triton.cdiv(bt_total, bt_blk), H)
        _fused_routed_gk_decay_fwd_kernel[grid](
            d_lin_c,
            dt_c,
            a_c,
            edt_c,
            widx_c,
            g_out,
            bt_total,
            float(dt_scale),
            H=H,
            K=K,
            E=E,
            BT_BLK=bt_blk,
            BK=bk,
            HAS_EDT=has_edt,
            num_warps=4,
        )
        ctx.save_for_backward(d_lin_c, dt_c, a_c, edt_c if has_edt else None, widx_c)
        ctx.has_edt = has_edt
        ctx.E = E
        ctx.dt_scale = float(dt_scale)
        ctx.dt_dtype = dt_bias.dtype
        ctx.a_dtype = A_log.dtype
        ctx.edt_dtype = expert_dt_bias.dtype if has_edt else torch.float32
        return g_out

    @staticmethod
    def backward(ctx, dg: torch.Tensor):
        d_lin_c, dt_c, a_c, edt_c, widx_c = ctx.saved_tensors
        B, T, H, K = d_lin_c.shape
        bt_total = B * T
        bt_blk = 64
        n_tiles = triton.cdiv(bt_total, bt_blk)
        bk = max(16, triton.next_power_of_2(K))
        dd_lin = torch.empty_like(d_lin_c)
        ddt_part = torch.empty((n_tiles, H, K), device=d_lin_c.device, dtype=torch.float32)
        da_part = torch.empty((n_tiles, H), device=d_lin_c.device, dtype=torch.float32)
        need_edt = bool(ctx.has_edt and ctx.needs_input_grad[3])
        dedt = torch.zeros((H, ctx.E), device=d_lin_c.device, dtype=torch.float32) if need_edt else a_c
        _fused_routed_gk_decay_bwd_kernel[(n_tiles, H)](
            d_lin_c,
            dt_c,
            a_c,
            edt_c if ctx.has_edt else a_c,
            widx_c,
            dg.contiguous(),
            dd_lin,
            ddt_part,
            da_part,
            dedt,
            bt_total,
            ctx.dt_scale,
            H=H,
            K=K,
            E=ctx.E,
            BT_BLK=bt_blk,
            BK=bk,
            HAS_EDT=ctx.has_edt,
            NEED_EDT_GRAD=need_edt,
            num_warps=4,
        )
        ddt = ddt_part.sum(dim=0).to(ctx.dt_dtype) if ctx.needs_input_grad[1] else None
        da = da_part.sum(dim=0).to(ctx.a_dtype) if ctx.needs_input_grad[2] else None
        dedt_out = dedt.to(ctx.edt_dtype) if need_edt else None
        return dd_lin if ctx.needs_input_grad[0] else None, ddt, da, dedt_out, None, None


def fused_routed_gk_decay_prep(
    d_lin: torch.Tensor,
    dt_bias: torch.Tensor,
    A_log: torch.Tensor,
    expert_dt_bias: torch.Tensor | None,
    write_idx: torch.Tensor,
    *,
    dt_scale: float = 1.0,
) -> torch.Tensor:
    """Fused key-channel log-decay ``-exp(A_log)*dt_scale * softplus(d_lin + dt_bias + edt_bias[write_idx])``."""
    if d_lin.is_cuda and triton is not None and d_lin.shape[-1] <= 256:
        return _FusedRoutedGkDecayPrepFn.apply(d_lin, dt_bias, A_log, expert_dt_bias, write_idx, float(dt_scale))
    A_eff = A_log.float().exp() * float(dt_scale)
    x = d_lin.float() + dt_bias.float()
    if expert_dt_bias is not None:
        B, T, H, _ = d_lin.shape
        edt_sel = expert_dt_bias.float().t().index_select(0, write_idx.reshape(-1).long()).view(B, T, H, 1)
        x = x + edt_sel
    return -A_eff.view(1, 1, -1, 1) * torch.nn.functional.softplus(x)


class _FusedSigmoidMulGateFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_raw: torch.Tensor,
        gate_bt: torch.Tensor | None,
        scale: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        x_c = x_raw.contiguous()
        has_gate = gate_bt is not None
        g_c = gate_bt.contiguous() if has_gate else x_c
        B, T, H, D = x_c.shape
        bt_total = B * T
        y = torch.empty((B, T, H, D), device=x_c.device, dtype=out_dtype)
        bt_blk = 64
        bd = max(16, triton.next_power_of_2(D))
        _fused_sigmoid_mul_gate_fwd_kernel[(triton.cdiv(bt_total, bt_blk), H)](
            x_c,
            g_c,
            y,
            bt_total,
            float(scale),
            H=H,
            D=D,
            BT_BLK=bt_blk,
            BD=bd,
            HAS_GATE=has_gate,
            num_warps=4,
        )
        ctx.save_for_backward(x_c, g_c if has_gate else None)
        ctx.has_gate = has_gate
        ctx.scale = float(scale)
        ctx.gate_dtype = gate_bt.dtype if has_gate else torch.float32
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, g_c = ctx.saved_tensors
        B, T, H, D = x_c.shape
        bt_total = B * T
        bt_blk = 64
        bd = max(16, triton.next_power_of_2(D))
        dx = torch.empty_like(x_c)
        need_dg = bool(ctx.has_gate and ctx.needs_input_grad[1])
        dg_part = torch.empty((bt_total, H), device=x_c.device, dtype=torch.float32) if need_dg else x_c
        _fused_sigmoid_mul_gate_bwd_kernel[(triton.cdiv(bt_total, bt_blk), H)](
            x_c,
            g_c if ctx.has_gate else x_c,
            dy.contiguous(),
            dx,
            dg_part,
            bt_total,
            ctx.scale,
            H=H,
            D=D,
            BT_BLK=bt_blk,
            BD=bd,
            HAS_GATE=ctx.has_gate,
            NEED_GATE_GRAD=need_dg,
            num_warps=4,
        )
        dgate = dg_part.sum(dim=-1).view(B, T).to(ctx.gate_dtype) if need_dg else None
        return dx if ctx.needs_input_grad[0] else None, dgate, None, None


def fused_sigmoid_mul_gate(
    x_raw: torch.Tensor,
    gate_bt: torch.Tensor | None = None,
    *,
    scale: float = 1.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fused ``sigmoid(x_raw.f32) * (scale * gate_bt)`` cast to ``out_dtype`` (default FP32)."""
    eff_dtype = torch.float32 if out_dtype is None else out_dtype
    if x_raw.is_cuda and triton is not None and x_raw.ndim == 4 and x_raw.shape[-1] <= 256:
        return _FusedSigmoidMulGateFn.apply(x_raw, gate_bt, float(scale), eff_dtype)
    y = torch.sigmoid(x_raw.float()) * float(scale)
    if gate_bt is not None:
        y = y * gate_bt.float().unsqueeze(-1).unsqueeze(-1)
    return y.to(eff_dtype)


__all__ = [
    "chunk_bwd_dhu_gk_write_only",
    "fused_routed_gk_decay_prep",
    "fused_sigmoid_mul_gate",
    "gather_compact_gk",
    "unpack_compact_gk",
    "write_only_gk_bwd",
    "write_only_gk_fwd",
]
