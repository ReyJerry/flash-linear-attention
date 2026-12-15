# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Fused in-place zero-copy Triton O(1) recurrent decode kernels for GDN and State MoE.

Eliminates full State Bank copying and multi-launch PyTorch overhead during
single-token autoregressive decoding:
- GDN: updates [B, H, K, V] in-place and computes readout in ONE kernel.
- State MoE: updates ONLY routed_state[b, h, write_idx[b]] and compact
  index_state[b, h, write_idx[b], :, :R] in-place (touching 1/E of the bank),
  computes all E dynamic scores from the tiny contiguous index_state (16 KB/head),
  and reads ONLY the k_t active experts (supporting both fixed-K and Adaptive-K).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _triton_gdn_single_step_inplace_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        state_ptr,
        out_ptr,
        scale,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        v_tile = tl.program_id(1).to(tl.int64)
        k_off = tl.arange(0, BK)
        v_off = v_tile * BV + tl.arange(0, BV)
        mk = k_off < K
        mv = v_off < V
        mkv = mk[:, None] & mv[None, :]

        q_k = tl.load(q_ptr + bh * K + k_off, mask=mk, other=0.0).to(tl.float32)
        k_k = tl.load(k_ptr + bh * K + k_off, mask=mk, other=0.0).to(tl.float32)
        v_v = tl.load(v_ptr + bh * V + v_off, mask=mv, other=0.0).to(tl.float32)
        g_val = tl.load(g_ptr + bh).to(tl.float32)
        b_val = tl.load(beta_ptr + bh).to(tl.float32)

        s_addr = bh * K * V + k_off[:, None] * V + v_off[None, :]
        s = tl.load(state_ptr + s_addr, mask=mkv, other=0.0).to(tl.float32)
        p = s * tl.exp(g_val)
        kv_mem = tl.sum(p * k_k[:, None], axis=0)
        u = b_val * (v_v - kv_mem)
        s_new = p + k_k[:, None] * u[None, :]
        tl.store(state_ptr + s_addr, s_new, mask=mkv)
        out_v = tl.sum(s_new * q_k[:, None], axis=0) * scale
        tl.store(out_ptr + bh * V + v_off, out_v.to(out_ptr.dtype.element_ty), mask=mv)

    @triton.jit
    def _triton_state_moe_inplace_write_kernel(
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        write_idx_ptr,
        routed_state_ptr,
        index_state_ptr,
        written_mask_ptr,
        H: tl.constexpr,
        E: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        R: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        HAS_INDEX_STATE: tl.constexpr,
        HAS_WRITTEN_MASK: tl.constexpr,
        V_PREGATED: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        v_tile = tl.program_id(1).to(tl.int64)
        b = bh // H
        w_e = tl.load(write_idx_ptr + b).to(tl.int64)
        k_off = tl.arange(0, BK)
        v_off = v_tile * BV + tl.arange(0, BV)
        mk = k_off < K
        mv = v_off < V
        mkv = mk[:, None] & mv[None, :]

        k_k = tl.load(k_ptr + bh * K + k_off, mask=mk, other=0.0).to(tl.float32)
        v_v = tl.load(v_ptr + bh * V + v_off, mask=mv, other=0.0).to(tl.float32)
        g_val = tl.load(g_ptr + bh).to(tl.float32)
        b_val = tl.load(beta_ptr + bh).to(tl.float32)

        s_base = (bh * E + w_e) * K * V
        s_addr = s_base + k_off[:, None] * V + v_off[None, :]
        s = tl.load(routed_state_ptr + s_addr, mask=mkv, other=0.0).to(tl.float32)
        p = s * tl.exp(g_val)
        kv_mem = tl.sum(p * k_k[:, None], axis=0)
        if V_PREGATED:
            u = v_v - b_val * kv_mem
        else:
            u = b_val * (v_v - kv_mem)
        s_new = p + k_k[:, None] * u[None, :]
        tl.store(routed_state_ptr + s_addr, s_new, mask=mkv)
        if HAS_INDEX_STATE and v_tile == 0:
            # Store first R value channels into compact contiguous index_state [B, H, E, K, R]
            mr = mk[:, None] & (v_off[None, :] < R)
            z_base = (bh * E + w_e) * K * R
            tl.store(index_state_ptr + z_base + k_off[:, None] * R + v_off[None, :], s_new, mask=mr)
        if HAS_WRITTEN_MASK and v_tile == 0 and (bh % H) == 0:
            tl.store(written_mask_ptr + b * E + w_e, 1)

    @triton.jit
    def _triton_state_moe_decode_static_and_index_kernel(
        q_ptr,
        addr_ptr,
        ip_ptr,
        index_state_ptr,
        static_out_ptr,
        dyn_raw_ptr,
        route_scale,
        stride_qb,
        stride_qh,
        H: tl.constexpr,
        E: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
        ADDR_3D: tl.constexpr,
        IP_3D: tl.constexpr,
    ):
        """Fused head-parallel single-launch static score + index projection + compact index scan for O(1) decode."""
        bh = tl.program_id(0).to(tl.int64)
        e = tl.program_id(1).to(tl.int64)
        b = bh // H
        h_i = bh % H
        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        mk = k_off < K
        mr = r_off < R
        mkr = mk[:, None] & mr[None, :]

        # Head 0 per (b, e) computes static_out[b, e] while ALL (b, h, e) CTAs run dynamic index scan in parallel
        if h_i == 0:
            h_off = tl.arange(0, BH)
            mh = h_off < H
            mhk = mh[:, None] & mk[None, :]
            q_hk = tl.load(
                q_ptr + b * stride_qb + h_off[:, None] * stride_qh + k_off[None, :],
                mask=mhk,
                other=0.0,
            ).to(tl.float32)
            if ADDR_3D:
                a_hk = tl.load(addr_ptr + (h_off[:, None] * E + e) * K + k_off[None, :], mask=mhk, other=0.0).to(tl.float32)
                st = tl.sum(tl.where(mhk, q_hk * a_hk, 0.0)) * (route_scale / H)
            else:
                a_k = tl.load(addr_ptr + e * K + k_off, mask=mk, other=0.0).to(tl.float32)
                q_mean = tl.sum(tl.where(mhk, q_hk, 0.0), axis=0) / H
                st = tl.sum(tl.where(mk, q_mean * a_k, 0.0)) * route_scale
            tl.store(static_out_ptr + b * E + e, st)

        q_k = tl.load(q_ptr + b * stride_qb + h_i * stride_qh + k_off, mask=mk, other=0.0).to(tl.float32)
        if IP_3D:
            ip_use = tl.load(ip_ptr + (h_i * K + k_off[:, None]) * R + r_off[None, :], mask=mkr, other=0.0).to(tl.float32)
        else:
            ip_use = tl.load(ip_ptr + k_off[:, None] * R + r_off[None, :], mask=mkr, other=0.0).to(tl.float32)
        m_r = tl.sum(q_k[:, None] * ip_use, axis=0)
        z_base = (bh * E + e) * K * R
        z_kr = tl.load(index_state_ptr + z_base + k_off[:, None] * R + r_off[None, :], mask=mkr, other=0.0).to(tl.float32)
        zm_k = tl.sum(z_kr * m_r[None, :], axis=1)
        dyn_val = tl.sum(q_k * zm_k, axis=0)
        tl.store(dyn_raw_ptr + bh * E + e, dyn_val)

    @triton.jit
    def _triton_state_moe_index_score_kernel(
        q_ptr,
        m_ptr,
        index_state_ptr,
        dyn_raw_ptr,
        E: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        e = tl.program_id(1).to(tl.int64)
        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        mk = k_off < K
        mr = r_off < R
        mkr = mk[:, None] & mr[None, :]

        q_k = tl.load(q_ptr + bh * K + k_off, mask=mk, other=0.0).to(tl.float32)
        m_r = tl.load(m_ptr + bh * R + r_off, mask=mr, other=0.0).to(tl.float32)
        z_base = (bh * E + e) * K * R
        z = tl.load(index_state_ptr + z_base + k_off[:, None] * R + r_off[None, :], mask=mkr, other=0.0).to(tl.float32)
        zm = tl.sum(z * m_r[None, :], axis=1)
        score = tl.sum(q_k * zm, axis=0)
        tl.store(dyn_raw_ptr + bh * E + e, score)

    @triton.jit
    def _triton_state_moe_sparse_read_kernel(
        q_ptr,
        routed_state_ptr,
        read_idx_ptr,
        read_weight_ptr,
        out_ptr,
        scale,
        stride_qb,
        stride_qh,
        stride_ob,
        stride_oh,
        H: tl.constexpr,
        E: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        KR: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        v_tile = tl.program_id(1).to(tl.int64)
        b = bh // H
        h_i = bh % H
        k_off = tl.arange(0, BK)
        v_off = v_tile * BV + tl.arange(0, BV)
        mk = k_off < K
        mv = v_off < V
        mkv = mk[:, None] & mv[None, :]

        q_k = tl.load(q_ptr + b * stride_qb + h_i * stride_qh + k_off, mask=mk, other=0.0).to(tl.float32)
        out_acc = tl.zeros((BV,), dtype=tl.float32)
        for r in tl.static_range(KR):
            e_r = tl.load(read_idx_ptr + b * KR + r).to(tl.int64)
            if e_r >= 0:
                w_r = tl.load(read_weight_ptr + b * KR + r).to(tl.float32)
                s_base = (bh * E + e_r) * K * V
                s = tl.load(routed_state_ptr + s_base + k_off[:, None] * V + v_off[None, :], mask=mkv, other=0.0).to(tl.float32)
                out_acc += w_r * tl.sum(s * q_k[:, None], axis=0)
        out_acc = out_acc * scale
        tl.store(out_ptr + b * stride_ob + h_i * stride_oh + v_off, out_acc.to(out_ptr.dtype.element_ty), mask=mv)


def triton_gdn_single_step_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place fused Triton single-step GDN recurrence on [B, 1, H, K/V]."""
    batch, length, heads, key_dim = q.shape
    if length != 1:
        raise ValueError(f"triton_gdn_single_step_inplace expects length==1, got {length}")
    value_dim = v.shape[-1]
    if scale is None:
        scale = key_dim**-0.5
    if state is None:
        s_f = torch.zeros((batch, heads, key_dim, value_dim), device=q.device, dtype=torch.float32)
    else:
        s_f = state if (state.dtype == torch.float32 and state.is_contiguous()) else state.float().contiguous()
    out = torch.empty((batch, 1, heads, value_dim), device=q.device, dtype=v.dtype)
    bk = max(16, triton.next_power_of_2(key_dim))
    bv = min(64, max(16, triton.next_power_of_2(value_dim)))
    nv = triton.cdiv(value_dim, bv)
    _triton_gdn_single_step_inplace_kernel[(batch * heads, nv)](
        q[:, 0].contiguous(),
        k[:, 0].contiguous(),
        v[:, 0].contiguous(),
        g[:, 0].contiguous(),
        beta[:, 0].contiguous(),
        s_f,
        out[:, 0],
        float(scale),
        H=heads,
        K=key_dim,
        V=value_dim,
        BK=bk,
        BV=bv,
        num_warps=4,
    )
    return out, s_f


def triton_state_moe_inplace_write_update(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    routed_state: torch.Tensor,
    index_state: torch.Tensor | None = None,
    written_mask: torch.Tensor | None = None,
    *,
    v_pregated: bool = False,
) -> None:
    """In-place update of ONLY the 1 written expert in routed_state, compact index_state, and optional written_mask."""
    batch, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    num_experts = routed_state.shape[2]
    has_idx = index_state is not None
    index_dim = int(index_state.shape[-1]) if has_idx else 1
    has_wm = written_mask is not None
    wm_ptr = (
        written_mask.view(torch.int8) if (has_wm and written_mask.dtype == torch.bool) else written_mask
    ) if has_wm else write_idx
    bk = max(16, triton.next_power_of_2(key_dim))
    bv = min(64, max(16, triton.next_power_of_2(value_dim)))
    nv = triton.cdiv(value_dim, bv)
    _triton_state_moe_inplace_write_kernel[(batch * heads, nv)](
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.contiguous(),
        (write_idx if write_idx.dtype == torch.int32 else write_idx.to(torch.int32)).contiguous(),
        routed_state,
        index_state if has_idx else routed_state,
        wm_ptr,
        H=heads,
        E=num_experts,
        K=key_dim,
        V=value_dim,
        R=index_dim,
        BK=bk,
        BV=bv,
        HAS_INDEX_STATE=has_idx,
        HAS_WRITTEN_MASK=has_wm,
        V_PREGATED=bool(v_pregated),
        num_warps=4,
    )


def triton_state_moe_decode_static_and_index(
    q: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    index_state: torch.Tensor,
    *,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused static score [B, 1, E] + raw dynamic score [B, 1, H, E] for O(1) decode."""
    batch, heads, key_dim = q.shape
    num_experts = index_state.shape[2]
    index_dim = index_state.shape[-1]
    static_out = torch.empty((batch, 1, num_experts), device=q.device, dtype=torch.float32)
    dyn_raw = torch.empty((batch, 1, heads, num_experts), device=q.device, dtype=torch.float32)
    bh = max(2, triton.next_power_of_2(heads))
    bk = max(16, triton.next_power_of_2(key_dim))
    br = max(4, triton.next_power_of_2(index_dim))
    q_use = q if q.stride(-1) == 1 else q.contiguous()
    addr_use = address if address.is_contiguous() else address.contiguous()
    ip_use = index_proj if index_proj.is_contiguous() else index_proj.contiguous()
    _triton_state_moe_decode_static_and_index_kernel[(batch * heads, num_experts)](
        q_use,
        addr_use,
        ip_use,
        index_state,
        static_out,
        dyn_raw,
        float(route_scale),
        q_use.stride(0),
        q_use.stride(1),
        H=heads,
        E=num_experts,
        K=key_dim,
        R=index_dim,
        BH=bh,
        BK=bk,
        BR=br,
        ADDR_3D=(addr_use.ndim == 3),
        IP_3D=(ip_use.ndim == 3),
        num_warps=2,
    )
    return static_out, dyn_raw


def triton_state_moe_index_score(
    q: torch.Tensor,
    m: torch.Tensor,
    index_state: torch.Tensor,
) -> torch.Tensor:
    """Compute exact dynamic raw scores [B, 1, H, E] from compact contiguous index_state [B, H, E, K, R]."""
    batch, heads, key_dim = q.shape
    num_experts = index_state.shape[2]
    index_dim = index_state.shape[-1]
    dyn_raw = torch.empty((batch, 1, heads, num_experts), device=q.device, dtype=torch.float32)
    bk = max(16, triton.next_power_of_2(key_dim))
    br = max(4, triton.next_power_of_2(index_dim))
    _triton_state_moe_index_score_kernel[(batch * heads, num_experts)](
        q.contiguous(),
        m.contiguous(),
        index_state,
        dyn_raw,
        E=num_experts,
        K=key_dim,
        R=index_dim,
        BK=bk,
        BR=br,
        num_warps=2,
    )
    return dyn_raw


def triton_state_moe_sparse_read(
    q: torch.Tensor,
    routed_state: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    *,
    scale: float,
    out_dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read ONLY the active k_t experts (skipping read_idx < 0) into ``[B, 1, H, V]`` (or preallocated ``out``)."""
    batch, heads, key_dim = q.shape
    num_experts = routed_state.shape[2]
    value_dim = routed_state.shape[-1]
    kr = int(read_idx.shape[-1])
    if out is None:
        out_ret = torch.empty((batch, 1, heads, value_dim), device=q.device, dtype=out_dtype)
        out_3d = out_ret[:, 0]
    else:
        out_ret = out
        out_3d = out[:, 0] if out.ndim == 4 else out
    q_use = q if q.stride(-1) == 1 else q.contiguous()
    ridx_use = read_idx if (read_idx.dtype == torch.int32 and read_idx.is_contiguous()) else read_idx.to(torch.int32).contiguous()
    rw_use = read_weight if (read_weight.dtype == torch.float32 and read_weight.is_contiguous()) else read_weight.float().contiguous()
    bk = max(16, triton.next_power_of_2(key_dim))
    # BV=32 doubles CTA parallelism across Hopper SMs on single-token decode (B=1)
    bv = 32 if (batch <= 4 and value_dim >= 64) else min(64, max(16, triton.next_power_of_2(value_dim)))
    nv = triton.cdiv(value_dim, bv)
    _triton_state_moe_sparse_read_kernel[(batch * heads, nv)](
        q_use,
        routed_state,
        ridx_use,
        rw_use,
        out_3d,
        float(scale),
        q_use.stride(0),
        q_use.stride(1),
        out_3d.stride(0),
        out_3d.stride(1),
        H=heads,
        E=num_experts,
        K=key_dim,
        V=value_dim,
        KR=kr,
        BK=bk,
        BV=bv,
        num_warps=4,
    )
    return out_ret


__all__ = [
    "triton_gdn_single_step_inplace",
    "triton_state_moe_inplace_write_update",
    "triton_state_moe_decode_static_and_index",
    "triton_state_moe_index_score",
    "triton_state_moe_sparse_read",
]
