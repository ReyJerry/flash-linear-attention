# Copyright (c) 2026, State MoE Round 3 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""In-place zero-copy Triton O(1) recurrent decode kernels for KDA, GDN2, and State MoE (gk).

Provides single-token autoregressive decode updates without copying the State Bank:
  - ``triton_kda_single_step_inplace``: Shared KDA (or KDA-EW) state ``[B, H, K, V]``.
  - ``triton_gdn2_single_step_inplace``: Shared GDN2 state ``[B, H, K, V]``.
  - ``triton_state_moe_gk_inplace_write_update``: Selected-only in-place update of
    ``routed_state[b, h, w_e]`` and ``index_state[b, h, w_e, :, :R]`` for both
    ``mode="kda_ew"`` and ``mode="gdn2"``.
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
    def _triton_gk_single_step_inplace_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        b_ptr,
        w_ptr,
        state_ptr,
        out_ptr,
        scale,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        B_IS_VEC_K: tl.constexpr,
        W_IS_VEC_V: tl.constexpr,
        HAS_DECOUPLED_W: tl.constexpr,
    ):
        """Fused in-place single-step update + readout for Shared KDA, KDA-EW, and GDN2."""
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
        g_k = tl.load(g_ptr + bh * K + k_off, mask=mk, other=0.0).to(tl.float32)

        s_addr = bh * (K * V) + k_off[:, None] * V + v_off[None, :]
        s = tl.load(state_ptr + s_addr, mask=mkv, other=0.0).to(tl.float32)
        p = s * tl.exp(g_k)[:, None]

        if B_IS_VEC_K:
            b_k = tl.load(b_ptr + bh * K + k_off, mask=mk, other=0.0).to(tl.float32)
            kv_mem = tl.sum(p * (b_k * k_k)[:, None], axis=0)
            if W_IS_VEC_V:
                w_v = tl.load(w_ptr + bh * V + v_off, mask=mv, other=0.0).to(tl.float32)
                u = w_v * v_v - kv_mem
            else:
                w_h = tl.load(w_ptr + bh).to(tl.float32)
                u = w_h * v_v - kv_mem
        else:
            b_h = tl.load(b_ptr + bh).to(tl.float32)
            kv_mem = tl.sum(p * k_k[:, None], axis=0)
            if HAS_DECOUPLED_W:
                if W_IS_VEC_V:
                    w_v = tl.load(w_ptr + bh * V + v_off, mask=mv, other=0.0).to(tl.float32)
                    u = w_v * v_v - b_h * kv_mem
                else:
                    w_h = tl.load(w_ptr + bh).to(tl.float32)
                    u = w_h * v_v - b_h * kv_mem
            else:
                u = b_h * (v_v - kv_mem)

        s_new = p + k_k[:, None] * u[None, :]
        tl.store(state_ptr + s_addr, s_new, mask=mkv)
        out_v = tl.sum(s_new * q_k[:, None], axis=0) * scale
        tl.store(out_ptr + bh * V + v_off, out_v.to(out_ptr.dtype.element_ty), mask=mv)

    @triton.jit
    def _triton_state_moe_gk_inplace_write_kernel(
        k_ptr,
        v_ptr,
        g_ptr,
        b_ptr,
        w_ptr,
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
        B_IS_VEC_K: tl.constexpr,
        W_IS_VEC_V: tl.constexpr,
        HAS_INDEX_STATE: tl.constexpr,
        HAS_WRITTEN_MASK: tl.constexpr,
    ):
        """Selected-only in-place write update for Routed KDA-EW and Routed GDN2."""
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
        g_k = tl.load(g_ptr + bh * K + k_off, mask=mk, other=0.0).to(tl.float32)

        s_base = (bh * E + w_e) * (K * V)
        s_addr = s_base + k_off[:, None] * V + v_off[None, :]
        s = tl.load(routed_state_ptr + s_addr, mask=mkv, other=0.0).to(tl.float32)
        p = s * tl.exp(g_k)[:, None]

        if B_IS_VEC_K:
            b_k = tl.load(b_ptr + bh * K + k_off, mask=mk, other=0.0).to(tl.float32)
            kv_mem = tl.sum(p * (b_k * k_k)[:, None], axis=0)
            if W_IS_VEC_V:
                w_v = tl.load(w_ptr + bh * V + v_off, mask=mv, other=0.0).to(tl.float32)
                u = w_v * v_v - kv_mem
            else:
                w_h = tl.load(w_ptr + bh).to(tl.float32)
                u = w_h * v_v - kv_mem
        else:
            b_h = tl.load(b_ptr + bh).to(tl.float32)
            kv_mem = tl.sum(p * k_k[:, None], axis=0)
            if W_IS_VEC_V:
                w_v = tl.load(w_ptr + bh * V + v_off, mask=mv, other=0.0).to(tl.float32)
                u = w_v * v_v - b_h * kv_mem
            else:
                w_h = tl.load(w_ptr + bh).to(tl.float32)
                u = w_h * v_v - b_h * kv_mem

        s_new = p + k_k[:, None] * u[None, :]
        tl.store(routed_state_ptr + s_addr, s_new, mask=mkv)

        if HAS_INDEX_STATE and v_tile == 0:
            mr = mk[:, None] & (v_off[None, :] < R)
            z_base = (bh * E + w_e) * (K * R)
            tl.store(index_state_ptr + z_base + k_off[:, None] * R + v_off[None, :], s_new, mask=mr)
        if HAS_WRITTEN_MASK and v_tile == 0 and (bh % H) == 0:
            tl.store(written_mask_ptr + b * E + w_e, 1)

    @triton.jit
    def _triton_ds_decode_write_route_kernel(
        k_ptr,
        route_keys_ptr,
        router_bias_ptr,
        addr_out_ptr,
        write_idx_ptr,
        write_gate_ptr,
        w_scale_ptr,
        route_scale,
        write_gate_scale,
        stride_kb,
        stride_kh,
        H: tl.constexpr,
        E: tl.constexpr,
        K: tl.constexpr,
        BH: tl.constexpr,
        BE: tl.constexpr,
        BK: tl.constexpr,
        USE_BIAS: tl.constexpr,
        WG_MODE: tl.constexpr,
        ROUTED_NEG_EIG: tl.constexpr,
    ):
        """Fused single-token write routing: route_key L2-norm + mean-K logits + bias + argmax + write_gate."""
        b = tl.program_id(0).to(tl.int64)
        h_off = tl.arange(0, BH)
        e_off = tl.arange(0, BE)
        k_off = tl.arange(0, BK)
        mh = h_off < H
        me = e_off < E
        mk = k_off < K
        mhk = mh[:, None] & mk[None, :]
        mek = me[:, None] & mk[None, :]

        k_hk = tl.load(
            k_ptr + b * stride_kb + h_off[:, None] * stride_kh + k_off[None, :],
            mask=mhk,
            other=0.0,
        ).to(tl.float32)
        k_mean = tl.sum(k_hk, axis=0) / H

        rk = tl.load(route_keys_ptr + e_off[:, None] * K + k_off[None, :], mask=mek, other=0.0).to(tl.float32)
        rk_norm = tl.maximum(tl.sqrt(tl.sum(rk * rk, axis=1)), 1e-6)
        addr_n = tl.where(mek, rk / rk_norm[:, None], 0.0)
        if b == 0:
            tl.store(addr_out_ptr + e_off[:, None] * K + k_off[None, :], addr_n, mask=mek)

        raw_l = tl.sum(addr_n * k_mean[None, :], axis=1) * route_scale
        if USE_BIAS:
            mean_l = tl.sum(tl.where(me, raw_l, 0.0), axis=0) / E
            diff_l = tl.where(me, raw_l - mean_l, 0.0)
            std_l = tl.maximum(tl.sqrt(tl.sum(diff_l * diff_l, axis=0) / E), 1e-4)
            rb = tl.load(router_bias_ptr + e_off, mask=me, other=0.0).to(tl.float32)
            sel_l = (raw_l - mean_l) / std_l + rb
        else:
            sel_l = raw_l

        sel_tb = tl.where(me, sel_l - 1e-7 * e_off.to(tl.float32), -1e30)
        w_idx = tl.argmax(sel_tb, axis=0).to(tl.int32)

        raw_m = tl.where(me, raw_l, -1e30)
        max_l = tl.max(raw_m, axis=0)
        ex = tl.where(me, tl.exp(raw_m - max_l), 0.0)
        probs = ex / tl.sum(ex, axis=0)
        is_w = me & (e_off == w_idx)
        p_sel = tl.sum(tl.where(is_w, probs, 0.0), axis=0)
        sel_raw = tl.sum(tl.where(is_w, raw_l, 0.0), axis=0)

        if WG_MODE == 0:
            wg = 1.0
        elif WG_MODE == 1:
            wg = tl.sigmoid(sel_raw)
        elif WG_MODE == 2:
            sp = p_sel * E
            wg = sp / (1.0 + sp)
        elif WG_MODE == 3:
            sp = p_sel * E
            wg = (2.0 * sp) / (1.0 + sp)
        else:
            sp = p_sel * E
            wg = 1.0 + sp / (1.0 + sp)

        wg = wg * write_gate_scale
        ws = (0.5 * wg) if ROUTED_NEG_EIG else wg

        tl.store(write_idx_ptr + b, w_idx)
        tl.store(write_gate_ptr + b, wg)
        tl.store(w_scale_ptr + b, ws)

    @triton.jit
    def _triton_ds_shared_step_fused_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        d_raw_ptr,
        dt_bias_ptr,
        a_log_ptr,
        b_raw_ptr,
        w_raw_ptr,
        state_ptr,
        out_ptr,
        scale,
        dt_scale,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kh,
        stride_vb,
        stride_vh,
        stride_db,
        stride_dh,
        stride_bb,
        stride_bh,
        stride_wb,
        stride_wh,
        stride_ob,
        stride_oh,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        G_IS_VEC_K: tl.constexpr,
        B_IS_VEC_K: tl.constexpr,
        W_IS_VEC_V: tl.constexpr,
        HAS_DECOUPLED_W: tl.constexpr,
        ALLOW_NEG_EIG: tl.constexpr,
    ):
        """Fused single-step Shared GDN/KDA/GDN2 decode: raw gates + softplus/sigmoid + in-place state + direct output."""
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
        k_k = tl.load(k_ptr + b * stride_kb + h_i * stride_kh + k_off, mask=mk, other=0.0).to(tl.float32)
        v_v = tl.load(v_ptr + b * stride_vb + h_i * stride_vh + v_off, mask=mv, other=0.0).to(tl.float32)
        a_val = tl.exp(tl.load(a_log_ptr + h_i).to(tl.float32)) * dt_scale

        s_addr = bh * (K * V) + k_off[:, None] * V + v_off[None, :]
        s = tl.load(state_ptr + s_addr, mask=mkv, other=0.0).to(tl.float32)

        if G_IS_VEC_K:
            d_k = tl.load(d_raw_ptr + b * stride_db + h_i * stride_dh + k_off, mask=mk, other=0.0).to(tl.float32)
            dt_k = tl.load(dt_bias_ptr + h_i * K + k_off, mask=mk, other=0.0).to(tl.float32)
            x_g = d_k + dt_k
            sp_g = tl.where(x_g > 20.0, x_g, tl.log(1.0 + tl.exp(tl.minimum(x_g, 20.0))))
            p = s * tl.exp(-a_val * sp_g)[:, None]
        else:
            d_h = tl.load(d_raw_ptr + b * stride_db + h_i * stride_dh).to(tl.float32)
            dt_h = tl.load(dt_bias_ptr + h_i).to(tl.float32)
            x_g = d_h + dt_h
            sp_g = tl.where(x_g > 20.0, x_g, tl.log(1.0 + tl.exp(tl.minimum(x_g, 20.0))))
            p = s * tl.exp(-a_val * sp_g)

        neg_mult = 2.0 if ALLOW_NEG_EIG else 1.0
        if B_IS_VEC_K:
            b_k = tl.sigmoid(tl.load(b_raw_ptr + b * stride_bb + h_i * stride_bh + k_off, mask=mk, other=0.0).to(tl.float32)) * neg_mult
            kv_mem = tl.sum(p * (b_k * k_k)[:, None], axis=0)
            if W_IS_VEC_V:
                w_v = tl.sigmoid(tl.load(w_raw_ptr + b * stride_wb + h_i * stride_wh + v_off, mask=mv, other=0.0).to(tl.float32))
                u = w_v * v_v - kv_mem
            else:
                w_h = tl.sigmoid(tl.load(w_raw_ptr + b * stride_wb + h_i * stride_wh).to(tl.float32))
                u = w_h * v_v - kv_mem
        else:
            b_h = tl.sigmoid(tl.load(b_raw_ptr + b * stride_bb + h_i * stride_bh).to(tl.float32)) * neg_mult
            kv_mem = tl.sum(p * k_k[:, None], axis=0)
            if HAS_DECOUPLED_W:
                if W_IS_VEC_V:
                    w_v = tl.sigmoid(tl.load(w_raw_ptr + b * stride_wb + h_i * stride_wh + v_off, mask=mv, other=0.0).to(tl.float32))
                    u = w_v * v_v - b_h * kv_mem
                else:
                    w_h = tl.sigmoid(tl.load(w_raw_ptr + b * stride_wb + h_i * stride_wh).to(tl.float32))
                    u = w_h * v_v - b_h * kv_mem
            else:
                u = b_h * (v_v - kv_mem)

        s_new = p + k_k[:, None] * u[None, :]
        tl.store(state_ptr + s_addr, s_new, mask=mkv)
        out_v = tl.sum(s_new * q_k[:, None], axis=0) * scale
        tl.store(out_ptr + b * stride_ob + h_i * stride_oh + v_off, out_v.to(out_ptr.dtype.element_ty), mask=mv)

    @triton.jit
    def _triton_ds_routed_write_fused_kernel(
        k_ptr,
        v_ptr,
        d_raw_ptr,
        dt_bias_ptr,
        a_log_ptr,
        expert_dt_bias_ptr,
        b_raw_ptr,
        w_raw_ptr,
        write_idx_ptr,
        write_gate_ptr,
        w_scale_ptr,
        routed_state_ptr,
        index_state_ptr,
        written_mask_ptr,
        dt_scale,
        stride_kb,
        stride_kh,
        stride_vb,
        stride_vh,
        stride_db,
        stride_dh,
        stride_bb,
        stride_bh,
        stride_wb,
        stride_wh,
        H: tl.constexpr,
        E: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        R: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        G_IS_VEC_K: tl.constexpr,
        B_IS_VEC_K: tl.constexpr,
        W_IS_VEC_V: tl.constexpr,
        HAS_EXPERT_DT_BIAS: tl.constexpr,
        HAS_INDEX_STATE: tl.constexpr,
        HAS_WRITTEN_MASK: tl.constexpr,
    ):
        """Fused selected-only in-place Routed write update for GDN-EW, KDA-EW, and GDN2 (raw gates -> state + index)."""
        bh = tl.program_id(0).to(tl.int64)
        v_tile = tl.program_id(1).to(tl.int64)
        b = bh // H
        h_i = bh % H
        w_e = tl.load(write_idx_ptr + b).to(tl.int64)
        wg = tl.load(write_gate_ptr + b).to(tl.float32)
        ws = tl.load(w_scale_ptr + b).to(tl.float32)
        k_off = tl.arange(0, BK)
        v_off = v_tile * BV + tl.arange(0, BV)
        mk = k_off < K
        mv = v_off < V
        mkv = mk[:, None] & mv[None, :]

        k_k = tl.load(k_ptr + b * stride_kb + h_i * stride_kh + k_off, mask=mk, other=0.0).to(tl.float32)
        v_v = tl.load(v_ptr + b * stride_vb + h_i * stride_vh + v_off, mask=mv, other=0.0).to(tl.float32)
        a_val = tl.exp(tl.load(a_log_ptr + h_i).to(tl.float32)) * dt_scale
        edt = tl.load(expert_dt_bias_ptr + h_i * E + w_e).to(tl.float32) if HAS_EXPERT_DT_BIAS else 0.0

        s_base = (bh * E + w_e) * (K * V)
        s_addr = s_base + k_off[:, None] * V + v_off[None, :]
        s = tl.load(routed_state_ptr + s_addr, mask=mkv, other=0.0).to(tl.float32)

        if G_IS_VEC_K:
            d_k = tl.load(d_raw_ptr + b * stride_db + h_i * stride_dh + k_off, mask=mk, other=0.0).to(tl.float32)
            dt_k = tl.load(dt_bias_ptr + h_i * K + k_off, mask=mk, other=0.0).to(tl.float32)
            x_g = d_k + dt_k + edt
            sp_g = tl.where(x_g > 20.0, x_g, tl.log(1.0 + tl.exp(tl.minimum(x_g, 20.0))))
            p = s * tl.exp(-a_val * sp_g)[:, None]
        else:
            d_h = tl.load(d_raw_ptr + b * stride_db + h_i * stride_dh).to(tl.float32)
            dt_h = tl.load(dt_bias_ptr + h_i).to(tl.float32)
            x_g = d_h + dt_h + edt
            sp_g = tl.where(x_g > 20.0, x_g, tl.log(1.0 + tl.exp(tl.minimum(x_g, 20.0))))
            p = s * tl.exp(-a_val * sp_g)

        if B_IS_VEC_K:
            b_k = tl.sigmoid(tl.load(b_raw_ptr + b * stride_bb + h_i * stride_bh + k_off, mask=mk, other=0.0).to(tl.float32)) * wg
            kv_mem = tl.sum(p * (b_k * k_k)[:, None], axis=0)
            if W_IS_VEC_V:
                w_v = tl.sigmoid(tl.load(w_raw_ptr + b * stride_wb + h_i * stride_wh + v_off, mask=mv, other=0.0).to(tl.float32)) * ws
                u = w_v * v_v - kv_mem
            else:
                w_h = tl.sigmoid(tl.load(w_raw_ptr + b * stride_wb + h_i * stride_wh).to(tl.float32)) * ws
                u = w_h * v_v - kv_mem
        else:
            b_h = tl.sigmoid(tl.load(b_raw_ptr + b * stride_bb + h_i * stride_bh).to(tl.float32)) * wg
            kv_mem = tl.sum(p * k_k[:, None], axis=0)
            if W_IS_VEC_V:
                w_v = tl.sigmoid(tl.load(w_raw_ptr + b * stride_wb + h_i * stride_wh + v_off, mask=mv, other=0.0).to(tl.float32)) * ws
                u = w_v * v_v - b_h * kv_mem
            else:
                w_h = tl.sigmoid(tl.load(w_raw_ptr + b * stride_wb + h_i * stride_wh).to(tl.float32)) * ws
                u = w_h * v_v - b_h * kv_mem

        s_new = p + k_k[:, None] * u[None, :]
        tl.store(routed_state_ptr + s_addr, s_new, mask=mkv)

        if HAS_INDEX_STATE and v_tile == 0:
            mr = mk[:, None] & (v_off[None, :] < R)
            z_base = (bh * E + w_e) * (K * R)
            tl.store(index_state_ptr + z_base + k_off[:, None] * R + v_off[None, :], s_new, mask=mr)
        if HAS_WRITTEN_MASK and v_tile == 0 and h_i == 0:
            tl.store(written_mask_ptr + b * E + w_e, 1)


def triton_kda_single_step_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_k: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None,
    *,
    w_write: torch.Tensor | None = None,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place fused Triton single-step KDA (or KDA-EW) recurrence on ``[B, 1, H, K/V]``."""
    batch, length, heads, key_dim = q.shape
    if length != 1:
        raise ValueError(f"triton_kda_single_step_inplace expects length==1, got {length}")
    value_dim = v.shape[-1]
    if scale is None:
        scale = key_dim**-0.5
    if state is None:
        s_f = torch.zeros((batch, heads, key_dim, value_dim), device=q.device, dtype=torch.float32)
    else:
        s_f = state if (state.dtype == torch.float32 and state.is_contiguous()) else state.float().contiguous()
    out = torch.empty((batch, 1, heads, value_dim), device=q.device, dtype=v.dtype)
    has_w = w_write is not None
    w_is_vec = bool(has_w and w_write.ndim == 4)
    bk = max(16, triton.next_power_of_2(key_dim))
    bv = min(64, max(16, triton.next_power_of_2(value_dim)))
    nv = triton.cdiv(value_dim, bv)
    _triton_gk_single_step_inplace_kernel[(batch * heads, nv)](
        q[:, 0].contiguous(),
        k[:, 0].contiguous(),
        v[:, 0].contiguous(),
        g_k[:, 0].contiguous(),
        beta[:, 0].contiguous(),
        w_write[:, 0].contiguous() if has_w else beta[:, 0].contiguous(),
        s_f,
        out[:, 0],
        float(scale),
        H=heads,
        K=key_dim,
        V=value_dim,
        BK=bk,
        BV=bv,
        B_IS_VEC_K=False,
        W_IS_VEC_V=w_is_vec,
        HAS_DECOUPLED_W=has_w,
        num_warps=4,
    )
    return out, s_f


def triton_gdn2_single_step_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_k: torch.Tensor,
    b_erase: torch.Tensor,
    w_write: torch.Tensor,
    state: torch.Tensor | None,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place fused Triton single-step GDN2 recurrence on ``[B, 1, H, K/V]``."""
    batch, length, heads, key_dim = q.shape
    if length != 1:
        raise ValueError(f"triton_gdn2_single_step_inplace expects length==1, got {length}")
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
    _triton_gk_single_step_inplace_kernel[(batch * heads, nv)](
        q[:, 0].contiguous(),
        k[:, 0].contiguous(),
        v[:, 0].contiguous(),
        g_k[:, 0].contiguous(),
        b_erase[:, 0].contiguous(),
        w_write[:, 0].contiguous(),
        s_f,
        out[:, 0],
        float(scale),
        H=heads,
        K=key_dim,
        V=value_dim,
        BK=bk,
        BV=bv,
        B_IS_VEC_K=True,
        W_IS_VEC_V=True,
        HAS_DECOUPLED_W=True,
        num_warps=4,
    )
    return out, s_f


def triton_state_moe_gk_inplace_write_update(
    k: torch.Tensor,
    v: torch.Tensor,
    g_k: torch.Tensor,
    b_erase: torch.Tensor,
    w_write: torch.Tensor,
    write_idx: torch.Tensor,
    routed_state: torch.Tensor,
    index_state: torch.Tensor | None = None,
    written_mask: torch.Tensor | None = None,
) -> None:
    """In-place update of ONLY the written expert in routed_state & index_state for KDA-EW / GDN2."""
    batch, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    num_experts = routed_state.shape[2]
    b_is_vec = b_erase.ndim == 3
    w_is_vec = w_write.ndim == 3
    has_idx = index_state is not None
    index_dim = int(index_state.shape[-1]) if has_idx else 1
    has_wm = written_mask is not None
    wm_ptr = (
        written_mask.view(torch.int8) if (has_wm and written_mask.dtype == torch.bool) else written_mask
    ) if has_wm else write_idx
    bk = max(16, triton.next_power_of_2(key_dim))
    bv = min(64, max(16, triton.next_power_of_2(value_dim)))
    nv = triton.cdiv(value_dim, bv)
    _triton_state_moe_gk_inplace_write_kernel[(batch * heads, nv)](
        k.contiguous(),
        v.contiguous(),
        g_k.contiguous(),
        b_erase.contiguous(),
        w_write.contiguous(),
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
        B_IS_VEC_K=b_is_vec,
        W_IS_VEC_V=w_is_vec,
        HAS_INDEX_STATE=has_idx,
        HAS_WRITTEN_MASK=has_wm,
        num_warps=4,
    )


_WG_MODE_MAP = {
    "none": 0,
    "selected_sigmoid": 1,
    "softmax_top1": 2,
    "softmax_calibrated": 3,
    "neg_eig_top1": 4,
}


def triton_ds_decode_write_route(
    k_r: torch.Tensor,
    route_keys: torch.Tensor,
    router_bias: torch.Tensor,
    *,
    route_scale: float,
    use_bias: bool,
    write_gate_mode: str,
    write_gate_scale: float,
    routed_allow_neg_eigval: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-kernel decode write routing (addr L2-norm + mean-K logits + bias + argmax + write_gate + w_scale)."""
    batch, heads, key_dim = k_r.shape
    num_experts = route_keys.shape[0]
    k_use = k_r if k_r.stride(-1) == 1 else k_r.contiguous()
    rk_use = route_keys if route_keys.is_contiguous() else route_keys.contiguous()
    rb_use = router_bias if router_bias.is_contiguous() else router_bias.contiguous()
    addr_n = torch.empty((num_experts, key_dim), device=k_r.device, dtype=torch.float32)
    write_idx = torch.empty((batch,), device=k_r.device, dtype=torch.int32)
    write_gate = torch.empty((batch,), device=k_r.device, dtype=torch.float32)
    w_scale = torch.empty((batch,), device=k_r.device, dtype=torch.float32)
    bh = max(2, triton.next_power_of_2(heads))
    be = max(16, triton.next_power_of_2(num_experts))
    bk = max(16, triton.next_power_of_2(key_dim))
    wg_code = _WG_MODE_MAP[write_gate_mode]
    _triton_ds_decode_write_route_kernel[(batch,)](
        k_use,
        rk_use,
        rb_use,
        addr_n,
        write_idx,
        write_gate,
        w_scale,
        float(route_scale),
        float(write_gate_scale),
        k_use.stride(0),
        k_use.stride(1),
        H=heads,
        E=num_experts,
        K=key_dim,
        BH=bh,
        BE=be,
        BK=bk,
        USE_BIAS=bool(use_bias),
        WG_MODE=wg_code,
        ROUTED_NEG_EIG=bool(routed_allow_neg_eigval),
        num_warps=4,
    )
    return addr_n, write_idx, write_gate, w_scale


def triton_ds_shared_step_fused_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    d_raw: torch.Tensor,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    b_raw: torch.Tensor,
    w_raw: torch.Tensor | None,
    state: torch.Tensor | None,
    out: torch.Tensor,
    *,
    scale: float,
    dt_scale: float = 1.0,
    allow_neg_eigval: bool = False,
) -> torch.Tensor:
    """Fused raw-gate single-step Shared GDN/KDA/GDN2 decode writing directly into preallocated ``out [B, H, V]``."""
    batch, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if state is None:
        s_f = torch.zeros((batch, heads, key_dim, value_dim), device=q.device, dtype=torch.float32)
    else:
        s_f = state if (state.dtype == torch.float32 and state.is_contiguous()) else state.float().contiguous()
    q_u = q if q.stride(-1) == 1 else q.contiguous()
    k_u = k if k.stride(-1) == 1 else k.contiguous()
    v_u = v if v.stride(-1) == 1 else v.contiguous()
    g_is_vec = d_raw.ndim == 3
    b_is_vec = b_raw.ndim == 3
    has_w = w_raw is not None
    w_is_vec = bool(has_w and w_raw.ndim == 3)
    d_u = d_raw if (not g_is_vec or d_raw.stride(-1) == 1) else d_raw.contiguous()
    b_u = b_raw if (not b_is_vec or b_raw.stride(-1) == 1) else b_raw.contiguous()
    w_u = (w_raw if (not w_is_vec or w_raw.stride(-1) == 1) else w_raw.contiguous()) if has_w else b_u
    dt_u = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
    a_u = a_log if a_log.is_contiguous() else a_log.contiguous()
    bk = max(16, triton.next_power_of_2(key_dim))
    bv = 32 if (batch <= 4 and value_dim >= 64) else min(64, max(16, triton.next_power_of_2(value_dim)))
    nv = triton.cdiv(value_dim, bv)
    _triton_ds_shared_step_fused_kernel[(batch * heads, nv)](
        q_u,
        k_u,
        v_u,
        d_u,
        dt_u,
        a_u,
        b_u,
        w_u,
        s_f,
        out,
        float(scale),
        float(dt_scale),
        q_u.stride(0),
        q_u.stride(1),
        k_u.stride(0),
        k_u.stride(1),
        v_u.stride(0),
        v_u.stride(1),
        d_u.stride(0),
        d_u.stride(1),
        b_u.stride(0),
        b_u.stride(1),
        w_u.stride(0),
        w_u.stride(1),
        out.stride(0),
        out.stride(1),
        H=heads,
        K=key_dim,
        V=value_dim,
        BK=bk,
        BV=bv,
        G_IS_VEC_K=g_is_vec,
        B_IS_VEC_K=b_is_vec,
        W_IS_VEC_V=w_is_vec,
        HAS_DECOUPLED_W=has_w,
        ALLOW_NEG_EIG=bool(allow_neg_eigval),
        num_warps=4,
    )
    return s_f


def triton_ds_routed_write_fused_inplace(
    k: torch.Tensor,
    v: torch.Tensor,
    d_raw: torch.Tensor,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    expert_dt_bias: torch.Tensor | None,
    b_raw: torch.Tensor,
    w_raw: torch.Tensor,
    write_idx: torch.Tensor,
    write_gate: torch.Tensor,
    w_scale: torch.Tensor,
    routed_state: torch.Tensor,
    index_state: torch.Tensor | None = None,
    written_mask: torch.Tensor | None = None,
    *,
    dt_scale: float = 1.0,
) -> None:
    """Fused raw-gate single-step selected-only Routed write update for GDN-EW, KDA-EW, and GDN2."""
    batch, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    num_experts = routed_state.shape[2]
    k_u = k if k.stride(-1) == 1 else k.contiguous()
    v_u = v if v.stride(-1) == 1 else v.contiguous()
    g_is_vec = d_raw.ndim == 3
    b_is_vec = b_raw.ndim == 3
    w_is_vec = w_raw.ndim == 3
    d_u = d_raw if (not g_is_vec or d_raw.stride(-1) == 1) else d_raw.contiguous()
    b_u = b_raw if (not b_is_vec or b_raw.stride(-1) == 1) else b_raw.contiguous()
    w_u = w_raw if (not w_is_vec or w_raw.stride(-1) == 1) else w_raw.contiguous()
    dt_u = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
    a_u = a_log if a_log.is_contiguous() else a_log.contiguous()
    has_edt = expert_dt_bias is not None
    edt_u = (expert_dt_bias if expert_dt_bias.is_contiguous() else expert_dt_bias.contiguous()) if has_edt else a_u
    has_idx = index_state is not None
    index_dim = int(index_state.shape[-1]) if has_idx else 1
    has_wm = written_mask is not None
    wm_ptr = (
        written_mask.view(torch.int8) if (has_wm and written_mask.dtype == torch.bool) else written_mask
    ) if has_wm else write_idx
    bk = max(16, triton.next_power_of_2(key_dim))
    bv = 32 if (batch <= 4 and value_dim >= 64) else min(64, max(16, triton.next_power_of_2(value_dim)))
    nv = triton.cdiv(value_dim, bv)
    _triton_ds_routed_write_fused_kernel[(batch * heads, nv)](
        k_u,
        v_u,
        d_u,
        dt_u,
        a_u,
        edt_u,
        b_u,
        w_u,
        write_idx,
        write_gate,
        w_scale,
        routed_state,
        index_state if has_idx else routed_state,
        wm_ptr,
        float(dt_scale),
        k_u.stride(0),
        k_u.stride(1),
        v_u.stride(0),
        v_u.stride(1),
        d_u.stride(0),
        d_u.stride(1),
        b_u.stride(0),
        b_u.stride(1),
        w_u.stride(0),
        w_u.stride(1),
        H=heads,
        E=num_experts,
        K=key_dim,
        V=value_dim,
        R=index_dim,
        BK=bk,
        BV=bv,
        G_IS_VEC_K=g_is_vec,
        B_IS_VEC_K=b_is_vec,
        W_IS_VEC_V=w_is_vec,
        HAS_EXPERT_DT_BIAS=has_edt,
        HAS_INDEX_STATE=has_idx,
        HAS_WRITTEN_MASK=has_wm,
        num_warps=4,
    )


__all__ = [
    "triton_ds_decode_write_route",
    "triton_ds_routed_write_fused_inplace",
    "triton_ds_shared_step_fused_inplace",
    "triton_gdn2_single_step_inplace",
    "triton_kda_single_step_inplace",
    "triton_state_moe_gk_inplace_write_update",
]
