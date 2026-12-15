# Copyright (c) 2026, State MoE Round 3 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Production BF16 Tensor Core Exact Projected State Routing for Key-Channel Decay (KDA-EW & GDN2).

Extends Exact Projected State Routing (D) to full key-channel log-decay ``g in R^{K}``
without ever materializing ``[B, T, H, E, K, V]`` or ``[B, T, H, E, K, R]``:
  - ``mode="kda_ew"``: Key-channel decay ``g [B,T,H,K]``, head-wise erase ``b [B,T,H]``,
    head-wise independent write ``w [B,T,H]`` (DS-StateMoE-KDA).
  - ``mode="gdn2"``: Key-channel decay ``g [B,T,H,K]``, key-channel erase ``b [B,T,H,K]``,
    value-channel independent write ``w [B,T,H,V]`` (DS-StateMoE-GDN2).

Key algorithmic properties:
  1. Compact write-only transition (``write_only_gk``) reuses FLA native ``chunk_gated_delta_rule_fwd_h``
     with ``gk=chunk_local_cumsum(g, scale=RCP_LN2)`` and zero-Q/dO write-only backward.
  2. Key-channel boundary index extraction (``extract_boundary_index_gk_fwd/bwd``) uses
     overflow-free ``exp2(<=0)`` and zero-atomic reverse-suffix owner-parallel backward.
  3. Exact intra-tile dynamic score (``exact_gk_dyn_score_fwd/bwd``) keeps ``Z [K, R]``
     in registers per tile, saves ``z_before_event [B, T, H, K, R]`` only on writes
     (16x smaller than ``[B,T,H,E,K,R]``), and computes division-free exact backward.
  4. Overflow-free ``BC=16`` sub-chunk BF16 Tensor Core owner-major sparse readout & split VJP:
     off-diagonal sub-chunks anchor at ``g_end = GK[j_end]`` so EVERY exponent is ``<= 0``,
     and diagonal sub-chunks evaluate exact ``exp2(GK_r - GK_j) <= 1``.
"""

from __future__ import annotations

from math import ceil
import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:  # pragma: no cover
    triton = None
    tl = None

from fla.ops.state_moe.boundary_tc import (
    build_read_plan_from_write_components,
    build_write_plan_components,
    window_proj_dyn_bwd,
    window_proj_dyn_fwd,
)
from fla.ops.state_moe.exact_tc import (
    _broadcast_gamma_exact,
    _reduce_gamma_grad,
    _unpack_event_ur,
)
from fla.ops.state_moe.fused_router_gate import (
    fused_dyn_score_top2_bwd,
    fused_dyn_score_top2_fwd,
    fused_per_head_index_proj_bwd,
    fused_per_head_index_proj_fwd,
)
from fla.ops.state_moe.recurrent_decode import compute_causal_written_mask
from fla.ops.state_moe.sparse_readout_tc import (
    CompactOwnerQueue,
    build_compact_owner_queue,
)
from fla.ops.state_moe.write_only_gk import (
    gather_compact_gk,
    unpack_compact_gk,
    write_only_gk_bwd,
    write_only_gk_fwd,
)

if triton is not None:
    from fla.ops.state_moe.boundary_tc import _extract_boundary_index_bwd_init_kernel
    from fla.ops.state_moe.sparse_readout_tc import (
        _fused_reduce_dq_dw_topk_kernel,
        _fused_sum_topk_out_kernel,
        _tc_initial_readout_fwd_kernel,
        _tc_initial_readout_vjp_kernel,
    )


def _squeeze_compact(x: torch.Tensor, target_ndim: int) -> torch.Tensor:
    if x.ndim == target_ndim + 1 and x.shape[0] == 1:
        return x[0].contiguous()
    return x.contiguous()


if triton is not None:

    # ------------------------------------------------------------------
    # 1. Key-Channel Boundary Index Extraction Forward & Backward
    # ------------------------------------------------------------------

    @triton.jit
    def _extract_boundary_index_gk_fwd_kernel(
        chunk_states_ptr,
        event_k_ptr,
        event_u_ptr,
        event_gk_ptr,
        initial_state_ptr,
        rank_table_ptr,
        chunk_prefix_ptr,
        chunk_offsets_ptr,
        out_z_ptr,
        length,
        num_boundaries,
        refresh_interval,
        num_experts,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        R: tl.constexpr,
        CHUNK: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        """General key-channel boundary index extraction Z [B, N_b, H, K, E, R]."""
        pid0 = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)

        e = pid0 % num_experts
        bw = pid0 // num_experts
        w = bw % num_boundaries
        b = bw // num_boundaries
        stream = b * num_experts + e

        has_prev = w > 0
        prev_t = tl.where(has_prev, w * refresh_interval - 1, 0)
        rank = tl.where(
            has_prev,
            tl.load(rank_table_ptr + stream * length + prev_t, mask=has_prev, other=-1).to(tl.int32),
            -1,
        )

        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        valid_k = k_off < K
        valid_r = r_off < R
        kr_mask = valid_k[:, None] & valid_r[None, :]

        if rank < 0:
            if HAS_INIT:
                init_base = (((b * H + head) * num_experts + e) * K + k_off[:, None]) * V + r_off[None, :]
                z_mat = tl.load(initial_state_ptr + init_base, mask=kr_mask, other=0.0).to(tl.float32)
            else:
                z_mat = tl.zeros((BK, BR), dtype=tl.float32)
        else:
            c_base = tl.load(chunk_prefix_ptr + stream).to(tl.int64)
            owner = c_base + (rank // CHUNK)
            local_rank = rank - (rank // CHUNK) * CHUNK
            c_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)

            g_end = tl.load(event_gk_ptr + ((c_start + local_rank) * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
            a_k = tl.exp2(tl.minimum(g_end, 0.0))

            h_base = ((owner * H + head) * K + k_off[:, None]) * V + r_off[None, :]
            h_r = tl.load(chunk_states_ptr + h_base, mask=kr_mask, other=0.0).to(tl.float32)
            z_mat = a_k[:, None] * h_r

            for c in range(0, local_rank + 1):
                ev = c_start + c
                g_c = tl.load(event_gk_ptr + (ev * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                dec_k = tl.exp2(tl.minimum(g_end - g_c, 0.0))
                k_row = tl.load(event_k_ptr + (ev * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                u_row = tl.load(event_u_ptr + (ev * H + head) * V + r_off, mask=valid_r, other=0.0).to(tl.float32)
                z_mat += (dec_k * k_row)[:, None] * u_row[None, :]

        out_base = ((((b * num_boundaries + w) * H + head) * K + k_off[:, None]) * num_experts + e) * R + r_off[None, :]
        tl.store(out_z_ptr + out_base, z_mat.to(out_z_ptr.dtype.element_ty), mask=kr_mask)

    @triton.jit
    def _extract_boundary_index_gk_fwd_owner_smallr_kernel(
        chunk_states_ptr,
        event_k_ptr,
        event_u_ptr,
        event_gk_ptr,
        rank_table_ptr,
        chunk_indices_ptr,
        chunk_offsets_ptr,
        chunk_lengths_ptr,
        out_z_ptr,
        length,
        num_boundaries,
        refresh_interval,
        num_experts,
        num_streams,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        R: tl.constexpr,
        CHUNK: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
    ):
        """Zero-spill incremental owner-parallel key-channel boundary index forward (HAS_INIT=False, R<=8)."""
        owner = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        stream = tl.load(chunk_indices_ptr + owner * 2).to(tl.int64)
        if stream >= num_streams:
            return
        c_len = tl.load(chunk_lengths_ptr + owner).to(tl.int32)
        if c_len <= 0:
            return
        chunk_in_stream = tl.load(chunk_indices_ptr + owner * 2 + 1).to(tl.int64)
        rank_lo = (chunk_in_stream * CHUNK).to(tl.int32)
        rank_hi = rank_lo + c_len - 1
        b = stream // num_experts
        e = stream - b * num_experts
        c_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)

        w_lo = num_boundaries
        w_hi = 0
        w_lane = tl.arange(0, 64)
        for w_base in range(0, num_boundaries, 64):
            w_idx = w_base + w_lane
            valid_w = (w_idx > 0) & (w_idx < num_boundaries)
            prev_t = tl.where(valid_w, w_idx * refresh_interval - 1, 0)
            r_vec = tl.load(rank_table_ptr + stream * length + prev_t, mask=valid_w, other=-1).to(tl.int32)
            in_chunk = valid_w & (r_vec >= rank_lo) & (r_vec <= rank_hi)
            blk_lo = tl.min(tl.where(in_chunk, w_idx, num_boundaries), axis=0)
            blk_hi = tl.max(tl.where(in_chunk, w_idx + 1, 0), axis=0)
            w_lo = tl.minimum(w_lo, blk_lo)
            w_hi = tl.maximum(w_hi, blk_hi)
        if w_lo >= w_hi:
            return

        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        valid_k = k_off < K
        valid_r = r_off < R
        kr_mask = valid_k[:, None] & valid_r[None, :]

        h_base = ((owner * H + head) * K + k_off[:, None]) * V + r_off[None, :]
        z_cur = tl.load(chunk_states_ptr + h_base, mask=kr_mask, other=0.0).to(tl.float32)

        cur_lr = -1
        g_cur = tl.zeros((BK,), dtype=tl.float32)
        for w in range(w_lo, w_hi):
            prev_t = w * refresh_interval - 1
            r_w = tl.load(rank_table_ptr + stream * length + prev_t).to(tl.int32)
            lr = r_w - rank_lo
            if lr != cur_lr:
                g_end = tl.load(event_gk_ptr + ((c_start + lr) * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                z_cur = z_cur * tl.exp2(tl.minimum(g_end - g_cur, 0.0))[:, None]
                for c in range(cur_lr + 1, lr + 1):
                    ev = c_start + c
                    g_c = tl.load(event_gk_ptr + (ev * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                    dec_k = tl.exp2(tl.minimum(g_end - g_c, 0.0))
                    k_row = tl.load(event_k_ptr + (ev * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                    u_row = tl.load(event_u_ptr + (ev * H + head) * V + r_off, mask=valid_r, other=0.0).to(tl.float32)
                    z_cur += (dec_k * k_row)[:, None] * u_row[None, :]
                cur_lr = lr
                g_cur = g_end
            out_base = ((((b * num_boundaries + w) * H + head) * K + k_off[:, None]) * num_experts + e) * R + r_off[None, :]
            tl.store(out_z_ptr + out_base, z_cur.to(out_z_ptr.dtype.element_ty), mask=kr_mask)

    @triton.jit
    def _extract_boundary_index_gk_bwd_owner_rev_kernel(
        grad_z_ptr,
        boundary_z_ptr,
        event_k_ptr,
        event_u_ptr,
        event_gk_ptr,
        rank_table_ptr,
        chunk_indices_ptr,
        chunk_offsets_ptr,
        chunk_lengths_ptr,
        dchunk_r_ptr,
        devent_k_ptr,
        devent_u_r_ptr,
        devent_gk_nat_ptr,
        length,
        num_boundaries,
        refresh_interval,
        num_experts,
        num_streams,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        R: tl.constexpr,
        CHUNK: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
    ):
        """Exact zero-atomic reverse-suffix owner-parallel VJP for key-channel boundary index.

        Outputs ``devent_gk_nat`` directly in natural-log units ``dL / dG_nat[ev, h, k]``
        (matching ``write_only_gk_bwd`` reverse cumsum convention with zero ``ln2`` scaling).
        """
        owner = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        stream = tl.load(chunk_indices_ptr + owner * 2).to(tl.int64)
        if stream >= num_streams:
            return
        c_len = tl.load(chunk_lengths_ptr + owner).to(tl.int32)
        if c_len <= 0:
            return
        chunk_in_stream = tl.load(chunk_indices_ptr + owner * 2 + 1).to(tl.int64)
        rank_lo = (chunk_in_stream * CHUNK).to(tl.int32)
        rank_hi = rank_lo + c_len - 1
        b = stream // num_experts
        e = stream - b * num_experts
        c_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)

        w_lo = num_boundaries
        w_hi = 0
        w_lane = tl.arange(0, 64)
        for w_base in range(0, num_boundaries, 64):
            w_idx = w_base + w_lane
            valid_w = (w_idx > 0) & (w_idx < num_boundaries)
            prev_t = tl.where(valid_w, w_idx * refresh_interval - 1, 0)
            r_vec = tl.load(rank_table_ptr + stream * length + prev_t, mask=valid_w, other=-1).to(tl.int32)
            in_chunk = valid_w & (r_vec >= rank_lo) & (r_vec <= rank_hi)
            blk_lo = tl.min(tl.where(in_chunk, w_idx, num_boundaries), axis=0)
            blk_hi = tl.max(tl.where(in_chunk, w_idx + 1, 0), axis=0)
            w_lo = tl.minimum(w_lo, blk_lo)
            w_hi = tl.maximum(w_hi, blk_hi)
        if w_lo >= w_hi:
            return

        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        valid_k = k_off < K
        valid_r = r_off < R
        kr_mask = valid_k[:, None] & valid_r[None, :]

        cur_lr = -1
        has_flushed = 0
        prev_g_end = tl.zeros((BK,), dtype=tl.float32)
        dz_grp = tl.zeros((BK, BR), dtype=tl.float32)
        z_cur = tl.zeros((BK, BR), dtype=tl.float32)
        g_rev = tl.zeros((BK, BR), dtype=tl.float32)

        n_w = w_hi - w_lo
        for step in range(0, n_w):
            w = w_hi - 1 - step
            prev_t = w * refresh_interval - 1
            r_w = tl.load(rank_table_ptr + stream * length + prev_t).to(tl.int32)
            lr = r_w - rank_lo
            dz_base = ((((b * num_boundaries + w) * H + head) * K + k_off[:, None]) * num_experts + e) * R + r_off[None, :]
            dz_w = tl.load(grad_z_ptr + dz_base, mask=kr_mask, other=0.0).to(tl.float32)
            if lr == cur_lr:
                dz_grp += dz_w
            else:
                if cur_lr >= 0:
                    g_end = tl.load(event_gk_ptr + ((c_start + cur_lr) * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                    scale_prev = tl.where(has_flushed > 0, tl.exp2(tl.minimum(prev_g_end - g_end, 0.0)), 0.0)
                    g_rev = g_rev * scale_prev[:, None] + dz_grp
                    has_flushed = 1
                    prev_g_end = g_end
                    pos_dg = tl.sum(z_cur * dz_grp, axis=1)
                    for c in range(lr + 1, cur_lr + 1):
                        ev = c_start + c
                        g_c = tl.load(event_gk_ptr + (ev * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                        dec_k = tl.exp2(tl.minimum(g_end - g_c, 0.0))
                        k_row = tl.load(event_k_ptr + (ev * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                        u_row = tl.load(event_u_ptr + (ev * H + head) * V + r_off, mask=valid_r, other=0.0).to(tl.float32)
                        du_row = tl.sum((dec_k * k_row)[:, None] * g_rev, axis=0)
                        dk_row = dec_k * tl.sum(g_rev * u_row[None, :], axis=1)
                        dg_c = -k_row * dk_row + tl.where(c == cur_lr, pos_dg, 0.0)
                        tl.store(devent_k_ptr + (ev * H + head) * K + k_off, dk_row, mask=valid_k)
                        tl.store(devent_u_r_ptr + (ev * H + head) * R + r_off, du_row, mask=valid_r)
                        tl.store(devent_gk_nat_ptr + (ev * H + head) * K + k_off, dg_c, mask=valid_k)
                cur_lr = lr
                dz_grp = dz_w
                z_cur = tl.load(boundary_z_ptr + dz_base, mask=kr_mask, other=0.0).to(tl.float32)

        if cur_lr >= 0:
            g_end = tl.load(event_gk_ptr + ((c_start + cur_lr) * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
            scale_prev = tl.where(has_flushed > 0, tl.exp2(tl.minimum(prev_g_end - g_end, 0.0)), 0.0)
            g_rev = g_rev * scale_prev[:, None] + dz_grp
            pos_dg = tl.sum(z_cur * dz_grp, axis=1)
            for c in range(0, cur_lr + 1):
                ev = c_start + c
                g_c = tl.load(event_gk_ptr + (ev * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                dec_k = tl.exp2(tl.minimum(g_end - g_c, 0.0))
                k_row = tl.load(event_k_ptr + (ev * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                u_row = tl.load(event_u_ptr + (ev * H + head) * V + r_off, mask=valid_r, other=0.0).to(tl.float32)
                du_row = tl.sum((dec_k * k_row)[:, None] * g_rev, axis=0)
                dk_row = dec_k * tl.sum(g_rev * u_row[None, :], axis=1)
                dg_c = -k_row * dk_row + tl.where(c == cur_lr, pos_dg, 0.0)
                tl.store(devent_k_ptr + (ev * H + head) * K + k_off, dk_row, mask=valid_k)
                tl.store(devent_u_r_ptr + (ev * H + head) * R + r_off, du_row, mask=valid_r)
                tl.store(devent_gk_nat_ptr + (ev * H + head) * K + k_off, dg_c, mask=valid_k)
            acc_dh = tl.exp2(tl.minimum(g_end, 0.0))[:, None] * g_rev
            dh_out = ((owner * H + head) * K + k_off[:, None]) * R + r_off[None, :]
            tl.store(dchunk_r_ptr + dh_out, acc_dh, mask=kr_mask)

    # ------------------------------------------------------------------
    # 2. Exact Intra-Tile Key-Channel Dynamic Score Forward & Backward
    # ------------------------------------------------------------------

    @triton.jit
    def _exact_gk_dyn_score_fwd_kernel(
        q_ptr,
        k_ptr,
        m_ptr,
        ur_ptr,
        g_orig_ptr,
        write_idx_ptr,
        boundary_z_ptr,
        out_dyn_ptr,
        z_before_event_ptr,
        z_end_tile_ptr,
        length,
        num_tiles,
        num_experts,
        H: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        CT: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
    ):
        """Register-resident exact intra-tile dynamic score forward under key-channel decay.

        Each CTA owns ``(b, tile, head, e)`` holding ``Z [BK, BR]`` (~1 KB FP32) in registers,
        updating only on writes ``w_t == e`` (~CT/E times/tile), saving ``z_before_event``
        uniquely per token (zero atomics), and emitting exact ``out_dyn[b, t, h, e]``.
        """
        pid0 = tl.program_id(0).to(tl.int64)
        e = pid0 % num_experts
        bt = pid0 // num_experts
        b = bt // num_tiles
        tile = bt - b * num_tiles
        head = tl.program_id(1).to(tl.int64)

        t0 = tile * CT
        tile_len = tl.minimum(CT, length - t0)
        if tile_len <= 0:
            return

        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        valid_k = k_off < K
        valid_r = r_off < R
        kr_mask = valid_k[:, None] & valid_r[None, :]

        z_base = ((((b * num_tiles + tile) * H + head) * K + k_off[:, None]) * num_experts + e) * R + r_off[None, :]
        z_mat = tl.load(boundary_z_ptr + z_base, mask=kr_mask, other=0.0).to(tl.float32)

        for lt in range(0, tile_len):
            tok = b * length + t0 + lt
            w_e = tl.load(write_idx_ptr + tok).to(tl.int64)
            if w_e == e:
                zb_base = (tok * H + head) * (K * R) + k_off[:, None] * R + r_off[None, :]
                tl.store(z_before_event_ptr + zb_base, z_mat, mask=kr_mask)
                g_k = tl.load(g_orig_ptr + (tok * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                k_k = tl.load(k_ptr + (tok * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                u_r = tl.load(ur_ptr + (tok * H + head) * R + r_off, mask=valid_r, other=0.0).to(tl.float32)
                dec_k = tl.exp(g_k)
                z_mat = z_mat * dec_k[:, None] + k_k[:, None] * u_r[None, :]

            q_k = tl.load(q_ptr + (tok * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
            m_r = tl.load(m_ptr + (tok * H + head) * R + r_off, mask=valid_r, other=0.0).to(tl.float32)
            zm_k = tl.sum(z_mat * m_r[None, :], axis=1)
            dyn_val = tl.sum(q_k * zm_k, axis=0)
            tl.store(out_dyn_ptr + (tok * H + head) * num_experts + e, dyn_val)

        tl.store(z_end_tile_ptr + z_base, z_mat, mask=kr_mask)

    @triton.jit
    def _exact_gk_dyn_score_bwd_kernel(
        d_dyn_ptr,
        q_ptr,
        k_ptr,
        m_ptr,
        ur_ptr,
        g_orig_ptr,
        write_idx_ptr,
        z_before_event_ptr,
        z_end_tile_ptr,
        d_q_dyn_ptr,
        d_m_dyn_ptr,
        d_k_local_ptr,
        d_ur_local_ptr,
        d_gk_local_ptr,
        d_boundary_z_ptr,
        length,
        num_tiles,
        num_experts,
        H: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        CT: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
    ):
        """Zero-atomic write / expert-parallel division-free exact backward for intra-tile key-channel dynamic score.

        CTA owns ``(b, tile, head, e)`` matching the forward grid (16x higher SM occupancy than
        looping over ``E``). Each write token ``tok`` has a unique owner ``e == w[tok]``, so
        ``d_k_local``, ``d_ur_local``, ``d_gk_local``, and ``d_boundary_z`` are atomic-free;
        ``d_q_dyn`` and ``d_m_dyn`` accumulate via L2-cached FP32 atomics across only ``E`` CTAs.
        """
        pid0 = tl.program_id(0).to(tl.int64)
        e = pid0 % num_experts
        bt = pid0 // num_experts
        b = bt // num_tiles
        tile = bt - b * num_tiles
        head = tl.program_id(1).to(tl.int64)

        t0 = tile * CT
        tile_len = tl.minimum(CT, length - t0)
        if tile_len <= 0:
            return

        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        valid_k = k_off < K
        valid_r = r_off < R
        kr_mask = valid_k[:, None] & valid_r[None, :]

        z_base = ((((b * num_tiles + tile) * H + head) * K + k_off[:, None]) * num_experts + e) * R + r_off[None, :]
        z_mat = tl.load(z_end_tile_ptr + z_base, mask=kr_mask, other=0.0).to(tl.float32)
        dz_mat = tl.zeros((BK, BR), dtype=tl.float32)

        for step in range(0, tile_len):
            lt = tile_len - 1 - step
            tok = b * length + t0 + lt
            d_dyn = tl.load(d_dyn_ptr + (tok * H + head) * num_experts + e).to(tl.float32)
            if d_dyn != 0.0:
                q_k = tl.load(q_ptr + (tok * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                m_r = tl.load(m_ptr + (tok * H + head) * R + r_off, mask=valid_r, other=0.0).to(tl.float32)

                dq_add = d_dyn * tl.sum(z_mat * m_r[None, :], axis=1)
                dm_add = d_dyn * tl.sum(z_mat * q_k[:, None], axis=0)
                dq_addr = (tok * H + head) * K + k_off
                dm_addr = (tok * H + head) * R + r_off
                tl.atomic_add(d_q_dyn_ptr + dq_addr, dq_add, mask=valid_k)
                tl.atomic_add(d_m_dyn_ptr + dm_addr, dm_add, mask=valid_r)

                dz_mat += d_dyn * (q_k[:, None] * m_r[None, :])

            w_e = tl.load(write_idx_ptr + tok).to(tl.int64)
            if w_e == e:
                zb_base = (tok * H + head) * (K * R) + k_off[:, None] * R + r_off[None, :]
                z_prev = tl.load(z_before_event_ptr + zb_base, mask=kr_mask, other=0.0).to(tl.float32)
                g_k = tl.load(g_orig_ptr + (tok * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                k_k = tl.load(k_ptr + (tok * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                u_r = tl.load(ur_ptr + (tok * H + head) * R + r_off, mask=valid_r, other=0.0).to(tl.float32)
                dec_k = tl.exp(g_k)

                dk_loc = tl.sum(dz_mat * u_r[None, :], axis=1)
                du_loc = tl.sum(dz_mat * k_k[:, None], axis=0)
                dg_loc = tl.sum(dz_mat * z_prev, axis=1) * dec_k
                tl.store(d_k_local_ptr + (tok * H + head) * K + k_off, dk_loc, mask=valid_k)
                tl.store(d_ur_local_ptr + (tok * H + head) * R + r_off, du_loc, mask=valid_r)
                tl.store(d_gk_local_ptr + (tok * H + head) * K + k_off, dg_loc, mask=valid_k)

                dz_mat = dz_mat * dec_k[:, None]
                z_mat = z_prev

        tl.store(d_boundary_z_ptr + z_base, dz_mat, mask=kr_mask)

    @triton.jit
    def _exact_gk_dyn_score_bwd_zero_atomic_kernel(
        d_dyn_ptr,
        q_ptr,
        k_ptr,
        m_ptr,
        ur_ptr,
        g_orig_ptr,
        write_idx_ptr,
        z_before_event_ptr,
        z_end_tile_ptr,
        d_q_part_ptr,
        d_m_part_ptr,
        d_k_local_ptr,
        d_ur_part_ptr,
        d_gk_local_ptr,
        d_boundary_z_ptr,
        length,
        num_tiles,
        H: tl.constexpr,
        E: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        CT: tl.constexpr,
        NG: tl.constexpr,
        NK: tl.constexpr,
        BK: tl.constexpr,
        BE_SUB: tl.constexpr,
        BR: tl.constexpr,
    ):
        """Zero-spill, 100% zero-atomic expert-group-parallel backward for intra-tile key-channel dynamic score.

        Each CTA owns ``(b, tile, eg, head, k_tile)`` covering ``BE_SUB=4`` experts and ``BK=64`` key dims:
        - ``z_ker`` and ``dz_ker`` are each ``[64, 4, 4] = 1024`` FP32 (8+8=16 regs/thread -> zero spilling!).
        - 75% of tokens skip the write-rewind branch completely (``w_e`` not in ``[e0, e0+4)``), cutting
          ``z_before_event`` HBM loads, ``exp(g_k)``, and rewind compute by 4x!
        - Unique owner per ``w_e`` means ``d_k_local``, ``d_gk_local``, and ``d_ur_part`` have ZERO ``NG`` bloat.
        """
        pid0 = tl.program_id(0).to(tl.int64)
        eg = pid0 % NG
        bt = pid0 // NG
        b = bt // num_tiles
        tile = bt - b * num_tiles
        head = tl.program_id(1).to(tl.int64)
        k_tile = tl.program_id(2).to(tl.int64)

        t0 = tile * CT
        tile_len = tl.minimum(CT, length - t0)
        if tile_len <= 0:
            return

        e0 = eg * BE_SUB
        k_off = k_tile * BK + tl.arange(0, BK)
        e_sub = tl.arange(0, BE_SUB)
        e_off = e0 + e_sub
        r_off = tl.arange(0, BR)
        valid_k = k_off < K
        valid_e = e_off < E
        valid_r = r_off < R
        kr_mask = valid_k[:, None] & valid_r[None, :]
        ker_mask = valid_k[:, None, None] & valid_e[None, :, None] & valid_r[None, None, :]

        z_base = ((((b * num_tiles + tile) * H + head) * K + k_off[:, None, None]) * E + e_off[None, :, None]) * R + r_off[None, None, :]
        z_ker = tl.load(z_end_tile_ptr + z_base, mask=ker_mask, other=0.0).to(tl.float32)
        dz_ker = tl.zeros((BK, BE_SUB, BR), dtype=tl.float32)
        gk_idx = eg * NK + k_tile

        for step in range(0, tile_len):
            lt = tile_len - 1 - step
            tok = b * length + t0 + lt
            d_dyn_e = tl.load(d_dyn_ptr + (tok * H + head) * E + e_off, mask=valid_e, other=0.0).to(tl.float32)
            q_k = tl.load(q_ptr + (tok * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
            m_r = tl.load(m_ptr + (tok * H + head) * R + r_off, mask=valid_r, other=0.0).to(tl.float32)

            # Coalesced zero-atomic d_q_part & d_m_part
            zm_ke = tl.sum(z_ker * m_r[None, None, :], axis=2)
            dq_k = tl.sum(zm_ke * d_dyn_e[None, :], axis=1)
            tl.store(d_q_part_ptr + ((tok * H + head) * NG + eg) * K + k_off, dq_k, mask=valid_k)

            qz_er = tl.sum(z_ker * q_k[:, None, None], axis=0)
            dm_r = tl.sum(qz_er * d_dyn_e[:, None], axis=0)
            tl.store(d_m_part_ptr + ((tok * H + head) * (NG * NK) + gk_idx) * R + r_off, dm_r, mask=valid_r)

            dz_ker += (q_k[:, None, None] * d_dyn_e[None, :, None]) * m_r[None, None, :]

            # 75% skip: only the unique owning expert-group rewinds this token's write!
            w_e = tl.load(write_idx_ptr + tok).to(tl.int64)
            if (w_e >= e0) & (w_e < e0 + BE_SUB):
                is_w = (e_off == w_e) & valid_e
                dz_w = tl.sum(tl.where(is_w[None, :, None], dz_ker, 0.0), axis=1)

                zb_base = (tok * H + head) * (K * R) + k_off[:, None] * R + r_off[None, :]
                z_prev = tl.load(z_before_event_ptr + zb_base, mask=kr_mask, other=0.0).to(tl.float32)
                g_k = tl.load(g_orig_ptr + (tok * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                k_k = tl.load(k_ptr + (tok * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                u_r = tl.load(ur_ptr + (tok * H + head) * R + r_off, mask=valid_r, other=0.0).to(tl.float32)
                dec_k = tl.exp(g_k)

                dk_loc = tl.sum(dz_w * u_r[None, :], axis=1)
                du_loc = tl.sum(dz_w * k_k[:, None], axis=0)
                dg_loc = tl.sum(dz_w * z_prev, axis=1) * dec_k
                tl.store(d_k_local_ptr + (tok * H + head) * K + k_off, dk_loc, mask=valid_k)
                tl.store(d_ur_part_ptr + ((tok * H + head) * NK + k_tile) * R + r_off, du_loc, mask=valid_r)
                tl.store(d_gk_local_ptr + (tok * H + head) * K + k_off, dg_loc, mask=valid_k)

                dz_ker = tl.where(is_w[None, :, None], dz_ker * dec_k[:, None, None], dz_ker)
                z_ker = tl.where(is_w[None, :, None], z_prev[:, None, :], z_ker)

        tl.store(d_boundary_z_ptr + z_base, dz_ker, mask=ker_mask)

    # ------------------------------------------------------------------
    # 3. Overflow-Free BC=16 Sub-Chunk BF16 TC Sparse Readout & Split VJP
    # ------------------------------------------------------------------

    @triton.jit
    def _tc_owner_gk_readout_fwd_kernel(
        q_ptr,
        event_k_ptr,
        event_u_ptr,
        event_gk_ptr,
        chunk_states_ptr,
        rw_ptr,
        task_edge_ids_ptr,
        task_owner_local_ptr,
        chunk_offsets_ptr,
        chunk_lengths_ptr,
        work_owner_ptr,
        work_edge_start_ptr,
        work_edge_end_ptr,
        total_tasks_ptr,
        edge_out_ptr,
        scale,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        KR: tl.constexpr,
        CHUNK: tl.constexpr,
        BC: tl.constexpr,
        QB: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Overflow-free BC=16 sub-chunk BF16 TC owner-major sparse readout for key-channel gk."""
        task_id = tl.program_id(0).to(tl.int64)
        total_tasks = tl.load(total_tasks_ptr).to(tl.int64)
        if task_id >= total_tasks:
            return
        head = tl.program_id(1).to(tl.int64)
        v_tile = tl.program_id(2).to(tl.int64)

        owner = tl.load(work_owner_ptr + task_id).to(tl.int64)
        edge_start = tl.load(work_edge_start_ptr + task_id).to(tl.int32)
        edge_end = tl.load(work_edge_end_ptr + task_id).to(tl.int32)
        c_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)
        c_len = tl.load(chunk_lengths_ptr + owner).to(tl.int32)
        if c_len <= 0:
            return

        k_off = tl.arange(0, BK)
        v_off = v_tile * BV + tl.arange(0, BV)
        mk = k_off < K
        mv = v_off < V
        mkv = mk[:, None] & mv[None, :]

        h_base = ((owner * H + head) * K + k_off[:, None]) * V + v_off[None, :]
        h_mat = tl.load(chunk_states_ptr + h_base, mask=mkv, other=0.0).to(q_ptr.dtype.element_ty)

        qb_off = tl.arange(0, QB)
        bc_off = tl.arange(0, BC)
        n_sub = tl.cdiv(c_len, BC)

        for e_beg in range(edge_start, edge_end, QB):
            e_pos = e_beg + qb_off
            valid_r = e_pos < edge_end
            eid = tl.load(task_edge_ids_ptr + e_pos, mask=valid_r, other=0).to(tl.int64)
            qid = eid // KR
            p_r = tl.load(task_owner_local_ptr + e_pos, mask=valid_r, other=0).to(tl.int32)
            p_safe = tl.where(valid_r, tl.minimum(tl.maximum(p_r, 0), c_len - 1), 0)
            rw = tl.load(rw_ptr + eid, mask=valid_r, other=0.0).to(tl.float32)

            q_blk = tl.load(
                q_ptr + (qid[:, None] * H + head) * K + k_off[None, :],
                mask=valid_r[:, None] & mk[None, :],
                other=0.0,
            ).to(tl.float32)
            gk_r = tl.load(
                event_gk_ptr + ((c_start + p_safe[:, None].to(tl.int64)) * H + head) * K + k_off[None, :],
                mask=valid_r[:, None] & mk[None, :],
                other=0.0,
            ).to(tl.float32)

            # 1. Chunk-start boundary contribution
            q_base = tl.where(valid_r[:, None], q_blk * tl.exp2(tl.minimum(gk_r, 0.0)), 0.0).to(h_mat.dtype)
            o_acc = tl.dot(q_base, h_mat, out_dtype=tl.float32)

            p_max = tl.max(tl.where(valid_r, p_r, -1), axis=0)
            p_min = tl.min(tl.where(valid_r, p_r, c_len), axis=0)

            # 2. Sub-chunked intra-chunk contribution (Pass #5B: Adaptive-Window Sorted-Rank Anchoring!)
            for sc in range(0, n_sub):
                j0 = sc * BC
                if p_max >= j0:
                    j_end = tl.minimum(j0 + BC, c_len) - 1
                    sub_len = j_end - j0 + 1
                    j_idx = j0 + bc_off
                    valid_j = (bc_off < sub_len) & (j_idx < c_len)
                    ev_j = c_start + j_idx.to(tl.int64)

                    k_sc = tl.load(
                        event_k_ptr + (ev_j[:, None] * H + head) * K + k_off[None, :],
                        mask=valid_j[:, None] & mk[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    gk_sc = tl.load(
                        event_gk_ptr + (ev_j[:, None] * H + head) * K + k_off[None, :],
                        mask=valid_j[:, None] & mk[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    u_sc = tl.load(
                        event_u_ptr + (ev_j[:, None] * H + head) * V + v_off[None, :],
                        mask=valid_j[:, None] & mv[None, :],
                        other=0.0,
                    ).to(h_mat.dtype)

                    # Piece A: Off-diagonal rows (p_r > j_end), anchored at g_end (ALL exponents <= 0)
                    if p_max > j_end:
                        m_off = valid_r & (p_r > j_end)
                        g_end = tl.load(
                            event_gk_ptr + ((c_start + j_end) * H + head) * K + k_off,
                            mask=mk,
                            other=0.0,
                        ).to(tl.float32)
                        q_off = tl.where(
                            m_off[:, None],
                            q_blk * tl.exp2(tl.minimum(gk_r - g_end[None, :], 0.0)),
                            0.0,
                        ).to(h_mat.dtype)
                        k_off_m = tl.where(
                            valid_j[:, None],
                            k_sc * tl.exp2(tl.minimum(g_end[None, :] - gk_sc, 0.0)),
                            0.0,
                        ).to(h_mat.dtype)
                        p_sc = tl.dot(q_off, tl.trans(k_off_m), out_dtype=tl.float32)
                    else:
                        p_sc = tl.zeros((QB, BC), dtype=tl.float32)

                    # Piece B + C: Diagonal rows (j0 <= p_r <= j_end) exploiting monotonically sorted p_r!
                    m_in_sub = valid_r & (p_r >= j0) & (p_r <= j_end)
                    has_diag = tl.max(m_in_sub.to(tl.int32), axis=0)
                    if has_diag > 0:
                        p_lo_s = tl.min(tl.where(m_in_sub, p_r, j_end), axis=0)
                        p_hi_s = tl.max(tl.where(m_in_sub, p_r, j0), axis=0)

                        # Piece B: Strict prefix columns j < p_lo_s (100% off-diagonal, ALL exponents <= 0!)
                        if p_lo_s > j0:
                            g_pre = tl.load(
                                event_gk_ptr + ((c_start + p_lo_s - 1) * H + head) * K + k_off,
                                mask=mk,
                                other=0.0,
                            ).to(tl.float32)
                            m_pre_j = valid_j & (j_idx < p_lo_s)
                            q_pre = tl.where(
                                m_in_sub[:, None],
                                q_blk * tl.exp2(tl.minimum(gk_r - g_pre[None, :], 0.0)),
                                0.0,
                            ).to(h_mat.dtype)
                            k_pre = tl.where(
                                m_pre_j[:, None],
                                k_sc * tl.exp2(tl.minimum(g_pre[None, :] - gk_sc, 0.0)),
                                0.0,
                            ).to(h_mat.dtype)
                            p_pre = tl.dot(q_pre, tl.trans(k_pre), out_dtype=tl.float32)
                            p_sc = tl.where(m_in_sub[:, None] & m_pre_j[None, :], p_pre, p_sc)

                        # Piece C: Tight diagonal band j in [p_lo_s .. p_hi_s] (typically 1..4 events!)
                        g_lo = tl.load(
                            event_gk_ptr + ((c_start + p_lo_s) * H + head) * K + k_off,
                            mask=mk,
                            other=0.0,
                        ).to(tl.float32)
                        mini_span = tl.max(tl.where(m_in_sub[:, None] & mk[None, :], g_lo[None, :] - gk_r, 0.0), axis=1)
                        has_mini_huge = tl.max((m_in_sub & (mini_span > 60.0)).to(tl.int32), axis=0)
                        if has_mini_huge == 0:
                            m_band_j = valid_j & (j_idx >= p_lo_s) & (j_idx <= p_hi_s)
                            q_d = tl.where(
                                m_in_sub[:, None],
                                q_blk * tl.exp2(tl.minimum(gk_r - g_lo[None, :], 0.0)),
                                0.0,
                            ).to(h_mat.dtype)
                            k_d = tl.where(
                                m_band_j[:, None],
                                k_sc * tl.exp2(tl.minimum(tl.maximum(g_lo[None, :] - gk_sc, 0.0), 60.0)),
                                0.0,
                            ).to(h_mat.dtype)
                            p_diag = tl.dot(q_d, tl.trans(k_d), out_dtype=tl.float32)
                            m_dc = m_in_sub[:, None] & m_band_j[None, :] & (p_r[:, None] >= j_idx[None, :])
                            p_sc = tl.where(m_dc, p_diag, p_sc)
                        else:
                            jj_lo = p_lo_s - j0
                            jj_hi = tl.minimum(p_hi_s - j0 + 1, sub_len)
                            for jj in range(jj_lo, jj_hi):
                                j_cur = j0 + jj
                                m_d = m_in_sub & (p_r >= j_cur)
                                ev_cur = c_start + j_cur
                                k_j = tl.load(
                                    event_k_ptr + (ev_cur * H + head) * K + k_off,
                                    mask=mk,
                                    other=0.0,
                                ).to(tl.float32)
                                gk_j = tl.load(
                                    event_gk_ptr + (ev_cur * H + head) * K + k_off,
                                    mask=mk,
                                    other=0.0,
                                ).to(tl.float32)
                                dec_d = tl.where(m_d[:, None], tl.exp2(tl.minimum(gk_r - gk_j[None, :], 0.0)), 0.0)
                                p_col = tl.sum(q_blk * k_j[None, :] * dec_d, axis=1)
                                p_sc = tl.where(m_d[:, None] & (bc_off[None, :] == jj), p_col[:, None], p_sc)

                    o_acc += tl.dot(p_sc.to(h_mat.dtype), u_sc, out_dtype=tl.float32)

            o_scaled = o_acc * (scale * rw)[:, None]
            out_addr = (eid[:, None] * H + head) * V + v_off[None, :]
            tl.store(edge_out_ptr + out_addr, o_scaled.to(edge_out_ptr.dtype.element_ty), mask=valid_r[:, None] & mv[None, :])

    @triton.jit
    def _tc_owner_gk_vjp_dq_dk_dg_kernel(
        q_ptr,
        event_k_ptr,
        event_u_ptr,
        event_gk_ptr,
        chunk_states_ptr,
        do_ptr,
        rw_ptr,
        task_edge_ids_ptr,
        task_owner_local_ptr,
        chunk_offsets_ptr,
        chunk_lengths_ptr,
        work_owner_ptr,
        work_edge_start_ptr,
        work_edge_end_ptr,
        work_split_count_ptr,
        total_tasks_ptr,
        dq_edge_ptr,
        dw_edge_ptr,
        devent_k_ptr,
        devent_gk_nat_ptr,
        scale,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        KR: tl.constexpr,
        CHUNK: tl.constexpr,
        BC: tl.constexpr,
        QB: tl.constexpr,
        BK: tl.constexpr,
        BV_INNER: tl.constexpr,
    ):
        """Pass 1 split VJP for key-channel sparse readout: (dq_edge, dw_edge, devent_k, devent_gk_nat)."""
        task_id = tl.program_id(0).to(tl.int64)
        total_tasks = tl.load(total_tasks_ptr).to(tl.int64)
        if task_id >= total_tasks:
            return
        head = tl.program_id(1).to(tl.int64)

        owner = tl.load(work_owner_ptr + task_id).to(tl.int64)
        edge_start = tl.load(work_edge_start_ptr + task_id).to(tl.int32)
        edge_end = tl.load(work_edge_end_ptr + task_id).to(tl.int32)
        split_cnt = tl.load(work_split_count_ptr + task_id).to(tl.int32)
        c_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)
        c_len = tl.load(chunk_lengths_ptr + owner).to(tl.int32)
        if c_len <= 0:
            return

        k_off = tl.arange(0, BK)
        mk = k_off < K
        qb_off = tl.arange(0, QB)
        bc_off = tl.arange(0, BC)
        c_off = tl.arange(0, CHUNK)
        n_sub = tl.cdiv(c_len, BC)
        nv_inner = tl.cdiv(V, BV_INNER)
        io_ty = q_ptr.dtype.element_ty

        # Pass #5: Hoist owner chunk_state h_v0 [BK, BV_INNER] once outside the query-tile loop!
        if V <= BV_INNER:
            v_off0 = tl.arange(0, BV_INNER)
            mv0 = v_off0 < V
            h_v0 = tl.load(
                chunk_states_ptr + ((owner * H + head) * K + k_off[:, None]) * V + v_off0[None, :],
                mask=mk[:, None] & mv0[None, :],
                other=0.0,
            ).to(io_ty)

        for e_beg in range(edge_start, edge_end, QB):
            e_pos = e_beg + qb_off
            valid_r = e_pos < edge_end
            eid = tl.load(task_edge_ids_ptr + e_pos, mask=valid_r, other=0).to(tl.int64)
            qid = eid // KR
            p_r = tl.load(task_owner_local_ptr + e_pos, mask=valid_r, other=0).to(tl.int32)
            p_safe = tl.where(valid_r, tl.minimum(tl.maximum(p_r, 0), c_len - 1), 0)
            rw = tl.load(rw_ptr + eid, mask=valid_r, other=0.0).to(tl.float32)

            q_blk = tl.load(
                q_ptr + (qid[:, None] * H + head) * K + k_off[None, :],
                mask=valid_r[:, None] & mk[None, :],
                other=0.0,
            ).to(tl.float32)
            gk_r = tl.load(
                event_gk_ptr + ((c_start + p_safe[:, None].to(tl.int64)) * H + head) * K + k_off[None, :],
                mask=valid_r[:, None] & mk[None, :],
                other=0.0,
            ).to(tl.float32)

            # 1. Boundary term: hoisted h_v0 + hoisted dO [QB, BV_INNER]
            if V <= BV_INNER:
                v_off0 = tl.arange(0, BV_INNER)
                mv0 = v_off0 < V
                do_hoist = tl.load(
                    do_ptr + (qid[:, None] * H + head) * V + v_off0[None, :],
                    mask=valid_r[:, None] & mv0[None, :],
                    other=0.0,
                ).to(io_ty)
                dq_base_unw = tl.dot(do_hoist, tl.trans(h_v0), out_dtype=tl.float32) * scale
            else:
                dq_base_unw = tl.zeros((QB, BK), dtype=tl.float32)
                for iv in range(0, nv_inner):
                    v_off = iv * BV_INNER + tl.arange(0, BV_INNER)
                    mv = v_off < V
                    do_v = tl.load(
                        do_ptr + (qid[:, None] * H + head) * V + v_off[None, :],
                        mask=valid_r[:, None] & mv[None, :],
                        other=0.0,
                    ).to(io_ty)
                    h_v = tl.load(
                        chunk_states_ptr + ((owner * H + head) * K + k_off[:, None]) * V + v_off[None, :],
                        mask=mk[:, None] & mv[None, :],
                        other=0.0,
                    ).to(io_ty)
                    dq_base_unw = tl.dot(do_v, tl.trans(h_v), dq_base_unw, out_dtype=tl.float32)
                dq_base_unw = dq_base_unw * scale

            exp_gkr = tl.where(valid_r[:, None], tl.exp2(tl.minimum(gk_r, 0.0)), 0.0)
            q_base = q_blk * exp_gkr
            dw_acc = tl.sum(dq_base_unw * q_base, axis=1)
            dq_base = dq_base_unw * rw[:, None]
            dq_r = dq_base * exp_gkr
            dgk_r = dq_base * q_base

            p_max = tl.max(tl.where(valid_r, p_r, -1), axis=0)
            p_min = tl.min(tl.where(valid_r, p_r, c_len), axis=0)

            # 2. Sub-chunked intra-chunk VJP
            for sc in range(0, n_sub):
                j0 = sc * BC
                if p_max >= j0:
                    j_end = tl.minimum(j0 + BC, c_len) - 1
                    sub_len = j_end - j0 + 1
                    j_idx = j0 + bc_off
                    valid_j = (bc_off < sub_len) & (j_idx < c_len)
                    ev_j = c_start + j_idx.to(tl.int64)

                    # dP_unw [QB, BC] = scale * (dO_r @ U_sc^T)
                    if V <= BV_INNER:
                        v_off0 = tl.arange(0, BV_INNER)
                        mv0 = v_off0 < V
                        u_v0 = tl.load(
                            event_u_ptr + (ev_j[:, None] * H + head) * V + v_off0[None, :],
                            mask=valid_j[:, None] & mv0[None, :],
                            other=0.0,
                        ).to(io_ty)
                        dp_unw = tl.dot(do_hoist, tl.trans(u_v0), out_dtype=tl.float32) * scale
                    else:
                        dp_unw = tl.zeros((QB, BC), dtype=tl.float32)
                        for iv in range(0, nv_inner):
                            v_off = iv * BV_INNER + tl.arange(0, BV_INNER)
                            mv = v_off < V
                            do_v = tl.load(
                                do_ptr + (qid[:, None] * H + head) * V + v_off[None, :],
                                mask=valid_r[:, None] & mv[None, :],
                                other=0.0,
                            ).to(io_ty)
                            u_v = tl.load(
                                event_u_ptr + (ev_j[:, None] * H + head) * V + v_off[None, :],
                                mask=valid_j[:, None] & mv[None, :],
                                other=0.0,
                            ).to(io_ty)
                            dp_unw = tl.dot(do_v, tl.trans(u_v), dp_unw, out_dtype=tl.float32)
                        dp_unw = dp_unw * scale

                    # Pass #5B: Adaptive-Window Sorted-Rank Anchoring!
                    # Split diagonal rows m_in_sub into:
                    #   Piece B: strict prefix j < p_lo_s (100% off-diag, anchor g_pre=gk[p_lo_s-1], ALL exp <= 0, Tensor Core!)
                    #   Piece C: tight diagonal band j in [p_lo_s..p_hi_s] (width ~1..4, Tensor Core when mini_span<=60 else 1D zero-spill loop!)
                    k_sc = tl.load(
                        event_k_ptr + (ev_j[:, None] * H + head) * K + k_off[None, :],
                        mask=valid_j[:, None] & mk[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    gk_sc = tl.load(
                        event_gk_ptr + (ev_j[:, None] * H + head) * K + k_off[None, :],
                        mask=valid_j[:, None] & mk[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dk_sc = tl.zeros((BC, BK), dtype=tl.float32)
                    dgk_sc = tl.zeros((BC, BK), dtype=tl.float32)
                    wrote_sc = tl.full([], 0, tl.int32)

                    # Piece A: Off-diagonal rows (p_r > j_end), anchored at g_end
                    if p_max > j_end:
                        m_off = valid_r & (p_r > j_end)
                        g_end = tl.load(
                            event_gk_ptr + ((c_start + j_end) * H + head) * K + k_off,
                            mask=mk,
                            other=0.0,
                        ).to(tl.float32)
                        dec_q = tl.where(m_off[:, None], tl.exp2(tl.minimum(gk_r - g_end[None, :], 0.0)), 0.0)
                        dec_k = tl.where(valid_j[:, None], tl.exp2(tl.minimum(g_end[None, :] - gk_sc, 0.0)), 0.0)
                        q_off = q_blk * dec_q
                        k_off_m = k_sc * dec_k
                        p_off = tl.dot(q_off.to(io_ty), tl.trans(k_off_m.to(io_ty)), out_dtype=tl.float32)
                        m_oj = m_off[:, None] & valid_j[None, :]
                        dw_acc += tl.sum(tl.where(m_oj, dp_unw * p_off, 0.0), axis=1)
                        dp_off = tl.where(m_oj, dp_unw * rw[:, None], 0.0).to(io_ty)
                        dq_off = tl.dot(dp_off, k_off_m.to(io_ty), out_dtype=tl.float32)
                        dk_off = tl.dot(tl.trans(dp_off), q_off.to(io_ty), out_dtype=tl.float32)

                        dq_r += dq_off * dec_q
                        dgk_r += dq_off * q_off
                        dk_sc += dk_off * dec_k
                        dgk_sc -= dk_off * k_off_m
                        wrote_sc = tl.full([], 1, tl.int32)

                    # Piece B + C: Diagonal rows (j0 <= p_r <= j_end)
                    m_in_sub = valid_r & (p_r >= j0) & (p_r <= j_end)
                    has_diag = tl.max(m_in_sub.to(tl.int32), axis=0)
                    has_mini_huge = tl.full([], 0, tl.int32)
                    p_lo_s = tl.full([], 0, tl.int32)
                    p_hi_s = tl.full([], 0, tl.int32)
                    if has_diag > 0:
                        p_lo_s = tl.min(tl.where(m_in_sub, p_r, j_end), axis=0)
                        p_hi_s = tl.max(tl.where(m_in_sub, p_r, j0), axis=0)

                        # Piece B: Strict prefix j < p_lo_s (100% Tensor Core, ALL exponents <= 0!)
                        if p_lo_s > j0:
                            g_pre = tl.load(
                                event_gk_ptr + ((c_start + p_lo_s - 1) * H + head) * K + k_off,
                                mask=mk,
                                other=0.0,
                            ).to(tl.float32)
                            m_pre_j = valid_j & (j_idx < p_lo_s)
                            dec_qp = tl.where(m_in_sub[:, None], tl.exp2(tl.minimum(gk_r - g_pre[None, :], 0.0)), 0.0)
                            dec_kp = tl.where(m_pre_j[:, None], tl.exp2(tl.minimum(g_pre[None, :] - gk_sc, 0.0)), 0.0)
                            q_pre = q_blk * dec_qp
                            k_pre = k_sc * dec_kp
                            p_pre = tl.dot(q_pre.to(io_ty), tl.trans(k_pre.to(io_ty)), out_dtype=tl.float32)
                            m_pj = m_in_sub[:, None] & m_pre_j[None, :]
                            dw_acc += tl.sum(tl.where(m_pj, dp_unw * p_pre, 0.0), axis=1)
                            dp_p = tl.where(m_pj, dp_unw * rw[:, None], 0.0).to(io_ty)
                            dq_p = tl.dot(dp_p, k_pre.to(io_ty), out_dtype=tl.float32)
                            dk_p = tl.dot(tl.trans(dp_p), q_pre.to(io_ty), out_dtype=tl.float32)

                            dq_r += dq_p * dec_qp
                            dgk_r += dq_p * q_pre
                            dk_sc += dk_p * dec_kp
                            dgk_sc -= dk_p * k_pre
                            wrote_sc = tl.full([], 1, tl.int32)

                        # Piece C: Tight diagonal band j in [p_lo_s .. p_hi_s]
                        g_lo = tl.load(
                            event_gk_ptr + ((c_start + p_lo_s) * H + head) * K + k_off,
                            mask=mk,
                            other=0.0,
                        ).to(tl.float32)
                        mini_span = tl.max(tl.where(m_in_sub[:, None] & mk[None, :], g_lo[None, :] - gk_r, 0.0), axis=1)
                        has_mini_huge = tl.max((m_in_sub & (mini_span > 60.0)).to(tl.int32), axis=0)
                        if has_mini_huge == 0:
                            m_band_j = valid_j & (j_idx >= p_lo_s) & (j_idx <= p_hi_s)
                            dec_qd = tl.where(m_in_sub[:, None], tl.exp2(tl.minimum(gk_r - g_lo[None, :], 0.0)), 0.0)
                            dec_kd = tl.where(
                                m_band_j[:, None],
                                tl.exp2(tl.minimum(tl.maximum(g_lo[None, :] - gk_sc, 0.0), 60.0)),
                                0.0,
                            )
                            q_d = q_blk * dec_qd
                            k_d = k_sc * dec_kd
                            p_diag = tl.dot(q_d.to(io_ty), tl.trans(k_d.to(io_ty)), out_dtype=tl.float32)
                            m_dc = m_in_sub[:, None] & m_band_j[None, :] & (p_r[:, None] >= j_idx[None, :])
                            dw_acc += tl.sum(tl.where(m_dc, dp_unw * p_diag, 0.0), axis=1)
                            dp_d = tl.where(m_dc, dp_unw * rw[:, None], 0.0).to(io_ty)
                            dq_d = tl.dot(dp_d, k_d.to(io_ty), out_dtype=tl.float32)
                            dk_d = tl.dot(tl.trans(dp_d), q_d.to(io_ty), out_dtype=tl.float32)

                            dq_r += dq_d * dec_qd
                            dgk_r += dq_d * q_d
                            dk_sc += dk_d * dec_kd
                            dgk_sc -= dk_d * k_d
                            wrote_sc = tl.full([], 1, tl.int32)

                    if wrote_sc > 0:
                        sc_addr = (ev_j[:, None] * H + head) * K + k_off[None, :]
                        sc_mask = valid_j[:, None] & mk[None, :]
                        if split_cnt > 1:
                            tl.atomic_add(devent_k_ptr + sc_addr, dk_sc, mask=sc_mask)
                            tl.atomic_add(devent_gk_nat_ptr + sc_addr, dgk_sc, mask=sc_mask)
                        else:
                            prev_dk = tl.load(devent_k_ptr + sc_addr, mask=sc_mask, other=0.0).to(tl.float32)
                            prev_dg = tl.load(devent_gk_nat_ptr + sc_addr, mask=sc_mask, other=0.0).to(tl.float32)
                            tl.store(devent_k_ptr + sc_addr, prev_dk + dk_sc, mask=sc_mask)
                            tl.store(devent_gk_nat_ptr + sc_addr, prev_dg + dgk_sc, mask=sc_mask)

                    if has_mini_huge > 0:
                        jj_lo = p_lo_s - j0
                        jj_hi = tl.minimum(p_hi_s - j0 + 1, sub_len)
                        for jj in range(jj_lo, jj_hi):
                            j_cur = j0 + jj
                            m_d = m_in_sub & (p_r >= j_cur)
                            ev_cur = c_start + j_cur
                            k_j = tl.load(
                                event_k_ptr + (ev_cur * H + head) * K + k_off,
                                mask=mk,
                                other=0.0,
                            ).to(tl.float32)
                            gk_j = tl.load(
                                event_gk_ptr + (ev_cur * H + head) * K + k_off,
                                mask=mk,
                                other=0.0,
                            ).to(tl.float32)
                            dec_d = tl.where(m_d[:, None], tl.exp2(tl.minimum(gk_r - gk_j[None, :], 0.0)), 0.0)
                            q_dec = q_blk * dec_d
                            qk_d = q_dec * k_j[None, :]
                            p_col = tl.sum(qk_d, axis=1)
                            dp_u_col = tl.sum(tl.where(bc_off[None, :] == jj, dp_unw, 0.0), axis=1)
                            dp_col = tl.where(m_d, dp_u_col * rw, 0.0)
                            dw_acc += tl.where(m_d, dp_u_col * p_col, 0.0)

                            dq_r += (dp_col[:, None] * dec_d) * k_j[None, :]
                            dk_j_add = tl.sum(dp_col[:, None] * q_dec, axis=0)
                            dg_term = dp_col[:, None] * qk_d
                            dgk_r += dg_term
                            dgk_j_add = -tl.sum(dg_term, axis=0)

                            j_addr = (ev_cur * H + head) * K + k_off
                            if split_cnt > 1:
                                tl.atomic_add(devent_k_ptr + j_addr, dk_j_add, mask=mk)
                                tl.atomic_add(devent_gk_nat_ptr + j_addr, dgk_j_add, mask=mk)
                            else:
                                prev_dk1 = tl.load(devent_k_ptr + j_addr, mask=mk, other=0.0).to(tl.float32)
                                prev_dg1 = tl.load(devent_gk_nat_ptr + j_addr, mask=mk, other=0.0).to(tl.float32)
                                tl.store(devent_k_ptr + j_addr, prev_dk1 + dk_j_add, mask=mk)
                                tl.store(devent_gk_nat_ptr + j_addr, prev_dg1 + dgk_j_add, mask=mk)

            # Store conflict-free per-edge dq_edge and dw_edge
            tl.store(
                dq_edge_ptr + (eid[:, None] * H + head) * K + k_off[None, :],
                dq_r,
                mask=valid_r[:, None] & mk[None, :],
            )
            tl.store(dw_edge_ptr + eid * H + head, dw_acc, mask=valid_r)

            # Pass #4E: Coalesced scatter-add of dgk_r into devent_gk_nat.
            # task_owner_local_ptr (p_r) is monotonically non-decreasing within an owner chunk,
            # so the QB=32 valid rows typically touch only 1..4 distinct p_safe positions.
            # Reducing identical p_safe rows in-register eliminates 8x-32x L2 FP32 atomic contention
            # and avoids global atomics completely when split_cnt == 1.
            p_lo = tl.min(tl.where(valid_r, p_safe, c_len), axis=0)
            p_hi = tl.max(tl.where(valid_r, p_safe, -1), axis=0)
            if p_hi >= p_lo:
                if (p_hi - p_lo) <= 15:
                    for p_val in range(p_lo, p_hi + 1):
                        m_p = valid_r & (p_safe == p_val)
                        has_p = tl.max(m_p.to(tl.int32), axis=0)
                        if has_p > 0:
                            dg_p = tl.sum(tl.where(m_p[:, None], dgk_r, 0.0), axis=0)
                            ev_p = c_start + p_val
                            p_addr = (ev_p * H + head) * K + k_off
                            if split_cnt > 1:
                                tl.atomic_add(devent_gk_nat_ptr + p_addr, dg_p, mask=mk)
                            else:
                                prev_g = tl.load(devent_gk_nat_ptr + p_addr, mask=mk, other=0.0).to(tl.float32)
                                tl.store(devent_gk_nat_ptr + p_addr, prev_g + dg_p, mask=mk)
                else:
                    r_addr = ((c_start + p_safe[:, None].to(tl.int64)) * H + head) * K + k_off[None, :]
                    tl.atomic_add(devent_gk_nat_ptr + r_addr, dgk_r, mask=valid_r[:, None] & mk[None, :])

    @triton.jit
    def _tc_owner_gk_vjp_dh_du_kernel(
        q_ptr,
        event_k_ptr,
        event_gk_ptr,
        do_ptr,
        rw_ptr,
        task_edge_ids_ptr,
        task_owner_local_ptr,
        chunk_offsets_ptr,
        chunk_lengths_ptr,
        work_owner_ptr,
        work_edge_start_ptr,
        work_edge_end_ptr,
        work_split_count_ptr,
        total_tasks_ptr,
        devent_u_ptr,
        dchunk_ptr,
        scale,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        KR: tl.constexpr,
        CHUNK: tl.constexpr,
        BC: tl.constexpr,
        QB: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Pass 2 split VJP for key-channel sparse readout: (dchunk, devent_u)."""
        task_id = tl.program_id(0).to(tl.int64)
        total_tasks = tl.load(total_tasks_ptr).to(tl.int64)
        if task_id >= total_tasks:
            return
        head = tl.program_id(1).to(tl.int64)
        v_tile = tl.program_id(2).to(tl.int64)

        owner = tl.load(work_owner_ptr + task_id).to(tl.int64)
        edge_start = tl.load(work_edge_start_ptr + task_id).to(tl.int32)
        edge_end = tl.load(work_edge_end_ptr + task_id).to(tl.int32)
        split_cnt = tl.load(work_split_count_ptr + task_id).to(tl.int32)
        c_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)
        c_len = tl.load(chunk_lengths_ptr + owner).to(tl.int32)
        if c_len <= 0:
            return

        k_off = tl.arange(0, BK)
        v_off = v_tile * BV + tl.arange(0, BV)
        mk = k_off < K
        mv = v_off < V
        qb_off = tl.arange(0, QB)
        bc_off = tl.arange(0, BC)
        n_sub = tl.cdiv(c_len, BC)
        io_ty = q_ptr.dtype.element_ty

        dh_acc = tl.zeros((BK, BV), dtype=tl.float32)

        for e_beg in range(edge_start, edge_end, QB):
            e_pos = e_beg + qb_off
            valid_r = e_pos < edge_end
            eid = tl.load(task_edge_ids_ptr + e_pos, mask=valid_r, other=0).to(tl.int64)
            qid = eid // KR
            p_r = tl.load(task_owner_local_ptr + e_pos, mask=valid_r, other=0).to(tl.int32)
            p_safe = tl.where(valid_r, tl.minimum(tl.maximum(p_r, 0), c_len - 1), 0)
            rw = tl.load(rw_ptr + eid, mask=valid_r, other=0.0).to(tl.float32)

            q_blk = tl.load(
                q_ptr + (qid[:, None] * H + head) * K + k_off[None, :],
                mask=valid_r[:, None] & mk[None, :],
                other=0.0,
            ).to(tl.float32)
            gk_r = tl.load(
                event_gk_ptr + ((c_start + p_safe[:, None].to(tl.int64)) * H + head) * K + k_off[None, :],
                mask=valid_r[:, None] & mk[None, :],
                other=0.0,
            ).to(tl.float32)
            do_s = (
                tl.load(
                    do_ptr + (qid[:, None] * H + head) * V + v_off[None, :],
                    mask=valid_r[:, None] & mv[None, :],
                    other=0.0,
                ).to(tl.float32)
                * (scale * rw)[:, None]
            ).to(io_ty)

            q_base = tl.where(valid_r[:, None], q_blk * tl.exp2(tl.minimum(gk_r, 0.0)), 0.0).to(io_ty)
            dh_acc = tl.dot(tl.trans(q_base), do_s, dh_acc, out_dtype=tl.float32)

            p_max = tl.max(tl.where(valid_r, p_r, -1), axis=0)
            p_min = tl.min(tl.where(valid_r, p_r, c_len), axis=0)

            for sc in range(0, n_sub):
                j0 = sc * BC
                if p_max >= j0:
                    j_end = tl.minimum(j0 + BC, c_len) - 1
                    sub_len = j_end - j0 + 1
                    j_idx = j0 + bc_off
                    valid_j = (bc_off < sub_len) & (j_idx < c_len)
                    ev_j = c_start + j_idx.to(tl.int64)

                    k_sc = tl.load(
                        event_k_ptr + (ev_j[:, None] * H + head) * K + k_off[None, :],
                        mask=valid_j[:, None] & mk[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    gk_sc = tl.load(
                        event_gk_ptr + (ev_j[:, None] * H + head) * K + k_off[None, :],
                        mask=valid_j[:, None] & mk[None, :],
                        other=0.0,
                    ).to(tl.float32)

                    if p_max > j_end:
                        m_off = valid_r & (p_r > j_end)
                        g_end = tl.load(
                            event_gk_ptr + ((c_start + j_end) * H + head) * K + k_off,
                            mask=mk,
                            other=0.0,
                        ).to(tl.float32)
                        q_off = tl.where(
                            m_off[:, None],
                            q_blk * tl.exp2(tl.minimum(gk_r - g_end[None, :], 0.0)),
                            0.0,
                        ).to(io_ty)
                        k_off_m = tl.where(
                            valid_j[:, None],
                            k_sc * tl.exp2(tl.minimum(g_end[None, :] - gk_sc, 0.0)),
                            0.0,
                        ).to(io_ty)
                        p_sc = tl.dot(q_off, tl.trans(k_off_m), out_dtype=tl.float32)
                    else:
                        p_sc = tl.zeros((QB, BC), dtype=tl.float32)

                    m_in_sub = valid_r & (p_r >= j0) & (p_r <= j_end)
                    has_diag = tl.max(m_in_sub.to(tl.int32), axis=0)
                    if has_diag > 0:
                        p_lo_s = tl.min(tl.where(m_in_sub, p_r, j_end), axis=0)
                        p_hi_s = tl.max(tl.where(m_in_sub, p_r, j0), axis=0)

                        if p_lo_s > j0:
                            g_pre = tl.load(
                                event_gk_ptr + ((c_start + p_lo_s - 1) * H + head) * K + k_off,
                                mask=mk,
                                other=0.0,
                            ).to(tl.float32)
                            m_pre_j = valid_j & (j_idx < p_lo_s)
                            q_pre = tl.where(
                                m_in_sub[:, None],
                                q_blk * tl.exp2(tl.minimum(gk_r - g_pre[None, :], 0.0)),
                                0.0,
                            ).to(io_ty)
                            k_pre = tl.where(
                                m_pre_j[:, None],
                                k_sc * tl.exp2(tl.minimum(g_pre[None, :] - gk_sc, 0.0)),
                                0.0,
                            ).to(io_ty)
                            p_pre = tl.dot(q_pre, tl.trans(k_pre), out_dtype=tl.float32)
                            p_sc = tl.where(m_in_sub[:, None] & m_pre_j[None, :], p_pre, p_sc)

                        g_lo = tl.load(
                            event_gk_ptr + ((c_start + p_lo_s) * H + head) * K + k_off,
                            mask=mk,
                            other=0.0,
                        ).to(tl.float32)
                        mini_span = tl.max(tl.where(m_in_sub[:, None] & mk[None, :], g_lo[None, :] - gk_r, 0.0), axis=1)
                        has_mini_huge = tl.max((m_in_sub & (mini_span > 60.0)).to(tl.int32), axis=0)
                        if has_mini_huge == 0:
                            m_band_j = valid_j & (j_idx >= p_lo_s) & (j_idx <= p_hi_s)
                            q_d = tl.where(
                                m_in_sub[:, None],
                                q_blk * tl.exp2(tl.minimum(gk_r - g_lo[None, :], 0.0)),
                                0.0,
                            ).to(io_ty)
                            k_d = tl.where(
                                m_band_j[:, None],
                                k_sc * tl.exp2(tl.minimum(tl.maximum(g_lo[None, :] - gk_sc, 0.0), 60.0)),
                                0.0,
                            ).to(io_ty)
                            p_diag = tl.dot(q_d, tl.trans(k_d), out_dtype=tl.float32)
                            m_dc = m_in_sub[:, None] & m_band_j[None, :] & (p_r[:, None] >= j_idx[None, :])
                            p_sc = tl.where(m_dc, p_diag, p_sc)
                        else:
                            jj_lo = p_lo_s - j0
                            jj_hi = tl.minimum(p_hi_s - j0 + 1, sub_len)
                            for jj in range(jj_lo, jj_hi):
                                j_cur = j0 + jj
                                m_d = m_in_sub & (p_r >= j_cur)
                                ev_cur = c_start + j_cur
                                k_j = tl.load(
                                    event_k_ptr + (ev_cur * H + head) * K + k_off,
                                    mask=mk,
                                    other=0.0,
                                ).to(tl.float32)
                                gk_j = tl.load(
                                    event_gk_ptr + (ev_cur * H + head) * K + k_off,
                                    mask=mk,
                                    other=0.0,
                                ).to(tl.float32)
                                dec_d = tl.where(m_d[:, None], tl.exp2(tl.minimum(gk_r - gk_j[None, :], 0.0)), 0.0)
                                p_col = tl.sum(q_blk * k_j[None, :] * dec_d, axis=1)
                                p_sc = tl.where(m_d[:, None] & (bc_off[None, :] == jj), p_col[:, None], p_sc)

                    du_sc = tl.dot(tl.trans(p_sc.to(io_ty)), do_s, out_dtype=tl.float32)
                    u_addr = (ev_j[:, None] * H + head) * V + v_off[None, :]
                    u_mask = valid_j[:, None] & mv[None, :]
                    if split_cnt > 1:
                        tl.atomic_add(devent_u_ptr + u_addr, du_sc, mask=u_mask)
                    else:
                        prev_du = tl.load(devent_u_ptr + u_addr, mask=u_mask, other=0.0).to(tl.float32)
                        tl.store(devent_u_ptr + u_addr, prev_du + du_sc, mask=u_mask)

        h_addr = ((owner * H + head) * K + k_off[:, None]) * V + v_off[None, :]
        h_mask = mk[:, None] & mv[None, :]
        if split_cnt > 1:
            tl.atomic_add(dchunk_ptr + h_addr, dh_acc, mask=h_mask)
        else:
            prev_dh = tl.load(dchunk_ptr + h_addr, mask=h_mask, other=0.0).to(tl.float32)
            tl.store(dchunk_ptr + h_addr, prev_dh + dh_acc, mask=h_mask)


# ----------------------------------------------------------------------
# Python Host Wrappers
# ----------------------------------------------------------------------


def extract_boundary_index_gk_fwd(
    chunk_states: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_gk_cumsum: torch.Tensor,
    initial_state: torch.Tensor | None,
    rank_table: torch.Tensor,
    chunk_prefix: torch.Tensor,
    chunk_offsets: torch.Tensor,
    *,
    refresh_interval: int,
    num_experts: int,
    index_dim: int,
    chunk_size: int = 64,
    out_dtype: torch.dtype = torch.bfloat16,
    chunk_indices: torch.Tensor | None = None,
    chunk_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract exact key-channel boundary index ``Z [B, N_b, H, K, E, R]``."""
    batch, _, length = rank_table.shape
    num_boundaries = ceil(length / refresh_interval)
    ek = _squeeze_compact(event_k, 3)
    eu = _squeeze_compact(event_v_new, 3)
    egk = _squeeze_compact(event_gk_cumsum, 3).float()
    cs = _squeeze_compact(chunk_states, 4)
    heads, key_dim = ek.shape[1], ek.shape[2]
    value_dim = eu.shape[2]
    has_init = initial_state is not None
    bk = max(16, triton.next_power_of_2(key_dim))
    br = max(4, triton.next_power_of_2(index_dim))

    if (
        not has_init
        and chunk_indices is not None
        and chunk_lengths is not None
        and index_dim <= 8
        and ek.is_cuda
        and triton is not None
    ):
        out_z = torch.zeros(
            (batch, num_boundaries, heads, key_dim, num_experts, index_dim),
            device=ek.device,
            dtype=out_dtype,
        )
        num_chunks = int(chunk_lengths.numel())
        if num_chunks > 0:
            _extract_boundary_index_gk_fwd_owner_smallr_kernel[(num_chunks, heads)](
                cs,
                ek,
                eu,
                egk,
                rank_table.contiguous(),
                chunk_indices.contiguous(),
                chunk_offsets.contiguous(),
                chunk_lengths.contiguous(),
                out_z,
                length,
                num_boundaries,
                refresh_interval,
                num_experts,
                batch * num_experts,
                H=heads,
                K=key_dim,
                V=value_dim,
                R=index_dim,
                CHUNK=chunk_size,
                BK=bk,
                BR=br,
                num_warps=4,
            )
        return out_z

    out_z = torch.empty(
        (batch, num_boundaries, heads, key_dim, num_experts, index_dim),
        device=ek.device,
        dtype=out_dtype,
    )
    init_arg = initial_state.contiguous() if has_init else cs
    _extract_boundary_index_gk_fwd_kernel[(batch * num_boundaries * num_experts, heads)](
        cs,
        ek,
        eu,
        egk,
        init_arg,
        rank_table.contiguous(),
        chunk_prefix.contiguous(),
        chunk_offsets.contiguous(),
        out_z,
        length,
        num_boundaries,
        refresh_interval,
        num_experts,
        H=heads,
        K=key_dim,
        V=value_dim,
        R=index_dim,
        CHUNK=chunk_size,
        BK=bk,
        BR=br,
        HAS_INIT=has_init,
        num_warps=4,
    )
    return out_z


def extract_boundary_index_gk_bwd(
    grad_z: torch.Tensor,
    boundary_z: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_gk_cumsum: torch.Tensor,
    rank_table: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_offsets: torch.Tensor,
    chunk_lengths: torch.Tensor,
    *,
    refresh_interval: int,
    num_experts: int,
    index_dim: int,
    num_chunks: int,
    num_events: int,
    has_init: bool,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Deterministic zero-atomic VJP of key-channel boundary index extraction."""
    batch, _, length = rank_table.shape
    num_boundaries = grad_z.shape[1]
    ek = _squeeze_compact(event_k, 3)
    eu = _squeeze_compact(event_v_new, 3)
    egk = _squeeze_compact(event_gk_cumsum, 3).float()
    heads, key_dim = ek.shape[1], ek.shape[2]
    value_dim = eu.shape[2]
    device = ek.device

    d_chunk_r = torch.zeros((num_chunks, heads, key_dim, index_dim), device=device, dtype=torch.float32)
    d_event_k = torch.zeros((num_events, heads, key_dim), device=device, dtype=torch.float32)
    d_event_u_r = torch.zeros((num_events, heads, index_dim), device=device, dtype=torch.float32)
    d_event_gk_nat = torch.zeros((num_events, heads, key_dim), device=device, dtype=torch.float32)
    d_init_r = (
        torch.zeros((batch, heads, num_experts, key_dim, index_dim), device=device, dtype=torch.float32)
        if has_init
        else None
    )

    bk = max(16, triton.next_power_of_2(key_dim))
    br = max(4, triton.next_power_of_2(index_dim))
    if num_chunks > 0:
        _extract_boundary_index_gk_bwd_owner_rev_kernel[(num_chunks, heads)](
            grad_z.contiguous(),
            boundary_z.contiguous(),
            ek,
            eu,
            egk,
            rank_table.contiguous(),
            chunk_indices.contiguous(),
            chunk_offsets.contiguous(),
            chunk_lengths.contiguous(),
            d_chunk_r,
            d_event_k,
            d_event_u_r,
            d_event_gk_nat,
            length,
            num_boundaries,
            refresh_interval,
            num_experts,
            batch * num_experts,
            H=heads,
            K=key_dim,
            V=value_dim,
            R=index_dim,
            CHUNK=chunk_size,
            BK=bk,
            BR=br,
            num_warps=4,
        )
    if has_init and d_init_r is not None:
        _extract_boundary_index_bwd_init_kernel[(batch * num_experts, heads)](
            grad_z.contiguous(),
            rank_table.contiguous(),
            d_init_r,
            length,
            num_boundaries,
            refresh_interval,
            num_experts,
            H=heads,
            K=key_dim,
            R=index_dim,
            BK=bk,
            BR=br,
            num_warps=4,
        )
    return d_chunk_r, d_event_k, d_event_u_r, d_event_gk_nat, d_init_r


def compact_owner_readout_gk_fwd_tc(
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_gk_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor | None,
    read_weight: torch.Tensor,
    *,
    chunk_offsets: torch.Tensor,
    chunk_lengths: torch.Tensor,
    owner_offsets: torch.Tensor,
    task_edge_ids: torch.Tensor,
    task_owner_local_rank: torch.Tensor,
    num_chunks: int,
    num_edges: int,
    chunk_size: int,
    scale: float,
    init_offsets: torch.Tensor | None = None,
    num_streams: int = 0,
    query_tile: int = 32,
    rows_per_task: int = 256,
    bv: int = 64,
    owner_queue: CompactOwnerQueue | None = None,
    init_queue: CompactOwnerQueue | None = None,
    read_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Overflow-free BF16 Tensor Core owner-major sparse readout for key-channel gk."""
    batch, length, heads, key_dim = q.shape
    topk = read_weight.shape[-1]
    ek = _squeeze_compact(event_k, 3)
    eu = _squeeze_compact(event_v_new, 3)
    egk = _squeeze_compact(event_gk_cumsum, 3).float()
    cs = _squeeze_compact(chunk_states, 4)
    value_dim = eu.shape[-1]
    q_flat = q.contiguous().reshape(batch * length, heads, key_dim)
    rw_flat = read_weight.contiguous().reshape(-1).float()

    edge_out = torch.zeros((batch * length * topk, heads, value_dim), device=q.device, dtype=q.dtype)
    bk = max(16, triton.next_power_of_2(key_dim))
    bv_eff = min(bv, max(16, triton.next_power_of_2(value_dim)))
    nv_tiles = triton.cdiv(value_dim, bv_eff)
    chunk_pow2 = max(16, triton.next_power_of_2(chunk_size))

    if initial_state is not None and init_offsets is not None and num_streams > 0:
        if init_queue is None:
            init_queue = build_compact_owner_queue(
                init_offsets, num_streams, num_edges, offset_base=0, rows_per_task=rows_per_task
            )
        if init_queue.max_tasks_bound > 0:
            init_se = initial_state.permute(0, 2, 1, 3, 4).reshape(num_streams, heads, key_dim, value_dim).contiguous()
            _tc_initial_readout_fwd_kernel[(init_queue.max_tasks_bound, heads, nv_tiles)](
                q_flat,
                init_se,
                rw_flat,
                task_edge_ids,
                init_queue.work_owner,
                init_queue.work_edge_start,
                init_queue.work_edge_end,
                init_queue.total_tasks_dev,
                edge_out,
                float(scale),
                q_flat.stride(0),
                q_flat.stride(1),
                init_se.stride(0),
                init_se.stride(1),
                init_se.stride(2),
                edge_out.stride(0),
                edge_out.stride(1),
                K=key_dim,
                V=value_dim,
                KR=topk,
                QB=query_tile,
                BK=bk,
                BV=bv_eff,
                num_warps=4,
                num_stages=2,
            )

    if num_chunks > 0:
        if owner_queue is None:
            owner_queue = build_compact_owner_queue(
                owner_offsets, num_chunks, num_edges, offset_base=1, rows_per_task=rows_per_task
            )
        if owner_queue.max_tasks_bound > 0:
            fwd_warps = 8 if (bv_eff >= 128 and key_dim >= 128) else 4
            _tc_owner_gk_readout_fwd_kernel[(owner_queue.max_tasks_bound, heads, nv_tiles)](
                q_flat,
                ek,
                eu,
                egk,
                cs,
                rw_flat,
                task_edge_ids,
                task_owner_local_rank,
                chunk_offsets,
                chunk_lengths,
                owner_queue.work_owner,
                owner_queue.work_edge_start,
                owner_queue.work_edge_end,
                owner_queue.total_tasks_dev,
                edge_out,
                float(scale),
                H=heads,
                K=key_dim,
                V=value_dim,
                KR=topk,
                CHUNK=chunk_pow2,
                BC=16,
                QB=query_tile,
                BK=bk,
                BV=bv_eff,
                num_warps=fwd_warps,
                num_stages=1,
            )

    if topk == 1:
        return edge_out.view(batch, length, heads, value_dim)
    if 2 <= topk <= 8 and q.is_cuda and triton is not None:
        total_tokens = batch * length
        out = torch.empty((batch, length, heads, value_dim), device=q.device, dtype=q.dtype)
        bv_sum = max(16, triton.next_power_of_2(value_dim))
        block_n = 16
        has_adapt = read_idx is not None
        ridx_arg = read_idx.reshape(-1).contiguous() if has_adapt else edge_out
        _fused_sum_topk_out_kernel[(triton.cdiv(total_tokens, block_n), heads)](
            edge_out,
            ridx_arg,
            out.reshape(total_tokens, heads, value_dim),
            total_tokens,
            H=heads,
            V=value_dim,
            KR=topk,
            BV=bv_sum,
            BLOCK_N=block_n,
            HAS_ADAPTIVE_MASK=has_adapt,
            num_warps=4,
        )
        return out
    return edge_out.view(batch, length, topk, heads, value_dim).sum(dim=2, dtype=torch.float32).to(q.dtype)


def compact_owner_readout_gk_vjp_tc(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_gk_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor | None,
    read_weight: torch.Tensor,
    *,
    chunk_offsets: torch.Tensor,
    chunk_lengths: torch.Tensor,
    owner_offsets: torch.Tensor,
    task_edge_ids: torch.Tensor,
    task_owner_local_rank: torch.Tensor,
    num_chunks: int,
    num_edges: int,
    chunk_size: int,
    scale: float,
    init_offsets: torch.Tensor | None = None,
    num_streams: int = 0,
    query_tile: int = 32,
    rows_per_task: int = 256,
    bv: int = 64,
    owner_queue: CompactOwnerQueue | None = None,
    init_queue: CompactOwnerQueue | None = None,
    read_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Split BF16 Tensor Core VJP for key-channel sparse readout."""
    batch, length, heads, key_dim = q.shape
    topk = read_weight.shape[-1]
    ek = _squeeze_compact(event_k, 3)
    eu = _squeeze_compact(event_v_new, 3)
    egk = _squeeze_compact(event_gk_cumsum, 3).float()
    cs = _squeeze_compact(chunk_states, 4)
    value_dim = eu.shape[-1]
    num_events = ek.shape[0]
    q_flat = q.contiguous().reshape(batch * length, heads, key_dim)
    do_flat = grad_output.contiguous().reshape(batch * length, heads, value_dim)
    rw_flat = read_weight.contiguous().reshape(-1).float()

    bk = max(16, triton.next_power_of_2(key_dim))
    bv_inner = min(128, max(16, triton.next_power_of_2(value_dim)))
    bv_p2 = min(bv, max(16, triton.next_power_of_2(value_dim)))
    nv_p2 = triton.cdiv(value_dim, bv_p2)
    chunk_pow2 = max(16, triton.next_power_of_2(chunk_size))

    dq_edge = torch.zeros((batch * length * topk, heads, 1, key_dim), device=q.device, dtype=torch.float32)
    dw_edge = torch.zeros((batch * length * topk, heads, 1), device=q.device, dtype=torch.float32)
    devent_k = torch.zeros((num_events, heads, key_dim), device=q.device, dtype=torch.float32)
    devent_u = torch.zeros((num_events, heads, value_dim), device=q.device, dtype=torch.float32)
    devent_gk_nat = torch.zeros((num_events, heads, key_dim), device=q.device, dtype=torch.float32)
    dchunk = torch.zeros((num_chunks, heads, key_dim, value_dim), device=q.device, dtype=torch.float32)
    dinitial: torch.Tensor | None = None

    if initial_state is not None and init_offsets is not None and num_streams > 0:
        dinitial_se = torch.zeros((num_streams, heads, key_dim, value_dim), device=q.device, dtype=torch.float32)
        if init_queue is None:
            init_queue = build_compact_owner_queue(
                init_offsets, num_streams, num_edges, offset_base=0, rows_per_task=rows_per_task
            )
        if init_queue.max_tasks_bound > 0:
            init_se = initial_state.permute(0, 2, 1, 3, 4).reshape(num_streams, heads, key_dim, value_dim).contiguous()
            bv_init = max(16, triton.next_power_of_2(value_dim))
            _tc_initial_readout_vjp_kernel[(init_queue.max_tasks_bound, heads, 1)](
                q_flat,
                init_se,
                do_flat,
                rw_flat,
                task_edge_ids,
                init_queue.work_owner,
                init_queue.work_edge_start,
                init_queue.work_edge_end,
                init_queue.work_split_count,
                init_queue.total_tasks_dev,
                dq_edge,
                dw_edge,
                dinitial_se,
                float(scale),
                q_flat.stride(0),
                q_flat.stride(1),
                init_se.stride(0),
                init_se.stride(1),
                init_se.stride(2),
                do_flat.stride(0),
                do_flat.stride(1),
                dq_edge.stride(0),
                dq_edge.stride(1),
                dq_edge.stride(2),
                dw_edge.stride(0),
                dw_edge.stride(1),
                dinitial_se.stride(0),
                dinitial_se.stride(1),
                dinitial_se.stride(2),
                K=key_dim,
                V=value_dim,
                KR=topk,
                QB=query_tile,
                BK=bk,
                BV=bv_init,
                num_warps=4,
                num_stages=2,
            )
        num_experts = initial_state.shape[2]
        dinitial = dinitial_se.reshape(batch, num_experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4).contiguous()

    if num_chunks > 0:
        if owner_queue is None:
            owner_queue = build_compact_owner_queue(
                owner_offsets, num_chunks, num_edges, offset_base=1, rows_per_task=rows_per_task
            )
        if owner_queue.max_tasks_bound > 0:
            dq_edge_1 = dq_edge.squeeze(2)
            dw_edge_1 = dw_edge.squeeze(2)
            p1_warps = 8 if key_dim > 64 else 4
            _tc_owner_gk_vjp_dq_dk_dg_kernel[(owner_queue.max_tasks_bound, heads)](
                q_flat,
                ek,
                eu,
                egk,
                cs,
                do_flat,
                rw_flat,
                task_edge_ids,
                task_owner_local_rank,
                chunk_offsets,
                chunk_lengths,
                owner_queue.work_owner,
                owner_queue.work_edge_start,
                owner_queue.work_edge_end,
                owner_queue.work_split_count,
                owner_queue.total_tasks_dev,
                dq_edge_1,
                dw_edge_1,
                devent_k,
                devent_gk_nat,
                float(scale),
                H=heads,
                K=key_dim,
                V=value_dim,
                KR=topk,
                CHUNK=chunk_pow2,
                BC=16,
                QB=query_tile,
                BK=bk,
                BV_INNER=bv_inner,
                num_warps=p1_warps,
                num_stages=1,
            )
            p2_warps = 8 if (bv_p2 >= 128 and key_dim >= 128) else 4
            _tc_owner_gk_vjp_dh_du_kernel[(owner_queue.max_tasks_bound, heads, nv_p2)](
                q_flat,
                ek,
                egk,
                do_flat,
                rw_flat,
                task_edge_ids,
                task_owner_local_rank,
                chunk_offsets,
                chunk_lengths,
                owner_queue.work_owner,
                owner_queue.work_edge_start,
                owner_queue.work_edge_end,
                owner_queue.work_split_count,
                owner_queue.total_tasks_dev,
                devent_u,
                dchunk,
                float(scale),
                H=heads,
                K=key_dim,
                V=value_dim,
                KR=topk,
                CHUNK=chunk_pow2,
                BC=16,
                QB=query_tile,
                BK=bk,
                BV=bv_p2,
                num_warps=p2_warps,
                num_stages=1,
            )

    if 2 <= topk <= 8 and q.is_cuda and triton is not None:
        total_tokens = batch * length
        dq = torch.empty((batch, length, heads, key_dim), device=q.device, dtype=torch.float32)
        dread_weight = torch.empty((batch, length, topk), device=q.device, dtype=torch.float32)
        bh = max(8, triton.next_power_of_2(heads))
        has_adapt = read_idx is not None
        ridx_arg = read_idx.reshape(-1).contiguous() if has_adapt else dq_edge
        _fused_reduce_dq_dw_topk_kernel[(total_tokens,)](
            dq_edge.view(total_tokens * topk, heads, key_dim),
            dw_edge.view(total_tokens * topk, heads),
            ridx_arg,
            dq.reshape(total_tokens, heads, key_dim),
            dread_weight.reshape(total_tokens * topk),
            H=heads,
            K=key_dim,
            KR=topk,
            BH=bh,
            BK=bk,
            HAS_ADAPTIVE_MASK=has_adapt,
            num_warps=4,
        )
    else:
        dq = dq_edge.view(batch, length, topk, heads, key_dim).sum(dim=2, dtype=torch.float32)
        dread_weight = dw_edge.view(batch, length, topk, heads).sum(dim=3, dtype=torch.float32)

    return dq, devent_k, devent_u, devent_gk_nat, dchunk, dinitial, dread_weight


# ----------------------------------------------------------------------
# End-to-End Autograd Function & Public Entrypoint
# ----------------------------------------------------------------------


class _FastExactProjectedGkFn(torch.autograd.Function):
    """End-to-end BF16 TC Exact Projected State Routing for Key-Channel Decay (KDA-EW / GDN2)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        b_erase: torch.Tensor,
        w_write: torch.Tensor,
        address: torch.Tensor,
        index_proj: torch.Tensor,
        gamma: torch.Tensor,
        initial_state: torch.Tensor | None,
        write_idx: torch.Tensor,
        forced_read_idx: torch.Tensor | None,
        forced_read_weight: torch.Tensor | None,
        mode: str,
        read_topk: int,
        routing_chunk_size: int,
        write_chunk_size: int,
        scale: float,
        route_scale: float,
        tie_break_epsilon: float,
        output_final_state: bool,
        rms_norm_dynamic: bool,
        dyn_norm_mode: str | None,
        dyn_bound: float,
        dyn_tau: float,
        vjp_bv: int,
        mask_unwritten_reads: bool,
        adaptive_k_mode: str,
        adaptive_k_min: int,
        adaptive_k_tau: float,
        pending_active_edges: torch.Tensor | None,
        boundary_only_index: bool,
    ):
        batch, length, heads, key_dim = q.shape
        value_dim = v.shape[-1]
        num_experts = address.shape[-2]
        index_dim = index_proj.shape[-1]
        io_dtype = q.dtype
        has_init = initial_state is not None
        eff_dyn_mode = dyn_norm_mode if dyn_norm_mode is not None else ("rms" if rms_norm_dynamic else "none")
        use_adaptive_k = str(adaptive_k_mode) in ("nucleus", "sparsemax", "entmax15", "softmax_scaled")

        # 1. Zero-sort write plan + compact key-channel transition
        wcomp = build_write_plan_components(write_idx, num_experts, chunk_size=write_chunk_size)
        event_k, event_v, event_g, event_b, event_w = gather_compact_gk(
            k, v, g, b_erase, w_write, wcomp["sorted_token_ids"]
        )
        compact_initial = None
        if has_init:
            compact_initial = (
                initial_state.permute(0, 2, 1, 3, 4)
                .reshape(batch * num_experts, heads, key_dim, value_dim)
                .contiguous()
            )

        chunk_offsets_h = wcomp["chunk_prefix"].to(torch.long)
        gk_cumsum, Akk, w_wy, u_wy, kg, chunk_states, event_v_new, compact_final = write_only_gk_fwd(
            event_k,
            event_v,
            event_g,
            event_b,
            event_w,
            cu_seqlens=wcomp["cu_seqlens"],
            cu_seqlens_pad=wcomp["cu_seqlens_pad"],
            chunk_indices=wcomp["chunk_indices"],
            chunk_offsets_h=chunk_offsets_h,
            initial_state=compact_initial,
            output_final_state=output_final_state,
            mode=mode,
            chunk_size=write_chunk_size,
        )

        # 2. Key-channel boundary state index Z_pre [B, N_tiles, H, K, E, R]
        boundary_z = extract_boundary_index_gk_fwd(
            chunk_states=chunk_states,
            event_k=event_k,
            event_v_new=event_v_new,
            event_gk_cumsum=gk_cumsum,
            initial_state=initial_state,
            rank_table=wcomp["rank_table"],
            chunk_prefix=wcomp["chunk_prefix"],
            chunk_offsets=wcomp["chunk_offsets"],
            refresh_interval=routing_chunk_size,
            num_experts=num_experts,
            index_dim=index_dim,
            chunk_size=write_chunk_size,
            out_dtype=io_dtype,
            chunk_indices=wcomp["chunk_indices"],
            chunk_lengths=wcomp["chunk_lengths"],
        )

        # 3. Static scores + exact (or boundary-only) dynamic scores
        if address.ndim == 3:
            q_flat_s = q.contiguous().reshape(-1, heads * key_dim)
            addr_flat_s = address.permute(1, 0, 2).reshape(num_experts, heads * key_dim).to(io_dtype)
            static_mean = (
                torch.matmul(q_flat_s, addr_flat_s.t()).reshape(batch, length, num_experts).float()
                * (route_scale / float(heads))
            )
        else:
            q_mean_h = q.mean(dim=2, dtype=torch.float32)
            static_mean = torch.matmul(q_mean_h, address.float().t()) * route_scale

        if index_proj.ndim == 3:
            m_io = fused_per_head_index_proj_fwd(q, index_proj)
        else:
            m_io = torch.matmul(q, index_proj.to(io_dtype)).contiguous()

        written_mask = (
            compute_causal_written_mask(write_idx, num_experts, has_initial_state=has_init)
            if mask_unwritten_reads
            else None
        )

        ur_orig = _unpack_event_ur(event_v_new, wcomp["inverse_write_pos"], batch, length, index_dim, io_dtype)
        num_tiles = ceil(length / routing_chunk_size)
        g_orig_f32 = g.float().contiguous()
        bk = max(16, triton.next_power_of_2(key_dim))
        br = max(4, triton.next_power_of_2(index_dim))

        if boundary_only_index:
            dynamic_raw = window_proj_dyn_fwd(q, m_io, boundary_z, routing_chunk_size).float().contiguous()
            z_before_event = torch.empty(0, device=q.device, dtype=torch.float32)
            z_end_tile = torch.empty(0, device=q.device, dtype=torch.float32)
        else:
            dynamic_raw = torch.empty((batch, length, heads, num_experts), device=q.device, dtype=torch.float32)
            z_before_event = torch.empty((batch, length, heads, key_dim, index_dim), device=q.device, dtype=torch.float32)
            z_end_tile = torch.empty(
                (batch, num_tiles, heads, key_dim, num_experts, index_dim),
                device=q.device,
                dtype=torch.float32,
            )
            _exact_gk_dyn_score_fwd_kernel[(batch * num_tiles * num_experts, heads)](
                q.contiguous(),
                k.contiguous(),
                m_io,
                ur_orig.contiguous(),
                g_orig_f32,
                write_idx.contiguous(),
                boundary_z.contiguous(),
                dynamic_raw,
                z_before_event,
                z_end_tile,
                length,
                num_tiles,
                num_experts,
                H=heads,
                K=key_dim,
                R=index_dim,
                CT=routing_chunk_size,
                BK=bk,
                BR=br,
                num_warps=2 if key_dim <= 64 else 4,
            )

        # 4. Score fusion + Top-K / Entmax / Softmax_scaled
        use_fused_score = (
            q.is_cuda
            and triton is not None
            and 2 <= read_topk <= 8
            and forced_read_idx is None
            and forced_read_weight is None
            and eff_dyn_mode in ("none", "rms")
            and (
                (gamma.ndim == 1 and gamma.numel() == heads)
                or (gamma.ndim == 3 and gamma.shape == (batch, length, heads))
            )
        )
        if use_fused_score:
            dyn_inv_rms, dyn_mean, shared_scores, read_idx, read_weight = fused_dyn_score_top2_fwd(
                static_mean,
                dynamic_raw,
                gamma,
                scale=scale,
                rms_norm_dynamic=(eff_dyn_mode == "rms"),
                compute_top2=True,
                written_mask=written_mask,
                read_topk=read_topk,
                adaptive_k=use_adaptive_k,
                adaptive_k_mode=adaptive_k_mode if use_adaptive_k else "none",
                adaptive_k_min=adaptive_k_min,
                adaptive_k_tau=adaptive_k_tau,
            )
        else:
            if eff_dyn_mode == "rms":
                dyn_inv_rms = torch.rsqrt(dynamic_raw.square().mean(dim=-1, keepdim=True) + 1e-6)
                dynamic_eff = (dynamic_raw * dyn_inv_rms) * scale
            elif eff_dyn_mode == "tanh_cal":
                dyn_inv_rms = torch.tanh(dynamic_raw / max(float(dyn_tau), 1e-6))
                dynamic_eff = (float(scale) * float(dyn_bound)) * dyn_inv_rms
            else:
                dyn_inv_rms = torch.empty(0, device=q.device)
                dynamic_eff = dynamic_raw
            gamma_bth = _broadcast_gamma_exact(gamma, batch, length, heads)
            dyn_mean = (gamma_bth.unsqueeze(-1) * dynamic_eff).mean(dim=2)
            shared_scores = static_mean + dyn_mean
            if written_mask is not None:
                shared_scores = torch.where(written_mask, shared_scores, torch.full_like(shared_scores, -1.0e4))
            if forced_read_idx is None:
                e_arange = torch.arange(num_experts, device=q.device, dtype=shared_scores.dtype)
                sel_scores = shared_scores - tie_break_epsilon * e_arange
                read_idx = torch.topk(sel_scores, k=read_topk, dim=-1, sorted=True).indices.to(torch.int32)
            else:
                read_idx = forced_read_idx.to(device=q.device, dtype=torch.int32).contiguous()
            sel_vals = shared_scores.gather(-1, read_idx.long().clamp_min(0))
            if forced_read_weight is not None:
                read_weight = forced_read_weight.to(device=q.device, dtype=torch.float32).contiguous()
            elif use_adaptive_k:
                if adaptive_k_mode == "sparsemax":
                    z = sel_vals * float(adaptive_k_tau)
                    csum = torch.cumsum(z, dim=-1)
                    k_1 = torch.arange(1, read_topk + 1, device=q.device, dtype=z.dtype)
                    k_star = ((1.0 + k_1 * z) > csum).sum(dim=-1, keepdim=True).clamp_min(1)
                    theta = (csum.gather(-1, (k_star - 1).long()) - 1.0) / k_star.to(z.dtype)
                    act_mask = torch.arange(read_topk, device=q.device) < k_star
                    read_weight = torch.where(act_mask, (z - theta).clamp_min(0.0), torch.zeros_like(z))
                    read_idx = torch.where(act_mask, read_idx, torch.full_like(read_idx, -1))
                elif adaptive_k_mode == "entmax15":
                    u = (sel_vals - sel_vals[..., :1]) * (0.5 * float(adaptive_k_tau))
                    k_1 = torch.arange(1, read_topk + 1, device=q.device, dtype=u.dtype)
                    csum = torch.cumsum(u, dim=-1)
                    csum2 = torch.cumsum(u * u, dim=-1)
                    mean_m = csum / k_1
                    ss_m = (csum2 - k_1 * mean_m * mean_m).clamp_min(0.0)
                    f_at_um = ss_m + k_1 * (mean_m - u).square()
                    k_star = (f_at_um < 1.0).sum(dim=-1, keepdim=True).clamp_min(1)
                    mean_star = mean_m.gather(-1, (k_star - 1).long())
                    ss_star = ss_m.gather(-1, (k_star - 1).long())
                    theta = mean_star - torch.sqrt((1.0 - ss_star).clamp_min(0.0) / k_star.to(u.dtype))
                    act_mask = torch.arange(read_topk, device=q.device) < k_star
                    read_weight = torch.where(act_mask, (u - theta).clamp_min(0.0).square(), torch.zeros_like(u))
                    read_idx = torch.where(act_mask, read_idx, torch.full_like(read_idx, -1))
                elif adaptive_k_mode == "softmax_scaled":
                    read_weight = torch.softmax(sel_vals * float(adaptive_k_tau), dim=-1)
                else:
                    p_top = torch.softmax(sel_vals, dim=-1)
                    cum_before = torch.cumsum(p_top, dim=-1) - p_top
                    k_min_eff = max(1, min(int(adaptive_k_min), int(read_topk)))
                    act_mask = (torch.arange(read_topk, device=q.device) < k_min_eff) | (cum_before < float(adaptive_k_tau))
                    sel_masked = torch.where(act_mask, sel_vals, torch.full_like(sel_vals, -1.0e9))
                    read_weight = torch.where(act_mask, torch.softmax(sel_masked, dim=-1), torch.zeros_like(sel_vals))
                    read_idx = torch.where(act_mask, read_idx, torch.full_like(read_idx, -1))
            else:
                if (read_idx < 0).any():
                    act_mask = read_idx >= 0
                    sel_masked = torch.where(act_mask, sel_vals, torch.full_like(sel_vals, -1.0e9))
                    read_weight = torch.where(act_mask, torch.softmax(sel_masked, dim=-1), torch.zeros_like(sel_vals))
                else:
                    read_weight = torch.softmax(sel_vals, dim=-1)

        if pending_active_edges is not None:
            with torch.no_grad():
                pending_active_edges[0].add_((read_idx >= 0).sum().to(pending_active_edges.dtype))
                pending_active_edges[1].add_(float(batch * length))

        # 5. Overflow-free BF16 TC owner-major sparse readout
        plans = build_read_plan_from_write_components(
            wcomp, read_idx, num_experts, chunk_size=write_chunk_size, has_initial_state=has_init
        )
        num_streams = batch * num_experts
        rpt_eff = int(os.environ.get("STATE_MOE_GK_RPT", "512"))
        owner_queue = build_compact_owner_queue(
            plans.owner_offsets, plans.num_chunks, plans.num_edges, offset_base=1, rows_per_task=rpt_eff
        )
        init_queue = (
            build_compact_owner_queue(
                plans.init_offsets, num_streams, plans.num_edges, offset_base=0, rows_per_task=rpt_eff
            )
            if has_init
            else None
        )
        output = compact_owner_readout_gk_fwd_tc(
            q=q,
            event_k=event_k,
            event_v_new=event_v_new,
            event_gk_cumsum=gk_cumsum,
            chunk_states=chunk_states,
            initial_state=initial_state,
            read_weight=read_weight,
            chunk_offsets=plans.chunk_offsets,
            chunk_lengths=plans.chunk_lengths,
            owner_offsets=plans.owner_offsets,
            task_edge_ids=plans.task_edge_ids,
            task_owner_local_rank=plans.task_owner_local_rank,
            num_chunks=plans.num_chunks,
            num_edges=plans.num_edges,
            chunk_size=write_chunk_size,
            scale=scale,
            init_offsets=plans.init_offsets,
            num_streams=num_streams,
            query_tile=32,
            rows_per_task=rpt_eff,
            bv=128 if value_dim <= 128 else 64,
            owner_queue=owner_queue,
            init_queue=init_queue,
            read_idx=read_idx if use_adaptive_k else None,
        )

        final_state = None
        if output_final_state and compact_final is not None:
            final_state = (
                compact_final.reshape(batch, num_experts, heads, key_dim, value_dim)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
            )

        saved_init = initial_state if has_init else torch.empty(0, device=q.device, dtype=io_dtype)
        saved_cinit = compact_initial if has_init else torch.empty(0, device=q.device, dtype=io_dtype)
        saved_wm = written_mask.to(torch.int8).contiguous() if written_mask is not None else torch.empty(0, device=q.device, dtype=torch.int8)
        ctx.save_for_backward(
            q,
            k,
            g_orig_f32,
            event_k,
            event_v,
            event_b,
            event_w,
            address,
            index_proj,
            gamma,
            Akk,
            w_wy,
            kg,
            event_v_new,
            gk_cumsum,
            chunk_states,
            boundary_z,
            m_io,
            ur_orig,
            z_before_event,
            z_end_tile,
            dynamic_raw,
            dyn_inv_rms,
            write_idx,
            read_idx,
            read_weight,
            saved_init,
            saved_cinit,
            saved_wm,
        )
        ctx.wcomp = wcomp
        ctx.plans = plans
        ctx.owner_queue = owner_queue
        ctx.init_queue = init_queue
        ctx.has_init = has_init
        ctx.mode = mode
        ctx.g_dtype = g.dtype
        ctx.b_dtype = b_erase.dtype
        ctx.w_dtype = w_write.dtype
        ctx.num_experts = num_experts
        ctx.routing_chunk_size = routing_chunk_size
        ctx.write_chunk_size = write_chunk_size
        ctx.scale = scale
        ctx.route_scale = route_scale
        ctx.eff_dyn_mode = eff_dyn_mode
        ctx.dyn_bound = float(dyn_bound)
        ctx.dyn_tau = max(float(dyn_tau), 1e-6)
        ctx.use_fused_score = use_fused_score
        ctx.has_wm = written_mask is not None
        ctx.vjp_bv = int(vjp_bv)
        ctx.use_adaptive_k = bool(use_adaptive_k)
        ctx.adaptive_k_mode = str(adaptive_k_mode) if use_adaptive_k else "none"
        ctx.adaptive_k_tau = float(adaptive_k_tau)
        ctx.boundary_only_index = bool(boundary_only_index)
        ctx.mark_non_differentiable(read_idx)
        return output, final_state, read_idx, read_weight, shared_scores, static_mean, dyn_mean

    @staticmethod
    def backward(
        ctx,
        grad_output: torch.Tensor | None,
        grad_final_state: torch.Tensor | None,
        grad_read_idx: torch.Tensor | None,
        grad_read_weight: torch.Tensor | None,
        grad_shared_scores: torch.Tensor | None,
        grad_static_mean: torch.Tensor | None,
        grad_dyn_mean: torch.Tensor | None,
    ):
        del grad_read_idx
        (
            q,
            k,
            g_orig_f32,
            event_k,
            event_v,
            event_b,
            event_w,
            address,
            index_proj,
            gamma,
            Akk,
            w_wy,
            kg,
            event_v_new,
            gk_cumsum,
            chunk_states,
            boundary_z,
            m_io,
            ur_orig,
            z_before_event,
            z_end_tile,
            dynamic_raw,
            dyn_inv_rms,
            write_idx,
            read_idx,
            read_weight,
            saved_init,
            saved_cinit,
            saved_wm,
        ) = ctx.saved_tensors
        wcomp = ctx.wcomp
        plans = ctx.plans
        has_init = ctx.has_init
        num_experts = ctx.num_experts
        routing_chunk_size = ctx.routing_chunk_size
        write_chunk_size = ctx.write_chunk_size
        scale = ctx.scale
        route_scale = ctx.route_scale
        batch, length, heads, key_dim = q.shape
        value_dim = event_v.shape[-1]
        index_dim = index_proj.shape[-1]
        num_streams = batch * num_experts
        num_chunks = int(wcomp["num_chunks"])
        num_events = int(wcomp["num_events"])
        initial_state = saved_init if has_init else None
        compact_initial = saved_cinit if has_init else None

        # 1. Sparse readout VJP
        if grad_output is not None:
            d_q_read, d_ek_read, d_eu_read, d_egk_read, d_h_read, d_init_read, d_rw_content = (
                compact_owner_readout_gk_vjp_tc(
                    grad_output=grad_output,
                    q=q,
                    event_k=event_k,
                    event_v_new=event_v_new,
                    event_gk_cumsum=gk_cumsum,
                    chunk_states=chunk_states,
                    initial_state=initial_state,
                    read_weight=read_weight,
                    chunk_offsets=plans.chunk_offsets,
                    chunk_lengths=plans.chunk_lengths,
                    owner_offsets=plans.owner_offsets,
                    task_edge_ids=plans.task_edge_ids,
                    task_owner_local_rank=plans.task_owner_local_rank,
                    num_chunks=plans.num_chunks,
                    num_edges=plans.num_edges,
                    chunk_size=write_chunk_size,
                    scale=scale,
                    init_offsets=plans.init_offsets,
                    num_streams=num_streams,
                    query_tile=32,
                    rows_per_task=int(os.environ.get("STATE_MOE_GK_RPT", "512")),
                    bv=128 if (value_dim <= 128 and key_dim >= 128) else min(64, ctx.vjp_bv),
                    owner_queue=ctx.owner_queue,
                    init_queue=ctx.init_queue,
                    read_idx=read_idx if ctx.use_adaptive_k else None,
                )
            )
        else:
            d_q_read = torch.zeros_like(q, dtype=torch.float32)
            d_ek_read = torch.zeros((num_events, heads, key_dim), device=q.device, dtype=torch.float32)
            d_eu_read = torch.zeros((num_events, heads, value_dim), device=q.device, dtype=torch.float32)
            d_egk_read = torch.zeros((num_events, heads, key_dim), device=q.device, dtype=torch.float32)
            d_h_read = torch.zeros((num_chunks, heads, key_dim, value_dim), device=q.device, dtype=torch.float32)
            d_init_read = None
            d_rw_content = torch.zeros_like(read_weight, dtype=torch.float32)

        # 2. Score fusion + normalization VJP
        d_rw_total = d_rw_content.float()
        if grad_read_weight is not None:
            d_rw_total = d_rw_total + grad_read_weight.float()

        if ctx.use_fused_score:
            d_static_mean, d_dyn, d_gamma = fused_dyn_score_top2_bwd(
                d_rw_total,
                read_idx,
                read_weight,
                grad_shared_scores,
                grad_static_mean,
                grad_dyn_mean,
                dynamic_raw,
                dyn_inv_rms,
                gamma,
                scale=scale,
                rms_norm_dynamic=(ctx.eff_dyn_mode == "rms"),
                written_mask=saved_wm if ctx.has_wm else None,
                adaptive_k_mode=ctx.adaptive_k_mode,
                adaptive_k_tau=ctx.adaptive_k_tau,
            )
        else:
            if ctx.adaptive_k_mode == "sparsemax":
                act_m = read_idx >= 0
                n_act = act_m.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                mean_dw = torch.where(act_m, d_rw_total, torch.zeros_like(d_rw_total)).sum(dim=-1, keepdim=True) / n_act
                d_sel = torch.where(act_m, float(ctx.adaptive_k_tau) * (d_rw_total - mean_dw), torch.zeros_like(d_rw_total))
            elif ctx.adaptive_k_mode == "entmax15":
                act_m = read_idx >= 0
                sq_w = torch.where(act_m, read_weight.clamp_min(0.0).sqrt(), torch.zeros_like(read_weight))
                sum_sq = sq_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                mean_dw = (sq_w * d_rw_total).sum(dim=-1, keepdim=True) / sum_sq
                d_sel = torch.where(act_m, float(ctx.adaptive_k_tau) * sq_w * (d_rw_total - mean_dw), torch.zeros_like(d_rw_total))
            elif ctx.adaptive_k_mode == "softmax_scaled":
                dot_rw = (read_weight * d_rw_total).sum(dim=-1, keepdim=True)
                d_sel = float(ctx.adaptive_k_tau) * read_weight * (d_rw_total - dot_rw)
            else:
                dot_rw = (read_weight * d_rw_total).sum(dim=-1, keepdim=True)
                d_sel = read_weight * (d_rw_total - dot_rw)
            d_shared = torch.zeros((batch, length, num_experts), device=q.device, dtype=torch.float32)
            if ctx.use_adaptive_k:
                d_sel = torch.where(read_idx >= 0, d_sel, torch.zeros_like(d_sel))
                d_shared.scatter_add_(-1, read_idx.long().clamp_min(0), d_sel)
            else:
                d_shared.scatter_add_(-1, read_idx.long(), d_sel)
            if grad_shared_scores is not None:
                d_shared = d_shared + grad_shared_scores.float()
            d_static_mean = d_shared + (0.0 if grad_static_mean is None else grad_static_mean.float())
            d_dyn_mean = d_shared + (0.0 if grad_dyn_mean is None else grad_dyn_mean.float())
            d_dyn_ph_scaled = (d_dyn_mean / float(heads)).unsqueeze(2).expand(batch, length, heads, num_experts)
            gamma_bth = _broadcast_gamma_exact(gamma, batch, length, heads)
            if ctx.eff_dyn_mode == "rms":
                u_norm = dynamic_raw * dyn_inv_rms
                dynamic_eff = u_norm * scale
            elif ctx.eff_dyn_mode == "tanh_cal":
                u_norm = dyn_inv_rms
                dynamic_eff = (scale * ctx.dyn_bound) * u_norm
            else:
                u_norm = dynamic_raw
                dynamic_eff = dynamic_raw
            d_gamma_bth = (d_dyn_ph_scaled * dynamic_eff).sum(dim=-1)
            d_gamma = _reduce_gamma_grad(d_gamma_bth, gamma.shape, gamma.dtype)
            d_dyn_eff = d_dyn_ph_scaled * gamma_bth.unsqueeze(-1)
            if ctx.eff_dyn_mode == "rms":
                d_u = d_dyn_eff * scale
                c_rms = (d_u * u_norm).mean(dim=-1, keepdim=True)
                d_dyn = (dyn_inv_rms * (d_u - u_norm * c_rms)).contiguous()
            elif ctx.eff_dyn_mode == "tanh_cal":
                d_dyn = (d_dyn_eff * ((scale * ctx.dyn_bound / ctx.dyn_tau) * (1.0 - u_norm * u_norm))).contiguous()
            else:
                d_dyn = d_dyn_eff.contiguous()

        d_static_s = d_static_mean * (route_scale / float(heads))
        if address.ndim == 3:
            ds_flat_q = d_static_s.reshape(-1, num_experts).to(q.dtype)
            q_flat_q = q.contiguous().reshape(-1, heads * key_dim)
            d_address = (
                torch.matmul(ds_flat_q.t(), q_flat_q)
                .reshape(num_experts, heads, key_dim)
                .permute(1, 0, 2)
                .contiguous()
                .to(address.dtype)
            )
            addr_flat_q = address.permute(1, 0, 2).reshape(num_experts, heads * key_dim).to(q.dtype)
            d_q_static = torch.matmul(ds_flat_q, addr_flat_q).reshape(batch, length, heads, key_dim).float()
        else:
            q_sum_h = q.sum(dim=2, dtype=torch.float32)
            d_address = torch.matmul(d_static_s.reshape(-1, num_experts).t(), q_sum_h.reshape(-1, key_dim)).to(address.dtype)
            d_q_static = torch.matmul(d_static_s, address.float()).unsqueeze(2)

        # 3. Exact intra-tile (or boundary-only) dynamic score VJP
        num_tiles = ceil(length / routing_chunk_size)
        bk = max(16, triton.next_power_of_2(key_dim))
        br = max(4, triton.next_power_of_2(index_dim))
        if ctx.boundary_only_index:
            d_q_dyn, d_m_f32, d_boundary_z = window_proj_dyn_bwd(
                d_dyn.float(), q, m_io, boundary_z, routing_chunk_size
            )
            d_m_io = d_m_f32.to(q.dtype)
            d_k_local = None
            d_ur_local = None
            d_gk_local = None
        else:
            d_k_local = torch.empty((batch, length, heads, key_dim), device=q.device, dtype=torch.float32)
            d_gk_local = torch.empty((batch, length, heads, key_dim), device=q.device, dtype=torch.float32)
            d_boundary_z = torch.empty(
                (batch, num_tiles, heads, key_dim, num_experts, index_dim),
                device=q.device,
                dtype=torch.float32,
            )
            if num_experts <= 32 and index_dim <= 8:
                be_sub = 4 if num_experts >= 4 else max(2, triton.next_power_of_2(num_experts))
                ng = triton.cdiv(num_experts, be_sub)
                bk_tile = 64 if key_dim >= 64 else bk
                nk = triton.cdiv(key_dim, bk_tile)
                d_q_part = torch.empty((batch, length, heads, ng, key_dim), device=q.device, dtype=torch.float32)
                d_m_part = torch.empty((batch, length, heads, ng * nk, index_dim), device=q.device, dtype=torch.float32)
                d_ur_part = torch.empty((batch, length, heads, nk, index_dim), device=q.device, dtype=torch.float32)
                _exact_gk_dyn_score_bwd_zero_atomic_kernel[(batch * num_tiles * ng, heads, nk)](
                    d_dyn.float().contiguous(),
                    q.contiguous(),
                    k.contiguous(),
                    m_io,
                    ur_orig.contiguous(),
                    g_orig_f32,
                    write_idx.contiguous(),
                    z_before_event,
                    z_end_tile,
                    d_q_part,
                    d_m_part,
                    d_k_local,
                    d_ur_part,
                    d_gk_local,
                    d_boundary_z,
                    length,
                    num_tiles,
                    H=heads,
                    E=num_experts,
                    K=key_dim,
                    R=index_dim,
                    CT=routing_chunk_size,
                    NG=ng,
                    NK=nk,
                    BK=bk_tile,
                    BE_SUB=be_sub,
                    BR=br,
                    num_warps=4,
                )
                d_q_dyn = d_q_part.sum(dim=3) if ng > 1 else d_q_part.squeeze(3)
                d_m_f32 = d_m_part.sum(dim=3) if (ng * nk) > 1 else d_m_part.squeeze(3)
                d_ur_local = d_ur_part.sum(dim=3) if nk > 1 else d_ur_part.squeeze(3)
            else:
                d_q_dyn = torch.zeros((batch, length, heads, key_dim), device=q.device, dtype=torch.float32)
                d_m_f32 = torch.zeros((batch, length, heads, index_dim), device=q.device, dtype=torch.float32)
                d_ur_local = torch.empty((batch, length, heads, index_dim), device=q.device, dtype=torch.float32)
                _exact_gk_dyn_score_bwd_kernel[(batch * num_tiles * num_experts, heads)](
                    d_dyn.float().contiguous(),
                    q.contiguous(),
                    k.contiguous(),
                    m_io,
                    ur_orig.contiguous(),
                    g_orig_f32,
                    write_idx.contiguous(),
                    z_before_event,
                    z_end_tile,
                    d_q_dyn,
                    d_m_f32,
                    d_k_local,
                    d_ur_local,
                    d_gk_local,
                    d_boundary_z,
                    length,
                    num_tiles,
                    num_experts,
                    H=heads,
                    K=key_dim,
                    R=index_dim,
                    CT=routing_chunk_size,
                    BK=bk,
                    BR=br,
                    num_warps=4,
                )
            d_m_io = d_m_f32.to(q.dtype)

        # 4. index_proj + merged d_q
        if index_proj.ndim == 3:
            d_q_m, d_index_proj = fused_per_head_index_proj_bwd(q, d_m_io, index_proj)
        else:
            d_index_proj = torch.matmul(q.reshape(-1, key_dim).t(), d_m_io.reshape(-1, index_dim)).to(index_proj.dtype)
            d_q_m = torch.matmul(d_m_io, index_proj.to(q.dtype).t()).float()
        d_q = (d_q_read.float() + d_q_static + d_q_m + d_q_dyn).to(q.dtype)

        # 5. Boundary index VJP
        d_h_r, d_ek_bdy, d_eu_r_bdy, d_egk_bdy, d_init_r = extract_boundary_index_gk_bwd(
            grad_z=d_boundary_z,
            boundary_z=boundary_z,
            event_k=event_k,
            event_v_new=event_v_new,
            event_gk_cumsum=gk_cumsum,
            rank_table=wcomp["rank_table"],
            chunk_indices=wcomp["chunk_indices"],
            chunk_offsets=wcomp["chunk_offsets"],
            chunk_lengths=wcomp["chunk_lengths"],
            refresh_interval=routing_chunk_size,
            num_experts=num_experts,
            index_dim=index_dim,
            num_chunks=num_chunks,
            num_events=num_events,
            has_init=has_init,
            chunk_size=write_chunk_size,
        )

        # 6. ONE unified write-only key-channel transition backward
        d_final_b = None
        if grad_final_state is not None:
            d_final_b = (
                grad_final_state.permute(0, 2, 1, 3, 4)
                .reshape(num_streams, heads, key_dim, value_dim)
                .contiguous()
            )
        dk_ev, dv_ev, dg_ev_orig, db_ev, dw_ev, d_init_fla = write_only_gk_bwd(
            event_k=event_k,
            event_v=event_v,
            event_v_new=event_v_new,
            gk_cumsum=gk_cumsum,
            event_b=event_b,
            event_w=event_w,
            Akk=Akk,
            w_wy=w_wy,
            kg=kg,
            chunk_states=chunk_states,
            compact_initial=compact_initial,
            d_final=d_final_b,
            d_h_chunks=d_h_read,
            d_eu=d_eu_read.unsqueeze(0),
            d_ek_ext=(d_ek_read + d_ek_bdy).unsqueeze(0),
            d_egk_ext=(d_egk_read + d_egk_bdy).unsqueeze(0),
            dv_r_ext=d_eu_r_bdy.unsqueeze(0),
            dht_chunks_r_ext=d_h_r,
            dv_r_orig_ext=d_ur_local,
            sorted_token_ids=wcomp["sorted_token_ids"],
            cu_seqlens=wcomp["cu_seqlens"],
            cu_seqlens_pad=wcomp["cu_seqlens_pad"],
            chunk_indices=wcomp["chunk_indices"],
            chunk_offsets_h=wcomp["chunk_prefix"].to(torch.long),
            mode=ctx.mode,
            chunk_size=write_chunk_size,
        )
        d_k_u, d_v, d_g_u, d_b, d_w = unpack_compact_gk(
            dk_ev,
            dv_ev,
            dg_ev_orig,
            db_ev,
            dw_ev,
            wcomp["sorted_token_ids"],
            batch,
            length,
            k_dtype=torch.float32,
            v_dtype=event_v.dtype,
            g_dtype=torch.float32,
            b_dtype=ctx.b_dtype,
            w_dtype=ctx.w_dtype,
        )
        if d_k_local is not None:
            d_k = (d_k_u + d_k_local).to(k.dtype)
        else:
            d_k = d_k_u.to(k.dtype)
        if d_gk_local is not None:
            d_g = (d_g_u + d_gk_local).to(ctx.g_dtype)
        else:
            d_g = d_g_u.to(ctx.g_dtype)

        d_initial = None
        if has_init:
            d_init_total = d_init_fla.reshape(batch, num_experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4).float()
            if d_init_read is not None:
                d_init_total = d_init_total + d_init_read.float()
            if d_init_r is not None:
                d_init_total[..., :index_dim] = d_init_total[..., :index_dim] + d_init_r
            d_initial = d_init_total.to(initial_state.dtype).contiguous()

        return (
            d_q,
            d_k,
            d_v,
            d_g,
            d_b,
            d_w,
            d_address,
            d_index_proj,
            d_gamma,
            d_initial,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fast_exact_gk_state_moe(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay_k: torch.Tensor,
    b_erase: torch.Tensor,
    w_write: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    *,
    mode: str = "kda_ew",
    read_topk: int = 6,
    index_dim: int | None = None,
    routing_chunk_size: int = 64,
    write_chunk_size: int = 64,
    scale: float | None = None,
    route_scale: float | None = None,
    normalize_qk: bool = True,
    normalize_address: bool = True,
    norm_eps: float = 1e-6,
    tie_break_epsilon: float = 1e-7,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    write_idx: torch.Tensor | None = None,
    forced_read_idx: torch.Tensor | None = None,
    forced_read_weight: torch.Tensor | None = None,
    rms_norm_dynamic: bool = True,
    return_metadata: bool = False,
    dyn_norm_mode: str | None = None,
    dyn_bound: float = 2.0,
    dyn_tau: float = 0.05,
    vjp_bv: int = 64,
    mask_unwritten_reads: bool = False,
    adaptive_k_mode: str = "none",
    adaptive_k_min: int = 2,
    adaptive_k_tau: float = 0.75,
    pending_active_edges: torch.Tensor | None = None,
    boundary_only_index: bool = False,
):
    """Production BF16 Tensor Core Exact Projected State Routing for ``kda_ew`` and ``gdn2``."""
    if mode not in ("kda_ew", "gdn2"):
        raise ValueError(f"fast_exact_gk_state_moe mode must be 'kda_ew' or 'gdn2', got {mode}")
    if index_dim is None:
        index_dim = index_proj.shape[-1]
    index_proj_use = index_proj[..., :index_dim]
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if route_scale is None:
        route_scale = scale
    io_dtype = q.dtype

    if normalize_qk:
        q_n = F.normalize(q.float(), p=2, dim=-1, eps=norm_eps).to(io_dtype)
        k_n = F.normalize(k.float(), p=2, dim=-1, eps=norm_eps).to(io_dtype)
    else:
        q_n = q
        k_n = k
    if normalize_address:
        addr_n = F.normalize(address.float(), p=2, dim=-1, eps=norm_eps)
    else:
        addr_n = address.float()

    if write_idx is None:
        if addr_n.ndim == 3:
            write_scores = torch.einsum("bthk,hek->bte", k_n.float(), addr_n) * (route_scale / float(q.shape[2]))
        else:
            write_scores = F.linear(k_n.float().mean(dim=2), addr_n) * route_scale
        e_arange = torch.arange(addr_n.shape[-2], device=q.device, dtype=write_scores.dtype)
        write_idx = (write_scores - tie_break_epsilon * e_arange).argmax(dim=-1)
    write_idx_i32 = write_idx.to(torch.int32).contiguous()

    output, final_state, read_idx, read_weight, shared_scores, static_mean, dyn_mean = (
        _FastExactProjectedGkFn.apply(
            q_n,
            k_n,
            v,
            log_decay_k.float(),
            b_erase.float() if mode == "kda_ew" else b_erase.to(io_dtype),
            w_write.float() if mode == "kda_ew" else w_write.to(io_dtype),
            addr_n,
            index_proj_use,
            gamma,
            initial_state,
            write_idx_i32,
            forced_read_idx,
            forced_read_weight,
            str(mode),
            int(read_topk),
            int(routing_chunk_size),
            int(write_chunk_size),
            float(scale),
            float(route_scale),
            float(tie_break_epsilon),
            bool(output_final_state),
            bool(rms_norm_dynamic),
            dyn_norm_mode,
            float(dyn_bound),
            float(dyn_tau),
            int(vjp_bv),
            bool(mask_unwritten_reads),
            str(adaptive_k_mode),
            int(adaptive_k_min),
            float(adaptive_k_tau),
            pending_active_edges,
            bool(boundary_only_index),
        )
    )
    if not return_metadata:
        return output, final_state
    meta = {
        "write_idx": write_idx_i32,
        "read_idx": read_idx,
        "read_weight": read_weight,
        "read_scores": shared_scores,
        "static_scores": static_mean,
        "dynamic_scores": dyn_mean,
    }
    return output, final_state, meta


# ----------------------------------------------------------------------
# Independent Pure-PyTorch FP64 Reference (for Airtight Gradcheck)
# ----------------------------------------------------------------------


def naive_exact_gk_state_moe_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay_k: torch.Tensor,
    b_erase: torch.Tensor,
    w_write: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    *,
    mode: str = "kda_ew",
    read_topk: int = 6,
    index_dim: int | None = None,
    routing_chunk_size: int = 64,
    scale: float | None = None,
    route_scale: float | None = None,
    normalize_qk: bool = False,
    normalize_address: bool = False,
    norm_eps: float = 1e-6,
    tie_break_epsilon: float = 1e-7,
    initial_state: torch.Tensor | None = None,
    write_idx: torch.Tensor | None = None,
    forced_read_idx: torch.Tensor | None = None,
    forced_read_weight: torch.Tensor | None = None,
    rms_norm_dynamic: bool = True,
    adaptive_k_mode: str = "none",
    adaptive_k_tau: float = 0.75,
    boundary_only_index: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Exact step-by-step FP64 reference implementation for KDA-EW and GDN2 State MoE."""
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    num_experts = address.shape[-2]
    r_dim = index_proj.shape[-1] if index_dim is None else index_dim
    if scale is None:
        scale = key_dim**-0.5
    if route_scale is None:
        route_scale = scale

    q64 = q.double()
    k64 = k.double()
    v64 = v.double()
    g64 = log_decay_k.double()
    b64 = b_erase.double()
    w64 = w_write.double()
    addr64 = address.double()
    ip64 = index_proj[..., :r_dim].double()
    gam64 = gamma.double()

    if normalize_qk:
        q64 = F.normalize(q64, p=2, dim=-1, eps=norm_eps)
        k64 = F.normalize(k64, p=2, dim=-1, eps=norm_eps)
    if normalize_address:
        addr64 = F.normalize(addr64, p=2, dim=-1, eps=norm_eps)

    if write_idx is None:
        if addr64.ndim == 3:
            ws = torch.einsum("bthk,hek->bte", k64, addr64) * (route_scale / float(heads))
        else:
            ws = torch.einsum("bthk,ek->bte", k64, addr64) * (route_scale / float(heads))
        e_ar = torch.arange(num_experts, device=q.device, dtype=torch.float64)
        write_idx = (ws - tie_break_epsilon * e_ar).argmax(dim=-1)

    state = (
        initial_state.double().clone()
        if initial_state is not None
        else torch.zeros((batch, heads, num_experts, key_dim, value_dim), device=q.device, dtype=torch.float64)
    )
    bdy_z = state[..., :r_dim].clone()

    outs = []
    r_idxs = []
    r_ws = []
    for t in range(length):
        if boundary_only_index and (t % routing_chunk_size == 0):
            bdy_z = state[..., :r_dim].clone()

        # 1. Sparse write to write_idx[:, t]
        next_state = state.clone()
        for bi in range(batch):
            ew = int(write_idx[bi, t].item())
            s_prev = state[bi, :, ew]  # [H, K, V]
            dec = torch.exp(g64[bi, t]).unsqueeze(-1)  # [H, K, 1]
            p = s_prev * dec
            kt = k64[bi, t]  # [H, K]
            vt = v64[bi, t]  # [H, V]
            if mode == "kda_ew":
                bt = b64[bi, t].unsqueeze(-1)  # [H, 1]
                wt = w64[bi, t].unsqueeze(-1)  # [H, 1]
                kv_mem = torch.einsum("hkv,hk->hv", p, kt)
                delta = wt * vt - bt * kv_mem
            else:
                bt = b64[bi, t]  # [H, K]
                wt = w64[bi, t]  # [H, V]
                kv_mem = torch.einsum("hkv,hk->hv", p, bt * kt)
                delta = wt * vt - kv_mem
            next_state[bi, :, ew] = p + torch.einsum("hk,hv->hkv", kt, delta)
        state = next_state

        # 2. Static + dynamic score
        qt = q64[:, t]  # [B, H, K]
        if addr64.ndim == 3:
            st = torch.einsum("bhk,hek->be", qt, addr64) * (route_scale / float(heads))
        else:
            st = torch.einsum("bhk,ek->be", qt, addr64) * (route_scale / float(heads))

        if ip64.ndim == 3:
            mt = torch.einsum("bhk,hkr->bhr", qt, ip64)
        else:
            mt = torch.einsum("bhk,kr->bhr", qt, ip64)

        z_use = bdy_z if boundary_only_index else state[..., :r_dim]
        dyn_raw = torch.einsum("bhk,bhekr,bhr->bhe", qt, z_use, mt)
        if rms_norm_dynamic:
            inv_rms = torch.rsqrt(dyn_raw.square().mean(dim=-1, keepdim=True) + 1e-6)
            dyn_eff = (dyn_raw * inv_rms) * scale
        else:
            dyn_eff = dyn_raw
        if gam64.ndim == 1:
            g_b = gam64.view(1, heads, 1)
        elif gam64.ndim == 3:
            g_b = gam64[:, t].unsqueeze(-1)
        else:
            g_b = gam64
        dyn_mean = (g_b * dyn_eff).mean(dim=1)
        tot = st + dyn_mean

        if forced_read_idx is None:
            e_ar = torch.arange(num_experts, device=q.device, dtype=torch.float64)
            ri = torch.topk(tot - tie_break_epsilon * e_ar, k=read_topk, dim=-1, sorted=True).indices
        else:
            ri = forced_read_idx[:, t].long()
        sv = tot.gather(-1, ri.clamp_min(0))
        if adaptive_k_mode == "entmax15":
            u = (sv - sv[..., :1]) * (0.5 * float(adaptive_k_tau))
            k_1 = torch.arange(1, read_topk + 1, device=q.device, dtype=torch.float64)
            cs = torch.cumsum(u, dim=-1)
            cs2 = torch.cumsum(u * u, dim=-1)
            mm = cs / k_1
            ss = (cs2 - k_1 * mm * mm).clamp_min(0.0)
            k_star = ((ss + k_1 * (mm - u).square()) < 1.0).sum(dim=-1, keepdim=True).clamp_min(1)
            theta = mm.gather(-1, k_star - 1) - torch.sqrt((1.0 - ss.gather(-1, k_star - 1)).clamp_min(0.0) / k_star.double())
            act = torch.arange(read_topk, device=q.device) < k_star
            rw = torch.where(act, (u - theta).clamp_min(0.0).square(), torch.zeros_like(u))
            ri = torch.where(act, ri, torch.full_like(ri, -1))
        elif adaptive_k_mode == "softmax_scaled":
            rw = torch.softmax(sv * float(adaptive_k_tau), dim=-1)
        else:
            rw = torch.softmax(sv, dim=-1)

        # 3. Sparse readout
        ot = torch.zeros((batch, heads, value_dim), device=q.device, dtype=torch.float64)
        for r in range(read_topk):
            for bi in range(batch):
                er = int(ri[bi, r].item())
                if er >= 0:
                    ot[bi] = ot[bi] + rw[bi, r] * torch.einsum("hk,hkv->hv", qt[bi], state[bi, :, er])
        outs.append(ot * scale)
        r_idxs.append(ri)
        r_ws.append(rw)

    out = torch.stack(outs, dim=1)
    return out, state, {"read_idx": torch.stack(r_idxs, dim=1), "read_weight": torch.stack(r_ws, dim=1)}


__all__ = [
    "compact_owner_readout_gk_fwd_tc",
    "compact_owner_readout_gk_vjp_tc",
    "extract_boundary_index_gk_bwd",
    "extract_boundary_index_gk_fwd",
    "fast_exact_gk_state_moe",
    "naive_exact_gk_state_moe_ref",
]
