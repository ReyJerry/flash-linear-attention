# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Write-first BF16 Tensor Core kernels for Boundary-index State MoE (B).

Design:
1. Shared write-only WY/UT transition produces compact ``(chunk_states,
   event_v_new, event_g_cumsum, w, A)`` once, plus zero-sort ``rank_table``.
2. ``_extract_boundary_index_fwd_kernel`` reads only the first ``R`` value
   channels of ``(chunk_states, event_v_new, initial_state)`` at each window
   boundary ``t_b = w * refresh_interval`` (strictly before token ``t_b``),
   storing ``boundary_z`` directly in ``[B, N_b, H, K, E, R]`` contiguous
   GEMM layout.
3. Windowed dynamic scores ``Q_win @ Z_win`` execute as one batched cuBLAS
   BF16 Tensor Core GEMM ``[B*N_b*H, W, K] @ [B*N_b*H, K, E*R]`` without
   ever materializing ``[B, T, H, E, K, R]``.
4. Backward computes exact ``dZ`` via batched GEMM, propagates ``dZ``
   directly into ``(dH_r, dEventK, dEventU_r, dEventG, dInit_r)`` via the
   zero-atomic deterministic ``_extract_boundary_index_bwd_kernel``, merges
   those index cotangents with the sparse content readout VJP cotangents,
   and executes ONE shared FLA WY/UT transition backward (zero probe pass).
"""

from __future__ import annotations

from math import ceil

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:  # pragma: no cover
    triton = None
    tl = None

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
from fla.ops.state_moe.sparse_readout_tc import (
    FastWriteReadPlans,
    _build_read_edge_keys_kernel,
    _unpack_sorted_read_edges_kernel,
    build_compact_owner_queue,
    build_fast_write_permutation,
    build_read_plan_zero_sort,
    compact_owner_readout_fwd_tc,
    compact_owner_readout_vjp_tc,
    fast_sorted_bucket_counts,
    fast_sorted_keys_to_offsets,
    gather_compact_kvgb,
    prepare_chunk_indices_zero_sync,
    unpack_compact_dkvgb,
)
from fla.ops.state_moe.write_only_bwd import (
    chunk_bwd_dhu_write_only,
    chunk_bwd_wy_write_only_unpack,
)
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.state_moe.fused_router_gate import (
    fused_dyn_score_top2_bwd,
    fused_dyn_score_top2_fwd,
    fused_per_head_index_proj_bwd,
    fused_per_head_index_proj_fwd,
)
from fla.ops.state_moe.recurrent_decode import compute_causal_written_mask


if triton is not None:

    @triton.jit
    def _extract_boundary_index_fwd_kernel(
        chunk_states_ptr,
        event_k_ptr,
        event_u_ptr,
        event_g_ptr,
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
        CHUNK_PAD: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        """Extract exact boundary state index Z [B, N_b, H, K, E, R]."""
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

            g_end = tl.load(event_g_ptr + (c_start + local_rank) * H + head).to(tl.float32)
            a = tl.exp2(g_end)

            h_base = ((owner * H + head) * K + k_off[:, None]) * V + r_off[None, :]
            h_r = tl.load(chunk_states_ptr + h_base, mask=kr_mask, other=0.0).to(tl.float32)
            z_mat = a * h_r

            c_off = tl.arange(0, CHUNK_PAD)
            valid_c = (c_off <= local_rank) & (c_off < CHUNK)
            ev_idx = c_start + c_off
            k_c = tl.load(
                event_k_ptr + (ev_idx[:, None] * H + head) * K + k_off[None, :],
                mask=valid_c[:, None] & valid_k[None, :],
                other=0.0,
            )
            u_r = tl.load(
                event_u_ptr + (ev_idx[:, None] * H + head) * V + r_off[None, :],
                mask=valid_c[:, None] & valid_r[None, :],
                other=0.0,
            )
            g_c = tl.load(
                event_g_ptr + ev_idx * H + head,
                mask=valid_c,
                other=0.0,
            ).to(tl.float32)
            decay = tl.where(valid_c, tl.exp2(tl.where(valid_c, g_end - g_c, 0.0)), 0.0)
            k_scaled = (k_c.to(tl.float32) * decay[:, None]).to(k_c.dtype)
            z_mat += tl.dot(tl.trans(k_scaled), u_r.to(k_c.dtype))

        out_base = ((((b * num_boundaries + w) * H + head) * K + k_off[:, None]) * num_experts + e) * R + r_off[None, :]
        tl.store(out_z_ptr + out_base, z_mat.to(out_z_ptr.dtype.element_ty), mask=kr_mask)

    @triton.jit
    def _extract_boundary_index_fwd_owner_kernel(
        chunk_states_ptr,
        event_k_ptr,
        event_u_ptr,
        event_g_ptr,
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
        CHUNK_PAD: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
    ):
        """Owner-parallel incremental BF16 TC forward boundary index extraction (HAS_INIT=False)."""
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
        c_off = tl.arange(0, CHUNK_PAD)
        valid_k = k_off < K
        valid_r = r_off < R
        kr_mask = valid_k[:, None] & valid_r[None, :]
        v_cl = c_off < c_len
        ev_cur = c_start + c_off

        h_base = ((owner * H + head) * K + k_off[:, None]) * V + r_off[None, :]
        z_cur = tl.load(chunk_states_ptr + h_base, mask=kr_mask, other=0.0).to(tl.float32)
        k_c = tl.load(
            event_k_ptr + (ev_cur[:, None] * H + head) * K + k_off[None, :],
            mask=v_cl[:, None] & valid_k[None, :],
            other=0.0,
        )
        k_c_f32 = k_c.to(tl.float32)
        u_r = tl.load(
            event_u_ptr + (ev_cur[:, None] * H + head) * V + r_off[None, :],
            mask=v_cl[:, None] & valid_r[None, :],
            other=0.0,
        ).to(k_c.dtype)
        g_c = tl.load(event_g_ptr + ev_cur * H + head, mask=v_cl, other=0.0).to(tl.float32)

        cur_lr = -1
        g_cur = 0.0
        for w in range(w_lo, w_hi):
            prev_t = w * refresh_interval - 1
            r_w = tl.load(rank_table_ptr + stream * length + prev_t).to(tl.int32)
            lr = r_w - rank_lo
            if lr != cur_lr:
                g_end = tl.load(event_g_ptr + (c_start + lr) * H + head).to(tl.float32)
                z_cur = z_cur * tl.exp2(g_end - g_cur)
                in_step = (c_off > cur_lr) & (c_off <= lr) & v_cl
                decay = tl.where(in_step, tl.exp2(tl.where(in_step, g_end - g_c, 0.0)), 0.0)
                k_scaled = (k_c_f32 * decay[:, None]).to(k_c.dtype)
                z_cur += tl.dot(tl.trans(k_scaled), u_r)
                cur_lr = lr
                g_cur = g_end
            out_base = ((((b * num_boundaries + w) * H + head) * K + k_off[:, None]) * num_experts + e) * R + r_off[None, :]
            tl.store(out_z_ptr + out_base, z_cur.to(out_z_ptr.dtype.element_ty), mask=kr_mask)

    @triton.jit
    def _extract_boundary_index_fwd_owner_smallr_kernel(
        chunk_states_ptr,
        event_k_ptr,
        event_u_ptr,
        event_g_ptr,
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
        """Zero-spill small-R incremental owner-parallel boundary index forward (R <= 8, HAS_INIT=False)."""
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
        g_cur = 0.0
        for w in range(w_lo, w_hi):
            prev_t = w * refresh_interval - 1
            r_w = tl.load(rank_table_ptr + stream * length + prev_t).to(tl.int32)
            lr = r_w - rank_lo
            if lr != cur_lr:
                g_end = tl.load(event_g_ptr + (c_start + lr) * H + head).to(tl.float32)
                z_cur = z_cur * tl.exp2(tl.minimum(g_end - g_cur, 0.0))
                for c in range(cur_lr + 1, lr + 1):
                    ev = c_start + c
                    g_c = tl.load(event_g_ptr + ev * H + head).to(tl.float32)
                    dec = tl.exp2(tl.minimum(g_end - g_c, 0.0))
                    k_row = tl.load(event_k_ptr + (ev * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                    u_row = tl.load(event_u_ptr + (ev * H + head) * V + r_off, mask=valid_r, other=0.0).to(tl.float32)
                    z_cur += (dec * k_row)[:, None] * u_row[None, :]
                cur_lr = lr
                g_cur = g_end
            out_base = ((((b * num_boundaries + w) * H + head) * K + k_off[:, None]) * num_experts + e) * R + r_off[None, :]
            tl.store(out_z_ptr + out_base, z_cur.to(out_z_ptr.dtype.element_ty), mask=kr_mask)

    @triton.jit
    def _extract_boundary_index_bwd_owner_rev_kernel(
        grad_z_ptr,
        boundary_z_ptr,
        event_k_ptr,
        event_u_ptr,
        event_g_ptr,
        rank_table_ptr,
        chunk_indices_ptr,
        chunk_offsets_ptr,
        chunk_lengths_ptr,
        dchunk_r_ptr,
        devent_k_ptr,
        devent_u_r_ptr,
        devent_g_ptr,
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
        """Exact zero-spill reverse-suffix owner-parallel boundary index VJP (R <= 8).

        Walks boundaries in reverse order, maintaining decayed suffix gradient G_rev [BK, BR]
        so each event c in the chunk is visited and stored AT MOST ONCE with 20x lower
        register footprint and 64x fewer FLOPs than repeated per-boundary GEMMs.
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
        ln2 = 0.6931471805599453

        cur_lr = -1
        has_flushed = 0
        prev_g_end = 0.0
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
                    g_end = tl.load(event_g_ptr + (c_start + cur_lr) * H + head).to(tl.float32)
                    scale_prev = tl.where(has_flushed > 0, tl.exp2(tl.minimum(prev_g_end - g_end, 0.0)), 0.0)
                    g_rev = g_rev * scale_prev + dz_grp
                    has_flushed = 1
                    prev_g_end = g_end
                    pos_dg = ln2 * tl.sum(z_cur * dz_grp)
                    for c in range(lr + 1, cur_lr + 1):
                        ev = c_start + c
                        g_c = tl.load(event_g_ptr + ev * H + head).to(tl.float32)
                        dec = tl.exp2(tl.minimum(g_end - g_c, 0.0))
                        k_row = tl.load(event_k_ptr + (ev * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                        u_row = tl.load(event_u_ptr + (ev * H + head) * V + r_off, mask=valid_r, other=0.0).to(tl.float32)
                        du_row = dec * tl.sum(k_row[:, None] * g_rev, axis=0)
                        dk_row = dec * tl.sum(g_rev * u_row[None, :], axis=1)
                        dg_c = -ln2 * tl.sum(du_row * u_row)
                        dg_c = dg_c + tl.where(c == cur_lr, pos_dg, 0.0)
                        tl.store(devent_k_ptr + (ev * H + head) * K + k_off, dk_row, mask=valid_k)
                        tl.store(devent_u_r_ptr + (ev * H + head) * R + r_off, du_row, mask=valid_r)
                        tl.store(devent_g_ptr + ev * H + head, dg_c)
                cur_lr = lr
                dz_grp = dz_w
                z_cur = tl.load(boundary_z_ptr + dz_base, mask=kr_mask, other=0.0).to(tl.float32)

        if cur_lr >= 0:
            g_end = tl.load(event_g_ptr + (c_start + cur_lr) * H + head).to(tl.float32)
            scale_prev = tl.where(has_flushed > 0, tl.exp2(tl.minimum(prev_g_end - g_end, 0.0)), 0.0)
            g_rev = g_rev * scale_prev + dz_grp
            pos_dg = ln2 * tl.sum(z_cur * dz_grp)
            for c in range(0, cur_lr + 1):
                ev = c_start + c
                g_c = tl.load(event_g_ptr + ev * H + head).to(tl.float32)
                dec = tl.exp2(tl.minimum(g_end - g_c, 0.0))
                k_row = tl.load(event_k_ptr + (ev * H + head) * K + k_off, mask=valid_k, other=0.0).to(tl.float32)
                u_row = tl.load(event_u_ptr + (ev * H + head) * V + r_off, mask=valid_r, other=0.0).to(tl.float32)
                du_row = dec * tl.sum(k_row[:, None] * g_rev, axis=0)
                dk_row = dec * tl.sum(g_rev * u_row[None, :], axis=1)
                dg_c = -ln2 * tl.sum(du_row * u_row)
                dg_c = dg_c + tl.where(c == cur_lr, pos_dg, 0.0)
                tl.store(devent_k_ptr + (ev * H + head) * K + k_off, dk_row, mask=valid_k)
                tl.store(devent_u_r_ptr + (ev * H + head) * R + r_off, du_row, mask=valid_r)
                tl.store(devent_g_ptr + ev * H + head, dg_c)
            acc_dh = tl.exp2(g_end) * g_rev
            dh_out = ((owner * H + head) * K + k_off[:, None]) * R + r_off[None, :]
            tl.store(dchunk_r_ptr + dh_out, acc_dh, mask=kr_mask)

    @triton.jit
    def _extract_boundary_index_bwd_kernel(
        grad_z_ptr,
        chunk_states_ptr,
        event_k_ptr,
        event_u_ptr,
        event_g_ptr,
        rank_table_ptr,
        chunk_prefix_ptr,
        chunk_offsets_ptr,
        chunk_lengths_ptr,
        dchunk_r_ptr,
        devent_k_ptr,
        devent_u_r_ptr,
        devent_g_ptr,
        dinit_r_ptr,
        length,
        num_boundaries,
        refresh_interval,
        num_experts,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        R: tl.constexpr,
        CHUNK: tl.constexpr,
        CHUNK_PAD: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        """Deterministic zero-atomic VJP of boundary state index extraction.

        Each program owns one ``(batch, expert, head)`` stream, so all chunks,
        events, and initial-state entries touched by a program are disjoint.
        """
        stream = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        b = stream // num_experts
        e = stream - b * num_experts
        c_base = tl.load(chunk_prefix_ptr + stream).to(tl.int64)

        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        c_off = tl.arange(0, CHUNK_PAD)
        valid_k = k_off < K
        valid_r = r_off < R
        kr_mask = valid_k[:, None] & valid_r[None, :]

        acc_dinit = tl.zeros((BK, BR), dtype=tl.float32)
        cur_owner = tl.full((), -2, dtype=tl.int64)
        cur_c_start = tl.zeros((), dtype=tl.int64)
        cur_c_len = tl.zeros((), dtype=tl.int32)

        h_r = tl.zeros((BK, BR), dtype=tl.float32)
        k_c = tl.zeros((CHUNK_PAD, BK), dtype=tl.float32)
        u_r = tl.zeros((CHUNK_PAD, BR), dtype=tl.float32)
        g_c = tl.zeros((CHUNK_PAD,), dtype=tl.float32)

        acc_dh = tl.zeros((BK, BR), dtype=tl.float32)
        acc_dk = tl.zeros((CHUNK_PAD, BK), dtype=tl.float32)
        acc_du = tl.zeros((CHUNK_PAD, BR), dtype=tl.float32)
        acc_dg = tl.zeros((CHUNK_PAD,), dtype=tl.float32)

        for w in range(0, num_boundaries):
            has_prev = w > 0
            prev_t = tl.where(has_prev, w * refresh_interval - 1, 0)
            rank = tl.where(
                has_prev,
                tl.load(rank_table_ptr + stream * length + prev_t, mask=has_prev, other=-1).to(tl.int32),
                -1,
            )
            dz_base = ((((b * num_boundaries + w) * H + head) * K + k_off[:, None]) * num_experts + e) * R + r_off[None, :]
            dz_w = tl.load(grad_z_ptr + dz_base, mask=kr_mask, other=0.0).to(tl.float32)

            if rank < 0:
                if HAS_INIT:
                    acc_dinit += dz_w
            else:
                owner = c_base + (rank // CHUNK)
                local_rank = rank - (rank // CHUNK) * CHUNK
                if owner != cur_owner:
                    if cur_owner >= 0:
                        v_cl = c_off < cur_c_len
                        dh_out = ((cur_owner * H + head) * K + k_off[:, None]) * R + r_off[None, :]
                        tl.store(dchunk_r_ptr + dh_out, acc_dh, mask=kr_mask)
                        ev_prev = cur_c_start + c_off
                        tl.store(
                            devent_k_ptr + (ev_prev[:, None] * H + head) * K + k_off[None, :],
                            acc_dk,
                            mask=v_cl[:, None] & valid_k[None, :],
                        )
                        tl.store(
                            devent_u_r_ptr + (ev_prev[:, None] * H + head) * R + r_off[None, :],
                            acc_du,
                            mask=v_cl[:, None] & valid_r[None, :],
                        )
                        tl.store(devent_g_ptr + ev_prev * H + head, acc_dg, mask=v_cl)
                    cur_owner = owner
                    cur_c_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)
                    cur_c_len = tl.load(chunk_lengths_ptr + owner).to(tl.int32)
                    v_cl = c_off < cur_c_len
                    ev_cur = cur_c_start + c_off
                    h_base = ((owner * H + head) * K + k_off[:, None]) * V + r_off[None, :]
                    h_r = tl.load(chunk_states_ptr + h_base, mask=kr_mask, other=0.0).to(tl.float32)
                    k_c = tl.load(
                        event_k_ptr + (ev_cur[:, None] * H + head) * K + k_off[None, :],
                        mask=v_cl[:, None] & valid_k[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    u_r = tl.load(
                        event_u_ptr + (ev_cur[:, None] * H + head) * V + r_off[None, :],
                        mask=v_cl[:, None] & valid_r[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    g_c = tl.load(
                        event_g_ptr + ev_cur * H + head,
                        mask=v_cl,
                        other=0.0,
                    ).to(tl.float32)
                    acc_dh = tl.zeros((BK, BR), dtype=tl.float32)
                    acc_dk = tl.zeros((CHUNK_PAD, BK), dtype=tl.float32)
                    acc_du = tl.zeros((CHUNK_PAD, BR), dtype=tl.float32)
                    acc_dg = tl.zeros((CHUNK_PAD,), dtype=tl.float32)

                g_end = tl.load(event_g_ptr + (cur_c_start + local_rank) * H + head).to(tl.float32)
                a = tl.exp2(g_end)
                acc_dh += a * dz_w
                base_dot = tl.sum(a * h_r * dz_w)
                valid_le = (c_off <= local_rank) & (c_off < cur_c_len)
                decay = tl.where(valid_le, tl.exp2(tl.where(valid_le, g_end - g_c, 0.0)), 0.0)
                m_u = tl.dot(k_c, dz_w)
                acc_du += decay[:, None] * m_u
                m_k = tl.dot(u_r, tl.trans(dz_w))
                acc_dk += decay[:, None] * m_k
                local_vec = decay * tl.sum(m_u * u_r, axis=1)
                acc_dg -= 0.6931471805599453 * local_vec
                acc_dg += tl.where(
                    c_off == local_rank,
                    0.6931471805599453 * (base_dot + tl.sum(local_vec, axis=0)),
                    0.0,
                )

        if cur_owner >= 0:
            v_cl = c_off < cur_c_len
            dh_out = ((cur_owner * H + head) * K + k_off[:, None]) * R + r_off[None, :]
            tl.store(dchunk_r_ptr + dh_out, acc_dh, mask=kr_mask)
            ev_prev = cur_c_start + c_off
            tl.store(
                devent_k_ptr + (ev_prev[:, None] * H + head) * K + k_off[None, :],
                acc_dk,
                mask=v_cl[:, None] & valid_k[None, :],
            )
            tl.store(
                devent_u_r_ptr + (ev_prev[:, None] * H + head) * R + r_off[None, :],
                acc_du,
                mask=v_cl[:, None] & valid_r[None, :],
            )
            tl.store(devent_g_ptr + ev_prev * H + head, acc_dg, mask=v_cl)

        if HAS_INIT:
            init_out = (((b * H + head) * num_experts + e) * K + k_off[:, None]) * R + r_off[None, :]
            tl.store(dinit_r_ptr + init_out, acc_dinit, mask=kr_mask)

    @triton.jit
    def _extract_boundary_index_bwd_owner_kernel(
        grad_z_ptr,
        chunk_states_ptr,
        event_k_ptr,
        event_u_ptr,
        event_g_ptr,
        rank_table_ptr,
        chunk_indices_ptr,
        chunk_offsets_ptr,
        chunk_lengths_ptr,
        dchunk_r_ptr,
        devent_k_ptr,
        devent_u_r_ptr,
        devent_g_ptr,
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
        CHUNK_PAD: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
    ):
        """Owner-parallel, rank-coalesced BF16 TC VJP of boundary state index extraction."""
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
        c_off = tl.arange(0, CHUNK_PAD)
        valid_k = k_off < K
        valid_r = r_off < R
        kr_mask = valid_k[:, None] & valid_r[None, :]
        v_cl = c_off < c_len
        ev_cur = c_start + c_off

        h_base = ((owner * H + head) * K + k_off[:, None]) * V + r_off[None, :]
        h_r = tl.load(chunk_states_ptr + h_base, mask=kr_mask, other=0.0).to(tl.float32)
        k_c = tl.load(
            event_k_ptr + (ev_cur[:, None] * H + head) * K + k_off[None, :],
            mask=v_cl[:, None] & valid_k[None, :],
            other=0.0,
        )
        u_r = tl.load(
            event_u_ptr + (ev_cur[:, None] * H + head) * V + r_off[None, :],
            mask=v_cl[:, None] & valid_r[None, :],
            other=0.0,
        ).to(k_c.dtype)
        u_r_f32 = u_r.to(tl.float32)
        g_c = tl.load(event_g_ptr + ev_cur * H + head, mask=v_cl, other=0.0).to(tl.float32)

        acc_dh = tl.zeros((BK, BR), dtype=tl.float32)
        acc_dk = tl.zeros((CHUNK_PAD, BK), dtype=tl.float32)
        acc_du = tl.zeros((CHUNK_PAD, BR), dtype=tl.float32)
        acc_dg = tl.zeros((CHUNK_PAD,), dtype=tl.float32)

        cur_lr = -1
        dz_grp = tl.zeros((BK, BR), dtype=tl.float32)
        for w in range(w_lo, w_hi):
            prev_t = w * refresh_interval - 1
            r_w = tl.load(rank_table_ptr + stream * length + prev_t).to(tl.int32)
            lr = r_w - rank_lo
            dz_base = ((((b * num_boundaries + w) * H + head) * K + k_off[:, None]) * num_experts + e) * R + r_off[None, :]
            dz_w = tl.load(grad_z_ptr + dz_base, mask=kr_mask, other=0.0).to(tl.float32)
            if lr == cur_lr:
                dz_grp += dz_w
            else:
                if cur_lr >= 0:
                    g_end = tl.load(event_g_ptr + (c_start + cur_lr) * H + head).to(tl.float32)
                    a = tl.exp2(g_end)
                    acc_dh += a * dz_grp
                    base_dot = tl.sum(a * h_r * dz_grp)
                    valid_le = (c_off <= cur_lr) & v_cl
                    decay = tl.where(valid_le, tl.exp2(tl.where(valid_le, g_end - g_c, 0.0)), 0.0)
                    dz_c = dz_grp.to(k_c.dtype)
                    m_u = tl.dot(k_c, dz_c, out_dtype=tl.float32)
                    acc_du += decay[:, None] * m_u
                    m_k = tl.dot(u_r, tl.trans(dz_c), out_dtype=tl.float32)
                    acc_dk += decay[:, None] * m_k
                    local_vec = decay * tl.sum(m_u * u_r_f32, axis=1)
                    acc_dg -= 0.6931471805599453 * local_vec
                    acc_dg += tl.where(
                        c_off == cur_lr,
                        0.6931471805599453 * (base_dot + tl.sum(local_vec, axis=0)),
                        0.0,
                    )
                cur_lr = lr
                dz_grp = dz_w

        if cur_lr >= 0:
            g_end = tl.load(event_g_ptr + (c_start + cur_lr) * H + head).to(tl.float32)
            a = tl.exp2(g_end)
            acc_dh += a * dz_grp
            base_dot = tl.sum(a * h_r * dz_grp)
            valid_le = (c_off <= cur_lr) & v_cl
            decay = tl.where(valid_le, tl.exp2(tl.where(valid_le, g_end - g_c, 0.0)), 0.0)
            dz_c = dz_grp.to(k_c.dtype)
            m_u = tl.dot(k_c, dz_c, out_dtype=tl.float32)
            acc_du += decay[:, None] * m_u
            m_k = tl.dot(u_r, tl.trans(dz_c), out_dtype=tl.float32)
            acc_dk += decay[:, None] * m_k
            local_vec = decay * tl.sum(m_u * u_r_f32, axis=1)
            acc_dg -= 0.6931471805599453 * local_vec
            acc_dg += tl.where(
                c_off == cur_lr,
                0.6931471805599453 * (base_dot + tl.sum(local_vec, axis=0)),
                0.0,
            )

        dh_out = ((owner * H + head) * K + k_off[:, None]) * R + r_off[None, :]
        tl.store(dchunk_r_ptr + dh_out, acc_dh, mask=kr_mask)
        tl.store(
            devent_k_ptr + (ev_cur[:, None] * H + head) * K + k_off[None, :],
            acc_dk,
            mask=v_cl[:, None] & valid_k[None, :],
        )
        tl.store(
            devent_u_r_ptr + (ev_cur[:, None] * H + head) * R + r_off[None, :],
            acc_du,
            mask=v_cl[:, None] & valid_r[None, :],
        )
        tl.store(devent_g_ptr + ev_cur * H + head, acc_dg, mask=v_cl)

    @triton.jit
    def _extract_boundary_index_bwd_init_kernel(
        grad_z_ptr,
        rank_table_ptr,
        dinit_r_ptr,
        length,
        num_boundaries,
        refresh_interval,
        num_experts,
        H: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
    ):
        """Accumulate initial-state boundary gradients (rank < 0) when has_init=True."""
        stream = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        b = stream // num_experts
        e = stream - b * num_experts
        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        kr_mask = (k_off[:, None] < K) & (r_off[None, :] < R)
        acc = tl.zeros((BK, BR), dtype=tl.float32)
        for w in range(0, num_boundaries):
            has_prev = w > 0
            prev_t = tl.where(has_prev, w * refresh_interval - 1, 0)
            rank = tl.where(
                has_prev,
                tl.load(rank_table_ptr + stream * length + prev_t, mask=has_prev, other=-1).to(tl.int32),
                -1,
            )
            if rank < 0:
                dz_base = ((((b * num_boundaries + w) * H + head) * K + k_off[:, None]) * num_experts + e) * R + r_off[None, :]
                acc += tl.load(grad_z_ptr + dz_base, mask=kr_mask, other=0.0).to(tl.float32)
        init_out = (((b * H + head) * num_experts + e) * K + k_off[:, None]) * R + r_off[None, :]
        tl.store(dinit_r_ptr + init_out, acc, mask=kr_mask)

    @triton.jit
    def _window_proj_dyn_fwd_kernel(
        q_ptr,
        m_ptr,
        z_ptr,
        out_ptr,
        length,
        num_boundaries,
        refresh_interval,
        H: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        R: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BE: tl.constexpr,
        BR: tl.constexpr,
        BER: tl.constexpr,
    ):
        """Direct zero-copy TC kernel: out[b,t,h,e] = sum_r (q[b,t,h] @ Z[b,w(t),h,:,e,r]) * m[b,t,h,r]."""
        pid_bw = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = pid_bw // num_boundaries
        w = pid_bw - b * num_boundaries

        k_off = tl.arange(0, BK)
        valid_k = k_off < K
        er_off = tl.arange(0, BER)
        e_idx = er_off // BR
        r_idx = er_off - e_idx * BR
        valid_er = (e_idx < E) & (r_idx < R)

        z_base = ((b * num_boundaries + w) * H + h) * K * E * R
        z_addr = z_base + k_off[:, None] * (E * R) + e_idx[None, :] * R + r_idx[None, :]
        z_mask = valid_k[:, None] & valid_er[None, :]
        z_blk = tl.load(z_ptr + z_addr, mask=z_mask, other=0.0).to(q_ptr.dtype.element_ty)

        e_off = tl.arange(0, BE)
        r_off = tl.arange(0, BR)
        valid_e = e_off < E
        valid_r = r_off < R

        w_start = w * refresh_interval
        w_end = tl.minimum(w_start + refresh_interval, length)
        t_local = tl.arange(0, BT)
        for t0 in range(0, refresh_interval, BT):
            t_off = w_start + t0 + t_local
            valid_t = t_off < w_end
            q_addr = ((b * length + t_off[:, None]) * H + h) * K + k_off[None, :]
            q_blk = tl.load(q_ptr + q_addr, mask=valid_t[:, None] & valid_k[None, :], other=0.0)
            proj_er = tl.dot(q_blk, z_blk).to(tl.float32)
            proj_3d = tl.reshape(proj_er, (BT, BE, BR))

            m_addr = ((b * length + t_off[:, None]) * H + h) * R + r_off[None, :]
            m_blk = tl.load(m_ptr + m_addr, mask=valid_t[:, None] & valid_r[None, :], other=0.0).to(tl.float32)
            dyn = tl.sum(proj_3d * m_blk[:, None, :], axis=2)

            o_addr = ((b * length + t_off[:, None]) * H + h) * E + e_off[None, :]
            tl.store(out_ptr + o_addr, dyn, mask=valid_t[:, None] & valid_e[None, :])

    @triton.jit
    def _window_proj_dyn_bwd_kernel(
        d_base_ptr,
        q_ptr,
        m_ptr,
        z_ptr,
        dq_ptr,
        dm_ptr,
        dz_ptr,
        length,
        num_boundaries,
        refresh_interval,
        H: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        R: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BE: tl.constexpr,
        BR: tl.constexpr,
        BER: tl.constexpr,
    ):
        """Direct zero-copy TC VJP for window_proj_dyn_fwd -> (d_q, d_m, d_boundary_z)."""
        pid_bw = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = pid_bw // num_boundaries
        w = pid_bw - b * num_boundaries

        k_off = tl.arange(0, BK)
        valid_k = k_off < K
        er_off = tl.arange(0, BER)
        e_idx = er_off // BR
        r_idx = er_off - e_idx * BR
        valid_er = (e_idx < E) & (r_idx < R)
        e_off = tl.arange(0, BE)
        r_off = tl.arange(0, BR)
        valid_e = e_off < E
        valid_r = r_off < R

        z_base = ((b * num_boundaries + w) * H + h) * K * E * R
        z_addr = z_base + k_off[:, None] * (E * R) + e_idx[None, :] * R + r_idx[None, :]
        z_mask = valid_k[:, None] & valid_er[None, :]
        z_raw = tl.load(z_ptr + z_addr, mask=z_mask, other=0.0)
        z_qtype = z_raw.to(q_ptr.dtype.element_ty)
        z_f32 = z_raw.to(tl.float32)
        dz_acc = tl.zeros((BK, BER), dtype=tl.float32)

        w_start = w * refresh_interval
        w_end = tl.minimum(w_start + refresh_interval, length)
        t_local = tl.arange(0, BT)
        for t0 in range(0, refresh_interval, BT):
            t_off = w_start + t0 + t_local
            valid_t = t_off < w_end

            q_addr = ((b * length + t_off[:, None]) * H + h) * K + k_off[None, :]
            q_blk = tl.load(q_ptr + q_addr, mask=valid_t[:, None] & valid_k[None, :], other=0.0)
            proj_er = tl.dot(q_blk, z_qtype).to(tl.float32)
            proj_3d = tl.reshape(proj_er, (BT, BE, BR))

            db_addr = ((b * length + t_off[:, None]) * H + h) * E + e_off[None, :]
            db_blk = tl.load(d_base_ptr + db_addr, mask=valid_t[:, None] & valid_e[None, :], other=0.0).to(tl.float32)

            m_addr = ((b * length + t_off[:, None]) * H + h) * R + r_off[None, :]
            m_blk = tl.load(m_ptr + m_addr, mask=valid_t[:, None] & valid_r[None, :], other=0.0).to(tl.float32)

            dm_blk = tl.sum(db_blk[:, :, None] * proj_3d, axis=1)
            tl.store(dm_ptr + m_addr, dm_blk, mask=valid_t[:, None] & valid_r[None, :])

            d_proj_er = tl.reshape(db_blk[:, :, None] * m_blk[:, None, :], (BT, BER))
            d_proj_er = tl.where(valid_t[:, None] & valid_er[None, :], d_proj_er, 0.0)

            dq_blk = tl.dot(d_proj_er, tl.trans(z_f32), input_precision="tf32")
            tl.store(dq_ptr + q_addr, dq_blk, mask=valid_t[:, None] & valid_k[None, :])

            dz_acc += tl.dot(tl.trans(q_blk.to(tl.float32)), d_proj_er, input_precision="tf32")

        tl.store(dz_ptr + z_addr, dz_acc, mask=z_mask)


def build_write_plan_components(
    write_idx: torch.Tensor,
    num_experts: int,
    chunk_size: int = 64,
) -> dict[str, torch.Tensor | int]:
    """Build zero-sort write permutation, rank table, and FLA chunk metadata."""
    batch, length = write_idx.shape
    device = write_idx.device
    total_tokens = batch * length
    sorted_token_ids, inverse_write_pos, stream_counts, stream_offsets, rank_table = build_fast_write_permutation(
        write_idx, num_experts
    )
    (
        chunk_counts,
        chunk_prefix,
        cu_seqlens,
        cu_seqlens_pad,
        chunk_indices,
        chunk_offsets,
        chunk_lengths,
        num_chunks,
    ) = prepare_chunk_indices_zero_sync(
        stream_offsets, total_tokens, chunk_size, return_chunk_spans=True
    )
    return {
        "sorted_token_ids": sorted_token_ids,
        "inverse_write_pos": inverse_write_pos,
        "stream_counts": stream_counts,
        "stream_offsets": stream_offsets,
        "cu_seqlens": cu_seqlens,
        "cu_seqlens_pad": cu_seqlens_pad,
        "rank_table": rank_table,
        "chunk_counts": chunk_counts,
        "chunk_prefix": chunk_prefix,
        "chunk_indices": chunk_indices,
        "chunk_offsets": chunk_offsets,
        "chunk_lengths": chunk_lengths,
        "num_chunks": num_chunks,
        "num_events": total_tokens,
    }


def build_read_plan_from_write_components(
    wcomp: dict[str, torch.Tensor | int],
    read_idx: torch.Tensor,
    num_experts: int,
    chunk_size: int = 64,
    has_initial_state: bool = False,
) -> FastWriteReadPlans:
    """Build grouped owner-major ReadPlan reusing an existing write rank_table."""
    batch, length, topk = read_idx.shape
    device = read_idx.device
    num_streams = batch * num_experts
    num_chunks = int(wcomp["num_chunks"])
    total_edges = batch * length * topk

    task_edge_ids, task_owner_local_rank, init_offsets, owner_offsets = build_read_plan_zero_sort(
        read_idx=read_idx,
        rank_table=wcomp["rank_table"],
        chunk_prefix=wcomp["chunk_prefix"],
        num_experts=num_experts,
        chunk_size=chunk_size,
        num_streams=num_streams,
        num_chunks=num_chunks,
    )
    return FastWriteReadPlans(
        batch=batch,
        length=length,
        topk=topk,
        num_experts=num_experts,
        chunk_size=chunk_size,
        rank_table=wcomp["rank_table"],
        stream_counts=wcomp["stream_counts"],
        stream_offsets=wcomp["stream_offsets"],
        cu_seqlens_pad=wcomp["cu_seqlens_pad"],
        chunk_counts=wcomp["chunk_counts"],
        chunk_prefix=wcomp["chunk_prefix"],
        chunk_indices=wcomp["chunk_indices"],
        chunk_offsets=wcomp["chunk_offsets"],
        chunk_lengths=wcomp["chunk_lengths"],
        sorted_token_ids=wcomp["sorted_token_ids"],
        inverse_write_pos=wcomp["inverse_write_pos"],
        num_chunks=num_chunks,
        num_events=batch * length,
        num_edges=total_edges,
        task_edge_ids=task_edge_ids,
        task_owner_local_rank=task_owner_local_rank,
        owner_offsets=owner_offsets,
        init_offsets=init_offsets,
        has_initial_state=has_initial_state,
    )


def extract_boundary_index_fwd(
    chunk_states: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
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
    use_fast_smallr: bool = True,
) -> torch.Tensor:
    """Extract boundary state index Z with shape ``[B, N_b, H, K, E, R]``."""
    batch, _, length = rank_table.shape
    num_boundaries = ceil(length / refresh_interval)
    ek = event_k[0].contiguous() if event_k.ndim == 4 else event_k.contiguous()
    eu = event_v_new[0].contiguous() if event_v_new.ndim == 4 else event_v_new.contiguous()
    eg = (event_g_cumsum[0] if event_g_cumsum.ndim == 3 else event_g_cumsum).float().contiguous()
    cs = chunk_states[0].contiguous() if chunk_states.ndim == 5 else chunk_states.contiguous()
    heads, key_dim = ek.shape[1], ek.shape[2]
    value_dim = eu.shape[2]
    has_init = initial_state is not None
    init_arg = initial_state.contiguous() if has_init else cs

    bk = max(16, triton.next_power_of_2(key_dim))
    br = max(16, triton.next_power_of_2(index_dim))
    chunk_pad = max(16, triton.next_power_of_2(chunk_size))
    if (
        not has_init
        and chunk_indices is not None
        and chunk_lengths is not None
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
            if use_fast_smallr and index_dim <= 8:
                br_small = max(4, triton.next_power_of_2(index_dim))
                _extract_boundary_index_fwd_owner_smallr_kernel[(num_chunks, heads)](
                    cs,
                    ek,
                    eu,
                    eg,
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
                    BR=br_small,
                    num_warps=4,
                )
            else:
                _extract_boundary_index_fwd_owner_kernel[(num_chunks, heads)](
                    cs,
                    ek,
                    eu,
                    eg,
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
                    CHUNK_PAD=chunk_pad,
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
    _extract_boundary_index_fwd_kernel[(batch * num_boundaries * num_experts, heads)](
        cs,
        ek,
        eu,
        eg,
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
        CHUNK_PAD=chunk_pad,
        BK=bk,
        BR=br,
        HAS_INIT=has_init,
        num_warps=4,
    )
    return out_z


def extract_boundary_index_bwd(
    grad_z: torch.Tensor,
    chunk_states: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    rank_table: torch.Tensor,
    chunk_prefix: torch.Tensor,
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
    chunk_indices: torch.Tensor | None = None,
    boundary_z: torch.Tensor | None = None,
    use_fast_smallr: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Deterministic zero-atomic VJP of boundary state index extraction."""
    batch, _, length = rank_table.shape
    num_boundaries = grad_z.shape[1]
    ek = event_k[0].contiguous() if event_k.ndim == 4 else event_k.contiguous()
    eu = event_v_new[0].contiguous() if event_v_new.ndim == 4 else event_v_new.contiguous()
    eg = (event_g_cumsum[0] if event_g_cumsum.ndim == 3 else event_g_cumsum).float().contiguous()
    cs = chunk_states[0].contiguous() if chunk_states.ndim == 5 else chunk_states.contiguous()
    heads, key_dim = ek.shape[1], ek.shape[2]
    value_dim = eu.shape[2]
    device = ek.device

    d_chunk_r = torch.zeros((num_chunks, heads, key_dim, index_dim), device=device, dtype=torch.float32)
    d_event_k = torch.zeros((num_events, heads, key_dim), device=device, dtype=torch.float32)
    d_event_u_r = torch.zeros((num_events, heads, index_dim), device=device, dtype=torch.float32)
    d_event_g = torch.zeros((num_events, heads), device=device, dtype=torch.float32)
    d_init_r = (
        torch.zeros((batch, heads, num_experts, key_dim, index_dim), device=device, dtype=torch.float32)
        if has_init
        else None
    )
    bk = max(16, triton.next_power_of_2(key_dim))
    br = max(16, triton.next_power_of_2(index_dim))
    chunk_pad = max(16, triton.next_power_of_2(chunk_size))
    gz_c = grad_z.float().contiguous()
    rt_c = rank_table.contiguous()
    if chunk_indices is not None and ek.is_cuda and triton is not None:
        if num_chunks > 0:
            if use_fast_smallr and boundary_z is not None and index_dim <= 8:
                br_small = max(4, triton.next_power_of_2(index_dim))
                _extract_boundary_index_bwd_owner_rev_kernel[(num_chunks, heads)](
                    gz_c,
                    boundary_z.contiguous(),
                    ek,
                    eu,
                    eg,
                    rt_c,
                    chunk_indices.contiguous(),
                    chunk_offsets.contiguous(),
                    chunk_lengths.contiguous(),
                    d_chunk_r,
                    d_event_k,
                    d_event_u_r,
                    d_event_g,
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
                    BR=br_small,
                    num_warps=4,
                )
            else:
                _extract_boundary_index_bwd_owner_kernel[(num_chunks, heads)](
                    gz_c,
                    cs,
                    ek,
                    eu,
                    eg,
                    rt_c,
                    chunk_indices.contiguous(),
                    chunk_offsets.contiguous(),
                    chunk_lengths.contiguous(),
                    d_chunk_r,
                    d_event_k,
                    d_event_u_r,
                    d_event_g,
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
                    CHUNK_PAD=chunk_pad,
                    BK=bk,
                    BR=br,
                    num_warps=4,
                )
        if has_init:
            _extract_boundary_index_bwd_init_kernel[(batch * num_experts, heads)](
                gz_c,
                rt_c,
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
    else:
        d_init_arg = d_init_r if has_init else d_chunk_r
        _extract_boundary_index_bwd_kernel[(batch * num_experts, heads)](
            gz_c,
            cs,
            ek,
            eu,
            eg,
            rt_c,
            chunk_prefix.contiguous(),
            chunk_offsets.contiguous(),
            chunk_lengths.contiguous(),
            d_chunk_r,
            d_event_k,
            d_event_u_r,
            d_event_g,
            d_init_arg,
            length,
            num_boundaries,
            refresh_interval,
            num_experts,
            H=heads,
            K=key_dim,
            V=value_dim,
            R=index_dim,
            CHUNK=chunk_size,
            CHUNK_PAD=chunk_pad,
            BK=bk,
            BR=br,
            HAS_INIT=has_init,
            num_warps=4,
        )
    return d_chunk_r, d_event_k, d_event_u_r, d_event_g, d_init_r


def _broadcast_gamma_bth(gamma: torch.Tensor, batch: int, length: int, heads: int) -> torch.Tensor:
    gf = gamma.float()
    if gf.ndim == 0:
        return gf.view(1, 1, 1).expand(batch, length, heads)
    if gf.shape == (heads,):
        return gf.view(1, 1, heads).expand(batch, length, heads)
    if gf.shape == (batch, length, heads):
        return gf
    raise ValueError("gamma must be scalar, [H], or [B, T, H].")


def _reduce_grad_gamma(d_gamma_bth: torch.Tensor, orig_shape: torch.Size, orig_dtype: torch.dtype) -> torch.Tensor:
    if len(orig_shape) == 0:
        return d_gamma_bth.sum().to(orig_dtype)
    if len(orig_shape) == 1:
        return d_gamma_bth.sum(dim=(0, 1)).to(orig_dtype)
    return d_gamma_bth.to(orig_dtype)


def _window_gemm_proj_state(
    q: torch.Tensor,
    boundary_z: torch.Tensor,
    refresh_interval: int,
) -> torch.Tensor:
    """Compute ``proj_state[b, t, h, e, r] = q[b, t, h] @ boundary_z[b, w(t), h, :, e, r]`` via cuBLAS TC."""
    batch, length, heads, key_dim = q.shape
    num_boundaries = boundary_z.shape[1]
    num_experts = boundary_z.shape[4]
    index_dim = boundary_z.shape[5]
    pad = num_boundaries * refresh_interval - length
    q_in = F.pad(q, (0, 0, 0, 0, 0, pad)) if pad > 0 else q
    # [B, N_b, W, H, K] -> [B * N_b * H, W, K]
    q_win = (
        q_in.reshape(batch, num_boundaries, refresh_interval, heads, key_dim)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .reshape(batch * num_boundaries * heads, refresh_interval, key_dim)
    )
    z_win = boundary_z.reshape(batch * num_boundaries * heads, key_dim, num_experts * index_dim).to(q_win.dtype)
    proj_win = torch.bmm(q_win, z_win)
    proj = (
        proj_win.reshape(batch, num_boundaries, heads, refresh_interval, num_experts, index_dim)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(batch, num_boundaries * refresh_interval, heads, num_experts, index_dim)
    )
    if pad > 0:
        proj = proj[:, :length]
    return proj.contiguous()


def _window_gemm_proj_state_bwd(
    d_proj: torch.Tensor,
    q: torch.Tensor,
    boundary_z: torch.Tensor,
    refresh_interval: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact (d_q, d_boundary_z) of windowed batched GEMM via cuBLAS TC."""
    batch, length, heads, key_dim = q.shape
    num_boundaries = boundary_z.shape[1]
    num_experts = boundary_z.shape[4]
    index_dim = boundary_z.shape[5]
    pad = num_boundaries * refresh_interval - length
    q_in = F.pad(q, (0, 0, 0, 0, 0, pad)) if pad > 0 else q
    dp_in = F.pad(d_proj, (0, 0, 0, 0, 0, 0, 0, pad)) if pad > 0 else d_proj

    q_win = (
        q_in.reshape(batch, num_boundaries, refresh_interval, heads, key_dim)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .reshape(batch * num_boundaries * heads, refresh_interval, key_dim)
    )
    dp_win = (
        dp_in.reshape(batch, num_boundaries, refresh_interval, heads, num_experts * index_dim)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .reshape(batch * num_boundaries * heads, refresh_interval, num_experts * index_dim)
    )
    z_win = boundary_z.reshape(batch * num_boundaries * heads, key_dim, num_experts * index_dim).float()
    # Use FP32 bmm (TF32 Tensor Cores on Hopper) for full dynamic range on routing gradients
    dq_win = torch.bmm(dp_win.float(), z_win.transpose(1, 2))
    dz_win = torch.bmm(q_win.float().transpose(1, 2), dp_win.float())

    d_q = (
        dq_win.reshape(batch, num_boundaries, heads, refresh_interval, key_dim)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch, num_boundaries * refresh_interval, heads, key_dim)
    )
    if pad > 0:
        d_q = d_q[:, :length]
    d_z = dz_win.reshape(batch, num_boundaries, heads, key_dim, num_experts, index_dim)
    return d_q.contiguous(), d_z.contiguous()


def window_proj_dyn_fwd(
    q: torch.Tensor,
    m: torch.Tensor,
    boundary_z: torch.Tensor,
    refresh_interval: int,
) -> torch.Tensor:
    """Zero-copy TC forward for dynamic base term ``sum_r (q @ Z_w) * m`` -> ``[B, T, H, E]`` FP32."""
    batch, length, heads, key_dim = q.shape
    num_boundaries = boundary_z.shape[1]
    num_experts = boundary_z.shape[4]
    index_dim = boundary_z.shape[5]
    if q.is_cuda and triton is not None:
        out = torch.empty((batch, length, heads, num_experts), device=q.device, dtype=torch.float32)
        bt = max(16, min(64, triton.next_power_of_2(refresh_interval)))
        bk = max(16, triton.next_power_of_2(key_dim))
        be = max(4, triton.next_power_of_2(num_experts))
        br = max(4, triton.next_power_of_2(index_dim))
        _window_proj_dyn_fwd_kernel[(batch * num_boundaries, heads)](
            q.contiguous(),
            m.contiguous(),
            boundary_z.contiguous(),
            out,
            length,
            num_boundaries,
            refresh_interval,
            H=heads,
            K=key_dim,
            E=num_experts,
            R=index_dim,
            BT=bt,
            BK=bk,
            BE=be,
            BR=br,
            BER=be * br,
            num_warps=4,
        )
        return out
    proj_state = _window_gemm_proj_state(q, boundary_z, refresh_interval).float()
    return (proj_state * m.float().unsqueeze(-2)).sum(dim=-1).contiguous()


def window_proj_dyn_bwd(
    d_base: torch.Tensor,
    q: torch.Tensor,
    m: torch.Tensor,
    boundary_z: torch.Tensor,
    refresh_interval: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy TC VJP for ``window_proj_dyn_fwd`` -> ``(d_q, d_m, d_boundary_z)`` FP32."""
    batch, length, heads, key_dim = q.shape
    num_boundaries = boundary_z.shape[1]
    num_experts = boundary_z.shape[4]
    index_dim = boundary_z.shape[5]
    if q.is_cuda and triton is not None:
        d_q = torch.empty((batch, length, heads, key_dim), device=q.device, dtype=torch.float32)
        d_m = torch.empty((batch, length, heads, index_dim), device=q.device, dtype=torch.float32)
        d_z = torch.empty(
            (batch, num_boundaries, heads, key_dim, num_experts, index_dim),
            device=q.device,
            dtype=torch.float32,
        )
        bt = max(16, min(64, triton.next_power_of_2(refresh_interval)))
        bk = max(16, triton.next_power_of_2(key_dim))
        be = max(4, triton.next_power_of_2(num_experts))
        br = max(4, triton.next_power_of_2(index_dim))
        _window_proj_dyn_bwd_kernel[(batch * num_boundaries, heads)](
            d_base.contiguous(),
            q.contiguous(),
            m.contiguous(),
            boundary_z.contiguous(),
            d_q,
            d_m,
            d_z,
            length,
            num_boundaries,
            refresh_interval,
            H=heads,
            K=key_dim,
            E=num_experts,
            R=index_dim,
            BT=bt,
            BK=bk,
            BE=be,
            BR=br,
            BER=be * br,
            num_warps=4,
        )
        return d_q, d_m, d_z
    proj_state = _window_gemm_proj_state(q, boundary_z, refresh_interval).float()
    d_proj = d_base.float().unsqueeze(-1) * m.float().unsqueeze(-2)
    d_m = (d_base.float().unsqueeze(-1) * proj_state).sum(dim=-2)
    d_q, d_z = _window_gemm_proj_state_bwd(d_proj, q, boundary_z, refresh_interval)
    return d_q, d_m, d_z


def _stable_topk_gpu(logits: torch.Tensor, topk: int) -> torch.Tensor:
    expert = torch.arange(logits.shape[-1], device=logits.device, dtype=logits.dtype)
    adjusted = logits - expert.view(1, 1, -1) * torch.finfo(logits.dtype).eps
    return adjusted.topk(topk, dim=-1, sorted=True).indices.to(torch.int32)


class _FastBoundaryStateMoEFn(torch.autograd.Function):
    """Single-pass write-first TC Boundary-index State MoE autograd operator."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        route_keys: torch.Tensor,
        index_proj: torch.Tensor,
        gamma: torch.Tensor,
        initial_state: torch.Tensor | None,
        write_idx: torch.Tensor,
        read_topk: int,
        refresh_interval: int,
        chunk_size: int,
        scale: float,
        route_scale: float,
        output_final_state: bool,
        index_only_scan: bool,
        deterministic_tape: bool,
        rms_norm_dynamic: bool,
        dyn_norm_mode: str | None = None,
        dyn_bound: float = 2.0,
        dyn_tau: float = 0.05,
        vjp_bv: int = 128,
        vjp_num_warps: int = 4,
        mask_unwritten_reads: bool = False,
    ):
        batch, length, heads, key_dim = q.shape
        value_dim = v.shape[-1]
        num_experts = route_keys.shape[-2]
        index_dim = index_proj.shape[-1]
        has_init = initial_state is not None
        eff_dyn_mode = dyn_norm_mode if dyn_norm_mode is not None else ("rms" if rms_norm_dynamic else "none")
        if eff_dyn_mode not in ("none", "rms", "tanh_cal"):
            raise ValueError(f"Unsupported dyn_norm_mode: {eff_dyn_mode}")

        # 1. Shared write-only transition (exact, zero-sort)
        wcomp = build_write_plan_components(write_idx, num_experts, chunk_size=chunk_size)
        event_k, event_v, event_g, event_beta = gather_compact_kvgb(k, v, g, beta, wcomp["sorted_token_ids"])
        cu_seqlens = wcomp["cu_seqlens"]
        cu_seqlens_pad = wcomp["cu_seqlens_pad"]
        chunk_indices = wcomp["chunk_indices"]
        chunk_offsets_h = wcomp["chunk_prefix"].to(torch.long)
        event_g_cumsum = chunk_local_cumsum(
            g=event_g,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens_pad,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
            use_gate=False,
        )
        w_wy, u_wy, A_wy = chunk_gated_delta_rule_fwd_intra(
            k=event_k,
            v=event_v,
            g=event_g_cumsum,
            beta=event_beta,
            cu_seqlens=cu_seqlens_pad,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        compact_initial = None
        if has_init:
            compact_initial = (
                initial_state.permute(0, 2, 1, 3, 4)
                .reshape(batch * num_experts, heads, key_dim, value_dim)
                .contiguous()
            )
        chunk_states, event_v_new, compact_final = chunk_gated_delta_rule_fwd_h(
            k=event_k,
            w=w_wy,
            u=u_wy,
            g=event_g_cumsum,
            initial_state=compact_initial,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets_h,
        )

        # 2. Boundary index extraction Z [B, N_b, H, K, E, R]
        boundary_z = extract_boundary_index_fwd(
            chunk_states=chunk_states,
            event_k=event_k,
            event_v_new=event_v_new,
            event_g_cumsum=event_g_cumsum,
            initial_state=initial_state,
            rank_table=wcomp["rank_table"],
            chunk_prefix=wcomp["chunk_prefix"],
            chunk_offsets=wcomp["chunk_offsets"],
            refresh_interval=refresh_interval,
            num_experts=num_experts,
            index_dim=index_dim,
            chunk_size=chunk_size,
            out_dtype=q.dtype,
            chunk_indices=wcomp["chunk_indices"],
            chunk_lengths=wcomp["chunk_lengths"],
        )

        # 3. Windowed batched Tensor Core routing logits
        if route_keys.ndim == 3:
            rk_flat = route_keys.permute(1, 0, 2).reshape(num_experts, heads * key_dim).to(q.dtype)
            base_mean = (
                F.linear(q.contiguous().reshape(batch * length, heads * key_dim), rk_flat)
                .float()
                .reshape(batch, length, num_experts)
                * (route_scale / float(heads))
            )
        else:
            q_mean_f = q.mean(dim=2, dtype=torch.float32)
            base_mean = F.linear(q_mean_f, route_keys.float()) * route_scale  # [B, T, E]
        if index_proj.ndim == 3:
            index_query = fused_per_head_index_proj_fwd(q, index_proj.to(q.dtype))
        else:
            index_query = torch.matmul(q, index_proj.to(q.dtype))  # [B, T, H, R]
        dynamic_raw = window_proj_dyn_fwd(q, index_query, boundary_z, refresh_interval)  # [B, T, H, E]
        written_mask = (
            compute_causal_written_mask(write_idx, num_experts, has_initial_state=has_init)
            if mask_unwritten_reads
            else None
        )
        use_fused_score = (
            q.is_cuda
            and triton is not None
            and 2 <= read_topk <= 8
            and eff_dyn_mode in ("none", "rms")
            and (
                (gamma.ndim == 1 and gamma.numel() == heads)
                or (gamma.ndim == 3 and gamma.shape == (batch, length, heads))
            )
        )
        if use_fused_score:
            dyn_inv_rms, _, read_logits, read_idx, read_weight = fused_dyn_score_top2_fwd(
                base_mean,
                dynamic_raw,
                gamma,
                scale=scale,
                rms_norm_dynamic=(eff_dyn_mode == "rms"),
                compute_top2=True,
                written_mask=written_mask,
                read_topk=read_topk,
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
            gamma_bth = _broadcast_gamma_bth(gamma, batch, length, heads)
            read_logits = base_mean + (gamma_bth.unsqueeze(-1) * dynamic_eff).mean(dim=2)  # [B, T, E]
            if written_mask is not None:
                read_logits = torch.where(written_mask, read_logits, torch.full_like(read_logits, -1.0e4))
            read_idx = _stable_topk_gpu(read_logits, read_topk)
            sel_logits = read_logits.gather(-1, read_idx.long())
            read_weight = torch.softmax(sel_logits, dim=-1)

        # 4. Sparse content readout (skipped when index_only_scan=True)
        if index_only_scan:
            plans = None
            owner_queue = None
            init_queue = None
            output = torch.zeros((batch, length, heads, value_dim), device=q.device, dtype=q.dtype)
        else:
            plans = build_read_plan_from_write_components(
                wcomp, read_idx, num_experts, chunk_size=chunk_size, has_initial_state=has_init
            )
            num_streams = batch * num_experts
            owner_queue = build_compact_owner_queue(
                plans.owner_offsets, plans.num_chunks, plans.num_edges, offset_base=1, rows_per_task=256
            )
            init_queue = (
                build_compact_owner_queue(
                    plans.init_offsets, num_streams, plans.num_edges, offset_base=0, rows_per_task=256
                )
                if has_init
                else None
            )
            output = compact_owner_readout_fwd_tc(
                q=q,
                event_k=event_k,
                event_v_new=event_v_new,
                event_g_cumsum=event_g_cumsum,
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
                chunk_size=chunk_size,
                scale=scale,
                init_offsets=plans.init_offsets,
                num_streams=num_streams,
                query_tile=32,
                rows_per_task=256,
                bv=128,
                owner_queue=owner_queue,
                init_queue=init_queue,
            )

        final_state = None
        if output_final_state and compact_final is not None:
            final_state = (
                compact_final.reshape(batch, num_experts, heads, key_dim, value_dim)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
            )
        last_boundary_z = (
            boundary_z[:, -1].permute(0, 1, 3, 2, 4).detach().float().contiguous()
            if output_final_state
            else torch.empty(0, device=q.device, dtype=torch.float32)
        )

        saved_init = initial_state if has_init else torch.empty(0, device=q.device, dtype=q.dtype)
        saved_cinit = compact_initial if has_init else torch.empty(0, device=q.device, dtype=q.dtype)
        saved_wm = written_mask.to(torch.int8).contiguous() if written_mask is not None else torch.empty(0, device=q.device, dtype=torch.int8)
        ctx.save_for_backward(
            q,
            event_k,
            event_v,
            event_g,
            event_beta,
            route_keys,
            index_proj,
            gamma,
            w_wy,
            A_wy,
            event_v_new,
            event_g_cumsum,
            chunk_states,
            boundary_z,
            index_query,
            dynamic_raw,
            dyn_inv_rms,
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
        ctx.num_experts = num_experts
        ctx.refresh_interval = refresh_interval
        ctx.chunk_size = chunk_size
        ctx.scale = scale
        ctx.route_scale = route_scale
        ctx.index_only_scan = index_only_scan
        ctx.deterministic_tape = deterministic_tape
        ctx.rms_norm_dynamic = rms_norm_dynamic
        ctx.eff_dyn_mode = eff_dyn_mode
        ctx.dyn_bound = float(dyn_bound)
        ctx.dyn_tau = max(float(dyn_tau), 1e-6)
        ctx.use_fused_score = use_fused_score
        ctx.has_wm = written_mask is not None
        ctx.vjp_bv = int(vjp_bv)
        ctx.vjp_num_warps = int(vjp_num_warps)
        ctx.mark_non_differentiable(read_idx, last_boundary_z)
        return output, final_state, read_idx, read_weight, read_logits, last_boundary_z

    @staticmethod
    def backward(
        ctx,
        grad_output: torch.Tensor | None,
        grad_final_state: torch.Tensor | None,
        grad_read_idx: torch.Tensor | None,
        grad_read_weight: torch.Tensor | None,
        grad_read_logits: torch.Tensor | None,
        grad_last_boundary_z: torch.Tensor | None,
    ):
        del grad_read_idx, grad_last_boundary_z
        (
            q,
            event_k,
            event_v,
            event_g,
            event_beta,
            route_keys,
            index_proj,
            gamma,
            w_wy,
            A_wy,
            event_v_new,
            event_g_cumsum,
            chunk_states,
            boundary_z,
            index_query,
            dynamic_raw,
            dyn_inv_rms,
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
        refresh_interval = ctx.refresh_interval
        chunk_size = ctx.chunk_size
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

        # 1. Content sparse readout VJP
        if (not ctx.index_only_scan) and (grad_output is not None):
            d_q_read, d_ek, d_eu, d_eg, d_h, d_init_read, d_rw_content = compact_owner_readout_vjp_tc(
                grad_output=grad_output,
                q=q,
                event_k=event_k,
                event_v_new=event_v_new,
                event_g_cumsum=event_g_cumsum,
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
                chunk_size=chunk_size,
                scale=scale,
                init_offsets=plans.init_offsets,
                num_streams=num_streams,
                query_tile=64,
                rows_per_task=256,
                bv=ctx.vjp_bv,
                deterministic_tape=ctx.deterministic_tape,
                owner_queue=ctx.owner_queue,
                init_queue=ctx.init_queue,
                keep_fp32_grads=True,
                vjp_num_warps=ctx.vjp_num_warps,
            )
        else:
            d_q_read = torch.zeros_like(q, dtype=torch.float32)
            d_ek = torch.zeros((num_events, heads, key_dim), device=q.device, dtype=torch.float32)
            d_eu = torch.zeros((num_events, heads, value_dim), device=q.device, dtype=torch.float32)
            d_eg = torch.zeros((num_events, heads), device=q.device, dtype=torch.float32)
            d_h = torch.zeros((num_chunks, heads, key_dim, value_dim), device=q.device, dtype=torch.float32)
            d_init_read = None
            d_rw_content = torch.zeros_like(read_weight, dtype=torch.float32)

        # 2. Analytic routing score VJP -> (d_q_route, d_route_keys, d_index_proj, d_gamma, d_boundary_z)
        d_rw_total = d_rw_content.float()
        if grad_read_weight is not None:
            d_rw_total = d_rw_total + grad_read_weight.float()
        if ctx.use_fused_score:
            d_read_logits, d_dyn, d_gamma = fused_dyn_score_top2_bwd(
                d_rw_total,
                read_idx,
                read_weight,
                grad_read_logits,
                None,
                None,
                dynamic_raw,
                dyn_inv_rms,
                gamma,
                scale=scale,
                rms_norm_dynamic=(ctx.eff_dyn_mode == "rms"),
                written_mask=saved_wm if ctx.has_wm else None,
            )
        else:
            dot_rw = (read_weight * d_rw_total).sum(dim=-1, keepdim=True)
            d_sel_logits = read_weight * (d_rw_total - dot_rw)
            d_read_logits = torch.zeros((batch, length, num_experts), device=q.device, dtype=torch.float32)
            d_read_logits.scatter_add_(-1, read_idx.long(), d_sel_logits)
            if grad_read_logits is not None:
                d_read_logits = d_read_logits + grad_read_logits.float()
            d_comb = (d_read_logits / float(heads)).unsqueeze(2).expand(batch, length, heads, num_experts)
            gamma_bth = _broadcast_gamma_bth(gamma, batch, length, heads)
            if ctx.eff_dyn_mode == "rms":
                u_norm = dynamic_raw * dyn_inv_rms
                dynamic_eff = u_norm * scale
            elif ctx.eff_dyn_mode == "tanh_cal":
                u_norm = dyn_inv_rms
                dynamic_eff = (scale * ctx.dyn_bound) * u_norm
            else:
                u_norm = dynamic_raw
                dynamic_eff = dynamic_raw
            d_gamma_bth = (d_comb * dynamic_eff).sum(dim=-1)
            d_gamma = _reduce_grad_gamma(d_gamma_bth, gamma.shape, gamma.dtype)
            d_dyn_eff = d_comb * gamma_bth.unsqueeze(-1)
            if ctx.eff_dyn_mode == "rms":
                d_u = d_dyn_eff * scale
                c_rms = (d_u * u_norm).mean(dim=-1, keepdim=True)
                d_dyn = dyn_inv_rms * (d_u - u_norm * c_rms)
            elif ctx.eff_dyn_mode == "tanh_cal":
                d_dyn = d_dyn_eff * ((scale * ctx.dyn_bound / ctx.dyn_tau) * (1.0 - u_norm * u_norm))
            else:
                d_dyn = d_dyn_eff

        d_base_mean = d_read_logits * (route_scale / float(heads))  # [B, T, E]
        if route_keys.ndim == 3:
            db_flat_q = d_base_mean.reshape(-1, num_experts).to(q.dtype)
            q_flat_q = q.contiguous().reshape(-1, heads * key_dim)
            d_route_keys = (
                torch.matmul(db_flat_q.t(), q_flat_q)
                .reshape(num_experts, heads, key_dim)
                .permute(1, 0, 2)
                .contiguous()
                .to(route_keys.dtype)
            )
            rk_flat_q = route_keys.permute(1, 0, 2).reshape(num_experts, heads * key_dim).to(q.dtype)
            d_q_base = torch.matmul(db_flat_q, rk_flat_q).reshape(batch, length, heads, key_dim).float()
        else:
            q_sum_h = q.sum(dim=2, dtype=torch.float32)  # [B, T, K]
            d_route_keys = torch.matmul(
                d_base_mean.reshape(-1, num_experts).t(),
                q_sum_h.reshape(-1, key_dim),
            ).to(route_keys.dtype)
            d_q_base = torch.matmul(d_base_mean, route_keys.float()).unsqueeze(2)  # [B, T, 1, K]

        d_q_z, d_index_query, d_boundary_z = window_proj_dyn_bwd(
            d_dyn, q, index_query, boundary_z, refresh_interval
        )
        d_iq_io = d_index_query.to(q.dtype)
        if index_proj.ndim == 3:
            d_q_m, d_index_proj = fused_per_head_index_proj_bwd(q, d_iq_io, index_proj)
        else:
            d_index_proj = torch.matmul(
                q.reshape(-1, key_dim).t(),
                d_iq_io.reshape(-1, index_dim),
            ).to(index_proj.dtype)
            d_q_m = torch.matmul(d_iq_io, index_proj.to(q.dtype).t()).float()
        d_q = (d_q_read.float() + d_q_base + d_q_m + d_q_z).to(q.dtype)

        # 3. Direct deterministic dZ VJP merged with Content Readout cotangents
        d_h_r, d_ek_idx, d_eu_r, d_eg_idx, d_init_r = extract_boundary_index_bwd(
            grad_z=d_boundary_z,
            chunk_states=chunk_states,
            event_k=event_k,
            event_v_new=event_v_new,
            event_g_cumsum=event_g_cumsum,
            rank_table=wcomp["rank_table"],
            chunk_prefix=wcomp["chunk_prefix"],
            chunk_offsets=wcomp["chunk_offsets"],
            chunk_lengths=wcomp["chunk_lengths"],
            refresh_interval=refresh_interval,
            num_experts=num_experts,
            index_dim=index_dim,
            num_chunks=num_chunks,
            num_events=num_events,
            has_init=has_init,
            chunk_size=chunk_size,
            chunk_indices=wcomp["chunk_indices"],
            boundary_z=boundary_z,
        )

        # 4. Specialized write-only transition backward (zero Q/dO, direct r-channel & epilogue fusion)
        cu_seqlens = wcomp["cu_seqlens"]
        cu_seqlens_pad = wcomp["cu_seqlens_pad"]
        chunk_indices = wcomp["chunk_indices"]
        chunk_offsets_h = wcomp["chunk_prefix"].to(torch.long)
        d_final_b = None
        if grad_final_state is not None:
            d_final_b = (
                grad_final_state.permute(0, 2, 1, 3, 4)
                .reshape(num_streams, heads, key_dim, value_dim)
                .contiguous()
            )
        dh, d_init_fla, dv_new = chunk_bwd_dhu_write_only(
            k=event_k,
            w=w_wy,
            g=event_g_cumsum,
            dv=d_eu,
            h0=compact_initial,
            dht=d_final_b,
            dht_chunks=d_h,
            dv_r_ext=d_eu_r,
            dht_chunks_r_ext=d_h_r,
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets_h,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        d_k, d_v, d_g, d_beta = chunk_bwd_wy_write_only_unpack(
            k=event_k,
            v=event_v,
            v_new=event_v_new,
            g=event_g_cumsum,
            beta=event_beta,
            A=A_wy,
            h=chunk_states,
            dh=dh,
            dv=dv_new,
            sorted_token_ids=wcomp["sorted_token_ids"],
            batch=batch,
            length=length,
            cu_seqlens=cu_seqlens_pad,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            dek_ext=d_ek,
            dek_bdy=d_ek_idx,
            deg_ext=d_eg,
            deg_bdy=d_eg_idx,
            k_out_dtype=event_k.dtype,
            v_out_dtype=event_v.dtype,
            g_out_dtype=event_g.dtype,
            beta_out_dtype=event_beta.dtype,
        )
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
            d_beta,
            d_route_keys,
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
        )


def fast_boundary_state_moe(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    route_keys: torch.Tensor,
    *,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    write_idx: torch.Tensor | None = None,
    refresh_interval: int = 64,
    read_topk: int = 2,
    chunk_size: int = 64,
    scale: float | None = None,
    route_scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    index_only_scan: bool = False,
    deterministic_tape: bool = False,
    rms_norm_dynamic: bool = False,
    return_metadata: bool = False,
    dyn_norm_mode: str | None = None,
    dyn_bound: float = 2.0,
    dyn_tau: float = 0.05,
    vjp_bv: int = 128,
    vjp_num_warps: int = 4,
    mask_unwritten_reads: bool = False,
):
    """Write-first BF16 Tensor Core Boundary-index State MoE (B)."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if route_scale is None:
        route_scale = scale
    if write_idx is None:
        with torch.no_grad():
            if route_keys.ndim == 3:
                write_idx = torch.einsum("bthk,hek->bte", k.float(), route_keys.float()).argmax(dim=-1)
            else:
                write_idx = F.linear(k.float().mean(dim=2), route_keys.float()).argmax(dim=-1)
    write_idx = write_idx.to(torch.int32).contiguous()
    output, final_state, read_idx, read_weight, read_logits, last_boundary_z = _FastBoundaryStateMoEFn.apply(
        q,
        k,
        v,
        log_decay,
        beta,
        route_keys,
        index_proj,
        gamma,
        initial_state,
        write_idx,
        int(read_topk),
        int(refresh_interval),
        int(chunk_size),
        float(scale),
        float(route_scale),
        bool(output_final_state),
        bool(index_only_scan),
        bool(deterministic_tape),
        bool(rms_norm_dynamic),
        dyn_norm_mode,
        float(dyn_bound),
        float(dyn_tau),
        int(vjp_bv),
        int(vjp_num_warps),
        bool(mask_unwritten_reads),
    )
    if not return_metadata:
        return output, final_state
    meta = {
        "write_idx": write_idx,
        "read_idx": read_idx,
        "read_weight": read_weight,
        "read_logits": read_logits,
        "last_boundary_z": last_boundary_z if output_final_state else None,
    }
    return output, final_state, meta


__all__ = [
    "build_write_plan_components",
    "build_read_plan_from_write_components",
    "extract_boundary_index_fwd",
    "extract_boundary_index_bwd",
    "fast_boundary_state_moe",
]
