# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""High-performance BF16 Tensor Core sparse readout, VJP, and zero-sync plans.

This module implements:
1. Single-pass GPU per-expert cumulative write rank table and zero-sort
   time-ordered write permutation (eliminates int64 argsort and slow outer-dim
   cumsum).
2. PHBA-style GPU-native compact owner task queue with static bounded grid and
   device-side task guard (zero .item() host syncs, no max-owner rectangular
   padding, immune to route-skew tail variance).
3. Blockwise BF16 Tensor Core tl.dot forward and analytic GEMM VJP kernels
   that load H_c, K_w, U_w, G_w once per multi-tile owner task, accumulate
   dH, dU, dK, dG in FP32 registers, eliminate Q@H_c / P@U recomputation in
   backward via exact w-factorization, and write conflict-free dQ_edge and
   dw_edge per unique read edge.
4. Both split-owner block reduction (Route A) and PHBA-style deterministic
   bounded tape + owner merge (Route B).
5. Grouped (batch, expert) initial-state sentinel kernels with an explicit
   zero-initial fastpath when initial_state is None.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
from fla.ops.state_moe.sparse_plan import ReadPlan, WritePlan
from fla.ops.state_moe.write_only_bwd import (
    chunk_bwd_dhu_write_only,
    chunk_bwd_wy_write_only_unpack,
)
from fla.ops.state_moe.write_only_ew import chunk_ew_fwd_intra

_SPLIT_P1_HOIST_HU: bool = True
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2


LN2 = 0.6931471805599453


@dataclass(frozen=True)
class CompactOwnerQueue:
    """Device-side compact tile schedule for real write-chunk or init owners."""

    work_owner: torch.Tensor
    work_edge_start: torch.Tensor
    work_edge_end: torch.Tensor
    work_split_count: torch.Tensor
    work_split_id: torch.Tensor
    task_offsets: torch.Tensor
    total_tasks_dev: torch.Tensor
    max_tasks_bound: int
    rows_per_task: int


@dataclass(frozen=True)
class FastWriteReadPlans:
    """Zero-sort GPU-native write/read metadata for compact write-only ops."""

    batch: int
    length: int
    topk: int
    num_experts: int
    chunk_size: int
    rank_table: torch.Tensor
    stream_counts: torch.Tensor
    stream_offsets: torch.Tensor
    cu_seqlens_pad: torch.Tensor
    chunk_counts: torch.Tensor
    chunk_prefix: torch.Tensor
    chunk_indices: torch.Tensor
    chunk_offsets: torch.Tensor
    chunk_lengths: torch.Tensor
    sorted_token_ids: torch.Tensor
    inverse_write_pos: torch.Tensor
    num_chunks: int
    num_events: int
    num_edges: int
    task_edge_ids: torch.Tensor
    task_owner_local_rank: torch.Tensor
    owner_offsets: torch.Tensor
    init_offsets: torch.Tensor
    has_initial_state: bool


if triton is not None:

    @triton.jit
    def _write_rank_table_kernel(
        write_idx_ptr,
        valid_tokens_ptr,
        rank_table_ptr,
        stream_counts_ptr,
        length,
        num_experts,
        HAS_VALID: tl.constexpr,
        BT: tl.constexpr,
    ):
        """Compute exact per-(batch, expert) cumulative write ranks along T."""
        batch = tl.program_id(0).to(tl.int64)
        expert = tl.program_id(1).to(tl.int64)
        stream = batch * num_experts + expert
        valid_len = tl.load(valid_tokens_ptr + batch).to(tl.int32) if HAS_VALID else length
        running = tl.zeros((), dtype=tl.int32)
        offsets = tl.arange(0, BT)
        for t0 in range(0, length, BT):
            t = t0 + offsets
            in_bounds = t < length
            w = tl.load(write_idx_ptr + batch * length + t, mask=in_bounds, other=-1)
            is_e = in_bounds & (t < valid_len) & (w == expert)
            is_e_i32 = is_e.to(tl.int32)
            c = tl.cumsum(is_e_i32, axis=0) + running
            tl.store(rank_table_ptr + stream * length + t, c - 1, mask=in_bounds)
            running += tl.sum(is_e_i32, axis=0)
        tl.store(stream_counts_ptr + stream, running)

    @triton.jit
    def _scatter_write_perm_kernel(
        write_idx_ptr,
        rank_table_ptr,
        stream_offsets_ptr,
        sorted_token_ids_ptr,
        inverse_write_pos_ptr,
        total_tokens,
        length,
        num_experts,
        BLOCK: tl.constexpr,
    ):
        """Build exact time-ordered compact write permutation without sorting."""
        tid = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = tid < total_tokens
        batch = tid // length
        t = tid - batch * length
        expert = tl.load(write_idx_ptr + tid, mask=valid, other=0).to(tl.int64)
        stream = batch * num_experts + expert
        rank = tl.load(rank_table_ptr + stream * length + t, mask=valid, other=0).to(tl.int64)
        base = tl.load(stream_offsets_ptr + stream, mask=valid, other=0).to(tl.int64)
        pos = base + rank
        tl.store(sorted_token_ids_ptr + pos, tid.to(tl.int32), mask=valid)
        tl.store(inverse_write_pos_ptr + tid, pos.to(tl.int32), mask=valid)

    @triton.jit
    def _build_read_edge_keys_kernel(
        read_idx_ptr,
        rank_table_ptr,
        chunk_prefix_ptr,
        edge_key_ptr,
        edge_local_ptr,
        total_edges,
        length,
        num_experts,
        num_streams,
        total_buckets,
        KR: tl.constexpr,
        CHUNK: tl.constexpr,
        SHIFT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Encode each read edge's owner bucket (sentinel streams first) + edge id."""
        eid = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = eid < total_edges
        qid = eid // KR
        batch = qid // length
        t = qid - batch * length
        expert = tl.load(read_idx_ptr + eid, mask=valid, other=-1).to(tl.int64)
        active = valid & (expert >= 0)
        stream = batch * num_experts + expert
        rank = tl.load(rank_table_ptr + stream * length + t, mask=active, other=-1).to(tl.int64)
        has_write = active & (rank >= 0)
        c_base = tl.load(chunk_prefix_ptr + stream, mask=has_write, other=0).to(tl.int64)
        chunk_id = c_base + (rank // CHUNK)
        local_rank = rank - (rank // CHUNK) * CHUNK
        bucket = tl.where(active, tl.where(has_write, num_streams + chunk_id, stream), total_buckets)
        key = (bucket << SHIFT) | eid
        tl.store(edge_key_ptr + eid, key.to(edge_key_ptr.dtype.element_ty), mask=valid)
        tl.store(edge_local_ptr + eid, tl.where(has_write, local_rank, -1).to(tl.int32), mask=valid)

    @triton.jit
    def _unpack_sorted_read_edges_kernel(
        sorted_key_ptr,
        edge_local_ptr,
        task_edge_ids_ptr,
        task_owner_local_ptr,
        total_edges,
        MASK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = idx < total_edges
        key = tl.load(sorted_key_ptr + idx, mask=valid, other=0).to(tl.int64)
        eid = (key & MASK).to(tl.int32)
        local_r = tl.load(edge_local_ptr + eid.to(tl.int64), mask=valid, other=-1)
        tl.store(task_edge_ids_ptr + idx, eid, mask=valid)
        tl.store(task_owner_local_ptr + idx, local_r, mask=valid)

    @triton.jit
    def _read_plan_tile_hist_kernel(
        read_idx_ptr,
        rank_table_ptr,
        chunk_prefix_ptr,
        edge_bucket_ptr,
        edge_local_ptr,
        edge_intra_rank_ptr,
        tile_hist_ptr,
        total_edges,
        length,
        num_experts,
        num_streams,
        total_buckets,
        KR: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Compute bucket, local rank, deterministic intra-tile rank, and zero-atomic tile histogram."""
        tile = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, BLOCK_E)
        eid = tile * BLOCK_E + lane.to(tl.int64)
        valid = eid < total_edges
        qid = eid // KR
        batch = qid // length
        t = qid - batch * length
        expert = tl.load(read_idx_ptr + eid, mask=valid, other=-1).to(tl.int64)
        active = valid & (expert >= 0)
        stream = batch * num_experts + expert
        rank = tl.load(rank_table_ptr + stream * length + t, mask=active, other=-1).to(tl.int64)
        has_write = active & (rank >= 0)
        c_base = tl.load(chunk_prefix_ptr + stream, mask=has_write, other=0).to(tl.int64)
        chunk_id = c_base + (rank // CHUNK)
        local_rank = rank - (rank // CHUNK) * CHUNK
        bucket = tl.where(active, tl.where(has_write, num_streams + chunk_id, stream), -1).to(tl.int32)
        bucket_s = tl.where(active, bucket, -1)

        same = active[:, None] & active[None, :] & (bucket_s[:, None] == bucket_s[None, :])
        intra_rank = tl.sum((same & (lane[None, :] < lane[:, None])).to(tl.int32), axis=1)
        has_later = tl.sum((same & (lane[None, :] > lane[:, None])).to(tl.int32), axis=1) > 0
        is_last = active & (~has_later)

        tl.store(edge_bucket_ptr + eid, bucket, mask=valid)
        tl.store(edge_local_ptr + eid, tl.where(has_write, local_rank, -1).to(tl.int32), mask=valid)
        tl.store(edge_intra_rank_ptr + eid, intra_rank, mask=valid)
        tl.store(
            tile_hist_ptr + tile * total_buckets + bucket.to(tl.int64),
            intra_rank + 1,
            mask=is_last,
        )

    @triton.jit
    def _read_plan_col_prefix_kernel(
        tile_hist_ptr,
        bucket_totals_ptr,
        num_tiles,
        total_buckets,
        NT_PAD: tl.constexpr,
    ):
        """In-place exclusive prefix scan across tile histograms per bucket."""
        b = tl.program_id(0).to(tl.int64)
        t = tl.arange(0, NT_PAD)
        mt = t < num_tiles
        addr = t.to(tl.int64) * total_buckets + b
        c = tl.load(tile_hist_ptr + addr, mask=mt, other=0).to(tl.int32)
        incl = tl.cumsum(c, axis=0)
        tl.store(tile_hist_ptr + addr, incl - c, mask=mt)
        tl.store(bucket_totals_ptr + b, tl.sum(c, axis=0))

    @triton.jit
    def _read_plan_bucket_prefix_kernel(
        bucket_totals_ptr,
        bucket_base_ptr,
        init_offsets_ptr,
        owner_offsets_ptr,
        num_streams,
        total_buckets,
        BB_PAD: tl.constexpr,
    ):
        """Single-CTA exclusive scan of bucket totals into bucket_base, init_offsets, owner_offsets."""
        b = tl.arange(0, BB_PAD)
        mb = b < total_buckets
        tot = tl.load(bucket_totals_ptr + b, mask=mb, other=0).to(tl.int32)
        incl = tl.cumsum(tot, axis=0)
        excl = incl - tot
        tl.store(bucket_base_ptr + b, excl, mask=mb)
        tl.store(init_offsets_ptr + 0, 0)
        tl.store(owner_offsets_ptr + 0, 0)
        tl.store(init_offsets_ptr + (b + 1).to(tl.int64), incl, mask=mb & (b < num_streams))
        init_end = tl.sum(tl.where(mb & (b == (num_streams - 1)), incl, 0), axis=0)
        tl.store(owner_offsets_ptr + 1, init_end)
        tl.store(
            owner_offsets_ptr + (b - num_streams + 2).to(tl.int64),
            incl,
            mask=mb & (b >= num_streams),
        )

    @triton.jit
    def _read_plan_tile_scatter_kernel(
        edge_bucket_ptr,
        edge_local_ptr,
        edge_intra_rank_ptr,
        tile_hist_ptr,
        bucket_base_ptr,
        task_edge_ids_ptr,
        task_owner_local_ptr,
        total_edges,
        total_buckets,
        BLOCK_E: tl.constexpr,
    ):
        """Zero-atomic deterministic stable scatter of read edges into owner-grouped order."""
        tile = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, BLOCK_E)
        eid = tile * BLOCK_E + lane.to(tl.int64)
        valid = eid < total_edges
        b = tl.load(edge_bucket_ptr + eid, mask=valid, other=-1).to(tl.int64)
        active = valid & (b >= 0)
        loc = tl.load(edge_local_ptr + eid, mask=active, other=-1).to(tl.int32)
        ir = tl.load(edge_intra_rank_ptr + eid, mask=active, other=0).to(tl.int32)
        base = tl.load(bucket_base_ptr + b, mask=active, other=0).to(tl.int32)
        toff = tl.load(tile_hist_ptr + tile * total_buckets + b, mask=active, other=0).to(tl.int32)
        dst = (base + toff + ir).to(tl.int64)
        tl.store(task_edge_ids_ptr + dst, eid.to(tl.int32), mask=active)
        tl.store(task_owner_local_ptr + dst, loc, mask=active)

    @triton.jit
    def _sorted_bucket_ends_kernel(
        sorted_buckets_ptr,
        starts_ptr,
        ends_ptr,
        total_edges,
        BLOCK: tl.constexpr,
    ):
        """Zero-atomic, zero-sync bin counts for a sorted non-negative bucket array."""
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = i < total_edges
        b_cur = tl.load(sorted_buckets_ptr + i, mask=valid, other=0).to(tl.int32)
        has_prev = valid & (i > 0)
        b_prev = tl.load(sorted_buckets_ptr + tl.where(has_prev, i - 1, 0), mask=has_prev, other=-1).to(tl.int32)
        is_start = valid & ((i == 0) | (b_cur != b_prev))
        tl.store(starts_ptr + b_cur.to(tl.int64), i.to(tl.int32), mask=is_start)

        has_next = valid & (i + 1 < total_edges)
        b_next = tl.load(sorted_buckets_ptr + tl.where(has_next, i + 1, 0), mask=has_next, other=-1).to(tl.int32)
        is_end = valid & ((i + 1 == total_edges) | (b_cur != b_next))
        tl.store(ends_ptr + b_cur.to(tl.int64), (i + 1).to(tl.int32), mask=is_end)

    @triton.jit
    def _sorted_keys_to_offsets_kernel(
        sorted_keys_ptr,
        init_offsets_ptr,
        owner_offsets_ptr,
        total_edges,
        num_streams,
        num_chunks,
        SHIFT: tl.constexpr,
        BLOCK: tl.constexpr,
        MAX_STEPS: tl.constexpr,
    ):
        """Directly binary-search sorted keys into init_offsets & owner_offsets in 1 kernel."""
        total_buckets = num_streams + num_chunks
        idx = tl.program_id(0).to(tl.int32) * BLOCK + tl.arange(0, BLOCK)
        valid = idx <= total_buckets
        target = idx.to(tl.int64) << SHIFT

        lo = tl.zeros((BLOCK,), dtype=tl.int32)
        hi = tl.full((BLOCK,), total_edges, dtype=tl.int32)
        for _ in range(MAX_STEPS):
            mid = (lo + hi) >> 1
            active = valid & (lo < hi)
            val = tl.load(sorted_keys_ptr + mid.to(tl.int64), mask=active & (mid < total_edges), other=0).to(tl.int64)
            go_right = active & (val < target)
            go_left = active & (val >= target)
            lo = tl.where(go_right, mid + 1, lo)
            hi = tl.where(go_left, mid, hi)

        tl.store(init_offsets_ptr + idx.to(tl.int64), lo, mask=valid & (idx <= num_streams))
        tl.store(owner_offsets_ptr + idx.to(tl.int64), 0, mask=valid & (idx == 0))
        tl.store(
            owner_offsets_ptr + (idx - num_streams + 1).to(tl.int64),
            lo,
            mask=valid & (idx >= num_streams),
        )

    @triton.jit
    def _owner_task_prefix_kernel(
        owner_offsets_ptr,
        task_offsets_ptr,
        num_owners,
        OFFSET_BASE: tl.constexpr,
        ROWS_PER_TASK: tl.constexpr,
        BO: tl.constexpr,
    ):
        """Single-block prefix scan of per-owner task counts into task_offsets [num_owners + 1]."""
        o = tl.arange(0, BO)
        valid = o < num_owners
        beg = tl.load(owner_offsets_ptr + OFFSET_BASE + o.to(tl.int64), mask=valid, other=0).to(tl.int32)
        end = tl.load(owner_offsets_ptr + OFFSET_BASE + o.to(tl.int64) + 1, mask=valid, other=0).to(tl.int32)
        cnt = end - beg
        ntasks = tl.where(valid, (cnt + (ROWS_PER_TASK - 1)) // ROWS_PER_TASK, 0).to(tl.int32)
        cs = tl.cumsum(ntasks, axis=0)
        tl.store(task_offsets_ptr + o.to(tl.int64), 0, mask=(o == 0))
        tl.store(task_offsets_ptr + 1 + o.to(tl.int64), cs, mask=valid)

    @triton.jit
    def _stream_prefix_kernel(
        stream_counts_ptr,
        stream_offsets_ptr,
        num_streams,
        NS_PAD: tl.constexpr,
    ):
        """Single-block prefix scan of stream_counts into stream_offsets [num_streams + 1] (zero F.pad)."""
        s = tl.arange(0, NS_PAD)
        valid = s < num_streams
        cnt = tl.load(stream_counts_ptr + s, mask=valid, other=0).to(tl.int32)
        cs = tl.cumsum(cnt, axis=0)
        tl.store(stream_offsets_ptr + s, 0, mask=(s == 0))
        tl.store(stream_offsets_ptr + 1 + s, cs, mask=valid)

    @triton.jit
    def _accum_expert_counts_kernel(
        write_idx_ptr,
        pending_ptr,
        total_tokens,
        BT: tl.constexpr,
    ):
        """Zero-atomic, zero-sync per-expert write count accumulator into FP32 buffer."""
        e = tl.program_id(0).to(tl.int32)
        acc = tl.zeros((), dtype=tl.int32)
        off = tl.arange(0, BT)
        for i0 in range(0, total_tokens, BT):
            idx = i0 + off
            m = idx < total_tokens
            w = tl.load(write_idx_ptr + idx, mask=m, other=-1).to(tl.int32)
            acc += tl.sum((m & (w == e)).to(tl.int32), axis=0)
        cur = tl.load(pending_ptr + e)
        tl.store(pending_ptr + e, cur + acc.to(tl.float32))

    @triton.jit
    def _chunk_prefix_and_cu_kernel(
        stream_offsets_ptr,
        chunk_counts_ptr,
        chunk_prefix_ptr,
        cu_real_ptr,
        cu_pad_ptr,
        chunk_offsets_ptr,
        num_streams,
        total_tokens,
        nt_max,
        CHUNK: tl.constexpr,
        NS_PAD: tl.constexpr,
    ):
        """Compute chunk_counts, chunk_prefix, cu_seqlens_real, and cu_seqlens_pad in one kernel."""
        s = tl.arange(0, NS_PAD)
        m_s = s < num_streams
        s_beg = tl.load(stream_offsets_ptr + s, mask=m_s, other=total_tokens).to(tl.int32)
        s_end = tl.load(stream_offsets_ptr + s + 1, mask=m_s, other=total_tokens).to(tl.int32)
        lens = tl.where(m_s, s_end - s_beg, 0)
        cc = (lens + (CHUNK - 1)) // CHUNK
        tl.store(chunk_counts_ptr + s, cc, mask=m_s)
        cp = tl.cumsum(cc, axis=0)
        tl.store(chunk_prefix_ptr + 0, 0)
        tl.store(chunk_prefix_ptr + s + 1, cp, mask=m_s)
        tl.store(cu_real_ptr + s, s_beg.to(tl.int64), mask=m_s)
        tl.store(cu_pad_ptr + s, s_beg.to(tl.int64), mask=m_s)
        tl.store(cu_real_ptr + num_streams, tl.full((), total_tokens, dtype=tl.int64))
        tl.store(cu_pad_ptr + num_streams, tl.full((), total_tokens, dtype=tl.int64))
        tl.store(cu_pad_ptr + num_streams + 1, tl.full((), total_tokens, dtype=tl.int64))
        tl.store(chunk_offsets_ptr + nt_max, tl.full((), total_tokens, dtype=tl.int32))

    @triton.jit
    def _fill_chunk_metadata_kernel(
        stream_offsets_ptr,
        chunk_prefix_ptr,
        chunk_indices_ptr,
        chunk_offsets_ptr,
        chunk_lengths_ptr,
        num_streams,
        total_tokens,
        nt_max,
        CHUNK: tl.constexpr,
        BT: tl.constexpr,
    ):
        """Fill chunk_indices, chunk_offsets, and chunk_lengths for all streams + dummy tail."""
        s = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, BT)
        if s < num_streams:
            s_beg = tl.load(stream_offsets_ptr + s).to(tl.int32)
            s_end = tl.load(stream_offsets_ptr + s + 1).to(tl.int32)
            c0 = tl.load(chunk_prefix_ptr + s).to(tl.int32)
            c1 = tl.load(chunk_prefix_ptr + s + 1).to(tl.int32)
            n_c = c1 - c0
            for j0 in range(0, n_c, BT):
                j = j0 + lane
                m = j < n_c
                dst = (c0 + j).to(tl.int64)
                tl.store(chunk_indices_ptr + dst * 2, s, mask=m)
                tl.store(chunk_indices_ptr + dst * 2 + 1, j.to(tl.int64), mask=m)
                cs = s_beg + j * CHUNK
                cl = tl.minimum(CHUNK, s_end - cs)
                tl.store(chunk_offsets_ptr + dst, cs, mask=m)
                tl.store(chunk_lengths_ptr + dst, cl, mask=m)
        else:
            c0 = tl.load(chunk_prefix_ptr + num_streams).to(tl.int32)
            n_pad = nt_max - c0
            for j0 in range(0, n_pad, BT):
                j = j0 + lane
                m = j < n_pad
                dst = (c0 + j).to(tl.int64)
                tl.store(chunk_indices_ptr + dst * 2, num_streams, mask=m)
                tl.store(chunk_indices_ptr + dst * 2 + 1, tl.zeros((BT,), dtype=tl.int64), mask=m)
                tl.store(chunk_offsets_ptr + dst, tl.full((BT,), total_tokens, dtype=tl.int32), mask=m)
                tl.store(chunk_lengths_ptr + dst, tl.zeros((BT,), dtype=tl.int32), mask=m)

    @triton.jit
    def _fused_owner_queue_kernel(
        owner_offsets_ptr,
        task_offsets_ptr,
        work_owner_ptr,
        work_edge_start_ptr,
        work_edge_end_ptr,
        work_split_count_ptr,
        work_split_id_ptr,
        num_owners,
        OFFSET_BASE: tl.constexpr,
        ROWS_PER_TASK: tl.constexpr,
        BO: tl.constexpr,
    ):
        """Single-CTA fused prefix + task scatter for compact owner queue (num_owners <= 2048)."""
        o = tl.arange(0, BO)
        m = o < num_owners
        b0 = tl.load(owner_offsets_ptr + o + OFFSET_BASE, mask=m, other=0).to(tl.int32)
        b1 = tl.load(owner_offsets_ptr + o + OFFSET_BASE + 1, mask=m, other=0).to(tl.int32)
        cnt = tl.where(m, b1 - b0, 0)
        nt = tl.where(m, (cnt + ROWS_PER_TASK - 1) // ROWS_PER_TASK, 0)
        pref = tl.cumsum(nt, axis=0)
        t_start = pref - nt
        tl.store(task_offsets_ptr + 0, 0)
        tl.store(task_offsets_ptr + o + 1, pref, mask=m)
        is_single = m & (nt == 1)
        dst1 = t_start.to(tl.int64)
        tl.store(work_owner_ptr + dst1, o.to(tl.int32), mask=is_single)
        tl.store(work_edge_start_ptr + dst1, b0, mask=is_single)
        tl.store(work_edge_end_ptr + dst1, b1, mask=is_single)
        tl.store(work_split_count_ptr + dst1, nt, mask=is_single)
        tl.store(work_split_id_ptr + dst1, tl.zeros((BO,), dtype=tl.int32), mask=is_single)
        max_nt = tl.max(nt, axis=0)
        for tile in range(0, max_nt):
            active = m & (nt > 1) & (tile < nt)
            e0 = b0 + tile * ROWS_PER_TASK
            e1 = tl.minimum(e0 + ROWS_PER_TASK, b1)
            dst = (t_start + tile).to(tl.int64)
            tl.store(work_owner_ptr + dst, o.to(tl.int32), mask=active)
            tl.store(work_edge_start_ptr + dst, e0, mask=active)
            tl.store(work_edge_end_ptr + dst, e1, mask=active)
            tl.store(work_split_count_ptr + dst, nt, mask=active)
            tl.store(work_split_id_ptr + dst, tl.full((BO,), tile, dtype=tl.int32), mask=active)

    @triton.jit
    def _scatter_owner_tasks_kernel(
        owner_offsets_ptr,
        task_offsets_ptr,
        work_owner_ptr,
        work_edge_start_ptr,
        work_edge_end_ptr,
        work_split_count_ptr,
        work_split_id_ptr,
        num_owners,
        OFFSET_BASE: tl.constexpr,
        ROWS_PER_TASK: tl.constexpr,
        BT: tl.constexpr,
    ):
        """PHBA-style GPU task scatter: emit only non-empty tiles per owner."""
        owner = tl.program_id(0).to(tl.int64)
        if owner >= num_owners:
            return
        edge_begin = tl.load(owner_offsets_ptr + owner + OFFSET_BASE).to(tl.int32)
        edge_end = tl.load(owner_offsets_ptr + owner + OFFSET_BASE + 1).to(tl.int32)
        t_start = tl.load(task_offsets_ptr + owner).to(tl.int32)
        t_end = tl.load(task_offsets_ptr + owner + 1).to(tl.int32)
        n_tasks = t_end - t_start
        lane = tl.arange(0, BT)
        for i in range(0, n_tasks, BT):
            tile = i + lane
            valid = tile < n_tasks
            e0 = edge_begin + tile * ROWS_PER_TASK
            e1 = tl.minimum(e0 + ROWS_PER_TASK, edge_end)
            dst = (t_start + tile).to(tl.int64)
            tl.store(work_owner_ptr + dst, owner.to(tl.int32), mask=valid)
            tl.store(work_edge_start_ptr + dst, e0, mask=valid)
            tl.store(work_edge_end_ptr + dst, e1, mask=valid)
            tl.store(work_split_count_ptr + dst, n_tasks, mask=valid)
            tl.store(work_split_id_ptr + dst, tile, mask=valid)

    @triton.jit
    def _fused_gather_kvgb_kernel(
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        sorted_token_ids_ptr,
        ek_ptr,
        ev_ptr,
        eg_ptr,
        eb_ptr,
        num_events,
        stride_vt,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Gather BLOCK_N compact write events (K, V, g, beta) per CTA."""
        pid_n = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        pos = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = pos < num_events
        tid = tl.load(sorted_token_ids_ptr + pos, mask=mn, other=0).to(tl.int64)
        k_off = tl.arange(0, BK)
        v_off = tl.arange(0, BV)
        mk = mn[:, None] & (k_off[None, :] < K)
        mv = mn[:, None] & (v_off[None, :] < V)
        k_val = tl.load(k_ptr + (tid[:, None] * H + head) * K + k_off[None, :], mask=mk, other=0.0)
        v_val = tl.load(v_ptr + tid[:, None] * stride_vt + head * V + v_off[None, :], mask=mv, other=0.0)
        g_val = tl.load(g_ptr + tid * H + head, mask=mn, other=0.0)
        b_val = tl.load(beta_ptr + tid * H + head, mask=mn, other=0.0)
        tl.store(ek_ptr + (pos[:, None] * H + head) * K + k_off[None, :], k_val, mask=mk)
        tl.store(ev_ptr + (pos[:, None] * H + head) * V + v_off[None, :], v_val, mask=mv)
        tl.store(eg_ptr + pos * H + head, g_val, mask=mn)
        tl.store(eb_ptr + pos * H + head, b_val, mask=mn)

    @triton.jit
    def _fused_unpack_dkvgb_kernel(
        dek_ptr,
        dev_ptr,
        deg_ptr,
        deb_ptr,
        inv_pos_ptr,
        dk_ptr,
        dv_ptr,
        dg_ptr,
        db_ptr,
        total_tokens,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Conflict-free inverse permutation for (dK, dV, dg, dbeta)."""
        tid = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        if tid >= total_tokens:
            return
        pos = tl.load(inv_pos_ptr + tid).to(tl.int64)
        k_off = tl.arange(0, BK)
        v_off = tl.arange(0, BV)
        mk = k_off < K
        mv = v_off < V
        dk_val = tl.load(dek_ptr + (pos * H + head) * K + k_off, mask=mk, other=0.0)
        dv_val = tl.load(dev_ptr + (pos * H + head) * V + v_off, mask=mv, other=0.0)
        dg_val = tl.load(deg_ptr + pos * H + head)
        db_val = tl.load(deb_ptr + pos * H + head)
        tl.store(dk_ptr + (tid * H + head) * K + k_off, dk_val, mask=mk)
        tl.store(dv_ptr + (tid * H + head) * V + v_off, dv_val, mask=mv)
        tl.store(dg_ptr + tid * H + head, dg_val)
        tl.store(db_ptr + tid * H + head, db_val)

    @triton.jit
    def _tc_owner_readout_fwd_kernel(
        q_ptr,
        event_k_ptr,
        event_u_ptr,
        event_g_ptr,
        chunk_state_ptr,
        read_weight_ptr,
        task_edge_ids_ptr,
        task_local_ptr,
        chunk_offsets_ptr,
        chunk_lengths_ptr,
        work_owner_ptr,
        work_edge_start_ptr,
        work_edge_end_ptr,
        total_tasks_ptr,
        edge_out_ptr,
        scale,
        stride_q_n,
        stride_q_h,
        stride_ek_n,
        stride_ek_h,
        stride_eu_n,
        stride_eu_h,
        stride_eg_n,
        stride_eg_h,
        stride_cs_n,
        stride_cs_h,
        stride_cs_k,
        stride_eo_e,
        stride_eo_h,
        K: tl.constexpr,
        V: tl.constexpr,
        KR: tl.constexpr,
        CHUNK: tl.constexpr,
        QB: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Blockwise BF16 Tensor Core owner-major sparse readout forward."""
        task_id = tl.program_id(0).to(tl.int64)
        total_tasks = tl.load(total_tasks_ptr).to(tl.int64)
        if task_id >= total_tasks:
            return
        head = tl.program_id(1).to(tl.int64)
        v_tile = tl.program_id(2).to(tl.int64)

        owner = tl.load(work_owner_ptr + task_id).to(tl.int64)
        edge_start = tl.load(work_edge_start_ptr + task_id).to(tl.int32)
        edge_end = tl.load(work_edge_end_ptr + task_id).to(tl.int32)
        chunk_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)
        chunk_len = tl.load(chunk_lengths_ptr + owner).to(tl.int32)

        k_off = tl.arange(0, BK)
        v_off = v_tile * BV + tl.arange(0, BV)
        c_off = tl.arange(0, CHUNK)
        valid_k = k_off < K
        valid_v = v_off < V
        valid_c = c_off < chunk_len

        k_w = tl.load(
            event_k_ptr + (chunk_start + c_off[:, None]) * stride_ek_n + head * stride_ek_h + k_off[None, :],
            mask=valid_c[:, None] & valid_k[None, :],
            other=0.0,
        )
        u_w = tl.load(
            event_u_ptr + (chunk_start + c_off[:, None]) * stride_eu_n + head * stride_eu_h + v_off[None, :],
            mask=valid_c[:, None] & valid_v[None, :],
            other=0.0,
        )
        g_w = tl.load(
            event_g_ptr + (chunk_start + c_off) * stride_eg_n + head * stride_eg_h,
            mask=valid_c,
            other=0.0,
        ).to(tl.float32)
        h_c = tl.load(
            chunk_state_ptr + owner * stride_cs_n + head * stride_cs_h + k_off[:, None] * stride_cs_k + v_off[None, :],
            mask=valid_k[:, None] & valid_v[None, :],
            other=0.0,
        )
        q_dtype = q_ptr.dtype.element_ty
        h_c_c = h_c.to(q_dtype)
        k_w_t = tl.trans(k_w.to(q_dtype))
        u_w_c = u_w.to(q_dtype)

        row_lane = tl.arange(0, QB)
        for row_base in range(edge_start, edge_end, QB):
            m = row_base + row_lane
            valid_row = m < edge_end
            m64 = m.to(tl.int64)
            edge_id = tl.load(task_edge_ids_ptr + m64, mask=valid_row, other=0).to(tl.int64)
            local_rank = tl.load(task_local_ptr + m64, mask=valid_row, other=0).to(tl.int32)
            q_id = edge_id // KR
            w = tl.load(read_weight_ptr + edge_id, mask=valid_row, other=0.0).to(tl.float32)

            q = tl.load(
                q_ptr + q_id[:, None] * stride_q_n + head * stride_q_h + k_off[None, :],
                mask=valid_row[:, None] & valid_k[None, :],
                other=0.0,
            )
            end_g = tl.load(
                event_g_ptr + (chunk_start + local_rank.to(tl.int64)) * stride_eg_n + head * stride_eg_h,
                mask=valid_row,
                other=0.0,
            ).to(tl.float32)
            decay_end = tl.exp2(end_g)

            z_acc = tl.dot(q, h_c_c, out_dtype=tl.float32) * decay_end[:, None]
            b_mat = tl.dot(q, k_w_t, out_dtype=tl.float32)
            causal = valid_row[:, None] & (c_off[None, :] <= local_rank[:, None]) & valid_c[None, :]
            diff = tl.where(causal, end_g[:, None] - g_w[None, :], -1.0e9)
            a_mat = tl.where(causal, tl.exp2(diff), 0.0)
            p_mat = (a_mat * b_mat).to(q.dtype)
            z_acc = tl.dot(p_mat, u_w_c, acc=z_acc)

            out = z_acc * (w * scale)[:, None]
            tl.store(
                edge_out_ptr + edge_id[:, None] * stride_eo_e + head * stride_eo_h + v_off[None, :],
                out.to(edge_out_ptr.dtype.element_ty),
                mask=valid_row[:, None] & valid_v[None, :],
            )

    @triton.jit
    def _tc_initial_readout_fwd_kernel(
        q_ptr,
        initial_state_ptr,
        read_weight_ptr,
        task_edge_ids_ptr,
        work_stream_ptr,
        work_edge_start_ptr,
        work_edge_end_ptr,
        total_tasks_ptr,
        edge_out_ptr,
        scale,
        stride_q_n,
        stride_q_h,
        stride_init_s,
        stride_init_h,
        stride_init_k,
        stride_eo_e,
        stride_eo_h,
        K: tl.constexpr,
        V: tl.constexpr,
        KR: tl.constexpr,
        QB: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Grouped (batch, expert) Tensor Core forward for rank==-1 sentinel edges."""
        task_id = tl.program_id(0).to(tl.int64)
        total_tasks = tl.load(total_tasks_ptr).to(tl.int64)
        if task_id >= total_tasks:
            return
        head = tl.program_id(1).to(tl.int64)
        v_tile = tl.program_id(2).to(tl.int64)

        stream = tl.load(work_stream_ptr + task_id).to(tl.int64)
        edge_start = tl.load(work_edge_start_ptr + task_id).to(tl.int32)
        edge_end = tl.load(work_edge_end_ptr + task_id).to(tl.int32)

        k_off = tl.arange(0, BK)
        v_off = v_tile * BV + tl.arange(0, BV)
        valid_k = k_off < K
        valid_v = v_off < V
        h_init = tl.load(
            initial_state_ptr + stream * stride_init_s + head * stride_init_h + k_off[:, None] * stride_init_k + v_off[None, :],
            mask=valid_k[:, None] & valid_v[None, :],
            other=0.0,
        )
        row_lane = tl.arange(0, QB)
        for row_base in range(edge_start, edge_end, QB):
            m = row_base + row_lane
            valid_row = m < edge_end
            m64 = m.to(tl.int64)
            edge_id = tl.load(task_edge_ids_ptr + m64, mask=valid_row, other=0).to(tl.int64)
            q_id = edge_id // KR
            w = tl.load(read_weight_ptr + edge_id, mask=valid_row, other=0.0).to(tl.float32)
            q = tl.load(
                q_ptr + q_id[:, None] * stride_q_n + head * stride_q_h + k_off[None, :],
                mask=valid_row[:, None] & valid_k[None, :],
                other=0.0,
            )
            z = tl.dot(q, h_init.to(q.dtype), out_dtype=tl.float32)
            out = z * (w * scale)[:, None]
            tl.store(
                edge_out_ptr + edge_id[:, None] * stride_eo_e + head * stride_eo_h + v_off[None, :],
                out.to(edge_out_ptr.dtype.element_ty),
                mask=valid_row[:, None] & valid_v[None, :],
            )

    @triton.jit
    def _tc_owner_readout_vjp_kernel(
        q_ptr,
        event_k_ptr,
        event_u_ptr,
        event_g_ptr,
        chunk_state_ptr,
        grad_output_ptr,
        read_weight_ptr,
        task_edge_ids_ptr,
        task_local_ptr,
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
        devent_u_ptr,
        devent_g_ptr,
        dchunk_ptr,
        scale,
        stride_q_n,
        stride_q_h,
        stride_ek_n,
        stride_ek_h,
        stride_eu_n,
        stride_eu_h,
        stride_eg_n,
        stride_eg_h,
        stride_cs_n,
        stride_cs_h,
        stride_cs_k,
        stride_do_n,
        stride_do_h,
        stride_dqe_e,
        stride_dqe_h,
        stride_dqe_vt,
        stride_dwe_e,
        stride_dwe_h,
        stride_dek_n,
        stride_dek_h,
        stride_deu_n,
        stride_deu_h,
        stride_deg_n,
        stride_deg_h,
        stride_dcs_n,
        stride_dcs_h,
        stride_dcs_k,
        K: tl.constexpr,
        V: tl.constexpr,
        KR: tl.constexpr,
        CHUNK: tl.constexpr,
        QB: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        NV_TILES: tl.constexpr,
    ):
        """Blockwise BF16 Tensor Core GEMM VJP with exact w-factorization."""
        task_id = tl.program_id(0).to(tl.int64)
        total_tasks = tl.load(total_tasks_ptr).to(tl.int64)
        if task_id >= total_tasks:
            return
        head = tl.program_id(1).to(tl.int64)
        v_tile = tl.program_id(2).to(tl.int64)

        owner = tl.load(work_owner_ptr + task_id).to(tl.int64)
        edge_start = tl.load(work_edge_start_ptr + task_id).to(tl.int32)
        edge_end = tl.load(work_edge_end_ptr + task_id).to(tl.int32)
        split_count = tl.load(work_split_count_ptr + task_id).to(tl.int32)
        chunk_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)
        chunk_len = tl.load(chunk_lengths_ptr + owner).to(tl.int32)

        k_off = tl.arange(0, BK)
        v_off = v_tile * BV + tl.arange(0, BV)
        c_off = tl.arange(0, CHUNK)
        valid_k = k_off < K
        valid_v = v_off < V
        valid_c = c_off < chunk_len

        k_w = tl.load(
            event_k_ptr + (chunk_start + c_off[:, None]) * stride_ek_n + head * stride_ek_h + k_off[None, :],
            mask=valid_c[:, None] & valid_k[None, :],
            other=0.0,
        )
        u_w = tl.load(
            event_u_ptr + (chunk_start + c_off[:, None]) * stride_eu_n + head * stride_eu_h + v_off[None, :],
            mask=valid_c[:, None] & valid_v[None, :],
            other=0.0,
        )
        g_w = tl.load(
            event_g_ptr + (chunk_start + c_off) * stride_eg_n + head * stride_eg_h,
            mask=valid_c,
            other=0.0,
        ).to(tl.float32)
        h_c = tl.load(
            chunk_state_ptr + owner * stride_cs_n + head * stride_cs_h + k_off[:, None] * stride_cs_k + v_off[None, :],
            mask=valid_k[:, None] & valid_v[None, :],
            other=0.0,
        )
        q_dtype = q_ptr.dtype.element_ty
        h_c_t = tl.trans(h_c.to(q_dtype))
        k_w_c = k_w.to(q_dtype)
        k_w_t = tl.trans(k_w_c)
        u_w_t = tl.trans(u_w.to(q_dtype))

        dh_acc = tl.zeros((BK, BV), dtype=tl.float32)
        du_acc = tl.zeros((CHUNK, BV), dtype=tl.float32)
        dk_acc = tl.zeros((CHUNK, BK), dtype=tl.float32)
        dg_acc = tl.zeros((CHUNK,), dtype=tl.float32)

        row_lane = tl.arange(0, QB)
        for row_base in range(edge_start, edge_end, QB):
            m = row_base + row_lane
            valid_row = m < edge_end
            m64 = m.to(tl.int64)
            edge_id = tl.load(task_edge_ids_ptr + m64, mask=valid_row, other=0).to(tl.int64)
            local_rank = tl.load(task_local_ptr + m64, mask=valid_row, other=0).to(tl.int32)
            q_id = edge_id // KR
            w = tl.load(read_weight_ptr + edge_id, mask=valid_row, other=0.0).to(tl.float32)

            q = tl.load(
                q_ptr + q_id[:, None] * stride_q_n + head * stride_q_h + k_off[None, :],
                mask=valid_row[:, None] & valid_k[None, :],
                other=0.0,
            )
            dy = tl.load(
                grad_output_ptr + q_id[:, None] * stride_do_n + head * stride_do_h + v_off[None, :],
                mask=valid_row[:, None] & valid_v[None, :],
                other=0.0,
            )
            end_g = tl.load(
                event_g_ptr + (chunk_start + local_rank.to(tl.int64)) * stride_eg_n + head * stride_eg_h,
                mask=valid_row,
                other=0.0,
            ).to(tl.float32)
            decay_end = tl.exp2(end_g)
            dy_c = dy.to(q_dtype)

            tilde_dq_base = tl.dot(dy_c, h_c_t, out_dtype=tl.float32) * decay_end[:, None]
            q_w0 = (q.to(tl.float32) * (w * decay_end)[:, None]).to(q_dtype)
            dh_acc = tl.dot(tl.trans(q_w0), dy_c, acc=dh_acc)
            base_dot = tl.sum(q.to(tl.float32) * tilde_dq_base, axis=1)

            b_mat = tl.dot(q, k_w_t, out_dtype=tl.float32)
            causal = valid_row[:, None] & (c_off[None, :] <= local_rank[:, None]) & valid_c[None, :]
            diff = tl.where(causal, end_g[:, None] - g_w[None, :], -1.0e9)
            a_mat = tl.where(causal, tl.exp2(diff), 0.0)
            p_f32 = a_mat * b_mat
            p_w_bf16 = (p_f32 * w[:, None]).to(q_dtype)

            du_acc = tl.dot(tl.trans(p_w_bf16), dy_c, acc=du_acc)
            tilde_dp = tl.dot(dy_c, u_w_t, out_dtype=tl.float32)
            tilde_x = p_f32 * tilde_dp
            local_dot = tl.sum(tilde_x, axis=1)

            db_mat = (a_mat * (w[:, None] * tilde_dp)).to(q_dtype)
            dq_local = tl.dot(db_mat, k_w_c, out_dtype=tl.float32)
            dk_acc = tl.dot(tl.trans(db_mat), q, acc=dk_acc)

            end_adj = w * (base_dot + local_dot)
            match_end = valid_row[:, None] & (local_rank[:, None] == c_off[None, :])
            dg_end_c = tl.sum(tl.where(match_end, end_adj[:, None], 0.0), axis=0)
            dg_write_c = tl.sum(w[:, None] * tilde_x, axis=0)
            dg_acc += dg_end_c - dg_write_c

            dq_edge = (w[:, None] * tilde_dq_base + dq_local) * scale
            dw_val = (base_dot + local_dot) * scale
            tl.store(
                dq_edge_ptr + edge_id[:, None] * stride_dqe_e + head * stride_dqe_h + v_tile * stride_dqe_vt + k_off[None, :],
                dq_edge.to(dq_edge_ptr.dtype.element_ty),
                mask=valid_row[:, None] & valid_k[None, :],
            )
            tl.store(
                dw_edge_ptr + edge_id * stride_dwe_e + head * stride_dwe_h + v_tile,
                dw_val,
                mask=valid_row,
            )

        dh_acc = dh_acc * scale
        du_acc = du_acc * scale
        dk_acc = dk_acc * scale
        dg_acc = dg_acc * (scale * 0.6931471805599453)

        dh_addr = owner * stride_dcs_n + head * stride_dcs_h + k_off[:, None] * stride_dcs_k + v_off[None, :]
        du_addr = (chunk_start + c_off[:, None]) * stride_deu_n + head * stride_deu_h + v_off[None, :]
        dk_addr = (chunk_start + c_off[:, None]) * stride_dek_n + head * stride_dek_h + k_off[None, :]
        dg_addr = (chunk_start + c_off) * stride_deg_n + head * stride_deg_h

        if split_count == 1:
            tl.store(dchunk_ptr + dh_addr, dh_acc, mask=valid_k[:, None] & valid_v[None, :])
            tl.store(devent_u_ptr + du_addr, du_acc, mask=valid_c[:, None] & valid_v[None, :])
            if NV_TILES == 1:
                tl.store(devent_k_ptr + dk_addr, dk_acc, mask=valid_c[:, None] & valid_k[None, :])
                tl.store(devent_g_ptr + dg_addr, dg_acc, mask=valid_c)
            else:
                tl.atomic_add(devent_k_ptr + dk_addr, dk_acc, mask=valid_c[:, None] & valid_k[None, :])
                tl.atomic_add(devent_g_ptr + dg_addr, dg_acc, mask=valid_c)
        else:
            tl.atomic_add(dchunk_ptr + dh_addr, dh_acc, mask=valid_k[:, None] & valid_v[None, :])
            tl.atomic_add(devent_u_ptr + du_addr, du_acc, mask=valid_c[:, None] & valid_v[None, :])
            tl.atomic_add(devent_k_ptr + dk_addr, dk_acc, mask=valid_c[:, None] & valid_k[None, :])
            tl.atomic_add(devent_g_ptr + dg_addr, dg_acc, mask=valid_c)

    @triton.jit
    def _tc_owner_vjp_dq_dk_dg_kernel(
        q_ptr,
        event_k_ptr,
        event_u_ptr,
        event_g_ptr,
        chunk_state_ptr,
        grad_output_ptr,
        read_weight_ptr,
        task_edge_ids_ptr,
        task_local_ptr,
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
        devent_g_ptr,
        scale,
        stride_q_n,
        stride_q_h,
        stride_ek_n,
        stride_ek_h,
        stride_eu_n,
        stride_eu_h,
        stride_eg_n,
        stride_eg_h,
        stride_cs_n,
        stride_cs_h,
        stride_cs_k,
        stride_do_n,
        stride_do_h,
        stride_dqe_e,
        stride_dqe_h,
        stride_dwe_e,
        stride_dwe_h,
        stride_dek_n,
        stride_dek_h,
        stride_deg_n,
        stride_deg_h,
        K: tl.constexpr,
        V: tl.constexpr,
        KR: tl.constexpr,
        CHUNK: tl.constexpr,
        QB: tl.constexpr,
        BK: tl.constexpr,
        BV_INNER: tl.constexpr,
        NV_INNER: tl.constexpr,
        HOIST_HU: tl.constexpr = False,
    ):
        """Split zero-spill VJP Pass 1: exact (dq_edge, dw_edge, devent_k, devent_g) across all V with zero V-tile atomics."""
        task_id = tl.program_id(0).to(tl.int64)
        total_tasks = tl.load(total_tasks_ptr).to(tl.int64)
        if task_id >= total_tasks:
            return
        head = tl.program_id(1).to(tl.int64)

        owner = tl.load(work_owner_ptr + task_id).to(tl.int64)
        edge_start = tl.load(work_edge_start_ptr + task_id).to(tl.int32)
        edge_end = tl.load(work_edge_end_ptr + task_id).to(tl.int32)
        split_count = tl.load(work_split_count_ptr + task_id).to(tl.int32)
        chunk_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)
        chunk_len = tl.load(chunk_lengths_ptr + owner).to(tl.int32)

        k_off = tl.arange(0, BK)
        c_off = tl.arange(0, CHUNK)
        valid_k = k_off < K
        valid_c = c_off < chunk_len

        k_w = tl.load(
            event_k_ptr + (chunk_start + c_off[:, None]) * stride_ek_n + head * stride_ek_h + k_off[None, :],
            mask=valid_c[:, None] & valid_k[None, :],
            other=0.0,
        )
        g_w = tl.load(
            event_g_ptr + (chunk_start + c_off) * stride_eg_n + head * stride_eg_h,
            mask=valid_c,
            other=0.0,
        ).to(tl.float32)
        q_dtype = q_ptr.dtype.element_ty
        k_w_c = k_w.to(q_dtype)
        k_w_t = tl.trans(k_w_c)

        dk_acc = tl.zeros((CHUNK, BK), dtype=tl.float32)
        dg_acc = tl.zeros((CHUNK,), dtype=tl.float32)

        row_lane = tl.arange(0, QB)
        v_lane = tl.arange(0, BV_INNER)
        if HOIST_HU and NV_INNER == 2:
            v0_off = v_lane
            v1_off = BV_INNER + v_lane
            m_v0 = v0_off < V
            m_v1 = v1_off < V
            h0_t = tl.trans(
                tl.load(
                    chunk_state_ptr + owner * stride_cs_n + head * stride_cs_h + k_off[:, None] * stride_cs_k + v0_off[None, :],
                    mask=valid_k[:, None] & m_v0[None, :],
                    other=0.0,
                ).to(q_dtype)
            )
            u0_t = tl.trans(
                tl.load(
                    event_u_ptr + (chunk_start + c_off[:, None]) * stride_eu_n + head * stride_eu_h + v0_off[None, :],
                    mask=valid_c[:, None] & m_v0[None, :],
                    other=0.0,
                ).to(q_dtype)
            )
            h1_t = tl.trans(
                tl.load(
                    chunk_state_ptr + owner * stride_cs_n + head * stride_cs_h + k_off[:, None] * stride_cs_k + v1_off[None, :],
                    mask=valid_k[:, None] & m_v1[None, :],
                    other=0.0,
                ).to(q_dtype)
            )
            u1_t = tl.trans(
                tl.load(
                    event_u_ptr + (chunk_start + c_off[:, None]) * stride_eu_n + head * stride_eu_h + v1_off[None, :],
                    mask=valid_c[:, None] & m_v1[None, :],
                    other=0.0,
                ).to(q_dtype)
            )
        for row_base in range(edge_start, edge_end, QB):
            m = row_base + row_lane
            valid_row = m < edge_end
            m64 = m.to(tl.int64)
            edge_id = tl.load(task_edge_ids_ptr + m64, mask=valid_row, other=0).to(tl.int64)
            local_rank = tl.load(task_local_ptr + m64, mask=valid_row, other=0).to(tl.int32)
            q_id = edge_id // KR
            w = tl.load(read_weight_ptr + edge_id, mask=valid_row, other=0.0).to(tl.float32)

            q = tl.load(
                q_ptr + q_id[:, None] * stride_q_n + head * stride_q_h + k_off[None, :],
                mask=valid_row[:, None] & valid_k[None, :],
                other=0.0,
            )
            end_g = tl.load(
                event_g_ptr + (chunk_start + local_rank.to(tl.int64)) * stride_eg_n + head * stride_eg_h,
                mask=valid_row,
                other=0.0,
            ).to(tl.float32)
            decay_end = tl.exp2(end_g)

            tilde_dq_base = tl.zeros((QB, BK), dtype=tl.float32)
            tilde_dp = tl.zeros((QB, CHUNK), dtype=tl.float32)
            if HOIST_HU and NV_INNER == 2:
                dy0 = tl.load(
                    grad_output_ptr + q_id[:, None] * stride_do_n + head * stride_do_h + v0_off[None, :],
                    mask=valid_row[:, None] & m_v0[None, :],
                    other=0.0,
                ).to(q_dtype)
                tilde_dq_base = tl.dot(dy0, h0_t, acc=tilde_dq_base)
                tilde_dp = tl.dot(dy0, u0_t, acc=tilde_dp)
                dy1 = tl.load(
                    grad_output_ptr + q_id[:, None] * stride_do_n + head * stride_do_h + v1_off[None, :],
                    mask=valid_row[:, None] & m_v1[None, :],
                    other=0.0,
                ).to(q_dtype)
                tilde_dq_base = tl.dot(dy1, h1_t, acc=tilde_dq_base)
                tilde_dp = tl.dot(dy1, u1_t, acc=tilde_dp)
            else:
                for vt in tl.static_range(NV_INNER):
                    v_off = vt * BV_INNER + v_lane
                    valid_v = v_off < V
                    dy_v = tl.load(
                        grad_output_ptr + q_id[:, None] * stride_do_n + head * stride_do_h + v_off[None, :],
                        mask=valid_row[:, None] & valid_v[None, :],
                        other=0.0,
                    ).to(q_dtype)
                    h_v = tl.load(
                        chunk_state_ptr + owner * stride_cs_n + head * stride_cs_h + k_off[:, None] * stride_cs_k + v_off[None, :],
                        mask=valid_k[:, None] & valid_v[None, :],
                        other=0.0,
                    ).to(q_dtype)
                    u_v = tl.load(
                        event_u_ptr + (chunk_start + c_off[:, None]) * stride_eu_n + head * stride_eu_h + v_off[None, :],
                        mask=valid_c[:, None] & valid_v[None, :],
                        other=0.0,
                    ).to(q_dtype)
                    tilde_dq_base = tl.dot(dy_v, tl.trans(h_v), acc=tilde_dq_base)
                    tilde_dp = tl.dot(dy_v, tl.trans(u_v), acc=tilde_dp)

            tilde_dq_base = tilde_dq_base * decay_end[:, None]
            base_dot = tl.sum(q.to(tl.float32) * tilde_dq_base, axis=1)

            b_mat = tl.dot(q, k_w_t, out_dtype=tl.float32)
            causal = valid_row[:, None] & (c_off[None, :] <= local_rank[:, None]) & valid_c[None, :]
            diff = tl.where(causal, end_g[:, None] - g_w[None, :], -1.0e9)
            a_mat = tl.where(causal, tl.exp2(diff), 0.0)
            p_f32 = a_mat * b_mat
            tilde_x = p_f32 * tilde_dp
            local_dot = tl.sum(tilde_x, axis=1)

            db_mat = (a_mat * (w[:, None] * tilde_dp)).to(q_dtype)
            dq_local = tl.dot(db_mat, k_w_c, out_dtype=tl.float32)
            dk_acc = tl.dot(tl.trans(db_mat), q, acc=dk_acc)

            end_adj = w * (base_dot + local_dot)
            match_end = valid_row[:, None] & (local_rank[:, None] == c_off[None, :])
            dg_end_c = tl.sum(tl.where(match_end, end_adj[:, None], 0.0), axis=0)
            dg_write_c = tl.sum(w[:, None] * tilde_x, axis=0)
            dg_acc += dg_end_c - dg_write_c

            dq_edge = (w[:, None] * tilde_dq_base + dq_local) * scale
            dw_val = (base_dot + local_dot) * scale
            tl.store(
                dq_edge_ptr + edge_id[:, None] * stride_dqe_e + head * stride_dqe_h + k_off[None, :],
                dq_edge.to(dq_edge_ptr.dtype.element_ty),
                mask=valid_row[:, None] & valid_k[None, :],
            )
            tl.store(
                dw_edge_ptr + edge_id * stride_dwe_e + head * stride_dwe_h,
                dw_val,
                mask=valid_row,
            )

        dk_acc = dk_acc * scale
        dg_acc = dg_acc * (scale * 0.6931471805599453)
        dk_addr = (chunk_start + c_off[:, None]) * stride_dek_n + head * stride_dek_h + k_off[None, :]
        dg_addr = (chunk_start + c_off) * stride_deg_n + head * stride_deg_h
        if split_count == 1:
            tl.store(devent_k_ptr + dk_addr, dk_acc, mask=valid_c[:, None] & valid_k[None, :])
            tl.store(devent_g_ptr + dg_addr, dg_acc, mask=valid_c)
        else:
            tl.atomic_add(devent_k_ptr + dk_addr, dk_acc, mask=valid_c[:, None] & valid_k[None, :])
            tl.atomic_add(devent_g_ptr + dg_addr, dg_acc, mask=valid_c)

    @triton.jit
    def _tc_owner_vjp_dh_du_kernel(
        q_ptr,
        event_k_ptr,
        event_g_ptr,
        grad_output_ptr,
        read_weight_ptr,
        task_edge_ids_ptr,
        task_local_ptr,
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
        stride_q_n,
        stride_q_h,
        stride_ek_n,
        stride_ek_h,
        stride_eg_n,
        stride_eg_h,
        stride_do_n,
        stride_do_h,
        stride_deu_n,
        stride_deu_h,
        stride_dcs_n,
        stride_dcs_h,
        stride_dcs_k,
        K: tl.constexpr,
        V: tl.constexpr,
        KR: tl.constexpr,
        CHUNK: tl.constexpr,
        QB: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Split zero-spill VJP Pass 2: exact (dchunk, devent_u) without loading h_c/u_w or holding dk_acc."""
        task_id = tl.program_id(0).to(tl.int64)
        total_tasks = tl.load(total_tasks_ptr).to(tl.int64)
        if task_id >= total_tasks:
            return
        head = tl.program_id(1).to(tl.int64)
        v_tile = tl.program_id(2).to(tl.int64)

        owner = tl.load(work_owner_ptr + task_id).to(tl.int64)
        edge_start = tl.load(work_edge_start_ptr + task_id).to(tl.int32)
        edge_end = tl.load(work_edge_end_ptr + task_id).to(tl.int32)
        split_count = tl.load(work_split_count_ptr + task_id).to(tl.int32)
        chunk_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)
        chunk_len = tl.load(chunk_lengths_ptr + owner).to(tl.int32)

        k_off = tl.arange(0, BK)
        v_off = v_tile * BV + tl.arange(0, BV)
        c_off = tl.arange(0, CHUNK)
        valid_k = k_off < K
        valid_v = v_off < V
        valid_c = c_off < chunk_len

        k_w = tl.load(
            event_k_ptr + (chunk_start + c_off[:, None]) * stride_ek_n + head * stride_ek_h + k_off[None, :],
            mask=valid_c[:, None] & valid_k[None, :],
            other=0.0,
        )
        g_w = tl.load(
            event_g_ptr + (chunk_start + c_off) * stride_eg_n + head * stride_eg_h,
            mask=valid_c,
            other=0.0,
        ).to(tl.float32)
        q_dtype = q_ptr.dtype.element_ty
        k_w_t = tl.trans(k_w.to(q_dtype))

        dh_acc = tl.zeros((BK, BV), dtype=tl.float32)
        du_acc = tl.zeros((CHUNK, BV), dtype=tl.float32)

        row_lane = tl.arange(0, QB)
        for row_base in range(edge_start, edge_end, QB):
            m = row_base + row_lane
            valid_row = m < edge_end
            m64 = m.to(tl.int64)
            edge_id = tl.load(task_edge_ids_ptr + m64, mask=valid_row, other=0).to(tl.int64)
            local_rank = tl.load(task_local_ptr + m64, mask=valid_row, other=0).to(tl.int32)
            q_id = edge_id // KR
            w = tl.load(read_weight_ptr + edge_id, mask=valid_row, other=0.0).to(tl.float32)

            q = tl.load(
                q_ptr + q_id[:, None] * stride_q_n + head * stride_q_h + k_off[None, :],
                mask=valid_row[:, None] & valid_k[None, :],
                other=0.0,
            )
            dy_c = tl.load(
                grad_output_ptr + q_id[:, None] * stride_do_n + head * stride_do_h + v_off[None, :],
                mask=valid_row[:, None] & valid_v[None, :],
                other=0.0,
            ).to(q_dtype)
            end_g = tl.load(
                event_g_ptr + (chunk_start + local_rank.to(tl.int64)) * stride_eg_n + head * stride_eg_h,
                mask=valid_row,
                other=0.0,
            ).to(tl.float32)
            decay_end = tl.exp2(end_g)

            q_w0 = (q.to(tl.float32) * (w * decay_end)[:, None]).to(q_dtype)
            dh_acc = tl.dot(tl.trans(q_w0), dy_c, acc=dh_acc)

            b_mat = tl.dot(q, k_w_t, out_dtype=tl.float32)
            causal = valid_row[:, None] & (c_off[None, :] <= local_rank[:, None]) & valid_c[None, :]
            diff = tl.where(causal, end_g[:, None] - g_w[None, :], -1.0e9)
            a_mat = tl.where(causal, tl.exp2(diff), 0.0)
            p_w_bf16 = ((a_mat * b_mat) * w[:, None]).to(q_dtype)
            du_acc = tl.dot(tl.trans(p_w_bf16), dy_c, acc=du_acc)

        dh_acc = dh_acc * scale
        du_acc = du_acc * scale
        dh_addr = owner * stride_dcs_n + head * stride_dcs_h + k_off[:, None] * stride_dcs_k + v_off[None, :]
        du_addr = (chunk_start + c_off[:, None]) * stride_deu_n + head * stride_deu_h + v_off[None, :]
        if split_count == 1:
            tl.store(dchunk_ptr + dh_addr, dh_acc, mask=valid_k[:, None] & valid_v[None, :])
            tl.store(devent_u_ptr + du_addr, du_acc, mask=valid_c[:, None] & valid_v[None, :])
        else:
            tl.atomic_add(dchunk_ptr + dh_addr, dh_acc, mask=valid_k[:, None] & valid_v[None, :])
            tl.atomic_add(devent_u_ptr + du_addr, du_acc, mask=valid_c[:, None] & valid_v[None, :])

    @triton.jit
    def _tc_owner_readout_vjp_tape_kernel(
        q_ptr,
        event_k_ptr,
        event_u_ptr,
        event_g_ptr,
        chunk_state_ptr,
        grad_output_ptr,
        read_weight_ptr,
        task_edge_ids_ptr,
        task_local_ptr,
        chunk_offsets_ptr,
        chunk_lengths_ptr,
        work_owner_ptr,
        work_edge_start_ptr,
        work_edge_end_ptr,
        total_tasks_ptr,
        dq_edge_ptr,
        dw_edge_ptr,
        part_dk_ptr,
        part_du_ptr,
        part_dg_ptr,
        part_dh_ptr,
        scale,
        stride_q_n,
        stride_q_h,
        stride_ek_n,
        stride_ek_h,
        stride_eu_n,
        stride_eu_h,
        stride_eg_n,
        stride_eg_h,
        stride_cs_n,
        stride_cs_h,
        stride_cs_k,
        stride_do_n,
        stride_do_h,
        stride_dqe_e,
        stride_dqe_h,
        stride_dwe_e,
        stride_dwe_h,
        stride_pdk_t,
        stride_pdk_h,
        stride_pdk_c,
        stride_pdu_t,
        stride_pdu_h,
        stride_pdu_c,
        stride_pdg_t,
        stride_pdg_h,
        stride_pdh_t,
        stride_pdh_h,
        stride_pdh_k,
        K: tl.constexpr,
        V: tl.constexpr,
        KR: tl.constexpr,
        CHUNK: tl.constexpr,
        QB: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Deterministic PHBA-style tape VJP producer (zero floating-point atomics)."""
        task_id = tl.program_id(0).to(tl.int64)
        total_tasks = tl.load(total_tasks_ptr).to(tl.int64)
        if task_id >= total_tasks:
            return
        head = tl.program_id(1).to(tl.int64)

        owner = tl.load(work_owner_ptr + task_id).to(tl.int64)
        edge_start = tl.load(work_edge_start_ptr + task_id).to(tl.int32)
        edge_end = tl.load(work_edge_end_ptr + task_id).to(tl.int32)
        chunk_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)
        chunk_len = tl.load(chunk_lengths_ptr + owner).to(tl.int32)

        k_off = tl.arange(0, BK)
        v_off = tl.arange(0, BV)
        c_off = tl.arange(0, CHUNK)
        valid_k = k_off < K
        valid_v = v_off < V
        valid_c = c_off < chunk_len

        k_w = tl.load(
            event_k_ptr + (chunk_start + c_off[:, None]) * stride_ek_n + head * stride_ek_h + k_off[None, :],
            mask=valid_c[:, None] & valid_k[None, :],
            other=0.0,
        )
        u_w = tl.load(
            event_u_ptr + (chunk_start + c_off[:, None]) * stride_eu_n + head * stride_eu_h + v_off[None, :],
            mask=valid_c[:, None] & valid_v[None, :],
            other=0.0,
        )
        g_w = tl.load(
            event_g_ptr + (chunk_start + c_off) * stride_eg_n + head * stride_eg_h,
            mask=valid_c,
            other=0.0,
        ).to(tl.float32)
        h_c = tl.load(
            chunk_state_ptr + owner * stride_cs_n + head * stride_cs_h + k_off[:, None] * stride_cs_k + v_off[None, :],
            mask=valid_k[:, None] & valid_v[None, :],
            other=0.0,
        )
        q_dtype = q_ptr.dtype.element_ty
        h_c_t = tl.trans(h_c.to(q_dtype))
        k_w_c = k_w.to(q_dtype)
        k_w_t = tl.trans(k_w_c)
        u_w_t = tl.trans(u_w.to(q_dtype))

        dh_acc = tl.zeros((BK, BV), dtype=tl.float32)
        du_acc = tl.zeros((CHUNK, BV), dtype=tl.float32)
        dk_acc = tl.zeros((CHUNK, BK), dtype=tl.float32)
        dg_acc = tl.zeros((CHUNK,), dtype=tl.float32)

        row_lane = tl.arange(0, QB)
        for row_base in range(edge_start, edge_end, QB):
            m = row_base + row_lane
            valid_row = m < edge_end
            m64 = m.to(tl.int64)
            edge_id = tl.load(task_edge_ids_ptr + m64, mask=valid_row, other=0).to(tl.int64)
            local_rank = tl.load(task_local_ptr + m64, mask=valid_row, other=0).to(tl.int32)
            q_id = edge_id // KR
            w = tl.load(read_weight_ptr + edge_id, mask=valid_row, other=0.0).to(tl.float32)

            q = tl.load(
                q_ptr + q_id[:, None] * stride_q_n + head * stride_q_h + k_off[None, :],
                mask=valid_row[:, None] & valid_k[None, :],
                other=0.0,
            )
            dy = tl.load(
                grad_output_ptr + q_id[:, None] * stride_do_n + head * stride_do_h + v_off[None, :],
                mask=valid_row[:, None] & valid_v[None, :],
                other=0.0,
            )
            end_g = tl.load(
                event_g_ptr + (chunk_start + local_rank.to(tl.int64)) * stride_eg_n + head * stride_eg_h,
                mask=valid_row,
                other=0.0,
            ).to(tl.float32)
            decay_end = tl.exp2(end_g)
            dy_c = dy.to(q_dtype)

            tilde_dq_base = tl.dot(dy_c, h_c_t, out_dtype=tl.float32) * decay_end[:, None]
            q_w0 = (q.to(tl.float32) * (w * decay_end)[:, None]).to(q_dtype)
            dh_acc = tl.dot(tl.trans(q_w0), dy_c, acc=dh_acc)
            base_dot = tl.sum(q.to(tl.float32) * tilde_dq_base, axis=1)

            b_mat = tl.dot(q, k_w_t, out_dtype=tl.float32)
            causal = valid_row[:, None] & (c_off[None, :] <= local_rank[:, None]) & valid_c[None, :]
            diff = tl.where(causal, end_g[:, None] - g_w[None, :], -1.0e9)
            a_mat = tl.where(causal, tl.exp2(diff), 0.0)
            p_f32 = a_mat * b_mat
            p_w_bf16 = (p_f32 * w[:, None]).to(q_dtype)

            du_acc = tl.dot(tl.trans(p_w_bf16), dy_c, acc=du_acc)
            tilde_dp = tl.dot(dy_c, u_w_t, out_dtype=tl.float32)
            tilde_x = p_f32 * tilde_dp
            local_dot = tl.sum(tilde_x, axis=1)

            db_mat = (a_mat * (w[:, None] * tilde_dp)).to(q_dtype)
            dq_local = tl.dot(db_mat, k_w_c, out_dtype=tl.float32)
            dk_acc = tl.dot(tl.trans(db_mat), q, acc=dk_acc)

            end_adj = w * (base_dot + local_dot)
            match_end = valid_row[:, None] & (local_rank[:, None] == c_off[None, :])
            dg_end_c = tl.sum(tl.where(match_end, end_adj[:, None], 0.0), axis=0)
            dg_write_c = tl.sum(w[:, None] * tilde_x, axis=0)
            dg_acc += dg_end_c - dg_write_c

            dq_edge = (w[:, None] * tilde_dq_base + dq_local) * scale
            dw_val = (base_dot + local_dot) * scale
            tl.store(
                dq_edge_ptr + edge_id[:, None] * stride_dqe_e + head * stride_dqe_h + k_off[None, :],
                dq_edge.to(dq_edge_ptr.dtype.element_ty),
                mask=valid_row[:, None] & valid_k[None, :],
            )
            tl.store(
                dw_edge_ptr + edge_id * stride_dwe_e + head * stride_dwe_h,
                dw_val,
                mask=valid_row,
            )

        tl.store(
            part_dh_ptr + task_id * stride_pdh_t + head * stride_pdh_h + k_off[:, None] * stride_pdh_k + v_off[None, :],
            dh_acc * scale,
            mask=valid_k[:, None] & valid_v[None, :],
        )
        tl.store(
            part_du_ptr + task_id * stride_pdu_t + head * stride_pdu_h + c_off[:, None] * stride_pdu_c + v_off[None, :],
            du_acc * scale,
            mask=valid_c[:, None] & valid_v[None, :],
        )
        tl.store(
            part_dk_ptr + task_id * stride_pdk_t + head * stride_pdk_h + c_off[:, None] * stride_pdk_c + k_off[None, :],
            dk_acc * scale,
            mask=valid_c[:, None] & valid_k[None, :],
        )
        tl.store(
            part_dg_ptr + task_id * stride_pdg_t + head * stride_pdg_h + c_off,
            dg_acc * (scale * 0.6931471805599453),
            mask=valid_c,
        )

    @triton.jit
    def _fused_sum_topk_out_kernel(
        edge_out_ptr,
        read_idx_ptr,
        out_ptr,
        total_tokens,
        H: tl.constexpr,
        V: tl.constexpr,
        KR: tl.constexpr,
        BV: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_ADAPTIVE_MASK: tl.constexpr,
    ):
        """Fused Top-K edge_out FP32 sum + cast directly to output dtype (zero FP32 temp)."""
        pid = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        n_off = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        v_off = tl.arange(0, BV)
        valid_n = n_off < total_tokens
        mask = valid_n[:, None] & (v_off[None, :] < V)
        acc = tl.zeros((BLOCK_N, BV), dtype=tl.float32)
        for r in tl.static_range(KR):
            if HAS_ADAPTIVE_MASK:
                e_r = tl.load(read_idx_ptr + n_off * KR + r, mask=valid_n, other=-1)
                m_r = mask & (e_r[:, None] >= 0)
            else:
                m_r = mask
            acc += tl.load(
                edge_out_ptr + ((n_off[:, None] * KR + r) * H + head) * V + v_off[None, :],
                mask=m_r,
                other=0.0,
            ).to(tl.float32)
        tl.store(
            out_ptr + (n_off[:, None] * H + head) * V + v_off[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _fused_reduce_dq_dw_topk_kernel(
        dq_edge_ptr,
        dw_edge_ptr,
        read_idx_ptr,
        dq_out_ptr,
        dw_out_ptr,
        H: tl.constexpr,
        K: tl.constexpr,
        KR: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        HAS_ADAPTIVE_MASK: tl.constexpr,
    ):
        """Fused Top-K single-V-tile reduction of dq_edge -> dq and dw_edge -> dread_weight."""
        n = tl.program_id(0).to(tl.int64)
        h_off = tl.arange(0, BH)
        k_off = tl.arange(0, BK)
        vh = h_off < H
        vk = k_off < K
        hk_mask = vh[:, None] & vk[None, :]
        dq_acc = tl.zeros((BH, BK), dtype=tl.float32)
        for r in tl.static_range(KR):
            if HAS_ADAPTIVE_MASK:
                e_r = tl.load(read_idx_ptr + n * KR + r)
                if e_r >= 0:
                    er_hk = ((n * KR + r) * H + h_off[:, None]) * K + k_off[None, :]
                    dq_acc += tl.load(dq_edge_ptr + er_hk, mask=hk_mask, other=0.0).to(tl.float32)
                    dw_r = tl.load(dw_edge_ptr + (n * KR + r) * H + h_off, mask=vh, other=0.0).to(tl.float32)
                    s_r = tl.sum(tl.where(vh, dw_r, 0.0), axis=0)
                    tl.store(dw_out_ptr + n * KR + r, s_r.to(dw_out_ptr.dtype.element_ty))
                else:
                    tl.store(dw_out_ptr + n * KR + r, 0.0)
            else:
                er_hk = ((n * KR + r) * H + h_off[:, None]) * K + k_off[None, :]
                dq_acc += tl.load(dq_edge_ptr + er_hk, mask=hk_mask, other=0.0).to(tl.float32)
                dw_r = tl.load(dw_edge_ptr + (n * KR + r) * H + h_off, mask=vh, other=0.0).to(tl.float32)
                s_r = tl.sum(tl.where(vh, dw_r, 0.0), axis=0)
                tl.store(dw_out_ptr + n * KR + r, s_r.to(dw_out_ptr.dtype.element_ty))
        tl.store(
            dq_out_ptr + (n * H + h_off[:, None]) * K + k_off[None, :],
            dq_acc.to(dq_out_ptr.dtype.element_ty),
            mask=hk_mask,
        )

    @triton.jit
    def _fused_reduce_dq_dw_topk_nv_kernel(
        dq_edge_ptr,
        dw_edge_ptr,
        read_idx_ptr,
        dq_out_ptr,
        dw_out_ptr,
        H: tl.constexpr,
        K: tl.constexpr,
        KR: tl.constexpr,
        NV: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        HAS_ADAPTIVE_MASK: tl.constexpr,
    ):
        """Fused Top-K multi-V-tile reduction of dq_edge -> dq and dw_edge -> dread_weight."""
        n = tl.program_id(0).to(tl.int64)
        h_off = tl.arange(0, BH)
        k_off = tl.arange(0, BK)
        vh = h_off < H
        vk = k_off < K
        hk_mask = vh[:, None] & vk[None, :]
        dq_acc = tl.zeros((BH, BK), dtype=tl.float32)
        for r in tl.static_range(KR):
            if HAS_ADAPTIVE_MASK:
                e_r = tl.load(read_idx_ptr + n * KR + r)
                if e_r >= 0:
                    dw_r_acc = tl.zeros((BH,), dtype=tl.float32)
                    for vt in tl.static_range(NV):
                        er_hk = (((n * KR + r) * H + h_off[:, None]) * NV + vt) * K + k_off[None, :]
                        dq_acc += tl.load(dq_edge_ptr + er_hk, mask=hk_mask, other=0.0).to(tl.float32)
                        dw_r_acc += tl.load(dw_edge_ptr + ((n * KR + r) * H + h_off) * NV + vt, mask=vh, other=0.0).to(tl.float32)
                    s_r = tl.sum(tl.where(vh, dw_r_acc, 0.0), axis=0)
                    tl.store(dw_out_ptr + n * KR + r, s_r.to(dw_out_ptr.dtype.element_ty))
                else:
                    tl.store(dw_out_ptr + n * KR + r, 0.0)
            else:
                dw_r_acc = tl.zeros((BH,), dtype=tl.float32)
                for vt in tl.static_range(NV):
                    er_hk = (((n * KR + r) * H + h_off[:, None]) * NV + vt) * K + k_off[None, :]
                    dq_acc += tl.load(dq_edge_ptr + er_hk, mask=hk_mask, other=0.0).to(tl.float32)
                    dw_r_acc += tl.load(dw_edge_ptr + ((n * KR + r) * H + h_off) * NV + vt, mask=vh, other=0.0).to(tl.float32)
                s_r = tl.sum(tl.where(vh, dw_r_acc, 0.0), axis=0)
                tl.store(dw_out_ptr + n * KR + r, s_r.to(dw_out_ptr.dtype.element_ty))
        tl.store(
            dq_out_ptr + (n * H + h_off[:, None]) * K + k_off[None, :],
            dq_acc.to(dq_out_ptr.dtype.element_ty),
            mask=hk_mask,
        )

    @triton.jit
    def _tc_owner_tape_reduce_kernel(
        task_offsets_ptr,
        chunk_offsets_ptr,
        chunk_lengths_ptr,
        part_dk_ptr,
        part_du_ptr,
        part_dg_ptr,
        part_dh_ptr,
        devent_k_ptr,
        devent_u_ptr,
        devent_g_ptr,
        dchunk_ptr,
        stride_pdk_t,
        stride_pdk_h,
        stride_pdk_c,
        stride_pdu_t,
        stride_pdu_h,
        stride_pdu_c,
        stride_pdg_t,
        stride_pdg_h,
        stride_pdh_t,
        stride_pdh_h,
        stride_pdh_k,
        stride_dek_n,
        stride_dek_h,
        stride_deu_n,
        stride_deu_h,
        stride_deg_n,
        stride_deg_h,
        stride_dcs_n,
        stride_dcs_h,
        stride_dcs_k,
        K: tl.constexpr,
        V: tl.constexpr,
        CHUNK: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Deterministic owner-level merge of bounded tape partials."""
        owner = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        t_start = tl.load(task_offsets_ptr + owner).to(tl.int32)
        t_end = tl.load(task_offsets_ptr + owner + 1).to(tl.int32)
        if t_start >= t_end:
            return
        chunk_start = tl.load(chunk_offsets_ptr + owner).to(tl.int64)
        chunk_len = tl.load(chunk_lengths_ptr + owner).to(tl.int32)

        k_off = tl.arange(0, BK)
        v_off = tl.arange(0, BV)
        c_off = tl.arange(0, CHUNK)
        valid_k = k_off < K
        valid_v = v_off < V
        valid_c = c_off < chunk_len

        dh_sum = tl.zeros((BK, BV), dtype=tl.float32)
        du_sum = tl.zeros((CHUNK, BV), dtype=tl.float32)
        dk_sum = tl.zeros((CHUNK, BK), dtype=tl.float32)
        dg_sum = tl.zeros((CHUNK,), dtype=tl.float32)

        for t in range(t_start, t_end):
            t64 = tl.cast(t, tl.int64)
            dh_sum += tl.load(
                part_dh_ptr + t64 * stride_pdh_t + head * stride_pdh_h + k_off[:, None] * stride_pdh_k + v_off[None, :],
                mask=valid_k[:, None] & valid_v[None, :],
                other=0.0,
            )
            du_sum += tl.load(
                part_du_ptr + t64 * stride_pdu_t + head * stride_pdu_h + c_off[:, None] * stride_pdu_c + v_off[None, :],
                mask=valid_c[:, None] & valid_v[None, :],
                other=0.0,
            )
            dk_sum += tl.load(
                part_dk_ptr + t64 * stride_pdk_t + head * stride_pdk_h + c_off[:, None] * stride_pdk_c + k_off[None, :],
                mask=valid_c[:, None] & valid_k[None, :],
                other=0.0,
            )
            dg_sum += tl.load(
                part_dg_ptr + t64 * stride_pdg_t + head * stride_pdg_h + c_off,
                mask=valid_c,
                other=0.0,
            )

        tl.store(
            dchunk_ptr + owner * stride_dcs_n + head * stride_dcs_h + k_off[:, None] * stride_dcs_k + v_off[None, :],
            dh_sum,
            mask=valid_k[:, None] & valid_v[None, :],
        )
        tl.store(
            devent_u_ptr + (chunk_start + c_off[:, None]) * stride_deu_n + head * stride_deu_h + v_off[None, :],
            du_sum,
            mask=valid_c[:, None] & valid_v[None, :],
        )
        tl.store(
            devent_k_ptr + (chunk_start + c_off[:, None]) * stride_dek_n + head * stride_dek_h + k_off[None, :],
            dk_sum,
            mask=valid_c[:, None] & valid_k[None, :],
        )
        tl.store(
            devent_g_ptr + (chunk_start + c_off) * stride_deg_n + head * stride_deg_h,
            dg_sum,
            mask=valid_c,
        )

    @triton.jit
    def _tc_initial_readout_vjp_kernel(
        q_ptr,
        initial_state_ptr,
        grad_output_ptr,
        read_weight_ptr,
        task_edge_ids_ptr,
        work_stream_ptr,
        work_edge_start_ptr,
        work_edge_end_ptr,
        work_split_count_ptr,
        total_tasks_ptr,
        dq_edge_ptr,
        dw_edge_ptr,
        dinitial_ptr,
        scale,
        stride_q_n,
        stride_q_h,
        stride_init_s,
        stride_init_h,
        stride_init_k,
        stride_do_n,
        stride_do_h,
        stride_dqe_e,
        stride_dqe_h,
        stride_dqe_vt,
        stride_dwe_e,
        stride_dwe_h,
        stride_di_s,
        stride_di_h,
        stride_di_k,
        K: tl.constexpr,
        V: tl.constexpr,
        KR: tl.constexpr,
        QB: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Grouped (batch, expert) Tensor Core VJP for rank==-1 sentinel edges."""
        task_id = tl.program_id(0).to(tl.int64)
        total_tasks = tl.load(total_tasks_ptr).to(tl.int64)
        if task_id >= total_tasks:
            return
        head = tl.program_id(1).to(tl.int64)
        v_tile = tl.program_id(2).to(tl.int64)

        stream = tl.load(work_stream_ptr + task_id).to(tl.int64)
        edge_start = tl.load(work_edge_start_ptr + task_id).to(tl.int32)
        edge_end = tl.load(work_edge_end_ptr + task_id).to(tl.int32)
        split_count = tl.load(work_split_count_ptr + task_id).to(tl.int32)

        k_off = tl.arange(0, BK)
        v_off = v_tile * BV + tl.arange(0, BV)
        valid_k = k_off < K
        valid_v = v_off < V
        h_init = tl.load(
            initial_state_ptr + stream * stride_init_s + head * stride_init_h + k_off[:, None] * stride_init_k + v_off[None, :],
            mask=valid_k[:, None] & valid_v[None, :],
            other=0.0,
        )
        di_acc = tl.zeros((BK, BV), dtype=tl.float32)
        row_lane = tl.arange(0, QB)
        for row_base in range(edge_start, edge_end, QB):
            m = row_base + row_lane
            valid_row = m < edge_end
            m64 = m.to(tl.int64)
            edge_id = tl.load(task_edge_ids_ptr + m64, mask=valid_row, other=0).to(tl.int64)
            q_id = edge_id // KR
            w = tl.load(read_weight_ptr + edge_id, mask=valid_row, other=0.0).to(tl.float32)
            q = tl.load(
                q_ptr + q_id[:, None] * stride_q_n + head * stride_q_h + k_off[None, :],
                mask=valid_row[:, None] & valid_k[None, :],
                other=0.0,
            )
            dy = tl.load(
                grad_output_ptr + q_id[:, None] * stride_do_n + head * stride_do_h + v_off[None, :],
                mask=valid_row[:, None] & valid_v[None, :],
                other=0.0,
            )
            d_w = (dy.to(tl.float32) * w[:, None]).to(q.dtype)
            tilde_dq = tl.dot(dy.to(q.dtype), tl.trans(h_init.to(q.dtype)), out_dtype=tl.float32)
            di_acc = tl.dot(tl.trans(q), d_w, acc=di_acc)
            base_dot = tl.sum(q.to(tl.float32) * tilde_dq, axis=1)
            tl.store(
                dq_edge_ptr + edge_id[:, None] * stride_dqe_e + head * stride_dqe_h + v_tile * stride_dqe_vt + k_off[None, :],
                (w[:, None] * tilde_dq * scale).to(dq_edge_ptr.dtype.element_ty),
                mask=valid_row[:, None] & valid_k[None, :],
            )
            tl.store(
                dw_edge_ptr + edge_id * stride_dwe_e + head * stride_dwe_h + v_tile,
                base_dot * scale,
                mask=valid_row,
            )
        di_addr = stream * stride_di_s + head * stride_di_h + k_off[:, None] * stride_di_k + v_off[None, :]
        if split_count == 1:
            tl.store(dinitial_ptr + di_addr, di_acc * scale, mask=valid_k[:, None] & valid_v[None, :])
        else:
            tl.atomic_add(dinitial_ptr + di_addr, di_acc * scale, mask=valid_k[:, None] & valid_v[None, :])


def build_compact_owner_queue(
    owner_offsets: torch.Tensor,
    num_owners: int,
    max_edges: int,
    *,
    offset_base: int = 1,
    rows_per_task: int = 256,
) -> CompactOwnerQueue:
    """Build a PHBA-style compact tile task queue on GPU with zero host syncs."""
    device = owner_offsets.device
    if num_owners == 0 or max_edges == 0:
        empty = torch.empty(0, device=device, dtype=torch.int32)
        zero = torch.zeros(1, device=device, dtype=torch.int32)
        return CompactOwnerQueue(empty, empty, empty, empty, empty, zero, zero[0], 0, rows_per_task)
    max_tasks_bound = min(max_edges, max_edges // rows_per_task + num_owners)
    work_owner = torch.empty(max_tasks_bound, device=device, dtype=torch.int32)
    work_edge_start = torch.empty(max_tasks_bound, device=device, dtype=torch.int32)
    work_edge_end = torch.empty(max_tasks_bound, device=device, dtype=torch.int32)
    work_split_count = torch.empty(max_tasks_bound, device=device, dtype=torch.int32)
    work_split_id = torch.empty(max_tasks_bound, device=device, dtype=torch.int32)
    if owner_offsets.is_cuda and triton is not None and num_owners <= 2048:
        task_offsets = torch.empty(num_owners + 1, device=device, dtype=torch.int32)
        bo = max(16, triton.next_power_of_2(num_owners))
        _fused_owner_queue_kernel[(1,)](
            owner_offsets,
            task_offsets,
            work_owner,
            work_edge_start,
            work_edge_end,
            work_split_count,
            work_split_id,
            num_owners,
            OFFSET_BASE=offset_base,
            ROWS_PER_TASK=rows_per_task,
            BO=bo,
            num_warps=4,
        )
        total_tasks_dev = task_offsets[-1]
    else:
        owner_counts = (
            owner_offsets[offset_base + 1 : offset_base + num_owners + 1]
            - owner_offsets[offset_base : offset_base + num_owners]
        )
        owner_num_tasks = torch.div(
            owner_counts + (rows_per_task - 1), rows_per_task, rounding_mode="floor"
        ).to(torch.int32)
        task_offsets = F.pad(owner_num_tasks.cumsum(dim=0, dtype=torch.int32), (1, 0))
        total_tasks_dev = task_offsets[-1]
        _scatter_owner_tasks_kernel[(num_owners,)](
            owner_offsets,
            task_offsets,
            work_owner,
            work_edge_start,
            work_edge_end,
            work_split_count,
            work_split_id,
            num_owners,
            OFFSET_BASE=offset_base,
            ROWS_PER_TASK=rows_per_task,
            BT=32,
            num_warps=2,
        )
    return CompactOwnerQueue(
        work_owner=work_owner,
        work_edge_start=work_edge_start,
        work_edge_end=work_edge_end,
        work_split_count=work_split_count,
        work_split_id=work_split_id,
        task_offsets=task_offsets,
        total_tasks_dev=total_tasks_dev,
        max_tasks_bound=max_tasks_bound,
        rows_per_task=rows_per_task,
    )


def build_fast_write_rank_table(
    write_idx: torch.Tensor,
    num_experts: int,
    valid_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact [B, E, T] cumulative write rank table and stream offsets on GPU."""
    batch, length = write_idx.shape
    device = write_idx.device
    write_idx_c = write_idx.contiguous()
    rank_table = torch.empty((batch, num_experts, length), device=device, dtype=torch.int32)
    stream_counts = torch.empty((batch * num_experts,), device=device, dtype=torch.int32)
    has_valid = valid_tokens is not None
    valid_arg = valid_tokens.to(device=device, dtype=torch.int32).contiguous() if has_valid else stream_counts
    bt = 256 if length >= 256 else max(16, triton.next_power_of_2(length))
    _write_rank_table_kernel[(batch, num_experts)](
        write_idx_c,
        valid_arg,
        rank_table,
        stream_counts,
        length,
        num_experts,
        HAS_VALID=has_valid,
        BT=bt,
        num_warps=4,
    )
    num_streams = batch * num_experts
    if stream_counts.is_cuda and triton is not None and num_streams <= 1024:
        stream_offsets = torch.empty(num_streams + 1, device=device, dtype=torch.int32)
        _stream_prefix_kernel[(1,)](
            stream_counts,
            stream_offsets,
            num_streams,
            NS_PAD=max(16, triton.next_power_of_2(num_streams)),
            num_warps=4,
        )
    else:
        stream_offsets = F.pad(stream_counts.cumsum(dim=0, dtype=torch.int32), (1, 0))
    return rank_table, stream_counts, stream_offsets


def build_fast_write_permutation(
    write_idx: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build zero-sort exact time-ordered write permutation and rank table on GPU."""
    batch, length = write_idx.shape
    device = write_idx.device
    total_tokens = batch * length
    rank_table, stream_counts, stream_offsets = build_fast_write_rank_table(write_idx, num_experts)
    sorted_token_ids = torch.empty(total_tokens, device=device, dtype=torch.int32)
    inverse_write_pos = torch.empty(total_tokens, device=device, dtype=torch.int32)
    _scatter_write_perm_kernel[(triton.cdiv(total_tokens, 256),)](
        write_idx.reshape(-1).contiguous(),
        rank_table.reshape(-1),
        stream_offsets,
        sorted_token_ids,
        inverse_write_pos,
        total_tokens,
        length,
        num_experts,
        BLOCK=256,
        num_warps=4,
    )
    return sorted_token_ids, inverse_write_pos, stream_counts, stream_offsets, rank_table


def fast_sorted_bucket_counts(sorted_buckets: torch.Tensor, num_buckets: int) -> torch.Tensor:
    """Zero-atomic, zero-sync bin counts for a sorted non-negative bucket tensor."""
    device = sorted_buckets.device
    total = int(sorted_buckets.numel())
    if total == 0:
        return torch.zeros(num_buckets, device=device, dtype=torch.int32)
    if sorted_buckets.is_cuda and triton is not None:
        starts = torch.zeros(num_buckets, device=device, dtype=torch.int32)
        ends = torch.zeros(num_buckets, device=device, dtype=torch.int32)
        _sorted_bucket_ends_kernel[(triton.cdiv(total, 256),)](
            sorted_buckets.contiguous(), starts, ends, total, BLOCK=256, num_warps=4
        )
        return ends - starts
    return torch.bincount(sorted_buckets.long(), minlength=num_buckets).to(torch.int32)


def fast_sorted_keys_to_offsets(
    sorted_keys: torch.Tensor,
    num_streams: int,
    num_chunks: int,
    edge_bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync direct binary-search of sorted read edge keys into (init_offsets, owner_offsets)."""
    device = sorted_keys.device
    total_edges = int(sorted_keys.numel())
    total_buckets = num_streams + num_chunks
    if total_edges == 0:
        return (
            torch.zeros(num_streams + 1, device=device, dtype=torch.int32),
            torch.zeros(num_chunks + 2, device=device, dtype=torch.int32),
        )
    if sorted_keys.is_cuda and triton is not None:
        init_offsets = torch.empty(num_streams + 1, device=device, dtype=torch.int32)
        owner_offsets = torch.empty(num_chunks + 2, device=device, dtype=torch.int32)
        max_steps = max(1, (total_edges + 1).bit_length() + 1)
        block = 128
        _sorted_keys_to_offsets_kernel[(triton.cdiv(total_buckets + 1, block),)](
            sorted_keys.contiguous(),
            init_offsets,
            owner_offsets,
            total_edges,
            num_streams,
            num_chunks,
            SHIFT=edge_bits,
            BLOCK=block,
            MAX_STEPS=max_steps,
            num_warps=4,
        )
        return init_offsets, owner_offsets
    buckets = torch.bitwise_right_shift(sorted_keys, edge_bits)
    bucket_counts = fast_sorted_bucket_counts(buckets, total_buckets)
    all_offsets = F.pad(bucket_counts.cumsum(dim=0, dtype=torch.int32), (1, 0))
    init_offsets = all_offsets[: num_streams + 1].contiguous()
    owner_offsets = torch.cat((all_offsets[:1], all_offsets[num_streams:])).contiguous()
    return init_offsets, owner_offsets


def fast_accum_expert_counts(write_idx: torch.Tensor, pending_counts: torch.Tensor) -> None:
    """Zero-atomic, zero-sync accumulation of write_idx expert counts into FP32 pending_counts."""
    num_experts = int(pending_counts.numel())
    total = int(write_idx.numel())
    if total == 0:
        return
    if write_idx.is_cuda and triton is not None:
        _accum_expert_counts_kernel[(num_experts,)](
            write_idx.reshape(-1).contiguous(),
            pending_counts,
            total,
            BT=256,
            num_warps=4,
        )
    else:
        counts = torch.bincount(write_idx.reshape(-1).long(), minlength=num_experts).float()
        pending_counts.add_(counts)


def prepare_chunk_indices_zero_sync(
    stream_offsets: torch.Tensor,
    total_tokens: int,
    chunk_size: int = 64,
    *,
    return_chunk_spans: bool = False,
):
    """Build FLA varlen chunk_indices + padded cu_seqlens with ZERO GPU-to-CPU sync.

    Trailing padding slots up to the exact static bound ``nt_max = total_tokens // chunk_size + num_streams``
    point to an appended dummy empty stream ``num_streams`` where ``bos == eos == total_tokens`` (``T == 0``),
    so every FLA varlen kernel skips them cleanly with zero memory accesses and zero static-buffer aliasing.
    """
    device = stream_offsets.device
    num_streams = int(stream_offsets.numel()) - 1
    nt_max = (total_tokens // chunk_size) + num_streams
    if stream_offsets.is_cuda and triton is not None and num_streams <= 1024:
        ns_pad = max(16, triton.next_power_of_2(num_streams))
        chunk_counts = torch.empty(num_streams, device=device, dtype=torch.int32)
        chunk_prefix = torch.empty(num_streams + 1, device=device, dtype=torch.int32)
        cu_seqlens_real = torch.empty(num_streams + 1, device=device, dtype=torch.long)
        cu_seqlens_pad = torch.empty(num_streams + 2, device=device, dtype=torch.long)
        chunk_indices = torch.empty((nt_max, 2), device=device, dtype=torch.long)
        chunk_offsets = torch.empty(nt_max + 1, device=device, dtype=torch.int32)
        chunk_lengths = torch.empty(nt_max, device=device, dtype=torch.int32)
        _chunk_prefix_and_cu_kernel[(1,)](
            stream_offsets.contiguous(),
            chunk_counts,
            chunk_prefix,
            cu_seqlens_real,
            cu_seqlens_pad,
            chunk_offsets,
            num_streams,
            total_tokens,
            nt_max,
            CHUNK=chunk_size,
            NS_PAD=ns_pad,
            num_warps=4,
        )
        if nt_max > 0:
            _fill_chunk_metadata_kernel[(num_streams + 1,)](
                stream_offsets.contiguous(),
                chunk_prefix,
                chunk_indices,
                chunk_offsets,
                chunk_lengths,
                num_streams,
                total_tokens,
                nt_max,
                CHUNK=chunk_size,
                BT=64,
                num_warps=2,
            )
        if return_chunk_spans:
            return chunk_counts, chunk_prefix, cu_seqlens_real, cu_seqlens_pad, chunk_indices, chunk_offsets, chunk_lengths, nt_max
        return chunk_counts, chunk_prefix, cu_seqlens_real, cu_seqlens_pad, chunk_indices, nt_max

    lens = stream_offsets[1:] - stream_offsets[:-1]
    chunk_counts = torch.div(lens + (chunk_size - 1), chunk_size, rounding_mode="floor").to(torch.int32)
    chunk_prefix = F.pad(chunk_counts.cumsum(dim=0, dtype=torch.int32), (1, 0))
    cu_seqlens_real = stream_offsets.to(torch.long)
    cu_seqlens_pad = F.pad(cu_seqlens_real, (0, 1), value=total_tokens)
    if nt_max > 0:
        slots = torch.arange(nt_max, device=device, dtype=torch.int32)
        real_chunks = chunk_prefix[-1]
        i_n = torch.searchsorted(chunk_prefix, slots, right=True) - 1
        valid = slots < real_chunks
        i_n_clamped = i_n.clamp(0, max(0, num_streams - 1)).to(torch.long)
        i_t = slots - chunk_prefix.index_select(0, i_n_clamped)
        i_n_safe = torch.where(valid, i_n.to(torch.long), torch.full_like(i_n, num_streams, dtype=torch.long))
        i_t_safe = torch.where(valid, i_t.to(torch.long), torch.zeros_like(i_t, dtype=torch.long))
        chunk_indices = torch.stack((i_n_safe, i_t_safe), dim=1).contiguous()
        cu_pad_i32 = cu_seqlens_pad.to(torch.int32)
        c_start = cu_pad_i32.index_select(0, i_n_safe) + i_t_safe.to(torch.int32) * chunk_size
        c_end = torch.minimum(c_start + chunk_size, cu_pad_i32.index_select(0, i_n_safe + 1))
        chunk_lengths = (c_end - c_start).to(torch.int32).contiguous()
        chunk_offsets = torch.cat(
            (c_start.to(torch.int32), torch.full((1,), total_tokens, device=device, dtype=torch.int32))
        ).contiguous()
    else:
        chunk_indices = torch.empty((0, 2), device=device, dtype=torch.long)
        chunk_lengths = torch.empty(0, device=device, dtype=torch.int32)
        chunk_offsets = torch.zeros(1, device=device, dtype=torch.int32)
    if return_chunk_spans:
        return chunk_counts, chunk_prefix, cu_seqlens_real, cu_seqlens_pad, chunk_indices, chunk_offsets, chunk_lengths, nt_max
    return chunk_counts, chunk_prefix, cu_seqlens_real, cu_seqlens_pad, chunk_indices, nt_max


def build_read_plan_zero_sort(
    read_idx: torch.Tensor,
    rank_table: torch.Tensor,
    chunk_prefix: torch.Tensor,
    num_experts: int,
    chunk_size: int,
    num_streams: int,
    num_chunks: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build owner-grouped read edge schedule bit-exact to torch.sort without sorting."""
    batch, length, topk = read_idx.shape
    device = read_idx.device
    total_edges = batch * length * topk
    total_buckets = num_streams + num_chunks
    block_e = 64
    num_tiles = triton.cdiv(total_edges, block_e) if total_edges > 0 else 0

    if (
        read_idx.is_cuda
        and triton is not None
        and total_edges > 0
        and 0 < total_buckets <= 1024
        and num_tiles <= 1024
    ):
        edge_bucket = torch.empty(total_edges, device=device, dtype=torch.int32)
        edge_local = torch.empty(total_edges, device=device, dtype=torch.int32)
        edge_intra_rank = torch.empty(total_edges, device=device, dtype=torch.int32)
        tile_hist = torch.zeros((num_tiles, total_buckets), device=device, dtype=torch.int32)
        _read_plan_tile_hist_kernel[(num_tiles,)](
            read_idx.reshape(-1).contiguous(),
            rank_table.reshape(-1),
            chunk_prefix,
            edge_bucket,
            edge_local,
            edge_intra_rank,
            tile_hist,
            total_edges,
            length,
            num_experts,
            num_streams,
            total_buckets,
            KR=topk,
            CHUNK=chunk_size,
            BLOCK_E=block_e,
            num_warps=4,
        )
        bucket_totals = torch.empty(total_buckets, device=device, dtype=torch.int32)
        nt_pad = max(16, triton.next_power_of_2(num_tiles))
        _read_plan_col_prefix_kernel[(total_buckets,)](
            tile_hist,
            bucket_totals,
            num_tiles,
            total_buckets,
            NT_PAD=nt_pad,
            num_warps=4,
        )
        bucket_base = torch.empty(total_buckets, device=device, dtype=torch.int32)
        init_offsets = torch.empty(num_streams + 1, device=device, dtype=torch.int32)
        owner_offsets = torch.empty(num_chunks + 2, device=device, dtype=torch.int32)
        bb_pad = max(16, triton.next_power_of_2(total_buckets))
        _read_plan_bucket_prefix_kernel[(1,)](
            bucket_totals,
            bucket_base,
            init_offsets,
            owner_offsets,
            num_streams,
            total_buckets,
            BB_PAD=bb_pad,
            num_warps=4,
        )
        task_edge_ids = torch.empty(total_edges, device=device, dtype=torch.int32)
        task_owner_local = torch.empty(total_edges, device=device, dtype=torch.int32)
        _read_plan_tile_scatter_kernel[(num_tiles,)](
            edge_bucket,
            edge_local,
            edge_intra_rank,
            tile_hist,
            bucket_base,
            task_edge_ids,
            task_owner_local,
            total_edges,
            total_buckets,
            BLOCK_E=block_e,
            num_warps=4,
        )
        return task_edge_ids, task_owner_local, init_offsets, owner_offsets

    edge_bits = max(1, (total_edges - 1).bit_length())
    use_i32_key = ((total_buckets + 1) << edge_bits) < (2**31 - 1)
    key_dtype = torch.int32 if use_i32_key else torch.int64
    edge_key = torch.empty(total_edges, device=device, dtype=key_dtype)
    edge_local = torch.empty(total_edges, device=device, dtype=torch.int32)
    _build_read_edge_keys_kernel[(triton.cdiv(total_edges, 256),)](
        read_idx.reshape(-1).contiguous(),
        rank_table.reshape(-1),
        chunk_prefix,
        edge_key,
        edge_local,
        total_edges,
        length,
        num_experts,
        num_streams,
        total_buckets,
        KR=topk,
        CHUNK=chunk_size,
        SHIFT=edge_bits,
        BLOCK=256,
        num_warps=4,
    )
    sorted_keys, _ = torch.sort(edge_key)
    init_offsets, owner_offsets = fast_sorted_keys_to_offsets(
        sorted_keys, num_streams, num_chunks, edge_bits
    )
    task_edge_ids = torch.empty(total_edges, device=device, dtype=torch.int32)
    task_owner_local = torch.empty(total_edges, device=device, dtype=torch.int32)
    _unpack_sorted_read_edges_kernel[(triton.cdiv(total_edges, 256),)](
        sorted_keys,
        edge_local,
        task_edge_ids,
        task_owner_local,
        total_edges,
        MASK=(1 << edge_bits) - 1,
        BLOCK=256,
        num_warps=4,
    )
    return task_edge_ids, task_owner_local, init_offsets, owner_offsets


def build_fast_write_read_plans(
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    num_experts: int,
    chunk_size: int = 64,
    has_initial_state: bool = False,
) -> FastWriteReadPlans:
    """Build zero-sort WritePlan + grouped ReadPlan on GPU for dense [B, T] batches."""
    batch, length = write_idx.shape
    topk = read_idx.shape[-1]
    device = write_idx.device
    num_streams = batch * num_experts
    total_tokens = batch * length
    total_edges = total_tokens * topk

    sorted_token_ids, inverse_write_pos, stream_counts, stream_offsets, rank_table = build_fast_write_permutation(
        write_idx, num_experts
    )
    (
        chunk_counts,
        chunk_prefix,
        _,
        cu_seqlens_pad,
        chunk_indices,
        chunk_offsets,
        chunk_lengths,
        num_chunks,
    ) = prepare_chunk_indices_zero_sync(
        stream_offsets, total_tokens, chunk_size, return_chunk_spans=True
    )

    task_edge_ids, task_owner_local, init_offsets, owner_offsets = build_read_plan_zero_sort(
        read_idx=read_idx,
        rank_table=rank_table,
        chunk_prefix=chunk_prefix,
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
        rank_table=rank_table,
        stream_counts=stream_counts,
        stream_offsets=stream_offsets,
        cu_seqlens_pad=cu_seqlens_pad,
        chunk_counts=chunk_counts,
        chunk_prefix=chunk_prefix,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        chunk_lengths=chunk_lengths,
        sorted_token_ids=sorted_token_ids,
        inverse_write_pos=inverse_write_pos,
        num_chunks=num_chunks,
        num_events=total_tokens,
        num_edges=total_edges,
        task_edge_ids=task_edge_ids,
        task_owner_local_rank=task_owner_local,
        owner_offsets=owner_offsets,
        init_offsets=init_offsets,
        has_initial_state=has_initial_state,
    )


def gather_compact_kvgb(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    sorted_token_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather (k, v, g, beta) into [1, N_events, H, ...] compact write order."""
    batch, length, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    num_events = sorted_token_ids.numel()
    ek = torch.empty((1, num_events, heads, key_dim), device=k.device, dtype=k.dtype)
    ev = torch.empty((1, num_events, heads, value_dim), device=v.device, dtype=v.dtype)
    eg = torch.empty((1, num_events, heads), device=g.device, dtype=g.dtype)
    eb = torch.empty((1, num_events, heads), device=beta.device, dtype=beta.dtype)
    if num_events == 0:
        return ek, ev, eg, eb
    bk = triton.next_power_of_2(key_dim)
    bv = triton.next_power_of_2(value_dim)
    # Support zero-copy strided v directly from torch.split(qkv, dim=-1)
    if (
        v.stride(3) == 1
        and v.stride(2) == value_dim
        and (batch == 1 or v.stride(0) == length * v.stride(1))
    ):
        v_arg = v
        stride_vt = int(v.stride(1))
    else:
        v_arg = v.contiguous()
        stride_vt = heads * value_dim
    block_n = 16
    _fused_gather_kvgb_kernel[(triton.cdiv(num_events, block_n), heads)](
        k.contiguous().reshape(batch * length, heads, key_dim),
        v_arg,
        g.contiguous().reshape(batch * length, heads),
        beta.contiguous().reshape(batch * length, heads),
        sorted_token_ids.contiguous(),
        ek.reshape(num_events, heads, key_dim),
        ev.reshape(num_events, heads, value_dim),
        eg.reshape(num_events, heads),
        eb.reshape(num_events, heads),
        num_events,
        stride_vt,
        H=heads,
        K=key_dim,
        V=value_dim,
        BK=bk,
        BV=bv,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return ek, ev, eg, eb


def unpack_compact_dkvgb(
    dek: torch.Tensor,
    dev: torch.Tensor,
    deg: torch.Tensor,
    deb: torch.Tensor,
    inverse_write_pos: torch.Tensor,
    batch: int,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Conflict-free unpack of compact (dK, dV, dg, dbeta) back to [B, T, H, ...]."""
    dek_c = dek.squeeze(0).contiguous() if dek.ndim == 4 else dek.contiguous()
    dev_c = dev.squeeze(0).contiguous() if dev.ndim == 4 else dev.contiguous()
    deg_c = deg.squeeze(0).contiguous() if deg.ndim == 3 else deg.contiguous()
    deb_c = deb.squeeze(0).contiguous() if deb.ndim == 3 else deb.contiguous()
    heads, key_dim = dek_c.shape[1], dek_c.shape[2]
    value_dim = dev_c.shape[2]
    total_tokens = batch * length
    dk = torch.empty((batch, length, heads, key_dim), device=dek.device, dtype=dek.dtype)
    dv = torch.empty((batch, length, heads, value_dim), device=dev.device, dtype=dev.dtype)
    dg = torch.empty((batch, length, heads), device=deg.device, dtype=deg.dtype)
    db = torch.empty((batch, length, heads), device=deb.device, dtype=deb.dtype)
    bk = triton.next_power_of_2(key_dim)
    bv = triton.next_power_of_2(value_dim)
    _fused_unpack_dkvgb_kernel[(total_tokens, heads)](
        dek_c,
        dev_c,
        deg_c,
        deb_c,
        inverse_write_pos.contiguous(),
        dk.reshape(total_tokens, heads, key_dim),
        dv.reshape(total_tokens, heads, value_dim),
        dg.reshape(total_tokens, heads),
        db.reshape(total_tokens, heads),
        total_tokens,
        H=heads,
        K=key_dim,
        V=value_dim,
        BK=bk,
        BV=bv,
        num_warps=4,
    )
    return dk, dv, dg, db


def _squeeze_compact(tensor: torch.Tensor, target_ndim: int) -> torch.Tensor:
    if tensor.ndim == target_ndim + 1 and tensor.shape[0] == 1:
        return tensor[0].contiguous()
    return tensor.contiguous()


def compact_owner_readout_fwd_tc(
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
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
    bv: int = 128,
    owner_queue: CompactOwnerQueue | None = None,
    init_queue: CompactOwnerQueue | None = None,
    read_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Blockwise BF16 Tensor Core sparse readout forward (zero host syncs)."""
    batch, length, heads, key_dim = q.shape
    topk = read_weight.shape[-1]
    event_k_c = _squeeze_compact(event_k, 3)
    event_u_c = _squeeze_compact(event_v_new, 3)
    event_g_c = _squeeze_compact(event_g_cumsum, 2).float()
    chunk_states_c = _squeeze_compact(chunk_states, 4)
    value_dim = event_u_c.shape[-1]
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
            _tc_owner_readout_fwd_kernel[(owner_queue.max_tasks_bound, heads, nv_tiles)](
                q_flat,
                event_k_c,
                event_u_c,
                event_g_c,
                chunk_states_c,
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
                q_flat.stride(0),
                q_flat.stride(1),
                event_k_c.stride(0),
                event_k_c.stride(1),
                event_u_c.stride(0),
                event_u_c.stride(1),
                event_g_c.stride(0),
                event_g_c.stride(1),
                chunk_states_c.stride(0),
                chunk_states_c.stride(1),
                chunk_states_c.stride(2),
                edge_out.stride(0),
                edge_out.stride(1),
                K=key_dim,
                V=value_dim,
                KR=topk,
                CHUNK=chunk_pow2,
                QB=query_tile,
                BK=bk,
                BV=bv_eff,
                num_warps=4,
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


def compact_owner_readout_vjp_tc(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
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
    query_tile: int = 64,
    rows_per_task: int = 256,
    bv: int = 128,
    deterministic_tape: bool = False,
    owner_queue: CompactOwnerQueue | None = None,
    init_queue: CompactOwnerQueue | None = None,
    keep_fp32_grads: bool = False,
    vjp_num_warps: int = 4,
    use_split_vjp: bool = True,
    split_p1_qb: int = 64,
    split_p1_warps: int = 4,
    split_p2_bv: int = 128,
    split_p2_warps: int = 4,
    read_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Blockwise BF16 Tensor Core GEMM VJP for sparse readout (zero host syncs)."""
    batch, length, heads, key_dim = q.shape
    topk = read_weight.shape[-1]
    event_k_c = _squeeze_compact(event_k, 3)
    event_u_c = _squeeze_compact(event_v_new, 3)
    event_g_c = _squeeze_compact(event_g_cumsum, 2).float()
    chunk_states_c = _squeeze_compact(chunk_states, 4)
    value_dim = event_u_c.shape[-1]
    num_events = event_k_c.shape[0]
    q_flat = q.contiguous().reshape(batch * length, heads, key_dim)
    do_flat = grad_output.contiguous().reshape(batch * length, heads, value_dim)
    rw_flat = read_weight.contiguous().reshape(-1).float()

    bk = max(16, triton.next_power_of_2(key_dim))
    bv_eff = min(bv, max(16, triton.next_power_of_2(value_dim)))
    nv_tiles = triton.cdiv(value_dim, bv_eff)
    chunk_pow2 = max(16, triton.next_power_of_2(chunk_size))
    if deterministic_tape and nv_tiles != 1:
        raise ValueError("deterministic_tape mode requires bv >= value_dim (single V tile)")
    use_split = bool(
        use_split_vjp
        and (not deterministic_tape)
        and q.is_cuda
        and triton is not None
        and (initial_state is None or value_dim <= 128)
    )
    nv_tiles_dq = 1 if use_split else nv_tiles
    bv_init = max(16, triton.next_power_of_2(value_dim)) if use_split else bv_eff

    dq_edge = torch.zeros((batch * length * topk, heads, nv_tiles_dq, key_dim), device=q.device, dtype=torch.float32)
    dw_edge = torch.zeros((batch * length * topk, heads, nv_tiles_dq), device=q.device, dtype=torch.float32)
    devent_k = torch.zeros((num_events, heads, key_dim), device=q.device, dtype=torch.float32)
    devent_u = torch.zeros((num_events, heads, value_dim), device=q.device, dtype=torch.float32)
    devent_g = torch.zeros((num_events, heads), device=q.device, dtype=torch.float32)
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
            _tc_initial_readout_vjp_kernel[(init_queue.max_tasks_bound, heads, nv_tiles_dq)](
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
        dinitial = dinitial.to(initial_state.dtype)

    if num_chunks > 0:
        if owner_queue is None:
            owner_queue = build_compact_owner_queue(
                owner_offsets, num_chunks, num_edges, offset_base=1, rows_per_task=rows_per_task
            )
        if owner_queue.max_tasks_bound > 0:
            if deterministic_tape:
                dq_edge_1 = dq_edge.squeeze(2)
                dw_edge_1 = dw_edge.squeeze(2)
                part_dk = torch.empty((owner_queue.max_tasks_bound, heads, chunk_pow2, key_dim), device=q.device, dtype=torch.float32)
                part_du = torch.empty((owner_queue.max_tasks_bound, heads, chunk_pow2, value_dim), device=q.device, dtype=torch.float32)
                part_dg = torch.empty((owner_queue.max_tasks_bound, heads, chunk_pow2), device=q.device, dtype=torch.float32)
                part_dh = torch.empty((owner_queue.max_tasks_bound, heads, key_dim, value_dim), device=q.device, dtype=torch.float32)
                _tc_owner_readout_vjp_tape_kernel[(owner_queue.max_tasks_bound, heads)](
                    q_flat,
                    event_k_c,
                    event_u_c,
                    event_g_c,
                    chunk_states_c,
                    do_flat,
                    rw_flat,
                    task_edge_ids,
                    task_owner_local_rank,
                    chunk_offsets,
                    chunk_lengths,
                    owner_queue.work_owner,
                    owner_queue.work_edge_start,
                    owner_queue.work_edge_end,
                    owner_queue.total_tasks_dev,
                    dq_edge_1,
                    dw_edge_1,
                    part_dk,
                    part_du,
                    part_dg,
                    part_dh,
                    float(scale),
                    q_flat.stride(0),
                    q_flat.stride(1),
                    event_k_c.stride(0),
                    event_k_c.stride(1),
                    event_u_c.stride(0),
                    event_u_c.stride(1),
                    event_g_c.stride(0),
                    event_g_c.stride(1),
                    chunk_states_c.stride(0),
                    chunk_states_c.stride(1),
                    chunk_states_c.stride(2),
                    do_flat.stride(0),
                    do_flat.stride(1),
                    dq_edge_1.stride(0),
                    dq_edge_1.stride(1),
                    dw_edge_1.stride(0),
                    dw_edge_1.stride(1),
                    part_dk.stride(0),
                    part_dk.stride(1),
                    part_dk.stride(2),
                    part_du.stride(0),
                    part_du.stride(1),
                    part_du.stride(2),
                    part_dg.stride(0),
                    part_dg.stride(1),
                    part_dh.stride(0),
                    part_dh.stride(1),
                    part_dh.stride(2),
                    K=key_dim,
                    V=value_dim,
                    KR=topk,
                    CHUNK=chunk_pow2,
                    QB=query_tile,
                    BK=bk,
                    BV=bv_eff,
                    num_warps=4,
                    num_stages=2,
                )
                _tc_owner_tape_reduce_kernel[(num_chunks, heads)](
                    owner_queue.task_offsets,
                    chunk_offsets,
                    chunk_lengths,
                    part_dk,
                    part_du,
                    part_dg,
                    part_dh,
                    devent_k,
                    devent_u,
                    devent_g,
                    dchunk,
                    part_dk.stride(0),
                    part_dk.stride(1),
                    part_dk.stride(2),
                    part_du.stride(0),
                    part_du.stride(1),
                    part_du.stride(2),
                    part_dg.stride(0),
                    part_dg.stride(1),
                    part_dh.stride(0),
                    part_dh.stride(1),
                    part_dh.stride(2),
                    devent_k.stride(0),
                    devent_k.stride(1),
                    devent_u.stride(0),
                    devent_u.stride(1),
                    devent_g.stride(0),
                    devent_g.stride(1),
                    dchunk.stride(0),
                    dchunk.stride(1),
                    dchunk.stride(2),
                    K=key_dim,
                    V=value_dim,
                    CHUNK=chunk_pow2,
                    BK=bk,
                    BV=bv_eff,
                    num_warps=4,
                )
            elif use_split:
                dq_edge_1 = dq_edge.squeeze(2)
                dw_edge_1 = dw_edge.squeeze(2)
                bv_inner = min(64, max(16, triton.next_power_of_2(value_dim)))
                nv_inner = triton.cdiv(value_dim, bv_inner)
                eff_p1_qb = min(int(split_p1_qb), 32) if q.dtype == torch.float32 else int(split_p1_qb)
                _tc_owner_vjp_dq_dk_dg_kernel[(owner_queue.max_tasks_bound, heads)](
                    q_flat,
                    event_k_c,
                    event_u_c,
                    event_g_c,
                    chunk_states_c,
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
                    devent_g,
                    float(scale),
                    q_flat.stride(0),
                    q_flat.stride(1),
                    event_k_c.stride(0),
                    event_k_c.stride(1),
                    event_u_c.stride(0),
                    event_u_c.stride(1),
                    event_g_c.stride(0),
                    event_g_c.stride(1),
                    chunk_states_c.stride(0),
                    chunk_states_c.stride(1),
                    chunk_states_c.stride(2),
                    do_flat.stride(0),
                    do_flat.stride(1),
                    dq_edge_1.stride(0),
                    dq_edge_1.stride(1),
                    dw_edge_1.stride(0),
                    dw_edge_1.stride(1),
                    devent_k.stride(0),
                    devent_k.stride(1),
                    devent_g.stride(0),
                    devent_g.stride(1),
                    K=key_dim,
                    V=value_dim,
                    KR=topk,
                    CHUNK=chunk_pow2,
                    QB=eff_p1_qb,
                    BK=bk,
                    BV_INNER=bv_inner,
                    NV_INNER=nv_inner,
                    HOIST_HU=bool(_SPLIT_P1_HOIST_HU and nv_inner == 2),
                    num_warps=int(split_p1_warps),
                    num_stages=2,
                )
                eff_p2_bv_cap = min(int(split_p2_bv), 64) if q.dtype == torch.float32 else int(split_p2_bv)
                bv_p2 = min(eff_p2_bv_cap, max(16, triton.next_power_of_2(value_dim)))
                nv_p2 = triton.cdiv(value_dim, bv_p2)
                _tc_owner_vjp_dh_du_kernel[(owner_queue.max_tasks_bound, heads, nv_p2)](
                    q_flat,
                    event_k_c,
                    event_g_c,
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
                    q_flat.stride(0),
                    q_flat.stride(1),
                    event_k_c.stride(0),
                    event_k_c.stride(1),
                    event_g_c.stride(0),
                    event_g_c.stride(1),
                    do_flat.stride(0),
                    do_flat.stride(1),
                    devent_u.stride(0),
                    devent_u.stride(1),
                    dchunk.stride(0),
                    dchunk.stride(1),
                    dchunk.stride(2),
                    K=key_dim,
                    V=value_dim,
                    KR=topk,
                    CHUNK=chunk_pow2,
                    QB=query_tile,
                    BK=bk,
                    BV=bv_p2,
                    num_warps=int(split_p2_warps),
                    num_stages=2,
                )
            else:
                _tc_owner_readout_vjp_kernel[(owner_queue.max_tasks_bound, heads, nv_tiles)](
                    q_flat,
                    event_k_c,
                    event_u_c,
                    event_g_c,
                    chunk_states_c,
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
                    dq_edge,
                    dw_edge,
                    devent_k,
                    devent_u,
                    devent_g,
                    dchunk,
                    float(scale),
                    q_flat.stride(0),
                    q_flat.stride(1),
                    event_k_c.stride(0),
                    event_k_c.stride(1),
                    event_u_c.stride(0),
                    event_u_c.stride(1),
                    event_g_c.stride(0),
                    event_g_c.stride(1),
                    chunk_states_c.stride(0),
                    chunk_states_c.stride(1),
                    chunk_states_c.stride(2),
                    do_flat.stride(0),
                    do_flat.stride(1),
                    dq_edge.stride(0),
                    dq_edge.stride(1),
                    dq_edge.stride(2),
                    dw_edge.stride(0),
                    dw_edge.stride(1),
                    devent_k.stride(0),
                    devent_k.stride(1),
                    devent_u.stride(0),
                    devent_u.stride(1),
                    devent_g.stride(0),
                    devent_g.stride(1),
                    dchunk.stride(0),
                    dchunk.stride(1),
                    dchunk.stride(2),
                    K=key_dim,
                    V=value_dim,
                    KR=topk,
                    CHUNK=chunk_pow2,
                    QB=query_tile,
                    BK=bk,
                    BV=bv_eff,
                    NV_TILES=nv_tiles,
                    num_warps=int(vjp_num_warps),
                    num_stages=2,
                )

    if 2 <= topk <= 8 and q.is_cuda and triton is not None:
        total_tokens = batch * length
        dq = torch.empty((batch, length, heads, key_dim), device=q.device, dtype=q.dtype)
        dread_weight = torch.empty((batch, length, topk), device=q.device, dtype=read_weight.dtype)
        bh = max(8, triton.next_power_of_2(heads))
        has_adapt = read_idx is not None
        ridx_arg = read_idx.reshape(-1).contiguous() if has_adapt else dq_edge
        if nv_tiles_dq == 1:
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
            _fused_reduce_dq_dw_topk_nv_kernel[(total_tokens,)](
                dq_edge.view(total_tokens * topk, heads, nv_tiles_dq, key_dim),
                dw_edge.view(total_tokens * topk, heads, nv_tiles_dq),
                ridx_arg,
                dq.reshape(total_tokens, heads, key_dim),
                dread_weight.reshape(total_tokens * topk),
                H=heads,
                K=key_dim,
                KR=topk,
                NV=nv_tiles_dq,
                BH=bh,
                BK=bk,
                HAS_ADAPTIVE_MASK=has_adapt,
                num_warps=4,
            )
    else:
        dq = dq_edge.view(batch, length, topk, heads, nv_tiles_dq, key_dim).sum(dim=(2, 4)).to(q.dtype)
        dread_weight = dw_edge.view(batch, length, topk, heads, nv_tiles_dq).sum(dim=(3, 4)).to(read_weight.dtype)
    return (
        dq,
        devent_k if keep_fp32_grads else devent_k.to(event_k.dtype),
        devent_u if keep_fp32_grads else devent_u.to(event_v_new.dtype),
        devent_g if keep_fp32_grads else devent_g.to(event_g_cumsum.dtype),
        dchunk if keep_fp32_grads else dchunk.to(chunk_states.dtype),
        dinitial,
        dread_weight,
    )


def _reorganize_legacy_sentinel_edges(
    read_plan: ReadPlan,
    num_experts: int,
    num_streams: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Group legacy ReadPlan bucket-0 sentinel edges by stream id."""
    task_edge_ids = read_plan.task_edge_ids
    n_init_val = int(read_plan.owner_offsets[1].item()) if read_plan.owner_offsets.numel() > 1 else 0
    if n_init_val == 0:
        return task_edge_ids, None
    init_streams = (
        read_plan.task_query_batch[:n_init_val].to(torch.int64) * num_experts
        + read_plan.task_experts[:n_init_val].to(torch.int64)
    )
    order = torch.argsort(init_streams, stable=True)
    sorted_s = init_streams.index_select(0, order)
    counts = torch.bincount(sorted_s, minlength=num_streams).to(torch.int32)
    init_offsets = F.pad(counts.cumsum(dim=0, dtype=torch.int32), (1, 0))
    reordered_init = task_edge_ids[:n_init_val].index_select(0, order)
    reordered_all = torch.cat((reordered_init, task_edge_ids[n_init_val:])).contiguous()
    return reordered_all, init_offsets


def owner_major_sparse_readout_tc_from_plans(
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor | None,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
    scale: float | None = None,
    *,
    query_tile: int = 64,
    rows_per_task: int = 128,
    bv: int = 128,
) -> torch.Tensor:
    """Adapter calling the Tensor Core compact-queue readout from WritePlan/ReadPlan."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    num_streams = write_plan.num_streams
    task_edge_ids = read_plan.task_edge_ids
    init_offsets = None
    if initial_state is not None:
        task_edge_ids, init_offsets = _reorganize_legacy_sentinel_edges(
            read_plan, write_plan.num_experts, num_streams
        )
    return compact_owner_readout_fwd_tc(
        q=q,
        event_k=event_k,
        event_v_new=event_v_new,
        event_g_cumsum=event_g_cumsum,
        chunk_states=chunk_states,
        initial_state=initial_state if init_offsets is not None else None,
        read_weight=read_weight,
        chunk_offsets=write_plan.chunk_offsets,
        chunk_lengths=write_plan.chunk_lengths,
        owner_offsets=read_plan.owner_offsets,
        task_edge_ids=task_edge_ids,
        task_owner_local_rank=read_plan.task_owner_local_rank,
        num_chunks=write_plan.num_chunks,
        num_edges=read_plan.num_edges,
        chunk_size=write_plan.chunk_size,
        scale=float(scale),
        init_offsets=init_offsets,
        num_streams=num_streams,
        query_tile=query_tile,
        rows_per_task=rows_per_task,
        bv=bv,
    )


def owner_major_sparse_readout_vjp_tc_from_plans(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor | None,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
    scale: float | None = None,
    *,
    query_tile: int = 64,
    rows_per_task: int = 256,
    bv: int = 128,
    deterministic_tape: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Adapter calling the Tensor Core GEMM VJP from WritePlan/ReadPlan."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    num_streams = write_plan.num_streams
    task_edge_ids = read_plan.task_edge_ids
    init_offsets = None
    if initial_state is not None:
        task_edge_ids, init_offsets = _reorganize_legacy_sentinel_edges(
            read_plan, write_plan.num_experts, num_streams
        )
    grads = compact_owner_readout_vjp_tc(
        grad_output=grad_output,
        q=q,
        event_k=event_k,
        event_v_new=event_v_new,
        event_g_cumsum=event_g_cumsum,
        chunk_states=chunk_states,
        initial_state=initial_state if init_offsets is not None else None,
        read_weight=read_weight,
        chunk_offsets=write_plan.chunk_offsets,
        chunk_lengths=write_plan.chunk_lengths,
        owner_offsets=read_plan.owner_offsets,
        task_edge_ids=task_edge_ids,
        task_owner_local_rank=read_plan.task_owner_local_rank,
        num_chunks=write_plan.num_chunks,
        num_edges=read_plan.num_edges,
        chunk_size=write_plan.chunk_size,
        scale=float(scale),
        init_offsets=init_offsets,
        num_streams=num_streams,
        query_tile=query_tile,
        rows_per_task=rows_per_task,
        bv=bv,
        deterministic_tape=deterministic_tape,
    )
    dinitial = grads[5]
    if dinitial is None and initial_state is not None:
        dinitial = torch.zeros_like(initial_state)
    return (grads[0], grads[1], grads[2], grads[3], grads[4], dinitial, grads[6])


class _FastWriteOnlySparseReadoutFn(torch.autograd.Function):
    """End-to-end zero-sync BF16 Tensor Core write-only WY/UT + sparse readout."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        read_weight: torch.Tensor,
        initial_state: torch.Tensor | None,
        write_idx: torch.Tensor,
        read_idx: torch.Tensor,
        num_experts: int,
        chunk_size: int,
        scale: float,
        output_final_state: bool,
        query_tile: int,
        rows_per_task_fwd: int,
        rows_per_task_bwd: int,
        bv: int,
        deterministic_tape: bool,
        vjp_bv: int = 128,
        vjp_num_warps: int = 4,
        v_pregated: bool = False,
    ):
        batch, length, heads, key_dim = q.shape
        value_dim = v.shape[-1]
        has_init = initial_state is not None
        plans = build_fast_write_read_plans(
            write_idx=write_idx,
            read_idx=read_idx,
            num_experts=num_experts,
            chunk_size=chunk_size,
            has_initial_state=has_init,
        )
        event_k, event_v, event_g, event_beta = gather_compact_kvgb(
            k, v, g, beta, plans.sorted_token_ids
        )
        cu_seqlens = plans.stream_offsets.to(torch.long)
        cu_seqlens_pad = plans.cu_seqlens_pad
        chunk_indices = plans.chunk_indices
        chunk_offsets_h = plans.chunk_prefix.to(torch.long)
        event_g_cumsum = chunk_local_cumsum(
            g=event_g,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens_pad,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
            use_gate=False,
        )
        if v_pregated:
            w, u, A = chunk_ew_fwd_intra(
                k=event_k,
                v_pre=event_v,
                g=event_g_cumsum,
                beta=event_beta,
                cu_seqlens=cu_seqlens_pad,
                chunk_indices=chunk_indices,
                chunk_size=chunk_size,
            )
        else:
            w, u, A = chunk_gated_delta_rule_fwd_intra(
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
            w=w,
            u=u,
            g=event_g_cumsum,
            initial_state=compact_initial,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets_h,
        )
        num_streams = batch * num_experts
        owner_queue_fwd = build_compact_owner_queue(
            plans.owner_offsets, plans.num_chunks, plans.num_edges, offset_base=1, rows_per_task=rows_per_task_fwd
        )
        init_queue_fwd = (
            build_compact_owner_queue(
                plans.init_offsets, num_streams, plans.num_edges, offset_base=0, rows_per_task=rows_per_task_fwd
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
            query_tile=min(32, query_tile),
            rows_per_task=rows_per_task_fwd,
            bv=bv,
            owner_queue=owner_queue_fwd,
            init_queue=init_queue_fwd,
        )
        final_state = None
        if output_final_state and compact_final is not None:
            final_state = (
                compact_final.reshape(batch, num_experts, heads, key_dim, value_dim)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
            )
        ctx.save_for_backward(
            q,
            event_k,
            event_v,
            event_g,
            event_beta,
            read_weight,
            w,
            A,
            event_v_new,
            event_g_cumsum,
            chunk_states,
            initial_state if has_init else q.new_empty(0),
            compact_initial if has_init else q.new_empty(0),
        )
        ctx.plans = plans
        ctx.has_init = has_init
        ctx.scale = scale
        ctx.query_tile = query_tile
        ctx.rows_per_task_bwd = rows_per_task_bwd
        ctx.bv = bv
        ctx.vjp_bv = vjp_bv
        ctx.vjp_num_warps = vjp_num_warps
        ctx.deterministic_tape = deterministic_tape
        ctx.v_pregated = bool(v_pregated)
        ctx.owner_queue_fwd = owner_queue_fwd if rows_per_task_fwd == rows_per_task_bwd else None
        ctx.init_queue_fwd = init_queue_fwd if rows_per_task_fwd == rows_per_task_bwd else None
        return output, final_state

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor, grad_final_state: torch.Tensor | None):
        (
            q,
            event_k,
            event_v,
            event_g,
            event_beta,
            read_weight,
            w,
            A,
            event_v_new,
            event_g_cumsum,
            chunk_states,
            saved_initial,
            saved_compact_initial,
        ) = ctx.saved_tensors
        plans: FastWriteReadPlans = ctx.plans
        has_init = ctx.has_init
        initial_state = saved_initial if has_init else None
        compact_initial = saved_compact_initial if has_init else None
        batch, length, heads, key_dim = q.shape
        value_dim = event_v.shape[-1]
        num_streams = batch * plans.num_experts

        if grad_output is not None:
            d_q, d_ek_read, d_eu_read, d_eg_read, d_h_read, d_init_read, d_read_weight = compact_owner_readout_vjp_tc(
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
                chunk_size=plans.chunk_size,
                scale=ctx.scale,
                init_offsets=plans.init_offsets,
                num_streams=num_streams,
                query_tile=ctx.query_tile,
                rows_per_task=ctx.rows_per_task_bwd,
                bv=ctx.vjp_bv,
                deterministic_tape=ctx.deterministic_tape,
                owner_queue=ctx.owner_queue_fwd,
                init_queue=ctx.init_queue_fwd,
                keep_fp32_grads=True,
                vjp_num_warps=ctx.vjp_num_warps,
            )
        else:
            d_q = torch.zeros_like(q)
            d_ek_read = torch.zeros((plans.num_events, heads, key_dim), device=q.device, dtype=torch.float32)
            d_eu_read = torch.zeros((plans.num_events, heads, value_dim), device=q.device, dtype=torch.float32)
            d_eg_read = torch.zeros((plans.num_events, heads), device=q.device, dtype=torch.float32)
            d_h_read = torch.zeros((plans.num_chunks, heads, key_dim, value_dim), device=q.device, dtype=torch.float32)
            d_init_read = None
            d_read_weight = torch.zeros_like(read_weight)

        cu_seqlens = plans.stream_offsets.to(torch.long)
        cu_seqlens_pad = plans.cu_seqlens_pad
        chunk_indices = plans.chunk_indices
        chunk_offsets_h = plans.chunk_prefix.to(torch.long)
        d_final_b = None
        if grad_final_state is not None:
            d_final_b = (
                grad_final_state.permute(0, 2, 1, 3, 4)
                .reshape(num_streams, heads, key_dim, value_dim)
                .contiguous()
            )
        dh, d_init_fla, dv_new = chunk_bwd_dhu_write_only(
            k=event_k,
            w=w,
            g=event_g_cumsum,
            dv=d_eu_read,
            h0=compact_initial,
            dht=d_final_b,
            dht_chunks=d_h_read,
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets_h,
            chunk_indices=chunk_indices,
            chunk_size=plans.chunk_size,
        )
        d_k, d_v, d_g, d_beta = chunk_bwd_wy_write_only_unpack(
            k=event_k,
            v=event_v,
            v_new=event_v_new,
            g=event_g_cumsum,
            beta=event_beta,
            A=A,
            h=chunk_states,
            dh=dh,
            dv=dv_new,
            sorted_token_ids=plans.sorted_token_ids,
            batch=batch,
            length=length,
            cu_seqlens=cu_seqlens_pad,
            chunk_indices=chunk_indices,
            chunk_size=plans.chunk_size,
            dek_ext=d_ek_read,
            deg_ext=d_eg_read,
            k_out_dtype=event_k.dtype,
            v_out_dtype=event_v.dtype,
            g_out_dtype=event_g.dtype,
            beta_out_dtype=event_beta.dtype,
            v_pregated=ctx.v_pregated,
        )
        d_initial = None
        if has_init:
            d_init_total = d_init_fla.reshape(batch, plans.num_experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4)
            if d_init_read is not None:
                d_init_total = d_init_total + d_init_read.to(d_init_total.dtype)
            d_initial = d_init_total.to(initial_state.dtype).contiguous()
        return (
            d_q.to(q.dtype),
            d_k,
            d_v,
            d_g,
            d_beta,
            d_read_weight.to(read_weight.dtype),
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
        )


def fast_write_only_sparse_readout(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    *,
    num_experts: int,
    chunk_size: int = 64,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    query_tile: int = 64,
    rows_per_task_fwd: int = 256,
    rows_per_task_bwd: int = 256,
    bv: int = 128,
    deterministic_tape: bool = False,
    vjp_bv: int | None = None,
    vjp_num_warps: int = 4,
    v_pregated: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Zero-sync BF16 Tensor Core write-only WY/UT + sparse readout."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    vjp_bv_eff = bv if vjp_bv is None else vjp_bv
    return _FastWriteOnlySparseReadoutFn.apply(
        q,
        k,
        v,
        g,
        beta,
        read_weight,
        initial_state,
        write_idx,
        read_idx,
        int(num_experts),
        int(chunk_size),
        float(scale),
        bool(output_final_state),
        int(query_tile),
        int(rows_per_task_fwd),
        int(rows_per_task_bwd),
        int(bv),
        bool(deterministic_tape),
        int(vjp_bv_eff),
        int(vjp_num_warps),
        bool(v_pregated),
    )


__all__ = [
    "CompactOwnerQueue",
    "FastWriteReadPlans",
    "build_compact_owner_queue",
    "build_read_plan_zero_sort",
    "build_fast_write_rank_table",
    "build_fast_write_permutation",
    "fast_sorted_bucket_counts",
    "fast_sorted_keys_to_offsets",
    "fast_accum_expert_counts",
    "prepare_chunk_indices_zero_sync",
    "build_fast_write_read_plans",
    "gather_compact_kvgb",
    "unpack_compact_dkvgb",
    "compact_owner_readout_fwd_tc",
    "compact_owner_readout_vjp_tc",
    "owner_major_sparse_readout_tc_from_plans",
    "owner_major_sparse_readout_vjp_tc_from_plans",
    "fast_write_only_sparse_readout",
]
