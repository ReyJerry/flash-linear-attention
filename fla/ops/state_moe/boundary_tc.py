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

from fla.ops.state_moe.sparse_readout_tc import (
    FastWriteReadPlans,
    _build_read_edge_keys_kernel,
    _unpack_sorted_read_edges_kernel,
    build_compact_owner_queue,
    build_fast_write_permutation,
    compact_owner_readout_fwd_tc,
    compact_owner_readout_vjp_tc,
    fast_sorted_bucket_counts,
    fast_sorted_keys_to_offsets,
    gather_compact_kvgb,
    prepare_chunk_indices_zero_sync,
    unpack_compact_dkvgb,
)
from fla.ops.state_moe.fused_router_gate import (
    fused_dyn_score_top2_bwd,
    fused_dyn_score_top2_fwd,
)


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

    edge_bits = max(1, (total_edges - 1).bit_length())
    total_buckets = num_streams + num_chunks
    use_i32_key = (total_buckets << edge_bits) < (2**31 - 1)
    key_dtype = torch.int32 if use_i32_key else torch.int64
    edge_key = torch.empty(total_edges, device=device, dtype=key_dtype)
    edge_local = torch.empty(total_edges, device=device, dtype=torch.int32)
    _build_read_edge_keys_kernel[(triton.cdiv(total_edges, 256),)](
        read_idx.reshape(-1).contiguous(),
        wcomp["rank_table"].reshape(-1),
        wcomp["chunk_prefix"],
        edge_key,
        edge_local,
        total_edges,
        length,
        num_experts,
        num_streams,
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
    task_owner_local_rank = torch.empty(total_edges, device=device, dtype=torch.int32)
    _unpack_sorted_read_edges_kernel[(triton.cdiv(total_edges, 256),)](
        sorted_keys,
        edge_local,
        task_edge_ids,
        task_owner_local_rank,
        total_edges,
        MASK=(1 << edge_bits) - 1,
        BLOCK=256,
        num_warps=4,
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

    out_z = torch.empty(
        (batch, num_boundaries, heads, key_dim, num_experts, index_dim),
        device=ek.device,
        dtype=out_dtype,
    )
    bk = max(16, triton.next_power_of_2(key_dim))
    br = max(16, triton.next_power_of_2(index_dim))
    chunk_pad = max(16, triton.next_power_of_2(chunk_size))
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
    d_init_arg = d_init_r if has_init else d_chunk_r

    bk = max(16, triton.next_power_of_2(key_dim))
    br = max(16, triton.next_power_of_2(index_dim))
    chunk_pad = max(16, triton.next_power_of_2(chunk_size))
    _extract_boundary_index_bwd_kernel[(batch * num_experts, heads)](
        grad_z.float().contiguous(),
        cs,
        ek,
        eu,
        eg,
        rank_table.contiguous(),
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
        output_final_state: bool,
        index_only_scan: bool,
        deterministic_tape: bool,
        rms_norm_dynamic: bool,
    ):
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
        from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
        from fla.ops.utils import chunk_local_cumsum
        from fla.ops.utils.constant import RCP_LN2

        batch, length, heads, key_dim = q.shape
        value_dim = v.shape[-1]
        num_experts = route_keys.shape[0]
        index_dim = index_proj.shape[-1]
        has_init = initial_state is not None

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
        )

        # 3. Windowed batched Tensor Core routing logits
        q_mean_io = q.mean(dim=2)
        base_mean = F.linear(q_mean_io.float(), route_keys.float()) * scale  # [B, T, E]
        index_query = torch.matmul(q, index_proj.to(q.dtype))  # [B, T, H, R]
        dynamic_raw = window_proj_dyn_fwd(q, index_query, boundary_z, refresh_interval)  # [B, T, H, E]
        use_fused_score = (
            q.is_cuda
            and triton is not None
            and read_topk == 2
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
                rms_norm_dynamic=rms_norm_dynamic,
                compute_top2=True,
            )
        else:
            if rms_norm_dynamic:
                dyn_inv_rms = torch.rsqrt(dynamic_raw.square().mean(dim=-1, keepdim=True) + 1e-6)
                dynamic_eff = (dynamic_raw * dyn_inv_rms) * scale
            else:
                dyn_inv_rms = torch.empty(0, device=q.device)
                dynamic_eff = dynamic_raw
            gamma_bth = _broadcast_gamma_bth(gamma, batch, length, heads)
            read_logits = base_mean + (gamma_bth.unsqueeze(-1) * dynamic_eff).mean(dim=2)  # [B, T, E]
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
                query_tile=64,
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

        saved_init = initial_state if has_init else torch.empty(0, device=q.device, dtype=q.dtype)
        saved_cinit = compact_initial if has_init else torch.empty(0, device=q.device, dtype=q.dtype)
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
        ctx.index_only_scan = index_only_scan
        ctx.deterministic_tape = deterministic_tape
        ctx.rms_norm_dynamic = rms_norm_dynamic
        ctx.use_fused_score = use_fused_score
        ctx.mark_non_differentiable(read_idx)
        return output, final_state, read_idx, read_weight, read_logits

    @staticmethod
    def backward(
        ctx,
        grad_output: torch.Tensor | None,
        grad_final_state: torch.Tensor | None,
        grad_read_idx: torch.Tensor | None,
        grad_read_weight: torch.Tensor | None,
        grad_read_logits: torch.Tensor | None,
    ):
        del grad_read_idx
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu
        from fla.ops.common.gate import chunk_gate_cumsum_bwd
        from fla.ops.gated_delta_rule.chunk_bwd_wy import chunk_gated_delta_rule_bwd_wy_dqkg
        from fla.ops.utils.constant import RCP_LN2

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
        ) = ctx.saved_tensors
        wcomp = ctx.wcomp
        plans = ctx.plans
        has_init = ctx.has_init
        num_experts = ctx.num_experts
        refresh_interval = ctx.refresh_interval
        chunk_size = ctx.chunk_size
        scale = ctx.scale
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
                bv=128,
                deterministic_tape=ctx.deterministic_tape,
                owner_queue=ctx.owner_queue,
                init_queue=ctx.init_queue,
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
                rms_norm_dynamic=ctx.rms_norm_dynamic,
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
            if ctx.rms_norm_dynamic:
                u_norm = dynamic_raw * dyn_inv_rms
                dynamic_eff = u_norm * scale
            else:
                u_norm = dynamic_raw
                dynamic_eff = dynamic_raw
            d_gamma_bth = (d_comb * dynamic_eff).sum(dim=-1)
            d_gamma = _reduce_grad_gamma(d_gamma_bth, gamma.shape, gamma.dtype)
            d_dyn_eff = d_comb * gamma_bth.unsqueeze(-1)
            if ctx.rms_norm_dynamic:
                d_u = d_dyn_eff * scale
                c_rms = (d_u * u_norm).mean(dim=-1, keepdim=True)
                d_dyn = dyn_inv_rms * (d_u - u_norm * c_rms)
            else:
                d_dyn = d_dyn_eff

        d_base_mean = d_read_logits * (scale / float(heads))  # [B, T, E]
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
        )
        d_h[..., :index_dim] = d_h[..., :index_dim] + d_h_r
        d_ek = d_ek + d_ek_idx
        d_eu[..., :index_dim] = d_eu[..., :index_dim] + d_eu_r
        d_eg = d_eg + d_eg_idx

        # 4. ONE shared FLA transition backward (no recompute of fwd_intra / fwd_h!)
        cu_seqlens = wcomp["cu_seqlens"]
        cu_seqlens_pad = wcomp["cu_seqlens_pad"]
        chunk_indices = wcomp["chunk_indices"]
        chunk_offsets_h = wcomp["chunk_prefix"].to(torch.long)
        zero_q = torch.zeros_like(event_k)
        zero_do = torch.zeros_like(event_v)
        d_u_b = d_eu.unsqueeze(0).to(dtype=event_v.dtype).contiguous()
        d_chunk_b = d_h.unsqueeze(0).contiguous()
        d_final_b = None
        if grad_final_state is not None:
            d_final_b = (
                grad_final_state.permute(0, 2, 1, 3, 4)
                .reshape(num_streams, heads, key_dim, value_dim)
                .contiguous()
            )
        dh, d_init_fla, dv_new = chunk_gated_delta_rule_bwd_dhu(
            q=zero_q,
            k=event_k,
            w=w_wy,
            do=zero_do,
            dv=d_u_b,
            g=event_g_cumsum,
            h0=compact_initial,
            dht=d_final_b,
            dht_chunks=d_chunk_b,
            scale=1.0,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets_h,
        )
        _, dk_wy, dv_raw, dbeta_raw, dg_wy = chunk_gated_delta_rule_bwd_wy_dqkg(
            q=zero_q,
            k=event_k,
            v=event_v,
            v_new=event_v_new,
            g=event_g_cumsum,
            beta=event_beta,
            A=A_wy,
            h=chunk_states,
            do=zero_do,
            dh=dh,
            dv=dv_new,
            scale=1.0,
            cu_seqlens=cu_seqlens_pad,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
        dg_raw, _, _ = chunk_gate_cumsum_bwd(
            dg=dg_wy + d_eg.unsqueeze(0).to(dtype=dg_wy.dtype) * RCP_LN2,
            g=event_g,
            scale=1.0,
            cu_seqlens=cu_seqlens_pad,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            use_gate=False,
        )
        dk_compact = (dk_wy.squeeze(0) + d_ek.to(dk_wy.dtype)).to(event_k.dtype)
        d_k, d_v, d_g, d_beta = unpack_compact_dkvgb(
            dk_compact,
            dv_raw.squeeze(0).to(event_v.dtype),
            dg_raw.squeeze(0).to(event_g.dtype),
            dbeta_raw.squeeze(0).to(event_beta.dtype),
            wcomp["inverse_write_pos"],
            batch,
            length,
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
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    index_only_scan: bool = False,
    deterministic_tape: bool = False,
    rms_norm_dynamic: bool = False,
    return_metadata: bool = False,
):
    """Write-first BF16 Tensor Core Boundary-index State MoE (B)."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if write_idx is None:
        with torch.no_grad():
            write_idx = F.linear(k.float().mean(dim=2), route_keys.float()).argmax(dim=-1)
    write_idx = write_idx.to(torch.int32).contiguous()
    output, final_state, read_idx, read_weight, read_logits = _FastBoundaryStateMoEFn.apply(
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
        bool(output_final_state),
        bool(index_only_scan),
        bool(deterministic_tape),
        bool(rms_norm_dynamic),
    )
    if not return_metadata:
        return output, final_state
    meta = {
        "write_idx": write_idx,
        "read_idx": read_idx,
        "read_weight": read_weight,
        "read_logits": read_logits,
    }
    return output, final_state, meta


__all__ = [
    "build_write_plan_components",
    "build_read_plan_from_write_components",
    "extract_boundary_index_fwd",
    "extract_boundary_index_bwd",
    "fast_boundary_state_moe",
]
