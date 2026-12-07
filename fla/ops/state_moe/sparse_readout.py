# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Owner-major sparse content readout for compact State MoE write streams.

The forward consumes a fixed :class:`ReadPlan` and never rebuilds a recurrent
state for an individual query.  Each task owns one ``(query, expert)`` edge and
reads one compact write chunk.  A second reduction kernel restores the original
query/slot order.  The fixed-route VJP below is analytic and keeps the same
discrete task list as the forward.
"""

from __future__ import annotations

import math

import torch

from fla.ops.state_moe.sparse_plan import ReadPlan, WritePlan

try:  # The CPU reference remains importable in environments without Triton.
    import triton
    import triton.language as tl
except ModuleNotFoundError:  # pragma: no cover - exercised by CPU-only CI
    triton = None
    tl = None


def _compact_view(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim > 0 and tensor.shape[0] == 1:
        return tensor[0]
    return tensor


def _validate_readout_inputs(
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
) -> tuple[torch.Tensor, ...]:
    event_k = _compact_view(event_k, "event_k")
    event_v_new = _compact_view(event_v_new, "event_v_new")
    event_g_cumsum = _compact_view(event_g_cumsum, "event_g_cumsum")
    chunk_states = _compact_view(chunk_states, "chunk_states")
    if q.ndim != 4:
        raise ValueError("q must have shape [B, T, H, K]")
    batch, length, heads, key_dim = q.shape
    if (batch, length) != (read_plan.batch, read_plan.length):
        raise ValueError("ReadPlan does not match q")
    if event_k.shape[:2] != (write_plan.num_events, heads) or event_k.shape[-1] != key_dim:
        raise ValueError("event_k must have shape [Nwrite, H, K]")
    if event_v_new.ndim != 3 or event_v_new.shape[:2] != (write_plan.num_events, heads):
        raise ValueError("event_v_new must have shape [Nwrite, H, V]")
    value_dim = event_v_new.shape[-1]
    if event_g_cumsum.shape != (write_plan.num_events, heads):
        raise ValueError("event_g_cumsum must have shape [Nwrite, H]")
    if chunk_states.shape != (write_plan.num_chunks, heads, key_dim, value_dim):
        raise ValueError("chunk_states must have shape [Nchunk, H, K, V]")
    if initial_state.shape != (batch, heads, write_plan.num_experts, key_dim, value_dim):
        raise ValueError("initial_state must have shape [B, H, E, K, V]")
    if read_weight.shape != (batch, length, read_plan.topk):
        raise ValueError("read_weight does not match ReadPlan")
    return event_k, event_v_new, event_g_cumsum, chunk_states


def _readout_terms(
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
    scale: float,
) -> tuple[torch.Tensor, ...]:
    """Return per-task response and the compact tensors used by the analytic VJP."""
    q_flat = q.reshape(read_plan.batch * read_plan.length, q.shape[2], q.shape[3]).float()
    event_k = event_k.float()
    event_v_new = event_v_new.float()
    event_g_cumsum = event_g_cumsum.float()
    chunk_states = chunk_states.float()
    initial_state = initial_state.float()
    task_query = read_plan.task_query_ids.to(torch.long)
    task_batch = read_plan.task_query_batch.to(torch.long)
    task_expert = read_plan.task_experts.to(torch.long)
    task_chunk = read_plan.task_owner_chunk.to(torch.long)
    task_local = read_plan.task_owner_local_rank.to(torch.long)
    task_event = read_plan.task_event_ids.to(torch.long)
    task_edge = read_plan.task_edge_ids.to(torch.long)
    n_tasks = task_query.numel()
    heads, key_dim = q.shape[2], q.shape[3]
    value_dim = event_v_new.shape[-1]
    if n_tasks == 0:
        empty = q.new_empty((0, heads, value_dim), dtype=torch.float32)
        return empty, empty, empty, empty, empty, empty

    q_task = q_flat.index_select(0, task_query)
    safe_chunk = task_chunk.clamp_min(0)
    safe_event = task_event.clamp_min(0)
    safe_local = task_local.clamp_min(0)
    chunk_state = chunk_states.index_select(0, safe_chunk)
    initial = initial_state[task_batch, :, task_expert]
    is_initial = task_chunk < 0
    state = torch.where(is_initial[:, None, None, None], initial, chunk_state)
    end_g = event_g_cumsum.index_select(0, safe_event)
    end_g = torch.where(is_initial[:, None], torch.zeros_like(end_g), end_g)
    base = torch.einsum("nhk,nhkv->nhv", q_task, state) * torch.exp2(end_g)[..., None]

    positions = torch.arange(write_plan.chunk_size, device=q.device, dtype=torch.long)
    chunk_start = write_plan.chunk_offsets.index_select(0, safe_chunk).to(torch.long)
    event_ids = chunk_start[:, None] + positions[None, :]
    valid_local = (positions[None, :] <= safe_local[:, None]) & ~is_initial[:, None]
    event_ids = event_ids.clamp_max(max(0, write_plan.num_events - 1))
    keys = event_k.index_select(0, event_ids.reshape(-1)).reshape(n_tasks, write_plan.chunk_size, heads, key_dim)
    values = event_v_new.index_select(0, event_ids.reshape(-1)).reshape(n_tasks, write_plan.chunk_size, heads, value_dim)
    gates = event_g_cumsum.index_select(0, event_ids.reshape(-1)).reshape(n_tasks, write_plan.chunk_size, heads)
    # Keep the local-event axis before the head axis.  ``decay`` and
    # ``valid_local`` use [task, local, head], so the same layout must be used
    # for the query-key contraction in both forward and VJP.
    qk = torch.einsum("nhk,nlhk->nlh", q_task, keys)
    decay = torch.exp2(end_g[:, None, :] - gates)
    local = torch.einsum("nlh,nlhv->nhv", qk * decay * valid_local[:, :, None], values)
    response = base + local
    task_weight = read_weight.reshape(-1).index_select(0, task_edge).float()
    edge_output = response * (task_weight[:, None, None] * float(scale))
    return edge_output, response, q_task, state, event_ids, valid_local


def _reference_forward(
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
    scale: float,
) -> torch.Tensor:
    edge_output, _, _, _, _, _ = _readout_terms(
        q, event_k, event_v_new, event_g_cumsum, chunk_states, initial_state,
        read_weight, write_plan, read_plan, scale,
    )
    output_flat = torch.zeros(
        read_plan.batch * read_plan.length,
        q.shape[2],
        event_v_new.shape[-1],
        device=q.device,
        dtype=torch.float32,
    )
    if read_plan.num_tasks:
        inverse = read_plan.edge_inverse.reshape(-1).to(torch.long)
        safe_inverse = inverse.clamp_min(0)
        task_values = edge_output.index_select(0, safe_inverse).reshape(
            read_plan.batch * read_plan.length, read_plan.topk, q.shape[2], event_v_new.shape[-1]
        )
        valid = (inverse >= 0).reshape(read_plan.batch * read_plan.length, read_plan.topk)
        output_flat = (task_values * valid[:, :, None, None]).sum(dim=1)
    return output_flat.reshape(read_plan.batch, read_plan.length, q.shape[2], event_v_new.shape[-1]).to(q.dtype)


if triton is not None:

    @triton.jit
    def _owner_readout_kernel(
        q_ptr, event_k_ptr, event_v_ptr, event_g_ptr, chunk_state_ptr, initial_ptr,
        task_query_ptr, task_batch_ptr, task_expert_ptr, task_event_ptr,
        task_chunk_ptr, task_local_ptr, task_weight_ptr, out_ptr,
        length, num_experts, heads, key_dim, value_dim, scale,
        stride_q_b, stride_q_t, stride_q_h,
        stride_ek_n, stride_ek_h, stride_ev_n, stride_ev_h, stride_eg_n,
        stride_cs_n, stride_cs_h, stride_cs_k,
        stride_i_b, stride_i_h, stride_i_e, stride_i_k,
        stride_o_n, stride_o_h,
        N_TASKS: tl.constexpr, CHUNK: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    ):
        task = tl.program_id(0)
        head = tl.program_id(1)
        value_tile = tl.program_id(2)
        v = value_tile * BV + tl.arange(0, BV)
        k = tl.arange(0, BK)
        valid_v = v < value_dim
        valid_k = k < key_dim
        query = tl.load(task_query_ptr + task, mask=task < N_TASKS, other=0).to(tl.int64)
        batch = tl.load(task_batch_ptr + task, mask=task < N_TASKS, other=0).to(tl.int64)
        expert = tl.load(task_expert_ptr + task, mask=task < N_TASKS, other=0).to(tl.int64)
        event = tl.load(task_event_ptr + task, mask=task < N_TASKS, other=0).to(tl.int64)
        owner = tl.load(task_chunk_ptr + task, mask=task < N_TASKS, other=-1).to(tl.int64)
        local = tl.load(task_local_ptr + task, mask=task < N_TASKS, other=-1).to(tl.int64)
        weight = tl.load(task_weight_ptr + task, mask=task < N_TASKS, other=0.0).to(tl.float32)
        is_initial = owner < 0
        safe_owner = tl.maximum(owner, 0)
        safe_event = tl.maximum(event, 0)
        q_base = batch * stride_q_b + (query - batch * length) * stride_q_t + head * stride_q_h
        qv = tl.load(q_ptr + q_base + k, mask=valid_k, other=0.0).to(tl.float32)
        state_base = safe_owner * stride_cs_n + head * stride_cs_h + k[:, None] * stride_cs_k + v[None, :]
        initial_base = batch * stride_i_b + head * stride_i_h + expert * stride_i_e + k[:, None] * stride_i_k + v[None, :]
        chunk_state = tl.load(
            chunk_state_ptr + state_base,
            mask=valid_k[:, None] & valid_v[None, :],
            other=0.0,
        ).to(tl.float32)
        initial_state = tl.load(
            initial_ptr + initial_base,
            mask=valid_k[:, None] & valid_v[None, :],
            other=0.0,
        ).to(tl.float32)
        state = tl.where(is_initial, initial_state, chunk_state)
        base = tl.sum(qv[:, None] * state, axis=0)
        end_g = tl.load(event_g_ptr + safe_event * stride_eg_n + head, mask=~is_initial, other=0.0).to(tl.float32)
        response = tl.exp2(end_g) * base
        # The compact chunk start is supplied through event ids and local rank.
        # event-local is enough to recover the first event of this chunk.
        chunk_start_event = safe_event - tl.maximum(local, 0)
        for p in range(CHUNK):
            active = (~is_initial) & (p <= local)
            current_event = chunk_start_event + p
            current_event = tl.maximum(current_event, 0)
            ek = tl.load(event_k_ptr + current_event * stride_ek_n + head * stride_ek_h + k, mask=active & valid_k, other=0.0).to(tl.float32)
            ev = tl.load(event_v_ptr + current_event * stride_ev_n + head * stride_ev_h + v, mask=active & valid_v, other=0.0).to(tl.float32)
            gate = tl.load(event_g_ptr + current_event * stride_eg_n + head, mask=active, other=0.0).to(tl.float32)
            qk = tl.sum(qv * ek, axis=0)
            response += qk * tl.exp2(end_g - gate) * ev
        out = response * weight * scale
        tl.store(out_ptr + task * stride_o_n + head * stride_o_h + v, out, mask=valid_v)


    @triton.jit
    def _reduce_readout_kernel(edge_ptr, inverse_ptr, out_ptr, total_tokens, heads, value_dim,
                               KR: tl.constexpr, BV: tl.constexpr):
        token = tl.program_id(0)
        head = tl.program_id(1)
        value_tile = tl.program_id(2)
        v = value_tile * BV + tl.arange(0, BV)
        valid_v = v < value_dim
        acc = tl.zeros((BV,), dtype=tl.float32)
        for slot in range(KR):
            task = tl.load(inverse_ptr + token * KR + slot).to(tl.int64)
            valid = task >= 0
            safe = tl.maximum(task, 0)
            acc += tl.where(valid, tl.load(edge_ptr + safe * heads * value_dim + head * value_dim + v, mask=valid_v, other=0.0).to(tl.float32), 0.0)
        tl.store(out_ptr + token * heads * value_dim + head * value_dim + v, acc, mask=valid_v)


    @triton.jit
    def _owner_query_tile_kernel(
        q_ptr, event_k_ptr, event_v_ptr, event_g_ptr, chunk_state_ptr,
        task_query_ptr, task_event_ptr, task_local_ptr, task_weight_ptr,
        owner_offsets_ptr, edge_output_ptr,
        length, heads, key_dim, value_dim, scale,
        stride_q_b, stride_q_t, stride_q_h,
        stride_ek_n, stride_ek_h, stride_ev_n, stride_ev_h, stride_eg_n,
        stride_cs_n, stride_cs_h, stride_cs_k,
        stride_task_q, stride_task_event, stride_task_local,
        stride_task_weight, stride_edge_n, stride_edge_h,
        TILE_COUNT: tl.constexpr, QUERY_TILE: tl.constexpr, CHUNK: tl.constexpr,
        BK: tl.constexpr, BV: tl.constexpr,
    ):
        """Owner-major query tile readout with the baseline event semantics.

        The first grid axis is the compact write chunk and the second axis is
        its query tile.  The event at ``task_event`` is the last write in the
        requested prefix, so ``task_event - task_local`` recovers the first
        event without consulting a second chunk metadata array.  This keeps
        the tile expression identical to the validated per-edge kernel while
        sharing the chunk state and the K/U loads across query rows.
        """
        pid = tl.program_id(0).to(tl.int64)
        owner = pid // TILE_COUNT
        query_tile = pid - owner * TILE_COUNT
        head = tl.program_id(1).to(tl.int64)
        value_tile = tl.program_id(2).to(tl.int64)

        row = query_tile * QUERY_TILE + tl.arange(0, QUERY_TILE)
        owner_start = tl.load(owner_offsets_ptr + owner + 1).to(tl.int64)
        owner_end = tl.load(owner_offsets_ptr + owner + 2).to(tl.int64)
        task = owner_start + row
        valid_rows = task < owner_end
        task_query = tl.load(task_query_ptr + task * stride_task_q, mask=valid_rows, other=0).to(tl.int64)
        task_event = tl.load(task_event_ptr + task * stride_task_event, mask=valid_rows, other=0).to(tl.int64)
        task_local = tl.load(task_local_ptr + task * stride_task_local, mask=valid_rows, other=0).to(tl.int64)
        task_weight = tl.load(task_weight_ptr + task * stride_task_weight, mask=valid_rows, other=0.0).to(tl.float32)

        batch = task_query // length
        token = task_query - batch * length
        k_offsets = tl.arange(0, BK)
        v_offsets = value_tile * BV + tl.arange(0, BV)
        valid_k = k_offsets < key_dim
        valid_v = v_offsets < value_dim

        q_base = batch[:, None] * stride_q_b + token[:, None] * stride_q_t + head * stride_q_h
        query = tl.load(
            q_ptr + q_base + k_offsets[None, :],
            mask=valid_rows[:, None] & valid_k[None, :],
            other=0.0,
        ).to(tl.float32)
        state_base = owner * stride_cs_n + head * stride_cs_h + k_offsets[:, None] * stride_cs_k + v_offsets[None, :]
        chunk_state = tl.load(
            chunk_state_ptr + state_base,
            mask=valid_k[:, None] & valid_v[None, :],
            other=0.0,
        ).to(tl.float32)
        end_g = tl.load(
            event_g_ptr + task_event * stride_eg_n + head,
            mask=valid_rows,
            other=0.0,
        ).to(tl.float32)
        response = tl.exp2(end_g)[:, None] * tl.dot(query, chunk_state, input_precision="ieee")

        chunk_start_event = task_event - task_local
        for position in range(CHUNK):
            active = valid_rows & (position <= task_local)
            current_event = chunk_start_event + position
            safe_event = tl.where(active, current_event, 0)
            key = tl.load(
                event_k_ptr + safe_event[:, None] * stride_ek_n + head * stride_ek_h + k_offsets[None, :],
                mask=active[:, None] & valid_k[None, :],
                other=0.0,
            ).to(tl.float32)
            value = tl.load(
                event_v_ptr + safe_event[:, None] * stride_ev_n + head * stride_ev_h + v_offsets[None, :],
                mask=active[:, None] & valid_v[None, :],
                other=0.0,
            ).to(tl.float32)
            gate = tl.load(
                event_g_ptr + safe_event * stride_eg_n + head,
                mask=active,
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(query * key, axis=1)
            response += (qk * tl.exp2(end_g - gate))[:, None] * value

        output = response * task_weight[:, None] * scale
        output_base = task[:, None] * stride_edge_n + head * stride_edge_h + v_offsets[None, :]
        tl.store(edge_output_ptr + output_base, output, mask=valid_rows[:, None] & valid_v[None, :])


    @triton.jit
    def _owner_query_tile_readgrad_kernel(
        q_ptr, event_k_ptr, event_v_ptr, event_g_ptr, chunk_state_ptr, grad_output_ptr,
        task_query_ptr, task_event_ptr, task_local_ptr, task_weight_ptr,
        owner_offsets_ptr, dread_task_ptr,
        length, heads, key_dim, value_dim, scale,
        stride_q_b, stride_q_t, stride_q_h,
        stride_ek_n, stride_ek_h, stride_ev_n, stride_ev_h, stride_eg_n,
        stride_cs_n, stride_cs_h, stride_cs_k,
        stride_do_b, stride_do_t, stride_do_h, stride_do_v,
        stride_task_q, stride_task_event, stride_task_local, stride_task_weight,
        stride_dread_n,
        TILE_COUNT: tl.constexpr, QUERY_TILE: tl.constexpr, CHUNK: tl.constexpr,
        BK: tl.constexpr, BV: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        owner = pid // TILE_COUNT
        query_tile = pid - owner * TILE_COUNT
        head = tl.program_id(1).to(tl.int64)
        value_tile = tl.program_id(2).to(tl.int64)
        row = query_tile * QUERY_TILE + tl.arange(0, QUERY_TILE)
        owner_start = tl.load(owner_offsets_ptr + owner + 1).to(tl.int64)
        owner_end = tl.load(owner_offsets_ptr + owner + 2).to(tl.int64)
        task = owner_start + row
        valid_rows = task < owner_end
        task_query = tl.load(task_query_ptr + task * stride_task_q, mask=valid_rows, other=0).to(tl.int64)
        task_event = tl.load(task_event_ptr + task * stride_task_event, mask=valid_rows, other=0).to(tl.int64)
        task_local = tl.load(task_local_ptr + task * stride_task_local, mask=valid_rows, other=0).to(tl.int64)
        task_weight = tl.load(task_weight_ptr + task * stride_task_weight, mask=valid_rows, other=0.0).to(tl.float32)

        k_offsets = tl.arange(0, BK)
        v_offsets = value_tile * BV + tl.arange(0, BV)
        valid_k = k_offsets < key_dim
        valid_v = v_offsets < value_dim
        batch = task_query // length
        token = task_query - batch * length
        q_base = batch[:, None] * stride_q_b + token[:, None] * stride_q_t + head * stride_q_h
        query = tl.load(
            q_ptr + q_base + k_offsets[None, :],
            mask=valid_rows[:, None] & valid_k[None, :],
            other=0.0,
        ).to(tl.float32)
        grad_base = batch[:, None] * stride_do_b + token[:, None] * stride_do_t + head * stride_do_h
        grad = tl.load(
            grad_output_ptr + grad_base + v_offsets[None, :] * stride_do_v,
            mask=valid_rows[:, None] & valid_v[None, :],
            other=0.0,
        ).to(tl.float32)
        state_base = owner * stride_cs_n + head * stride_cs_h + k_offsets[:, None] * stride_cs_k + v_offsets[None, :]
        chunk_state = tl.load(
            chunk_state_ptr + state_base,
            mask=valid_k[:, None] & valid_v[None, :],
            other=0.0,
        ).to(tl.float32)
        end_g = tl.load(
            event_g_ptr + task_event * stride_eg_n + head,
            mask=valid_rows,
            other=0.0,
        ).to(tl.float32)
        response = tl.exp2(end_g)[:, None] * tl.dot(query, chunk_state, input_precision="ieee")
        chunk_start_event = task_event - task_local
        for position in range(CHUNK):
            active = valid_rows & (position <= task_local)
            current_event = chunk_start_event + position
            safe_event = tl.where(active, current_event, 0)
            key = tl.load(
                event_k_ptr + safe_event[:, None] * stride_ek_n + head * stride_ek_h + k_offsets[None, :],
                mask=active[:, None] & valid_k[None, :],
                other=0.0,
            ).to(tl.float32)
            value = tl.load(
                event_v_ptr + safe_event[:, None] * stride_ev_n + head * stride_ev_h + v_offsets[None, :],
                mask=active[:, None] & valid_v[None, :],
                other=0.0,
            ).to(tl.float32)
            gate = tl.load(
                event_g_ptr + safe_event * stride_eg_n + head,
                mask=active,
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(query * key, axis=1)
            response += (qk * tl.exp2(end_g - gate))[:, None] * value
        read_grad = scale * tl.sum(response * grad, axis=1)
        tl.atomic_add(dread_task_ptr + task * stride_dread_n, read_grad, mask=valid_rows)


    @triton.jit
    def _owner_query_tile_vjp_bv64_kernel(
        q_ptr, event_k_ptr, event_v_ptr, event_g_ptr, chunk_state_ptr, grad_output_ptr,
        task_query_ptr, task_event_ptr, task_local_ptr, task_weight_ptr,
        owner_offsets_ptr, dq_ptr, devent_k_ptr, devent_v_ptr, devent_g_ptr,
        dchunk_ptr, dread_task_ptr,
        length, heads, key_dim, value_dim, scale,
        stride_q_b, stride_q_t, stride_q_h,
        stride_ek_n, stride_ek_h, stride_ev_n, stride_ev_h, stride_eg_n,
        stride_cs_n, stride_cs_h, stride_cs_k,
        stride_do_b, stride_do_t, stride_do_h, stride_do_v,
        stride_task_q, stride_task_event, stride_task_local, stride_task_weight,
        stride_dq_b, stride_dq_t, stride_dq_h, stride_dq_k,
        stride_dek_n, stride_dek_h, stride_dek_k,
        stride_dev_n, stride_dev_h, stride_dev_v, stride_deg_n,
        stride_dcs_n, stride_dcs_h, stride_dcs_k,
        stride_dread_n,
        TILE_COUNT: tl.constexpr, QUERY_TILE: tl.constexpr, CHUNK: tl.constexpr,
        BK: tl.constexpr, BV: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        owner = pid // TILE_COUNT
        query_tile = pid - owner * TILE_COUNT
        head = tl.program_id(1).to(tl.int64)
        value_tile = tl.program_id(2).to(tl.int64)
        row = query_tile * QUERY_TILE + tl.arange(0, QUERY_TILE)
        owner_start = tl.load(owner_offsets_ptr + owner + 1).to(tl.int64)
        owner_end = tl.load(owner_offsets_ptr + owner + 2).to(tl.int64)
        task = owner_start + row
        valid_rows = task < owner_end
        task_query = tl.load(task_query_ptr + task * stride_task_q, mask=valid_rows, other=0).to(tl.int64)
        task_event = tl.load(task_event_ptr + task * stride_task_event, mask=valid_rows, other=0).to(tl.int64)
        task_local = tl.load(task_local_ptr + task * stride_task_local, mask=valid_rows, other=0).to(tl.int64)
        task_weight = tl.load(task_weight_ptr + task * stride_task_weight, mask=valid_rows, other=0.0).to(tl.float32)

        k_offsets = tl.arange(0, BK)
        v_offsets = value_tile * BV + tl.arange(0, BV)
        valid_k = k_offsets < key_dim
        valid_v = v_offsets < value_dim
        batch = task_query // length
        token = task_query - batch * length
        q_base = batch[:, None] * stride_q_b + token[:, None] * stride_q_t + head * stride_q_h
        query = tl.load(
            q_ptr + q_base + k_offsets[None, :],
            mask=valid_rows[:, None] & valid_k[None, :],
            other=0.0,
        ).to(tl.float32)
        grad_base = batch[:, None] * stride_do_b + token[:, None] * stride_do_t + head * stride_do_h
        grad = tl.load(
            grad_output_ptr + grad_base + v_offsets[None, :] * stride_do_v,
            mask=valid_rows[:, None] & valid_v[None, :],
            other=0.0,
        ).to(tl.float32)
        d = grad * task_weight[:, None] * scale
        state_base = owner * stride_cs_n + head * stride_cs_h + k_offsets[:, None] * stride_cs_k + v_offsets[None, :]
        chunk_state = tl.load(
            chunk_state_ptr + state_base,
            mask=valid_k[:, None] & valid_v[None, :],
            other=0.0,
        ).to(tl.float32)
        end_g = tl.load(
            event_g_ptr + task_event * stride_eg_n + head,
            mask=valid_rows,
            other=0.0,
        ).to(tl.float32)
        decay_end = tl.exp2(end_g)
        response = decay_end[:, None] * tl.dot(query, chunk_state, input_precision="ieee")
        dq_task = tl.dot(d * decay_end[:, None], tl.trans(chunk_state), input_precision="ieee")
        end_adj = tl.sum(response * d, axis=1)
        chunk_start_event = task_event - task_local
        log2_factor = 0.6931471805599453
        for position in range(CHUNK):
            active = valid_rows & (position <= task_local)
            current_event = chunk_start_event + position
            safe_event = tl.where(active, current_event, 0)
            key = tl.load(
                event_k_ptr + safe_event[:, None] * stride_ek_n + head * stride_ek_h + k_offsets[None, :],
                mask=active[:, None] & valid_k[None, :],
                other=0.0,
            ).to(tl.float32)
            value = tl.load(
                event_v_ptr + safe_event[:, None] * stride_ev_n + head * stride_ev_h + v_offsets[None, :],
                mask=active[:, None] & valid_v[None, :],
                other=0.0,
            ).to(tl.float32)
            gate = tl.load(
                event_g_ptr + safe_event * stride_eg_n + head,
                mask=active,
                other=0.0,
            ).to(tl.float32)
            local_decay = tl.exp2(end_g - gate) * active
            qk = tl.sum(query * key, axis=1)
            ud = tl.sum(value * d, axis=1)
            local_scalar = local_decay * qk * ud
            dq_task += (local_decay * ud)[:, None] * key
            end_adj += local_scalar
            response += (qk * local_decay)[:, None] * value

            event_v_grad = local_decay[:, None] * qk[:, None] * d
            event_k_grad = local_decay[:, None] * ud[:, None] * query
            event_v_base = safe_event[:, None] * stride_dev_n + head * stride_dev_h + v_offsets[None, :] * stride_dev_v
            event_k_base = safe_event[:, None] * stride_dek_n + head * stride_dek_h + k_offsets[None, :] * stride_dek_k
            tl.atomic_add(devent_v_ptr + event_v_base, event_v_grad, mask=active[:, None] & valid_v[None, :])
            tl.atomic_add(devent_k_ptr + event_k_base, event_k_grad, mask=active[:, None] & valid_k[None, :])
            tl.atomic_add(devent_g_ptr + safe_event * stride_deg_n + head, -local_scalar * log2_factor, mask=active)

        dq_base = batch[:, None] * stride_dq_b + token[:, None] * stride_dq_t + head * stride_dq_h
        tl.atomic_add(dq_ptr + dq_base + k_offsets[None, :] * stride_dq_k, dq_task, mask=valid_rows[:, None] & valid_k[None, :])
        chunk_grad = query[:, :, None] * (d * decay_end[:, None])[:, None, :]
        chunk_base = owner * stride_dcs_n + head * stride_dcs_h + k_offsets[None, :, None] * stride_dcs_k + v_offsets[None, None, :]
        chunk_base = tl.broadcast_to(chunk_base, [QUERY_TILE, BK, BV])
        tl.atomic_add(dchunk_ptr + chunk_base, chunk_grad, mask=valid_rows[:, None, None] & valid_k[None, :, None] & valid_v[None, None, :])
        tl.atomic_add(devent_g_ptr + task_event * stride_deg_n + head, end_adj * log2_factor, mask=valid_rows)
        tl.atomic_add(dread_task_ptr + task * stride_dread_n, scale * tl.sum(response * grad, axis=1), mask=valid_rows)


    @triton.jit
    def _owner_query_tile_vjp_kernel(
        q_ptr, event_k_ptr, event_v_ptr, event_g_ptr, chunk_state_ptr, grad_output_ptr,
        task_query_ptr, task_event_ptr, task_local_ptr, task_edge_ptr, task_weight_ptr,
        owner_offsets_ptr, dq_ptr, devent_k_ptr, devent_v_ptr, devent_g_ptr,
        dchunk_ptr, dread_ptr,
        length, heads, key_dim, value_dim, scale,
        stride_q_b, stride_q_t, stride_q_h,
        stride_ek_n, stride_ek_h, stride_ev_n, stride_ev_h, stride_eg_n,
        stride_cs_n, stride_cs_h, stride_cs_k,
        stride_do_b, stride_do_t, stride_do_h, stride_do_v,
        stride_task_q, stride_task_event, stride_task_local, stride_task_edge,
        stride_task_weight, stride_dq_b, stride_dq_t, stride_dq_h, stride_dq_k,
        stride_dek_n, stride_dek_h, stride_dek_k,
        stride_dev_n, stride_dev_h, stride_dev_v, stride_deg_n,
        stride_dcs_n, stride_dcs_h, stride_dcs_k,
        stride_dread_n,
        TILE_COUNT: tl.constexpr, QUERY_TILE: tl.constexpr, CHUNK: tl.constexpr,
        BK: tl.constexpr, BV: tl.constexpr,
    ):
        """Owner-major fixed-route VJP for real compact write chunks.

        One program owns a compact chunk, query tile, and head.  It keeps the
        query-side state and local K/U rows in registers and atomically reduces
        event and chunk cotangents.  ``BV=128`` matches the admitted S shape and
        avoids materializing a per-edge [chunk, head, K, V] workspace.
        """
        pid = tl.program_id(0).to(tl.int64)
        owner = pid // TILE_COUNT
        query_tile = pid - owner * TILE_COUNT
        head = tl.program_id(1).to(tl.int64)
        row = query_tile * QUERY_TILE + tl.arange(0, QUERY_TILE)
        owner_start = tl.load(owner_offsets_ptr + owner + 1).to(tl.int64)
        owner_end = tl.load(owner_offsets_ptr + owner + 2).to(tl.int64)
        task = owner_start + row
        valid_rows = task < owner_end

        task_query = tl.load(task_query_ptr + task * stride_task_q, mask=valid_rows, other=0).to(tl.int64)
        task_event = tl.load(task_event_ptr + task * stride_task_event, mask=valid_rows, other=0).to(tl.int64)
        task_local = tl.load(task_local_ptr + task * stride_task_local, mask=valid_rows, other=0).to(tl.int64)
        task_edge = tl.load(task_edge_ptr + task * stride_task_edge, mask=valid_rows, other=0).to(tl.int64)
        task_weight = tl.load(task_weight_ptr + task * stride_task_weight, mask=valid_rows, other=0).to(tl.float32)

        k_offsets = tl.arange(0, BK)
        v_offsets = tl.arange(0, BV)
        valid_k = k_offsets < key_dim
        valid_v = v_offsets < value_dim
        batch = task_query // length
        token = task_query - batch * length
        q_base = batch[:, None] * stride_q_b + token[:, None] * stride_q_t + head * stride_q_h
        query = tl.load(
            q_ptr + q_base + k_offsets[None, :],
            mask=valid_rows[:, None] & valid_k[None, :],
            other=0.0,
        ).to(tl.float32)
        do_base = batch[:, None] * stride_do_b + token[:, None] * stride_do_t + head * stride_do_h
        grad = tl.load(
            grad_output_ptr + do_base + v_offsets[None, :] * stride_do_v,
            mask=valid_rows[:, None] & valid_v[None, :],
            other=0.0,
        ).to(tl.float32)
        d = grad * task_weight[:, None] * scale

        state_base = owner * stride_cs_n + head * stride_cs_h + k_offsets[:, None] * stride_cs_k + v_offsets[None, :]
        chunk_state = tl.load(
            chunk_state_ptr + state_base,
            mask=valid_k[:, None] & valid_v[None, :],
            other=0.0,
        ).to(tl.float32)
        end_g = tl.load(
            event_g_ptr + task_event * stride_eg_n + head,
            mask=valid_rows,
            other=0.0,
        ).to(tl.float32)
        base = tl.exp2(end_g)[:, None] * tl.dot(query, chunk_state, input_precision="ieee")
        dq_task = tl.dot(d * tl.exp2(end_g)[:, None], tl.trans(chunk_state), input_precision="ieee")
        end_adj = tl.sum(base * d, axis=1)

        chunk_start_event = task_event - task_local
        log2_factor = 0.6931471805599453
        for position in range(CHUNK):
            active = valid_rows & (position <= task_local)
            current_event = chunk_start_event + position
            safe_event = tl.where(active, current_event, 0)
            key = tl.load(
                event_k_ptr + safe_event[:, None] * stride_ek_n + head * stride_ek_h + k_offsets[None, :],
                mask=active[:, None] & valid_k[None, :],
                other=0.0,
            ).to(tl.float32)
            value = tl.load(
                event_v_ptr + safe_event[:, None] * stride_ev_n + head * stride_ev_h + v_offsets[None, :],
                mask=active[:, None] & valid_v[None, :],
                other=0.0,
            ).to(tl.float32)
            gate = tl.load(
                event_g_ptr + safe_event * stride_eg_n + head,
                mask=active,
                other=0.0,
            ).to(tl.float32)
            decay = tl.exp2(end_g - gate) * active
            qk = tl.sum(query * key, axis=1)
            ud = tl.sum(value * d, axis=1)
            local_scalar = decay * qk * ud
            dq_task += (decay * ud)[:, None] * key
            end_adj += local_scalar
            event_v_grad = decay[:, None] * qk[:, None] * d
            event_k_grad = decay[:, None] * ud[:, None] * query
            event_base_v = safe_event[:, None] * stride_dev_n + head * stride_dev_h + v_offsets[None, :] * stride_dev_v
            event_base_k = safe_event[:, None] * stride_dek_n + head * stride_dek_h + k_offsets[None, :] * stride_dek_k
            tl.atomic_add(
                devent_v_ptr + event_base_v,
                event_v_grad,
                mask=active[:, None] & valid_v[None, :],
            )
            tl.atomic_add(
                devent_k_ptr + event_base_k,
                event_k_grad,
                mask=active[:, None] & valid_k[None, :],
            )
            tl.atomic_add(
                devent_g_ptr + safe_event * stride_deg_n + head,
                -local_scalar * log2_factor,
                mask=active,
            )

        dq_base = batch[:, None] * stride_dq_b + token[:, None] * stride_dq_t + head * stride_dq_h
        tl.atomic_add(
            dq_ptr + dq_base + k_offsets[None, :] * stride_dq_k,
            dq_task,
            mask=valid_rows[:, None] & valid_k[None, :],
        )
        chunk_grad = query[:, :, None] * (d * tl.exp2(end_g)[:, None])[:, None, :]
        chunk_base = owner * stride_dcs_n + head * stride_dcs_h + k_offsets[None, :, None] * stride_dcs_k + v_offsets[None, None, :]
        chunk_base = tl.broadcast_to(chunk_base, [QUERY_TILE, BK, BV])
        tl.atomic_add(
            dchunk_ptr + chunk_base,
            chunk_grad,
            mask=valid_rows[:, None, None] & valid_k[None, :, None] & valid_v[None, None, :],
        )
        tl.atomic_add(
            devent_g_ptr + task_event * stride_deg_n + head,
            end_adj * log2_factor,
            mask=valid_rows,
        )


def _triton_forward(
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
    scale: float,
) -> torch.Tensor:
    event_k = _compact_view(event_k, "event_k").contiguous()
    event_v_new = _compact_view(event_v_new, "event_v_new").contiguous()
    event_g_cumsum = _compact_view(event_g_cumsum, "event_g_cumsum").contiguous().float()
    chunk_states = _compact_view(chunk_states, "chunk_states").contiguous()
    initial_state = initial_state.contiguous()
    heads, key_dim, value_dim = q.shape[2], q.shape[3], event_v_new.shape[-1]
    edge_output = torch.empty(read_plan.num_tasks, heads, value_dim, device=q.device, dtype=torch.float32)
    if read_plan.num_tasks:
        grid = (read_plan.num_tasks, heads, triton.cdiv(value_dim, 64))
        _owner_readout_kernel[grid](
            q, event_k, event_v_new, event_g_cumsum, chunk_states, initial_state,
            read_plan.task_query_ids, read_plan.task_query_batch, read_plan.task_experts,
            read_plan.task_event_ids, read_plan.task_owner_chunk, read_plan.task_owner_local_rank,
            read_weight.reshape(-1).index_select(0, read_plan.task_edge_ids.to(torch.long)), edge_output,
            read_plan.length, write_plan.num_experts, heads, key_dim, value_dim, float(scale),
            q.stride(0), q.stride(1), q.stride(2),
            event_k.stride(0), event_k.stride(1), event_v_new.stride(0), event_v_new.stride(1), event_g_cumsum.stride(0),
            chunk_states.stride(0), chunk_states.stride(1), chunk_states.stride(2),
            initial_state.stride(0), initial_state.stride(1), initial_state.stride(2), initial_state.stride(3),
            edge_output.stride(0), edge_output.stride(1),
            N_TASKS=read_plan.num_tasks, CHUNK=write_plan.chunk_size, BK=key_dim, BV=64,
            num_warps=4, num_stages=2,
        )
    output_flat = torch.empty(read_plan.batch * read_plan.length, heads, value_dim, device=q.device, dtype=torch.float32)
    _reduce_readout_kernel[(read_plan.batch * read_plan.length, heads, triton.cdiv(value_dim, 64))](
        edge_output, read_plan.edge_inverse.reshape(-1), output_flat,
        read_plan.batch * read_plan.length, heads, value_dim, KR=read_plan.topk, BV=64,
        num_warps=4, num_stages=2,
    )
    return output_flat.reshape(read_plan.batch, read_plan.length, heads, value_dim).to(q.dtype)


def owner_major_sparse_readout_query_tiles(
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
    scale: float | None = None,
    query_tile: int = 16,
    return_edge_output: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Experimental owner-major query-tile forward for S profiling.

    Initial-state tasks use the validated edge kernel.  Real write tasks are
    grouped by compact chunk and evaluated in query tiles, which shares the
    chunk-entry state and each local K/U event across the tile rows.
    """
    if triton is None or not q.is_cuda:
        raise RuntimeError("owner-major query tiles require CUDA and Triton")
    if query_tile not in (1, 8, 16, 32):
        raise ValueError("query_tile must be 1, 8, 16, or 32")
    event_k = _compact_view(event_k, "event_k").contiguous()
    event_v_new = _compact_view(event_v_new, "event_v_new").contiguous()
    event_g_cumsum = _compact_view(event_g_cumsum, "event_g_cumsum").contiguous().float()
    chunk_states = _compact_view(chunk_states, "chunk_states").contiguous()
    initial_state = initial_state.contiguous()
    heads, key_dim, value_dim = q.shape[2], q.shape[3], event_v_new.shape[-1]
    edge_output = torch.empty(read_plan.num_tasks, heads, value_dim, device=q.device, dtype=torch.float32)
    task_weights = read_weight.reshape(-1).index_select(0, read_plan.task_edge_ids.to(torch.long))
    initial_tasks = int(read_plan.owner_offsets[1].item()) if read_plan.owner_offsets.numel() > 1 else 0
    if initial_tasks:
        _owner_readout_kernel[(initial_tasks, heads, triton.cdiv(value_dim, 64))](
            q, event_k, event_v_new, event_g_cumsum, chunk_states, initial_state,
            read_plan.task_query_ids, read_plan.task_query_batch, read_plan.task_experts,
            read_plan.task_event_ids, read_plan.task_owner_chunk, read_plan.task_owner_local_rank,
            task_weights, edge_output,
            read_plan.length, write_plan.num_experts, heads, key_dim, value_dim,
            float(scale or key_dim ** -0.5),
            q.stride(0), q.stride(1), q.stride(2),
            event_k.stride(0), event_k.stride(1), event_v_new.stride(0), event_v_new.stride(1), event_g_cumsum.stride(0),
            chunk_states.stride(0), chunk_states.stride(1), chunk_states.stride(2),
            initial_state.stride(0), initial_state.stride(1), initial_state.stride(2), initial_state.stride(3),
            edge_output.stride(0), edge_output.stride(1),
            N_TASKS=initial_tasks, CHUNK=write_plan.chunk_size, BK=key_dim, BV=64,
            num_warps=4, num_stages=2,
        )

    owner_counts = read_plan.owner_offsets[2:] - read_plan.owner_offsets[1:-1]
    max_tasks = int(owner_counts.max().item()) if owner_counts.numel() else 0
    if max_tasks:
        tile_count = math.ceil(max_tasks / query_tile)
        _owner_query_tile_kernel[(write_plan.num_chunks * tile_count, heads, triton.cdiv(value_dim, 64))](
            q, event_k, event_v_new, event_g_cumsum, chunk_states,
            read_plan.task_query_ids, read_plan.task_event_ids, read_plan.task_owner_local_rank,
            task_weights, read_plan.owner_offsets, edge_output,
            read_plan.length, heads, key_dim, value_dim, float(scale or key_dim ** -0.5),
            q.stride(0), q.stride(1), q.stride(2),
            event_k.stride(0), event_k.stride(1), event_v_new.stride(0), event_v_new.stride(1), event_g_cumsum.stride(0),
            chunk_states.stride(0), chunk_states.stride(1), chunk_states.stride(2),
            read_plan.task_query_ids.stride(0), read_plan.task_event_ids.stride(0), read_plan.task_owner_local_rank.stride(0),
            task_weights.stride(0), edge_output.stride(0), edge_output.stride(1),
            TILE_COUNT=tile_count, QUERY_TILE=query_tile, CHUNK=write_plan.chunk_size, BK=key_dim, BV=64,
            num_warps=4, num_stages=2,
        )

    output_flat = torch.empty(read_plan.batch * read_plan.length, heads, value_dim, device=q.device, dtype=torch.float32)
    _reduce_readout_kernel[(read_plan.batch * read_plan.length, heads, triton.cdiv(value_dim, 64))](
        edge_output, read_plan.edge_inverse.reshape(-1), output_flat,
        read_plan.batch * read_plan.length, heads, value_dim,
        KR=read_plan.topk, BV=64, num_warps=4, num_stages=2,
    )
    output = output_flat.reshape(read_plan.batch, read_plan.length, heads, value_dim).to(q.dtype)
    if return_edge_output:
        return output, edge_output
    return output


def sparse_readout_vjp(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
    scale: float,
) -> tuple[torch.Tensor, ...]:
    """Analytic fixed-route VJP for the sparse content readout.

    The returned gradients cover dY, read weights, q, compact event k/U,
    chunk-entry H, initial state and cumulative log-decay.  Discrete IDs stay
    fixed by ``ReadPlan``.  This implementation is intentionally separate from
    the upstream WY transition, so the latter can be replaced by a production
    adjoint without changing the sparse-readout ABI.
    """
    event_k_in, event_v_in, event_g_in, chunk_states_in = _validate_readout_inputs(
        q, event_k, event_v_new, event_g_cumsum, chunk_states, initial_state,
        read_weight, write_plan, read_plan,
    )
    edge_output, response, q_task, state, event_ids, valid_local = _readout_terms(
        q, event_k_in, event_v_in, event_g_in, chunk_states_in, initial_state,
        read_weight, write_plan, read_plan, scale,
    )
    del edge_output
    heads, key_dim = q.shape[2], q.shape[3]
    value_dim = event_v_in.shape[-1]
    dtype_q = q.dtype
    dtype_k = event_k_in.dtype
    dtype_v = event_v_in.dtype
    dtype_g = event_g_in.dtype
    dtype_h = chunk_states_in.dtype
    dtype_i = initial_state.dtype
    q_flat = q.reshape(read_plan.batch * read_plan.length, heads, key_dim)
    dy_flat = grad_output.reshape(read_plan.batch * read_plan.length, heads, value_dim).float()
    task_query = read_plan.task_query_ids.to(torch.long)
    task_batch = read_plan.task_query_batch.to(torch.long)
    task_expert = read_plan.task_experts.to(torch.long)
    task_chunk = read_plan.task_owner_chunk.to(torch.long)
    task_event = read_plan.task_event_ids.to(torch.long)
    task_edge = read_plan.task_edge_ids.to(torch.long)
    n_tasks = task_query.numel()
    dq = torch.zeros_like(q_flat, dtype=torch.float32)
    devent_k = torch.zeros_like(event_k_in, dtype=torch.float32)
    devent_v = torch.zeros_like(event_v_in, dtype=torch.float32)
    devent_g = torch.zeros_like(event_g_in, dtype=torch.float32)
    dchunk = torch.zeros_like(chunk_states_in, dtype=torch.float32)
    # Public initial states are commonly [B,H,E,K,V] views of a compact
    # [B,E,H,K,V] layout.  Allocate a contiguous destination before flattening
    # the [B,H,E] owner axes, otherwise ``reshape`` can return a copy and lose
    # all rank=-1 contributions.
    dinitial = torch.zeros(initial_state.shape, device=initial_state.device, dtype=torch.float32)
    dread = torch.zeros_like(read_weight, dtype=torch.float32)
    if n_tasks == 0:
        return dq.reshape_as(q).to(dtype_q), devent_k.to(dtype_k), devent_v.to(dtype_v), devent_g.to(dtype_g), dchunk.to(dtype_h), dinitial.to(dtype_i), dread.to(read_weight.dtype)

    q_task = q_flat.index_select(0, task_query).float()
    dy_task = dy_flat.index_select(0, task_query)
    weights = read_weight.reshape(-1).index_select(0, task_edge).float()
    d = dy_task * (weights[:, None, None] * float(scale))
    safe_event = task_event.clamp_min(0)
    safe_chunk = task_chunk.clamp_min(0)
    safe_local = read_plan.task_owner_local_rank.to(torch.long).clamp_min(0)
    end_g = event_g_in.index_select(0, safe_event)
    is_initial = task_chunk < 0
    end_g = torch.where(is_initial[:, None], torch.zeros_like(end_g), end_g)
    positions = torch.arange(write_plan.chunk_size, device=q.device, dtype=torch.long)
    start_event = write_plan.chunk_offsets.index_select(0, safe_chunk).to(torch.long)
    event_ids_flat = (start_event[:, None] + positions[None, :]).clamp_max(max(0, write_plan.num_events - 1))
    valid = valid_local
    ek = event_k_in.index_select(0, event_ids_flat.reshape(-1)).reshape(n_tasks, write_plan.chunk_size, heads, key_dim).float()
    ev = event_v_in.index_select(0, event_ids_flat.reshape(-1)).reshape(n_tasks, write_plan.chunk_size, heads, value_dim).float()
    eg = event_g_in.index_select(0, event_ids_flat.reshape(-1)).reshape(n_tasks, write_plan.chunk_size, heads).float()
    decay = torch.exp2(end_g[:, None, :] - eg) * valid[:, :, None]
    qk = torch.einsum("nhk,nlhk->nlh", q_task, ek)
    ud = torch.einsum("nlhv,nhv->nlh", ev, d)
    local_scalar = decay * qk * ud
    dq_task = torch.einsum("nhv,nhkv->nhk", d * torch.exp2(end_g)[:, :, None], state.float())
    dq_task += torch.einsum("nlh,nlhk->nhk", decay * ud, ek)
    dq.index_add_(0, task_query, dq_task)

    dchunk_task = torch.einsum("nhk,nhv->nhkv", q_task, d) * torch.exp2(end_g)[:, :, None, None]
    dchunk.index_add_(0, safe_chunk, dchunk_task * (~is_initial)[:, None, None, None])
    init_index = (
        (task_batch[:, None] * heads + torch.arange(heads, device=q.device)[None, :])
        * write_plan.num_experts
        + task_expert[:, None]
    )
    init_index = init_index.reshape(-1)
    init_grad = torch.einsum("nhk,nhv->nhkv", q_task, d).reshape(-1, key_dim, value_dim)
    init_mask = is_initial[:, None].expand(-1, heads).reshape(-1)
    dinitial_flat = dinitial.reshape(read_plan.batch * heads * write_plan.num_experts, key_dim, value_dim)
    dinitial_flat.index_add_(0, init_index[init_mask], init_grad[init_mask])

    du = decay[:, :, :, None] * qk[:, :, :, None] * d[:, None, :, :]
    dk = decay[:, :, :, None] * ud[:, :, :, None] * q_task[:, None, :, :]
    event_ids_expanded = event_ids_flat[:, :, None].expand(-1, -1, heads)
    valid_event = valid[:, :, None].expand(-1, -1, heads)
    event_heads = torch.arange(heads, device=q.device, dtype=torch.long)[None, None, :]
    event_owner = event_ids_expanded * heads + event_heads
    devent_v_flat = devent_v.reshape(-1, value_dim)
    devent_k_flat = devent_k.reshape(-1, key_dim)
    devent_v_flat.index_add_(
        0,
        event_owner.reshape(-1)[valid_event.reshape(-1)],
        du.reshape(-1, value_dim)[valid_event.reshape(-1)],
    )
    devent_k_flat.index_add_(
        0,
        event_owner.reshape(-1)[valid_event.reshape(-1)],
        dk.reshape(-1, key_dim)[valid_event.reshape(-1)],
    )

    boundary_dot = torch.einsum("nhv,nhv->nh", torch.einsum("nhk,nhkv->nhv", q_task, state.float()), d) * torch.exp2(end_g)
    # event_g_cumsum is stored in log2 units, so every exp2 derivative carries
    # the natural-log conversion factor.
    log2_factor = math.log(2.0)
    end_adj = (boundary_dot + local_scalar.sum(dim=1)) * log2_factor
    devent_g_flat = devent_g.reshape(-1)
    task_heads = torch.arange(heads, device=q.device, dtype=torch.long)[None, :].expand(n_tasks, -1)
    end_g_index = task_event.clamp_min(0)[:, None] * heads + task_heads
    end_g_mask = (~is_initial)[:, None].expand(-1, heads)
    devent_g_flat.index_add_(0, end_g_index.reshape(-1)[end_g_mask.reshape(-1)], end_adj.reshape(-1)[end_g_mask.reshape(-1)])
    local_g_index = event_ids_expanded * heads + task_heads[:, None, :]
    local_g_mask = valid_event
    devent_g_flat.index_add_(
        0,
        local_g_index.reshape(-1)[local_g_mask.reshape(-1)],
        (-local_scalar * log2_factor).reshape(-1)[local_g_mask.reshape(-1)],
    )

    read_grad = float(scale) * (response * dy_task).sum(dim=(1, 2))
    dread.reshape(-1).index_add_(0, task_edge, read_grad)
    return (
        dq.reshape_as(q).to(dtype_q), devent_k.to(dtype_k), devent_v.to(dtype_v),
        devent_g.to(dtype_g), dchunk.to(dtype_h), dinitial.to(dtype_i), dread.to(read_weight.dtype),
    )


def owner_major_sparse_readout_vjp_query_tiles(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
    scale: float,
    query_tile: int = 16,
) -> tuple[torch.Tensor, ...]:
    """Owner-major Triton VJP for the admitted S geometry.

    Real compact-write tasks are reduced directly by the owner query-tile
    kernel.  Initial-state sentinel tasks are handled by a small dense path,
    which avoids putting invalid event IDs into the Triton work queue.
    """
    if triton is None or not q.is_cuda:
        raise RuntimeError("owner-major query-tile VJP requires CUDA and Triton")
    event_k, event_v_new, event_g_cumsum, chunk_states = _validate_readout_inputs(
        q, event_k, event_v_new, event_g_cumsum, chunk_states, initial_state,
        read_weight, write_plan, read_plan,
    )
    heads, key_dim = q.shape[2], q.shape[3]
    value_dim = event_v_new.shape[-1]
    if query_tile not in (8, 16, 32) or heads not in (2, 8) or key_dim != 64 or value_dim != 128:
        raise ValueError("owner-major query-tile VJP requires H2/H8, K64, V128, and tile 8/16/32")

    q_flat = q.reshape(read_plan.batch * read_plan.length, heads, key_dim)
    grad_flat = grad_output.reshape(read_plan.batch * read_plan.length, heads, value_dim)
    dtype_q = q.dtype
    dtype_k = event_k.dtype
    dtype_v = event_v_new.dtype
    dtype_g = event_g_cumsum.dtype
    dtype_h = chunk_states.dtype
    dtype_i = initial_state.dtype
    dq = torch.zeros_like(q, dtype=torch.float32)
    devent_k = torch.zeros_like(event_k, dtype=torch.float32)
    devent_v = torch.zeros_like(event_v_new, dtype=torch.float32)
    devent_g = torch.zeros_like(event_g_cumsum, dtype=torch.float32)
    dchunk = torch.zeros_like(chunk_states, dtype=torch.float32)
    dinitial = torch.zeros_like(initial_state, dtype=torch.float32)
    dread_flat = torch.zeros(read_plan.batch * read_plan.length * read_plan.topk, device=q.device, dtype=torch.float32)
    dread_tasks = torch.zeros(read_plan.num_tasks, device=q.device, dtype=torch.float32)

    initial_tasks = int(read_plan.owner_offsets[1].item()) if read_plan.owner_offsets.numel() > 1 else 0
    if initial_tasks:
        task_query = read_plan.task_query_ids[:initial_tasks].to(torch.long)
        task_batch = read_plan.task_query_batch[:initial_tasks].to(torch.long)
        task_expert = read_plan.task_experts[:initial_tasks].to(torch.long)
        task_edge = read_plan.task_edge_ids[:initial_tasks].to(torch.long)
        task_q = q_flat.index_select(0, task_query).float()
        task_dy = grad_flat.index_select(0, task_query).float()
        task_weight = read_weight.reshape(-1).index_select(0, task_edge).float()
        task_d = task_dy * (task_weight[:, None, None] * float(scale))
        task_initial = initial_state[task_batch, :, task_expert].float()
        task_response = torch.einsum("nhk,nhkv->nhv", task_q, task_initial)
        dq.reshape(read_plan.batch * read_plan.length, heads, key_dim).index_add_(
            0, task_query, torch.einsum("nhv,nhkv->nhk", task_d, task_initial)
        )
        initial_flat = dinitial.permute(0, 2, 1, 3, 4).reshape(
            read_plan.batch * write_plan.num_experts, heads, key_dim, value_dim
        )
        initial_index = task_batch * write_plan.num_experts + task_expert
        initial_flat.index_add_(0, initial_index, torch.einsum("nhk,nhv->nhkv", task_q, task_d))
        dinitial = initial_flat.reshape(
            read_plan.batch, write_plan.num_experts, heads, key_dim, value_dim
        ).permute(0, 2, 1, 3, 4).contiguous()
        dread_flat.index_add_(0, task_edge, float(scale) * (task_response * task_dy).sum(dim=(1, 2)))

    owner_counts = read_plan.owner_offsets[2:] - read_plan.owner_offsets[1:-1]
    max_tasks = int(owner_counts.max().item()) if owner_counts.numel() else 0
    if max_tasks:
        task_weights = read_weight.reshape(-1).index_select(0, read_plan.task_edge_ids.to(torch.long))
        tile_count = math.ceil(max_tasks / query_tile)
        _owner_query_tile_vjp_bv64_kernel[(write_plan.num_chunks * tile_count, heads, triton.cdiv(value_dim, 64))](
            q, event_k, event_v_new, event_g_cumsum, chunk_states, grad_output,
            read_plan.task_query_ids, read_plan.task_event_ids, read_plan.task_owner_local_rank,
            task_weights, read_plan.owner_offsets,
            dq, devent_k, devent_v, devent_g, dchunk, dread_tasks,
            read_plan.length, heads, key_dim, value_dim, float(scale),
            q.stride(0), q.stride(1), q.stride(2),
            event_k.stride(0), event_k.stride(1), event_v_new.stride(0), event_v_new.stride(1), event_g_cumsum.stride(0),
            chunk_states.stride(0), chunk_states.stride(1), chunk_states.stride(2),
            grad_output.stride(0), grad_output.stride(1), grad_output.stride(2), grad_output.stride(3),
            read_plan.task_query_ids.stride(0), read_plan.task_event_ids.stride(0), read_plan.task_owner_local_rank.stride(0), task_weights.stride(0),
            dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
            devent_k.stride(0), devent_k.stride(1), devent_k.stride(2),
            devent_v.stride(0), devent_v.stride(1), devent_v.stride(2), devent_g.stride(0),
            dchunk.stride(0), dchunk.stride(1), dchunk.stride(2), dread_tasks.stride(0),
            TILE_COUNT=tile_count, QUERY_TILE=query_tile, CHUNK=write_plan.chunk_size, BK=key_dim, BV=64,
            num_warps=4, num_stages=2,
        )
        dread_flat.index_add_(0, read_plan.task_edge_ids.to(torch.long), dread_tasks)

    return (
        dq.to(dtype_q), devent_k.to(dtype_k), devent_v.to(dtype_v), devent_g.to(dtype_g),
        dchunk.to(dtype_h), dinitial.to(dtype_i), dread_flat.reshape_as(read_weight).to(read_weight.dtype),
    )


def selected_state_vjp(
    d_selected_state: torch.Tensor,
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
) -> tuple[torch.Tensor, ...]:
    """Owner-major VJP for fixed-route selected-state cotangents.

    ``d_selected_state`` has shape ``[B, T, Kr, H, K, V]`` and follows the
    original query/slot order of ``ReadPlan``.  The returned tuple uses the
    same ABI as :func:`sparse_readout_vjp`.

    The implementation consumes owner-major tasks from ``ReadPlan`` and
    gathers only the selected compact write prefix for each edge. It does not
    build a state history or rerun route selection. The tensor reductions are
    shared by CPU and CUDA, with a future Triton lowering able to replace the
    bounded local-prefix gather.
    """
    event_k_in, event_v_in, event_g_in, chunk_states_in = _validate_readout_inputs(
        q,
        event_k,
        event_v_new,
        event_g_cumsum,
        chunk_states,
        initial_state,
        read_plan.read_weight,
        write_plan,
        read_plan,
    )
    batch, length, heads, key_dim = q.shape
    value_dim = event_v_in.shape[-1]
    expected = (batch, length, read_plan.topk, heads, key_dim, value_dim)
    if tuple(d_selected_state.shape) != expected:
        raise ValueError(f"d_selected_state has shape {tuple(d_selected_state.shape)}, expected {expected}")

    device = event_k_in.device
    dq = torch.zeros_like(q, dtype=torch.float32)
    devent_k = torch.zeros_like(event_k_in, dtype=torch.float32)
    devent_v = torch.zeros_like(event_v_in, dtype=torch.float32)
    devent_g = torch.zeros_like(event_g_in, dtype=torch.float32)
    dchunk = torch.zeros_like(chunk_states_in, dtype=torch.float32)
    dinitial = torch.zeros_like(initial_state, dtype=torch.float32)
    dread = torch.zeros_like(read_plan.read_weight, dtype=torch.float32)
    if read_plan.num_tasks == 0:
        return (
            dq.to(q.dtype),
            devent_k.to(event_k_in.dtype),
            devent_v.to(event_v_in.dtype),
            devent_g.to(event_g_in.dtype),
            dchunk.to(chunk_states_in.dtype),
            dinitial.to(initial_state.dtype),
            dread.to(read_plan.read_weight.dtype),
        )

    d_selected_flat = d_selected_state.reshape(
        batch * length * read_plan.topk, heads, key_dim, value_dim
    ).float()
    task_edges = read_plan.task_edge_ids.to(device=device, dtype=torch.long)
    d_tasks = d_selected_flat.index_select(0, task_edges)
    task_batch = read_plan.task_query_batch.to(device=device, dtype=torch.long)
    task_expert = read_plan.task_experts.to(device=device, dtype=torch.long)
    task_chunk = read_plan.task_owner_chunk.to(device=device, dtype=torch.long)
    task_local = read_plan.task_owner_local_rank.to(device=device, dtype=torch.long)
    task_event = read_plan.task_event_ids.to(device=device, dtype=torch.long)
    is_initial = task_chunk < 0
    safe_chunk = task_chunk.clamp_min(0)
    safe_event = task_event.clamp_min(0)
    safe_local = task_local.clamp_min(0)
    end_g = event_g_in.index_select(0, safe_event).float()
    end_g = torch.where(is_initial[:, None], torch.zeros_like(end_g), end_g)

    init_index = task_batch * write_plan.num_experts + task_expert
    initial_flat = dinitial.permute(0, 2, 1, 3, 4).reshape(
        batch * write_plan.num_experts, heads, key_dim, value_dim
    )
    initial_flat.index_add_(0, init_index[is_initial], d_tasks[is_initial])
    dinitial = initial_flat.reshape(
        batch, write_plan.num_experts, heads, key_dim, value_dim
    ).permute(0, 2, 1, 3, 4).contiguous()

    written = ~is_initial
    if written.any():
        end_decay = torch.exp2(end_g)
        dchunk.index_add_(
            0,
            safe_chunk[written],
            end_decay[written, :, None, None] * d_tasks[written],
        )

    positions = torch.arange(write_plan.chunk_size, device=device, dtype=torch.long)
    chunk_offsets = write_plan.chunk_offsets.to(device=device, dtype=torch.long)
    start_event = chunk_offsets.index_select(0, safe_chunk)
    event_ids = start_event[:, None] + positions[None, :]
    valid = (positions[None, :] <= safe_local[:, None]) & written[:, None]
    event_ids = event_ids.clamp_max(max(0, write_plan.num_events - 1))
    flat_event_ids = event_ids.reshape(-1)
    keys = event_k_in.index_select(0, flat_event_ids).reshape(
        read_plan.num_tasks, write_plan.chunk_size, heads, key_dim
    ).float()
    values = event_v_in.index_select(0, flat_event_ids).reshape(
        read_plan.num_tasks, write_plan.chunk_size, heads, value_dim
    ).float()
    gates = event_g_in.index_select(0, flat_event_ids).reshape(
        read_plan.num_tasks, write_plan.chunk_size, heads
    ).float()
    decay = torch.exp2(end_g[:, None, :] - gates) * valid[:, :, None]
    d_state = d_tasks[:, None].expand(
        -1, write_plan.chunk_size, -1, -1, -1
    )
    d_value = torch.einsum("nlhkv,nlhk->nlhv", d_state, keys)
    d_key = torch.einsum("nlhkv,nlhv->nlhk", d_state, values)
    local_dot = torch.einsum("nlhkv,nlhk,nlhv->nlh", d_state, keys, values)
    d_value = decay[:, :, :, None] * d_value
    d_key = decay[:, :, :, None] * d_key
    d_g_local = -math.log(2.0) * decay * local_dot
    if written.any():
        boundary_dot = (
            d_tasks * chunk_states_in.index_select(0, safe_chunk).float()
        ).sum(dim=(2, 3))
        d_g_end = math.log(2.0) * torch.exp2(end_g) * boundary_dot
        d_g_end = d_g_end - d_g_local.sum(dim=1)
        d_g_end = torch.where(written[:, None], d_g_end, torch.zeros_like(d_g_end))
        devent_g_flat = devent_g.reshape(write_plan.num_events * heads)
        end_owner = safe_event[written, None] * heads + torch.arange(
            heads, device=device, dtype=torch.long
        )[None, :]
        devent_g_flat.index_add_(
            0, end_owner.reshape(-1), d_g_end[written].reshape(-1)
        )

    event_owner = event_ids[:, :, None] * heads + torch.arange(
        heads, device=device, dtype=torch.long
    )[None, None, :]
    valid_heads = valid[:, :, None].expand(-1, -1, heads)
    devent_k_flat = devent_k.reshape(write_plan.num_events * heads, key_dim)
    devent_v_flat = devent_v.reshape(write_plan.num_events * heads, value_dim)
    devent_g_flat = devent_g.reshape(write_plan.num_events * heads)
    owner_flat = event_owner.reshape(-1)
    mask_flat = valid_heads.reshape(-1)
    devent_k_flat.index_add_(0, owner_flat[mask_flat], d_key.reshape(-1, key_dim)[mask_flat])
    devent_v_flat.index_add_(0, owner_flat[mask_flat], d_value.reshape(-1, value_dim)[mask_flat])
    devent_g_flat.index_add_(0, owner_flat[mask_flat], d_g_local.reshape(-1)[mask_flat])

    return (
        dq.to(q.dtype),
        devent_k.to(event_k_in.dtype),
        devent_v.to(event_v_in.dtype),
        devent_g.to(event_g_in.dtype),
        dchunk.to(chunk_states_in.dtype),
        dinitial.to(initial_state.dtype),
        dread.to(read_plan.read_weight.dtype),
    )


class _SparseReadoutFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, event_k, event_v_new, event_g_cumsum, chunk_states, initial_state, read_weight, write_plan, read_plan, scale):
        original_event_k = event_k
        original_event_v_new = event_v_new
        original_event_g_cumsum = event_g_cumsum
        original_chunk_states = chunk_states
        event_k, event_v_new, event_g_cumsum, chunk_states = _validate_readout_inputs(
            q, event_k, event_v_new, event_g_cumsum, chunk_states, initial_state,
            read_weight, write_plan, read_plan,
        )
        if q.is_cuda:
            output = _triton_forward(
                q, event_k, event_v_new, event_g_cumsum, chunk_states, initial_state,
                read_weight, write_plan, read_plan, float(scale),
            )
        else:
            output = _reference_forward(
                q, event_k, event_v_new, event_g_cumsum, chunk_states, initial_state,
                read_weight, write_plan, read_plan, float(scale),
            )
        ctx.save_for_backward(
            q,
            original_event_k,
            original_event_v_new,
            original_event_g_cumsum,
            original_chunk_states,
            initial_state,
            read_weight,
        )
        ctx.write_plan = write_plan
        ctx.read_plan = read_plan
        ctx.scale = float(scale)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        q, event_k, event_v_new, event_g_cumsum, chunk_states, initial_state, read_weight = ctx.saved_tensors
        gradients = sparse_readout_vjp(
            grad_output, q, event_k, event_v_new, event_g_cumsum, chunk_states,
            initial_state, read_weight, ctx.write_plan, ctx.read_plan, ctx.scale,
        )

        def restore_compact_gradient(gradient: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
            gradient = gradient.to(dtype=source.dtype)
            if gradient.shape == source.shape:
                return gradient
            if (
                source.ndim == gradient.ndim + 1
                and source.shape[0] == 1
                and source.shape[1:] == gradient.shape
            ):
                return gradient.unsqueeze(0)
            raise RuntimeError(
                f"sparse readout gradient shape {tuple(gradient.shape)} does not match "
                f"saved compact input {tuple(source.shape)}"
            )

        return (
            gradients[0],
            restore_compact_gradient(gradients[1], event_k),
            restore_compact_gradient(gradients[2], event_v_new),
            restore_compact_gradient(gradients[3], event_g_cumsum),
            restore_compact_gradient(gradients[4], chunk_states),
            gradients[5],
            gradients[6],
            None,
            None,
            None,
        )


def owner_major_sparse_readout(
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
    scale: float | None = None,
) -> torch.Tensor:
    """Run fixed-route sparse readout with owner-major metadata."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    return _SparseReadoutFunction.apply(
        q, event_k, event_v_new, event_g_cumsum, chunk_states, initial_state,
        read_weight, write_plan, read_plan, float(scale),
    )


__all__ = [
    "owner_major_sparse_readout",
    "owner_major_sparse_readout_query_tiles",
    "owner_major_sparse_readout_vjp_query_tiles",
    "sparse_readout_vjp",
    "selected_state_vjp",
]
