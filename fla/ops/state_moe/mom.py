# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared MoM-style State MoE built on the official GDN chunk kernel.

Each token has one hard write expert and ``read_topk`` read experts.  The
dispatcher builds one time-ordered event stream for every non-empty
batch/expert pair.  A stream contains the union of its write and read events.
Read-only events use zero log decay and zero beta, so they observe the state
without advancing it.  The write event is applied before the selected reads,
which matches the write-then-read contract used by the State MoE reference.

The active work budget is exactly ``B * T`` write updates and ``B * T * Kr``
readouts.  With unique read IDs, the compact recurrence has
``sum_{b,e} |W[b,e] union R[b,e]|`` events, bounded by ``B*T*(Kr + 1)``.
The physical state bank has ``B * E * H * K * V`` elements.  Metadata uses a
fixed-capacity device candidate buffer, stable scalar-key dispatch, and
device-side prefix maps.  The recurrence and its backward are delegated to
the official BF16-compatible GDN chunkwise implementation.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.ops.gated_delta_rule import chunk_gated_delta_rule


@triton.jit
def _state_moe_candidate_keys_kernel(
    candidate_keys,
    write_idx,
    read_idx,
    num_tokens,
    sequence_length,
    num_experts,
    read_topk,
    total_candidates,
    BLOCK_SIZE: tl.constexpr,
):
    """Materialize sortable route keys without expanding a token/expert mask."""
    candidate_id = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = candidate_id < total_candidates
    is_read = candidate_id >= num_tokens
    read_id = candidate_id - num_tokens
    token_id = tl.where(is_read, read_id // read_topk, candidate_id)
    local_read_rank = read_id % read_topk
    batch_id = token_id // sequence_length
    local_token = token_id - batch_id * sequence_length

    write_expert = tl.load(write_idx + token_id, mask=valid, other=0).to(tl.int64)
    safe_read_id = tl.where(is_read, read_id, 0)
    read_expert = tl.load(read_idx + safe_read_id, mask=valid & is_read, other=0).to(tl.int64)
    expert = tl.where(is_read, read_expert, write_expert)
    priority = tl.where(is_read, local_read_rank + 1, 0).to(tl.int64)
    stream = batch_id * num_experts + expert
    base_key = stream * sequence_length + local_token
    sortable_key = base_key * (read_topk + 1) + priority
    tl.store(candidate_keys + candidate_id, sortable_key, mask=valid)


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    initial_state: torch.Tensor | None,
    num_experts: int,
) -> None:
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
        raise ValueError('q and k must be [B, T, H, K], and v must be [B, T, H, V].')
    B, T, H, _ = q.shape
    if v.shape[:3] != (B, T, H):
        raise ValueError('v must share the [B, T, H] dimensions with q.')
    if q.device != k.device or q.device != v.device or q.device != g.device or q.device != beta.device:
        raise ValueError('q, k, v, g, and beta must be on the same device.')
    if write_idx.device != q.device or read_idx.device != q.device or read_weight.device != q.device:
        raise ValueError('routing metadata must be on the activation device.')
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError('q, k, and v must use the same dtype.')
    if g.shape != (B, T, H) or beta.shape != (B, T, H):
        raise ValueError('g and beta must be [B, T, H].')
    if write_idx.shape != (B, T) or write_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError('write_idx must be an integer tensor with shape [B, T].')
    if read_idx.ndim != 3 or read_idx.shape[:2] != (B, T):
        raise ValueError('read_idx must be an integer tensor with shape [B, T, Kr].')
    if read_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError('read_idx must use int32 or int64.')
    if read_weight.shape != read_idx.shape:
        raise ValueError('read_weight must have the same shape as read_idx.')
    if read_idx.shape[-1] < 1:
        raise ValueError('read_topk must be positive.')
    if read_idx.shape[-1] > num_experts:
        raise ValueError('read_topk cannot exceed num_experts.')
    if num_experts < 1:
        raise ValueError('num_experts must be positive.')
    if bool(((write_idx < 0) | (write_idx >= num_experts)).any()):
        raise ValueError('write_idx contains an expert outside [0, num_experts).')
    if bool(((read_idx < 0) | (read_idx >= num_experts)).any()):
        raise ValueError('read_idx contains an expert outside [0, num_experts).')
    if q.dtype == torch.float64 or k.dtype == torch.float64 or v.dtype == torch.float64:
        raise TypeError('Shared MoM formal paths do not accept FP64 activations.')
    if initial_state is not None and initial_state.shape != (B, H, num_experts, q.shape[-1], v.shape[-1]):
        raise ValueError('initial_state must have shape [B, H, E, K, V].')
    if initial_state is not None and initial_state.dtype == torch.float64:
        raise TypeError('Shared MoM formal paths do not accept an FP64 state.')


def _build_compact_events(
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    num_experts: int,
    deduplicate_write_reads: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build compact event metadata with device-side stable dispatch.

    The default candidate buffer has exactly ``B*T*(1+Kr)`` entries.  A write
    and a read for the same ``(batch, token, expert)`` share one event, with
    the write ordered first.  M2 always places the hard write expert in the
    read set, so ``deduplicate_write_reads=True`` removes those known
    write/read collisions before sorting and maps their reads directly to the
    write event.  This reduces the sort input by one candidate per M2 token
    without changing the event stream or the recurrence.

    Sorting the scalar route keys gives a stable expert-major stream, and a
    device-side prefix sum creates the compact event IDs and inverse read map.
    No ``[B, T, E]`` event mask, Python event loop, ``unique`` pass, or
    per-read ``searchsorted`` pass is needed.

    The returned ``cu_seqlens`` includes empty ``(batch, expert)`` streams.
    Keeping those fixed slots lets the official GDN operator construct its
    fixed-shape chunk schedule on device and keeps the metadata reusable for
    backward.
    """
    B, T = write_idx.shape
    Kr = read_idx.shape[-1]
    device = write_idx.device
    total_tokens = B * T
    total_candidates = total_tokens * (Kr + 1)

    if deduplicate_write_reads:
        # M2's router produces unique Top-K read IDs and explicitly includes
        # the selected write ID.  Remove only write/read collisions here.
        # Read/read collisions, if supplied by a caller, remain in the
        # candidate list and are still handled by the stable event merge.
        token_ids = torch.arange(total_tokens, device=device, dtype=torch.long)
        batch_ids = token_ids // T
        local_tokens = token_ids.remainder(T)
        write_experts = write_idx.reshape(-1).long()
        read_experts = read_idx.reshape(-1).long()
        read_tokens = token_ids[:, None].expand(-1, Kr).reshape(-1)
        read_batches = batch_ids[:, None].expand(-1, Kr).reshape(-1)
        duplicate_read = read_experts == write_experts[:, None].expand(-1, Kr).reshape(-1)

        write_streams = batch_ids * num_experts + write_experts
        write_base_keys = write_streams * T + local_tokens
        read_streams = read_batches * num_experts + read_experts
        read_base_keys = read_streams * T + read_tokens.remainder(T)
        write_keys = write_base_keys * (Kr + 1)
        read_priorities = torch.arange(1, Kr + 1, device=device, dtype=torch.long).repeat(total_tokens)
        read_keys = read_base_keys * (Kr + 1) + read_priorities
        candidate_keys = torch.cat((write_keys, read_keys[~duplicate_read]))
    elif write_idx.is_cuda:
        candidate_keys = torch.empty(total_candidates, device=device, dtype=torch.int64)
        _state_moe_candidate_keys_kernel[(triton.cdiv(total_candidates, 256),)](
            candidate_keys,
            write_idx.reshape(-1),
            read_idx.reshape(-1),
            total_tokens,
            T,
            num_experts,
            Kr,
            total_candidates,
            BLOCK_SIZE=256,
        )
    else:
        token_ids = torch.arange(total_tokens, device=device, dtype=torch.long)
        batch_ids = token_ids // T
        local_tokens = token_ids.remainder(T)
        write_streams = batch_ids * num_experts + write_idx.reshape(-1).long()
        write_base_keys = write_streams * T + local_tokens
        read_tokens = token_ids[:, None].expand(-1, Kr).reshape(-1)
        read_batches = batch_ids[:, None].expand(-1, Kr).reshape(-1)
        read_streams = read_batches * num_experts + read_idx.reshape(-1).long()
        read_base_keys = read_streams * T + read_tokens.remainder(T)
        write_keys = write_base_keys * (Kr + 1)
        read_priorities = torch.arange(1, Kr + 1, device=device, dtype=torch.long)
        read_keys = read_base_keys * (Kr + 1) + read_priorities.repeat(total_tokens)
        candidate_keys = torch.cat((write_keys, read_keys))

    sorted_keys, sorted_candidates = torch.sort(candidate_keys, stable=True)
    base_keys = sorted_keys.div(Kr + 1, rounding_mode='floor')
    candidate_count = candidate_keys.numel()
    is_new_event = torch.ones(candidate_count, device=device, dtype=torch.bool)
    is_new_event[1:] = base_keys[1:] != base_keys[:-1]
    event_ids_sorted = is_new_event.to(torch.int64).cumsum(0) - 1
    event_keys = base_keys[is_new_event]
    event_priorities = sorted_keys[is_new_event].remainder(Kr + 1)
    event_is_write = event_priorities == 0

    candidate_event_ids = torch.empty_like(event_ids_sorted)
    candidate_event_ids.scatter_(0, sorted_candidates, event_ids_sorted)
    if deduplicate_write_reads:
        # The first ``total_tokens`` candidates are always writes.  Removed
        # read collisions use the event ID of their token's write candidate.
        read_positions = torch.empty(
            total_tokens * Kr,
            device=device,
            dtype=candidate_event_ids.dtype,
        )
        write_event_ids = candidate_event_ids[:total_tokens]
        read_positions[duplicate_read] = write_event_ids[read_tokens[duplicate_read]]
        read_positions[~duplicate_read] = candidate_event_ids[total_tokens:]
        read_positions = read_positions.contiguous()
    else:
        read_positions = candidate_event_ids[total_tokens:].contiguous()

    event_streams = event_keys.div(T, rounding_mode='floor')
    local_tokens = event_keys.remainder(T)
    batch_ids = event_streams.div(num_experts, rounding_mode='floor')
    event_tokens = batch_ids * T + local_tokens

    sequence_streams = torch.arange(B * num_experts, device=device, dtype=torch.long)
    sequence_lengths = torch.bincount(event_streams, minlength=B * num_experts)
    cu_seqlens = torch.cat((sequence_lengths.new_zeros(1), sequence_lengths.cumsum(0)))
    return event_tokens, event_is_write, sequence_streams, cu_seqlens, read_positions


def state_moe_mom_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    num_experts: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the small-shape differentiable Shared MoM reference recurrence."""
    if num_experts is None:
        num_experts = int(torch.maximum(write_idx.max(), read_idx.max()).item()) + 1
    _validate_inputs(q, k, v, g, beta, write_idx, read_idx, read_weight, initial_state, num_experts)
    B, T, H, K = q.shape
    V = v.shape[-1]
    scale = K ** -0.5 if scale is None else scale
    qf = q.float()
    kf = k.float()
    qf = (qf / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)).to(q.dtype).float()
    kf = (kf / torch.sqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)).to(k.dtype).float()
    vf, gf, betaf = v.float(), g.float(), beta.float()
    if initial_state is None:
        state_bank = torch.zeros(B, H, num_experts, K, V, device=q.device, dtype=torch.float32)
    else:
        state_bank = initial_state.float()
    states = [[state_bank[b, h, e] for e in range(num_experts)] for b in range(B) for h in range(H)]
    token_outputs = []
    for t in range(T):
        batch_outputs = []
        for b in range(B):
            head_outputs = []
            write_expert = int(write_idx[b, t].item())
            for h in range(H):
                state_list = states[b * H + h]
                write_state = state_list[write_expert] * gf[b, t, h].exp()
                correction = torch.matmul(kf[b, t, h], write_state)
                update = betaf[b, t, h].unsqueeze(-1) * (vf[b, t, h] - correction)
                state_list[write_expert] = write_state + kf[b, t, h].unsqueeze(-1) * update.unsqueeze(-2)
                reads = [
                    torch.matmul(state_list[int(read_idx[b, t, r].item())].transpose(0, 1), qf[b, t, h] * scale)
                    for r in range(read_idx.shape[-1])
                ]
                head_outputs.append(torch.stack(reads, dim=0))
            batch_outputs.append(torch.stack(head_outputs, dim=0))
        token_outputs.append(torch.stack(batch_outputs, dim=0))
    read_values = torch.stack(token_outputs, dim=1)
    output = (read_values * read_weight.float().unsqueeze(2).unsqueeze(-1)).sum(dim=3).to(v.dtype)
    final_state = torch.stack(
        [torch.stack(row, dim=0) for row in states], dim=0,
    ).reshape(B, H, num_experts, K, V)
    return output, final_state if output_final_state else None


def chunk_state_moe_mom(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    num_experts: int | None = None,
    chunk_size: int = 64,
    deduplicate_write_reads: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run Shared MoM with official GDN chunkwise forward and backward.

    ``deduplicate_write_reads`` is the M2-only dispatch optimization. Enable
    it when the route contract guarantees that the selected write expert is
    present in the read set, as in :class:`StateMoEMoM`.
    """
    if num_experts is None:
        num_experts = int(torch.maximum(write_idx.max(), read_idx.max()).item()) + 1
    _validate_inputs(q, k, v, g, beta, write_idx, read_idx, read_weight, initial_state, num_experts)
    B, T, H, K = q.shape
    V = v.shape[-1]
    event_tokens, event_is_write, sequence_streams, cu_seqlens, read_positions = _build_compact_events(
        write_idx=write_idx,
        read_idx=read_idx,
        num_experts=num_experts,
        deduplicate_write_reads=deduplicate_write_reads,
    )
    q_flat, k_flat, v_flat = q.reshape(B * T, H, K), k.reshape(B * T, H, K), v.reshape(B * T, H, V)
    g_flat, beta_flat = g.reshape(B * T, H), beta.reshape(B * T, H)
    event_q = q_flat.index_select(0, event_tokens).unsqueeze(0).contiguous()
    event_k = k_flat.index_select(0, event_tokens).unsqueeze(0).contiguous()
    event_v = v_flat.index_select(0, event_tokens).unsqueeze(0).contiguous()
    event_write = event_is_write.to(g_flat.dtype).unsqueeze(-1)
    event_g = g_flat.index_select(0, event_tokens) * event_write
    event_beta = beta_flat.index_select(0, event_tokens) * event_write

    compact_initial = None
    if initial_state is not None:
        # ``sequence_streams`` is the fixed [batch, expert] order, including
        # empty streams.  Keep it aligned with cu_seqlens and avoid a second
        # metadata gather before the GDN kernel.
        compact_initial = initial_state.permute(0, 2, 1, 3, 4).reshape(
            B * num_experts, H, K, V,
        ).contiguous()

    compact_output, compact_final = chunk_gated_delta_rule(
        q=event_q,
        k=event_k,
        v=event_v,
        g=event_g.unsqueeze(0).contiguous(),
        beta=event_beta.unsqueeze(0).contiguous(),
        scale=scale,
        initial_state=compact_initial,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
        state_v_first=False,
        cu_seqlens=cu_seqlens,
        # The current official GDN API supports graph mode for forward only.
        # Formal State MoE training must use the regular varlen backward path.
        use_graph=False,
        chunk_size=chunk_size,
    )
    read_values = compact_output.squeeze(0).index_select(0, read_positions)
    Kr = read_idx.shape[-1]
    read_values = read_values.reshape(B, T, Kr, H, V)
    output = (read_values.float() * read_weight.float().unsqueeze(-1).unsqueeze(-1)).sum(dim=2).to(v.dtype)

    if not output_final_state:
        return output, None
    full_state = compact_final.reshape(B, num_experts, H, K, V).permute(0, 2, 1, 3, 4).contiguous()
    return output, full_state


__all__ = ['chunk_state_moe_mom', 'state_moe_mom_ref']
