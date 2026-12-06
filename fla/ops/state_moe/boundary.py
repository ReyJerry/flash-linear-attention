# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Boundary-index State MoE with checkpointed token-level routing.

The implementation in this file is deliberately independent from the
bring-up recurrent operator.  A sequence is divided into *refresh windows*.
At the beginning of each window the current state bank is an explicit
checkpoint.  Token-level read routing uses the index channels of that
checkpoint for every token in the window.  Full content readout still uses
the state after the token's write, so routing is a cheap boundary
approximation while the write/read recurrence remains causal.

The transition is accumulated in FP32 even when q, k, v, log-decay, and beta
are BF16.  ``torch.utils.checkpoint`` recomputes each refresh window during
backward.  Consequently backward starts from a saved boundary state and
replays a short causal segment.  It never reconstructs a historical state by
dividing by a long product of decays.

This is a correctness and integration path for the Boundary candidate.  The
``kernel_tile_size`` argument is intentionally separate from
``refresh_interval``.  It changes only how a window is traversed and cannot
change the boundary routing semantics.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from torch.utils.checkpoint import checkpoint

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule import naive_recurrent_gated_delta_rule


@triton.jit
def _boundary_candidate_keys_kernel(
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
    """Materialize fixed-capacity Boundary route keys on the activation GPU."""
    candidate_id = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = candidate_id < total_candidates
    is_read = candidate_id >= num_tokens
    read_id = candidate_id - num_tokens
    token_id = tl.where(is_read, read_id // read_topk, candidate_id)
    read_rank = read_id % read_topk
    batch_id = token_id // sequence_length
    local_token = token_id - batch_id * sequence_length

    write_expert = tl.load(write_idx + token_id, mask=valid, other=0).to(tl.int64)
    safe_read_id = tl.where(is_read, read_id, 0)
    read_expert = tl.load(read_idx + safe_read_id, mask=valid & is_read, other=0).to(tl.int64)
    expert = tl.where(is_read, read_expert, write_expert)
    priority = tl.where(is_read, read_rank + 1, 0).to(tl.int64)
    stream = batch_id * num_experts + expert
    base_key = stream * sequence_length + local_token
    sortable_key = base_key * (read_topk + 1) + priority
    tl.store(candidate_keys + candidate_id, sortable_key, mask=valid)


@triton.jit
def _boundary_write_keys_kernel(
    candidate_keys,
    write_idx,
    sequence_length,
    num_experts,
    total_tokens,
    BLOCK_SIZE: tl.constexpr,
):
    """Materialize expert-major keys for a write-only boundary scan."""
    token_id = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = token_id < total_tokens
    batch_id = token_id // sequence_length
    local_token = token_id - batch_id * sequence_length
    expert = tl.load(write_idx + token_id, mask=valid, other=0).to(tl.int64)
    stream = batch_id * num_experts + expert
    tl.store(candidate_keys + token_id, stream * sequence_length + local_token, mask=valid)


@triton.jit
def _boundary_route_logits_kernel(
    q_ptr,
    boundary_state_ptr,
    route_keys_ptr,
    index_proj_ptr,
    gamma_ptr,
    output_ptr,
    length,
    boundary_count,
    refresh_interval,
    experts,
    key_dim,
    index_dim,
    route_scale,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_HEADS: tl.constexpr,
):
    """Compute one head-shared boundary route logit per token/expert."""
    pid = tl.program_id(0).to(tl.int64)
    expert = pid % experts
    token_id = pid // experts
    batch_id = token_id // length
    token = token_id - batch_id * length
    boundary_id = token // refresh_interval
    key_offsets = tl.arange(0, BLOCK_K)
    rank_offsets = tl.arange(0, BLOCK_R)
    key_mask = key_offsets < key_dim
    rank_mask = rank_offsets < index_dim

    base_score = tl.zeros((), dtype=tl.float32)
    dynamic_score = tl.zeros((), dtype=tl.float32)
    for head in range(NUM_HEADS):
        q_base = (((batch_id * length + token) * NUM_HEADS + head) * key_dim)
        q_value = tl.load(q_ptr + q_base + key_offsets, mask=key_mask, other=0.0).to(tl.float32)
        route_value = tl.load(
            route_keys_ptr + expert * key_dim + key_offsets,
            mask=key_mask,
            other=0.0,
        ).to(tl.float32)
        base_score += tl.sum(q_value * route_value) * route_scale

        proj = tl.load(
            index_proj_ptr + key_offsets[:, None] * index_dim + rank_offsets[None, :],
            mask=key_mask[:, None] & rank_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        query_index = tl.sum(q_value[:, None] * proj, axis=0)
        state_base = (((((batch_id * boundary_count + boundary_id) * NUM_HEADS + head) * experts + expert) * key_dim) * index_dim)
        state_index = tl.load(
            boundary_state_ptr + state_base + key_offsets[:, None] * index_dim + rank_offsets[None, :],
            mask=key_mask[:, None] & rank_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        state_query = tl.sum(q_value[:, None] * state_index, axis=0)
        dynamic_score += tl.sum(query_index * state_query) * tl.load(
            gamma_ptr + (batch_id * length + token) * NUM_HEADS + head,
        ).to(tl.float32)

    output_offset = (batch_id * length + token) * experts + expert
    tl.store(output_ptr + output_offset, (base_score + dynamic_score) / NUM_HEADS)


def _boundary_route_logits_triton(
    q: torch.Tensor,
    boundary_states: torch.Tensor,
    route_keys: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    route_scale: float,
    refresh_interval: int,
) -> torch.Tensor:
    """Run the fused score kernel with the production boundary layout."""
    batch, length, heads, key_dim = q.shape
    boundary_count = boundary_states.shape[1]
    index_dim = index_proj.shape[-1]
    block_k = 1 << (key_dim - 1).bit_length()
    block_r = 1 << (index_dim - 1).bit_length()
    state_index = boundary_states[..., :index_dim].float().contiguous()
    route_keys_f = route_keys.float().contiguous()
    index_proj_f = index_proj.float().contiguous()
    gamma_f = _broadcast_gamma(gamma, batch, length, heads).expand(batch, length, heads).contiguous()
    route_logits = torch.empty(
        batch,
        length,
        route_keys.shape[0],
        device=q.device,
        dtype=torch.float32,
    )
    _boundary_route_logits_kernel[(batch * length * route_keys.shape[0],)](
        q.contiguous(),
        state_index,
        route_keys_f,
        index_proj_f,
        gamma_f,
        route_logits,
        length,
        boundary_count,
        refresh_interval,
        route_keys.shape[0],
        key_dim,
        index_dim,
        route_scale,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        NUM_HEADS=heads,
        num_warps=4,
        num_stages=2,
    )
    return route_logits


class _BoundaryReadLogitsTritonFunction(torch.autograd.Function):
    """Fused CUDA score forward with a compact differentiable backward."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        boundary_states: torch.Tensor,
        route_keys: torch.Tensor,
        index_proj: torch.Tensor,
        gamma: torch.Tensor,
        route_scale: float,
        refresh_interval: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(q, boundary_states, route_keys, index_proj, gamma)
        ctx.route_scale = float(route_scale)
        ctx.refresh_interval = int(refresh_interval)
        return _boundary_route_logits_triton(
            q,
            boundary_states,
            route_keys,
            index_proj,
            gamma,
            route_scale,
            refresh_interval,
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q, boundary_states, route_keys, index_proj, gamma = ctx.saved_tensors
        batch, length, heads, key_dim = q.shape
        experts = route_keys.shape[0]
        index_dim = index_proj.shape[-1]
        qf = q.float()
        route_keys_f = route_keys.float()
        index_proj_f = index_proj.float()
        gamma_f = _broadcast_gamma(gamma, batch, length, heads).expand(batch, length, heads)
        grad_logits = grad_output.float().unsqueeze(2) / heads
        grad_q = torch.zeros_like(qf)
        grad_state = torch.zeros_like(boundary_states.float())
        grad_route_keys = torch.zeros_like(route_keys_f)
        grad_index_proj = torch.zeros_like(index_proj_f)
        grad_gamma_full = torch.zeros_like(gamma_f)

        for start in range(0, length, ctx.refresh_interval):
            end = min(start + ctx.refresh_interval, length)
            q_segment = qf[:, start:end]
            state_index = boundary_states[:, start // ctx.refresh_interval].float()[..., :index_dim]
            index_query = torch.einsum("bwhk,kr->bwhr", q_segment, index_proj_f)
            state_query = torch.einsum("bwhk,bhekr->bwher", q_segment, state_index)
            dynamic = torch.einsum("bwher,bwhr->bwhe", state_query, index_query)
            grad_dynamic = grad_logits[:, start:end] * gamma_f[:, start:end].unsqueeze(-1)
            grad_gamma_full[:, start:end] = grad_gamma_full[:, start:end] + (
                grad_logits[:, start:end] * dynamic
            ).sum(dim=-1)
            grad_index_query = torch.einsum(
                "bwhe,bwher->bwhr",
                grad_dynamic,
                state_query,
            )
            grad_state_query = grad_dynamic.unsqueeze(-1) * index_query.unsqueeze(-2)
            grad_q[:, start:end] = grad_q[:, start:end] + torch.einsum(
                "bwhe,ek->bwhk",
                grad_logits[:, start:end],
                route_keys_f,
            ) * ctx.route_scale
            grad_q[:, start:end] = grad_q[:, start:end] + torch.einsum(
                "bwhr,kr->bwhk",
                grad_index_query,
                index_proj_f,
            )
            grad_q[:, start:end] = grad_q[:, start:end] + torch.einsum(
                "bwher,bhekr->bwhk",
                grad_state_query,
                state_index,
            )
            grad_route_keys = grad_route_keys + ctx.route_scale * torch.einsum(
                "bwhe,bwhk->ek",
                grad_logits[:, start:end],
                q_segment,
            )
            grad_index_proj = grad_index_proj + torch.einsum(
                "bwhr,bwhk->kr",
                grad_index_query,
                q_segment,
            )
            grad_state[:, start // ctx.refresh_interval, ..., :index_dim] = (
                grad_state[:, start // ctx.refresh_interval, ..., :index_dim]
                + torch.einsum("bwher,bwhk->bhekr", grad_state_query, q_segment)
            )

        if gamma.ndim == 0:
            grad_gamma = grad_gamma_full.sum().to(dtype=gamma.dtype)
        elif gamma.shape == (heads,):
            grad_gamma = grad_gamma_full.sum(dim=(0, 1)).to(dtype=gamma.dtype)
        else:
            grad_gamma = grad_gamma_full.to(dtype=gamma.dtype)
        return (
            grad_q.to(dtype=q.dtype),
            grad_state.to(dtype=boundary_states.dtype),
            grad_route_keys.to(dtype=route_keys.dtype),
            grad_index_proj.to(dtype=index_proj.dtype),
            grad_gamma,
            None,
            None,
        )


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    route_keys: torch.Tensor | None,
    index_proj: torch.Tensor | None,
    gamma: torch.Tensor | None,
    write_idx: torch.Tensor | None,
    read_idx: torch.Tensor | None,
    read_weight: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    refresh_interval: int,
    kernel_tile_size: int,
    read_topk: int,
) -> tuple[int, int, int, int, int]:
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
        raise ValueError("q and k must be [B, T, H, K], and v must be [B, T, H, V].")
    batch, length, heads, key_dim = q.shape
    if v.shape[:3] != (batch, length, heads):
        raise ValueError("v must share q's [B, T, H] dimensions.")
    if log_decay.shape != (batch, length, heads) or beta.shape != log_decay.shape:
        raise ValueError("log_decay and beta must be [B, T, H].")
    if refresh_interval < 1:
        raise ValueError("refresh_interval must be positive.")
    if kernel_tile_size < 1:
        raise ValueError("kernel_tile_size must be positive.")
    if read_topk < 1:
        raise ValueError("read_topk must be positive.")

    if route_keys is not None:
        if route_keys.ndim != 2 or route_keys.shape[-1] != key_dim:
            raise ValueError("route_keys must have shape [E, K].")
        num_experts = route_keys.shape[0]
    elif write_idx is None or read_weight is None:
        raise ValueError("route_keys is required when write routes or read weights are not fully specified.")
    else:
        route_candidates = [write_idx.reshape(-1), read_idx.reshape(-1) if read_idx is not None else None]
        max_route = max(int(values.max().item()) for values in route_candidates if values is not None)
        num_experts = max_route + 1

    if index_proj is not None and (index_proj.ndim != 2 or index_proj.shape[0] != key_dim):
        raise ValueError("index_proj must have shape [K, R].")
    index_dim = index_proj.shape[-1] if index_proj is not None else min(4, key_dim)
    if index_dim < 1 or index_dim > key_dim:
        raise ValueError("index dimension must be in [1, K].")

    if gamma is not None:
        if gamma.ndim == 0:
            pass
        elif gamma.shape == (heads,):
            pass
        elif gamma.shape == (batch, length, heads):
            pass
        else:
            raise ValueError("gamma must be scalar, [H], or [B, T, H].")

    if write_idx is not None:
        if write_idx.shape != (batch, length) or write_idx.dtype not in (torch.int32, torch.int64):
            raise ValueError("write_idx must be an integer tensor with shape [B, T].")
        if write_idx.device.type == "cpu" and (int(write_idx.min().item()) < 0 or int(write_idx.max().item()) >= num_experts):
            raise ValueError("write_idx contains an expert outside route_keys.")

    if read_idx is not None:
        if read_idx.ndim != 3 or read_idx.shape[:2] != (batch, length):
            raise ValueError("read_idx must have shape [B, T, Kr].")
        if read_idx.dtype not in (torch.int32, torch.int64):
            raise ValueError("read_idx must be an integer tensor.")
        if read_idx.shape[-1] < 1 or read_idx.shape[-1] > num_experts:
            raise ValueError("read_idx has an invalid read top-k.")
        if read_idx.device.type == "cpu" and (int(read_idx.min().item()) < 0 or int(read_idx.max().item()) >= num_experts):
            raise ValueError("read_idx contains an expert outside route_keys.")
        effective_topk = read_idx.shape[-1]
    else:
        effective_topk = read_topk
        if effective_topk > num_experts:
            raise ValueError("read_topk cannot exceed the number of experts.")

    if read_weight is not None:
        if read_idx is None or read_weight.shape != read_idx.shape:
            raise ValueError("read_weight must have the same shape as read_idx.")

    if initial_state is not None and initial_state.shape != (batch, heads, num_experts, key_dim, v.shape[-1]):
        raise ValueError("initial_state must have shape [B, H, E, K, V].")

    return batch, length, heads, num_experts, effective_topk


def _broadcast_gamma(gamma: torch.Tensor, batch: int, length: int, heads: int) -> torch.Tensor:
    gamma = gamma.float()
    if gamma.ndim == 0:
        return gamma
    if gamma.shape == (heads,):
        return gamma.view(1, 1, heads)
    if gamma.shape == (batch, length, heads):
        return gamma
    raise ValueError("gamma must be scalar, [H], or [B, T, H].")


def _boundary_read_logits(
    q: torch.Tensor,
    boundary_state: torch.Tensor,
    route_keys: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    route_scale: float,
) -> torch.Tensor:
    """Compute head-shared boundary-index logits in FP32.

    ``boundary_state`` has shape ``[B, H, E, K, V]``.  Its first ``R``
    value channels are the boundary index ``Z``.  The full state is retained
    for the subsequent content readout.
    """
    batch, length, heads, key_dim = q.shape
    del key_dim
    qf = q.float()
    state_index = boundary_state.float()[..., : index_proj.shape[-1]]
    route_keys_f = route_keys.float()
    index_proj_f = index_proj.float()
    base = torch.einsum("bthk,ek->bthe", qf, route_keys_f) * route_scale
    index_query = torch.einsum("bthk,kr->bthr", qf, index_proj_f)
    index_value = torch.einsum("bthk,bhekr->bther", qf, state_index)
    dynamic = (index_value * index_query.unsqueeze(-2)).sum(dim=-1)
    gamma_f = _broadcast_gamma(gamma, batch, length, heads)
    # The routing metadata is head-shared.  Aggregate normalized per-head
    # logits once before Top-K so the same expert IDs and weights are reused
    # by every head's full-state readout.
    return (base + gamma_f.unsqueeze(-1) * dynamic).mean(dim=2)


def _read_weights(
    q: torch.Tensor,
    boundary_state: torch.Tensor,
    read_idx: torch.Tensor,
    route_keys: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    route_scale: float,
) -> torch.Tensor:
    logits = _boundary_read_logits(q, boundary_state, route_keys, index_proj, gamma, route_scale)
    return logits.gather(dim=-1, index=read_idx.long()).softmax(dim=-1)


def _write_indices(k: torch.Tensor, route_keys: torch.Tensor) -> torch.Tensor:
    """Select one write expert per token using head-shared key matching."""
    logits = torch.einsum("bthk,ek->bthe", k.float(), route_keys.float())
    return logits.mean(dim=2).argmax(dim=-1)


def _stable_topk(logits: torch.Tensor, topk: int) -> torch.Tensor:
    """Select a deterministic Top-K entirely on the activation device."""
    expert = torch.arange(logits.shape[-1], device=logits.device, dtype=logits.dtype)
    adjusted = logits - expert.view(1, 1, -1) * torch.finfo(logits.dtype).eps
    return adjusted.topk(topk, dim=-1, sorted=True).indices


def _build_compact_events(
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build compact Boundary events with device-side route metadata.

    The fixed candidate buffer contains one write candidate and ``Kr`` read
    candidates per token.  A Triton kernel creates scalar expert-major keys,
    and the GPU stable sort plus prefix scan assigns compact event IDs.  The
    candidate event IDs provide the inverse read map without ``unique`` or a
    host-side ``searchsorted`` pass.  A write candidate has priority zero, so
    a read of the same state at the same token observes the write first.
    """
    batch, length = write_idx.shape
    read_topk = read_idx.shape[-1]
    device = write_idx.device
    total_tokens = batch * length
    total_candidates = total_tokens * (read_topk + 1)

    if write_idx.is_cuda:
        candidate_keys = torch.empty(total_candidates, device=device, dtype=torch.int64)
        _boundary_candidate_keys_kernel[(triton.cdiv(total_candidates, 256),)](
            candidate_keys,
            write_idx.reshape(-1),
            read_idx.reshape(-1),
            total_tokens,
            length,
            num_experts,
            read_topk,
            total_candidates,
            BLOCK_SIZE=256,
        )
    else:
        token_ids = torch.arange(total_tokens, device=device, dtype=torch.long)
        batch_ids = token_ids // length
        local_tokens = token_ids.remainder(length)
        write_streams = batch_ids * num_experts + write_idx.reshape(-1).long()
        write_base_keys = write_streams * length + local_tokens
        read_tokens = local_tokens[:, None].expand(-1, read_topk).reshape(-1)
        read_batches = batch_ids[:, None].expand(-1, read_topk).reshape(-1)
        read_streams = read_batches * num_experts + read_idx.reshape(-1).long()
        read_base_keys = read_streams * length + read_tokens
        write_keys = write_base_keys * (read_topk + 1)
        read_priorities = torch.arange(1, read_topk + 1, device=device, dtype=torch.long)
        read_keys = read_base_keys * (read_topk + 1) + read_priorities.repeat(total_tokens)
        candidate_keys = torch.cat((write_keys, read_keys))

    sorted_keys, sorted_candidates = torch.sort(candidate_keys, stable=True)
    base_keys = sorted_keys.div(read_topk + 1, rounding_mode="floor")
    is_new_event = torch.ones(total_candidates, device=device, dtype=torch.bool)
    is_new_event[1:] = base_keys[1:] != base_keys[:-1]
    event_ids_sorted = is_new_event.to(torch.int64).cumsum(0) - 1
    event_keys = base_keys[is_new_event]
    event_priorities = sorted_keys[is_new_event].remainder(read_topk + 1)
    event_is_write = event_priorities == 0

    candidate_event_ids = torch.empty_like(event_ids_sorted)
    candidate_event_ids.scatter_(0, sorted_candidates, event_ids_sorted)
    read_positions = candidate_event_ids[total_tokens:].contiguous()

    event_streams = event_keys.div(length, rounding_mode="floor")
    local_tokens = event_keys.remainder(length)
    event_batch_ids = event_streams.div(num_experts, rounding_mode="floor")
    event_tokens = event_batch_ids * length + local_tokens

    # Keep empty (batch, expert) streams in the cu_seqlens table.  This gives
    # the official GDN operator a fixed stream layout and keeps refresh
    # interval semantics independent from its kernel tile size.
    sequence_streams = torch.arange(batch * num_experts, device=device, dtype=torch.long)
    sequence_lengths = torch.bincount(event_streams, minlength=batch * num_experts)
    cu_seqlens = torch.cat((sequence_lengths.new_zeros(1), sequence_lengths.cumsum(0)))
    return event_tokens, event_is_write, sequence_streams, cu_seqlens, read_positions


def _build_compact_write_events(
    write_idx: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build one expert-major write stream for a boundary-state scan."""
    batch, length = write_idx.shape
    device = write_idx.device
    total_tokens = batch * length
    if write_idx.is_cuda:
        candidate_keys = torch.empty(total_tokens, device=device, dtype=torch.int64)
        _boundary_write_keys_kernel[(triton.cdiv(total_tokens, 256),)](
            candidate_keys,
            write_idx.reshape(-1),
            length,
            num_experts,
            total_tokens,
            BLOCK_SIZE=256,
        )
    else:
        token_ids = torch.arange(total_tokens, device=device, dtype=torch.long)
        batch_ids = token_ids // length
        local_tokens = token_ids.remainder(length)
        streams = batch_ids * num_experts + write_idx.reshape(-1).long()
        candidate_keys = streams * length + local_tokens

    sorted_keys, _ = torch.sort(candidate_keys, stable=True)
    event_streams = sorted_keys.div(length, rounding_mode="floor")
    local_tokens = sorted_keys.remainder(length)
    event_batch_ids = event_streams.div(num_experts, rounding_mode="floor")
    event_tokens = event_batch_ids * length + local_tokens
    event_is_write = torch.ones(event_tokens.shape, device=device, dtype=torch.bool)
    sequence_streams = torch.arange(batch * num_experts, device=device, dtype=torch.long)
    sequence_lengths = torch.bincount(event_streams, minlength=batch * num_experts)
    cu_seqlens = torch.cat((sequence_lengths.new_zeros(1), sequence_lengths.cumsum(0)))
    return event_tokens, event_is_write, sequence_streams, cu_seqlens


def _compact_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    event_tokens: torch.Tensor,
    event_is_write: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Gather event tensors while keeping all indices on the activation device."""
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    q_flat = q.reshape(batch * length, heads, key_dim)
    k_flat = k.reshape(batch * length, heads, key_dim)
    v_flat = v.reshape(batch * length, heads, value_dim)
    g_flat = log_decay.reshape(batch * length, heads)
    beta_flat = beta.reshape(batch * length, heads)
    event_q = q_flat.index_select(0, event_tokens).unsqueeze(0).contiguous()
    event_k = k_flat.index_select(0, event_tokens).unsqueeze(0).contiguous()
    event_v = v_flat.index_select(0, event_tokens).unsqueeze(0).contiguous()
    write_mask = event_is_write.to(dtype=torch.float32).unsqueeze(-1)
    event_g = g_flat.float().index_select(0, event_tokens) * write_mask
    event_beta = beta_flat.float().index_select(0, event_tokens) * write_mask
    return event_q, event_k, event_v, event_g.unsqueeze(0).contiguous(), event_beta.unsqueeze(0).contiguous()


def _compact_initial_state(
    state: torch.Tensor,
    sequence_streams: torch.Tensor,
) -> torch.Tensor:
    batch, heads, experts, key_dim, value_dim = state.shape
    flat_state = state.permute(0, 2, 1, 3, 4).reshape(batch * experts, heads, key_dim, value_dim)
    return flat_state.index_select(0, sequence_streams).contiguous()


def _restore_state(
    state: torch.Tensor,
    sequence_streams: torch.Tensor,
    compact_final: torch.Tensor,
) -> torch.Tensor:
    batch, heads, experts, key_dim, value_dim = state.shape
    flat_state = state.permute(0, 2, 1, 3, 4).reshape(batch * experts, heads, key_dim, value_dim)
    flat_state = flat_state.index_copy(0, sequence_streams, compact_final)
    return flat_state.reshape(batch, experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4).contiguous()


def _compact_window_official(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor | None,
    route_keys: torch.Tensor | None,
    index_proj: torch.Tensor | None,
    gamma: torch.Tensor | None,
    scale: float,
    kernel_tile_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a window through the official FLA WY/UT GDN forward/backward."""
    if route_keys is not None and index_proj is not None and gamma is not None and read_weight is None:
        read_weight = _read_weights(q, state, read_idx, route_keys, index_proj, gamma, scale)
    elif read_weight is None:
        raise ValueError("dynamic read routing requires route_keys, index_proj, and gamma.")

    event_tokens, event_is_write, sequence_streams, cu_seqlens, read_positions = _build_compact_events(
        write_idx, read_idx, state.shape[2]
    )
    event_q, event_k, event_v, event_g, event_beta = _compact_inputs(
        q, k, v, log_decay, beta, event_tokens, event_is_write
    )
    compact_initial = _compact_initial_state(state, sequence_streams)
    compact_output, compact_final = chunk_gated_delta_rule(
        q=event_q,
        k=event_k,
        v=event_v,
        g=event_g,
        beta=event_beta,
        scale=scale,
        initial_state=compact_initial,
        output_final_state=True,
        state_v_first=False,
        cu_seqlens=cu_seqlens,
        chunk_size=kernel_tile_size,
    )
    read_values = compact_output.squeeze(0).index_select(0, read_positions)
    batch, length = write_idx.shape
    topk = read_idx.shape[-1]
    heads = q.shape[2]
    value_dim = v.shape[-1]
    read_values = read_values.reshape(batch, length, topk, heads, value_dim)
    output = (
        read_values.float()
        * read_weight.float().unsqueeze(-1).unsqueeze(-1)
    ).sum(dim=2).to(v.dtype)
    return output, _restore_state(state, sequence_streams, compact_final)


def _compact_window_reference(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor | None,
    route_keys: torch.Tensor | None,
    index_proj: torch.Tensor | None,
    gamma: torch.Tensor | None,
    scale: float,
    kernel_tile_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Small-shape reference using the same compact event metadata."""
    if route_keys is not None and index_proj is not None and gamma is not None and read_weight is None:
        read_weight = _read_weights(q, state, read_idx, route_keys, index_proj, gamma, scale)
    elif read_weight is None:
        raise ValueError("dynamic read routing requires route_keys, index_proj, and gamma.")

    event_tokens, event_is_write, sequence_streams, cu_seqlens, read_positions = _build_compact_events(
        write_idx, read_idx, state.shape[2]
    )
    event_q, event_k, event_v, event_g, event_beta = _compact_inputs(
        q, k, v, log_decay, beta, event_tokens, event_is_write
    )
    compact_initial = _compact_initial_state(state, sequence_streams)
    compact_outputs: list[torch.Tensor] = []
    compact_finals: list[torch.Tensor] = []
    offsets = cu_seqlens.detach().cpu().tolist()
    for start, end, initial in zip(offsets[:-1], offsets[1:], compact_initial.unbind(0)):
        output, final = naive_recurrent_gated_delta_rule(
            event_q[:, start:end],
            event_k[:, start:end],
            event_v[:, start:end],
            event_beta[:, start:end],
            event_g[:, start:end],
            scale=scale,
            initial_state=initial.unsqueeze(0),
            output_final_state=True,
        )
        compact_outputs.append(output.squeeze(0))
        compact_finals.append(final.squeeze(0))
    compact_output = torch.cat(compact_outputs, dim=0)
    compact_final = torch.stack(compact_finals, dim=0)
    read_values = compact_output.index_select(0, read_positions)
    batch, length = write_idx.shape
    topk = read_idx.shape[-1]
    heads = q.shape[2]
    value_dim = v.shape[-1]
    read_values = read_values.reshape(batch, length, topk, heads, value_dim)
    output = (
        read_values.float()
        * read_weight.float().unsqueeze(-1).unsqueeze(-1)
    ).sum(dim=2).to(v.dtype)
    return output, _restore_state(state, sequence_streams, compact_final)


def _compact_write_window_official(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    scale: float,
    kernel_tile_size: int,
) -> torch.Tensor:
    """Advance only writes while collecting the state at the next boundary."""
    event_tokens, event_is_write, sequence_streams, cu_seqlens = _build_compact_write_events(
        write_idx, state.shape[2]
    )
    event_q, event_k, event_v, event_g, event_beta = _compact_inputs(
        q, k, v, log_decay, beta, event_tokens, event_is_write
    )
    compact_initial = _compact_initial_state(state, sequence_streams)
    _, compact_final = chunk_gated_delta_rule(
        q=event_q,
        k=event_k,
        v=event_v,
        g=event_g,
        beta=event_beta,
        scale=scale,
        initial_state=compact_initial,
        output_final_state=True,
        state_v_first=False,
        cu_seqlens=cu_seqlens,
        chunk_size=kernel_tile_size,
    )
    return _restore_state(state, sequence_streams, compact_final)


def _compact_write_window_reference(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """CPU/reference counterpart of the write-only boundary scan."""
    event_tokens, event_is_write, sequence_streams, cu_seqlens = _build_compact_write_events(
        write_idx, state.shape[2]
    )
    event_q, event_k, event_v, event_g, event_beta = _compact_inputs(
        q, k, v, log_decay, beta, event_tokens, event_is_write
    )
    compact_initial = _compact_initial_state(state, sequence_streams)
    offsets = cu_seqlens.detach().cpu().tolist()
    compact_finals: list[torch.Tensor] = []
    for start, end, initial in zip(offsets[:-1], offsets[1:], compact_initial.unbind(0)):
        _, final = naive_recurrent_gated_delta_rule(
            event_q[:, start:end],
            event_k[:, start:end],
            event_v[:, start:end],
            event_beta[:, start:end],
            event_g[:, start:end],
            scale=scale,
            initial_state=initial.unsqueeze(0),
            output_final_state=True,
        )
        compact_finals.append(final.squeeze(0))
    compact_final = torch.stack(compact_finals, dim=0)
    return _restore_state(state, sequence_streams, compact_final)


def _boundary_read_logits_batched(
    q: torch.Tensor,
    boundary_states: torch.Tensor,
    route_keys: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    route_scale: float,
    refresh_interval: int,
) -> torch.Tensor:
    """Compute token routes from boundary checkpoints in bounded segments.

    The previous implementation gathered every token's boundary state before
    forming the dynamic score.  Segmenting by refresh window keeps the same
    pre-write boundary semantics while bounding the temporary index tensor by
    ``refresh_interval`` instead of the full sequence length.
    """
    batch, length, heads, _ = q.shape
    key_dim = q.shape[-1]
    index_dim = index_proj.shape[-1]
    if (
        q.is_cuda
        and boundary_states.is_cuda
        and not torch.is_grad_enabled()
        and key_dim <= 128
        and index_dim <= 32
        and index_dim > 0
    ):
        # This diagnostic kernel writes route logits directly and therefore
        # does not provide autograd adjoints for q, route_keys, index_proj, or
        # gamma.  Keep it out of every training path until a backward kernel
        # is implemented.  The differentiable segmented PyTorch path below
        # remains the formal route implementation.
        block_k = 1 << (key_dim - 1).bit_length()
        block_r = 1 << (index_dim - 1).bit_length()
        state_index = boundary_states[..., :index_dim].float().contiguous()
        route_keys_f = route_keys.float().contiguous()
        index_proj_f = index_proj.float().contiguous()
        gamma_f = _broadcast_gamma(gamma, batch, length, heads).expand(batch, length, heads).contiguous()
        route_logits = torch.empty(
            batch,
            length,
            route_keys.shape[0],
            device=q.device,
            dtype=torch.float32,
        )
        _boundary_route_logits_kernel[(batch * length * route_keys.shape[0],)](
            q.contiguous(),
            state_index,
            route_keys_f,
            index_proj_f,
            gamma_f,
            route_logits,
            length,
            state_index.shape[1],
            refresh_interval,
            route_keys.shape[0],
            key_dim,
            index_dim,
            route_scale,
            BLOCK_K=block_k,
            BLOCK_R=block_r,
            NUM_HEADS=heads,
            num_warps=4,
            num_stages=2,
        )
        return route_logits

    qf = q.float()
    route_keys_f = route_keys.float()
    index_proj_f = index_proj.float()
    gamma_f = _broadcast_gamma(gamma, batch, length, heads)
    # Keep the differentiable training path segmented through the final
    # [B, window, E] logits.  The previous implementation materialized both
    # a full-sequence base score and a [B, window, H, E, R] index_value for
    # every window before multiplying by index_query.  Contracting the three
    # operands directly preserves the exact score while avoiding that
    # E-by-R temporary and the full-sequence [B, T, H, R] query tensor.
    score_segments: list[torch.Tensor] = []
    # Batch eight refresh windows per launch. This bounds the temporary index
    # state to 512 tokens at the production refresh interval while reducing
    # the Python/Einsum launch count from 64 to 8 for T4096.
    route_segment_size = refresh_interval * 8
    for start in range(0, length, route_segment_size):
        end = min(start + route_segment_size, length)
        q_segment = qf[:, start:end]
        boundary_start = start // refresh_interval
        boundary_ids = (
            torch.arange(start, end, device=q.device, dtype=torch.long) // refresh_interval
        ) - boundary_start
        state_index = boundary_states[:, boundary_start:].index_select(1, boundary_ids).float()
        state_index = state_index[..., : index_proj.shape[-1]]
        index_query = torch.einsum("bthk,kr->bthr", q_segment, index_proj_f)
        base = torch.einsum("bthk,ek->bthe", q_segment, route_keys_f) * route_scale
        dynamic = torch.einsum(
            "bthk,bthekr,bthr->bthe",
            q_segment,
            state_index,
            index_query,
        )
        score_segments.append(
            (base + gamma_f[:, start:end].unsqueeze(-1) * dynamic).mean(dim=2)
        )
    return torch.cat(score_segments, dim=1)


def _build_dynamic_boundary_metadata(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    route_keys: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    refresh_interval: int,
    read_topk: int,
    scale: float,
    kernel_tile_size: int,
    use_official: bool,
    use_checkpoint: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scan boundary states, then build all dynamic read metadata in one pass.

    The boundary state itself is inherently sequential across refresh windows.
    Only the write-only scan retains that dependency.  Once its checkpoints are
    available, index scoring, Top-K, and read weights are generated over the
    complete sequence and the caller can use one sparse read/write dispatch.
    """
    boundary_states: list[torch.Tensor] = []
    boundary_indices = range(0, q.shape[1], refresh_interval)
    index_channels = index_proj.shape[-1]
    for start in boundary_indices:
        end = min(start + refresh_interval, q.shape[1])
        # Dynamic route scoring only reads the projected index channels. Keep
        # this compact checkpoint in the autograd graph and recompute/gather
        # the full value State in the later sparse read transition.
        boundary_states.append(state[..., :index_channels])
        q_window = q[:, start:end]
        k_window = k[:, start:end]
        v_window = v[:, start:end]
        log_decay_window = log_decay[:, start:end]
        beta_window = beta[:, start:end]
        write_window = write_idx[:, start:end]

        def write_step(current_state, q_value, k_value, v_value, decay_value, beta_value, write_value):
            if use_official:
                return _compact_write_window_official(
                    current_state,
                    q_value,
                    k_value,
                    v_value,
                    decay_value,
                    beta_value,
                    write_value,
                    scale,
                    kernel_tile_size,
                )
            return _compact_write_window_reference(
                current_state,
                q_value,
                k_value,
                v_value,
                decay_value,
                beta_value,
                write_value,
                scale,
            )

        if use_checkpoint and torch.is_grad_enabled():
            state = checkpoint(
                write_step,
                state,
                q_window,
                k_window,
                v_window,
                log_decay_window,
                beta_window,
                write_window,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            # Checkpointing controls activation storage and recomputation.
            # It must not disable the differentiable boundary-state path when
            # the caller deliberately requests a non-checkpointed reference.
            # Inference callers use an outer no_grad context instead.
            state = write_step(
                state,
                q_window,
                k_window,
                v_window,
                log_decay_window,
                beta_window,
                write_window,
            )
    boundary_states_tensor = torch.stack(boundary_states, dim=1)
    with torch.no_grad():
        route_logits = _boundary_read_logits_batched(
            q,
            boundary_states_tensor.detach(),
            route_keys,
            index_proj,
            gamma,
            scale,
            refresh_interval,
        )
        read_idx = _stable_topk(route_logits, read_topk)
    route_logits = _boundary_read_logits_batched(
        q,
        boundary_states_tensor,
        route_keys,
        index_proj,
        gamma,
        scale,
        refresh_interval,
    )
    read_weight = route_logits.gather(dim=-1, index=read_idx).softmax(dim=-1)
    return boundary_states_tensor, read_idx, read_weight


def _boundary_window(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor | None,
    route_keys: torch.Tensor | None,
    index_proj: torch.Tensor | None,
    gamma: torch.Tensor | None,
    scale: float,
    kernel_tile_size: int,
    use_official: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if use_official:
        return _compact_window_official(
            state, q, k, v, log_decay, beta, write_idx, read_idx, read_weight,
            route_keys, index_proj, gamma, scale, kernel_tile_size,
        )
    return _compact_window_reference(
        state, q, k, v, log_decay, beta, write_idx, read_idx, read_weight,
        route_keys, index_proj, gamma, scale, kernel_tile_size,
    )


def _boundary_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    route_keys: torch.Tensor | None,
    index_proj: torch.Tensor | None,
    gamma: torch.Tensor | None,
    refresh_interval: int,
    kernel_tile_size: int,
    read_topk: int,
    write_idx: torch.Tensor | None,
    read_idx: torch.Tensor | None,
    read_weight: torch.Tensor | None,
    scale: float | None,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    return_metadata: bool,
    use_checkpoint: bool,
    prefer_official: bool,
    full_sequence: bool | None,
    index_only_scan: bool,
) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    batch, length, heads, num_experts, effective_topk = _validate_inputs(
        q,
        k,
        v,
        log_decay,
        beta,
        route_keys,
        index_proj,
        gamma,
        write_idx,
        read_idx,
        read_weight,
        initial_state,
        refresh_interval,
        kernel_tile_size,
        read_topk,
    )
    key_dim = q.shape[-1]
    value_dim = v.shape[-1]
    route_keys_f = route_keys.float() if route_keys is not None else None
    if index_proj is None and route_keys is not None:
        index_proj = torch.eye(key_dim, min(4, key_dim), device=q.device, dtype=torch.float32)
    if gamma is None and route_keys is not None and read_weight is None:
        gamma = q.new_tensor(0.25, dtype=torch.float32)
    if scale is None:
        scale = key_dim**-0.5

    if write_idx is None:
        if route_keys_f is None:
            raise ValueError("route_keys is required to derive write_idx.")
        write_idx = _write_indices(k, route_keys_f)
    else:
        write_idx = write_idx.to(device=q.device, dtype=torch.long)

    if read_idx is not None:
        read_idx = read_idx.to(device=q.device, dtype=torch.long)
    if read_weight is not None:
        read_weight = read_weight.to(device=q.device)

    if initial_state is None:
        state = torch.zeros(batch, heads, num_experts, key_dim, value_dim, device=q.device, dtype=torch.float32)
    else:
        state = initial_state.float()

    use_official = prefer_official and q.device.type == "cuda" and kernel_tile_size in (16, 32, 64)

    # A dynamic boundary route cannot know a future boundary state before the
    # preceding writes have been applied.  Scan those writes once per boundary,
    # batch all route generation over the resulting checkpoints, and perform the
    # actual sparse read/write transition once over the complete sequence.
    use_batched_dynamic = (
        full_sequence is not False
        and read_idx is None
        and read_weight is None
        and route_keys_f is not None
        and index_proj is not None
        and gamma is not None
    )
    if use_batched_dynamic:
        initial_boundary_state = state
        if index_only_scan:
            from fla.ops.state_moe.boundary_index_only import boundary_index_only_scan

            boundary_states_tensor = boundary_index_only_scan(
                q,
                k,
                v,
                log_decay,
                beta,
                write_idx,
                num_experts=num_experts,
                index_dim=index_proj.shape[-1],
                refresh_interval=refresh_interval,
                kernel_tile_size=kernel_tile_size,
                initial_state=state[..., : index_proj.shape[-1]],
                use_official=use_official,
            )
            route_logits = _boundary_read_logits_batched(
                q,
                boundary_states_tensor,
                route_keys_f,
                index_proj,
                gamma,
                scale,
                refresh_interval,
            )
            with torch.no_grad():
                dynamic_read_idx = _stable_topk(route_logits, effective_topk)
            route_logits = _boundary_read_logits_batched(
                q,
                boundary_states_tensor,
                route_keys_f,
                index_proj,
                gamma,
                scale,
                refresh_interval,
            )
            dynamic_read_weight = route_logits.gather(-1, dynamic_read_idx).softmax(dim=-1)
        else:
            boundary_states_tensor, dynamic_read_idx, dynamic_read_weight = _build_dynamic_boundary_metadata(
                state,
                q,
                k,
                v,
                log_decay,
                beta,
                write_idx,
                route_keys_f,
                index_proj,
                gamma,
                refresh_interval,
                effective_topk,
                scale,
                kernel_tile_size,
                use_official,
                use_checkpoint,
            )
        output, state = _boundary_window(
            initial_boundary_state,
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            dynamic_read_idx,
            dynamic_read_weight,
            route_keys_f,
            index_proj,
            gamma,
            scale,
            kernel_tile_size,
            use_official,
        )
        final_state = state.to(v.dtype) if output_final_state else None
        if not return_metadata:
            return output, final_state
        metadata = {
            "refresh_interval": refresh_interval,
            "kernel_tile_size": kernel_tile_size,
            "boundary_indices": torch.arange(
                0, length, refresh_interval, device=q.device, dtype=torch.int32
            ),
            "boundary_checkpoints": boundary_states_tensor,
            "write_idx": write_idx.detach(),
            "read_idx": dynamic_read_idx.detach(),
            "read_weight": dynamic_read_weight.detach(),
            "dispatch_path": (
                "index_only_boundary_scan+full_sequence_sparse_read"
                if index_only_scan
                else "write_only_boundary_scan+full_sequence_sparse_read"
            ),
        }
        return output, final_state, metadata

    # With explicit route metadata, write and read events are already fixed
    # before the transition runs.  The state recurrence is then equivalent to
    # one compact expert-major sequence, so all refresh windows can share a
    # single official GDN dispatch.  Dynamic boundary routing still needs the
    # window loop because its read indices depend on each boundary state.
    use_full_sequence = (
        full_sequence is not False
        and not return_metadata
        and read_idx is not None
        and read_weight is not None
    )
    if use_full_sequence:
        output, state = _boundary_window(
            state,
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            read_idx,
            read_weight,
            route_keys_f,
            index_proj,
            gamma,
            scale,
            kernel_tile_size,
            prefer_official and q.device.type == "cuda" and kernel_tile_size in (16, 32, 64),
        )
        final_state = state.to(v.dtype) if output_final_state else None
        return output, final_state

    boundary_states: list[torch.Tensor] = []
    segment_read_indices: list[torch.Tensor] = []
    segment_read_weights: list[torch.Tensor] = []
    outputs: list[torch.Tensor] = []
    boundary_indices = list(range(0, length, refresh_interval))
    for start in boundary_indices:
        end = min(start + refresh_interval, length)
        boundary_state = state
        boundary_states.append(boundary_state)
        q_segment = q[:, start:end]
        if read_idx is None:
            if route_keys_f is None or index_proj is None or gamma is None:
                raise ValueError("dynamic read routing requires route_keys, index_proj, and gamma.")
            with torch.no_grad():
                route_logits = _boundary_read_logits(
                    q_segment,
                    boundary_state,
                    route_keys_f,
                    index_proj,
                    gamma[:, start:end] if gamma.ndim == 3 else gamma,
                    scale,
                )
                segment_read_idx = _stable_topk(route_logits, effective_topk)
        else:
            segment_read_idx = read_idx[:, start:end]
        segment_read_indices.append(segment_read_idx)

        segment_read_weight = None if read_weight is None else read_weight[:, start:end]
        if segment_read_weight is None:
            with torch.no_grad():
                segment_read_weights.append(
                    _read_weights(
                        q_segment,
                        boundary_state,
                        segment_read_idx,
                        route_keys_f,
                        index_proj,
                        gamma[:, start:end] if gamma is not None and gamma.ndim == 3 else gamma,
                        scale,
                    )
                )
        else:
            segment_read_weights.append(segment_read_weight.detach())

        segment_args = (
            state,
            q_segment,
            k[:, start:end],
            v[:, start:end],
            log_decay[:, start:end],
            beta[:, start:end],
            write_idx[:, start:end],
            segment_read_idx,
            segment_read_weight,
            route_keys_f,
            index_proj,
            gamma[:, start:end] if gamma is not None and gamma.ndim == 3 else gamma,
            scale,
            kernel_tile_size,
        )
        has_grad_input = any(
            isinstance(argument, torch.Tensor) and argument.requires_grad
            for argument in segment_args
        )
        if use_checkpoint and torch.is_grad_enabled() and has_grad_input:
            segment_output, state = checkpoint(
                _boundary_window,
                *segment_args,
                use_official,
                use_reentrant=True,
                preserve_rng_state=False,
            )
        else:
            segment_output, state = _boundary_window(*segment_args, use_official)
        outputs.append(segment_output)

    output = torch.cat(outputs, dim=1)
    final_state = state.to(v.dtype) if output_final_state else None
    if not return_metadata:
        return output, final_state

    metadata = {
        "refresh_interval": refresh_interval,
        "kernel_tile_size": kernel_tile_size,
        "boundary_indices": torch.tensor(boundary_indices, device=q.device, dtype=torch.int32),
        "boundary_checkpoints": torch.stack([checkpoint_state.detach() for checkpoint_state in boundary_states], dim=1),
        "write_idx": write_idx.detach(),
        "read_idx": torch.cat(segment_read_indices, dim=1).detach(),
        "read_weight": torch.cat(segment_read_weights, dim=1).detach(),
    }
    return output, final_state, metadata


def state_moe_boundary_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    route_keys: torch.Tensor | None = None,
    *,
    index_proj: torch.Tensor | None = None,
    gamma: torch.Tensor | None = None,
    refresh_interval: int = 64,
    kernel_tile_size: int = 64,
    read_topk: int = 2,
    write_idx: torch.Tensor | None = None,
    read_idx: torch.Tensor | None = None,
    read_weight: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    return_metadata: bool = False,
    full_sequence: bool | None = None,
    index_only_scan: bool = False,
):
    """Differentiable reference without activation checkpointing.

    Explicit route metadata uses one full-sequence transition by default.
    ``full_sequence=False`` retains the refresh-window execution for
    comparisons and checkpoint metadata tests.
    """
    return _boundary_impl(
        q,
        k,
        v,
        log_decay,
        beta,
        route_keys,
        index_proj,
        gamma,
        refresh_interval,
        kernel_tile_size,
        read_topk,
        write_idx,
        read_idx,
        read_weight,
        scale,
        initial_state,
        output_final_state,
        return_metadata,
        use_checkpoint=False,
        prefer_official=False,
        full_sequence=full_sequence,
        index_only_scan=index_only_scan,
    )


def state_moe_boundary(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    route_keys: torch.Tensor | None = None,
    *,
    index_proj: torch.Tensor | None = None,
    gamma: torch.Tensor | None = None,
    refresh_interval: int = 64,
    kernel_tile_size: int = 64,
    read_topk: int = 2,
    write_idx: torch.Tensor | None = None,
    read_idx: torch.Tensor | None = None,
    read_weight: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    return_metadata: bool = False,
    full_sequence: bool | None = None,
    index_only_scan: bool = False,
):
    """Boundary-index State MoE with checkpointed backward recomputation.

    Explicit route metadata uses one full-sequence transition by default.
    Dynamic boundary routing keeps the refresh-window path.
    """
    return _boundary_impl(
        q,
        k,
        v,
        log_decay,
        beta,
        route_keys,
        index_proj,
        gamma,
        refresh_interval,
        kernel_tile_size,
        read_topk,
        write_idx,
        read_idx,
        read_weight,
        scale,
        initial_state,
        output_final_state,
        return_metadata,
        use_checkpoint=True,
        prefer_official=True,
        full_sequence=full_sequence,
        index_only_scan=index_only_scan,
    )


__all__ = ["state_moe_boundary", "state_moe_boundary_ref"]
