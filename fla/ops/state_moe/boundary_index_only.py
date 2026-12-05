# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Index-only Boundary scan prototype for the Round 1 refinement.

The prototype carries ``Z = S[..., :index_dim]`` through the write-only
boundary scan.  It reuses the existing compact write metadata and official
GDN chunk transition, while keeping the content value RHS out of this scan.
It is an isolated research path until its backward and production benchmark
gates pass.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule import naive_recurrent_gated_delta_rule
from fla.ops.state_moe.boundary import (
    _build_compact_write_events,
    _compact_initial_state,
    _compact_inputs,
    _restore_state,
)


@triton.jit
def _index_write_checkpoint_kernel(
    event_k_ptr,
    event_v_ptr,
    event_g_ptr,
    event_beta_ptr,
    event_tokens_ptr,
    cu_seqlens_ptr,
    initial_state_ptr,
    checkpoint_ptr,
    valid_ptr,
    event_count,
    sequence_length,
    heads,
    key_dim,
    index_dim,
    refresh_interval,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    MAX_EVENTS: tl.constexpr,
    NUM_BOUNDARIES: tl.constexpr,
    NUM_HEADS: tl.constexpr,
):
    """Scan all compact write events once and save only boundary Z states."""
    pid = tl.program_id(0).to(tl.int64)
    head = pid % heads
    stream = pid // heads
    stream_start = tl.load(cu_seqlens_ptr + stream).to(tl.int64)
    stream_end = tl.load(cu_seqlens_ptr + stream + 1).to(tl.int64)
    stream_length = stream_end - stream_start
    key_offsets = tl.arange(0, BLOCK_K)
    rank_offsets = tl.arange(0, BLOCK_R)
    key_mask = key_offsets < key_dim
    rank_mask = rank_offsets < index_dim
    initial_base = (stream * heads + head) * key_dim * index_dim
    state = tl.load(
        initial_state_ptr + initial_base + key_offsets[:, None] * index_dim + rank_offsets[None, :],
        mask=key_mask[:, None] & rank_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    last_boundary = tl.full((), -1, tl.int64)

    for event in range(MAX_EVENTS):
        active = event < stream_length
        event_id = stream_start + event
        # Empty expert streams are valid after Top-1 routing collapse.  Their
        # ``stream_start`` equals the end of the compact event buffer, so it
        # is not a valid fallback pointer for inactive loop lanes.  Keep the
        # fallback inside the buffer and mask all event-dependent arithmetic.
        fallback_event = tl.where(stream_length > 0, stream_start, 0)
        fallback_event = tl.minimum(fallback_event, event_count - 1)
        safe_event_id = tl.where(active, event_id, fallback_event)
        event_token = tl.load(event_tokens_ptr + safe_event_id).to(tl.int64)
        local_token = event_token % sequence_length
        current_boundary = local_token // refresh_interval
        current_boundary = tl.minimum(current_boundary, NUM_BOUNDARIES - 1)
        safe_boundary = tl.where(active, current_boundary, -1)
        # Only the first event in a boundary can introduce a new checkpoint.
        # Empty boundaries are filled from the next valid checkpoint by a
        # reverse prefix operation after this compact event scan.  This avoids
        # the previous event-by-boundary nested loop.
        save = active & (current_boundary > last_boundary)
        checkpoint_base = ((stream * (NUM_BOUNDARIES + 1) + current_boundary) * heads + head) * key_dim * index_dim
        tl.store(
            checkpoint_ptr + checkpoint_base + key_offsets[:, None] * index_dim + rank_offsets[None, :],
            state,
            mask=save & key_mask[:, None] & rank_mask[None, :],
        )
        valid_base = (stream * (NUM_BOUNDARIES + 1) + current_boundary) * heads + head
        tl.store(valid_ptr + valid_base, 1, mask=save)

        k_base = (safe_event_id * heads + head) * key_dim
        v_base = (safe_event_id * heads + head) * index_dim
        k_value = tl.load(event_k_ptr + k_base + key_offsets, mask=key_mask & active, other=0.0).to(tl.float32)
        v_value = tl.load(event_v_ptr + v_base + rank_offsets, mask=rank_mask & active, other=0.0).to(tl.float32)
        g_value = tl.load(event_g_ptr + safe_event_id * heads + head).to(tl.float32)
        beta_value = tl.load(event_beta_ptr + safe_event_id * heads + head).to(tl.float32)
        decay = tl.where(active, tl.exp(g_value), 1.0)
        decayed = state * decay
        correction = tl.sum(k_value[:, None] * decayed, axis=0)
        update = tl.where(active, beta_value * (v_value - correction), 0.0)
        updated = decayed + k_value[:, None] * update[None, :]
        state = tl.where(active, updated, state)
        last_boundary = tl.where(active, safe_boundary, last_boundary)

    final_base = ((stream * (NUM_BOUNDARIES + 1) + NUM_BOUNDARIES) * heads + head) * key_dim * index_dim
    tl.store(
        checkpoint_ptr + final_base + key_offsets[:, None] * index_dim + rank_offsets[None, :],
        state,
        mask=key_mask[:, None] & rank_mask[None, :],
    )
    final_valid_base = (stream * (NUM_BOUNDARIES + 1) + NUM_BOUNDARIES) * heads + head
    tl.store(valid_ptr + final_valid_base, 1)


def _boundary_index_only_scan_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    *,
    num_experts: int,
    index_dim: int,
    refresh_interval: int,
    kernel_tile_size: int,
    state: torch.Tensor,
) -> torch.Tensor:
    batch, length, heads, key_dim = q.shape
    event_tokens, event_is_write, streams, cu_seqlens = _build_compact_write_events(
        write_idx,
        num_experts,
    )
    event_q, event_k, event_v, event_g, event_beta = _compact_inputs(
        q,
        k,
        v[..., :index_dim],
        log_decay,
        beta,
        event_tokens,
        event_is_write,
    )
    del event_q
    compact_initial = _compact_initial_state(state, streams).contiguous()
    num_boundaries = (length + refresh_interval - 1) // refresh_interval
    # Bound the compact scan by the longest actual expert stream.  The prior
    # kernel used ``length`` for every stream, which reintroduced E-fold
    # padded recurrence after the event compaction step.
    max_events = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
    checkpoints = torch.empty(
        batch * num_experts,
        num_boundaries + 1,
        heads,
        key_dim,
        index_dim,
        device=q.device,
        dtype=torch.float32,
    )
    valid = torch.zeros(
        batch * num_experts,
        num_boundaries + 1,
        heads,
        device=q.device,
        dtype=torch.bool,
    )
    block_k = 1 << (key_dim - 1).bit_length()
    block_r = 1 << (index_dim - 1).bit_length()
    _index_write_checkpoint_kernel[(batch * num_experts * heads,)](
        event_k,
        event_v,
        event_g,
        event_beta,
        event_tokens,
        cu_seqlens,
        compact_initial,
        checkpoints,
        valid,
        event_tokens.numel(),
        length,
        heads,
        key_dim,
        index_dim,
        refresh_interval,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        MAX_EVENTS=max_events,
        NUM_BOUNDARIES=num_boundaries,
        NUM_HEADS=heads,
        num_warps=4,
        num_stages=2,
    )
    boundary_ids = torch.arange(num_boundaries + 1, device=q.device, dtype=torch.long).view(1, -1, 1)
    boundary_ids = boundary_ids.expand(batch * num_experts, -1, heads)
    sentinel = torch.full_like(boundary_ids, num_boundaries + 1)
    next_valid = torch.where(valid, boundary_ids, sentinel)
    next_valid = torch.cummin(next_valid.flip(1), dim=1).values.flip(1)
    gather_index = next_valid.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, key_dim, index_dim)
    checkpoints = torch.gather(checkpoints, dim=1, index=gather_index)
    return checkpoints[:, :num_boundaries].reshape(batch, num_experts, num_boundaries, heads, key_dim, index_dim).permute(
        0, 2, 3, 1, 4, 5
    ).contiguous()


def _boundary_index_only_scan_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    *,
    num_experts: int,
    index_dim: int,
    refresh_interval: int,
    kernel_tile_size: int,
    state: torch.Tensor,
    use_official: bool,
) -> torch.Tensor:
    """Differentiable reference scan used by the prototype backward."""
    batch, length, heads, key_dim = q.shape
    boundary_states: list[torch.Tensor] = []
    for start in range(0, length, refresh_interval):
        end = min(start + refresh_interval, length)
        boundary_states.append(state)
        window_write = write_idx[:, start:end]
        event_tokens, event_is_write, streams, cu_seqlens = _build_compact_write_events(
            window_write,
            num_experts,
        )
        event_q, event_k, event_v, event_g, event_beta = _compact_inputs(
            q[:, start:end],
            k[:, start:end],
            v[:, start:end, :, :index_dim],
            log_decay[:, start:end],
            beta[:, start:end],
            event_tokens,
            event_is_write,
        )
        compact_initial = _compact_initial_state(state, streams)
        official = use_official and q.device.type == "cuda" and kernel_tile_size in (16, 32, 64)
        if official:
            _, compact_final = chunk_gated_delta_rule(
                q=event_q,
                k=event_k,
                v=event_v,
                g=event_g,
                beta=event_beta,
                scale=key_dim**-0.5,
                initial_state=compact_initial,
                output_final_state=True,
                state_v_first=False,
                cu_seqlens=cu_seqlens,
                chunk_size=kernel_tile_size,
            )
        else:
            offsets = cu_seqlens.detach().cpu().tolist()
            finals: list[torch.Tensor] = []
            for stream_start, stream_end, initial in zip(
                offsets[:-1], offsets[1:], compact_initial.unbind(0)
            ):
                _, final = naive_recurrent_gated_delta_rule(
                    event_q[:, stream_start:stream_end],
                    event_k[:, stream_start:stream_end],
                    event_v[:, stream_start:stream_end],
                    event_beta[:, stream_start:stream_end],
                    event_g[:, stream_start:stream_end],
                    scale=key_dim**-0.5,
                    initial_state=initial.unsqueeze(0),
                    output_final_state=True,
                )
                finals.append(final.squeeze(0))
            compact_final = torch.stack(finals, dim=0)
        state = _restore_state(state, streams, compact_final)
    return torch.stack(boundary_states, dim=1)


class _IndexOnlyScanCheckpoint(torch.autograd.Function):
    """Fast Triton forward with a differentiable recompute prototype backward."""

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        log_decay,
        beta,
        write_idx,
        state,
        num_experts,
        index_dim,
        refresh_interval,
        kernel_tile_size,
    ):
        ctx.save_for_backward(q, k, v, log_decay, beta, write_idx, state)
        ctx.num_experts = num_experts
        ctx.index_dim = index_dim
        ctx.refresh_interval = refresh_interval
        ctx.kernel_tile_size = kernel_tile_size
        with torch.no_grad():
            output = _boundary_index_only_scan_triton(
                q,
                k,
                v,
                log_decay,
                beta,
                write_idx,
                num_experts=num_experts,
                index_dim=index_dim,
                refresh_interval=refresh_interval,
                kernel_tile_size=kernel_tile_size,
                state=state,
            )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        saved = ctx.saved_tensors
        recomputed = []
        differentiable = []
        for position, tensor in enumerate(saved):
            value = tensor.detach()
            if tensor.is_floating_point() or tensor.is_complex():
                value.requires_grad_(tensor.requires_grad)
            recomputed.append(value)
            if value.requires_grad:
                differentiable.append(position)
        with torch.enable_grad():
            output = _boundary_index_only_scan_reference(
                *recomputed[:6],
                num_experts=ctx.num_experts,
                index_dim=ctx.index_dim,
                refresh_interval=ctx.refresh_interval,
                kernel_tile_size=ctx.kernel_tile_size,
                state=recomputed[6],
                use_official=True,
            )
            targets = [recomputed[position] for position in differentiable]
            gradients = torch.autograd.grad(
                output,
                targets,
                grad_output,
                allow_unused=True,
            )
        result = [None] * 11
        for position, gradient in zip(differentiable, gradients):
            result[position] = gradient
        return tuple(result)


def boundary_index_only_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    *,
    num_experts: int,
    index_dim: int = 4,
    refresh_interval: int = 64,
    kernel_tile_size: int = 64,
    initial_state: torch.Tensor | None = None,
    use_official: bool = True,
) -> torch.Tensor:
    """Return differentiable index-channel states at refresh boundaries.

    Args use the training layout ``q/k [B,T,H,K]``, ``v [B,T,H,V]``, and
    ``write_idx [B,T]``.  The returned tensor has shape
    ``[B, num_boundaries, H, E, K, index_dim]``.  Boundary states use the
    pre-write convention of B, so the first checkpoint is the initial state.
    """
    if q.ndim != 4 or k.shape != q.shape or v.shape[:3] != q.shape[:3]:
        raise ValueError("q/k must be [B,T,H,K] and v must share [B,T,H].")
    batch, length, heads, key_dim = q.shape
    if log_decay.shape != (batch, length, heads) or beta.shape != log_decay.shape:
        raise ValueError("log_decay and beta must be [B,T,H].")
    if write_idx.shape != (batch, length):
        raise ValueError("write_idx must be [B,T].")
    if index_dim < 1 or index_dim > v.shape[-1]:
        raise ValueError("index_dim must be in [1, value_dim].")
    if refresh_interval < 1 or kernel_tile_size < 1:
        raise ValueError("refresh_interval and kernel_tile_size must be positive.")
    if initial_state is None:
        state = torch.zeros(
            batch,
            heads,
            num_experts,
            key_dim,
            index_dim,
            device=q.device,
            dtype=torch.float32,
        )
    else:
        expected = (batch, heads, num_experts, key_dim, index_dim)
        if initial_state.shape != expected:
            raise ValueError(f"initial_state must have shape {expected}.")
        state = initial_state.float()

    official_scan = (
        use_official
        and q.is_cuda
        and not torch.is_grad_enabled()
        and kernel_tile_size in (16, 32, 64)
        and key_dim <= 128
        and index_dim <= 32
    )
    if official_scan:
        return _boundary_index_only_scan_triton(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=num_experts,
            index_dim=index_dim,
            refresh_interval=refresh_interval,
            kernel_tile_size=kernel_tile_size,
            state=state,
        )
    if (
        use_official
        and q.is_cuda
        and torch.is_grad_enabled()
        and any(t.requires_grad for t in (q, k, v, log_decay, beta, state))
        and key_dim <= 128
        and index_dim <= 32
    ):
        return _IndexOnlyScanCheckpoint.apply(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            state,
            num_experts,
            index_dim,
            refresh_interval,
            kernel_tile_size,
        )

    boundary_states: list[torch.Tensor] = []
    for start in range(0, length, refresh_interval):
        end = min(start + refresh_interval, length)
        boundary_states.append(state)
        window_write = write_idx[:, start:end]
        event_tokens, event_is_write, streams, cu_seqlens = _build_compact_write_events(
            window_write,
            num_experts,
        )
        event_q, event_k, event_v, event_g, event_beta = _compact_inputs(
            q[:, start:end],
            k[:, start:end],
            v[:, start:end, :, :index_dim],
            log_decay[:, start:end],
            beta[:, start:end],
            event_tokens,
            event_is_write,
        )
        compact_initial = _compact_initial_state(state, streams)
        official = use_official and q.device.type == "cuda" and kernel_tile_size in (16, 32, 64)
        if official:
            _, compact_final = chunk_gated_delta_rule(
                q=event_q,
                k=event_k,
                v=event_v,
                g=event_g,
                beta=event_beta,
                scale=key_dim**-0.5,
                initial_state=compact_initial,
                output_final_state=True,
                state_v_first=False,
                cu_seqlens=cu_seqlens,
                chunk_size=kernel_tile_size,
            )
        else:
            offsets = cu_seqlens.detach().cpu().tolist()
            finals: list[torch.Tensor] = []
            for stream_start, stream_end, initial in zip(
                offsets[:-1], offsets[1:], compact_initial.unbind(0)
            ):
                _, final = naive_recurrent_gated_delta_rule(
                    event_q[:, stream_start:stream_end],
                    event_k[:, stream_start:stream_end],
                    event_v[:, stream_start:stream_end],
                    event_beta[:, stream_start:stream_end],
                    event_g[:, stream_start:stream_end],
                    scale=key_dim**-0.5,
                    initial_state=initial.unsqueeze(0),
                    output_final_state=True,
                )
                finals.append(final.squeeze(0))
            compact_final = torch.stack(finals, dim=0)
        state = _restore_state(state, streams, compact_final)

    return torch.stack(boundary_states, dim=1)


__all__ = ["boundary_index_only_scan"]
