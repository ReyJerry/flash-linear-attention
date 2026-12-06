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
from fla.ops.state_moe.static_chunk import static_state_moe_write_only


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


def _boundary_index_only_scan_chunkwise_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    state: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    num_experts: int,
    index_dim: int,
    refresh_interval: int,
    kernel_tile_size: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Propagate boundary-state gradients through one official GDN stream.

    A boundary checkpoint gradient ``dS[b, e]`` is represented by one
    read-only probe per value column at the beginning of boundary ``b``.
    Probe ``r`` uses ``dS[b, e][..., r]`` as its K-dimensional query and
    receives the unit output gradient for value column ``r``.  This is the
    exact column factorization ``dS = sum_r dS[:, r] outer e_r`` and reduces
    the probe count from K to the index dimension R.  Since a read event
    leaves the recurrent state unchanged, inserting the probes before the
    writes at the same token gives the exact pre-write boundary semantics.
    The resulting write and probe events are dispatched as one varlen
    sequence to the official chunkwise GDN forward/backward.

    This is a generic state-gradient path.  It does not depend on the route
    loss having a particular low-rank form, and it keeps the full value state
    out of the checkpoint stream.  The only additional materialization is
    ``R`` compact probe queries per boundary and their output gradients.
    """
    batch, length, heads, key_dim = q.shape
    num_boundaries = (length + refresh_interval - 1) // refresh_interval
    device = q.device
    write_count = batch * length
    probe_count = batch * num_experts * num_boundaries * index_dim

    # Compact probe order is [batch, boundary, expert, value-column].  The
    # output gradient follows the same order, with all heads retained in each
    # probe.  A column probe carries a complete K-vector in its query.
    probe_ids = torch.arange(probe_count, device=device, dtype=torch.long)
    probes_per_batch = num_experts * num_boundaries * index_dim
    probe_batch = probe_ids // probes_per_batch
    probe_offset = probe_ids.remainder(probes_per_batch)
    probe_boundary = probe_offset // (num_experts * index_dim)
    probe_offset = probe_offset.remainder(num_experts * index_dim)
    probe_expert = probe_offset // index_dim
    probe_value = probe_offset.remainder(index_dim)
    probe_stream = probe_batch * num_experts + probe_expert
    probe_time = probe_boundary * refresh_interval

    token_ids = torch.arange(write_count, device=device, dtype=torch.long)
    token_batch = token_ids // length
    token_time = token_ids.remainder(length)
    write_stream = token_batch * num_experts + write_idx.reshape(-1).long()

    # Reads sort before writes at the same logical time.  Multiplying by two
    # leaves the low bit as an event priority while preserving stream/time
    # order for the official varlen layout.
    probe_sort_key = (probe_stream * length + probe_time) * 2
    write_sort_key = (write_stream * length + token_time) * 2 + 1
    sort_keys = torch.cat((probe_sort_key, write_sort_key), dim=0)
    order = torch.argsort(sort_keys, stable=True)
    # Stream counts do not depend on the merge order.  Avoid gathering the
    # sorted stream IDs solely to build cu_seqlens.
    sequence_lengths = (
        torch.bincount(probe_stream, minlength=batch * num_experts)
        + torch.bincount(write_stream, minlength=batch * num_experts)
    )
    cu_seqlens = torch.cat((sequence_lengths.new_zeros(1), sequence_lengths.cumsum(0)))

    # The recurrent write transition never reads q.  The probe queries are
    # the boundary-gradient columns.  They are cast to the BF16 production
    # dtype at the official GDN interface, matching the layer's q contract.
    probe_q = grad_output.permute(0, 1, 3, 5, 2, 4).reshape(
        probe_count, heads, key_dim
    ).to(dtype=q.dtype)
    write_q = torch.zeros(write_count, heads, key_dim, device=device, dtype=q.dtype)
    event_q = torch.cat((probe_q, write_q), dim=0).index_select(0, order).unsqueeze(0).contiguous()

    probe_k = torch.zeros(probe_count, heads, key_dim, device=device, dtype=k.dtype)
    write_k = k.reshape(write_count, heads, key_dim)
    event_k = torch.cat((probe_k, write_k), dim=0).index_select(0, order).unsqueeze(0).contiguous()

    probe_v = torch.zeros(probe_count, heads, index_dim, device=device, dtype=v.dtype)
    write_v = v[..., :index_dim].reshape(write_count, heads, index_dim)
    event_v = torch.cat((probe_v, write_v), dim=0).index_select(0, order).unsqueeze(0).contiguous()

    probe_gate = torch.zeros(probe_count, heads, device=device, dtype=torch.float32)
    write_gate = log_decay.reshape(write_count, heads).float()
    event_gate = torch.cat((probe_gate, write_gate), dim=0).index_select(0, order).unsqueeze(0).contiguous()
    probe_beta = torch.zeros(probe_count, heads, device=device, dtype=torch.float32)
    write_beta = beta.reshape(write_count, heads).float()
    event_beta = torch.cat((probe_beta, write_beta), dim=0).index_select(0, order).unsqueeze(0).contiguous()

    # The compact state is an input to every expert stream, not a per-window
    # checkpoint.  Keep the original state in the autograd graph so the
    # official GDN backward can return its initial-state gradient.
    compact_initial = state.permute(0, 2, 1, 3, 4).reshape(
        batch * num_experts, heads, key_dim, index_dim
    ).contiguous()

    scale = key_dim**-0.5
    probe_grad = torch.zeros(
        probe_count,
        heads,
        index_dim,
        device=device,
        dtype=grad_output.dtype,
    )
    probe_grad.scatter_(
        2,
        probe_value.view(probe_count, 1, 1).expand(probe_count, heads, 1),
        1.0 / scale,
    )
    write_grad = torch.zeros(write_count, heads, index_dim, device=device, dtype=probe_grad.dtype)
    event_grad = torch.cat((probe_grad, write_grad), dim=0).index_select(0, order)
    event_grad = event_grad.unsqueeze(0).contiguous().to(event_v.dtype)

    output, _ = chunk_gated_delta_rule(
        q=event_q,
        k=event_k,
        v=event_v,
        g=event_gate,
        beta=event_beta,
        scale=scale,
        initial_state=compact_initial,
        output_final_state=False,
        state_v_first=False,
        cu_seqlens=cu_seqlens,
        chunk_size=kernel_tile_size,
    )
    targets = [k, v, log_decay, beta, state]
    target_positions = [position for position, target in enumerate(targets) if target.requires_grad]
    gradients: list[torch.Tensor | None] = [None] * len(targets)
    if target_positions:
        raw_gradients = torch.autograd.grad(
            output,
            [targets[position] for position in target_positions],
            event_grad,
            allow_unused=True,
        )
        for position, gradient in zip(target_positions, raw_gradients):
            gradients[position] = gradient
    return tuple(gradients)


class _IndexOnlyScanCheckpoint(torch.autograd.Function):
    """Fast Triton forward with a chunkwise official-GDN backward."""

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
            gradients = _boundary_index_only_scan_chunkwise_backward(
                recomputed[0],
                recomputed[1],
                recomputed[2],
                recomputed[3],
                recomputed[4],
                recomputed[5],
                recomputed[6],
                grad_output,
                num_experts=ctx.num_experts,
                index_dim=ctx.index_dim,
                refresh_interval=ctx.refresh_interval,
                kernel_tile_size=ctx.kernel_tile_size,
            )
        result = [None] * 11
        for position, gradient in zip((1, 2, 3, 4, 6), gradients):
            if position in differentiable:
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


def boundary_state_moe_write_only(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    num_experts: int | None = None,
    kernel_tile_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run B's fixed-route write-only WY/UT and causal sparse readout.

    ``write_idx`` and ``read_idx`` are fixed metadata supplied by the caller.
    The compact GDN transition contains exactly one write event per token.
    Read events are never appended to the WY/UT stream or triangular solve.
    Readout evaluates the selected causal states from the compact write
    intermediates produced by the official GDN path.

    This is an inference-only prototype.  The upstream official WY/UT
    intermediates do not expose a complete autograd backward for this sparse
    readout path, and discrete route IDs have no gradient.  Keeping the guard
    explicit prevents this prototype from being mistaken for a formal B
    training path.
    """
    if torch.is_grad_enabled():
        raise RuntimeError(
            "boundary_state_moe_write_only is currently inference-only; "
            "fixed route backward is not a formal B training path."
        )
    return static_state_moe_write_only(
        q=q,
        k=k,
        v=v,
        g=log_decay,
        beta=beta,
        write_idx=write_idx,
        read_idx=read_idx,
        read_weight=read_weight,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        num_experts=num_experts,
        chunk_size=kernel_tile_size,
    )


__all__ = ["boundary_index_only_scan", "boundary_state_moe_write_only"]
