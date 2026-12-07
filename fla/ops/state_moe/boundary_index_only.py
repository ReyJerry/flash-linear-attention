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

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule import naive_recurrent_gated_delta_rule
try:
    from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
except ModuleNotFoundError:  # pragma: no cover - compatibility with older FLA checkouts
    from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.state_moe.boundary import (
    _build_compact_write_events,
    _compact_initial_state,
    _compact_inputs,
    _restore_state,
)
from fla.ops.state_moe.static_chunk import (
    _build_static_write_stream,
    _static_write_only_reference,
    static_state_moe_write_only,
)
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices
from fla.ops.utils.constant import RCP_LN2


@triton.jit
def _write_first_boundary_z_kernel(
    event_k_ptr,
    event_u_ptr,
    event_g_ptr,
    chunk_state_ptr,
    final_state_ptr,
    initial_state_ptr,
    cu_seqlens_ptr,
    chunk_base_ptr,
    boundary_rank_ptr,
    output_ptr,
    num_boundaries,
    heads,
    experts,
    key_dim,
    index_dim,
    value_dim,
    chunk_size,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    MAX_CHUNK: tl.constexpr,
):
    """Extract pre-write boundary Z directly from one compact write scan.

    The write transition has already produced chunk-entry H and actual
    correction U.  A boundary is represented by its compact write rank, so
    this kernel replays at most the remainder of one write chunk for the
    first ``index_dim`` value columns.  It never appends probes or performs a
    second triangular solve.
    """
    pid = tl.program_id(0).to(tl.int64)
    head = pid % heads
    owner = pid // heads
    boundary = owner % num_boundaries
    stream = owner // num_boundaries
    batch = stream // experts
    expert = stream % experts

    rank = tl.load(boundary_rank_ptr + stream * num_boundaries + boundary).to(tl.int64)
    stream_start = tl.load(cu_seqlens_ptr + stream).to(tl.int64)
    stream_end = tl.load(cu_seqlens_ptr + stream + 1).to(tl.int64)
    stream_count = stream_end - stream_start

    key_offsets = tl.arange(0, BLOCK_K)
    rank_offsets = tl.arange(0, BLOCK_R)
    key_mask = key_offsets < key_dim
    rank_mask = rank_offsets < index_dim

    state = tl.zeros((BLOCK_K, BLOCK_R), dtype=tl.float32)
    use_initial = stream_count == 0
    use_final = (stream_count > 0) & (rank >= stream_count)
    use_chunk = (stream_count > 0) & (rank < stream_count)

    initial_base = ((stream * heads + head) * key_dim) * value_dim
    final_base = ((stream * heads + head) * key_dim) * value_dim
    state = tl.where(
        use_initial,
        tl.load(
            initial_state_ptr + initial_base + key_offsets[:, None] * value_dim + rank_offsets[None, :],
            mask=key_mask[:, None] & rank_mask[None, :],
            other=0.0,
        ).to(tl.float32),
        state,
    )
    state = tl.where(
        use_final,
        tl.load(
            final_state_ptr + final_base + key_offsets[:, None] * value_dim + rank_offsets[None, :],
            mask=key_mask[:, None] & rank_mask[None, :],
            other=0.0,
        ).to(tl.float32),
        state,
    )

    chunk_local_rank = rank % chunk_size
    chunk_id = tl.load(chunk_base_ptr + stream) + rank // chunk_size
    chunk_base = (chunk_id * heads + head) * key_dim * value_dim
    state = tl.where(
        use_chunk,
        tl.load(
            chunk_state_ptr + chunk_base + key_offsets[:, None] * value_dim + rank_offsets[None, :],
            mask=use_chunk & key_mask[:, None] & rank_mask[None, :],
            other=0.0,
        ).to(tl.float32),
        state,
    )

    has_local_writes = use_chunk & (chunk_local_rank > 0)
    last_event = stream_start + (rank // chunk_size) * chunk_size + chunk_local_rank - 1
    safe_stream_start = tl.where(stream_count > 0, stream_start, 0)
    safe_last_event = tl.where(has_local_writes, last_event, safe_stream_start)
    end_g = tl.load(event_g_ptr + safe_last_event * heads + head).to(tl.float32)

    for local in range(MAX_CHUNK):
        active = has_local_writes & (local < chunk_local_rank)
        event_id = stream_start + (rank // chunk_size) * chunk_size + local
        safe_event = tl.where(active, event_id, safe_stream_start)
        g_i = tl.load(event_g_ptr + safe_event * heads + head).to(tl.float32)
        decay = tl.exp2(end_g - g_i)
        k_value = tl.load(
            event_k_ptr + (safe_event * heads + head) * key_dim + key_offsets,
            mask=key_mask & active,
            other=0.0,
        ).to(tl.float32)
        u_value = tl.load(
            event_u_ptr + (safe_event * heads + head) * value_dim + rank_offsets,
            mask=rank_mask & active,
            other=0.0,
        ).to(tl.float32)
        state += decay * k_value[:, None] * u_value[None, :]

    output_base = ((((batch * num_boundaries + boundary) * heads + head) * experts + expert) * key_dim) * index_dim
    tl.store(
        output_ptr + output_base + key_offsets[:, None] * index_dim + rank_offsets[None, :],
        state,
        mask=key_mask[:, None] & rank_mask[None, :],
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
    return_metadata: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    output = checkpoints[:, :num_boundaries].reshape(batch, num_experts, num_boundaries, heads, key_dim, index_dim).permute(
        0, 2, 3, 1, 4, 5
    ).contiguous()
    if return_metadata:
        return output, event_tokens, cu_seqlens
    return output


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
    event_tokens: torch.Tensor | None = None,
    write_cu_seqlens: torch.Tensor | None = None,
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

    # Compact write events are already expert-major and time-sorted.  Probes
    # can therefore be inserted by rank inside each stream.  The previous
    # implementation concatenated all probes and writes and performed a
    # global stable argsort over both classes.  At production shape this
    # sorted 8,192 events per layer and then gathered every event field by the
    # same permutation.  The direct layout below keeps the exact
    # probe-before-write ordering while reducing the metadata work to one
    # write-only sort plus bounded searchsorted rank queries.
    if event_tokens is None or write_cu_seqlens is None:
        (
            event_tokens,
            _event_is_write,
            _sequence_streams,
            write_cu_seqlens,
        ) = _build_compact_write_events(write_idx, num_experts)
    else:
        event_tokens = event_tokens.to(device=device, dtype=torch.long)
        write_cu_seqlens = write_cu_seqlens.to(device=device, dtype=torch.long)
    write_counts = write_cu_seqlens[1:] - write_cu_seqlens[:-1]
    write_stream = torch.repeat_interleave(
        torch.arange(batch * num_experts, device=device, dtype=torch.long),
        write_counts,
    )
    write_time = event_tokens.remainder(length)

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

    # ``event_tokens`` is sorted by stream and then local token.  Search for
    # each boundary key in that already sorted key space to get the number of
    # writes strictly before the probe.  This gives the same placement as
    # the old key ``probe_time * 2`` / ``write_time * 2 + 1`` ordering.
    stream_key_stride = length + 1
    write_keys = write_stream * stream_key_stride + write_time
    boundary_time = probe_boundary * refresh_interval
    boundary_keys = probe_stream * stream_key_stride + boundary_time
    write_rank = torch.searchsorted(write_keys, boundary_keys, right=False)
    write_rank = write_rank - write_cu_seqlens.index_select(0, probe_stream)
    write_rank = torch.minimum(
        write_rank,
        write_counts.index_select(0, probe_stream),
    )

    probe_count_per_stream = num_boundaries * index_dim
    combined_counts = write_counts + probe_count_per_stream
    combined_cu_seqlens = torch.cat(
        (combined_counts.new_zeros(1), combined_counts.cumsum(0))
    )
    write_local_rank = torch.arange(write_count, device=device, dtype=torch.long)
    write_local_rank = write_local_rank - write_cu_seqlens.index_select(0, write_stream)
    # Every write at local time t follows all probes at boundaries <= t.
    write_probe_prefix = (write_time // refresh_interval + 1) * index_dim
    write_positions = (
        combined_cu_seqlens.index_select(0, write_stream)
        + write_local_rank
        + write_probe_prefix
    )
    probe_positions = (
        combined_cu_seqlens.index_select(0, probe_stream)
        + probe_boundary * index_dim
        + probe_value
        + write_rank
    )

    # The recurrent write transition never reads q.  The probe queries are
    # the boundary-gradient columns.  They are cast to the BF16 production
    # dtype at the official GDN interface, matching the layer's q contract.
    probe_q = grad_output.permute(0, 1, 3, 5, 2, 4).reshape(
        probe_count, heads, key_dim
    ).to(dtype=q.dtype)
    # Encode the same merge as one permutation.  Keeping the existing
    # ``cat + index_select`` field gathers avoids five independent zero-fill
    # and scatter passes while still removing the global event argsort.
    total_events = write_count + probe_count
    order = torch.empty(total_events, device=device, dtype=torch.long)
    order.scatter_(0, probe_positions, probe_ids)
    order.scatter_(0, write_positions, probe_count + event_tokens)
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
        cu_seqlens=combined_cu_seqlens,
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
        ctx.num_experts = num_experts
        ctx.index_dim = index_dim
        ctx.refresh_interval = refresh_interval
        ctx.kernel_tile_size = kernel_tile_size
        with torch.no_grad():
            output, event_tokens, write_cu_seqlens = _boundary_index_only_scan_triton(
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
                return_metadata=True,
            )
        # The forward scan already sorted the compact write events.  Keep
        # this small integer metadata with the checkpoint so backward does
        # not rebuild and sort the same write stream a second time.
        ctx.save_for_backward(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            state,
            event_tokens,
            write_cu_seqlens,
        )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, log_decay, beta, write_idx, state, event_tokens, write_cu_seqlens = ctx.saved_tensors
        saved_inputs = (q, k, v, log_decay, beta, write_idx, state)
        recomputed = []
        differentiable = []
        for position, tensor in enumerate(saved_inputs):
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
                event_tokens=event_tokens,
                write_cu_seqlens=write_cu_seqlens,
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


def _compact_write_inputs_for_write_first(
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    event_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather only write-side inputs for one shared compact transition."""
    batch, length, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    k_flat = k.reshape(batch * length, heads, key_dim)
    v_flat = v.reshape(batch * length, heads, value_dim)
    g_flat = log_decay.reshape(batch * length, heads)
    beta_flat = beta.reshape(batch * length, heads)
    return (
        k_flat.index_select(0, event_tokens).unsqueeze(0).contiguous(),
        v_flat.index_select(0, event_tokens).unsqueeze(0).contiguous(),
        g_flat.index_select(0, event_tokens).unsqueeze(0).contiguous(),
        beta_flat.index_select(0, event_tokens).unsqueeze(0).contiguous(),
    )


def _write_first_boundary_ranks(
    write_idx: torch.Tensor,
    event_tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_experts: int,
    refresh_interval: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build GPU-only original-time-to-compact-rank metadata."""
    batch, length = write_idx.shape
    num_boundaries = (length + refresh_interval - 1) // refresh_interval
    token_batch = event_tokens // length
    token_time = event_tokens.remainder(length)
    write_stream = token_batch * num_experts + write_idx.reshape(-1).index_select(0, event_tokens).long()
    sort_keys = write_stream * (length + 1) + token_time
    boundary_time = (
        torch.arange(num_boundaries, device=write_idx.device, dtype=torch.long)
        * refresh_interval
    )
    stream_grid = torch.arange(
        batch * num_experts, device=write_idx.device, dtype=torch.long
    ).reshape(batch, 1, num_experts).expand(batch, num_boundaries, num_experts)
    boundary_grid = boundary_time.reshape(1, num_boundaries, 1).expand_as(stream_grid)
    boundary_keys = stream_grid * (length + 1) + boundary_grid
    positions = torch.searchsorted(sort_keys, boundary_keys.reshape(-1), right=False)
    counts = cu_seqlens[1:] - cu_seqlens[:-1]
    ranks = positions - cu_seqlens.index_select(0, stream_grid.reshape(-1))
    ranks = torch.minimum(ranks, counts.index_select(0, stream_grid.reshape(-1)))
    return (
        ranks.reshape(batch, num_boundaries, num_experts).contiguous(),
        stream_grid.contiguous(),
        counts.contiguous(),
        sort_keys.contiguous(),
    )


def _write_first_boundary_z_reference(
    event_k: torch.Tensor,
    event_u: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    compact_final: torch.Tensor,
    compact_initial: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_base: torch.Tensor,
    ranks: torch.Tensor,
    *,
    num_experts: int,
    index_dim: int,
    chunk_size: int,
) -> torch.Tensor:
    """Independent FP32 reference for write-first boundary extraction."""
    batch, num_boundaries, _ = ranks.shape
    heads = event_k.shape[2]
    key_dim = event_k.shape[-1]
    output = torch.empty(
        batch,
        num_boundaries,
        heads,
        num_experts,
        key_dim,
        index_dim,
        device=event_k.device,
        dtype=torch.float32,
    )
    counts = (cu_seqlens[1:] - cu_seqlens[:-1]).detach().cpu().tolist()
    rank_rows = ranks.detach().cpu().tolist()
    for stream in range(batch * num_experts):
        stream_batch, expert = divmod(stream, num_experts)
        start = int(cu_seqlens[stream].item())
        for boundary in range(num_boundaries):
            rank = int(rank_rows[stream_batch][boundary][expert])
            for head in range(heads):
                if counts[stream] == 0:
                    state = compact_initial[stream, head, :, :index_dim].float().clone()
                elif rank >= counts[stream]:
                    state = compact_final[stream, head, :, :index_dim].float().clone()
                else:
                    chunk = rank // chunk_size
                    local_rank = rank % chunk_size
                    state = chunk_states[0, int(chunk_base[stream].item()) + chunk, head, :, :index_dim].float().clone()
                    if local_rank:
                        end_event = start + chunk * chunk_size + local_rank - 1
                        end_g = event_g_cumsum[0, end_event, head].float()
                        for local in range(local_rank):
                            event = start + chunk * chunk_size + local
                            weight = torch.exp2(end_g - event_g_cumsum[0, event, head].float())
                            state = state + weight * (
                                event_k[0, event, head].float().unsqueeze(-1)
                                * event_u[0, event, head, :index_dim].float().unsqueeze(0)
                            )
                output[stream_batch, boundary, head, expert] = state
    return output


def boundary_index_only_scan_write_first(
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
    return_plan: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Extract B's pre-write boundary Z after one full write-only transition.

    The compact write WY/UT solve and state scan run once for the full value
    width.  Boundary states are then obtained from the actual compact rank by
    reading the chunk-entry H and applying only the already-computed U rows in
    the partial chunk.  This removes the old low-dimensional probe stream and
    does not build a second GDN solve.

    ``return_plan`` exposes only bounded route metadata and the compact rank
    mapping.  The returned plan is an adapter for a future shared transition
    adjoint, not a claim that this path has a complete training backward.
    """
    if torch.is_grad_enabled():
        raise RuntimeError(
            "boundary_index_only_scan_write_first is inference-only until "
            "the direct compact transition adjoint is integrated."
        )
    if q.ndim != 4 or k.shape != q.shape or v.shape[:3] != q.shape[:3]:
        raise ValueError("q/k must be [B,T,H,K] and v must share [B,T,H].")
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if log_decay.shape != (batch, length, heads) or beta.shape != log_decay.shape:
        raise ValueError("log_decay and beta must be [B,T,H].")
    if write_idx.shape != (batch, length):
        raise ValueError("write_idx must be [B,T].")
    if not 1 <= index_dim <= value_dim:
        raise ValueError("index_dim must be in [1, value_dim].")
    if kernel_tile_size not in (16, 32, 64) and q.is_cuda:
        raise ValueError("official write-first transition requires chunk size 16, 32, or 64 on CUDA.")

    if initial_state is None:
        state = torch.zeros(
            batch,
            heads,
            num_experts,
            key_dim,
            value_dim,
            device=q.device,
            dtype=torch.float32,
        )
    else:
        expected = (batch, heads, num_experts, key_dim, value_dim)
        if initial_state.shape != expected:
            raise ValueError(f"initial_state must have shape {expected}.")
        state = initial_state.float()

    event_tokens, _, cu_seqlens = _build_static_write_stream(write_idx, num_experts)
    event_k, event_v, event_g, event_beta = _compact_write_inputs_for_write_first(
        k, v, log_decay, beta, event_tokens
    )
    compact_initial = state.permute(0, 2, 1, 3, 4).reshape(
        batch * num_experts, heads, key_dim, value_dim
    ).contiguous()
    official = use_official and q.is_cuda and kernel_tile_size in (16, 32, 64)
    if official:
        chunk_indices = prepare_chunk_indices(cu_seqlens, kernel_tile_size)
        event_g_cumsum = chunk_local_cumsum(
            g=event_g,
            chunk_size=kernel_tile_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
            use_graph=False,
        )
        w, u, _ = chunk_gated_delta_rule_fwd_intra(
            k=event_k,
            v=event_v,
            g=event_g_cumsum,
            beta=event_beta,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=kernel_tile_size,
            use_graph=False,
        )
        chunk_states, event_u, compact_final = chunk_gated_delta_rule_fwd_h(
            k=event_k,
            w=w,
            u=u,
            g=event_g_cumsum,
            initial_state=compact_initial,
            output_final_state=True,
            save_new_value=True,
            state_v_first=False,
            cu_seqlens=cu_seqlens,
            chunk_size=kernel_tile_size,
            chunk_indices=chunk_indices,
        )
    else:
        chunk_states, event_u, event_g_cumsum, compact_final = _static_write_only_reference(
            event_k,
            event_v,
            event_g,
            event_beta,
            compact_initial,
            cu_seqlens,
            kernel_tile_size,
        )

    ranks, stream_grid, counts, sort_keys = _write_first_boundary_ranks(
        write_idx,
        event_tokens,
        cu_seqlens,
        num_experts,
        refresh_interval,
    )
    chunk_counts = (counts + kernel_tile_size - 1) // kernel_tile_size
    chunk_base = torch.cat((counts.new_zeros(1), chunk_counts.cumsum(0)[:-1]))
    num_boundaries = ranks.shape[1]
    if q.is_cuda and official:
        block_k = 1 << (key_dim - 1).bit_length()
        block_r = 1 << (index_dim - 1).bit_length()
        output = torch.empty(
            batch,
            num_boundaries,
            heads,
            num_experts,
            key_dim,
            index_dim,
            device=q.device,
            dtype=torch.float32,
        )
        _write_first_boundary_z_kernel[(batch * num_boundaries * num_experts * heads,)](
            event_k,
            event_u,
            event_g_cumsum,
            chunk_states,
            compact_final,
            compact_initial,
            cu_seqlens,
            chunk_base,
            ranks,
            output,
            num_boundaries,
            heads,
            num_experts,
            key_dim,
            index_dim,
            value_dim,
            kernel_tile_size,
            BLOCK_K=block_k,
            BLOCK_R=block_r,
            MAX_CHUNK=kernel_tile_size,
            num_warps=4,
            num_stages=2,
        )
    else:
        output = _write_first_boundary_z_reference(
            event_k,
            event_u,
            event_g_cumsum,
            chunk_states,
            compact_final,
            compact_initial,
            cu_seqlens,
            chunk_base,
            ranks,
            num_experts=num_experts,
            index_dim=index_dim,
            chunk_size=kernel_tile_size,
        )
    if not return_plan:
        return output
    plan = {
        "boundary_rank": ranks,
        "boundary_stream": stream_grid,
        "stream_counts": counts,
        "chunk_base": chunk_base,
        "chunk_size": torch.tensor(kernel_tile_size, device=q.device, dtype=torch.int32),
        "sort_keys": sort_keys,
    }
    return output, plan


def boundary_index_write_first_adjoint(
    grad_boundary_z: torch.Tensor,
    plan: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Return a direct-rank adapter for the future shared transition VJP.

    Each row remains attached to its original `(stream, boundary, rank)`.
    A shared transition backward can consume this adapter by injecting the
    gradient at `chunk_base + rank // chunk_size` and replaying only the
    preceding local writes.  No probe events or selected full States are
    generated here.  The adapter deliberately stops before dK/dG/dU because
    that production transition extension is a separate gate.
    """
    required = {"boundary_rank", "boundary_stream", "stream_counts", "chunk_base", "chunk_size"}
    missing = required.difference(plan)
    if missing:
        raise KeyError(f"write-first plan is missing {sorted(missing)}")
    ranks = plan["boundary_rank"]
    if grad_boundary_z.ndim != 6 or tuple(grad_boundary_z.shape[:2]) != tuple(ranks.shape[:2]):
        raise ValueError("grad_boundary_z must have shape [B, boundaries, H, E, K, R].")
    counts = plan["stream_counts"].reshape(1, 1, -1).expand_as(ranks)
    chunk_size = plan["chunk_size"].to(device=ranks.device, dtype=ranks.dtype)
    valid = ranks < counts
    return {
        "grad_boundary_z": grad_boundary_z.contiguous(),
        "boundary_rank": ranks.contiguous(),
        "boundary_stream": plan["boundary_stream"].contiguous(),
        "boundary_chunk": torch.div(ranks, chunk_size, rounding_mode="floor").contiguous(),
        "boundary_local_rank": torch.remainder(ranks, chunk_size).contiguous(),
        "valid_boundary": valid.contiguous(),
    }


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


__all__ = [
    "boundary_index_only_scan",
    "boundary_index_only_scan_write_first",
    "boundary_index_write_first_adjoint",
    "boundary_state_moe_write_only",
]
