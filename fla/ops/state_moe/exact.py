# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Exact projected-state routing with chunkwise transition-first execution.

This module is a differentiable bring-up path for candidate D.  It keeps a
fixed ``[key_dim, value_dim]`` state bank per ``(batch, head, expert)`` and
uses the same transition for the full state and its first ``index_dim`` value
channels.  Write routing is head-shared top-1 from the projected key.  Read
routing evaluates the current post-write state for every expert, combines a
static address score with one scalar projected-state score, and reads only the
selected top-k states.

The default path separates a compact write-transition pass from a vectorized
projected-state read pass for each time chunk.  It is still an independent
PyTorch/autograd reference for a future Triton kernel.  Training can checkpoint
each time chunk and recompute it in backward.  No historical state is
reconstructed by dividing by a decay, and no FP64 computation is used.  BF16
inputs use FP32 accumulation by default.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from fla.ops.state_moe.sparse_plan import ReadPlan, WritePlan
from fla.ops.state_moe.write_only_core import fixed_route_write_readout

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised only in CPU-only installs
    triton = None
    tl = None


_TRITON_METADATA_MAX_CHUNK = 256
_TRITON_TRANSITION_MAX_CHUNK = 256
_TRITON_TRANSITION_MAX_KEY_DIM = 64
_TRITON_TRANSITION_MAX_INDEX_DIM = 32


if triton is not None:

    @triton.jit
    def _compact_write_metadata_kernel(
        write_expert_ptr,
        event_tokens_ptr,
        event_mask_ptr,
        rank_by_token_ptr,
        length,
        experts,
        BLOCK_C: tl.constexpr,
    ):
        """Build one stable expert-major write layout per batch in one launch.

        A program owns one ``(batch, expert)`` pair.  It scans the fixed-size
        time tile once, writes the per-token rank for that expert, and uses a
        bounded ``BLOCK_C x BLOCK_C`` compare to place real tokens into the
        compact fixed-capacity row.  No dense one-hot tensor or Python loop is
        needed.  The output capacity remains the original chunk length, so
        padded rows are represented by ``event_mask``.
        """

        pid = tl.program_id(0).to(tl.int64)
        batch_id = pid // experts
        expert_id = pid - batch_id * experts
        token_offsets = tl.arange(0, BLOCK_C)
        token_valid = token_offsets < length
        expert_values = tl.load(
            write_expert_ptr + batch_id * length + token_offsets,
            mask=token_valid,
            other=-1,
        )
        is_match = token_valid & (expert_values == expert_id)
        match_i32 = is_match.to(tl.int32)
        rank = tl.cumsum(match_i32, axis=0) - 1

        rank_ptr = rank_by_token_ptr + (batch_id * length + token_offsets) * experts + expert_id
        # The rank table stores the latest causal rank for every expert.  A
        # non-writing token therefore keeps the previous rank for that
        # expert, which is what exact readout needs for its causal gather.
        tl.store(rank_ptr, rank, mask=token_valid)

        rank_offsets = tl.arange(0, BLOCK_C)
        rank_matches = is_match[None, :] & (rank[None, :] == rank_offsets[:, None])
        event_tokens = tl.sum(tl.where(rank_matches, token_offsets[None, :], 0), axis=1)
        event_count = tl.sum(match_i32, axis=0)
        event_valid = rank_offsets < event_count
        event_base = (batch_id * experts + expert_id) * length
        tl.store(event_tokens_ptr + event_base + rank_offsets, event_tokens, mask=rank_offsets < length)
        tl.store(event_mask_ptr + event_base + rank_offsets, event_valid, mask=rank_offsets < length)


    @triton.jit
    def _compact_transition_kernel(
        state_in_ptr,
        state_out_ptr,
        chunk_states_ptr,
        projected_state_ptr,
        event_k_ptr,
        event_v_ptr,
        event_log_decay_ptr,
        event_beta_ptr,
        event_gate_ptr,
        event_mask_ptr,
        batch,
        experts,
        heads,
        length,
        max_chunks_per_stream,
        key_dim: tl.constexpr,
        value_dim: tl.constexpr,
        index_dim: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        value_blocks: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Apply one compact expert-major transition stream.

        A program owns one ``(batch, expert, head, value tile)``.  It scans
        only the compact write events for that expert and keeps the recurrent
        accumulator in FP32.  The leading index channels are written after
        every event, while the full state is written once at the end.  This
        is the transition-first primitive used by the D bring-up path.
        """

        pid = tl.program_id(0).to(tl.int64)
        value_block = pid % value_blocks
        pid = pid // value_blocks
        head = pid % heads
        pid = pid // heads
        expert = pid % experts
        batch_id = pid // experts

        key_offsets = tl.arange(0, BLOCK_K)
        value_offsets = value_block * BLOCK_V + tl.arange(0, BLOCK_V)
        key_mask = key_offsets < key_dim
        value_mask = value_offsets < value_dim
        state_base = (((batch_id * experts + expert) * heads + head) * key_dim * value_dim)
        state_offsets = state_base + key_offsets[:, None] * value_dim + value_offsets[None, :]
        state = tl.load(state_in_ptr + state_offsets, mask=key_mask[:, None] & value_mask[None, :], other=0.0).to(tl.float32)

        for event in range(length):
            if event % CHUNK_SIZE == 0:
                chunk_id = event // CHUNK_SIZE
                chunk_state_base = (
                    ((((batch_id * experts + expert) * max_chunks_per_stream + chunk_id) * heads + head)
                     * key_dim * value_dim)
                )
                chunk_state_offsets = chunk_state_base + key_offsets[:, None] * value_dim + value_offsets[None, :]
                tl.store(
                    chunk_states_ptr + chunk_state_offsets,
                    state,
                    mask=key_mask[:, None] & value_mask[None, :],
                )
            event_base = (((batch_id * experts + expert) * length + event) * heads + head)
            active = tl.load(event_mask_ptr + (batch_id * experts + expert) * length + event)
            k_offsets = event_base * key_dim + key_offsets
            v_offsets = event_base * value_dim + value_offsets
            k = tl.load(event_k_ptr + k_offsets, mask=key_mask, other=0.0).to(tl.float32)
            v = tl.load(event_v_ptr + v_offsets, mask=value_mask, other=0.0).to(tl.float32)
            log_decay = tl.load(event_log_decay_ptr + event_base).to(tl.float32)
            beta = tl.load(event_beta_ptr + event_base).to(tl.float32)
            gate = tl.load(event_gate_ptr + (batch_id * experts + expert) * length + event).to(tl.float32)
            decay = tl.where(active, tl.exp(log_decay), 1.0)
            beta_eff = tl.where(active, beta * gate, 0.0)
            state = state * decay
            correction = tl.sum(k[:, None] * state, axis=0)
            update = beta_eff * (v - correction)
            state = state + k[:, None] * update[None, :]

            projected_offsets = (
                (((((batch_id * experts + expert) * length + event) * heads + head) * key_dim)
                + key_offsets[:, None]) * index_dim + tl.arange(0, 32)[None, :]
            )
            projected_mask = (
                (value_block == 0)
                & key_mask[:, None]
                & (tl.arange(0, 32)[None, :] < index_dim)
            )
            tl.store(
                projected_state_ptr + projected_offsets,
                state.to(tl.float32),
                mask=projected_mask,
            )

        tl.store(state_out_ptr + state_offsets, state, mask=key_mask[:, None] & value_mask[None, :])


    @triton.jit
    def _selected_state_kernel(
        state_boundary_ptr,
        chunk_states_ptr,
        selected_state_ptr,
        event_k_ptr,
        event_v_ptr,
        event_log_decay_ptr,
        event_beta_ptr,
        event_gate_ptr,
        event_mask_ptr,
        selected_expert_ptr,
        selected_rank_ptr,
        selected_has_write_ptr,
        batch,
        experts,
        heads,
        length,
        read_topk,
        max_chunks_per_stream,
        key_dim: tl.constexpr,
        value_dim: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        value_blocks: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Read only the selected full states from a compact transition stream."""

        pid = tl.program_id(0).to(tl.int64)
        value_block = pid % value_blocks
        pid = pid // value_blocks
        head = pid % heads
        pid = pid // heads
        route_slot = pid % (length * read_topk)
        batch_id = pid // (length * read_topk)
        token = route_slot // read_topk
        read_slot = route_slot - token * read_topk

        route_offset = (batch_id * length + token) * read_topk + read_slot
        expert = tl.load(selected_expert_ptr + route_offset).to(tl.int64)
        target_rank = tl.load(selected_rank_ptr + route_offset).to(tl.int32)
        has_write = tl.load(selected_has_write_ptr + route_offset).to(tl.int1)
        key_offsets = tl.arange(0, BLOCK_K)
        value_offsets = value_block * BLOCK_V + tl.arange(0, BLOCK_V)
        key_mask = key_offsets < key_dim
        value_mask = value_offsets < value_dim
        state_base = (((batch_id * experts + expert) * heads + head) * key_dim * value_dim)
        state_offsets = state_base + key_offsets[:, None] * value_dim + value_offsets[None, :]
        initial_state = tl.load(
            state_boundary_ptr + state_offsets,
            mask=key_mask[:, None] & value_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        safe_target_rank = tl.maximum(target_rank, 0)
        target_chunk = safe_target_rank // CHUNK_SIZE
        chunk_state_base = (
            ((((batch_id * experts + expert) * max_chunks_per_stream + target_chunk) * heads + head)
             * key_dim * value_dim)
        )
        chunk_state_offsets = chunk_state_base + key_offsets[:, None] * value_dim + value_offsets[None, :]
        written_state = tl.load(
            chunk_states_ptr + chunk_state_offsets,
            mask=key_mask[:, None] & value_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        state = tl.where(has_write, written_state, initial_state)

        target_local = safe_target_rank - target_chunk * CHUNK_SIZE
        stream_base = (batch_id * experts + expert) * length
        for event in range(CHUNK_SIZE):
            compact_event = target_chunk * CHUNK_SIZE + event
            event_valid = compact_event < length
            safe_compact_event = tl.minimum(compact_event, length - 1)
            event_base = ((stream_base + safe_compact_event) * heads + head)
            event_active = tl.load(
                event_mask_ptr + (batch_id * experts + expert) * length + safe_compact_event
            )
            active = event_valid & event_active & has_write & (event <= target_local)
            k = tl.load(
                event_k_ptr + event_base * key_dim + key_offsets,
                mask=key_mask,
                other=0.0,
            ).to(tl.float32)
            v = tl.load(
                event_v_ptr + event_base * value_dim + value_offsets,
                mask=value_mask,
                other=0.0,
            ).to(tl.float32)
            log_decay = tl.load(event_log_decay_ptr + event_base).to(tl.float32)
            beta = tl.load(event_beta_ptr + event_base).to(tl.float32)
            gate = tl.load(event_gate_ptr + (batch_id * experts + expert) * length + safe_compact_event).to(tl.float32)
            decay = tl.where(active, tl.exp(log_decay), 1.0)
            beta_eff = tl.where(active, beta * gate, 0.0)
            state = state * decay
            correction = tl.sum(k[:, None] * state, axis=0)
            update = beta_eff * (v - correction)
            state = state + k[:, None] * update[None, :]

        output_base = ((((batch_id * length + token) * read_topk + read_slot) * heads + head) * key_dim * value_dim)
        output_offsets = output_base + key_offsets[:, None] * value_dim + value_offsets[None, :]
        tl.store(selected_state_ptr + output_offsets, state, mask=key_mask[:, None] & value_mask[None, :])


    @triton.jit
    def _selected_readout_kernel(
        state_boundary_ptr,
        chunk_states_ptr,
        output_ptr,
        event_k_ptr,
        event_v_ptr,
        event_log_decay_ptr,
        event_beta_ptr,
        event_gate_ptr,
        event_mask_ptr,
        q_ptr,
        selected_expert_ptr,
        selected_rank_ptr,
        selected_has_write_ptr,
        selected_weight_ptr,
        experts,
        heads,
        length,
        max_chunks_per_stream,
        scale,
        key_dim: tl.constexpr,
        value_dim: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        value_blocks: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        READ_TOPK: tl.constexpr,
    ):
        """Read selected states and accumulate the output without a state buffer.

        A program owns one ``(batch, token, head, value tile)``.  It replays
        each selected expert only through the selected causal chunk, performs
        the FP32 query-state contraction in registers, and accumulates the
        read-weighted value tile.  This is algebraically the composition of
        ``_selected_state_kernel`` and the following ``einsum`` but avoids
        writing ``[B, T, read_topk, H, K, V]`` to global memory.
        """

        pid = tl.program_id(0).to(tl.int64)
        value_block = pid % value_blocks
        pid = pid // value_blocks
        head = pid % heads
        pid = pid // heads
        token = pid % length
        batch_id = pid // length

        key_offsets = tl.arange(0, BLOCK_K)
        value_offsets = value_block * BLOCK_V + tl.arange(0, BLOCK_V)
        key_mask = key_offsets < key_dim
        value_mask = value_offsets < value_dim

        q_base = ((batch_id * length + token) * heads + head) * key_dim
        query = tl.load(
            q_ptr + q_base + key_offsets,
            mask=key_mask,
            other=0.0,
        ).to(tl.float32) * scale
        output = tl.zeros((BLOCK_V,), dtype=tl.float32)

        for read_slot in range(READ_TOPK):
            route_offset = (batch_id * length + token) * READ_TOPK + read_slot
            expert = tl.load(selected_expert_ptr + route_offset).to(tl.int64)
            target_rank = tl.load(selected_rank_ptr + route_offset).to(tl.int32)
            has_write = tl.load(selected_has_write_ptr + route_offset).to(tl.int1)

            state_base = (((batch_id * experts + expert) * heads + head) * key_dim * value_dim)
            state_offsets = state_base + key_offsets[:, None] * value_dim + value_offsets[None, :]
            initial_state = tl.load(
                state_boundary_ptr + state_offsets,
                mask=key_mask[:, None] & value_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            safe_target_rank = tl.maximum(target_rank, 0)
            target_chunk = safe_target_rank // CHUNK_SIZE
            chunk_state_base = (
                ((((batch_id * experts + expert) * max_chunks_per_stream + target_chunk) * heads + head)
                 * key_dim * value_dim)
            )
            chunk_state_offsets = chunk_state_base + key_offsets[:, None] * value_dim + value_offsets[None, :]
            written_state = tl.load(
                chunk_states_ptr + chunk_state_offsets,
                mask=key_mask[:, None] & value_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            state = tl.where(has_write, written_state, initial_state)

            target_local = safe_target_rank - target_chunk * CHUNK_SIZE
            stream_base = (batch_id * experts + expert) * length
            for event in range(CHUNK_SIZE):
                compact_event = target_chunk * CHUNK_SIZE + event
                event_valid = compact_event < length
                safe_compact_event = tl.minimum(compact_event, length - 1)
                event_base = ((stream_base + safe_compact_event) * heads + head)
                event_active = tl.load(
                    event_mask_ptr + (batch_id * experts + expert) * length + safe_compact_event
                )
                active = event_valid & event_active & has_write & (event <= target_local)
                k = tl.load(
                    event_k_ptr + event_base * key_dim + key_offsets,
                    mask=key_mask,
                    other=0.0,
                ).to(tl.float32)
                v = tl.load(
                    event_v_ptr + event_base * value_dim + value_offsets,
                    mask=value_mask,
                    other=0.0,
                ).to(tl.float32)
                log_decay = tl.load(event_log_decay_ptr + event_base).to(tl.float32)
                beta = tl.load(event_beta_ptr + event_base).to(tl.float32)
                gate = tl.load(
                    event_gate_ptr + (batch_id * experts + expert) * length + safe_compact_event
                ).to(tl.float32)
                decay = tl.where(active, tl.exp(log_decay), 1.0)
                beta_eff = tl.where(active, beta * gate, 0.0)
                state = state * decay
                correction = tl.sum(k[:, None] * state, axis=0)
                update = beta_eff * (v - correction)
                state = state + k[:, None] * update[None, :]

            read_value = tl.sum(query[:, None] * state, axis=0)
            weight = tl.load(selected_weight_ptr + route_offset).to(tl.float32)
            output += weight * read_value

        output_base = (((batch_id * length + token) * heads + head) * value_dim)
        output_offsets = output_base + value_offsets
        tl.store(output_ptr + output_offsets, output, mask=value_mask)


@dataclass(frozen=True)
class ExactRouteMetadata:
    """Compact routing metadata for one exact projected-state pass.

    All token and expert indices are shared across heads.  ``write_tokens``
    is a stable expert-major permutation of the original time axis.  Its
    ``write_offsets`` delimit the compact write stream, while
    ``read_to_write_rank`` maps each selected read to the latest causal write
    rank, or ``-1`` when that expert has not been written yet.
    """

    write_expert: torch.Tensor
    write_scores: torch.Tensor
    write_gate: torch.Tensor
    write_tokens: torch.Tensor
    write_experts: torch.Tensor
    write_offsets: torch.Tensor
    write_rank: torch.Tensor
    write_chunk_id: torch.Tensor
    inverse_write_order: torch.Tensor
    compact_chunk_offsets: torch.Tensor
    read_expert: torch.Tensor
    read_weight: torch.Tensor
    read_scores: torch.Tensor
    static_read_scores: torch.Tensor
    dynamic_read_scores: torch.Tensor
    read_to_write_rank: torch.Tensor
    read_to_write_chunk: torch.Tensor
    chunk_size: int

    def as_dict(self) -> dict[str, torch.Tensor | int]:
        """Return metadata with stable field names for logging and kernels."""

        return {
            'write_expert': self.write_expert,
            'write_scores': self.write_scores,
            'write_gate': self.write_gate,
            'write_tokens': self.write_tokens,
            'write_experts': self.write_experts,
            'write_offsets': self.write_offsets,
            'write_rank': self.write_rank,
            'write_chunk_id': self.write_chunk_id,
            'inverse_write_order': self.inverse_write_order,
            'compact_chunk_offsets': self.compact_chunk_offsets,
            'read_expert': self.read_expert,
            'read_weight': self.read_weight,
            'read_scores': self.read_scores,
            'static_read_scores': self.static_read_scores,
            'dynamic_read_scores': self.dynamic_read_scores,
            'read_to_write_rank': self.read_to_write_rank,
            'read_to_write_chunk': self.read_to_write_chunk,
            'chunk_size': self.chunk_size,
        }


@dataclass(frozen=True)
class CompactTransitionAdjointBridge:
    """Sparse cotangent hand-off from D readout to the write transition.

    ``event_owner_cotangent`` has one row per original write token and keeps
    the event owner in original time order.  ``event_tokens`` and
    ``event_mask`` provide the compact expert-major mapping consumed by a
    future WY/UT transition backward.  ``initial_state_cotangent`` contains
    only reads whose expert has no causal write in the chunk.  The input
    gradients are intentionally optional until the transition backward accepts
    arbitrary event-state seeds.  This makes the missing composition explicit
    instead of silently dropping ``d_selected_state`` or calling a reference
    autograd graph.
    """

    event_owner_cotangent: torch.Tensor
    initial_state_cotangent: torch.Tensor
    final_state_cotangent: torch.Tensor | None
    event_tokens: torch.Tensor
    event_experts: torch.Tensor
    event_ranks: torch.Tensor
    event_mask: torch.Tensor
    d_k: torch.Tensor | None
    d_v: torch.Tensor | None
    d_log_decay: torch.Tensor | None
    d_beta: torch.Tensor | None
    d_write_gate: torch.Tensor | None
    transition_input_gradients_ready: bool = False


def _build_compact_transition_adjoint_bridge(
    d_selected_state: torch.Tensor,
    state: torch.Tensor,
    selected_expert: torch.Tensor,
    selected_rank: torch.Tensor,
    selected_has_write: torch.Tensor,
    compact_write_layout: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    grad_final_state: torch.Tensor | None = None,
) -> CompactTransitionAdjointBridge:
    """Aggregate sparse read cotangents by compact write-event owner.

    This is the composable bridge between the sparse readout VJP and the
    compact transition backward.  It performs only owner/index reductions and
    never reconstructs a State history.  A write transition VJP can consume
    ``event_owner_cotangent`` together with the saved compact layout and emit
    ``d_k/d_v/d_log_decay/d_beta/d_write_gate``.  Until that VJP is wired, the
    fields remain ``None`` and the readiness flag stays false.
    """

    batch = state.shape[0]
    length = selected_expert.shape[1]
    heads, key_dim, value_dim = state.shape[1], state.shape[3], state.shape[4]
    experts = state.shape[2]
    event_tokens, event_mask, rank_by_token = compact_write_layout
    del rank_by_token
    if d_selected_state.shape != (
        batch,
        length,
        selected_expert.shape[-1],
        heads,
        key_dim,
        value_dim,
    ):
        raise ValueError(
            'd_selected_state must have shape [B, T, read_topk, H, K, V], '
            f'got {tuple(d_selected_state.shape)}'
        )

    d_selected_state = d_selected_state.float()
    selected_expert = selected_expert.to(torch.long)
    selected_rank = selected_rank.to(torch.long)
    selected_has_write = selected_has_write.to(torch.bool)
    read_topk = selected_expert.shape[-1]
    batch_index = torch.arange(batch, device=state.device, dtype=torch.long)[:, None, None].expand(
        batch, length, read_topk
    )
    safe_rank = selected_rank.clamp_min(0)
    selected_event_tokens = event_tokens[batch_index, selected_expert, safe_rank].to(torch.long)
    valid_write = selected_has_write & (selected_rank >= 0) & (safe_rank < event_tokens.shape[-1])

    event_owner_cotangent = torch.zeros(
        batch * length,
        heads,
        key_dim,
        value_dim,
        device=state.device,
        dtype=torch.float32,
    )
    owner_index = (batch_index * length + selected_event_tokens).reshape(-1)
    owner_values = d_selected_state.reshape(-1, heads, key_dim, value_dim)
    event_owner_cotangent.index_add_(0, owner_index[valid_write.reshape(-1)], owner_values[valid_write.reshape(-1)])
    event_owner_cotangent = event_owner_cotangent.reshape(batch, length, heads, key_dim, value_dim)

    initial_state_cotangent = torch.zeros(
        batch,
        heads,
        experts,
        key_dim,
        value_dim,
        device=state.device,
        dtype=torch.float32,
    )
    valid_initial = (~valid_write).reshape(-1)
    initial_index = (batch_index * experts + selected_expert).reshape(-1)
    initial_values = d_selected_state.permute(0, 1, 2, 3, 4, 5).reshape(-1, heads, key_dim, value_dim)
    initial_flat = initial_state_cotangent.permute(0, 2, 1, 3, 4).reshape(
        batch * experts, heads, key_dim, value_dim
    )
    initial_flat.index_add_(0, initial_index.reshape(-1)[valid_initial], initial_values[valid_initial])
    initial_state_cotangent = initial_flat.reshape(batch, experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4).contiguous()

    event_experts = torch.arange(experts, device=state.device, dtype=torch.int32)[:, None].expand(
        experts, event_tokens.shape[-1]
    )
    event_ranks = torch.arange(event_tokens.shape[-1], device=state.device, dtype=torch.int32)[None, :].expand(
        experts, event_tokens.shape[-1]
    )
    return CompactTransitionAdjointBridge(
        event_owner_cotangent=event_owner_cotangent,
        initial_state_cotangent=initial_state_cotangent,
        final_state_cotangent=grad_final_state,
        event_tokens=event_tokens,
        event_experts=event_experts,
        event_ranks=event_ranks,
        event_mask=event_mask,
        d_k=None,
        d_v=None,
        d_log_decay=None,
        d_beta=None,
        d_write_gate=None,
    )


class _TensorCheckpoint(torch.autograd.Function):
    """Checkpoint a tensor-only chunk without allocating a dummy tensor."""

    @staticmethod
    def forward(ctx, function, *inputs):
        ctx.function = function
        ctx.save_for_backward(*inputs)
        with torch.no_grad():
            return function(*inputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        saved_inputs = ctx.saved_tensors
        recompute_inputs = []
        differentiable_positions = []
        for position, saved in enumerate(saved_inputs):
            recomputed = saved.detach()
            if recomputed.is_floating_point() or recomputed.is_complex():
                recomputed.requires_grad_(saved.requires_grad)
            recompute_inputs.append(recomputed)
            if recomputed.requires_grad:
                differentiable_positions.append(position)

        with torch.enable_grad():
            outputs = ctx.function(*recompute_inputs)
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        targets = [recompute_inputs[position] for position in differentiable_positions]
        gradients = torch.autograd.grad(
            outputs,
            targets,
            grad_outputs,
            allow_unused=True,
        )
        input_gradients = [None] * len(saved_inputs)
        for position, gradient in zip(differentiable_positions, gradients):
            input_gradients[position] = gradient
        return (None, *input_gradients)


def _tensor_checkpoint(function, *inputs):
    return _TensorCheckpoint.apply(function, *inputs)


def _reject_fp64(*tensors: torch.Tensor | None) -> None:
    if any(tensor is not None and tensor.dtype == torch.float64 for tensor in tensors):
        raise TypeError('exact projected-state routing does not support FP64 formal computation')


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    initial_state: torch.Tensor | None,
    read_topk: int,
    index_dim: int,
    chunk_size: int,
    state_dtype: str,
) -> tuple[int, int, int, int, int, int]:
    _reject_fp64(q, k, v, log_decay, beta, address, index_proj, gamma, initial_state)
    if q.ndim != 4 or k.shape != q.shape:
        raise ValueError(f'q and k must have shape [B, T, H, K], got {tuple(q.shape)} and {tuple(k.shape)}')
    if v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError(f'v must have shape [B, T, H, V], got {tuple(v.shape)}')
    if log_decay.shape != q.shape[:3] or beta.shape != q.shape[:3]:
        raise ValueError('log_decay and beta must have shape [B, T, H]')
    if address.ndim != 2 or address.shape[1] != q.shape[-1]:
        raise ValueError(f'address must have shape [E, K={q.shape[-1]}], got {tuple(address.shape)}')
    if index_proj.ndim != 2 or index_proj.shape[0] != q.shape[-1]:
        raise ValueError(f'index_proj must have shape [K={q.shape[-1]}, R], got {tuple(index_proj.shape)}')
    if gamma.ndim not in (0, 1) or (gamma.ndim == 1 and gamma.numel() not in (1, q.shape[2])):
        raise ValueError(f'gamma must be scalar or have shape [H={q.shape[2]}], got {tuple(gamma.shape)}')
    if initial_state is not None and initial_state.shape != (
        q.shape[0],
        q.shape[2],
        address.shape[0],
        q.shape[-1],
        v.shape[-1],
    ):
        raise ValueError(
            'initial_state must have shape [B, H, E, K, V], '
            f'got {tuple(initial_state.shape)}'
        )
    if read_topk < 1 or read_topk > address.shape[0]:
        raise ValueError(f'read_topk must be in [1, E={address.shape[0]}], got {read_topk}')
    if index_dim < 1 or index_dim > index_proj.shape[1] or index_dim > v.shape[-1]:
        raise ValueError(f'index_dim must be in [1, min(R, V)]=[1, {min(index_proj.shape[1], v.shape[-1])}]')
    if chunk_size < 1:
        raise ValueError(f'chunk_size must be positive, got {chunk_size}')
    if state_dtype not in ('fp32', 'input'):
        raise ValueError(f"state_dtype must be 'fp32' or 'input', got {state_dtype!r}")
    return q.shape[0], q.shape[1], q.shape[2], q.shape[-1], address.shape[0], v.shape[-1]


def _normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True).clamp_min(eps))


def _gamma_for_heads(gamma: torch.Tensor, heads: int) -> torch.Tensor:
    if gamma.ndim == 0:
        return gamma.reshape(1, 1, 1)
    if gamma.numel() == 1:
        return gamma.reshape(1, 1, 1)
    return gamma.reshape(1, heads, 1)


def _stable_selection_scores(scores: torch.Tensor, epsilon: float) -> torch.Tensor:
    expert = torch.arange(scores.shape[-1], device=scores.device, dtype=scores.dtype)
    return scores - epsilon * expert


def _run_exact_chunk(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_expert: torch.Tensor,
    write_gate: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    index_dim: int,
    read_topk: int,
    tie_break_epsilon: float,
    return_metadata: bool,
    forced_read_expert: torch.Tensor | None = None,
    forced_read_rank: torch.Tensor | None = None,
    forced_read_has_write: torch.Tensor | None = None,
    return_selected_state: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Run one causal chunk from a boundary state without state inversion."""

    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    experts = state.shape[2]
    outputs: list[torch.Tensor] = []
    selected_states: list[torch.Tensor] = []
    read_experts: list[torch.Tensor] = []
    read_weights: list[torch.Tensor] = []
    read_scores: list[torch.Tensor] = []
    static_scores: list[torch.Tensor] = []
    dynamic_scores: list[torch.Tensor] = []
    address_f = address.float()
    index_proj_f = index_proj.float()
    gamma_f = _gamma_for_heads(gamma.float(), heads)

    for token in range(length):
        q_t = q[:, token].float()
        k_t = k[:, token].float()
        v_t = v[:, token].float()
        decay_t = log_decay[:, token].float().exp()
        beta_t = beta[:, token].float()
        write_t = write_expert[:, token]
        gate_t = write_gate[:, token]

        write_state = state.gather(
            2,
            write_t[:, None, None, None, None].expand(batch, heads, 1, key_dim, value_dim),
        ).squeeze(2)
        decayed_state = write_state * decay_t[:, :, None, None]
        correction = torch.einsum('bhk,bhkv->bhv', k_t, decayed_state)
        update = beta_t[:, :, None] * gate_t[:, None, None] * (v_t - correction)
        updated_state = decayed_state + k_t[:, :, :, None] * update[:, :, None, :]
        updated_state = updated_state.to(dtype=state.dtype)
        scatter_index = write_t[:, None, None, None, None].expand(batch, heads, 1, key_dim, value_dim)
        state = state.scatter(2, scatter_index, updated_state[:, :, None])

        z_t = state[..., :index_dim]
        m_t = torch.einsum('bhk,kr->bhr', q_t, index_proj_f[:, :index_dim])
        static_t = torch.einsum('bhk,ek->bhe', q_t, address_f) * scale
        projected_state_t = torch.einsum('bhk,bhekr->bher', q_t, z_t)
        dynamic_t = torch.einsum('bhr,bher->bhe', m_t, projected_state_t)
        dynamic_t = dynamic_t * gamma_f
        combined_t = static_t + dynamic_t
        shared_scores_t = combined_t.mean(dim=1)
        selected_scores = _stable_selection_scores(shared_scores_t, tie_break_epsilon)
        if forced_read_expert is None:
            selected = torch.topk(selected_scores, k=read_topk, dim=-1, sorted=True).indices
        else:
            selected = forced_read_expert[:, token].to(device=q.device, dtype=torch.long)
        selected_weights = torch.softmax(shared_scores_t.gather(-1, selected), dim=-1)

        selected_state = state.gather(
            2,
            selected[:, None, :, None, None].expand(batch, heads, read_topk, key_dim, value_dim),
        )
        read_value = torch.einsum('bhk,bhrkv->bhrv', q_t * scale, selected_state)
        output_t = (read_value * selected_weights[:, None, :, None]).sum(dim=2)

        outputs.append(output_t)
        if return_selected_state:
            selected_states.append(selected_state)
        if return_metadata:
            read_experts.append(selected)
            read_weights.append(selected_weights)
            read_scores.append(shared_scores_t)
            static_scores.append(static_t.mean(dim=1))
            dynamic_scores.append(dynamic_t.mean(dim=1))

    output = torch.stack(outputs, dim=1)
    if not return_metadata:
        result: tuple[torch.Tensor, ...] = (output, state)
    else:
        result = (
            output,
            state,
            torch.stack(read_experts, dim=1),
            torch.stack(read_weights, dim=1),
            torch.stack(read_scores, dim=1),
            torch.stack(static_scores, dim=1),
            torch.stack(dynamic_scores, dim=1),
        )
    if return_selected_state:
        result = (*result, torch.stack(selected_states, dim=1))
    return result


def _gather_compact_events(x: torch.Tensor, event_tokens: torch.Tensor) -> torch.Tensor:
    """Gather ``[B, C, ...]`` values into an expert-major ``[B, E, ...]`` row."""

    batch, length = x.shape[:2]
    batch_index = torch.arange(batch, device=x.device, dtype=torch.long)[:, None, None]
    batch_index = batch_index.expand_as(event_tokens)
    flat_index = (batch_index * length + event_tokens.clamp_min(0)).reshape(-1)
    flat_x = x.reshape(batch * length, *x.shape[2:])
    return flat_x.index_select(0, flat_index).reshape(*event_tokens.shape, *x.shape[2:])


def _build_chunk_write_layout_reference(
    write_expert: torch.Tensor,
    experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build fixed-capacity compact write rows for one original-time chunk.

    The rows are expert-major and stable in token order.  The capacity is the
    chunk length, so the layout never needs a host-side count or a ragged
    allocation.  ``event_mask`` identifies the real writes in each row.
    """

    batch, length = write_expert.shape
    write_expert = write_expert.to(torch.long)
    one_hot = F.one_hot(write_expert, num_classes=experts).to(torch.int32)
    counts = one_hot.sum(dim=1)
    rank = one_hot.cumsum(dim=1).gather(-1, write_expert[..., None]).squeeze(-1) - 1
    batch_index = torch.arange(batch, device=write_expert.device, dtype=torch.long)[:, None]
    batch_index = batch_index.expand_as(write_expert)
    flat_slot = ((batch_index * experts + write_expert) * length + rank.to(torch.long)).reshape(-1)
    event_tokens = torch.zeros(batch * experts * length, device=write_expert.device, dtype=torch.int32)
    token_index = torch.arange(length, device=write_expert.device, dtype=torch.int32).expand(batch, length)
    event_tokens.scatter_(0, flat_slot, token_index.reshape(-1))
    event_tokens = event_tokens.reshape(batch, experts, length)
    event_mask = torch.arange(length, device=write_expert.device, dtype=torch.int32)[None, None, :] < counts[..., None]
    return event_tokens, event_mask, one_hot.cumsum(dim=1).to(torch.int32) - 1


def _next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _build_chunk_write_layout(
    write_expert: torch.Tensor,
    experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build compact write metadata on GPU without a dense one-hot temporary.

    The Triton path is intentionally limited to bounded fixed-capacity chunks.
    It is a metadata increment only.  The transition and exact readout still
    use the existing checkpointed reference path until their own formal gates
    are implemented.  CPU, unsupported chunk sizes and missing Triton retain
    the deterministic reference implementation.
    """

    # The Triton kernel uses a compact [batch, length] pointer layout.  A
    # sequence chunk is commonly a strided view of the full routing tensor,
    # especially for later chunks and batch > 1.  Materialize only this small
    # integer metadata tensor so the kernel cannot read across the parent
    # sequence stride.
    write_expert = write_expert.contiguous()
    if (
        triton is None
        or not write_expert.is_cuda
        or write_expert.ndim != 2
        or write_expert.shape[1] > _TRITON_METADATA_MAX_CHUNK
        or experts < 1
    ):
        return _build_chunk_write_layout_reference(write_expert, experts)

    batch, length = write_expert.shape
    block_c = _next_power_of_two(length)
    event_tokens = torch.empty((batch, experts, length), device=write_expert.device, dtype=torch.int32)
    event_mask = torch.empty((batch, experts, length), device=write_expert.device, dtype=torch.bool)
    rank_by_token = torch.empty((batch, length, experts), device=write_expert.device, dtype=torch.int32)
    _compact_write_metadata_kernel[(batch * experts,)](
        write_expert,
        event_tokens,
        event_mask,
        rank_by_token,
        length,
        experts,
        BLOCK_C=block_c,
        num_warps=4 if block_c <= 64 else 8,
    )
    return event_tokens, event_mask, rank_by_token


def _run_transition_first_chunk(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_expert: torch.Tensor,
    write_gate: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    index_dim: int,
    read_topk: int,
    tie_break_epsilon: float,
    return_metadata: bool,
    forced_read_expert: torch.Tensor | None = None,
    forced_read_rank: torch.Tensor | None = None,
    forced_read_has_write: torch.Tensor | None = None,
    compact_write_layout: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    return_selected_state: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Run one chunk as compact write transition followed by vectorized reads.

    The transition is evaluated in compact expert-major write order.  The
    first pass retains only the leading ``index_dim`` value channels needed by
    projected-state routing.  After routing selects the read experts, a second
    transition pass gathers full states only for those selected reads.  This
    removes the old full ``[expert, rank, head, key, value]`` State history
    while preserving causal reads and the checkpoint boundary semantics.
    """

    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    experts = address.shape[0]
    state_boundary = state.permute(0, 2, 1, 3, 4).contiguous()
    if compact_write_layout is None:
        event_tokens, event_mask, rank_by_token = _build_chunk_write_layout(write_expert, experts)
    else:
        event_tokens, event_mask, rank_by_token = compact_write_layout
    rank_by_token = rank_by_token.to(torch.long)

    event_k = _gather_compact_events(k, event_tokens)
    event_v = _gather_compact_events(v, event_tokens)
    event_decay = _gather_compact_events(log_decay, event_tokens)
    event_beta = _gather_compact_events(beta, event_tokens)
    event_gate = _gather_compact_events(write_gate.unsqueeze(-1), event_tokens).squeeze(-1)

    # The compact transition is key-side first.  Every rank updates all
    # expert rows in parallel, while invalid padded rows are identity events.
    # Keep only the projected channels in this pass.  The full state is
    # recomputed below after the sparse read choices are known.
    state_stream = state_boundary
    projected_event_states: list[torch.Tensor] = []
    for rank in range(length):
        active = event_mask[..., rank]
        k_rank = event_k[:, :, rank].float()
        v_rank = event_v[:, :, rank].float()
        decay_rank = event_decay[:, :, rank].float().exp()
        beta_rank = event_beta[:, :, rank].float()
        gate_rank = event_gate[:, :, rank].float()
        active_f = active[..., None]
        decay_rank = torch.where(active_f, decay_rank, torch.ones_like(decay_rank))
        beta_eff = beta_rank * gate_rank[..., None]
        beta_eff = torch.where(active_f, beta_eff, torch.zeros_like(beta_eff))

        state_float = state_stream.float()
        decayed_state = state_float * decay_rank[..., None, None]
        correction = torch.einsum('behk,behkv->behv', k_rank, decayed_state)
        update = beta_eff[..., None] * (v_rank - correction)
        updated_state = decayed_state + k_rank[..., None] * update[..., None, :]
        if state_stream.dtype != torch.float32:
            updated_state = updated_state.to(state_stream.dtype)
        state_stream = torch.where(active[..., None, None, None], updated_state, state_stream)
        projected_event_states.append(state_stream[..., :index_dim])

    projected_event_states_stacked = torch.stack(projected_event_states, dim=2)
    event_z = projected_event_states_stacked
    safe_rank = rank_by_token.permute(0, 2, 1).clamp_min(0)
    gather_rank = safe_rank[..., None, None, None].expand(batch, experts, length, heads, key_dim, index_dim)
    projected_state = event_z.gather(2, gather_rank)
    boundary_z = state_boundary[..., :index_dim].unsqueeze(2).expand(batch, experts, length, heads, key_dim, index_dim)
    has_write = rank_by_token.permute(0, 2, 1) >= 0
    projected_state = torch.where(has_write[..., None, None, None], projected_state, boundary_z)
    projected_state = projected_state.permute(0, 2, 3, 1, 4, 5).contiguous()

    # The fused readout indexes q as a compact [B, T, H, K] tensor.  Exact
    # routing normally supplies a time slice, whose batch stride still refers
    # to the full sequence, so make this boundary explicit once per chunk.
    q_float = q.float().contiguous()
    index_proj_float = index_proj.float()
    gamma_float = _gamma_for_heads(gamma.float(), heads)
    projected_query = torch.einsum('bthk,kr->bthr', q_float, index_proj_float[:, :index_dim])
    static_scores = torch.einsum('bthk,ek->bthe', q_float, address.float()) * scale
    projected_query_state = torch.einsum('bthk,bthekr->bther', q_float, projected_state)
    dynamic_scores = torch.einsum('bthr,bther->bthe', projected_query, projected_query_state)
    dynamic_scores = dynamic_scores * gamma_float.unsqueeze(1)
    combined_scores = static_scores + dynamic_scores
    shared_scores = combined_scores.mean(dim=2)
    selected_scores = _stable_selection_scores(shared_scores, tie_break_epsilon)
    if forced_read_expert is None:
        selected = torch.topk(selected_scores, k=read_topk, dim=-1, sorted=True).indices
    else:
        selected = forced_read_expert.to(device=q.device, dtype=torch.long)
    selected_weights = torch.softmax(shared_scores.gather(-1, selected), dim=-1)

    if forced_read_rank is None:
        selected_rank = rank_by_token.gather(-1, selected)
        selected_has_write = selected_rank >= 0
    else:
        selected_rank = forced_read_rank.to(device=q.device, dtype=torch.long)
        if forced_read_has_write is None:
            selected_has_write = selected_rank >= 0
        else:
            selected_has_write = forced_read_has_write.to(device=q.device, dtype=torch.bool)
    selected_rank = selected_rank.clamp_min(0)
    # Recompute the compact transition once, then retain only the full states
    # addressed by the sparse read decisions.  A flattened index_copy avoids
    # allocating [B, E, length, H, K, V] while keeping the selected state
    # connected to autograd through the transition pass.
    batch_index = torch.arange(batch, device=q.device, dtype=torch.long)[:, None, None].expand_as(selected)
    selected_boundary_state = state_boundary[batch_index, selected]
    selected_state_flat = selected_boundary_state.reshape(batch * length * read_topk, heads, key_dim, value_dim)
    state_stream = state_boundary
    for rank in range(length):
        active = event_mask[..., rank]
        k_rank = event_k[:, :, rank].float()
        v_rank = event_v[:, :, rank].float()
        decay_rank = event_decay[:, :, rank].float().exp()
        beta_rank = event_beta[:, :, rank].float()
        gate_rank = event_gate[:, :, rank].float()
        active_f = active[..., None]
        decay_rank = torch.where(active_f, decay_rank, torch.ones_like(decay_rank))
        beta_eff = beta_rank * gate_rank[..., None]
        beta_eff = torch.where(active_f, beta_eff, torch.zeros_like(beta_eff))

        state_float = state_stream.float()
        decayed_state = state_float * decay_rank[..., None, None]
        correction = torch.einsum('behk,behkv->behv', k_rank, decayed_state)
        update = beta_eff[..., None] * (v_rank - correction)
        updated_state = decayed_state + k_rank[..., None] * update[..., None, :]
        if state_stream.dtype != torch.float32:
            updated_state = updated_state.to(state_stream.dtype)
        state_stream = torch.where(active[..., None, None, None], updated_state, state_stream)

        matches = (selected_has_write & (selected_rank == rank)).reshape(-1)
        if matches.any():
            flat_slots = matches.nonzero(as_tuple=False).squeeze(-1)
            flat_batch = torch.div(flat_slots, length * read_topk, rounding_mode='floor')
            selected_experts = selected.reshape(-1).index_select(0, flat_slots)
            selected_rows = state_stream[flat_batch, selected_experts]
            selected_state_flat = selected_state_flat.index_copy(0, flat_slots, selected_rows)

    selected_state = selected_state_flat.reshape(batch, length, read_topk, heads, key_dim, value_dim)
    selected_state = torch.where(
        selected_has_write[..., None, None, None], selected_state, selected_boundary_state
    )
    read_value = torch.einsum('bthk,btrhkv->bthrv', q_float * scale, selected_state.float())
    output = (read_value * selected_weights[:, :, None, :, None]).sum(dim=3)

    final_state = state_stream.permute(0, 2, 1, 3, 4).contiguous()
    if not return_metadata:
        result: tuple[torch.Tensor, ...] = (output, final_state)
    else:
        result = (
            output,
            final_state,
            selected,
            selected_weights,
            shared_scores,
            static_scores.mean(dim=2),
            dynamic_scores.mean(dim=2),
        )
    if return_selected_state:
        result = (*result, selected_state)
    return result


def _triton_transition_supported(
    state: torch.Tensor,
    q: torch.Tensor,
    value_dim: int,
    index_dim: int,
    length: int,
) -> bool:
    return bool(
        triton is not None
        and state.is_cuda
        and q.is_cuda
        and state.dtype == torch.float32
        and q.shape[2] in (2, 8)
        and q.shape[-1] <= _TRITON_TRANSITION_MAX_KEY_DIM
        and value_dim == 128
        and index_dim <= _TRITON_TRANSITION_MAX_INDEX_DIM
        and length <= _TRITON_TRANSITION_MAX_CHUNK
        and q.shape[-1] == 64
    )


def _run_transition_first_chunk_triton(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_expert: torch.Tensor,
    write_gate: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    index_dim: int,
    read_topk: int,
    tie_break_epsilon: float,
    return_metadata: bool,
    return_compact_metadata: bool = False,
    forced_read_expert: torch.Tensor | None = None,
    forced_read_rank: torch.Tensor | None = None,
    forced_read_has_write: torch.Tensor | None = None,
    return_selected_state: bool = False,
    compact_write_layout: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run D with Triton compact transitions and selected full-state reads.

    The routing score and top-k selection remain ordinary tensor operations so
    their semantics can be compared directly with the reference.  The two
    recurrent scans are device kernels.  The first scan emits only projected
    event states and a final full state.  The second scan reconstructs exactly
    the selected full states from the chunk boundary without materialising a
    full event-state history.
    """

    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    experts = address.shape[0]
    if not _triton_transition_supported(state, q, value_dim, index_dim, length):
        raise RuntimeError(
            "D transition-first Triton path is unsupported for this "
            "shape/device. Select _use_triton_transition=False explicitly "
            "to run the reference path."
        )

    state_boundary = state.permute(0, 2, 1, 3, 4).contiguous()
    if compact_write_layout is None:
        event_tokens, event_mask, rank_by_token = _build_chunk_write_layout(write_expert, experts)
    else:
        event_tokens, event_mask, rank_by_token = compact_write_layout
    rank_by_token = rank_by_token.to(torch.long)
    event_k = _gather_compact_events(k, event_tokens).contiguous()
    event_v = _gather_compact_events(v, event_tokens).contiguous()
    event_decay = _gather_compact_events(log_decay, event_tokens).contiguous()
    event_beta = _gather_compact_events(beta, event_tokens).contiguous()
    event_gate = _gather_compact_events(write_gate.unsqueeze(-1), event_tokens).squeeze(-1).contiguous()
    event_mask = event_mask.contiguous()

    value_block = 32
    value_blocks = (value_dim + value_block - 1) // value_block
    max_chunks_per_stream = (length + 64 - 1) // 64
    state_after = torch.empty_like(state_boundary)
    chunk_states = torch.empty(
        (batch, experts, max_chunks_per_stream, heads, key_dim, value_dim),
        device=q.device,
        dtype=torch.float32,
    )
    projected_event_states = torch.empty(
        (batch, experts, length, heads, key_dim, index_dim),
        device=q.device,
        dtype=torch.float32,
    )
    _compact_transition_kernel[(batch * experts * heads * value_blocks,)](
        state_boundary,
        state_after,
        chunk_states,
        projected_event_states,
        event_k,
        event_v,
        event_decay,
        event_beta,
        event_gate,
        event_mask,
        batch,
        experts,
        heads,
        length,
        max_chunks_per_stream,
        key_dim=key_dim,
        value_dim=value_dim,
        index_dim=index_dim,
        CHUNK_SIZE=64,
        value_blocks=value_blocks,
        BLOCK_K=64,
        BLOCK_V=value_block,
        num_warps=4,
        num_stages=2,
    )

    q_float = q.float()
    index_proj_float = index_proj.float()
    gamma_float = _gamma_for_heads(gamma.float(), heads)
    projected_query = torch.einsum('bthk,kr->bthr', q_float, index_proj_float[:, :index_dim])
    static_scores = torch.einsum('bthk,ek->bthe', q_float, address.float()) * scale
    safe_rank = rank_by_token.permute(0, 2, 1).clamp_min(0)
    gather_rank = safe_rank[..., None, None, None].expand(batch, experts, length, heads, key_dim, index_dim)
    projected_state = projected_event_states.gather(2, gather_rank)
    boundary_z = state_boundary[..., :index_dim].unsqueeze(2).expand(batch, experts, length, heads, key_dim, index_dim)
    has_write = rank_by_token.permute(0, 2, 1) >= 0
    projected_state = torch.where(has_write[..., None, None, None], projected_state, boundary_z)
    projected_state = projected_state.permute(0, 2, 3, 1, 4, 5).contiguous()
    projected_query_state = torch.einsum('bthk,bthekr->bther', q_float, projected_state)
    dynamic_scores = torch.einsum('bthr,bther->bthe', projected_query, projected_query_state)
    dynamic_scores = dynamic_scores * gamma_float.unsqueeze(1)
    combined_scores = static_scores + dynamic_scores
    shared_scores = combined_scores.mean(dim=2)
    selected_scores = _stable_selection_scores(shared_scores, tie_break_epsilon)
    if forced_read_expert is None:
        selected = torch.topk(selected_scores, k=read_topk, dim=-1, sorted=True).indices
    else:
        selected = forced_read_expert.to(device=q.device, dtype=torch.long)
    selected_weights = torch.softmax(shared_scores.gather(-1, selected), dim=-1)

    if forced_read_rank is None:
        selected_rank = rank_by_token.gather(-1, selected)
        selected_has_write = selected_rank >= 0
    else:
        selected_rank = forced_read_rank.to(device=q.device, dtype=torch.long)
        selected_has_write = (
            selected_rank >= 0
            if forced_read_has_write is None
            else forced_read_has_write.to(device=q.device, dtype=torch.bool)
        )
    selected_rank_for_kernel = selected_rank.to(torch.int32).contiguous()
    selected_expert_for_kernel = selected.to(torch.int32).contiguous()
    if return_selected_state:
        selected_state = torch.empty(
            (batch, length, read_topk, heads, key_dim, value_dim),
            device=q.device,
            dtype=torch.float32,
        )
        _selected_state_kernel[(batch * length * read_topk * heads * value_blocks,)](
            state_boundary,
            chunk_states,
            selected_state,
            event_k,
            event_v,
            event_decay,
            event_beta,
            event_gate,
            event_mask,
            selected_expert_for_kernel,
            selected_rank_for_kernel,
            selected_has_write.contiguous(),
            batch,
            experts,
            heads,
            length,
            read_topk,
            max_chunks_per_stream,
            key_dim=key_dim,
            value_dim=value_dim,
            CHUNK_SIZE=64,
            value_blocks=value_blocks,
            BLOCK_K=64,
            BLOCK_V=value_block,
            num_warps=4,
            num_stages=2,
        )
        read_value = torch.einsum('bthk,btrhkv->bthrv', q_float * scale, selected_state)
        output = (read_value * selected_weights[:, :, None, :, None]).sum(dim=3)
    else:
        output = torch.empty(
            (batch, length, heads, value_dim),
            device=q.device,
            dtype=torch.float32,
        )
        _selected_readout_kernel[(batch * length * heads * value_blocks,)](
            state_boundary,
            chunk_states,
            output,
            event_k,
            event_v,
            event_decay,
            event_beta,
            event_gate,
            event_mask,
            q_float,
            selected_expert_for_kernel,
            selected_rank_for_kernel,
            selected_has_write.contiguous(),
            selected_weights.contiguous(),
            experts,
            heads,
            length,
            max_chunks_per_stream,
            scale,
            key_dim=key_dim,
            value_dim=value_dim,
            CHUNK_SIZE=64,
            value_blocks=value_blocks,
            BLOCK_K=64,
            BLOCK_V=value_block,
            READ_TOPK=read_topk,
            num_warps=4,
            num_stages=2,
        )
    final_state = state_after.permute(0, 2, 1, 3, 4).contiguous()
    result: tuple[torch.Tensor, ...]
    if return_metadata:
        result = (
            output,
            final_state,
            selected,
            selected_weights,
            shared_scores,
            static_scores.mean(dim=2),
            dynamic_scores.mean(dim=2),
        )
    else:
        result = (output, final_state)
    if return_compact_metadata:
        selected_rank = rank_by_token.gather(-1, selected.to(torch.long))
        selected_has_write = selected_rank >= 0
        result = (*result, event_tokens, event_mask, rank_by_token, selected_rank, selected_has_write)
    if return_selected_state:
        result = (*result, selected_state)
    return result


def _scatter_compact_event_gradient(
    event_gradient: torch.Tensor,
    event_tokens: torch.Tensor,
    event_mask: torch.Tensor,
    batch: int,
    length: int,
) -> torch.Tensor:
    """Scatter an expert-major event gradient back to the original time axis."""

    tail_shape = event_gradient.shape[3:]
    if event_gradient.ndim == 3:
        tail_shape = ()
        mask = event_mask
    else:
        mask = event_mask[(...,) + (None,) * (event_gradient.ndim - 3)]
    values = event_gradient * mask
    batch_index = torch.arange(batch, device=event_tokens.device, dtype=torch.long)[:, None, None]
    batch_index = batch_index.expand_as(event_tokens)
    flat_index = (batch_index * length + event_tokens.to(torch.long)).reshape(-1)
    output = torch.zeros((batch * length, *tail_shape), device=event_gradient.device, dtype=event_gradient.dtype)
    output.index_add_(0, flat_index, values.reshape(-1, *tail_shape))
    return output.reshape(batch, length, *tail_shape)


def _official_compact_final_state_backward(
    state: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_gate: torch.Tensor,
    grad_final_state: torch.Tensor,
    compact_write_layout: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the official GDN chunk backward for D's compact write transition.

    This helper covers only the final-state adjoint.  It intentionally omits
    the sparse readout and dynamic routing adjoints, which remain in the
    reference graph.  Compact expert rows are flattened into independent GDN
    sequences, and invalid padded rows are masked after the official backward.
    """

    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from fla.ops.gated_delta_rule.chunk_bwd import chunk_gated_delta_rule_bwd
    from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra

    batch, length, heads, key_dim = k.shape
    experts = state.shape[2]
    value_dim = v.shape[-1]
    event_tokens, event_mask, _ = compact_write_layout
    event_k = _gather_compact_events(k, event_tokens).float().contiguous()
    event_v = _gather_compact_events(v, event_tokens).float().contiguous()
    event_decay = _gather_compact_events(log_decay, event_tokens).float().contiguous()
    event_beta = _gather_compact_events(beta, event_tokens).float().contiguous()
    event_gate = _gather_compact_events(write_gate.unsqueeze(-1), event_tokens).squeeze(-1).float().contiguous()

    active = event_mask[..., None]
    event_k = event_k.masked_fill(~active[..., None], 0.0)
    event_v = event_v.masked_fill(~active[..., None], 0.0)
    event_decay = event_decay.masked_fill(~active, 0.0)
    event_beta = event_beta.masked_fill(~active, 0.0)
    event_gate = event_gate.masked_fill(~event_mask, 0.0)

    flat_batch = batch * experts
    compact_k = event_k.reshape(flat_batch, length, heads, key_dim)
    compact_v = event_v.reshape(flat_batch, length, heads, value_dim)
    compact_decay = event_decay.reshape(flat_batch, length, heads)
    compact_beta = event_beta.reshape(flat_batch, length, heads)
    compact_gate = event_gate.reshape(flat_batch, length)
    compact_mask = event_mask.reshape(flat_batch, length)
    cumulative_decay = compact_decay.cumsum(dim=1)
    effective_beta = compact_beta * compact_gate[..., None]
    initial_state = state.permute(0, 2, 1, 3, 4).reshape(flat_batch, heads, key_dim, value_dim).contiguous()
    dht = grad_final_state.permute(0, 2, 1, 3, 4).reshape(flat_batch, heads, key_dim, value_dim).float().contiguous()

    # The official GDN kernels use the same gated-delta transition as D's
    # compact write stream.  A zero query/output adjoint isolates the final
    # state path while retaining the exact WY/UT inter- and intra-chunk bwd.
    w, u, A = chunk_gated_delta_rule_fwd_intra(
        k=compact_k,
        v=compact_v,
        g=cumulative_decay,
        beta=effective_beta,
        chunk_size=64,
    )
    h, v_new, _ = chunk_gated_delta_rule_fwd_h(
        k=compact_k,
        w=w,
        u=u,
        g=cumulative_decay,
        initial_state=initial_state,
        output_final_state=False,
        chunk_size=64,
    )
    zero_q = torch.zeros_like(compact_k)
    zero_output_gradient = torch.zeros_like(compact_v)
    _, dcompact_k, dcompact_v, dcompact_beta, dcompact_decay, dcompact_state, _, _ = chunk_gated_delta_rule_bwd(
        q=zero_q,
        k=compact_k,
        v=compact_v,
        g=cumulative_decay,
        beta=effective_beta,
        A=A,
        scale=1.0,
        initial_state=initial_state,
        do=zero_output_gradient,
        dht=dht,
        chunk_size=64,
        w=w,
        v_new=v_new,
        h=h,
    )

    # GDN returns the adjoint of cumulative log decay.  D's input stores the
    # per-event increment, so apply the reverse cumulative sum before scatter.
    dcompact_decay = torch.flip(
        torch.cumsum(torch.flip(dcompact_decay, dims=(1,)), dim=1),
        dims=(1,),
    )
    d_beta_eff = dcompact_beta
    dcompact_beta = d_beta_eff * compact_gate[..., None]
    dcompact_gate = (d_beta_eff * compact_beta).sum(dim=2)
    dcompact_k = dcompact_k.reshape(batch, experts, length, heads, key_dim)
    dcompact_v = dcompact_v.reshape(batch, experts, length, heads, value_dim)
    dcompact_decay = dcompact_decay.reshape(batch, experts, length, heads)
    dcompact_beta = dcompact_beta.reshape(batch, experts, length, heads)
    dcompact_gate = dcompact_gate.reshape(batch, experts, length)
    dstate = dcompact_state.reshape(batch, experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4).contiguous()
    return (
        dstate,
        _scatter_compact_event_gradient(dcompact_k, event_tokens, event_mask, batch, length),
        _scatter_compact_event_gradient(dcompact_v, event_tokens, event_mask, batch, length),
        _scatter_compact_event_gradient(dcompact_decay, event_tokens, event_mask, batch, length),
        _scatter_compact_event_gradient(dcompact_beta, event_tokens, event_mask, batch, length),
        _scatter_compact_event_gradient(dcompact_gate, event_tokens, event_mask, batch, length),
    )


def _sparse_readout_partial_backward(
    q: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    selected_expert: torch.Tensor,
    selected_state: torch.Tensor,
    grad_output: torch.Tensor,
    scale: float,
    index_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return explicit adjoints for D's sparse output and selected scores.

    The forward route is discrete, so selected expert IDs are treated as
    constants.  The selected read weights are recomputed from the continuous
    static and projected-state scores.  This helper covers the output-side
    adjoints for ``q``, the address matrix, ``index_proj`` and ``gamma``.  It
    also returns the sparse selected-state adjoint for a future transition
    backward.  The latter is deliberately not folded into the write-stream
    gradient here, which makes this a composable partial backward instead of
    silently using a PyTorch reference graph.
    """

    batch, length, heads, key_dim = q.shape
    read_topk = selected_expert.shape[-1]
    q_float = q.float()
    address_float = address.float()
    index_proj_float = index_proj.float()
    selected_state = selected_state.float()
    selected_address = address_float.index_select(
        0, selected_expert.reshape(-1).to(torch.long)
    ).reshape(batch, length, read_topk, key_dim)
    selected_state_index = selected_state[..., :index_dim]

    projected_query = torch.einsum(
        'bthk,kj->bthj', q_float, index_proj_float[:, :index_dim]
    )
    projected_query_state = torch.einsum(
        'bthk,btrhkj->bthrj', q_float, selected_state_index
    )
    dynamic_base = torch.einsum(
        'bthj,bthrj->bthr', projected_query, projected_query_state
    )
    static_selected = torch.einsum(
        'bthk,btrk->bthr', q_float, selected_address
    ) * scale
    gamma_heads = gamma_float = gamma.float().reshape(-1)
    if gamma_heads.numel() == 1:
        gamma_by_head = gamma_heads.reshape(1, 1, 1, 1)
    else:
        gamma_by_head = gamma_heads.reshape(1, 1, heads, 1)
    dynamic_selected = dynamic_base * gamma_by_head
    selected_scores = (static_selected + dynamic_selected).mean(dim=2)
    read_weights = torch.softmax(selected_scores, dim=-1)

    read_value = torch.einsum(
        'bthk,btrhkv->bthrv', q_float * scale, selected_state
    )
    grad_output = grad_output.float()
    d_read_value = grad_output.unsqueeze(3) * read_weights[:, :, None, :, None]
    d_selected_state = torch.einsum(
        'bthrv,bthk->btrhkv', d_read_value, q_float * scale
    )
    d_read_weight = (grad_output.unsqueeze(3) * read_value).sum(dim=(2, 4))
    d_selected_score = read_weights * (
        d_read_weight - (d_read_weight * read_weights).sum(dim=-1, keepdim=True)
    )
    d_shared_per_head = d_selected_score.unsqueeze(2) / heads

    d_q = torch.einsum(
        'bthrv,btrhkv->bthk', d_read_value, selected_state
    ) * scale
    d_q = d_q + torch.einsum(
        'bthr,btrk->bthk', d_shared_per_head, selected_address
    ) * scale
    d_dynamic = d_shared_per_head * gamma_by_head
    d_q = d_q + torch.einsum(
        'bthr,bthj,btrhkj->bthk', d_dynamic, projected_query, selected_state_index
    )
    d_projected_query = d_dynamic.unsqueeze(-1) * projected_query_state
    d_q = d_q + torch.einsum(
        'bthj,kj->bthk', d_projected_query.sum(dim=3), index_proj_float[:, :index_dim]
    )
    d_index_proj_used = torch.einsum(
        'bthj,bthk->kj', d_projected_query.sum(dim=3), q_float
    )
    d_index_proj = torch.zeros_like(index_proj_float)
    d_index_proj[:, :index_dim] = d_index_proj_used
    d_address = torch.zeros_like(address_float)
    d_address.index_add_(
        0,
        selected_expert.reshape(-1).to(torch.long),
        (d_shared_per_head * scale).unsqueeze(-1).mul(q_float.unsqueeze(3)).sum(dim=2).reshape(-1, key_dim),
    )
    if gamma_heads.numel() == 1:
        d_gamma = (d_shared_per_head * dynamic_base).sum().reshape_as(gamma)
    else:
        d_gamma = (d_shared_per_head * dynamic_base).sum(dim=(0, 1, 3)).reshape_as(gamma)
    d_selected_state[..., :index_dim] = d_selected_state[..., :index_dim] + torch.einsum(
        'bthr,bthj,bthk->btrhkj', d_dynamic, projected_query, q_float
    )
    return d_q, d_address, d_index_proj, d_gamma, d_selected_state


def _exact_shared_transition_backward(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_expert: torch.Tensor,
    write_gate: torch.Tensor,
    selected_expert: torch.Tensor,
    selected_weight: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    grad_output: torch.Tensor | None,
    grad_final_state: torch.Tensor | None,
    scale: float,
    index_dim: int,
    selected_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, ...]:
    """Compose selected-state VJP with the shared Triton transition VJP."""

    from fla.ops.state_moe.sparse_readout import selected_state_vjp
    from fla.ops.state_moe.transition_adjoint import compact_transition_adjoint
    from fla.ops.state_moe.write_only_core import compact_write_transition

    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    experts = address.shape[0]
    chunk_size = min(64, max(1, length))
    write_plan = WritePlan.build(write_expert.to(torch.int32), experts, chunk_size)
    read_plan = ReadPlan.build(
        selected_expert.to(torch.int32),
        selected_weight,
        write_expert.to(torch.int32),
        write_plan,
    )
    sorted_tokens = write_plan.sorted_token_ids.to(torch.long)
    flat_k = k.reshape(batch * length, heads, key_dim)
    flat_v = v.reshape(batch * length, heads, value_dim)
    flat_g = log_decay.reshape(batch * length, heads)
    flat_beta = beta.reshape(batch * length, heads)
    flat_gate = write_gate.reshape(batch * length)
    raw_event_k = flat_k.index_select(0, sorted_tokens).unsqueeze(0).to(torch.bfloat16).contiguous()
    raw_event_v = flat_v.index_select(0, sorted_tokens).unsqueeze(0).to(torch.bfloat16).contiguous()
    raw_event_g = flat_g.index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    raw_event_beta = flat_beta.index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    raw_event_gate = flat_gate.index_select(0, sorted_tokens).contiguous()
    compact_initial = state.permute(0, 2, 1, 3, 4).reshape(
        1, batch * experts, heads, key_dim, value_dim
    ).contiguous()
    initial_public = state
    chunk_states, event_v_new, event_g_cumsum, _ = compact_write_transition(
        raw_event_k,
        raw_event_v,
        raw_event_g,
        raw_event_beta,
        compact_initial,
        write_plan,
        event_gate=raw_event_gate,
    )
    if grad_output is None:
        d_selected_state = torch.zeros(
            batch,
            length,
            read_plan.topk,
            heads,
            key_dim,
            value_dim,
            device=q.device,
            dtype=torch.float32,
        )
        d_q = torch.zeros_like(q)
        d_address = torch.zeros_like(address)
        d_index_proj = torch.zeros_like(index_proj)
        d_gamma = torch.zeros_like(gamma)
    else:
        if selected_state is not None:
            selected_recomputed = None
            selected_state = selected_state.detach()
        else:
            selected_recomputed = None
        with torch.no_grad():
            if selected_state is None:
                selected_recomputed = _run_transition_first_chunk_triton(
                    state,
                    q,
                    k,
                    v,
                    log_decay,
                    beta,
                    write_expert,
                    write_gate,
                    address,
                    index_proj,
                    gamma,
                    scale,
                    index_dim,
                    read_plan.topk,
                    1e-7,
                    True,
                    False,
                    forced_read_expert=selected_expert,
                    forced_read_rank=read_plan.latest_rank.reshape(batch, length, read_plan.topk),
                    forced_read_has_write=read_plan.latest_rank.reshape(batch, length, read_plan.topk) >= 0,
                    return_selected_state=True,
                )
                selected_state = selected_recomputed[7]
        d_q, d_address, d_index_proj, d_gamma, d_selected_state = _sparse_readout_partial_backward(
            q,
            address,
            index_proj,
            gamma,
            selected_expert,
            selected_state,
            grad_output,
            scale,
            index_dim,
        )

    route_grads = selected_state_vjp(
        d_selected_state,
        q,
        raw_event_k,
        event_v_new,
        event_g_cumsum,
        chunk_states,
        initial_public,
        write_plan,
        read_plan,
    )
    transition_result = compact_transition_adjoint(
        raw_event_k,
        raw_event_v,
        raw_event_g,
        raw_event_beta,
        compact_initial,
        write_plan,
        d_event_k=route_grads[1],
        d_event_v_new=route_grads[2],
        d_event_g_cumsum=route_grads[3],
        d_chunk_state=route_grads[4],
        d_initial_state=route_grads[5],
        d_final_state=grad_final_state,
        event_gate=raw_event_gate,
        backend="triton",
    )

    def scatter(gradient: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        flat = torch.zeros(
            batch * length,
            *gradient.shape[1:],
            device=gradient.device,
            dtype=gradient.dtype,
        )
        flat.index_add_(0, sorted_tokens, gradient)
        return flat.reshape_as(source).to(source.dtype)

    d_initial = transition_result.d_initial
    if d_initial.ndim == 5 and d_initial.shape[0] == 1:
        d_initial = d_initial[0]
    d_state = d_initial.reshape(batch, experts, heads, key_dim, value_dim).permute(
        0, 2, 1, 3, 4
    ).contiguous().to(state.dtype)
    d_gate = transition_result.d_event_gate
    if d_gate is not None:
        d_gate = scatter(d_gate, write_gate)
    return (
        d_state,
        d_q.to(q.dtype),
        scatter(transition_result.d_event_k, k),
        scatter(transition_result.d_event_v, v),
        scatter(transition_result.d_event_g, log_decay),
        scatter(transition_result.d_event_beta, beta),
        d_gate,
        d_address.to(address.dtype),
        d_index_proj.to(index_proj.dtype),
        d_gamma.to(gamma.dtype),
    )


class _TritonTransitionFirstChunkFunction(torch.autograd.Function):
    """Use Triton for forward and explicit sparse-readout partial backward.

    The forward uses the tiled selected-state readout and does not retain a
    selected-state buffer.  The partial backward recomputes that bounded
    buffer only when it needs the explicit sparse-state adjoint.  It uses the
    official GDN WY/UT backward for an optional final-state adjoint and
    explicit tensor adjoints for the sparse output.  Write-stream gradients
    from sparse state reads remain an explicit follow-up composition point.
    """

    @staticmethod
    def forward(
        ctx,
        state,
        q,
        k,
        v,
        log_decay,
        beta,
        write_expert,
        write_gate,
        address,
        index_proj,
        gamma,
        scale,
        index_dim,
        read_topk,
        tie_break_epsilon,
    ):
        ctx.save_for_backward(
            state,
            q,
            k,
            v,
            log_decay,
            beta,
            write_expert,
            write_gate,
            address,
            index_proj,
            gamma,
        )
        ctx.scale = scale
        ctx.index_dim = index_dim
        ctx.read_topk = read_topk
        ctx.tie_break_epsilon = tie_break_epsilon
        with torch.no_grad():
            result = _run_transition_first_chunk_triton(
                state,
                q,
                k,
                v,
                log_decay,
                beta,
                write_expert,
                write_gate,
                address,
                index_proj,
                gamma,
                scale,
                index_dim,
                read_topk,
                tie_break_epsilon,
                True,
                True,
                return_selected_state=False,
            )
            output, final_state, selected_expert = result[:3]
        ctx.selected_expert = selected_expert.detach()
        ctx.selected_weights = result[3].detach()
        ctx.compact_write_layout = tuple(tensor.detach() for tensor in result[7:10])
        ctx.selected_rank = result[10].detach()
        ctx.selected_has_write = result[11].detach()
        # The tiled forward readout writes output directly.  Keep the
        # selected-state materialization exclusively in backward recompute,
        # where _exact_shared_transition_backward already has the same causal
        # selected-ID and rank replay contract.
        ctx.selected_state = None
        ctx.production_transition = _triton_transition_supported(
            state, q, v.shape[-1], index_dim, q.shape[1]
        )
        return output, final_state

    @staticmethod
    def backward(ctx, grad_output, grad_final_state):
        state, q, k, v, log_decay, beta, write_expert, write_gate, address, index_proj, gamma = ctx.saved_tensors
        result: list[torch.Tensor | None] = [None] * 15

        if ctx.production_transition:
            gradients = _exact_shared_transition_backward(
                state,
                q,
                k,
                v,
                log_decay,
                beta,
                write_expert,
                write_gate,
                ctx.selected_expert,
                ctx.selected_weights,
                address,
                index_proj,
                gamma,
                grad_output,
                grad_final_state,
                ctx.scale,
                ctx.index_dim,
                selected_state=ctx.selected_state,
            )
            for position, gradient, source in zip(
                (0, 1, 2, 3, 4, 5, 7, 8, 9, 10),
                gradients,
                (state, q, k, v, log_decay, beta, write_gate, address, index_proj, gamma),
            ):
                if gradient is not None and source.requires_grad:
                    result[position] = gradient.to(dtype=source.dtype)
            return tuple(result)

        dstate = dk = dv = dlog_decay = dbeta = dwrite_gate = None
        if (
            grad_final_state is not None
            and _triton_transition_supported(state, q, v.shape[-1], ctx.index_dim, q.shape[1])
        ):
            dstate, dk, dv, dlog_decay, dbeta, dwrite_gate = _official_compact_final_state_backward(
                state,
                k,
                v,
                log_decay,
                beta,
                write_gate,
                grad_final_state,
                ctx.compact_write_layout,
            )

        d_q = d_address = d_index_proj = d_gamma = None
        if grad_output is not None:
            # Recompute only the selected sparse state buffer.  The forward
            # selected IDs and causal ranks are replayed exactly from ctx.
            with torch.no_grad():
                recomputed = _run_transition_first_chunk_triton(
                    state,
                    q,
                    k,
                    v,
                    log_decay,
                    beta,
                    write_expert,
                    write_gate,
                    address,
                    index_proj,
                    gamma,
                    ctx.scale,
                    ctx.index_dim,
                    ctx.read_topk,
                    ctx.tie_break_epsilon,
                    True,
                    False,
                    forced_read_expert=ctx.selected_expert,
                    forced_read_rank=ctx.selected_rank,
                    forced_read_has_write=ctx.selected_has_write,
                    return_selected_state=True,
                    compact_write_layout=ctx.compact_write_layout,
                )
                selected_state = recomputed[7]
                d_q, d_address, d_index_proj, d_gamma, d_selected_state = _sparse_readout_partial_backward(
                    q,
                    address,
                    index_proj,
                    gamma,
                    ctx.selected_expert,
                    selected_state,
                    grad_output,
                    ctx.scale,
                    ctx.index_dim,
                )
                ctx.transition_adjoint_bridge = _build_compact_transition_adjoint_bridge(
                    d_selected_state,
                    state,
                    ctx.selected_expert,
                    ctx.selected_rank,
                    ctx.selected_has_write,
                    ctx.compact_write_layout,
                    grad_final_state=grad_final_state,
                )

        def assign(position: int, gradient: torch.Tensor | None, source: torch.Tensor) -> None:
            if not source.requires_grad:
                return
            if gradient is None:
                gradient = torch.zeros_like(source)
            result[position] = gradient.to(dtype=source.dtype)

        assign(0, dstate, state)
        assign(1, d_q, q)
        assign(2, dk, k)
        assign(3, dv, v)
        assign(4, dlog_decay, log_decay)
        assign(5, dbeta, beta)
        assign(7, dwrite_gate, write_gate)
        assign(8, d_address, address)
        assign(9, d_index_proj, index_proj)
        assign(10, d_gamma, gamma)
        return tuple(result)


def _compact_metadata(
    write_expert: torch.Tensor,
    write_scores: torch.Tensor,
    write_gate: torch.Tensor,
    read_expert: torch.Tensor,
    read_weight: torch.Tensor,
    read_scores: torch.Tensor,
    static_read_scores: torch.Tensor,
    dynamic_read_scores: torch.Tensor,
    experts: int,
    chunk_size: int,
) -> ExactRouteMetadata:
    batch, length = write_expert.shape
    time_index = torch.arange(length, device=write_expert.device, dtype=torch.long).expand(batch, length)
    sort_key = write_expert.to(torch.long) * length + time_index
    sort_order = torch.argsort(sort_key, dim=1, stable=True)
    write_tokens = time_index.gather(1, sort_order).to(torch.int32)
    write_experts = write_expert.gather(1, sort_order).to(torch.int32)
    inverse_order = torch.empty_like(sort_order, dtype=torch.int32)
    compact_position = time_index.to(torch.int32)
    inverse_order.scatter_(1, sort_order, compact_position)

    ones = torch.ones_like(write_expert, dtype=torch.int32)
    counts = torch.zeros(batch, experts, device=write_expert.device, dtype=torch.int32)
    counts.scatter_add_(1, write_expert, ones)
    write_offsets = torch.cat(
        [torch.zeros(batch, 1, device=write_expert.device, dtype=torch.int32), counts.cumsum(dim=1)],
        dim=1,
    )
    starts = write_offsets[:, :-1].gather(1, write_expert)
    write_rank = inverse_order - starts
    write_chunk_id = torch.div(write_rank, chunk_size, rounding_mode='floor')
    compact_chunk_counts = torch.div(counts + chunk_size - 1, chunk_size, rounding_mode='floor')
    compact_chunk_offsets = torch.cat(
        [
            torch.zeros(batch, 1, device=write_expert.device, dtype=torch.int32),
            compact_chunk_counts.cumsum(dim=1),
        ],
        dim=1,
    )

    prefix_counts = F.one_hot(write_expert, num_classes=experts).to(torch.int32).cumsum(dim=1)
    read_to_write_rank = prefix_counts.gather(-1, read_expert.to(torch.long)) - 1
    read_to_write_chunk = torch.where(
        read_to_write_rank >= 0,
        torch.div(read_to_write_rank, chunk_size, rounding_mode='floor'),
        torch.full_like(read_to_write_rank, -1),
    )
    return ExactRouteMetadata(
        write_expert=write_expert.to(torch.int32),
        write_scores=write_scores,
        write_gate=write_gate,
        write_tokens=write_tokens,
        write_experts=write_experts,
        write_offsets=write_offsets,
        write_rank=write_rank,
        write_chunk_id=write_chunk_id,
        inverse_write_order=inverse_order,
        compact_chunk_offsets=compact_chunk_offsets,
        read_expert=read_expert.to(torch.int32),
        read_weight=read_weight,
        read_scores=read_scores,
        static_read_scores=static_read_scores,
        dynamic_read_scores=dynamic_read_scores,
        read_to_write_rank=read_to_write_rank.to(torch.int32),
        read_to_write_chunk=read_to_write_chunk.to(torch.int32),
        chunk_size=chunk_size,
    )


def build_exact_shared_plans(
    write_expert: torch.Tensor,
    read_expert: torch.Tensor,
    read_weight: torch.Tensor,
    *,
    num_experts: int,
    chunk_size: int,
    selected_rank: torch.Tensor | None = None,
) -> tuple[WritePlan, ReadPlan]:
    """Map exact route metadata to the shared production plan ABI.

    The helper preserves the selected IDs from exact forward.  When
    ``selected_rank`` is provided, it verifies causal rank consistency against
    the shared plan before a production write/read bridge is called.
    """

    write_plan = WritePlan.build(write_expert, num_experts, chunk_size)
    read_plan = ReadPlan.build(read_expert, read_weight, write_expert, write_plan)
    if selected_rank is not None:
        expected_rank = read_plan.latest_rank.reshape_as(selected_rank)
        if not torch.equal(expected_rank.to(selected_rank.device), selected_rank.to(expected_rank.device)):
            raise ValueError("exact selected_rank does not match shared ReadPlan.latest_rank")
    return write_plan, read_plan


def exact_projected_state_routing(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    *,
    read_topk: int = 2,
    index_dim: int | None = None,
    chunk_size: int = 64,
    scale: float | None = None,
    normalize_qk: bool = True,
    normalize_address: bool = True,
    norm_eps: float = 1e-6,
    tie_break_epsilon: float = 1e-7,
    initial_state: torch.Tensor | None = None,
    state_dtype: str = 'fp32',
    use_checkpoint: bool = True,
    return_final_state: bool = True,
    return_metadata: bool = False,
    _transition_first: bool = True,
    _use_triton_transition: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, ExactRouteMetadata | None]:
    """Run exact current-state projected routing.

    Args:
        q, k (torch.Tensor):
            Shared query and key projections with shape ``[B, T, H, K]``.
        v (torch.Tensor):
            Shared value projection with shape ``[B, T, H, V]``.
        log_decay (torch.Tensor):
            Per-head log decay with shape ``[B, T, H]``.  Values should be
            non-positive.  Only the selected write expert is decayed.
        beta (torch.Tensor):
            Base delta strength in ``[0, 1]`` with shape ``[B, T, H]``.
        address (torch.Tensor):
            Shared expert address matrix with shape ``[E, K]``.
        index_proj (torch.Tensor):
            Query-to-index projection with shape ``[K, R]``.
        gamma (torch.Tensor):
            Scalar dynamic-score gate, either scalar or shape ``[H]``.
        read_topk (int, Optional):
            Number of shared experts read by each token. Default: `2`.
        index_dim (int, Optional):
            Number of leading value channels used by the projected index.
            Default: the full width of `index_proj`.
        chunk_size (int, Optional):
            Causal checkpoint/recompute chunk size. Default: `64`.
        scale (float, Optional):
            Query/output and static routing scale. Default: ``K**-0.5``.
        normalize_qk (bool, Optional):
            Normalize q and k in FP32 before routing and state updates.
            Default: `True`.
        normalize_address (bool, Optional):
            Normalize each expert address in FP32. Default: `True`.
        initial_state (torch.Tensor, Optional):
            State with shape ``[B, H, E, K, V]``. Default: zero state.
        state_dtype (str, Optional):
            `fp32` uses FP32 recurrent accumulation for BF16 inputs. `input`
            stores recurrent state in the input dtype. Default: `fp32`.
        use_checkpoint (bool, Optional):
            Recompute each chunk during backward. Default: `True`.
        return_final_state (bool, Optional):
            Return the final recurrent state. Default: `True`.
        return_metadata (bool, Optional):
            Return compact route metadata for diagnostics or a future kernel.
            Default: `False`.
        _transition_first (bool, Optional):
            Internal switch used by the independent token reference.  The
            public/default candidate uses the compact transition-first path.
        _use_triton_transition (bool, Optional):
            Use the D transition-first Triton kernels when the shape is
            supported.  The fused forward is paired with a reference-graph
            backward until the gradient kernel passes its own gate.

    Returns:
        A tuple ``(output, final_state, metadata)``.  ``output`` has shape
        ``[B, T, H, V]``.  The final two entries are `None` when disabled.
    """

    batch, length, heads, key_dim, experts, value_dim = _validate_inputs(
        q,
        k,
        v,
        log_decay,
        beta,
        address,
        index_proj,
        gamma,
        initial_state,
        read_topk,
        index_dim if index_dim is not None else index_proj.shape[1],
        chunk_size,
        state_dtype,
    )
    if index_dim is None:
        index_dim = index_proj.shape[1]
    if scale is None:
        scale = key_dim**-0.5

    if normalize_qk:
        q_work = _normalize(q, norm_eps)
        k_work = _normalize(k, norm_eps)
    else:
        q_work = q.float()
        k_work = k.float()
    v_work = v.float()
    address_work = address.float()
    if normalize_address:
        address_work = _normalize(address_work, norm_eps)

    write_per_head = torch.einsum('bthk,ek->bthe', k_work, address_work) * scale
    write_scores = write_per_head.mean(dim=2)
    selection_scores = _stable_selection_scores(write_scores, tie_break_epsilon)
    write_expert = selection_scores.argmax(dim=-1)
    write_gate = torch.sigmoid(write_scores.gather(-1, write_expert[..., None]).squeeze(-1))

    state_compute_dtype = torch.float32 if state_dtype == 'fp32' else q.dtype
    if state_compute_dtype == torch.float64:
        raise TypeError('state_dtype cannot select FP64 recurrent state')
    if initial_state is None:
        state = torch.zeros(
            batch,
            heads,
            experts,
            key_dim,
            value_dim,
            device=q.device,
            dtype=state_compute_dtype,
        )
    else:
        state = initial_state.to(dtype=state_compute_dtype)

    output_chunks: list[torch.Tensor] = []
    metadata_chunks: list[tuple[torch.Tensor, ...]] = []
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        q_chunk = q_work[:, start:end]
        k_chunk = k_work[:, start:end]
        v_chunk = v_work[:, start:end]
        log_decay_chunk = log_decay[:, start:end]
        beta_chunk = beta[:, start:end]
        write_expert_chunk = write_expert[:, start:end]
        write_gate_chunk = write_gate[:, start:end]

        def run_chunk(
            state_input,
            q_input,
            k_input,
            v_input,
            decay_input,
            beta_input,
            expert_input,
            gate_input,
            address_input,
            index_input,
            gamma_input,
        ):
            runner = _run_transition_first_chunk if _transition_first else _run_exact_chunk
            return runner(
                state_input,
                q_input,
                k_input,
                v_input,
                decay_input,
                beta_input,
                expert_input,
                gate_input,
                address_input,
                index_input,
                gamma_input,
                scale,
                index_dim,
                read_topk,
                tie_break_epsilon,
                return_metadata,
            )

        should_checkpoint = use_checkpoint and torch.is_grad_enabled() and any(
            tensor.requires_grad
            for tensor in (state, q_chunk, k_chunk, v_chunk, log_decay_chunk, beta_chunk, address, index_proj, gamma)
        )
        use_triton_chunk = _use_triton_transition and _transition_first and not return_metadata
        if use_triton_chunk:
            chunk_result = _TritonTransitionFirstChunkFunction.apply(
                state,
                q_chunk,
                k_chunk,
                v_chunk,
                log_decay_chunk,
                beta_chunk,
                write_expert_chunk,
                write_gate_chunk,
                address_work,
                index_proj,
                gamma,
                scale,
                index_dim,
                read_topk,
                tie_break_epsilon,
            )
        elif should_checkpoint and not return_metadata:
            chunk_result = _tensor_checkpoint(
                run_chunk,
                state,
                q_chunk,
                k_chunk,
                v_chunk,
                log_decay_chunk,
                beta_chunk,
                write_expert_chunk,
                write_gate_chunk,
                address_work,
                index_proj,
                gamma,
            )
        else:
            chunk_result = run_chunk(
                state,
                q_chunk,
                k_chunk,
                v_chunk,
                log_decay_chunk,
                beta_chunk,
                write_expert_chunk,
                write_gate_chunk,
                address_work,
                index_proj,
                gamma,
            )
        output_chunks.append(chunk_result[0])
        state = chunk_result[1]
        if return_metadata:
            metadata_chunks.append(tuple(chunk_result[2:]))

    output = torch.cat(output_chunks, dim=1).to(dtype=q.dtype)
    final_state = state if return_final_state else None
    metadata = None
    if return_metadata:
        read_expert = torch.cat([chunk[0] for chunk in metadata_chunks], dim=1)
        read_weight = torch.cat([chunk[1] for chunk in metadata_chunks], dim=1)
        read_scores = torch.cat([chunk[2] for chunk in metadata_chunks], dim=1)
        static_scores = torch.cat([chunk[3] for chunk in metadata_chunks], dim=1)
        dynamic_scores = torch.cat([chunk[4] for chunk in metadata_chunks], dim=1)
        metadata = _compact_metadata(
            write_expert=write_expert,
            write_scores=write_scores,
            write_gate=write_gate,
            read_expert=read_expert,
            read_weight=read_weight,
            read_scores=read_scores,
            static_read_scores=static_scores,
            dynamic_read_scores=dynamic_scores,
            experts=experts,
            chunk_size=chunk_size,
        )
    return output, final_state, metadata


def exact_projected_state_routing_fixed_route(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_expert: torch.Tensor,
    read_expert: torch.Tensor,
    read_weight: torch.Tensor,
    *,
    write_gate: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
    scale: float | None = None,
    backend: str = "triton",
) -> tuple[torch.Tensor, torch.Tensor, WritePlan, ReadPlan]:
    """Run exact projected-state data through the shared fixed-route ABI.

    This entry point consumes route IDs produced by exact routing and owns the
    official compact write/read transition.  It is useful for validating the
    production transition independently from route-score selection while the
    dynamic projected-state route is being connected to the same intermediates.
    """

    if q.ndim != 4 or k.shape != q.shape:
        raise ValueError("q and k must have the same shape [B,T,H,K]")
    if v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError("v must have shape [B,T,H,V]")
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if log_decay.shape != (batch, length, heads) or beta.shape != log_decay.shape:
        raise ValueError("log_decay and beta must have shape [B,T,H]")
    if write_expert.shape != (batch, length):
        raise ValueError("write_expert must have shape [B,T]")
    if read_expert.ndim != 3 or read_expert.shape[:2] != (batch, length):
        raise ValueError("read_expert must have shape [B,T,Kr]")
    if read_weight.shape != read_expert.shape:
        raise ValueError("read_weight must match read_expert")
    max_route_expert = max(
        int(write_expert.max().item()) if write_expert.numel() else -1,
        int(read_expert.max().item()) if read_expert.numel() else -1,
    )
    experts = max_route_expert + 1
    if experts < 1:
        raise ValueError("read_expert must contain at least one expert")
    if write_gate is None:
        write_gate = torch.ones_like(log_decay[..., 0])
    if write_gate.shape != (batch, length):
        raise ValueError("write_gate must have shape [B,T]")
    if scale is None:
        scale = key_dim ** -0.5

    write_plan, read_plan = build_exact_shared_plans(
        write_expert.to(torch.int32),
        read_expert.to(torch.int32),
        read_weight,
        num_experts=experts,
        chunk_size=chunk_size,
    )
    sorted_tokens = write_plan.sorted_token_ids.to(torch.long)
    flat_k = k.reshape(batch * length, heads, key_dim)
    flat_v = v.reshape(batch * length, heads, value_dim)
    flat_g = log_decay.reshape(batch * length, heads)
    flat_beta = beta.reshape(batch * length, heads)
    flat_gate = write_gate.reshape(batch * length)
    raw_event_k = flat_k.index_select(0, sorted_tokens).unsqueeze(0)
    raw_event_v = flat_v.index_select(0, sorted_tokens).unsqueeze(0)
    raw_event_g = flat_g.index_select(0, sorted_tokens).unsqueeze(0)
    raw_event_beta = flat_beta.index_select(0, sorted_tokens).unsqueeze(0)
    raw_event_gate = flat_gate.index_select(0, sorted_tokens)

    if backend == "triton":
        raw_event_k = raw_event_k.to(torch.bfloat16)
        raw_event_v = raw_event_v.to(torch.bfloat16)
    if initial_state is None:
        initial_state = torch.zeros(
            batch,
            heads,
            experts,
            key_dim,
            value_dim,
            device=q.device,
            dtype=torch.float32 if backend == "triton" else q.dtype,
        )
    if backend == "triton":
        initial_state = initial_state.to(torch.bfloat16)
    compact_initial = initial_state.permute(0, 2, 1, 3, 4).reshape(
        1, batch * experts, heads, key_dim, value_dim
    ).contiguous()
    output, final_compact = fixed_route_write_readout(
        q,
        raw_event_k,
        raw_event_v,
        raw_event_g,
        raw_event_beta,
        compact_initial,
        read_weight,
        write_plan,
        read_plan,
        raw_event_gate=raw_event_gate,
        scale=scale,
        backend=backend,
    )
    if final_compact.ndim == 5 and final_compact.shape[0] == 1:
        final_compact = final_compact[0]
    final_state = final_compact.reshape(batch, experts, heads, key_dim, value_dim).permute(
        0, 2, 1, 3, 4
    ).contiguous()
    return output, final_state, write_plan, read_plan


def _exact_triton_route_metadata(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    *,
    read_topk: int,
    index_dim: int | None,
    chunk_size: int,
    scale: float | None,
    normalize_qk: bool,
    normalize_address: bool,
    norm_eps: float,
    tie_break_epsilon: float,
    initial_state: torch.Tensor | None,
    differentiable_scores: bool = False,
) -> ExactRouteMetadata:
    """Build route metadata with the current Triton transition forward."""

    batch, length, heads, key_dim, experts, value_dim = _validate_inputs(
        q,
        k,
        v,
        log_decay,
        beta,
        address,
        index_proj,
        gamma,
        initial_state,
        read_topk,
        index_dim if index_dim is not None else index_proj.shape[1],
        chunk_size,
        "fp32",
    )
    if index_dim is None:
        index_dim = index_proj.shape[1]
    if scale is None:
        scale = key_dim ** -0.5
    q_work = _normalize(q, norm_eps) if normalize_qk else q.float()
    k_work = _normalize(k, norm_eps) if normalize_qk else k.float()
    v_work = v.float()
    address_work = _normalize(address.float(), norm_eps) if normalize_address else address.float()
    write_scores_per_head = torch.einsum("bthk,ek->bthe", k_work, address_work) * scale
    write_scores = write_scores_per_head.mean(dim=2)
    write_expert = _stable_selection_scores(write_scores, tie_break_epsilon).argmax(dim=-1)
    write_gate = torch.sigmoid(write_scores.gather(-1, write_expert[..., None]).squeeze(-1))
    if initial_state is None:
        state = torch.zeros(
            batch,
            heads,
            experts,
            key_dim,
            value_dim,
            device=q.device,
            dtype=torch.float32,
        )
    else:
        state = initial_state.float()

    selected_chunks: list[torch.Tensor] = []
    weight_chunks: list[torch.Tensor] = []
    shared_chunks: list[torch.Tensor] = []
    static_chunks: list[torch.Tensor] = []
    dynamic_chunks: list[torch.Tensor] = []
    selected_rank_chunks: list[torch.Tensor] = []
    selected_has_write_chunks: list[torch.Tensor] = []
    reference_state = state.clone()
    with torch.no_grad():
        for start in range(0, length, chunk_size):
            end = min(start + chunk_size, length)
            result = _run_transition_first_chunk_triton(
                state,
                q_work[:, start:end],
                k_work[:, start:end],
                v_work[:, start:end],
                log_decay[:, start:end],
                beta[:, start:end],
                write_expert[:, start:end],
                write_gate[:, start:end],
                address_work,
                index_proj,
                gamma,
                scale,
                index_dim,
                read_topk,
                tie_break_epsilon,
                True,
                differentiable_scores,
                return_selected_state=differentiable_scores,
            )
            state = result[1]
            selected_chunks.append(result[2])
            weight_chunks.append(result[3])
            shared_chunks.append(result[4])
            static_chunks.append(result[5])
            dynamic_chunks.append(result[6])
            if differentiable_scores:
                selected_rank_chunks.append(result[10])
                selected_has_write_chunks.append(result[11])
    read_expert = torch.cat(selected_chunks, dim=1)
    read_weight = torch.cat(weight_chunks, dim=1)
    read_scores = torch.cat(shared_chunks, dim=1)
    static_read_scores = torch.cat(static_chunks, dim=1)
    dynamic_read_scores = torch.cat(dynamic_chunks, dim=1)
    if differentiable_scores:
        selected_rank = torch.cat(selected_rank_chunks, dim=1)
        selected_has_write = torch.cat(selected_has_write_chunks, dim=1)
        reference_selected_states: list[torch.Tensor] = []
        for start in range(0, length, chunk_size):
            end = min(start + chunk_size, length)
            reference_result = _run_exact_chunk(
                reference_state,
                q_work[:, start:end],
                k_work[:, start:end],
                v_work[:, start:end],
                log_decay[:, start:end],
                beta[:, start:end],
                write_expert[:, start:end],
                write_gate[:, start:end],
                address_work,
                index_proj,
                gamma,
                scale,
                index_dim,
                read_topk,
                tie_break_epsilon,
                False,
                forced_read_expert=read_expert[:, start:end],
                forced_read_rank=selected_rank[:, start:end],
                forced_read_has_write=selected_has_write[:, start:end],
                return_selected_state=True,
            )
            reference_state = reference_result[1]
            reference_selected_states.append(reference_result[2])
        selected_state = torch.cat(reference_selected_states, dim=1).permute(
            0, 1, 3, 2, 4, 5
        ).contiguous().float()
        selected_address = address_work.index_select(
            0, read_expert.reshape(-1).to(torch.long)
        ).reshape(batch, length, read_topk, key_dim)
        projected_query = torch.einsum(
            "bthk,kr->bthr", q_work, index_proj.float()[:, :index_dim]
        )
        projected_query_state = torch.einsum(
            "bthk,btrhki->bthri", q_work, selected_state[..., :index_dim]
        ).permute(0, 1, 3, 2, 4)
        dynamic_by_head = (
            projected_query.unsqueeze(2) * projected_query_state
        ).sum(dim=-1).permute(0, 1, 3, 2)
        gamma_heads = _gamma_for_heads(gamma.float(), heads)
        dynamic_selected = (
            dynamic_by_head * gamma_heads.reshape(1, 1, heads, 1)
        ).mean(dim=2)
        static_by_head = (
            q_work.unsqueeze(2) * selected_address.unsqueeze(3)
        ).sum(dim=-1).permute(0, 1, 3, 2) * scale
        selected_scores = static_by_head.mean(dim=2) + dynamic_selected
        read_weight = torch.softmax(selected_scores, dim=-1)
    return _compact_metadata(
        write_expert=write_expert,
        write_scores=write_scores,
        write_gate=write_gate,
        read_expert=read_expert,
        read_weight=read_weight,
        read_scores=read_scores,
        static_read_scores=static_read_scores,
        dynamic_read_scores=dynamic_read_scores,
        experts=experts,
        chunk_size=chunk_size,
    )


def exact_projected_state_routing_shared(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    *,
    read_topk: int = 2,
    index_dim: int | None = None,
    chunk_size: int = 64,
    scale: float | None = None,
    normalize_qk: bool = True,
    normalize_address: bool = True,
    norm_eps: float = 1e-6,
    tie_break_epsilon: float = 1e-7,
    initial_state: torch.Tensor | None = None,
    backend: str = "triton",
    route_backend: str = "reference",
) -> tuple[torch.Tensor, torch.Tensor, ExactRouteMetadata, WritePlan, ReadPlan]:
    """Run differentiable exact routing with the shared production bridge.

    The route IDs and read weights come from the differentiable exact
    transition-first reference.  The selected route then executes through the
    official compact write/read autograd bridge, preserving gradients through
    read weights and the continuous write gate while the route-score forward is
    being replaced by its final fused implementation.
    """

    if route_backend == "reference":
        route_output, _, metadata = exact_projected_state_routing(
            q,
            k,
            v,
            log_decay,
            beta,
            address,
            index_proj,
            gamma,
            read_topk=read_topk,
            index_dim=index_dim,
            chunk_size=chunk_size,
            scale=scale,
            normalize_qk=normalize_qk,
            normalize_address=normalize_address,
            norm_eps=norm_eps,
            tie_break_epsilon=tie_break_epsilon,
            initial_state=initial_state,
            state_dtype="fp32",
            use_checkpoint=False,
            return_final_state=True,
            return_metadata=True,
            _transition_first=True,
            _use_triton_transition=False,
        )
        del route_output
        if metadata is None:
            raise RuntimeError("exact routing did not return route metadata")
    elif route_backend in {"triton", "triton_scores"}:
        metadata = _exact_triton_route_metadata(
            q,
            k,
            v,
            log_decay,
            beta,
            address,
            index_proj,
            gamma,
            read_topk=read_topk,
            index_dim=index_dim,
            chunk_size=chunk_size,
            scale=scale,
            normalize_qk=normalize_qk,
            normalize_address=normalize_address,
            norm_eps=norm_eps,
            tie_break_epsilon=tie_break_epsilon,
            initial_state=initial_state,
            differentiable_scores=route_backend == "triton_scores",
        )
    else:
        raise ValueError("route_backend must be 'reference', 'triton', or 'triton_scores'")
    if normalize_qk:
        q_shared = _normalize(q, norm_eps)
        k_shared = _normalize(k, norm_eps)
    else:
        q_shared = q.float()
        k_shared = k.float()
    v_shared = v.float()
    output, final_state, write_plan, read_plan = exact_projected_state_routing_fixed_route(
        q_shared,
        k_shared,
        v_shared,
        log_decay,
        beta,
        metadata.write_expert,
        metadata.read_expert,
        metadata.read_weight,
        write_gate=metadata.write_gate,
        initial_state=initial_state,
        chunk_size=chunk_size,
        scale=scale,
        backend=backend,
    )
    return output, final_state, metadata, write_plan, read_plan


def exact_projected_state_routing_reference(*args: Any, **kwargs: Any):
    """Reference entry point without checkpointing or chunk-size dependence."""

    kwargs = dict(kwargs)
    q = args[0] if args else kwargs['q']
    if 'chunk_size' not in kwargs:
        kwargs['chunk_size'] = q.shape[1]
    kwargs['use_checkpoint'] = False
    kwargs['_transition_first'] = False
    return exact_projected_state_routing(*args, **kwargs)


def benchmark_exact_projected_state_routing(
    *,
    batch: int = 1,
    length: int = 2048,
    heads: int = 8,
    key_dim: int = 64,
    value_dim: int = 128,
    experts: int = 16,
    index_dim: int = 4,
    read_topk: int = 2,
    chunk_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    warmup: int = 3,
    repeats: int = 10,
    backward: bool = True,
    use_triton_transition: bool = False,
) -> dict[str, float | int | str]:
    """Measure warmed CUDA latency for the full exact candidate path.

    The returned dictionary is suitable for one row in ``EXPERIMENTS.csv``.
    The benchmark includes route construction, transition, sparse readout and
    optional autograd backward.  It intentionally reports this bring-up path
    separately from a future fused Triton implementation.
    """

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the exact projected-state benchmark')
    device = torch.device('cuda')
    q = torch.randn(batch, length, heads, key_dim, device=device, dtype=dtype, requires_grad=backward)
    k = torch.randn_like(q, requires_grad=backward)
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=dtype, requires_grad=backward)
    log_decay = torch.full((batch, length, heads), -0.05, device=device, dtype=dtype, requires_grad=backward)
    beta = torch.full((batch, length, heads), 0.2, device=device, dtype=dtype, requires_grad=backward)
    address = torch.randn(experts, key_dim, device=device, dtype=dtype, requires_grad=backward)
    index_proj = torch.randn(key_dim, index_dim, device=device, dtype=dtype, requires_grad=backward)
    gamma = torch.full((heads,), 0.1, device=device, dtype=dtype, requires_grad=backward)
    metadata_write_expert = torch.randint(experts, (batch, length), device=device, dtype=torch.int64)

    def measure_metadata(builder) -> float:
        elapsed = []
        for _ in range(max(1, warmup)):
            builder(metadata_write_expert, experts)
        torch.cuda.synchronize()
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            builder(metadata_write_expert, experts)
            end.record()
            end.synchronize()
            elapsed.append(start.elapsed_time(end))
        return statistics.median(elapsed)

    metadata_ms = measure_metadata(_build_chunk_write_layout)
    metadata_reference_ms = measure_metadata(_build_chunk_write_layout_reference)
    metadata_bytes = batch * experts * length * (4 + 1) + batch * length * experts * 4
    state_element_bytes = 4  # benchmark uses the default FP32 recurrent state
    full_event_state_bytes = batch * experts * chunk_size * heads * key_dim * value_dim * state_element_bytes
    projected_event_state_bytes = batch * experts * chunk_size * heads * key_dim * index_dim * state_element_bytes
    selected_state_bytes = batch * chunk_size * read_topk * heads * key_dim * value_dim * state_element_bytes
    resident_state_bytes = batch * experts * heads * key_dim * value_dim * state_element_bytes
    streaming_state_bytes = projected_event_state_bytes + selected_state_bytes
    streaming_total_with_resident_state_bytes = streaming_state_bytes + resident_state_bytes

    def step():
        output, final_state, _ = exact_projected_state_routing(
            q,
            k,
            v,
            log_decay,
            beta,
            address,
            index_proj,
            gamma,
            read_topk=read_topk,
            index_dim=index_dim,
            chunk_size=chunk_size,
            use_checkpoint=True,
            return_metadata=False,
            _use_triton_transition=use_triton_transition,
        )
        if backward:
            (output.float().square().mean() + final_state.float().square().mean()).backward()

    torch.cuda.synchronize()
    cold_start = time.perf_counter()
    step()
    torch.cuda.synchronize()
    cold_seconds = time.perf_counter() - cold_start
    for _ in range(warmup):
        if backward:
            for tensor in (q, k, v, log_decay, beta, address, index_proj, gamma):
                tensor.grad = None
        step()
    torch.cuda.synchronize()
    elapsed_ms = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeats):
        if backward:
            for tensor in (q, k, v, log_decay, beta, address, index_proj, gamma):
                tensor.grad = None
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        end.synchronize()
        elapsed_ms.append(start.elapsed_time(end))
    median_seconds = statistics.median(elapsed_ms) / 1000
    return {
        'variant': (
            'exact_projected_state_routing_transition_first_triton_partial_sparse_readout_backward'
            if use_triton_transition
            else 'exact_projected_state_routing_transition_first_pytorch'
        ),
        'batch': batch,
        'length': length,
        'heads': heads,
        'key_dim': key_dim,
        'value_dim': value_dim,
        'experts': experts,
        'index_dim': index_dim,
        'read_topk': read_topk,
        'chunk_size': chunk_size,
        'dtype': str(dtype),
        'backward': int(backward),
        'triton_transition_forward': int(use_triton_transition),
        'triton_formal_backward_gate': 0,
        'triton_sparse_readout_partial_backward_gate': int(use_triton_transition and backward),
        'transition_first': 1,
        'triton_formal_gate': 0,
        'metadata_backend': 'triton_fixed_capacity' if triton is not None else 'torch_reference',
        'metadata_median_ms': metadata_ms,
        'metadata_reference_median_ms': metadata_reference_ms,
        'metadata_speedup_vs_reference': metadata_reference_ms / metadata_ms,
        'metadata_output_bytes': metadata_bytes,
        'full_event_state_bytes': full_event_state_bytes,
        'projected_event_state_bytes': projected_event_state_bytes,
        'selected_state_bytes': selected_state_bytes,
        'resident_state_bytes': resident_state_bytes,
        'streaming_state_bytes': streaming_state_bytes,
        'streaming_total_with_resident_state_bytes': streaming_total_with_resident_state_bytes,
        'state_history_reduction_ratio': full_event_state_bytes / streaming_state_bytes,
        'cold_seconds': cold_seconds,
        'median_seconds': median_seconds,
        'tokens_per_second': batch * length / median_seconds,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
    }


__all__ = [
    'ExactRouteMetadata',
    'build_exact_shared_plans',
    'benchmark_exact_projected_state_routing',
    'exact_projected_state_routing',
    'exact_projected_state_routing_fixed_route',
    'exact_projected_state_routing_shared',
    'exact_projected_state_routing_reference',
]
