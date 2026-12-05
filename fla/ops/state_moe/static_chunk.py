# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Chunk-checkpointed independent static State MoE.

This module is an independent reference-training path for the S candidate.  A
token receives a discrete write expert and a discrete read top-k from two
independent, learned address tables.  The addresses are static parameters,
so routing never reads the recurrent state.  The selected write gate and read
weights remain differentiable.

The implementation uses a bounded checkpoint/recompute schedule rather than
reconstructing historical states from a final state.  Each chunk scans its
tokens causally, keeps one FP32 state bank of shape ``[B, H, E, K, V]``, and
returns only the output tile and the state at the chunk boundary.  During
backward, PyTorch recomputes the chunk from its incoming boundary state.  No
per-token state history and no FP64 recurrent quantity are materialized.

For a selected write expert ``e_t``, the update is

    S' = alpha_t S[e_t]
    u_t = beta_t (v_t - k_t^T S')
    S[e_t] <- S' + k_t u_t^T

where ``alpha_t = exp(g_t)``.  Unselected experts are unchanged.  Readout is
performed after the write and combines the selected states with the supplied
continuous read weights.  This is the same write-then-read contract used by
the State MoE reference, with an explicit chunk boundary for recomputation.
"""

from __future__ import annotations

from collections.abc import Callable
from math import ceil

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
try:
    from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
except ModuleNotFoundError:  # pragma: no cover - compatibility with older FLA checkouts
    from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    num_experts: int,
    initial_state: torch.Tensor | None,
    chunk_size: int,
) -> None:
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
        raise ValueError('q and k must be [B, T, H, K], and v must be [B, T, H, V].')
    batch, length, heads, _ = q.shape
    if v.shape[:3] != (batch, length, heads):
        raise ValueError('v must share the [B, T, H] dimensions with q.')
    if g.shape != (batch, length, heads) or beta.shape != (batch, length, heads):
        raise ValueError('g and beta must be [B, T, H].')
    if write_idx.shape != (batch, length) or write_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError('write_idx must be an integer tensor with shape [B, T].')
    if read_idx.ndim != 3 or read_idx.shape[:2] != (batch, length):
        raise ValueError('read_idx must have shape [B, T, Kr].')
    if read_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError('read_idx must use int32 or int64.')
    if read_idx.shape[-1] < 1 or read_weight.shape != read_idx.shape:
        raise ValueError('read_weight must match read_idx and Kr must be positive.')
    if num_experts < 1:
        raise ValueError('num_experts must be positive.')
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive.')
    if initial_state is not None and initial_state.shape != (batch, heads, num_experts, q.shape[-1], v.shape[-1]):
        raise ValueError('initial_state must have shape [B, H, E, K, V].')


def _run_chunk(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    scale: float,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one causal chunk with FP32 accumulation.

    ``state`` is always FP32.  The loop is local to a bounded chunk and is
    intentionally kept in one function so checkpoint recomputation has the
    same numerical path as the original forward.
    """
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    topk = read_idx.shape[-1]
    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    betaf = beta.float()
    read_weight_f = read_weight.float()
    outputs: list[torch.Tensor] = []

    for offset in range(length):
        # Head-shared routing metadata selects exactly one expert per token.
        selector = F.one_hot(write_idx[:, offset].long(), num_classes=num_experts)
        selector = selector.to(dtype=state.dtype).unsqueeze(1).unsqueeze(-1)
        selector = selector.expand(-1, heads, -1, -1)

        decay = gf[:, offset].exp().unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        state_decay = state * (1.0 + selector.unsqueeze(-1) * (decay - 1.0))
        key = kf[:, offset]
        value = vf[:, offset]
        correction = torch.einsum('bhekv,bhk->bhev', state_decay, key)
        effective_beta = betaf[:, offset].unsqueeze(2).unsqueeze(-1)
        update = selector * effective_beta * (value.unsqueeze(2) - correction)
        state = state_decay + key.unsqueeze(2).unsqueeze(-1) * update.unsqueeze(-2)

        read_experts = read_idx[:, offset].long()
        gather_index = read_experts[:, None, :, None, None].expand(
            batch, heads, topk, key_dim, value_dim
        )
        selected_state = state.gather(2, gather_index)
        query = qf[:, offset].unsqueeze(2).unsqueeze(-1) * scale
        selected_values = (selected_state * query).sum(dim=-2)
        output = (selected_values * read_weight_f[:, offset, None, :, None]).sum(dim=2)
        outputs.append(output)

    return torch.stack(outputs, dim=1), state


def static_state_moe_chunk(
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
    checkpoint_chunks: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the independent static State MoE with chunk checkpoints.

    Args:
        q, k: Query and key tensors with shape ``[B, T, H, K]``.
        v: Value tensor with shape ``[B, T, H, V]``.
        g: Log decay with shape ``[B, T, H]``.  Values should be non-positive.
        beta: Continuous write strength with shape ``[B, T, H]``.
        write_idx: Head-shared hard write expert IDs ``[B, T]``.
        read_idx: Head-shared read expert IDs ``[B, T, Kr]``.
        read_weight: Differentiable read weights ``[B, T, Kr]``.
        scale: Query scale.  Defaults to ``1 / sqrt(K)``.
        initial_state: Optional FP32 or BF16 state ``[B, H, E, K, V]``.
        output_final_state: Whether to return the final state bank.
        num_experts: Number of state experts.
        chunk_size: Number of tokens per checkpointed causal scan.
        checkpoint_chunks: Recompute each chunk during backward when enabled.

    Returns:
        A BF16-or-input-dtype output ``[B, T, H, V]`` and an optional final
        state with the same dtype as ``v``.
    """
    if num_experts is None:
        num_experts = int(torch.max(read_idx).item()) + 1
    _validate_inputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        write_idx=write_idx,
        read_idx=read_idx,
        read_weight=read_weight,
        num_experts=int(num_experts),
        initial_state=initial_state,
        chunk_size=chunk_size,
    )
    if scale is None:
        scale = q.shape[-1] ** -0.5

    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if initial_state is None:
        state = torch.zeros(
            batch,
            heads,
            int(num_experts),
            key_dim,
            value_dim,
            device=q.device,
            dtype=torch.float32,
        )
    else:
        state = initial_state.float()

    outputs: list[torch.Tensor] = []
    run_chunk: Callable[..., tuple[torch.Tensor, torch.Tensor]] = _run_chunk
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        chunk_args = (
            state,
            q[:, start:end],
            k[:, start:end],
            v[:, start:end],
            g[:, start:end],
            beta[:, start:end],
            write_idx[:, start:end],
            read_idx[:, start:end],
            read_weight[:, start:end],
        )
        if checkpoint_chunks and torch.is_grad_enabled():
            chunk_output, state = checkpoint(
                run_chunk,
                *chunk_args,
                float(scale),
                int(num_experts),
                use_reentrant=True,
                preserve_rng_state=False,
            )
        else:
            chunk_output, state = run_chunk(
                *chunk_args,
                float(scale),
                int(num_experts),
            )
        outputs.append(chunk_output)

    output = torch.cat(outputs, dim=1).to(dtype=v.dtype)
    final_state = state.to(dtype=v.dtype) if output_final_state else None
    return output, final_state


def _build_static_write_stream(
    write_idx: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stable expert-major metadata for exactly the T write events.

    The event stream intentionally contains no read rows.  ``cu_seqlens``
    keeps empty experts in the fixed ``[batch, expert]`` table, which makes
    rank ``-1`` reads resolve to the supplied initial state without padding
    the recurrence by the number of experts.
    """
    batch, length = write_idx.shape
    token_ids = torch.arange(batch * length, device=write_idx.device, dtype=torch.long)
    batch_ids = token_ids // length
    stream_ids = batch_ids * num_experts + write_idx.reshape(-1).long()
    sort_keys = stream_ids * length + token_ids.remainder(length)
    sorted_keys = torch.sort(sort_keys, stable=True).values
    event_streams = sorted_keys // length
    local_tokens = sorted_keys.remainder(length)
    event_batch = event_streams // num_experts
    event_tokens = event_batch * length + local_tokens
    sequence_streams = torch.arange(batch * num_experts, device=write_idx.device, dtype=torch.long)
    counts = torch.bincount(event_streams, minlength=batch * num_experts)
    cu_seqlens = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return event_tokens, sequence_streams, cu_seqlens


def _compact_static_writes(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    event_tokens: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Gather the write stream without making an expert-axis activation."""
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    q_flat = q.reshape(batch * length, heads, key_dim)
    k_flat = k.reshape(batch * length, heads, key_dim)
    v_flat = v.reshape(batch * length, heads, value_dim)
    g_flat = g.reshape(batch * length, heads)
    beta_flat = beta.reshape(batch * length, heads)
    return (
        q_flat.index_select(0, event_tokens).unsqueeze(0).contiguous(),
        k_flat.index_select(0, event_tokens).unsqueeze(0).contiguous(),
        v_flat.index_select(0, event_tokens).unsqueeze(0).contiguous(),
        g_flat.index_select(0, event_tokens).unsqueeze(0).contiguous(),
        beta_flat.index_select(0, event_tokens).unsqueeze(0).contiguous(),
    )


def _sparse_readout_from_write_chunks(
    q: torch.Tensor,
    event_k: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    event_tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_states: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    initial_state: torch.Tensor,
    chunk_size: int,
    scale: float,
) -> torch.Tensor:
    """Read selected causal states from compact WY/UT write chunks.

    ``chunk_states`` is the state entering each compact write chunk.  For a
    query whose latest write has rank ``j`` in that chunk, the read is

        q S_j = 2**G_j q S_b
              + sum_{i <= j} 2**(G_j-G_i) (q k_i) v_new_i.

    The query is never inserted into the GDN stream, so it does not trigger a
    second triangular solve.  The implementation is intentionally a compact
    no-grad prototype.  Its per-stream Python grouping is isolated here until
    the sparse readout is replaced by the shared Triton kernel.
    """
    batch, length, heads, key_dim = q.shape
    value_dim = event_v_new.shape[-1]
    output = torch.zeros(batch, length, heads, value_dim, device=q.device, dtype=torch.float32)
    event_tokens_local = event_tokens.remainder(length)
    chunk_offset = 0
    initial_state = initial_state.float()

    num_streams = cu_seqlens.numel() - 1
    experts = num_streams // batch
    for stream in range(num_streams):
        start = int(cu_seqlens[stream].item())
        end = int(cu_seqlens[stream + 1].item())
        stream_length = end - start
        batch_id, expert_id = divmod(stream, experts)
        query_slots = torch.nonzero(read_idx[batch_id] == expert_id, as_tuple=False)
        chunk_count = ceil(stream_length / chunk_size) if stream_length else 0
        if query_slots.numel() == 0:
            chunk_offset += chunk_count
            continue

        write_times = event_tokens_local[start:end]
        query_times = query_slots[:, 0]
        query_ranks = torch.searchsorted(write_times, query_times, right=True) - 1
        initial_rows = query_ranks < 0
        if initial_rows.any():
            rows = query_slots[initial_rows]
            query = q[batch_id, rows[:, 0]].float()
            initial_values = torch.einsum(
                'nhk,hkv->nhv', query, initial_state[batch_id, :, expert_id]
            ) * scale
            weights = read_weight[batch_id, rows[:, 0], rows[:, 1]].float()
            output[batch_id].index_add_(0, rows[:, 0], initial_values * weights[:, None, None])

        for local_chunk in range(chunk_count):
            chunk_start = local_chunk * chunk_size
            chunk_end = min(chunk_start + chunk_size, stream_length)
            in_chunk = (query_ranks >= chunk_start) & (query_ranks < chunk_end)
            rows = query_slots[in_chunk]
            if rows.numel() == 0:
                continue
            row_ranks = query_ranks[in_chunk] - chunk_start
            query = q[batch_id, rows[:, 0]].float()
            state_before = chunk_states[0, chunk_offset + local_chunk].float()
            write_k = event_k[0, start + chunk_start:start + chunk_end].float()
            write_v = event_v_new[0, start + chunk_start:start + chunk_end].float()
            write_g = event_g_cumsum[0, start + chunk_start:start + chunk_end].float()
            end_g = write_g[row_ranks]
            scores = torch.einsum('nhk,lhk->nhl', query, write_k)
            decay = torch.exp2(end_g[:, :, None] - write_g.T[None, :, :])
            causal = torch.arange(chunk_end - chunk_start, device=q.device)[None, :] <= row_ranks[:, None]
            intra = torch.einsum(
                'nhl,lhv->nhv', scores * decay * causal[:, None, :], write_v
            )
            values = (
                torch.einsum('nhk,hkv->nhv', query, state_before)
                * torch.exp2(end_g)[:, :, None]
                + intra
            ) * scale
            weights = read_weight[batch_id, rows[:, 0], rows[:, 1]].float()
            output[batch_id].index_add_(0, rows[:, 0], values * weights[:, None, None])

        chunk_offset += chunk_count

    return output.to(dtype=q.dtype)


def static_state_moe_sparse_readout(
    q: torch.Tensor,
    event_k: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    event_tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_states: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    initial_state: torch.Tensor,
    chunk_size: int = 64,
    scale: float | None = None,
) -> torch.Tensor:
    """Differentiable causal sparse readout for fixed compact write metadata.

    This is the smallest autograd slice of the write-only S path.  The hard
    route IDs, compact event order, and chunk boundaries are fixed metadata.
    Gradients flow through ``q``, ``event_k``, ``event_v_new``,
    ``event_g_cumsum``, ``chunk_states``, ``initial_state``, and
    ``read_weight``.  It deliberately does not claim gradients for the
    upstream WY/UT construction or for discrete route selection.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    return _sparse_readout_from_write_chunks(
        q=q,
        event_k=event_k,
        read_idx=read_idx,
        read_weight=read_weight,
        event_tokens=event_tokens,
        cu_seqlens=cu_seqlens,
        chunk_states=chunk_states,
        event_v_new=event_v_new,
        event_g_cumsum=event_g_cumsum,
        initial_state=initial_state,
        chunk_size=chunk_size,
        scale=float(scale),
    )


def static_state_moe_write_only(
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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run S with write-only WY/UT and causal sparse readout.

    This is an explicit no-grad prototype because the upstream FLA API
    exposes WY/UT intermediates only through its inference-only path.  It is
    suitable for BF16 forward/shape and causal correctness checks.  Formal
    training continues to use :func:`static_state_moe_chunk` until the sparse
    readout backward is implemented.
    """
    if torch.is_grad_enabled():
        raise RuntimeError('static_state_moe_write_only is currently inference-only.')
    if num_experts is None:
        num_experts = int(torch.maximum(write_idx.max(), read_idx.max()).item()) + 1
    _validate_inputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        write_idx=write_idx,
        read_idx=read_idx,
        read_weight=read_weight,
        num_experts=int(num_experts),
        initial_state=initial_state,
        chunk_size=chunk_size,
    )
    if q.is_cuda and chunk_size not in (16, 32, 64):
        raise ValueError('write-only WY/UT requires chunk_size 16, 32, or 64.')
    if scale is None:
        scale = q.shape[-1] ** -0.5
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if initial_state is None:
        state = torch.zeros(
            batch, heads, int(num_experts), key_dim, value_dim,
            device=q.device, dtype=torch.float32,
        )
    else:
        state = initial_state.float()

    event_tokens, _, cu_seqlens = _build_static_write_stream(write_idx, int(num_experts))
    _, event_k, event_v, event_g, event_beta = _compact_static_writes(
        q, k, v, g, beta, event_tokens
    )
    compact_initial = state.permute(0, 2, 1, 3, 4).reshape(
        batch * int(num_experts), heads, key_dim, value_dim
    ).contiguous()

    if q.is_cuda:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        event_g_cumsum = chunk_local_cumsum(
            g=event_g,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
            use_gate=False,
        )
        w, u, _ = chunk_gated_delta_rule_fwd_intra(
            k=event_k,
            v=event_v,
            g=event_g_cumsum,
            beta=event_beta,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        chunk_states, event_v_new, compact_final = chunk_gated_delta_rule_fwd_h(
            k=event_k,
            w=w,
            u=u,
            g=event_g_cumsum,
            initial_state=compact_initial,
            output_final_state=True,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
    else:
        chunk_states, event_v_new, event_g_cumsum, compact_final = _static_write_only_reference(
            event_k, event_v, event_g, event_beta, compact_initial, cu_seqlens, chunk_size
        )

    output = static_state_moe_sparse_readout(
        q=q,
        event_k=event_k,
        read_idx=read_idx,
        read_weight=read_weight,
        event_tokens=event_tokens,
        cu_seqlens=cu_seqlens,
        chunk_states=chunk_states,
        event_v_new=event_v_new,
        event_g_cumsum=event_g_cumsum,
        initial_state=state,
        chunk_size=chunk_size,
        scale=float(scale),
    )
    final_state = compact_final.reshape(batch, int(num_experts), heads, key_dim, value_dim).permute(
        0, 2, 1, 3, 4
    ).contiguous()
    return output, final_state.to(dtype=v.dtype) if output_final_state else None


def _static_write_only_reference(
    event_k: torch.Tensor,
    event_v: torch.Tensor,
    event_g: torch.Tensor,
    event_beta: torch.Tensor,
    compact_initial: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the same compact intermediates for CPU/reference validation."""
    chunk_states = []
    event_v_new = torch.empty_like(event_v)
    event_g_cumsum = torch.empty_like(event_g, dtype=torch.float32)
    finals = []
    for stream in range(cu_seqlens.numel() - 1):
        start = int(cu_seqlens[stream].item())
        end = int(cu_seqlens[stream + 1].item())
        state = compact_initial[stream].float()
        for chunk_start in range(start, end, chunk_size):
            chunk_end = min(chunk_start + chunk_size, end)
            cumulative = torch.zeros(state.shape[0], device=state.device, dtype=torch.float32)
            chunk_states.append(state.to(dtype=event_k.dtype))
            for event in range(chunk_start, chunk_end):
                g_event = event_g[0, event].float()
                cumulative = cumulative + g_event / 0.6931471805599453
                event_g_cumsum[0, event] = cumulative
                state = state * g_event.exp()[:, None, None]
                key = event_k[0, event].float()
                value = event_v[0, event].float()
                correction = torch.einsum('hk,hkv->hv', key, state)
                residual = event_beta[0, event].float()[:, None] * (value - correction)
                event_v_new[0, event] = residual.to(event_v_new.dtype)
                state = state + key[:, :, None] * residual[:, None, :]
        finals.append(state)
    return (
        torch.stack(chunk_states, dim=0).unsqueeze(0),
        event_v_new,
        event_g_cumsum,
        torch.stack(finals, dim=0),
    )


__all__ = [
    'static_state_moe_chunk',
    'static_state_moe_sparse_readout',
    'static_state_moe_write_only',
]
