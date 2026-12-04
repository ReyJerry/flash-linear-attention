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

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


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


__all__ = ['static_state_moe_chunk']
