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
from torch.utils.checkpoint import checkpoint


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


def _segment_forward(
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
    """Run one refresh window with a fixed boundary routing decision."""
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if read_weight is None:
        if route_keys is None or index_proj is None or gamma is None:
            raise ValueError("dynamic read routing requires route_keys, index_proj, and gamma.")
        read_weight = _read_weights(q, state, read_idx, route_keys, index_proj, gamma, scale)
    else:
        read_weight = read_weight.float()

    qf = q.float()
    kf = k.float()
    vf = v.float()
    log_decay_f = log_decay.float()
    beta_f = beta.float()
    outputs: list[torch.Tensor] = []
    for tile_start in range(0, length, kernel_tile_size):
        tile_end = min(tile_start + kernel_tile_size, length)
        for offset in range(tile_start, tile_end):
            write_expert = write_idx[:, offset].long()
            state_index = write_expert.view(batch, 1, 1, 1, 1).expand(batch, heads, 1, key_dim, value_dim)
            selected = state.gather(dim=2, index=state_index).squeeze(2)
            decay = log_decay_f[:, offset].exp().unsqueeze(-1).unsqueeze(-1)
            selected = selected * decay
            key = kf[:, offset]
            value = vf[:, offset]
            correction = torch.einsum("bhkv,bhk->bhv", selected, key)
            update = beta_f[:, offset].unsqueeze(-1) * (value - correction)
            updated = selected + key.unsqueeze(-1) * update.unsqueeze(-2)
            state = state.scatter(dim=2, index=state_index, src=updated.unsqueeze(2))

            read_experts = read_idx[:, offset].long()
            read_index = read_experts.view(batch, 1, -1, 1, 1).expand(batch, heads, -1, key_dim, value_dim)
            read_state = state.gather(dim=2, index=read_index)
            read_value = torch.einsum("bhrkv,bhk->bhrv", read_state, qf[:, offset] * scale)
            outputs.append(torch.einsum("bhrv,br->bhv", read_value, read_weight[:, offset].float()))

    return torch.stack(outputs, dim=1).to(v.dtype), state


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
                segment_read_idx = route_logits.topk(effective_topk, dim=-1, sorted=True).indices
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
        if use_checkpoint:
            segment_output, state = checkpoint(
                _segment_forward,
                *segment_args,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            segment_output, state = _segment_forward(*segment_args)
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
):
    """Differentiable reference without activation checkpointing."""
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
):
    """Boundary-index State MoE with checkpointed backward recomputation."""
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
    )


__all__ = ["state_moe_boundary", "state_moe_boundary_ref"]
