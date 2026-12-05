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

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule import naive_recurrent_gated_delta_rule
from fla.ops.state_moe.boundary import (
    _build_compact_write_events,
    _compact_initial_state,
    _compact_inputs,
    _restore_state,
)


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
