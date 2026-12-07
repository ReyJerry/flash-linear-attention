# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared compact write transition and fixed-route sparse-readout bridge.

The transition owns only real write events.  Read events are represented by
``ReadPlan`` and are consumed after the official FLA WY/UT intermediates have
been produced.  Upstream gradients through the official exported transition
are intentionally named as a bridge until the corresponding FLA adjoint is
connected to this ABI.
"""

from __future__ import annotations

import torch

from fla.ops.state_moe.sparse_plan import ReadPlan, SequencePlan, WritePlan
from fla.ops.state_moe.sparse_readout import (
    owner_major_sparse_readout,
    owner_major_sparse_readout_query_tiles,
)
from fla.ops.state_moe.transition_adjoint import (
    TransitionAdjointBackend,
    TransitionAdjointPlan,
    TransitionAdjointResult,
    compact_transition_adjoint_from_readout,
)


def build_state_moe_plans(
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    *,
    num_experts: int,
    chunk_size: int = 64,
    sequence: SequencePlan | None = None,
) -> tuple[WritePlan, ReadPlan]:
    """Build the stable compact write and owner-major read plans once per route."""
    write_plan = WritePlan.build(write_idx, num_experts, chunk_size, sequence)
    read_plan = ReadPlan.build(read_idx, read_weight, write_idx, write_plan)
    return write_plan, read_plan


def compact_write_transition(
    event_k: torch.Tensor,
    event_v: torch.Tensor,
    event_g: torch.Tensor,
    event_beta: torch.Tensor,
    compact_initial: torch.Tensor,
    write_plan: WritePlan,
    event_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the official FLA write-only WY/UT transition.

    Inputs use compact event order.  The returned tensors are
    ``(chunk_entry_state, event_v_new, cumulative_log2_decay, final_state)``.
    The CPU path is an independent recurrence oracle.  The CUDA path reuses
    FLA's intra-chunk WY and chunk-state kernels, with no read rows in the
    solve.
    """
    if event_k.ndim != 4 or event_v.ndim != 4:
        raise ValueError("event_k/event_v must have a leading singleton batch dimension")
    if event_g.ndim != 3 or event_beta.ndim != 3:
        raise ValueError("event_g/event_beta must have a leading singleton batch dimension")
    if compact_initial.ndim == 4:
        compact_initial = compact_initial.unsqueeze(0)
    if compact_initial.ndim != 5:
        raise ValueError("compact_initial must have shape [1, Nstream, H, K, V]")
    cu_seqlens = write_plan.stream_offsets
    if event_k.shape[1] != write_plan.num_events:
        raise ValueError("event tensors are not in WritePlan compact order")
    if event_gate is not None:
        if event_gate.ndim == 3 and event_gate.shape[-1] == 1:
            event_gate = event_gate.squeeze(-1)
        if event_gate.ndim == 2 and event_gate.shape[0] == 1:
            event_gate = event_gate[0]
        if tuple(event_gate.shape) != (write_plan.num_events,):
            raise ValueError("event_gate must have shape [Nwrite] or [1,Nwrite,1]")
        event_beta = event_beta * event_gate[..., None]

    if event_k.is_cuda:
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
        try:
            from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
        except ModuleNotFoundError:  # pragma: no cover - compatibility path
            from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
        from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices
        from fla.ops.utils.constant import RCP_LN2

        chunk_indices = prepare_chunk_indices(cu_seqlens, write_plan.chunk_size)
        event_g_cumsum = chunk_local_cumsum(
            g=event_g,
            chunk_size=write_plan.chunk_size,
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
            chunk_size=write_plan.chunk_size,
        )
        chunk_states, event_v_new, final_state = chunk_gated_delta_rule_fwd_h(
            k=event_k,
            w=w,
            u=u,
            g=event_g_cumsum,
            initial_state=compact_initial,
            output_final_state=True,
            chunk_size=write_plan.chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        return chunk_states, event_v_new, event_g_cumsum, final_state

    # The independent CPU recurrence is kept here rather than calling the S
    # reference operator, so plan/readout tests do not share the same core.
    event_g_cumsum = torch.empty_like(event_g, dtype=torch.float32)
    event_v_new = torch.empty_like(event_v)
    chunk_states: list[torch.Tensor] = []
    finals: list[torch.Tensor] = []
    ln2 = torch.tensor(2.0, device=event_g.device, dtype=torch.float32).log()
    for stream in range(write_plan.num_streams):
        start = int(write_plan.stream_offsets[stream].item())
        end = int(write_plan.stream_offsets[stream + 1].item())
        state = compact_initial[0, stream].float()
        for chunk_start in range(start, end, write_plan.chunk_size):
            chunk_end = min(chunk_start + write_plan.chunk_size, end)
            chunk_states.append(state.to(event_k.dtype))
            cumulative = torch.zeros(state.shape[0], device=event_k.device, dtype=torch.float32)
            for event in range(chunk_start, chunk_end):
                cumulative = cumulative + event_g[0, event].float() / ln2
                event_g_cumsum[0, event] = cumulative
                key = event_k[0, event].float()
                value = event_v[0, event].float()
                state = state * event_g[0, event].float().exp()[:, None, None]
                correction = torch.einsum("hk,hkv->hv", key, state)
                residual = event_beta[0, event].float()[:, None] * (value - correction)
                event_v_new[0, event] = residual.to(event_v_new.dtype)
                state = state + key[:, :, None] * residual[:, None, :]
        finals.append(state)
    if chunk_states:
        chunk_states_tensor = torch.stack(chunk_states, dim=0).unsqueeze(0)
    else:
        chunk_states_tensor = torch.empty(
            1, 0, compact_initial.shape[2], compact_initial.shape[3], compact_initial.shape[4],
            device=event_k.device, dtype=event_k.dtype,
        )
    final_state = torch.stack(finals, dim=0).unsqueeze(0)
    return chunk_states_tensor, event_v_new, event_g_cumsum, final_state


def fixed_route_write_only_bridge(
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
    scale: float | None = None,
) -> torch.Tensor:
    """Sparse readout bridge for already-produced write-only intermediates.

    The sparse readout has an analytic fixed-route VJP.  The upstream mapping
    from raw K/V/g/beta through FLA's WY/UT intermediates remains a separately
    named bridge until its shared transition adjoint is connected.
    """
    return owner_major_sparse_readout(
        q=q,
        event_k=event_k,
        event_v_new=event_v_new,
        event_g_cumsum=event_g_cumsum,
        chunk_states=chunk_states,
        initial_state=initial_state,
        read_weight=read_weight,
        write_plan=write_plan,
        read_plan=read_plan,
        scale=scale,
    )


def fixed_route_write_backward_bridge(
    grad_output: torch.Tensor | None,
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_v_new: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
    raw_event_k: torch.Tensor,
    raw_event_v: torch.Tensor,
    raw_event_g: torch.Tensor,
    raw_event_beta: torch.Tensor,
    compact_initial: torch.Tensor,
    *,
    grad_final_state: torch.Tensor | None = None,
    scale: float | None = None,
    raw_event_gate: torch.Tensor | None = None,
    plan: TransitionAdjointPlan | None = None,
    backend: TransitionAdjointBackend = "cpu_reference",
    query_tile: int | None = None,
) -> tuple[TransitionAdjointResult, tuple[torch.Tensor, ...] | None]:
    """Compose fixed-route sparse readout VJP with the transition adjoint.

    The CPU backend remains an independent FP32 oracle.  The explicit
    ``backend="triton"`` path composes the official BF16 FLA WY/UT backward
    with the same handoff contract.  Unsupported CUDA shapes raise through
    ``compact_transition_adjoint`` rather than silently falling back.
    """
    return compact_transition_adjoint_from_readout(
        grad_output=grad_output,
        q=q,
        event_k=event_k,
        event_v_new=event_v_new,
        event_g_cumsum=event_g_cumsum,
        chunk_states=chunk_states,
        initial_state=initial_state,
        read_weight=read_weight,
        write_plan=write_plan,
        read_plan=read_plan,
        raw_event_k=raw_event_k,
        raw_event_v=raw_event_v,
        raw_event_g=raw_event_g,
        raw_event_beta=raw_event_beta,
        compact_initial=compact_initial,
        grad_final_state=grad_final_state,
        scale=scale,
        event_gate=raw_event_gate,
        plan=plan,
        backend=backend,
        readout_query_tile=query_tile,
    )


class _FixedRouteWriteReadoutFunction(torch.autograd.Function):
    """Autograd bridge for official compact writes plus fixed sparse reads."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        raw_event_k: torch.Tensor,
        raw_event_v: torch.Tensor,
        raw_event_g: torch.Tensor,
        raw_event_beta: torch.Tensor,
        raw_event_gate: torch.Tensor | None,
        compact_initial: torch.Tensor,
        read_weight: torch.Tensor,
        write_plan: WritePlan,
        read_plan: ReadPlan,
        scale: float,
        backend: TransitionAdjointBackend,
        query_tile: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        initial_view = compact_initial[0] if compact_initial.ndim == 5 else compact_initial
        batch = write_plan.sequence.batch
        experts = write_plan.num_experts
        heads, key_dim, value_dim = initial_view.shape[1:]
        initial_public = initial_view.reshape(batch, experts, heads, key_dim, value_dim).permute(
            0, 2, 1, 3, 4
        ).contiguous()
        chunk_states, event_v_new, event_g_cumsum, final_state = compact_write_transition(
            raw_event_k,
            raw_event_v,
            raw_event_g,
            raw_event_beta,
            compact_initial,
            write_plan,
            event_gate=raw_event_gate,
        )
        if query_tile is None:
            output = owner_major_sparse_readout(
                q,
                raw_event_k,
                event_v_new,
                event_g_cumsum,
                chunk_states,
                initial_public,
                read_weight,
                write_plan,
                read_plan,
                scale,
            )
        else:
            output = owner_major_sparse_readout_query_tiles(
                q,
                raw_event_k,
                event_v_new,
                event_g_cumsum,
                chunk_states,
                initial_public,
                read_weight,
                write_plan,
                read_plan,
                scale,
                query_tile=query_tile,
            )
        ctx.save_for_backward(
            q,
            raw_event_k,
            raw_event_v,
            raw_event_g,
            raw_event_beta,
            compact_initial,
            read_weight,
            event_v_new,
            event_g_cumsum,
            chunk_states,
        )
        ctx.raw_event_gate = raw_event_gate
        ctx.write_plan = write_plan
        ctx.read_plan = read_plan
        ctx.scale = float(scale)
        ctx.backend = backend
        ctx.query_tile = query_tile
        return output, final_state

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor, grad_final_state: torch.Tensor | None):
        (
            q,
            raw_event_k,
            raw_event_v,
            raw_event_g,
            raw_event_beta,
            compact_initial,
            read_weight,
            event_v_new,
            event_g_cumsum,
            chunk_states,
        ) = ctx.saved_tensors
        initial_view = compact_initial[0] if compact_initial.ndim == 5 else compact_initial
        batch = ctx.write_plan.sequence.batch
        experts = ctx.write_plan.num_experts
        heads, key_dim, value_dim = initial_view.shape[1:]
        initial_public = initial_view.reshape(batch, experts, heads, key_dim, value_dim).permute(
            0, 2, 1, 3, 4
        ).contiguous()
        result, readout_grads = fixed_route_write_backward_bridge(
            grad_output=grad_output,
            q=q,
            event_k=raw_event_k,
            event_v_new=event_v_new,
            event_g_cumsum=event_g_cumsum,
            chunk_states=chunk_states,
            initial_state=initial_public,
            read_weight=read_weight,
            write_plan=ctx.write_plan,
            read_plan=ctx.read_plan,
            raw_event_k=raw_event_k,
            raw_event_v=raw_event_v,
            raw_event_g=raw_event_g,
            raw_event_beta=raw_event_beta,
            compact_initial=compact_initial,
            grad_final_state=grad_final_state,
            scale=ctx.scale,
            raw_event_gate=ctx.raw_event_gate,
            backend=ctx.backend,
            query_tile=ctx.query_tile,
        )
        d_q = None if readout_grads is None else readout_grads[0]
        d_read_weight = None if readout_grads is None else readout_grads[6]

        def restore_event_gradient(gradient: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
            restored = gradient.unsqueeze(0)
            return restored.to(dtype=source.dtype).reshape_as(source)

        d_event_gate = result.d_event_gate
        if d_event_gate is not None and ctx.raw_event_gate is not None:
            d_event_gate = d_event_gate.reshape_as(ctx.raw_event_gate).to(ctx.raw_event_gate.dtype)
        return (
            d_q,
            restore_event_gradient(result.d_event_k, raw_event_k),
            restore_event_gradient(result.d_event_v, raw_event_v),
            restore_event_gradient(result.d_event_g, raw_event_g),
            restore_event_gradient(result.d_event_beta, raw_event_beta),
            d_event_gate,
            result.d_initial.to(dtype=compact_initial.dtype),
            d_read_weight,
            None,
            None,
            None,
            None,
            None,
        )


def fixed_route_write_readout(
    q: torch.Tensor,
    raw_event_k: torch.Tensor,
    raw_event_v: torch.Tensor,
    raw_event_g: torch.Tensor,
    raw_event_beta: torch.Tensor,
    compact_initial: torch.Tensor,
    read_weight: torch.Tensor,
    write_plan: WritePlan,
    read_plan: ReadPlan,
    *,
    raw_event_gate: torch.Tensor | None = None,
    scale: float | None = None,
    backend: TransitionAdjointBackend = "cpu_reference",
    query_tile: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fixed-route compact writes and sparse reads with an explicit VJP."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    return _FixedRouteWriteReadoutFunction.apply(
        q,
        raw_event_k,
        raw_event_v,
        raw_event_g,
        raw_event_beta,
        raw_event_gate,
        compact_initial,
        read_weight,
        write_plan,
        read_plan,
        float(scale),
        backend,
        query_tile,
    )


__all__ = [
    "build_state_moe_plans",
    "compact_write_transition",
    "fixed_route_write_only_bridge",
    "fixed_route_write_backward_bridge",
    "fixed_route_write_readout",
]
