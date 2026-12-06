# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Compact State MoE transition adjoint.

The sparse readout VJP produces cotangents for the compact transition
intermediates ``U``, chunk-entry states ``H`` and cumulative log decay.  This
module packs those owner cotangents and applies an independent reverse
derivation of the write recurrence:

    h_t = exp(g_t) s_{t-1}
    u_t = beta_t (v_t - k_t.T @ h_t)
    s_t = h_t + k_t outer u_t

The implementation is deliberately CPU/FP32 for this milestone.  It is a
reference adjoint and a composable ABI for the future FLA WY/UT backward.  It
does not silently move CUDA inputs to a slow reference path.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from fla.ops.state_moe.sparse_plan import ReadPlan, WritePlan


_LN2 = 0.693147180559945309417232121458176568


@dataclass(frozen=True)
class TransitionAdjointPlan:
    """Immutable owner and offset metadata for the compact reverse scan."""

    write_plan: WritePlan
    event_stream: torch.Tensor
    event_owner_chunk: torch.Tensor
    event_owner_local_rank: torch.Tensor
    chunk_event_offsets: torch.Tensor
    chunk_lengths: torch.Tensor
    chunk_stream: torch.Tensor
    stream_chunk_offsets: torch.Tensor
    reverse_chunk_ids: torch.Tensor

    @classmethod
    def build(cls, write_plan: WritePlan) -> "TransitionAdjointPlan":
        """Create a plan without inspecting activation values or rebuilding routes."""
        return cls(
            write_plan=write_plan,
            event_stream=write_plan.event_stream,
            event_owner_chunk=write_plan.event_chunk,
            event_owner_local_rank=write_plan.event_local_rank,
            chunk_event_offsets=write_plan.chunk_offsets,
            chunk_lengths=write_plan.chunk_lengths,
            chunk_stream=write_plan.chunk_stream,
            stream_chunk_offsets=write_plan.chunk_prefix,
            reverse_chunk_ids=torch.arange(
                write_plan.num_chunks - 1,
                -1,
                -1,
                device=write_plan.chunk_lengths.device,
                dtype=torch.int32,
            ),
        )

    @property
    def num_events(self) -> int:
        return self.write_plan.num_events

    @property
    def num_chunks(self) -> int:
        return self.write_plan.num_chunks


@dataclass(frozen=True)
class TransitionAdjointResult:
    """Raw compact-input gradients produced by the CPU reference adjoint."""

    d_event_k: torch.Tensor
    d_event_v: torch.Tensor
    d_event_g: torch.Tensor
    d_event_beta: torch.Tensor
    d_initial: torch.Tensor
    readiness: str
    backend: str
    unimplemented: tuple[str, ...]

    @property
    def transition_input_gradients_ready(self) -> bool:
        return self.readiness == "cpu_fp32_reference"


def _compact_events(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim > 0 and tensor.shape[0] == 1:
        return tensor[0]
    return tensor


def _compact_initial(tensor: torch.Tensor, write_plan: WritePlan) -> tuple[torch.Tensor, bool]:
    expected = (
        write_plan.sequence.batch * write_plan.num_experts,
        write_plan.sequence.batch,
        write_plan.sequence.batch,
    )
    if tensor.ndim == 5 and tensor.shape[0] == 1:
        tensor = tensor[0]
        had_batch_axis = True
    elif tensor.ndim == 4:
        had_batch_axis = False
    else:
        raise ValueError("compact_initial must have shape [streams,H,K,V] or [1,streams,H,K,V]")
    streams = write_plan.sequence.batch * write_plan.num_experts
    if tensor.shape[0] != streams:
        raise ValueError(f"compact_initial has {tensor.shape[0]} streams, expected {streams}")
    return tensor, had_batch_axis


def _state_like_cotangent(
    tensor: torch.Tensor | None,
    *,
    name: str,
    write_plan: WritePlan,
    heads: int,
    key_dim: int,
    value_dim: int,
) -> torch.Tensor:
    """Normalize compact or public [B,H,E,K,V] state cotangents."""
    streams = write_plan.sequence.batch * write_plan.num_experts
    expected_compact = (streams, heads, key_dim, value_dim)
    if tensor is None:
        return torch.zeros(expected_compact, dtype=torch.float32, device=write_plan.event_stream.device)
    if tensor.ndim == 5 and tensor.shape[0] == 1 and tensor.shape[1:] == expected_compact:
        return tensor[0].float()
    if tuple(tensor.shape) == expected_compact:
        return tensor.float()
    expected_public = (write_plan.sequence.batch, heads, write_plan.num_experts, key_dim, value_dim)
    if tuple(tensor.shape) == expected_public:
        return tensor.permute(0, 2, 1, 3, 4).reshape(expected_compact).float()
    raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected compact {expected_compact} or public {expected_public}")


def _chunk_like_cotangent(
    tensor: torch.Tensor | None,
    *,
    name: str,
    write_plan: WritePlan,
    heads: int,
    key_dim: int,
    value_dim: int,
) -> torch.Tensor:
    expected = (write_plan.num_chunks, heads, key_dim, value_dim)
    if tensor is None:
        return torch.zeros(expected, dtype=torch.float32, device=write_plan.event_stream.device)
    if tensor.ndim == 5 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tuple(tensor.shape) != expected:
        raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {expected}")
    return tensor.float()


def _validate_event_cotangent(
    tensor: torch.Tensor | None,
    shape: tuple[int, ...],
    *,
    name: str,
    device: torch.device,
) -> torch.Tensor:
    if tensor is None:
        return torch.zeros(shape, device=device, dtype=torch.float32)
    tensor = _compact_events(tensor, name)
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {shape}")
    return tensor.float()


def _validate_cpu(*tensors: torch.Tensor | None) -> None:
    if any(tensor is not None and tensor.is_cuda for tensor in tensors):
        raise NotImplementedError(
            "compact_transition_adjoint is CPU/FP32 reference only; no silent CUDA fallback is provided"
        )


def _forward_recompute(
    event_k: torch.Tensor,
    event_v: torch.Tensor,
    event_g: torch.Tensor,
    event_beta: torch.Tensor,
    compact_initial: torch.Tensor,
    plan: TransitionAdjointPlan,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute state-before, pre-update state, and actual correction U."""
    events, heads, key_dim = event_k.shape
    value_dim = event_v.shape[-1]
    state_prev = torch.empty((events, heads, key_dim, value_dim), dtype=torch.float32)
    h_pre = torch.empty_like(state_prev)
    event_u = torch.empty((events, heads, value_dim), dtype=torch.float32)
    states = compact_initial.float().clone()
    for event in range(events):
        stream = int(plan.event_stream[event])
        state = states[stream]
        key = event_k[event].float()
        value = event_v[event].float()
        beta = event_beta[event].float()
        alpha = event_g[event].float().exp()
        state_prev[event] = state
        pre = state * alpha[:, None, None]
        h_pre[event] = pre
        correction = torch.einsum("hk,hkv->hv", key, pre)
        residual = beta[:, None] * (value - correction)
        event_u[event] = residual
        states[stream] = pre + key[:, :, None] * residual[:, None, :]
    return state_prev, h_pre, event_u


def compact_transition_adjoint(
    event_k: torch.Tensor,
    event_v: torch.Tensor,
    event_g: torch.Tensor,
    event_beta: torch.Tensor,
    compact_initial: torch.Tensor,
    write_plan: WritePlan,
    *,
    d_event_k: torch.Tensor | None = None,
    d_event_v_new: torch.Tensor | None = None,
    d_event_g_cumsum: torch.Tensor | None = None,
    d_chunk_state: torch.Tensor | None = None,
    d_initial_state: torch.Tensor | None = None,
    d_final_state: torch.Tensor | None = None,
    plan: TransitionAdjointPlan | None = None,
) -> TransitionAdjointResult:
    """Merge sparse-readout and final-state cotangents through compact writes.

    ``event_g`` is the natural-log per-event decay used by the recurrent
    update. ``d_event_g_cumsum`` is with respect to the FLA-compatible local
    log2 cumulative decay. The conversion by ``1 / ln(2)`` is performed here.
    ``d_event_v_new`` is the cotangent of the actual delta correction ``U``.

    The function returns gradients with respect to the raw compact inputs. It
    supports only CPU tensors in this milestone and performs all reverse
    arithmetic in FP32. Hard route IDs remain fixed in ``WritePlan``.
    """
    _validate_cpu(
        event_k,
        event_v,
        event_g,
        event_beta,
        compact_initial,
        d_event_k,
        d_event_v_new,
        d_event_g_cumsum,
        d_chunk_state,
        d_initial_state,
        d_final_state,
    )
    if plan is None:
        plan = TransitionAdjointPlan.build(write_plan)
    if plan.write_plan is not write_plan and plan.write_plan.num_events != write_plan.num_events:
        raise ValueError("TransitionAdjointPlan does not match WritePlan")

    event_k = _compact_events(event_k, "event_k")
    event_v = _compact_events(event_v, "event_v")
    event_g = _compact_events(event_g, "event_g")
    event_beta = _compact_events(event_beta, "event_beta")
    if event_k.ndim != 3 or event_v.ndim != 3 or event_g.ndim != 2 or event_beta.ndim != 2:
        raise ValueError("compact events must have shapes [N,H,K], [N,H,V], and [N,H] for g/beta")
    events, heads, key_dim = event_k.shape
    value_dim = event_v.shape[-1]
    if events != write_plan.num_events or event_v.shape[:2] != (events, heads):
        raise ValueError("event tensors do not match WritePlan compact event count")
    if event_g.shape != (events, heads) or event_beta.shape != (events, heads):
        raise ValueError("event_g and event_beta must match [N,H]")
    initial_view, had_batch_axis = _compact_initial(compact_initial, write_plan)
    if tuple(initial_view.shape[1:]) != (heads, key_dim, value_dim):
        raise ValueError("compact_initial head/key/value dimensions do not match event tensors")

    d_k = _validate_event_cotangent(d_event_k, (events, heads, key_dim), name="d_event_k", device=event_k.device)
    d_u = _validate_event_cotangent(
        d_event_v_new,
        (events, heads, value_dim),
        name="d_event_v_new",
        device=event_k.device,
    )
    d_g_cumsum = _validate_event_cotangent(
        d_event_g_cumsum,
        (events, heads),
        name="d_event_g_cumsum",
        device=event_k.device,
    )
    d_h = _chunk_like_cotangent(
        d_chunk_state,
        name="d_chunk_state",
        write_plan=write_plan,
        heads=heads,
        key_dim=key_dim,
        value_dim=value_dim,
    )
    d_initial_direct = _state_like_cotangent(
        d_initial_state,
        name="d_initial_state",
        write_plan=write_plan,
        heads=heads,
        key_dim=key_dim,
        value_dim=value_dim,
    )
    d_final = _state_like_cotangent(
        d_final_state,
        name="d_final_state",
        write_plan=write_plan,
        heads=heads,
        key_dim=key_dim,
        value_dim=value_dim,
    )

    state_prev, h_pre, event_u = _forward_recompute(
        event_k, event_v, event_g, event_beta, initial_view, plan
    )
    d_event_k_out = d_k.clone()
    d_event_v_out = torch.zeros_like(event_v, dtype=torch.float32)
    d_event_g_out = torch.zeros_like(event_g, dtype=torch.float32)
    d_event_beta_out = torch.zeros_like(event_beta, dtype=torch.float32)
    d_state_after = d_final.clone()
    d_initial_out = d_initial_direct.clone()

    # Reverse compact chunks. Each chunk receives the carry from the later
    # chunk in the same (document, expert) stream, then adds its direct H
    # cotangent before handing the carry to the preceding chunk.
    for chunk_id in range(plan.num_chunks - 1, -1, -1):
        stream = int(plan.chunk_stream[chunk_id])
        start = int(plan.chunk_event_offsets[chunk_id])
        end = int(plan.chunk_event_offsets[chunk_id + 1])
        carry = d_state_after[stream]
        cumulative_g_cotangent = torch.zeros(heads, dtype=torch.float32)
        for event in range(end - 1, start - 1, -1):
            key = event_k[event].float()
            value = event_v[event].float()
            beta = event_beta[event].float()
            pre = h_pre[event]
            previous = state_prev[event]
            residual = event_u[event]

            # s_t = h_t + k_t outer u_t
            d_h_pre = carry.clone()
            d_event_k_out[event] += torch.einsum("hkv,hv->hk", carry, residual)
            d_u_total = d_u[event] + torch.einsum("hk,hkv->hv", key, carry)

            # u_t = beta_t (v_t - k_t.T @ h_t)
            correction = torch.einsum("hk,hkv->hv", key, pre)
            d_event_beta_out[event] += torch.einsum("hv,hv->h", d_u_total, value - correction)
            d_event_v_out[event] += beta[:, None] * d_u_total
            d_correction = -beta[:, None] * d_u_total
            d_event_k_out[event] += torch.einsum("hv,hkv->hk", d_correction, pre)
            d_h_pre += torch.einsum("hk,hv->hkv", key, d_correction)

            # h_t = exp(g_t) s_{t-1}
            alpha = event_g[event].float().exp()
            d_alpha = torch.einsum("hkv,hkv->h", d_h_pre, previous)
            d_event_g_out[event] += alpha * d_alpha
            carry = alpha[:, None, None] * d_h_pre

            # The readout's dG is with respect to local cumulative log2 gate.
            # Reverse the prefix sum and convert back to natural-log g.
            cumulative_g_cotangent += d_g_cumsum[event]
            d_event_g_out[event] += cumulative_g_cotangent / _LN2
            # ``carry`` is the cotangent of the state before this event.

        carry = carry + d_h[chunk_id]
        d_state_after[stream] = carry

    d_initial_out += d_state_after
    if had_batch_axis:
        d_initial_result = d_initial_out.unsqueeze(0)
    else:
        d_initial_result = d_initial_out

    return TransitionAdjointResult(
        d_event_k=d_event_k_out.to(event_k.dtype),
        d_event_v=d_event_v_out.to(event_v.dtype),
        d_event_g=d_event_g_out.to(event_g.dtype),
        d_event_beta=d_event_beta_out.to(event_beta.dtype),
        d_initial=d_initial_result.to(compact_initial.dtype),
        readiness="cpu_fp32_reference",
        backend="independent_recurrent_reverse_scan",
        unimplemented=(
            "cuda_triton_transition_vjp",
            "write_gate_parameterization_chain_above_effective_beta",
        ),
    )


def compact_transition_adjoint_from_readout(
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
    plan: TransitionAdjointPlan | None = None,
) -> tuple[TransitionAdjointResult, tuple[torch.Tensor, ...] | None]:
    """Compose sparse-readout VJP with the CPU compact transition adjoint."""
    if grad_output is None:
        readout_grads = None
        d_event_k = d_event_v_new = d_event_g = d_chunk = d_initial = None
    else:
        from fla.ops.state_moe.sparse_readout import sparse_readout_vjp

        if scale is None:
            scale = q.shape[-1] ** -0.5
        readout_grads = sparse_readout_vjp(
            grad_output,
            q,
            event_k,
            event_v_new,
            event_g_cumsum,
            chunk_states,
            initial_state,
            read_weight,
            write_plan,
            read_plan,
            float(scale),
        )
        d_event_k, d_event_v_new, d_event_g, d_chunk, d_initial = readout_grads[1:6]
    result = compact_transition_adjoint(
        raw_event_k,
        raw_event_v,
        raw_event_g,
        raw_event_beta,
        compact_initial,
        write_plan,
        d_event_k=d_event_k,
        d_event_v_new=d_event_v_new,
        d_event_g_cumsum=d_event_g,
        d_chunk_state=d_chunk,
        d_initial_state=d_initial,
        d_final_state=grad_final_state,
        plan=plan,
    )
    return result, readout_grads


__all__ = [
    "TransitionAdjointPlan",
    "TransitionAdjointResult",
    "compact_transition_adjoint",
    "compact_transition_adjoint_from_readout",
]
