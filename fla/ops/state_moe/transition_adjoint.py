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

The CPU/FP32 reverse scan remains an independent oracle.  The production
backend composes the official FLA chunkwise WY/UT backward with explicit
cotangents for compact ``U`` and chunk-entry ``H`` buffers.  It does not
silently move CUDA inputs to a slow reference path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

from fla.ops.state_moe.sparse_plan import ReadPlan, WritePlan


_LN2 = 0.693147180559945309417232121458176568
TransitionAdjointBackend = Literal["cpu_reference", "triton"]


class TransitionAdjointBackendError(NotImplementedError):
    """Raised when a requested transition-adjoint backend is unavailable.

    This is deliberately separate from a numerical or shape error.  Callers
    can use it to stop a training run instead of accidentally falling back to
    the CPU reference implementation.
    """


@dataclass(frozen=True)
class TransitionAdjointBackendStatus:
    """Machine-readable status for the explicit transition-adjoint ABI."""

    backend: str
    shape_supported: bool
    implemented: bool
    reason: str
    device: str
    dtype: str
    heads: int | None
    key_dim: int | None
    value_dim: int | None
    chunk_size: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "shape_supported": self.shape_supported,
            "implemented": self.implemented,
            "reason": self.reason,
            "device": self.device,
            "dtype": self.dtype,
            "heads": self.heads,
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "chunk_size": self.chunk_size,
        }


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
    """Raw compact-input gradients produced by an explicit backend."""

    d_event_k: torch.Tensor
    d_event_v: torch.Tensor
    d_event_g: torch.Tensor
    d_event_beta: torch.Tensor
    d_initial: torch.Tensor
    readiness: str
    backend: str
    unimplemented: tuple[str, ...]
    d_event_gate: torch.Tensor | None = None

    @property
    def transition_input_gradients_ready(self) -> bool:
        return self.readiness in {"cpu_fp32_reference", "bf16_fla_wy_ut_cuda"}


def triton_transition_adjoint_shape_gate(
    event_k: torch.Tensor,
    event_v: torch.Tensor,
    event_g: torch.Tensor,
    event_beta: torch.Tensor,
    compact_initial: torch.Tensor,
    write_plan: WritePlan,
) -> TransitionAdjointBackendStatus:
    """Describe the first BF16 Triton transition-VJP admission contract.

    The gate is intentionally stricter than the CPU oracle.  It describes the
    production target currently being wired to the FLA WY/UT backward: CUDA,
    BF16 event/state I/O, FP32 gate inputs or BF16 gates, H2/H8, dk=64,
    dv=128, and compact chunks of 32 or 64.  ``implemented`` is true when
    the connected path consumes the compact FLA W/U/H buffers.  Returning a
    status instead of falling through makes unsupported shapes observable to
    schedulers and training callers.
    """
    event_k = _compact_events(event_k, "event_k")
    event_v = _compact_events(event_v, "event_v")
    event_g = _compact_events(event_g, "event_g")
    event_beta = _compact_events(event_beta, "event_beta")
    device = str(event_k.device)
    dtype = str(event_k.dtype).replace("torch.", "")
    shape = (None, None, None)
    if event_k.ndim == 3:
        shape = (event_k.shape[1], event_k.shape[2], event_v.shape[-1] if event_v.ndim == 3 else None)
    heads, key_dim, value_dim = shape
    reasons: list[str] = []
    if not event_k.is_cuda:
        reasons.append("device must be CUDA")
    if event_k.dtype != torch.bfloat16 or event_v.dtype != torch.bfloat16:
        reasons.append("event_k and event_v must use BF16 I/O")
    if event_k.ndim != 3 or event_v.ndim != 3 or event_g.ndim != 2 or event_beta.ndim != 2:
        reasons.append("compact events must be [N,H,K], [N,H,V], [N,H], [N,H]")
    if heads not in (2, 8):
        reasons.append("heads must be 2 or 8")
    if key_dim != 64:
        reasons.append("key_dim must be 64")
    if value_dim != 128:
        reasons.append("value_dim must be 128")
    if event_g.dtype not in (torch.bfloat16, torch.float32) or event_beta.dtype not in (torch.bfloat16, torch.float32):
        reasons.append("event_g and event_beta must be BF16 or FP32")
    if compact_initial.dtype not in (torch.bfloat16, torch.float32):
        reasons.append("compact_initial must be BF16 or FP32")
    if write_plan.chunk_size not in (32, 64):
        reasons.append("chunk_size must be 32 or 64")
    shape_supported = not reasons
    return TransitionAdjointBackendStatus(
        backend="triton",
        shape_supported=shape_supported,
        implemented=not reasons,
        reason=("; ".join(reasons) if reasons else "admitted BF16 FLA WY/UT transition VJP"),
        device=device,
        dtype=dtype,
        heads=heads,
        key_dim=key_dim,
        value_dim=value_dim,
        chunk_size=write_plan.chunk_size,
    )


def _raise_unavailable_triton_backend(
    event_k: torch.Tensor,
    event_v: torch.Tensor,
    event_g: torch.Tensor,
    event_beta: torch.Tensor,
    compact_initial: torch.Tensor,
    write_plan: WritePlan,
) -> None:
    status = triton_transition_adjoint_shape_gate(
        event_k, event_v, event_g, event_beta, compact_initial, write_plan
    )
    if not status.shape_supported:
        raise TransitionAdjointBackendError(
            "triton transition adjoint rejected by shape/device gate: " + status.reason
        )
    raise TransitionAdjointBackendError("triton transition adjoint unavailable: " + status.reason)


def _compact_transition_adjoint_triton(
    event_k: torch.Tensor,
    event_v: torch.Tensor,
    event_g: torch.Tensor,
    event_beta: torch.Tensor,
    compact_initial: torch.Tensor,
    write_plan: WritePlan,
    *,
    d_event_k: torch.Tensor | None,
    d_event_v_new: torch.Tensor | None,
    d_event_g_cumsum: torch.Tensor | None,
    d_chunk_state: torch.Tensor | None,
    d_initial_state: torch.Tensor | None,
    d_final_state: torch.Tensor | None,
    event_gate: torch.Tensor | None,
) -> TransitionAdjointResult:
    """Run compact transition VJP through the official FLA chunk kernels.

    The readout cotangent ``d_event_v_new`` uses the ABI
    ``d_event_v_new = dL / d(fwd_h.v_new)``. The owner-major readout already
    includes its local log2-decay factor, so this seed is passed to the
    official ``bwd_dhu`` input that represents the pre-gate ``v_new``
    cotangent.
    """

    event_k = _compact_events(event_k, "event_k")
    event_v = _compact_events(event_v, "event_v")
    event_g = _compact_events(event_g, "event_g")
    event_beta = _compact_events(event_beta, "event_beta")
    if event_k.ndim != 3 or event_v.ndim != 3 or event_g.ndim != 2 or event_beta.ndim != 2:
        raise TransitionAdjointBackendError(
            "triton transition adjoint requires compact event tensors with rank 3/3/2/2"
        )
    events, heads, key_dim = event_k.shape
    value_dim = event_v.shape[-1]
    if events != write_plan.num_events or event_v.shape[:2] != (events, heads):
        raise ValueError("event tensors do not match WritePlan compact event count")
    if event_g.shape != (events, heads) or event_beta.shape != (events, heads):
        raise ValueError("event_g and event_beta must match [N,H]")
    initial_view, had_batch_axis = _compact_initial(compact_initial, write_plan)
    if tuple(initial_view.shape[1:]) != (heads, key_dim, value_dim):
        raise ValueError("compact_initial head/key/value dimensions do not match event tensors")

    d_k = _validate_event_cotangent(
        d_event_k, (events, heads, key_dim), name="d_event_k", device=event_k.device
    )
    d_u = _validate_event_cotangent(
        d_event_v_new,
        (events, heads, value_dim),
        name="d_event_v_new",
        device=event_k.device,
    )
    d_g_external = _validate_event_cotangent(
        d_event_g_cumsum,
        (events, heads),
        name="d_event_g_cumsum",
        device=event_k.device,
    )
    event_gate = _validate_event_gate(event_gate, events, device=event_k.device)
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

    from fla.ops.common.chunk_delta_h import (
        chunk_gated_delta_rule_bwd_dhu,
        chunk_gated_delta_rule_fwd_h,
    )
    from fla.ops.common.gate import chunk_gate_cumsum_bwd
    from fla.ops.gated_delta_rule.chunk_bwd_wy import chunk_gated_delta_rule_bwd_wy_dqkg
    from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
    from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices
    from fla.ops.utils.constant import RCP_LN2

    event_k_b = event_k.unsqueeze(0).contiguous()
    event_v_b = event_v.unsqueeze(0).contiguous()
    event_g_b = event_g.unsqueeze(0).contiguous()
    event_beta_effective = event_beta
    if event_gate is not None:
        event_beta_effective = event_beta * event_gate[:, None]
    event_beta_b = event_beta_effective.unsqueeze(0).contiguous()
    cu_seqlens = write_plan.stream_offsets.to(device=event_k.device, dtype=torch.long).contiguous()
    chunk_indices = prepare_chunk_indices(cu_seqlens, write_plan.chunk_size)
    if write_plan.num_streams != cu_seqlens.numel() - 1:
        raise ValueError("WritePlan stream count does not match compact cu_seqlens")
    if write_plan.num_chunks != len(chunk_indices):
        raise ValueError("WritePlan chunk order does not match FLA varlen chunk_indices")
    if heads != event_v_b.shape[2]:
        raise ValueError("compact transition adapter requires HV == H")
    event_g_cumsum = chunk_local_cumsum(
        g=event_g_b,
        chunk_size=write_plan.chunk_size,
        scale=RCP_LN2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=torch.float32,
        use_gate=False,
    )
    w, u, A = chunk_gated_delta_rule_fwd_intra(
        k=event_k_b,
        v=event_v_b,
        g=event_g_cumsum,
        beta=event_beta_b,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=write_plan.chunk_size,
    )
    h, event_v_new_b, _ = chunk_gated_delta_rule_fwd_h(
        k=event_k_b,
        w=w,
        u=u,
        g=event_g_cumsum,
        initial_state=initial_view,
        output_final_state=False,
        chunk_size=write_plan.chunk_size,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    zero_q = torch.zeros_like(event_k_b)
    zero_do = torch.zeros_like(event_v_b)
    d_u_b = d_u.unsqueeze(0).to(dtype=event_v_b.dtype).contiguous()
    d_final_b = d_final.contiguous() if d_final_state is not None else None
    d_chunk_b = d_h.unsqueeze(0).contiguous() if d_chunk_state is not None else None
    dh, d_initial_fla, dv_new = chunk_gated_delta_rule_bwd_dhu(
        q=zero_q,
        k=event_k_b,
        w=w,
        do=zero_do,
        dv=d_u_b,
        g=event_g_cumsum,
        h0=initial_view,
        dht=d_final_b,
        dht_chunks=d_chunk_b,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        chunk_size=write_plan.chunk_size,
        chunk_indices=chunk_indices,
    )
    _, dk, dv_raw, dbeta, dg = chunk_gated_delta_rule_bwd_wy_dqkg(
        q=zero_q,
        k=event_k_b,
        v=event_v_b,
        v_new=event_v_new_b,
        g=event_g_cumsum,
        beta=event_beta_b,
        A=A,
        h=h,
        do=zero_do,
        dh=dh,
        dv=dv_new,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        chunk_size=write_plan.chunk_size,
        chunk_indices=chunk_indices,
    )
    # FLA's WY backward emits the decay cotangent in the natural-log gate
    # convention used by the public GDN API.  The sparse readout cotangent is
    # with respect to the stored cumulative log2 gate, so convert only that
    # external term before reversing the raw per-event prefix.
    dg, _, _ = chunk_gate_cumsum_bwd(
        dg=dg + d_g_external.unsqueeze(0).to(dtype=dg.dtype) * RCP_LN2,
        g=event_g_b,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=write_plan.chunk_size,
        use_gate=False,
    )
    d_initial = d_initial_fla + d_initial_direct
    if had_batch_axis:
        d_initial = d_initial.unsqueeze(0)
    d_event_gate = None
    d_event_beta = dbeta.squeeze(0)
    if event_gate is not None:
        d_event_gate = (d_event_beta.float() * event_beta).sum(dim=1)
        d_event_beta = d_event_beta * event_gate[:, None]
    return TransitionAdjointResult(
        d_event_k=(dk.squeeze(0) + d_k.to(dk.dtype)).to(event_k.dtype),
        d_event_v=dv_raw.squeeze(0).to(event_v.dtype),
        d_event_g=dg.squeeze(0).to(event_g.dtype),
        d_event_beta=d_event_beta.to(event_beta.dtype),
        d_initial=d_initial.to(compact_initial.dtype),
        readiness="bf16_fla_wy_ut_cuda",
        backend="fla_chunkwise_wy_ut_transition_vjp",
        unimplemented=("write_gate_activation_chain_above_event_gate",),
        d_event_gate=None if d_event_gate is None else d_event_gate.to(event_gate.dtype),
    )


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


def _validate_event_gate(
    tensor: torch.Tensor | None,
    events: int,
    *,
    device: torch.device,
) -> torch.Tensor | None:
    if tensor is None:
        return None
    tensor = _compact_events(tensor, "event_gate")
    if tensor.ndim == 2 and tensor.shape[-1] == 1:
        tensor = tensor.squeeze(-1)
    if tuple(tensor.shape) != (events,):
        raise ValueError(f"event_gate has shape {tuple(tensor.shape)}, expected [{events}]")
    return tensor.to(device=device).float()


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
    event_gate: torch.Tensor | None = None,
    plan: TransitionAdjointPlan | None = None,
    backend: TransitionAdjointBackend = "cpu_reference",
) -> TransitionAdjointResult:
    """Merge sparse-readout and final-state cotangents through compact writes.

    ``event_g`` is the natural-log per-event decay used by the recurrent
    update. ``d_event_g_cumsum`` is with respect to the FLA-compatible local
    log2 cumulative decay. The conversion by ``1 / ln(2)`` is performed here.
    ``d_event_v_new`` is the cotangent of the actual delta correction ``U``.

    The function returns gradients with respect to the raw compact inputs.
    ``backend="cpu_reference"`` performs the independent FP32 oracle.
    ``backend="triton"`` is an explicit BF16 FLA WY/UT path.  CUDA inputs
    never silently fall back to the CPU oracle.
    """
    if backend not in ("cpu_reference", "triton"):
        raise ValueError(f"unsupported transition adjoint backend: {backend!r}")
    if backend == "triton":
        status = triton_transition_adjoint_shape_gate(
            event_k, event_v, event_g, event_beta, compact_initial, write_plan
        )
        if not status.shape_supported:
            raise TransitionAdjointBackendError(
                "triton transition adjoint rejected by shape/device gate: " + status.reason
            )
        return _compact_transition_adjoint_triton(
            event_k,
            event_v,
            event_g,
            event_beta,
            compact_initial,
            write_plan,
            d_event_k=d_event_k,
            d_event_v_new=d_event_v_new,
            d_event_g_cumsum=d_event_g_cumsum,
            d_chunk_state=d_chunk_state,
            d_initial_state=d_initial_state,
            d_final_state=d_final_state,
            event_gate=event_gate,
        )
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
        event_gate,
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
    event_gate = _validate_event_gate(event_gate, events, device=event_k.device)
    event_beta_raw = event_beta
    event_beta_effective = event_beta if event_gate is None else event_beta * event_gate[:, None]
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
        event_k, event_v, event_g, event_beta_effective, initial_view, plan
    )
    d_event_k_out = d_k.clone()
    d_event_v_out = torch.zeros_like(event_v, dtype=torch.float32)
    d_event_g_out = torch.zeros_like(event_g, dtype=torch.float32)
    d_event_beta_out = torch.zeros_like(event_beta_effective, dtype=torch.float32)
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
            beta = event_beta_effective[event].float()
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

    if event_gate is None:
        d_event_beta_result = d_event_beta_out
        d_event_gate_result = None
    else:
        d_event_beta_result = d_event_beta_out * event_gate[:, None]
        d_event_gate_result = (d_event_beta_out * event_beta_raw).sum(dim=1)
    return TransitionAdjointResult(
        d_event_k=d_event_k_out.to(event_k.dtype),
        d_event_v=d_event_v_out.to(event_v.dtype),
        d_event_g=d_event_g_out.to(event_g.dtype),
        d_event_beta=d_event_beta_result.to(event_beta_raw.dtype),
        d_initial=d_initial_result.to(compact_initial.dtype),
        readiness="cpu_fp32_reference",
        backend="independent_recurrent_reverse_scan",
        unimplemented=(
            "cuda_triton_transition_vjp",
            "write_gate_activation_chain_above_event_gate",
        ),
        d_event_gate=None if d_event_gate_result is None else d_event_gate_result.to(event_gate.dtype),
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
    event_gate: torch.Tensor | None = None,
    plan: TransitionAdjointPlan | None = None,
    backend: TransitionAdjointBackend = "cpu_reference",
    readout_query_tile: int | None = None,
) -> tuple[TransitionAdjointResult, tuple[torch.Tensor, ...] | None]:
    """Compose sparse-readout VJP with the CPU compact transition adjoint."""
    if grad_output is None:
        readout_grads = None
        d_event_k = d_event_v_new = d_event_g = d_chunk = d_initial = None
    else:
        from fla.ops.state_moe.sparse_readout import (
            owner_major_sparse_readout_vjp_query_tiles,
            sparse_readout_vjp,
        )

        if scale is None:
            scale = q.shape[-1] ** -0.5
        if readout_query_tile is None:
            readout_grads = sparse_readout_vjp(
                grad_output, q, event_k, event_v_new, event_g_cumsum, chunk_states,
                initial_state, read_weight, write_plan, read_plan, float(scale),
            )
        else:
            readout_grads = owner_major_sparse_readout_vjp_query_tiles(
                grad_output, q, event_k, event_v_new, event_g_cumsum, chunk_states,
                initial_state, read_weight, write_plan, read_plan, float(scale),
                query_tile=readout_query_tile,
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
        event_gate=event_gate,
        plan=plan,
        backend=backend,
    )
    return result, readout_grads


__all__ = [
    "TransitionAdjointBackendError",
    "TransitionAdjointBackendStatus",
    "TransitionAdjointPlan",
    "TransitionAdjointResult",
    "compact_transition_adjoint",
    "compact_transition_adjoint_from_readout",
    "triton_transition_adjoint_shape_gate",
]
