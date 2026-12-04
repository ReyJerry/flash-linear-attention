# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Exact projected-state routing with chunk checkpoint/recompute.

This module is a differentiable bring-up path for candidate D.  It keeps a
fixed ``[key_dim, value_dim]`` state bank per ``(batch, head, expert)`` and
uses the same transition for the full state and its first ``index_dim`` value
channels.  Write routing is head-shared top-1 from the projected key.  Read
routing evaluates the current post-write state for every expert, combines a
static address score with one scalar projected-state score, and reads only the
selected top-k states.

The implementation deliberately uses ordinary PyTorch tensor operations so it
is an independent mathematical and autograd reference for a future Triton
kernel.  Training can checkpoint each time chunk and recompute it in backward.
No historical state is reconstructed by dividing by a decay, and no FP64
computation is used.  BF16 inputs use FP32 accumulation by default.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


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
) -> tuple[torch.Tensor, ...]:
    """Run one causal chunk from a boundary state without state inversion."""

    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    experts = state.shape[2]
    outputs: list[torch.Tensor] = []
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
        selected = torch.topk(selected_scores, k=read_topk, dim=-1, sorted=True).indices
        selected_weights = torch.softmax(shared_scores_t.gather(-1, selected), dim=-1)

        selected_state = state.gather(
            2,
            selected[:, None, :, None, None].expand(batch, heads, read_topk, key_dim, value_dim),
        )
        read_value = torch.einsum('bhk,bhrkv->bhrv', q_t * scale, selected_state)
        output_t = (read_value * selected_weights[:, None, :, None]).sum(dim=2)

        outputs.append(output_t)
        if return_metadata:
            read_experts.append(selected)
            read_weights.append(selected_weights)
            read_scores.append(shared_scores_t)
            static_scores.append(static_t.mean(dim=1))
            dynamic_scores.append(dynamic_t.mean(dim=1))

    output = torch.stack(outputs, dim=1)
    if not return_metadata:
        return output, state
    return (
        output,
        state,
        torch.stack(read_experts, dim=1),
        torch.stack(read_weights, dim=1),
        torch.stack(read_scores, dim=1),
        torch.stack(static_scores, dim=1),
        torch.stack(dynamic_scores, dim=1),
    )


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

        def run_chunk(state_input, q_input, k_input, v_input, decay_input, beta_input, expert_input, gate_input):
            return _run_exact_chunk(
                state_input,
                q_input,
                k_input,
                v_input,
                decay_input,
                beta_input,
                expert_input,
                gate_input,
                address,
                index_proj,
                gamma,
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
        if should_checkpoint:
            chunk_result = checkpoint(
                run_chunk,
                state,
                q_chunk,
                k_chunk,
                v_chunk,
                log_decay_chunk,
                beta_chunk,
                write_expert_chunk,
                write_gate_chunk,
                use_reentrant=False,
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


def exact_projected_state_routing_reference(*args: Any, **kwargs: Any):
    """Reference entry point without checkpointing or chunk-size dependence."""

    kwargs = dict(kwargs)
    q = args[0] if args else kwargs['q']
    if 'chunk_size' not in kwargs:
        kwargs['chunk_size'] = q.shape[1]
    kwargs['use_checkpoint'] = False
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
            use_checkpoint=False,
            return_metadata=False,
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
        'variant': 'exact_projected_state_routing_reference',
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
        'cold_seconds': cold_seconds,
        'median_seconds': median_seconds,
        'tokens_per_second': batch * length / median_seconds,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
    }


__all__ = [
    'ExactRouteMetadata',
    'benchmark_exact_projected_state_routing',
    'exact_projected_state_routing',
    'exact_projected_state_routing_reference',
]
