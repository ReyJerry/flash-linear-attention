# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Reference and Triton bring-up path for a sparse State MoE GDN recurrence.

The operator keeps one ``[K, V]`` state matrix per sequence, head, and expert.
Write routing is hard top-1 and read routing supplies unique top-k expert IDs
with continuous read weights.  Only the selected write expert is decayed and
updated.  Readout happens after the write, so a token can read its own update.

This first implementation uses expert-major recurrent Triton programs.  It
does not materialize a dense ``[B, T, H, E, K, V]`` state history.  The
backward currently uses the small-shape reference recurrence while the
forward kernel is being validated.  Benchmarking must therefore report the
backward path explicitly until a fused backward is added.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _state_moe_recurrent_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    write_idx_ptr,
    read_idx_ptr,
    read_weight_ptr,
    read_value_ptr,
    initial_state_ptr,
    final_state_ptr,
    B,
    T,
    H,
    E,
    K,
    V,
    KR,
    scale,
    stride_q_b,
    stride_q_t,
    stride_q_h,
    stride_k_b,
    stride_k_t,
    stride_k_h,
    stride_v_b,
    stride_v_t,
    stride_v_h,
    stride_g_b,
    stride_g_t,
    stride_g_h,
    stride_beta_b,
    stride_beta_t,
    stride_beta_h,
    stride_write_b,
    stride_write_t,
    stride_read_b,
    stride_read_t,
    stride_read_r,
    stride_weight_b,
    stride_weight_t,
    stride_weight_r,
    stride_read_value_b,
    stride_read_value_t,
    stride_read_value_h,
    stride_read_value_r,
    stride_read_value_v,
    stride_state_b,
    stride_state_h,
    stride_state_e,
    stride_state_k,
    stride_state_v,
    HAS_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    pid = tl.program_id(0)
    num_v_tiles = tl.cdiv(V, BV)
    tile_v = pid % num_v_tiles
    expert_head = pid // num_v_tiles
    expert = expert_head % E
    head_batch = expert_head // E
    head = head_batch % H
    batch = head_batch // H

    offsets_k = tl.arange(0, BK)
    offsets_v = tile_v * BV + tl.arange(0, BV)
    mask_k = offsets_k < K
    mask_v = offsets_v < V
    state_offsets = (
        batch * stride_state_b
        + head * stride_state_h
        + expert * stride_state_e
        + offsets_k[:, None] * stride_state_k
        + offsets_v[None, :] * stride_state_v
    )

    if HAS_INITIAL_STATE:
        state = tl.load(initial_state_ptr + state_offsets, mask=mask_k[:, None] & mask_v[None, :], other=0).to(tl.float32)
    else:
        state = tl.zeros((BK, BV), dtype=tl.float32)

    for t in tl.range(0, T):
        q_offsets = batch * stride_q_b + t * stride_q_t + head * stride_q_h + offsets_k
        k_offsets = batch * stride_k_b + t * stride_k_t + head * stride_k_h + offsets_k
        v_offsets = batch * stride_v_b + t * stride_v_t + head * stride_v_h + offsets_v
        q = tl.load(q_ptr + q_offsets, mask=mask_k, other=0).to(tl.float32) * scale
        k = tl.load(k_ptr + k_offsets, mask=mask_k, other=0).to(tl.float32)
        v = tl.load(v_ptr + v_offsets, mask=mask_v, other=0).to(tl.float32)

        write_idx = tl.load(write_idx_ptr + batch * stride_write_b + t * stride_write_t).to(tl.int32)
        write_match = write_idx == expert
        decay = tl.exp(tl.load(g_ptr + batch * stride_g_b + t * stride_g_t + head * stride_g_h).to(tl.float32))
        beta = tl.load(beta_ptr + batch * stride_beta_b + t * stride_beta_t + head * stride_beta_h).to(tl.float32)
        decayed_state = state * decay
        correction = tl.sum(decayed_state * k[:, None], axis=0)
        update = beta * (v - correction)
        updated_state = decayed_state + k[:, None] * update[None, :]
        state = tl.where(write_match, updated_state, state)

        read_value = tl.sum(state * q[:, None], axis=0)
        for r in range(KR):
            read_idx = tl.load(
                read_idx_ptr
                + batch * stride_read_b
                + t * stride_read_t
                + r * stride_read_r
            ).to(tl.int32)
            read_match = read_idx == expert
            value_offsets = (
                batch * stride_read_value_b
                + t * stride_read_value_t
                + head * stride_read_value_h
                + r * stride_read_value_r
                + offsets_v * stride_read_value_v
            )
            # Exactly one expert owns each unique top-k slot.  Non-matching
            # expert programs must leave that slot untouched to avoid a write
            # race with the matching program.
            tl.store(read_value_ptr + value_offsets, read_value, mask=mask_v & read_match)

        if STORE_FINAL_STATE:
            tl.store(final_state_ptr + state_offsets, state, mask=mask_k[:, None] & mask_v[None, :])


@triton.jit
def _state_moe_compact_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    write_tokens_ptr,
    write_offsets_ptr,
    read_tokens_ptr,
    read_slots_ptr,
    read_offsets_ptr,
    read_value_ptr,
    initial_state_ptr,
    final_state_ptr,
    B,
    T,
    H,
    E,
    K,
    V,
    KR,
    scale,
    stride_q_b,
    stride_q_t,
    stride_q_h,
    stride_k_b,
    stride_k_t,
    stride_k_h,
    stride_v_b,
    stride_v_t,
    stride_v_h,
    stride_g_b,
    stride_g_t,
    stride_g_h,
    stride_beta_b,
    stride_beta_t,
    stride_beta_h,
    stride_write_tokens_b,
    stride_write_tokens_t,
    stride_write_offsets_b,
    stride_write_offsets_e,
    stride_read_tokens_b,
    stride_read_tokens_t,
    stride_read_slots_b,
    stride_read_slots_t,
    stride_read_offsets_b,
    stride_read_offsets_e,
    stride_read_value_b,
    stride_read_value_t,
    stride_read_value_h,
    stride_read_value_r,
    stride_read_value_v,
    stride_state_b,
    stride_state_h,
    stride_state_e,
    stride_state_k,
    stride_state_v,
    HAS_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    pid = tl.program_id(0)
    num_v_tiles = tl.cdiv(V, BV)
    tile_v = pid % num_v_tiles
    expert_head = pid // num_v_tiles
    expert = expert_head % E
    head_batch = expert_head // E
    head = head_batch % H
    batch = head_batch // H

    offsets_k = tl.arange(0, BK)
    offsets_v = tile_v * BV + tl.arange(0, BV)
    mask_k = offsets_k < K
    mask_v = offsets_v < V
    state_offsets = (
        batch * stride_state_b
        + head * stride_state_h
        + expert * stride_state_e
        + offsets_k[:, None] * stride_state_k
        + offsets_v[None, :] * stride_state_v
    )
    if HAS_INITIAL_STATE:
        state = tl.load(initial_state_ptr + state_offsets, mask=mask_k[:, None] & mask_v[None, :], other=0).to(tl.float32)
    else:
        state = tl.zeros((BK, BV), dtype=tl.float32)

    write_start = tl.load(write_offsets_ptr + batch * stride_write_offsets_b + expert * stride_write_offsets_e).to(tl.int64)
    write_end = tl.load(write_offsets_ptr + batch * stride_write_offsets_b + (expert + 1) * stride_write_offsets_e).to(tl.int64)
    read_start = tl.load(read_offsets_ptr + batch * stride_read_offsets_b + expert * stride_read_offsets_e).to(tl.int64)
    read_end = tl.load(read_offsets_ptr + batch * stride_read_offsets_b + (expert + 1) * stride_read_offsets_e).to(tl.int64)
    write_pos = write_start
    read_pos = read_start

    max_events = (write_end - write_start) + (read_end - read_start)
    for _ in tl.range(0, max_events):
        next_write = tl.load(
            write_tokens_ptr + batch * stride_write_tokens_b + write_pos * stride_write_tokens_t,
            mask=write_pos < write_end,
            other=T,
        ).to(tl.int64)
        next_read = tl.load(
            read_tokens_ptr + batch * stride_read_tokens_b + read_pos * stride_read_tokens_t,
            mask=read_pos < read_end,
            other=T,
        ).to(tl.int64)
        next_token = tl.minimum(next_write, next_read)
        active = next_token < T
        is_write = active & (next_write == next_token)
        is_read = active & (next_read == next_token)
        token = tl.minimum(next_token, T - 1)

        q_offsets = batch * stride_q_b + token * stride_q_t + head * stride_q_h + offsets_k
        k_offsets = batch * stride_k_b + token * stride_k_t + head * stride_k_h + offsets_k
        v_offsets = batch * stride_v_b + token * stride_v_t + head * stride_v_h + offsets_v
        q = tl.load(q_ptr + q_offsets, mask=mask_k, other=0).to(tl.float32) * scale
        k = tl.load(k_ptr + k_offsets, mask=mask_k, other=0).to(tl.float32)
        v = tl.load(v_ptr + v_offsets, mask=mask_v, other=0).to(tl.float32)
        decay = tl.exp(tl.load(g_ptr + batch * stride_g_b + token * stride_g_t + head * stride_g_h).to(tl.float32))
        beta = tl.load(beta_ptr + batch * stride_beta_b + token * stride_beta_t + head * stride_beta_h).to(tl.float32)
        decayed_state = state * tl.where(is_write, decay, 1.0)
        correction = tl.sum(decayed_state * k[:, None], axis=0)
        update = beta * (v - correction)
        updated_state = decayed_state + k[:, None] * update[None, :]
        state = tl.where(is_write, updated_state, state)

        read_value = tl.sum(state * q[:, None], axis=0)
        read_slot = tl.load(
            read_slots_ptr + batch * stride_read_slots_b + read_pos * stride_read_slots_t,
            mask=is_read,
            other=0,
        ).to(tl.int64)
        value_offsets = (
            batch * stride_read_value_b
            + token * stride_read_value_t
            + head * stride_read_value_h
            + read_slot * stride_read_value_r
            + offsets_v * stride_read_value_v
        )
        tl.store(read_value_ptr + value_offsets, read_value, mask=mask_v & is_read)
        write_pos += is_write.to(tl.int64)
        read_pos += is_read.to(tl.int64)

    if STORE_FINAL_STATE:
        tl.store(final_state_ptr + state_offsets, state, mask=mask_k[:, None] & mask_v[None, :])


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    initial_state: torch.Tensor | None,
    num_experts: int,
):
    if not torch.cuda.is_available():
        raise RuntimeError('state_moe_recurrent requires a CUDA device for the Triton forward path.')
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
        raise ValueError('q and k must be [B, T, H, K], and v must be [B, T, H, V].')
    B, T, H, K = q.shape
    if v.shape[:3] != (B, T, H):
        raise ValueError('v must share the [B, T, H] dimensions with q.')
    if g.shape != (B, T, H) or beta.shape != (B, T, H):
        raise ValueError('g and beta must be [B, T, H].')
    if write_idx.shape != (B, T) or write_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError('write_idx must be an integer tensor with shape [B, T].')
    if read_idx.ndim != 3 or read_idx.shape[:2] != (B, T) or read_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError('read_idx must be an integer tensor with shape [B, T, Kr].')
    if read_weight.shape != read_idx.shape:
        raise ValueError('read_weight must have the same shape as read_idx.')
    if read_idx.shape[-1] < 1:
        raise ValueError('Kr must be positive.')
    if initial_state is not None and initial_state.shape != (B, H, num_experts, K, v.shape[-1]):
        raise ValueError('initial_state shape must be [B, H, E, K, V].')


def state_moe_recurrent_ref(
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
):
    """Small-shape differentiable reference for the write-then-read contract."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    E = int(num_experts) if num_experts is not None else int(read_idx.max().item()) + 1
    scale = K ** -0.5 if scale is None else scale
    qf, kf, vf = q.float(), k.float(), v.float()
    gf, betaf = g.float(), beta.float()
    if initial_state is None:
        initial = torch.zeros(B, H, E, K, V, device=q.device, dtype=torch.float32)
    else:
        initial = initial_state.float()
    states = [[initial[b, h, e] for e in range(E)] for b in range(B) for h in range(H)]
    outputs = []
    for t in range(T):
        token_outputs = []
        for b in range(B):
            head_outputs = []
            write_expert = int(write_idx[b, t].item())
            for h in range(H):
                state_list = states[b * H + h]
                state = state_list[write_expert] * gf[b, t, h].exp()
                correction = state.transpose(0, 1) @ kf[b, t, h]
                update = betaf[b, t, h] * (vf[b, t, h] - correction)
                state_list[write_expert] = state + kf[b, t, h].unsqueeze(-1) * update.unsqueeze(-2)
                read_states = []
                for r in range(read_idx.shape[-1]):
                    expert = int(read_idx[b, t, r].item())
                    read_states.append(state_list[expert].transpose(0, 1) @ (qf[b, t, h] * scale))
                head_outputs.append(torch.stack(read_states, dim=0))
            token_outputs.append(torch.stack(head_outputs, dim=0))
        outputs.append(torch.stack(token_outputs, dim=0))
    read_values = torch.stack(outputs, dim=1)
    result = (read_values * read_weight.float().unsqueeze(2).unsqueeze(-1)).sum(dim=3)
    final = torch.stack([torch.stack(row, dim=0) for row in states], dim=0).reshape(B, H, E, K, V)
    return result.to(v.dtype), final.to(v.dtype) if output_final_state else None


def _prepare_compact_metadata(write_idx: torch.Tensor, read_idx: torch.Tensor, num_experts: int):
    """Build stable expert-major event streams without moving counts to CPU."""
    B, T = write_idx.shape
    Kr = read_idx.shape[-1]
    device = write_idx.device
    token_ids = torch.arange(T, device=device, dtype=torch.int64)
    write_keys = write_idx.to(torch.int64) * T + token_ids
    write_tokens = torch.argsort(write_keys, dim=1, stable=True).to(torch.int32)
    write_counts = torch.zeros(B, num_experts, device=device, dtype=torch.int32)
    write_counts.scatter_add_(1, write_idx, torch.ones_like(write_idx, dtype=torch.int32))
    write_offsets = torch.cat((torch.zeros(B, 1, device=device, dtype=torch.int32), write_counts.cumsum(dim=1)), dim=1)

    event_ids = torch.arange(T * Kr, device=device, dtype=torch.int64)
    event_tokens = event_ids // Kr
    event_slots = event_ids % Kr
    read_flat = read_idx.reshape(B, T * Kr).to(torch.int64)
    read_keys = read_flat * (T * Kr) + event_tokens
    read_order = torch.argsort(read_keys, dim=1, stable=True)
    read_tokens = event_tokens.expand(B, -1).gather(1, read_order).to(torch.int32)
    read_slots = event_slots.expand(B, -1).gather(1, read_order).to(torch.int32)
    sorted_read_experts = read_flat.gather(1, read_order).to(torch.int32)
    read_counts = torch.zeros(B, num_experts, device=device, dtype=torch.int32)
    read_counts.scatter_add_(1, sorted_read_experts, torch.ones_like(sorted_read_experts, dtype=torch.int32))
    read_offsets = torch.cat((torch.zeros(B, 1, device=device, dtype=torch.int32), read_counts.cumsum(dim=1)), dim=1)
    return write_tokens, write_offsets, read_tokens, read_slots, read_offsets


class _StateMoERecurrentFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, write_idx, read_idx, read_weight, scale, initial_state, output_final_state, num_experts):
        B, T, H, K = q.shape
        V = v.shape[-1]
        E = int(num_experts)
        Kr = read_idx.shape[-1]
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        g = g.contiguous()
        beta = beta.contiguous()
        write_idx = write_idx.to(torch.int32).contiguous()
        read_idx = read_idx.to(torch.int32).contiguous()
        read_weight = read_weight.contiguous()
        write_tokens, write_offsets, read_tokens, read_slots, read_offsets = _prepare_compact_metadata(write_idx, read_idx, E)
        read_values = torch.empty(B, T, H, Kr, V, device=q.device, dtype=v.dtype)
        final_state = torch.empty(B, H, E, K, V, device=q.device, dtype=torch.float32) if output_final_state else None
        grid = (B * H * E * triton.cdiv(V, 16),)
        _state_moe_compact_fwd_kernel[grid](
            q,
            k,
            v,
            g,
            beta,
            write_tokens,
            write_offsets,
            read_tokens,
            read_slots,
            read_offsets,
            read_values,
            initial_state,
            final_state,
            B,
            T,
            H,
            E,
            K,
            V,
            Kr,
            K ** -0.5 if scale is None else scale,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            g.stride(0), g.stride(1), g.stride(2),
            beta.stride(0), beta.stride(1), beta.stride(2),
            write_tokens.stride(0), write_tokens.stride(1),
            write_offsets.stride(0), write_offsets.stride(1),
            read_tokens.stride(0), read_tokens.stride(1),
            read_slots.stride(0), read_slots.stride(1),
            read_offsets.stride(0), read_offsets.stride(1),
            read_values.stride(0), read_values.stride(1), read_values.stride(2), read_values.stride(3), read_values.stride(4),
            final_state.stride(0) if final_state is not None else 0,
            final_state.stride(1) if final_state is not None else 0,
            final_state.stride(2) if final_state is not None else 0,
            final_state.stride(3) if final_state is not None else 0,
            final_state.stride(4) if final_state is not None else 0,
            HAS_INITIAL_STATE=initial_state is not None,
            STORE_FINAL_STATE=output_final_state,
            BK=triton.next_power_of_2(K),
            BV=16,
            num_warps=4,
            num_stages=2,
        )
        output = (read_values.float() * read_weight.float().unsqueeze(2).unsqueeze(-1)).sum(dim=3).to(v.dtype)
        ctx.save_for_backward(q, k, v, g, beta, write_idx, read_idx, read_weight, initial_state if initial_state is not None else torch.empty(0, device=q.device))
        ctx.has_initial_state = initial_state is not None
        ctx.scale = scale
        ctx.output_final_state = output_final_state
        ctx.num_experts = E
        return output, final_state if output_final_state else None

    @staticmethod
    def backward(ctx, do, dfinal):
        q, k, v, g, beta, write_idx, read_idx, read_weight, initial_saved = ctx.saved_tensors
        tensors = [x.detach().requires_grad_(True) for x in (q, k, v, g, beta, read_weight)]
        q_, k_, v_, g_, beta_, read_weight_ = tensors
        initial_ = None
        if ctx.has_initial_state:
            initial_ = initial_saved.detach().requires_grad_(True)
        with torch.enable_grad():
            output, final = state_moe_recurrent_ref(
                q_, k_, v_, g_, beta_, write_idx, read_idx, read_weight_,
                scale=ctx.scale, initial_state=initial_, output_final_state=ctx.output_final_state,
                num_experts=ctx.num_experts,
            )
            grad_outputs = (do, dfinal) if ctx.output_final_state else (do,)
            grad_inputs = [q_, k_, v_, g_, beta_, read_weight_]
            if ctx.has_initial_state:
                grad_inputs.append(initial_)
            grads = torch.autograd.grad((output, final) if ctx.output_final_state else output, grad_inputs, grad_outputs, allow_unused=True)
        dq, dk, dv, dg, dbeta, dread = grads[:6]
        dinitial = grads[6] if ctx.has_initial_state else None
        return dq, dk, dv, dg, dbeta, None, None, dread, None, dinitial, None, None


def state_moe_recurrent(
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
):
    """Sparse State MoE recurrence with a Triton forward path."""
    if num_experts is None:
        num_experts = int(read_idx.max().item()) + 1
    _validate_inputs(q, k, v, g, beta, write_idx, read_idx, read_weight, initial_state, num_experts)
    if initial_state is not None and initial_state.shape[2] != num_experts:
        raise ValueError(f'initial_state has E={initial_state.shape[2]}, expected {num_experts}.')
    return _StateMoERecurrentFunction.apply(
        q, k, v, g, beta, write_idx, read_idx, read_weight, scale, initial_state, output_final_state, num_experts
    )

