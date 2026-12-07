# Copyright (c) 2026, State MoE GDN Round 1 contributors

"""Strict M1 Write-1=Read-1 varlen fastpath."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.state_moe.mom import _validate_inputs


if triton is not None:

    @triton.jit
    def _m1_write_keys_kernel(
        sort_keys,
        write_idx,
        total_tokens,
        sequence_length,
        num_experts,
        BLOCK_SIZE: tl.constexpr,
    ):
        token_id = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = token_id < total_tokens
        batch_id = token_id // sequence_length
        local_token = token_id - batch_id * sequence_length
        expert = tl.load(write_idx + token_id, mask=valid, other=0).to(tl.int64)
        stream = batch_id * num_experts + expert
        tl.store(sort_keys + token_id, stream * sequence_length + local_token, mask=valid)


def build_m1_write_plan(write_idx: torch.Tensor, num_experts: int) -> dict[str, torch.Tensor | int]:
    """Build stable expert-major metadata with exactly one row per token."""
    if write_idx.ndim != 2 or write_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError("write_idx must have shape [B, T] and an integer dtype.")
    batch, length = write_idx.shape
    device = write_idx.device
    total_tokens = batch * length
    if write_idx.is_cuda and triton is not None:
        sort_keys = torch.empty(total_tokens, device=device, dtype=torch.int64)
        _m1_write_keys_kernel[(triton.cdiv(total_tokens, 256),)](
            sort_keys,
            write_idx.reshape(-1),
            total_tokens,
            length,
            num_experts,
            BLOCK_SIZE=256,
        )
        metadata_backend = "triton_write_key_kernel"
    else:
        token_ids = torch.arange(total_tokens, device=device, dtype=torch.long)
        batch_ids = token_ids // length
        stream_ids = batch_ids * num_experts + write_idx.reshape(-1).long()
        local_tokens = token_ids.remainder(length)
        sort_keys = stream_ids * length + local_tokens
        metadata_backend = "torch_stable_sort"
    sorted_keys, sorted_token_ids = torch.sort(sort_keys, stable=True)
    sorted_stream_ids = sorted_keys.div(length, rounding_mode="floor")
    # The sorted stream IDs already contain one entry for every token.  Counting
    # them avoids rebuilding the same batch/expert stream IDs in the CUDA path,
    # where the Triton key kernel has already materialized the exact same route.
    stream_counts = torch.bincount(sorted_stream_ids, minlength=batch * num_experts).to(torch.int32)
    cu_seqlens = torch.cat((stream_counts.new_zeros(1), stream_counts.cumsum(0, dtype=torch.int32)))
    inverse = torch.empty(total_tokens, device=device, dtype=torch.int32)
    inverse.scatter_(0, sorted_token_ids, torch.arange(total_tokens, device=device, dtype=torch.int32))
    return {
        "sorted_token_ids": sorted_token_ids,
        "inverse": inverse,
        "sorted_stream_ids": sorted_stream_ids.to(torch.int32),
        "stream_counts": stream_counts,
        "cu_seqlens": cu_seqlens,
        "write_rows": total_tokens,
        "nonempty_streams": int((stream_counts > 0).sum().item()),
        "metadata_backend": metadata_backend,
    }


def chunk_state_moe_m1(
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
    return_metadata: bool = False,
):
    """Run strict M1 through one official GDN varlen forward/backward."""
    if num_experts is None:
        num_experts = int(write_idx.max().item()) + 1
    if read_idx.shape != (*write_idx.shape, 1):
        raise ValueError("M1 requires read_idx with shape [B, T, 1].")
    if not torch.equal(read_idx[..., 0], write_idx):
        raise ValueError("M1 requires read_idx[..., 0] == write_idx for every token.")
    if read_weight.shape != read_idx.shape:
        raise ValueError("M1 read_weight must have shape [B, T, 1].")
    _validate_inputs(q, k, v, g, beta, write_idx, read_idx, read_weight, initial_state, num_experts)
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    plan = build_m1_write_plan(write_idx, num_experts)
    sorted_token_ids = plan["sorted_token_ids"]
    inverse = plan["inverse"]
    cu_seqlens = plan["cu_seqlens"]

    q_flat = q.reshape(batch * length, heads, key_dim)
    k_flat = k.reshape(batch * length, heads, key_dim)
    v_flat = v.reshape(batch * length, heads, value_dim)
    g_flat = g.reshape(batch * length, heads)
    beta_flat = beta.reshape(batch * length, heads)
    event_q = q_flat.index_select(0, sorted_token_ids).unsqueeze(0).contiguous()
    event_k = k_flat.index_select(0, sorted_token_ids).unsqueeze(0).contiguous()
    event_v = v_flat.index_select(0, sorted_token_ids).unsqueeze(0).contiguous()
    event_g = g_flat.index_select(0, sorted_token_ids).unsqueeze(0).contiguous()
    event_beta = beta_flat.index_select(0, sorted_token_ids).unsqueeze(0).contiguous()

    compact_initial = None
    if initial_state is not None:
        compact_initial = initial_state.permute(0, 2, 1, 3, 4).reshape(
            batch * num_experts, heads, key_dim, value_dim,
        ).contiguous()

    compact_output, compact_final = chunk_gated_delta_rule(
        q=event_q,
        k=event_k,
        v=event_v,
        g=event_g,
        beta=event_beta,
        scale=scale,
        initial_state=compact_initial,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
        state_v_first=False,
        cu_seqlens=cu_seqlens,
        use_graph=False,
        chunk_size=chunk_size,
    )
    read_values = compact_output.squeeze(0).index_select(0, inverse.long())
    output = read_values.reshape(batch, length, heads, value_dim)
    output = (output.float() * read_weight.float().unsqueeze(-1)).to(v.dtype)

    final_state = None
    if output_final_state:
        final_state = compact_final.reshape(batch, num_experts, heads, key_dim, value_dim)
        final_state = final_state.permute(0, 2, 1, 3, 4).contiguous()
    if not return_metadata:
        return output, final_state
    metadata = {
        **plan,
        "read_edges": batch * length,
        "candidate_rows": batch * length,
        "event_rows": batch * length,
        "metadata_bytes": sum(
            value.numel() * value.element_size()
            for value in plan.values()
            if isinstance(value, torch.Tensor)
        ),
    }
    return output, final_state, metadata


__all__ = ["build_m1_write_plan", "chunk_state_moe_m1"]
