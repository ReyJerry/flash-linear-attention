# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""GPU-native plans for compact State MoE write streams and sparse reads.

The plan objects contain only route metadata.  They deliberately do not own
Q/K/V activations or recurrent states, which lets the same layout be reused by
the sparse readout forward and its fixed-route VJP.  All tensors are created on
the input device and use int32 indices after an explicit capacity check.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


_INT32_MAX = 2**31 - 1


def _as_i32(value: torch.Tensor, name: str) -> torch.Tensor:
    if value.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name} must use int32 or int64, got {value.dtype}")
    return value.to(dtype=torch.int32)


@dataclass(frozen=True)
class SequencePlan:
    """Dense batch geometry with optional per-row document tails.

    ``valid_tokens`` is a device tensor so tail masking never requires a host
    read.  Each dense row is a document.  This covers the packed-reset contract
    used by State MoE layers while keeping the [B, T, H, D] public layout.
    """

    batch: int
    length: int
    token_doc: torch.Tensor
    token_time: torch.Tensor
    token_valid: torch.Tensor
    valid_tokens: torch.Tensor

    @classmethod
    def dense(
        cls,
        batch: int,
        length: int,
        device: torch.device,
        valid_tokens: torch.Tensor | None = None,
    ) -> "SequencePlan":
        if batch < 1 or length < 1:
            raise ValueError("SequencePlan requires positive batch and length")
        if valid_tokens is None:
            valid_tokens = torch.full((batch,), length, device=device, dtype=torch.int32)
        else:
            valid_tokens = _as_i32(valid_tokens.reshape(-1), "valid_tokens")
            if valid_tokens.numel() != batch:
                raise ValueError("valid_tokens must have shape [B] and non-negative entries")
            valid_tokens = valid_tokens.to(device=device)
        times = torch.arange(length, device=device, dtype=torch.int32)
        docs = torch.arange(batch, device=device, dtype=torch.int32)
        token_doc = docs[:, None].expand(batch, length).contiguous()
        token_time = times[None, :].expand(batch, length).contiguous()
        token_valid = token_time < valid_tokens[:, None]
        return cls(batch, length, token_doc, token_time, token_valid, valid_tokens)

    @property
    def tokens(self) -> int:
        return self.batch * self.length

    @property
    def device(self) -> torch.device:
        return self.token_doc.device


@dataclass(frozen=True)
class WorkspacePlan:
    """Static upper bounds used by the owner-major readout kernels."""

    chunk_size: int
    max_write_events: int
    max_read_edges: int
    max_chunks: int
    metadata_bytes: int


@dataclass(frozen=True)
class WritePlan:
    """Stable compact write stream and compact-chunk ownership metadata."""

    sequence: SequencePlan
    num_experts: int
    chunk_size: int
    sorted_token_ids: torch.Tensor
    event_stream: torch.Tensor
    event_time: torch.Tensor
    event_rank: torch.Tensor
    event_chunk: torch.Tensor
    event_local_rank: torch.Tensor
    stream_offsets: torch.Tensor
    stream_counts: torch.Tensor
    chunk_offsets: torch.Tensor
    chunk_lengths: torch.Tensor
    chunk_stream: torch.Tensor
    chunk_rank_start: torch.Tensor
    chunk_counts: torch.Tensor
    chunk_prefix: torch.Tensor
    workspace: WorkspacePlan

    @property
    def num_streams(self) -> int:
        return self.sequence.batch * self.num_experts

    @property
    def num_events(self) -> int:
        return self.sorted_token_ids.numel()

    @property
    def num_chunks(self) -> int:
        return self.chunk_lengths.numel()

    @classmethod
    def build(
        cls,
        write_idx: torch.Tensor,
        num_experts: int,
        chunk_size: int = 64,
        sequence: SequencePlan | None = None,
    ) -> "WritePlan":
        if write_idx.ndim != 2:
            raise ValueError("write_idx must have shape [B, T]")
        if num_experts < 1 or chunk_size < 1:
            raise ValueError("num_experts and chunk_size must be positive")
        batch, length = write_idx.shape
        if sequence is None:
            sequence = SequencePlan.dense(batch, length, write_idx.device)
        if (sequence.batch, sequence.length, sequence.device) != (batch, length, write_idx.device):
            raise ValueError("SequencePlan does not match write_idx")
        write_idx = _as_i32(write_idx, "write_idx")

        token_ids = torch.arange(batch * length, device=write_idx.device, dtype=torch.int32)
        docs = sequence.token_doc.reshape(-1)
        times = sequence.token_time.reshape(-1)
        valid = sequence.token_valid.reshape(-1)
        stream = docs.to(torch.int64) * num_experts + write_idx.reshape(-1).to(torch.int64)
        key = stream * length + times.to(torch.int64)
        sentinel = torch.full_like(key, torch.iinfo(torch.int64).max)
        key = torch.where(valid, key, sentinel)
        permutation = torch.argsort(key, stable=True)
        sorted_key = key.index_select(0, permutation)
        sorted_valid = sorted_key != torch.iinfo(torch.int64).max
        sorted_token_ids = token_ids.index_select(0, permutation)[sorted_valid]
        event_stream = stream.index_select(0, permutation)[sorted_valid].to(torch.int32)
        event_time = times.index_select(0, permutation)[sorted_valid]

        streams = batch * num_experts
        stream_counts = torch.bincount(event_stream.to(torch.int64), minlength=streams).to(torch.int32)
        stream_offsets = torch.cat((stream_counts.new_zeros(1), torch.cumsum(stream_counts, dim=0, dtype=torch.int32)))
        event_rank = torch.arange(sorted_token_ids.numel(), device=write_idx.device, dtype=torch.int32)
        event_rank = event_rank - stream_offsets.index_select(0, event_stream.to(torch.long))

        chunk_counts = torch.div(stream_counts + (chunk_size - 1), chunk_size, rounding_mode="floor")
        chunk_prefix = torch.cat((chunk_counts.new_zeros(1), torch.cumsum(chunk_counts, dim=0, dtype=torch.int32)))
        max_chunks_per_stream = (length + chunk_size - 1) // chunk_size
        ordinal = torch.arange(max_chunks_per_stream, device=write_idx.device, dtype=torch.int32)
        stream_grid = torch.arange(streams, device=write_idx.device, dtype=torch.int32)[:, None]
        chunk_valid = ordinal[None, :] < chunk_counts[:, None]
        stream_starts = stream_offsets[:-1]
        starts = stream_starts[:, None] + ordinal[None, :] * chunk_size
        ends = torch.minimum(starts + chunk_size, stream_starts[:, None] + stream_counts[:, None])
        chunk_stream = stream_grid.expand_as(starts)[chunk_valid]
        chunk_rank_start = (ordinal[None, :].expand(streams, -1) * chunk_size)[chunk_valid]
        chunk_offsets_start = starts[chunk_valid]
        chunk_lengths = (ends - starts)[chunk_valid]
        chunk_offsets = torch.cat((chunk_offsets_start, chunk_offsets_start[-1:] + chunk_lengths[-1:])) if chunk_lengths.numel() else stream_offsets.new_zeros(1)

        stream_chunk_base = chunk_prefix[:-1].index_select(0, event_stream.to(torch.long))
        event_chunk = stream_chunk_base + torch.div(event_rank, chunk_size, rounding_mode="floor")
        event_local_rank = torch.remainder(event_rank, chunk_size)
        max_write = batch * length
        max_read = batch * length
        max_total_chunks = streams * max_chunks_per_stream
        workspace = WorkspacePlan(
            chunk_size=chunk_size,
            max_write_events=max_write,
            max_read_edges=max_read,
            max_chunks=max_total_chunks,
            metadata_bytes=(streams + 1) * 4 * 2 + max_write * 5 * 4 + max_total_chunks * 6 * 4,
        )
        return cls(
            sequence=sequence,
            num_experts=num_experts,
            chunk_size=chunk_size,
            sorted_token_ids=sorted_token_ids.contiguous(),
            event_stream=event_stream.contiguous(),
            event_time=event_time.contiguous(),
            event_rank=event_rank.contiguous(),
            event_chunk=event_chunk.to(torch.int32).contiguous(),
            event_local_rank=event_local_rank.contiguous(),
            stream_offsets=stream_offsets.contiguous(),
            stream_counts=stream_counts.contiguous(),
            chunk_offsets=chunk_offsets.to(torch.int32).contiguous(),
            chunk_lengths=chunk_lengths.to(torch.int32).contiguous(),
            chunk_stream=chunk_stream.contiguous(),
            chunk_rank_start=chunk_rank_start.contiguous(),
            chunk_counts=chunk_counts.contiguous(),
            chunk_prefix=chunk_prefix.contiguous(),
            workspace=workspace,
        )


@dataclass(frozen=True)
class ReadPlan:
    """Fixed-route read edges sorted by compact chunk owner."""

    query_ids: torch.Tensor
    query_batch: torch.Tensor
    query_time: torch.Tensor
    read_slots: torch.Tensor
    experts: torch.Tensor
    edge_ids: torch.Tensor
    latest_rank: torch.Tensor
    event_ids: torch.Tensor
    owner_chunk: torch.Tensor
    owner_local_rank: torch.Tensor
    task_query_ids: torch.Tensor
    task_query_batch: torch.Tensor
    task_query_time: torch.Tensor
    task_slots: torch.Tensor
    task_experts: torch.Tensor
    task_edge_ids: torch.Tensor
    task_latest_rank: torch.Tensor
    task_event_ids: torch.Tensor
    task_owner_chunk: torch.Tensor
    task_owner_local_rank: torch.Tensor
    owner_offsets: torch.Tensor
    edge_inverse: torch.Tensor
    read_weight: torch.Tensor
    batch: int
    length: int
    topk: int
    num_experts: int

    @property
    def num_edges(self) -> int:
        return self.edge_ids.numel()

    @property
    def num_tasks(self) -> int:
        return self.task_edge_ids.numel()

    @classmethod
    def build(
        cls,
        read_idx: torch.Tensor,
        read_weight: torch.Tensor,
        write_idx: torch.Tensor,
        write_plan: WritePlan,
    ) -> "ReadPlan":
        if read_idx.ndim != 3 or read_weight.shape != read_idx.shape:
            raise ValueError("read_idx and read_weight must have shape [B, T, Kr]")
        batch, length, topk = read_idx.shape
        if (batch, length) != write_idx.shape:
            raise ValueError("read_idx and write_idx must share [B, T]")
        read_idx = _as_i32(read_idx, "read_idx")
        sequence = write_plan.sequence
        valid_flat = sequence.token_valid.reshape(-1)
        valid_query_ids = torch.arange(batch * length, device=read_idx.device, dtype=torch.int32)[valid_flat]
        edge_ids_all = valid_query_ids[:, None] * topk + torch.arange(topk, device=read_idx.device, dtype=torch.int32)[None, :]
        edge_ids = edge_ids_all.reshape(-1)
        query_ids = valid_query_ids[:, None].expand(-1, topk).reshape(-1)
        read_slots = torch.arange(topk, device=read_idx.device, dtype=torch.int32)[None, :].expand(valid_query_ids.numel(), -1).reshape(-1)
        experts = read_idx.reshape(-1).index_select(0, edge_ids.to(torch.long)).contiguous()
        weights = read_weight.reshape(-1).index_select(0, edge_ids.to(torch.long)).contiguous()
        query_batch = torch.div(query_ids, length, rounding_mode="floor")
        query_time = torch.remainder(query_ids, length)
        safe_write_idx = write_idx.clamp(0, write_plan.num_experts - 1)
        write_one_hot = F.one_hot(safe_write_idx.to(torch.long), num_classes=write_plan.num_experts).to(torch.int32)
        write_one_hot = write_one_hot * sequence.token_valid[..., None].to(torch.int32)
        rank_table = torch.cumsum(write_one_hot, dim=1, dtype=torch.int32) - 1
        latest_rank = rank_table[query_batch.to(torch.long), query_time.to(torch.long), experts.to(torch.long)]
        stream_ids = query_batch.to(torch.int64) * write_plan.num_experts + experts.to(torch.int64)
        safe_rank = latest_rank.clamp_min(0)
        event_ids = write_plan.stream_offsets.index_select(0, stream_ids.to(torch.long)) + safe_rank
        has_event = latest_rank >= 0
        event_ids = torch.where(has_event, event_ids, torch.full_like(event_ids, -1)).to(torch.int32)
        safe_event = event_ids.clamp_min(0).to(torch.long)
        owner_chunk = torch.where(has_event, write_plan.event_chunk.index_select(0, safe_event), torch.full_like(event_ids, -1))
        owner_local = torch.where(has_event, write_plan.event_local_rank.index_select(0, safe_event), torch.full_like(event_ids, -1))

        # Keep the no-history sentinel bucket first.  ``owner_offsets[1]`` is
        # the start of compact chunk 0, so task order and bucket metadata must
        # use the same sentinel-first convention.
        owner_key = torch.where(owner_chunk >= 0, owner_chunk.to(torch.int64) + 1, torch.zeros_like(owner_chunk, dtype=torch.int64))
        stable_key = owner_key * max(1, edge_ids.numel()) + torch.arange(edge_ids.numel(), device=read_idx.device, dtype=torch.int64)
        order = torch.argsort(stable_key, stable=True)
        task_query_ids = query_ids.index_select(0, order)
        task_query_batch = query_batch.index_select(0, order)
        task_query_time = query_time.index_select(0, order)
        task_slots = read_slots.index_select(0, order)
        task_experts = experts.index_select(0, order)
        task_edge_ids = edge_ids.index_select(0, order)
        task_latest_rank = latest_rank.index_select(0, order)
        task_event_ids = event_ids.index_select(0, order)
        task_owner_chunk = owner_chunk.index_select(0, order)
        task_owner_local = owner_local.index_select(0, order)
        bucket = torch.where(task_owner_chunk >= 0, task_owner_chunk + 1, torch.zeros_like(task_owner_chunk))
        bucket_count = torch.bincount(bucket.to(torch.int64), minlength=write_plan.num_chunks + 1).to(torch.int32)
        owner_offsets = torch.cat((bucket_count.new_zeros(1), torch.cumsum(bucket_count, dim=0, dtype=torch.int32)))
        edge_inverse = torch.full((batch * length * topk,), -1, device=read_idx.device, dtype=torch.int32)
        edge_inverse.scatter_(0, task_edge_ids.to(torch.long), torch.arange(task_edge_ids.numel(), device=read_idx.device, dtype=torch.int32))
        return cls(
            query_ids=query_ids.contiguous(), query_batch=query_batch.contiguous(), query_time=query_time.contiguous(),
            read_slots=read_slots.contiguous(), experts=experts.contiguous(), edge_ids=edge_ids.contiguous(),
            latest_rank=latest_rank.contiguous(), event_ids=event_ids.contiguous(), owner_chunk=owner_chunk.contiguous(),
            owner_local_rank=owner_local.contiguous(), task_query_ids=task_query_ids.contiguous(),
            task_query_batch=task_query_batch.contiguous(), task_query_time=task_query_time.contiguous(),
            task_slots=task_slots.contiguous(), task_experts=task_experts.contiguous(), task_edge_ids=task_edge_ids.contiguous(),
            task_latest_rank=task_latest_rank.contiguous(), task_event_ids=task_event_ids.contiguous(),
            task_owner_chunk=task_owner_chunk.contiguous(), task_owner_local_rank=task_owner_local.contiguous(),
            owner_offsets=owner_offsets.contiguous(), edge_inverse=edge_inverse.view(batch, length, topk).contiguous(),
            read_weight=read_weight.contiguous(),
            batch=batch, length=length, topk=topk, num_experts=write_plan.num_experts,
        )


__all__ = ["SequencePlan", "WritePlan", "ReadPlan", "WorkspacePlan"]
