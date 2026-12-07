#!/usr/bin/env python3
"""Debug and benchmark the S owner-major query-tile readout candidate."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from fla.ops.state_moe.sparse_plan import ReadPlan, WritePlan
from fla.ops.state_moe.sparse_readout import (
    _compact_view,
    _owner_readout_kernel,
    owner_major_sparse_readout,
    owner_major_sparse_readout_query_tiles,
)
from fla.ops.state_moe.write_only_core import compact_write_transition


def percentile(values: list[float], fraction: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def prepare(length: int, device: torch.device, normalized: bool):
    generator = torch.Generator(device=device).manual_seed(20261208 + length)
    q = torch.randn(1, length, 8, 64, device=device, dtype=torch.bfloat16, generator=generator)
    k = torch.randn_like(q)
    if normalized:
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
    v = torch.randn(1, length, 8, 128, device=device, dtype=torch.bfloat16, generator=generator)
    log_decay = (-0.05 * torch.rand(1, length, 8, device=device, generator=generator)).float()
    beta = (0.2 + 0.05 * torch.rand(1, length, 8, device=device, generator=generator)).float()
    token_ids = torch.arange(length, device=device).reshape(1, length)
    write_idx = ((token_ids * 7 + token_ids // 13) % 16).to(torch.int32)
    read_idx = torch.stack((write_idx, (write_idx + 3) % 16), dim=-1)
    read_weight = torch.softmax(torch.randn(1, length, 2, device=device, generator=generator), dim=-1).float()
    write_plan = WritePlan.build(write_idx, 16, 64)
    read_plan = ReadPlan.build(read_idx, read_weight, write_idx, write_plan)
    sorted_tokens = write_plan.sorted_token_ids.to(torch.long)
    event_k = k.reshape(length, 8, 64).index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    event_v = v.reshape(length, 8, 128).index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    event_g = log_decay.reshape(length, 8).index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    event_beta = beta.reshape(length, 8).index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    initial = torch.zeros(1, 8, 16, 64, 128, device=device, dtype=torch.float32)
    compact_initial = initial.permute(0, 2, 1, 3, 4).contiguous().to(torch.bfloat16)
    chunk_states, event_v_new, event_g_cumsum, _ = compact_write_transition(
        event_k, event_v, event_g, event_beta, compact_initial, write_plan,
    )
    return q, event_k, event_v_new, event_g_cumsum, chunk_states, initial, read_weight, write_plan, read_plan


def baseline_edges(q, event_k, event_v_new, event_g, chunk_states, initial, read_weight, write_plan, read_plan, scale):
    event_k = _compact_view(event_k, "event_k").contiguous()
    event_v_new = _compact_view(event_v_new, "event_v_new").contiguous()
    event_g = _compact_view(event_g, "event_g").contiguous().float()
    chunk_states = _compact_view(chunk_states, "chunk_states").contiguous()
    weights = read_weight.reshape(-1).index_select(0, read_plan.task_edge_ids.to(torch.long))
    edge = torch.empty(read_plan.num_tasks, q.shape[2], event_v_new.shape[-1], device=q.device, dtype=torch.float32)
    _owner_readout_kernel[(read_plan.num_tasks, q.shape[2], 2)](
        q, event_k, event_v_new, event_g, chunk_states, initial,
        read_plan.task_query_ids, read_plan.task_query_batch, read_plan.task_experts,
        read_plan.task_event_ids, read_plan.task_owner_chunk, read_plan.task_owner_local_rank,
        weights, edge,
        read_plan.length, write_plan.num_experts, q.shape[2], q.shape[3], event_v_new.shape[-1], scale,
        q.stride(0), q.stride(1), q.stride(2),
        event_k.stride(0), event_k.stride(1), event_v_new.stride(0), event_v_new.stride(1), event_g.stride(0),
        chunk_states.stride(0), chunk_states.stride(1), chunk_states.stride(2),
        initial.stride(0), initial.stride(1), initial.stride(2), initial.stride(3),
        edge.stride(0), edge.stride(1),
        N_TASKS=read_plan.num_tasks, CHUNK=write_plan.chunk_size, BK=q.shape[3], BV=64,
        num_warps=4, num_stages=2,
    )
    return edge


def measure(fn, warmup: int, repeats: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
        torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples), percentile(samples, 0.9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--normalized", action="store_true")
    parser.add_argument("--query-tile", type=int, default=16)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("H20 benchmark requires CUDA")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    q, event_k, event_v_new, event_g, chunk_states, initial, read_weight, write_plan, read_plan = prepare(args.length, device, args.normalized)
    scale = q.shape[-1] ** -0.5

    def baseline():
        return owner_major_sparse_readout(q, event_k, event_v_new, event_g, chunk_states, initial, read_weight, write_plan, read_plan, scale)

    def candidate():
        return owner_major_sparse_readout_query_tiles(
            q, event_k, event_v_new, event_g, chunk_states, initial,
            read_weight, write_plan, read_plan, scale, query_tile=args.query_tile,
            return_edge_output=True,
        )

    with torch.no_grad():
        reference = baseline()
        tiled, tiled_edges = candidate()
        baseline_edge = baseline_edges(q, event_k, event_v_new, event_g, chunk_states, initial, read_weight, write_plan, read_plan, scale)
        torch.cuda.synchronize()
        baseline_p50, baseline_p90 = measure(baseline, args.warmup, args.repeats)
        tiled_p50, tiled_p90 = measure(lambda: candidate()[0], args.warmup, args.repeats)

    edge_error = (baseline_edge - tiled_edges).abs().amax(dim=(1, 2))
    edge_rms = (baseline_edge - tiled_edges).square().mean(dim=(1, 2)).sqrt()
    reference_rms = reference.float().square().mean().sqrt()
    reference_edge_rms = baseline_edge.square().mean().sqrt()
    output_relative_rms = (reference.float() - tiled.float()).square().mean().sqrt() / reference_rms.clamp_min(1e-6)
    edge_relative_rms = (baseline_edge - tiled_edges).square().mean().sqrt() / reference_edge_rms.clamp_min(1e-6)
    output_relative_max = (reference.float() - tiled.float()).abs().div(reference.float().abs().clamp_min(1e-6)).max()
    top_values, top_indices = torch.topk(edge_error, k=min(8, edge_error.numel()))
    top_edge_mismatch = []
    for error, index in zip(top_values.tolist(), top_indices.tolist()):
        top_edge_mismatch.append({
            "task": index,
            "owner": int(read_plan.task_owner_chunk[index].item()),
            "query": int(read_plan.task_query_ids[index].item()),
            "event": int(read_plan.task_event_ids[index].item()),
            "local": int(read_plan.task_owner_local_rank[index].item()),
            "max_abs": float(error),
            "baseline_head0_v0_8": baseline_edge[index, 0, :8].tolist(),
            "tiled_head0_v0_8": tiled_edges[index, 0, :8].tolist(),
        })
    owner_error = []
    for owner in range(write_plan.num_chunks):
        start = int(read_plan.owner_offsets[owner + 1].item())
        end = int(read_plan.owner_offsets[owner + 2].item())
        if end > start:
            owner_error.append({
                "owner": owner,
                "start": start,
                "end": end,
                "max_abs": float(edge_error[start:end].max().item()),
                "rms": float(edge_rms[start:end].square().mean().sqrt().item()),
            })
    result = {
        "run_id": f"refine_s_owner_query_tiles_v2_h20_{args.source_sha[:8]}_t{args.length}",
        "source_sha": args.source_sha,
        "device": torch.cuda.get_device_name(0),
        "shape": {"length": args.length, "heads": 8, "key_dim": 64, "value_dim": 128, "experts": 16, "topk": 2, "chunk_size": 64, "query_tile": args.query_tile},
        "normalized_inputs": args.normalized,
        "tasks": read_plan.num_tasks,
        "write_events": write_plan.num_events,
        "chunks": write_plan.num_chunks,
        "baseline_p50_seconds": baseline_p50,
        "baseline_p90_seconds": baseline_p90,
        "tiled_p50_seconds": tiled_p50,
        "tiled_p90_seconds": tiled_p90,
        "max_abs_output_error": float((reference.float() - tiled.float()).abs().max().item()),
        "rms_output_error": float((reference.float() - tiled.float()).square().mean().sqrt().item()),
        "reference_rms": float(reference_rms.item()),
        "output_relative_rms": float(output_relative_rms.item()),
        "output_relative_max": float(output_relative_max.item()),
        "max_abs_edge_error": float(edge_error.max().item()),
        "rms_edge_error": float(edge_rms.square().mean().sqrt().item()),
        "edge_relative_rms": float(edge_relative_rms.item()),
        "finite": bool(torch.isfinite(tiled.float()).all().item() and torch.isfinite(tiled_edges).all().item()),
        "initial_tasks": int(read_plan.owner_offsets[1].item()),
        "top_edge_mismatch": top_edge_mismatch,
        "owner_error": owner_error,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
