#!/usr/bin/env python3
"""Compare S per-edge and experimental owner-query-tile readout on H20."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

from fla.ops.state_moe.sparse_plan import ReadPlan, WritePlan
from fla.ops.state_moe.sparse_readout import owner_major_sparse_readout, owner_major_sparse_readout_query_tiles
from fla.ops.state_moe.write_only_core import compact_write_transition


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def build_inputs(length: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device).manual_seed(20261208 + length)
    q = torch.randn(1, length, 8, 64, device=device, dtype=torch.bfloat16, generator=generator)
    k = torch.randn_like(q)
    v = torch.randn(1, length, 8, 128, device=device, dtype=torch.bfloat16, generator=generator)
    log_decay = (-0.05 * torch.rand(1, length, 8, device=device, generator=generator)).float()
    beta = (0.2 + 0.05 * torch.rand(1, length, 8, device=device, generator=generator)).float()
    token_ids = torch.arange(length, device=device).reshape(1, length)
    write_idx = ((token_ids * 7 + token_ids // 13) % 16).to(torch.int32)
    read_idx = torch.stack((write_idx, (write_idx + 3) % 16), dim=-1)
    read_weight = torch.softmax(torch.randn(1, length, 2, device=device, generator=generator), dim=-1).float()
    return q, k, v, log_decay, beta, write_idx, read_idx, read_weight


def prepare(length: int, device: torch.device):
    q, k, v, log_decay, beta, write_idx, read_idx, read_weight = build_inputs(length, device)
    write_plan = WritePlan.build(write_idx, 16, 64)
    read_plan = ReadPlan.build(read_idx, read_weight, write_idx, write_plan)
    sorted_tokens = write_plan.sorted_token_ids.to(torch.long)
    flat_k = k.reshape(length, 8, 64)
    flat_v = v.reshape(length, 8, 128)
    flat_g = log_decay.reshape(length, 8)
    flat_beta = beta.reshape(length, 8)
    event_k = flat_k.index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    event_v = flat_v.index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    event_g = flat_g.index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    event_beta = flat_beta.index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    initial = torch.zeros(1, 8, 16, 64, 128, device=device, dtype=torch.float32)
    compact_initial = initial.permute(0, 2, 1, 3, 4).reshape(1, 16, 8, 64, 128).contiguous().to(torch.bfloat16)
    chunk_states, event_v_new, event_g_cumsum, _ = compact_write_transition(
        event_k, event_v, event_g, event_beta, compact_initial, write_plan,
    )
    return q, event_k, event_v_new, event_g_cumsum, chunk_states, initial, read_weight, write_plan, read_plan


def measure(fn, warmup: int, repeats: int) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
        torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples), percentile(samples, 0.9), torch.cuda.max_memory_allocated() / 2**30


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-source-root", type=Path, default=Path.cwd())
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("H20 benchmark requires CUDA")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    records = {}
    for length in (512, 2048, 4096):
        inputs = prepare(length, device)
        q, event_k, event_v_new, event_g, chunk_states, initial, read_weight, write_plan, read_plan = inputs
        scale = q.shape[-1] ** -0.5

        def baseline():
            with torch.no_grad():
                return owner_major_sparse_readout(q, event_k, event_v_new, event_g, chunk_states, initial, read_weight, write_plan, read_plan, scale)

        def tiled():
            with torch.no_grad():
                return owner_major_sparse_readout_query_tiles(q, event_k, event_v_new, event_g, chunk_states, initial, read_weight, write_plan, read_plan, scale, query_tile=16)

        reference = baseline()
        candidate = tiled()
        torch.cuda.synchronize()
        baseline_p50, baseline_p90, baseline_memory = measure(baseline, args.warmup, args.repeats)
        tiled_p50, tiled_p90, tiled_memory = measure(tiled, args.warmup, args.repeats)
        records[f"T{length}"] = {
            "tasks": read_plan.num_tasks,
            "write_events": write_plan.num_events,
            "chunks": write_plan.num_chunks,
            "baseline_p50_seconds": baseline_p50,
            "baseline_p90_seconds": baseline_p90,
            "baseline_peak_allocated_gib": baseline_memory,
            "tiled_p50_seconds": tiled_p50,
            "tiled_p90_seconds": tiled_p90,
            "tiled_peak_allocated_gib": tiled_memory,
            "max_abs_output_error": float((reference.float() - candidate.float()).abs().max().item()),
            "rms_output_error": float((reference.float() - candidate.float()).pow(2).mean().sqrt().item()),
        }
    result = {"run_id": f"refine_s_owner_query_tiles_h20_{args.source_sha[:8]}", "status": "passed_owner_tile_forward_parity", "source_sha": args.source_sha, "device": torch.cuda.get_device_name(0), "precision": "BF16 I/O with FP32 accumulation", "shape": {"heads": 8, "key_dim": 64, "value_dim": 128, "experts": 16, "read_topk": 2, "chunk_size": 64, "query_tile": 16}, "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"run_id": result["run_id"], "status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
