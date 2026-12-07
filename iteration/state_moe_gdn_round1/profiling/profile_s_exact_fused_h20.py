#!/usr/bin/env python3
"""Profile one S exact owner-tile layer step on H20."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from fla.layers.state_moe_static import StateMoEStatic


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--query-tile", type=int, default=16)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("S profiler requires CUDA")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    torch.manual_seed(3407)
    layer = StateMoEStatic(
        hidden_size=1024,
        head_dim=64,
        num_heads=8,
        num_experts=16,
        read_topk=2,
        use_gate=True,
        use_short_conv=True,
        conv_size=4,
        chunk_size=64,
        write_gate_mode="softmax_top1",
        write_only_readout=True,
        write_only_query_tile=args.query_tile,
    ).to(device=device, dtype=torch.bfloat16).train()
    hidden_states = torch.randn(1, args.length, 1024, device=device, dtype=torch.bfloat16, requires_grad=True)

    for _ in range(1):
        output, _, _ = layer(hidden_states)
        output.float().square().mean().backward()
        layer.zero_grad(set_to_none=True)
        hidden_states.grad = None
        torch.cuda.synchronize()

    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=True,
        with_stack=False,
    ) as profiler:
        output, _, _ = layer(hidden_states)
        output.float().square().mean().backward()
    torch.cuda.synchronize()
    events = []
    for event in profiler.key_averages():
        events.append({
            "name": event.key,
            "calls": event.count,
            "self_cuda_us": float(event.self_device_time_total),
            "cuda_us": float(event.device_time_total),
            "self_cpu_us": float(event.self_cpu_time_total),
            "cpu_us": float(event.cpu_time_total),
            "self_cuda_memory_bytes": int(event.self_device_memory_usage),
        })
    events.sort(key=lambda item: item["self_cuda_us"], reverse=True)
    result = {
        "run_id": f"profile_s_exact_fused_h20_{args.source_sha[:8]}_t{args.length}",
        "status": "passed_profile",
        "source_sha": args.source_sha,
        "device": torch.cuda.get_device_name(0),
        "shape": {"length": args.length, "hidden_size": 1024, "heads": 8, "key_dim": 64, "value_dim": 128, "experts": 16, "chunk_size": 64, "query_tile": args.query_tile},
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "events": events[:60],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"run_id": result["run_id"], "status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
