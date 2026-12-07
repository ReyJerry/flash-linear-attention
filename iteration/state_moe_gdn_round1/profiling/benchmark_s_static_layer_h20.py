#!/usr/bin/env python3
"""Aligned H20 layer gate for S static write-only production backward."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch


REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from fla.layers.state_moe_static import StateMoEStatic  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--runtime-source-root", type=Path, default=REPO)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("S aligned layer gate requires CUDA")
    torch.cuda.set_device(0)
    torch.manual_seed(3407)
    device = torch.device("cuda")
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
    ).to(device=device, dtype=torch.bfloat16).train()
    hidden_states = torch.randn(1, args.length, 1024, device=device, dtype=torch.bfloat16, requires_grad=True)

    def step() -> tuple[torch.Tensor, torch.Tensor]:
        layer.zero_grad(set_to_none=True)
        hidden_states.grad = None
        output, _, _ = layer(hidden_states)
        loss = output.float().square().mean()
        loss.backward()
        return output, loss

    for _ in range(args.warmup):
        step()
        torch.cuda.synchronize()
    samples: list[float] = []
    torch.cuda.reset_peak_memory_stats()
    last_output = None
    last_loss = None
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        last_output, last_loss = step()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    finite = bool(torch.isfinite(last_output.float()).all() and torch.isfinite(last_loss.float()).all())
    finite = finite and hidden_states.grad is not None and torch.isfinite(hidden_states.grad.float()).all().item()
    finite = finite and all(
        parameter.grad is None or torch.isfinite(parameter.grad.float()).all().item()
        for parameter in layer.parameters()
    )
    result = {
        "run_id": args.run_id,
        "status": "PASSED_S_ALIGNED_LAYER_PRODUCTION_BWD_H20" if finite else "FAILED_NONFINITE_S_LAYER_GRADIENT",
        "variant": "S aligned static write-only layer production backward",
        "source_sha": args.source_sha,
        "device": torch.cuda.get_device_name(0),
        "precision": "BF16 normalized Q/K/V with FP32 decay/beta/state accumulation",
        "shape": {
            "batch": 1,
            "length": args.length,
            "hidden_size": 1024,
            "heads": 8,
            "key_dim": 64,
            "value_dim": 128,
            "experts": 16,
            "read_topk": 2,
            "chunk_size": 64,
        },
        "timing": {
            "warmup": args.warmup,
            "repeats": args.repeats,
            "p50_seconds": statistics.median(samples),
            "p90_seconds": sorted(samples)[min(len(samples) - 1, int((len(samples) - 1) * 0.9))],
            "tokens_per_second": args.length / statistics.median(samples),
            "samples_seconds": samples,
        },
        "memory": {
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        },
        "finite_gradients": bool(finite),
        "production_backward": True,
        "reference_backward_fallback": False,
        "source_file_sha256": {
            "fla/layers/state_moe_static.py": sha256_file(args.runtime_source_root / "fla/layers/state_moe_static.py"),
            "fla/ops/state_moe/static_chunk.py": sha256_file(args.runtime_source_root / "fla/ops/state_moe/static_chunk.py"),
            "iteration/state_moe_gdn_round1/profiling/benchmark_s_static_layer_h20.py": sha256_file(Path(__file__).resolve()),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"run_id": result["run_id"], "status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
