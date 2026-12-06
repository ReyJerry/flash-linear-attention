#!/usr/bin/env python3
"""Warmed BF16 H20 benchmark for the aligned D exact layer.

This measures the layer entry point, including shared projections, causal
ShortConvolution, exact routing, transition-first sparse readout, output
normalization, and output projection.  The timing excludes input creation and
the first CUDA compilation step from the reported warmed samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch


DEFAULT_SOURCE_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_SOURCE_ROOT = Path(os.environ.get("FLA_RUNTIME_SOURCE_ROOT", DEFAULT_SOURCE_ROOT))
if str(RUNTIME_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_SOURCE_ROOT))

from fla.layers.state_moe_exact import ExactProjectedStateRouting


def git_value(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def run_step(layer: torch.nn.Module, hidden_states: torch.Tensor) -> dict[str, Any]:
    layer.zero_grad(set_to_none=True)
    hidden_states.grad = None
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = layer(hidden_states, use_checkpoint=True)
    loss = output.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    gradients_finite = all(
        parameter.grad is None or torch.isfinite(parameter.grad.float()).all().item()
        for parameter in layer.parameters()
    ) and hidden_states.grad is not None and torch.isfinite(hidden_states.grad.float()).all().item()
    return {
        "seconds": elapsed,
        "tokens_per_second": hidden_states.shape[0] * hidden_states.shape[1] / elapsed,
        "loss": float(loss.detach().cpu()),
        "output_finite": bool(torch.isfinite(output.float()).all().item()),
        "gradients_finite": bool(gradients_finite),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--git-code-sha", default=None)
    parser.add_argument("--runtime-source-root", type=Path, default=RUNTIME_SOURCE_ROOT)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(0)
    torch.manual_seed(20261207)

    batch = 1
    hidden_size = 1024
    layer = ExactProjectedStateRouting(
        hidden_size=hidden_size,
        num_heads=8,
        head_dim=64,
        value_dim=128,
        num_experts=16,
        read_topk=2,
        index_dim=4,
        chunk_size=64,
        use_short_conv=True,
        use_output_gate=True,
        residual_scale=1.0,
        ablation_mode="aligned",
        use_triton_transition=True,
    ).to(device="cuda", dtype=torch.bfloat16)
    hidden_states = torch.randn(
        batch,
        args.length,
        hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )

    cold = run_step(layer, hidden_states)
    warmup = [run_step(layer, hidden_states) for _ in range(args.warmup)]
    samples = [run_step(layer, hidden_states) for _ in range(args.repeats)]
    seconds = [sample["seconds"] for sample in samples]
    result = {
        "run_id": args.run_id,
        "variant": "D aligned exact projected state routing layer",
        "status": "PASS_WARMED_LAYER_GATE" if all(sample["gradients_finite"] for sample in samples) else "FAIL_NONFINITE_GRADIENT",
        "git_code_sha": args.git_code_sha or git_value(args.runtime_source_root, "rev-parse", "HEAD"),
        "source_file_sha256": {
            "fla/layers/state_moe_exact.py": sha256_file(args.runtime_source_root / "fla/layers/state_moe_exact.py"),
            "fla/ops/state_moe/exact.py": sha256_file(args.runtime_source_root / "fla/ops/state_moe/exact.py"),
            "fla/ops/state_moe/sparse_readout.py": sha256_file(args.runtime_source_root / "fla/ops/state_moe/sparse_readout.py"),
        },
        "device": torch.cuda.get_device_name(0),
        "precision": "BF16 activations and I/O with FP32 gate/decay/state accumulation",
        "shape": {
            "batch": batch,
            "length": args.length,
            "hidden_size": hidden_size,
            "heads": 8,
            "head_dim": 64,
            "value_dim": 128,
            "experts": 16,
            "read_topk": 2,
            "index_dim": 4,
            "chunk_size": 64,
        },
        "formal_path": {
            "layer_entry": True,
            "use_triton_transition": True,
            "use_checkpoint": True,
            "reference_backward": False,
            "fp64": False,
        },
        "cold": cold,
        "warmup": warmup,
        "samples": samples,
        "p50_seconds": statistics.median(seconds),
        "p90_seconds": percentile(seconds, 0.9),
        "p50_tokens_per_second": batch * args.length / statistics.median(seconds),
        "all_finite": all(sample["gradients_finite"] for sample in samples),
        "peak_allocated_gib": max(sample["peak_allocated_gib"] for sample in samples),
        "peak_reserved_gib": max(sample["peak_reserved_gib"] for sample in samples),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
