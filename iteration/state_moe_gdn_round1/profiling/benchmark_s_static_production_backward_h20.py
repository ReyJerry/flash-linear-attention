#!/usr/bin/env python3
"""H20 finite-gradient gate for S static write-only production backward."""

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
import torch.nn.functional as F


REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from fla.ops.state_moe.static_chunk import static_state_moe_chunk, static_state_moe_write_only  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_value(root: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--runtime-source-root", type=Path, default=REPO)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("S production backward gate requires CUDA")
    torch.cuda.set_device(0)
    torch.manual_seed(3407)
    batch, heads, key_dim, value_dim, experts, topk, chunk_size = 1, 8, 64, 128, 16, 2, 64
    device = torch.device("cuda")
    dtype = torch.bfloat16
    q = F.normalize(torch.randn(batch, args.length, heads, key_dim, device=device, dtype=dtype), dim=-1).requires_grad_()
    k = F.normalize(torch.randn(batch, args.length, heads, key_dim, device=device, dtype=dtype), dim=-1).requires_grad_()
    v = torch.randn(batch, args.length, heads, value_dim, device=device, dtype=dtype, requires_grad=True)
    log_decay = (-0.05 * torch.rand(batch, args.length, heads, device=device)).float().requires_grad_()
    beta = (0.2 * torch.rand(batch, args.length, heads, device=device)).float().requires_grad_()
    write_idx = torch.randint(experts, (batch, args.length), device=device, dtype=torch.int32)
    read_idx = torch.randint(experts, (batch, args.length, topk), device=device, dtype=torch.int32)
    read_weight = torch.softmax(torch.randn(batch, args.length, topk, device=device), dim=-1).float().requires_grad_()
    inputs = (q, k, v, log_decay, beta, read_weight)

    def step() -> tuple[torch.Tensor, torch.Tensor]:
        for tensor in inputs:
            tensor.grad = None
        output, final_state = static_state_moe_write_only(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            read_idx,
            read_weight,
            num_experts=experts,
            output_final_state=True,
            chunk_size=chunk_size,
        )
        loss = output.float().square().mean() + 0.1 * final_state.float().square().mean()
        loss.backward()
        return output, final_state

    for _ in range(args.warmup):
        step()
        torch.cuda.synchronize()
    samples: list[float] = []
    torch.cuda.reset_peak_memory_stats()
    last_output = last_state = None
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        last_output, last_state = step()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)

    with torch.no_grad():
        reference_output, reference_state = static_state_moe_chunk(
            q.detach(),
            k.detach(),
            v.detach(),
            log_decay.detach(),
            beta.detach(),
            write_idx,
            read_idx,
            read_weight.detach(),
            num_experts=experts,
            output_final_state=True,
            chunk_size=chunk_size,
            checkpoint_chunks=False,
        )
    output_delta = (last_output.float() - reference_output.float()).abs()
    state_delta = (last_state.float() - reference_state.float()).abs()
    gradients_finite = all(tensor.grad is not None and torch.isfinite(tensor.grad.float()).all().item() for tensor in inputs)
    result = {
        "run_id": args.run_id,
        "status": "PASSED_S_PRODUCTION_BACKWARD_H20" if gradients_finite else "FAILED_NONFINITE_S_GRADIENT",
        "variant": "S static write-only production Triton WY/UT plus sparse-readout backward",
        "source_sha": args.source_sha,
        "device": torch.cuda.get_device_name(0),
        "precision": "BF16 normalized Q/K/V with FP32 decay/beta/state accumulation",
        "shape": {
            "batch": batch,
            "length": args.length,
            "heads": heads,
            "key_dim": key_dim,
            "value_dim": value_dim,
            "experts": experts,
            "read_topk": topk,
            "chunk_size": chunk_size,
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
        "gradients_finite": bool(gradients_finite),
        "reference_observation": {
            "output_max_abs": float(output_delta.max().item()),
            "output_rms": float(output_delta.square().mean().sqrt().item()),
            "final_state_max_abs": float(state_delta.max().item()),
            "final_state_rms": float(state_delta.square().mean().sqrt().item()),
        },
        "production_backward": True,
        "reference_backward_fallback": False,
        "source_file_sha256": {
            "fla/ops/state_moe/static_chunk.py": sha256_file(args.runtime_source_root / "fla/ops/state_moe/static_chunk.py"),
            "fla/ops/state_moe/sparse_readout.py": sha256_file(args.runtime_source_root / "fla/ops/state_moe/sparse_readout.py"),
            "iteration/state_moe_gdn_round1/profiling/benchmark_s_static_production_backward_h20.py": sha256_file(Path(__file__).resolve()),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"run_id": result["run_id"], "status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
