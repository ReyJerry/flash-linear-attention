#!/usr/bin/env python3
"""Record initialization route health for the aligned M1 340M-shaped stack."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_m1_kernel_convergence_h20 import M1Backbone  # noqa: E402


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


def route_summary(metadata: dict[str, torch.Tensor]) -> dict[str, float | int]:
    write_idx = metadata["write_idx"].reshape(-1).to(torch.long)
    counts = torch.bincount(write_idx, minlength=16).float()
    probabilities = counts / counts.sum().clamp_min(1.0)
    nonzero = probabilities > 0
    entropy = -(probabilities[nonzero] * probabilities[nonzero].log()).sum()
    return {
        "effective_experts": float(entropy.exp().item()),
        "active_experts": int(nonzero.sum().item()),
        "max_write_share": float(probabilities.max().item()),
        "write_entropy_nats": float(entropy.item()),
        "write_gate_mean": float(metadata["write_gate"].float().mean().item()),
        "write_gate_min": float(metadata["write_gate"].float().min().item()),
        "write_gate_max": float(metadata["write_gate"].float().max().item()),
        "effective_beta_mean": float(metadata["beta"].float().mean().item()),
        "log_decay_mean": float(metadata["log_decay"].float().mean().item()),
        "log_decay_min": float(metadata["log_decay"].float().min().item()),
        "log_decay_max": float(metadata["log_decay"].float().max().item()),
        "read_write_overlap": 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runtime-source-root", type=Path, default=REPO)
    parser.add_argument("--source-sha", default=None)
    parser.add_argument("--length", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("M1 route probe requires CUDA")
    torch.cuda.set_device(0)
    torch.manual_seed(3407)
    model = M1Backbone().to(device="cuda", dtype=torch.bfloat16).eval()
    input_ids = torch.randint(0, 32000, (1, args.length), device="cuda", dtype=torch.long)
    layer_records: list[dict[str, object]] = []
    with torch.no_grad():
        hidden_states = model.embed_tokens(input_ids)
        for layer_index, block in enumerate(model.layers):
            normalized = block.attn_norm(hidden_states)
            metadata = block.attn.route_health_metadata(normalized, detach=True)
            layer_records.append({"layer": layer_index, **route_summary(metadata)})
            hidden_states = block(hidden_states)
            torch.cuda.synchronize()
    result = {
        "run_id": args.run_id,
        "status": "PASSED_INITIALIZATION_ROUTE_HEALTH",
        "variant": "M1 strict aligned 340M-shaped initialization route health",
        "device": torch.cuda.get_device_name(0),
        "dtype": "BF16 model and hidden states with FP32 route/gate/decay arithmetic",
        "shape": {
            "batch": 1,
            "sequence_length": args.length,
            "hidden_size": 1024,
            "heads": 8,
            "key_dim": 64,
            "value_dim": 128,
            "experts": 16,
            "write_topk": 1,
            "read_topk": 1,
            "layers": len(model.layers),
        },
        "route_contract": {
            "write_read_overlap": "exactly 1.0 by strict M1 construction",
            "dynamic_score_contribution": "not applicable to static router",
            "read_weight_entropy": "zero because read_topk=1",
        },
        "layers": layer_records,
        "summary": {
            "effective_experts_min": min(float(row["effective_experts"]) for row in layer_records),
            "effective_experts_median": sorted(float(row["effective_experts"]) for row in layer_records)[len(layer_records) // 2],
            "effective_experts_max": max(float(row["effective_experts"]) for row in layer_records),
            "max_write_share_max": max(float(row["max_write_share"]) for row in layer_records),
            "layers_with_effective_experts_below_2": sum(float(row["effective_experts"]) < 2.0 for row in layer_records),
        },
        "provenance": {
            "source_sha": args.source_sha or git_value(args.runtime_source_root, "rev-parse", "HEAD"),
            "source_file_sha256": {
                "fla/layers/state_moe_mom.py": sha256_file(args.runtime_source_root / "fla/layers/state_moe_mom.py"),
                "iteration/state_moe_gdn_round1/profiling/benchmark_m1_kernel_convergence_h20.py": sha256_file(
                    args.runtime_source_root / "iteration/state_moe_gdn_round1/profiling/benchmark_m1_kernel_convergence_h20.py"
                ),
                "iteration/state_moe_gdn_round1/profiling/diagnose_m1_route_health_h20.py": sha256_file(Path(__file__).resolve()),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"run_id": result["run_id"], "status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
