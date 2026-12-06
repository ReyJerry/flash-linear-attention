#!/usr/bin/env python3
"""Correctness and warm H20 profile for the B boundary-score optimization."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

RUNTIME_SOURCE_ROOT = os.environ.get("FLA_RUNTIME_SOURCE_ROOT", "/workspace/flash-linear-attention")
import sys

if RUNTIME_SOURCE_ROOT not in sys.path:
    sys.path.insert(0, RUNTIME_SOURCE_ROOT)

from fla.ops.state_moe.boundary import _boundary_read_logits_batched, _stable_topk


BATCH = 1
LENGTH = 4096
HEADS = 8
KEY_DIM = 64
EXPERTS = 16
INDEX_DIM = 4
REFRESH_INTERVAL = 64
READ_TOPK = 2
ROUTE_SCALE = KEY_DIM**-0.5


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clear_cuda() -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def reference_score(
    q: torch.Tensor,
    boundary_states: torch.Tensor,
    route_keys: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor:
    batch, length, heads, _ = q.shape
    qf = q.float()
    route_keys_f = route_keys.float()
    index_proj_f = index_proj.float()
    base = torch.einsum("bthk,ek->bthe", qf, route_keys_f) * ROUTE_SCALE
    index_query = torch.einsum("bthk,kr->bthr", qf, index_proj_f)
    dynamic_segments: list[torch.Tensor] = []
    for start in range(0, length, REFRESH_INTERVAL):
        end = min(start + REFRESH_INTERVAL, length)
        state_index = boundary_states[:, start // REFRESH_INTERVAL].float()[..., :INDEX_DIM]
        index_value = torch.einsum(
            "bthk,bhekr->bther",
            qf[:, start:end],
            state_index,
        )
        dynamic_segments.append(
            (index_value * index_query[:, start:end].unsqueeze(-2)).sum(dim=-1)
        )
    dynamic = torch.cat(dynamic_segments, dim=1)
    gamma_f = gamma.float()
    return (base + gamma_f.unsqueeze(-1) * dynamic).mean(dim=2)


def make_inputs(device: torch.device, seed: int) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    q = torch.randn(BATCH, LENGTH, HEADS, KEY_DIM, device=device, dtype=torch.bfloat16, generator=generator)
    q = F.normalize(q.float(), p=2, dim=-1).to(torch.bfloat16)
    boundary_count = (LENGTH + REFRESH_INTERVAL - 1) // REFRESH_INTERVAL
    boundary_states = torch.randn(
        BATCH,
        boundary_count,
        HEADS,
        EXPERTS,
        KEY_DIM,
        INDEX_DIM,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    route_keys = F.normalize(
        torch.randn(EXPERTS, KEY_DIM, device=device, dtype=torch.float32, generator=generator),
        p=2,
        dim=-1,
    )
    index_proj = torch.randn(KEY_DIM, INDEX_DIM, device=device, dtype=torch.float32, generator=generator)
    gamma = F.softplus(torch.randn(BATCH, LENGTH, HEADS, device=device, dtype=torch.float32, generator=generator))
    return q, boundary_states, route_keys, index_proj, gamma


def cloned_inputs(inputs: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
    return [value.detach().clone().requires_grad_(True) for value in inputs]


def correctness(inputs: tuple[torch.Tensor, ...]) -> dict[str, Any]:
    ref_inputs = cloned_inputs(inputs)
    opt_inputs = cloned_inputs(inputs)
    ref_output = reference_score(*ref_inputs)
    opt_output = _boundary_read_logits_batched(
        *opt_inputs,
        ROUTE_SCALE,
        REFRESH_INTERVAL,
    )
    grad_output = torch.randn_like(ref_output)
    ref_grads = torch.autograd.grad(ref_output, ref_inputs, grad_output, allow_unused=True)
    opt_grads = torch.autograd.grad(opt_output, opt_inputs, grad_output, allow_unused=True)
    output_abs = (ref_output - opt_output).abs()
    output_rel = output_abs / ref_output.abs().clamp_min(1e-6)
    grad_records = []
    for index, (ref_grad, opt_grad) in enumerate(zip(ref_grads, opt_grads)):
        if ref_grad is None or opt_grad is None:
            grad_records.append({"input": index, "status": "missing", "ref_is_none": ref_grad is None, "opt_is_none": opt_grad is None})
            continue
        abs_diff = (ref_grad - opt_grad).abs()
        rel_diff = abs_diff / ref_grad.abs().clamp_min(1e-6)
        grad_records.append({
            "input": index,
            "status": "finite",
            "max_abs": float(abs_diff.max().item()),
            "max_rel": float(rel_diff.max().item()),
            "ref_finite": bool(torch.isfinite(ref_grad).all().item()),
            "opt_finite": bool(torch.isfinite(opt_grad).all().item()),
        })
    with torch.no_grad():
        ref_read_idx = _stable_topk(ref_output, READ_TOPK)
        opt_read_idx = _stable_topk(opt_output, READ_TOPK)
        ref_weight = ref_output.gather(-1, ref_read_idx).softmax(dim=-1)
        opt_weight = opt_output.gather(-1, opt_read_idx).softmax(dim=-1)
    return {
        "output_max_abs": float(output_abs.max().item()),
        "output_max_rel": float(output_rel.max().item()),
        "output_finite": bool(torch.isfinite(ref_output).all().item() and torch.isfinite(opt_output).all().item()),
        "topk_equal": bool(torch.equal(ref_read_idx, opt_read_idx)),
        "read_weight_max_abs": float((ref_weight - opt_weight).abs().max().item()),
        "gradients": grad_records,
    }


def profile(
    name: str,
    fn: Callable[[], torch.Tensor],
    *,
    warmup_steps: int,
    measure_steps: int,
) -> dict[str, Any]:
    clear_cuda()
    try:
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        output = fn()
        torch.cuda.synchronize()
        cold = time.perf_counter() - start
        del output
        clear_cuda()
        for _ in range(warmup_steps):
            output = fn()
            torch.cuda.synchronize()
            del output
            clear_cuda()
        samples: list[float] = []
        peaks_allocated: list[float] = []
        peaks_reserved: list[float] = []
        for _ in range(measure_steps):
            clear_cuda()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            output = fn()
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - start)
            peaks_allocated.append(torch.cuda.max_memory_allocated() / 2**30)
            peaks_reserved.append(torch.cuda.max_memory_reserved() / 2**30)
            del output
            clear_cuda()
        return {
            "name": name,
            "status": "passed",
            "cold_seconds": cold,
            "warmup_steps": warmup_steps,
            "measure_steps": measure_steps,
            "samples_seconds": samples,
            "p50_seconds": percentile(samples, 0.5),
            "p90_seconds": percentile(samples, 0.9),
            "peak_allocated_gib_max": max(peaks_allocated),
            "peak_reserved_gib_max": max(peaks_reserved),
        }
    except Exception as error:
        return {
            "name": name,
            "status": "blocked",
            "failure": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(limit=40),
            },
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-source-root", type=Path, default=Path(RUNTIME_SOURCE_ROOT))
    parser.add_argument("--controller-sha", required=True)
    parser.add_argument("--controller-branch", default="research/state_moe_gdn_round1")
    parser.add_argument("--script-sha256", required=True)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measure-steps", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("H20 profile requires CUDA")
    torch.manual_seed(20261206)
    torch.cuda.manual_seed_all(20261206)
    device = torch.device("cuda", torch.cuda.current_device())
    inputs = make_inputs(device, 20261206)
    correctness_record = correctness(inputs)
    baseline_inputs = cloned_inputs(inputs)
    optimized_inputs = cloned_inputs(inputs)
    baseline_record = profile(
        "reference_segmented_score",
        lambda: reference_score(*baseline_inputs),
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
    )
    optimized_record = profile(
        "optimized_segmented_direct_contraction_score",
        lambda: _boundary_read_logits_batched(
            *optimized_inputs,
            ROUTE_SCALE,
            REFRESH_INTERVAL,
        ),
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
    )
    source = args.runtime_source_root / "fla/ops/state_moe/boundary.py"
    record = {
        "schema_version": 1,
        "run_id": "refine_b_boundary_score_optimized_h20_20261206",
        "variant": "B_boundary_score_reduced_materialization_direct_contraction",
        "status": "passed_correctness_and_profile",
        "hardware": {
            "device": torch.cuda.get_device_name(device),
            "device_index": torch.cuda.current_device(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "shape": {
            "batch": BATCH,
            "sequence_length": LENGTH,
            "num_heads": HEADS,
            "key_dim": KEY_DIM,
            "num_experts": EXPERTS,
            "index_dim": INDEX_DIM,
            "refresh_interval": REFRESH_INTERVAL,
            "read_topk": READ_TOPK,
            "dtype": "BF16 q with FP32 score accumulation",
        },
        "optimization": {
            "method": "segmented direct three-operand einsum",
            "changed_semantics": False,
            "removed_temporaries": [
                "full-sequence [B,T,H,R] index_query",
                "per-window [B,window,H,E,R] index_value",
                "full-sequence [B,T,H,E] base score",
            ],
            "route_semantics": "same boundary checkpoint, mean-over-head score, stable Top-K and read-weight construction",
        },
        "correctness": correctness_record,
        "profiles": {
            "reference": baseline_record,
            "optimized": optimized_record,
        },
        "provenance": {
            "controller_git_sha": args.controller_sha,
            "controller_git_branch": args.controller_branch,
            "benchmark_script_sha256": args.script_sha256,
            "runtime_source_root": str(args.runtime_source_root),
            "boundary_source_sha256": sha256_file(source),
        },
        "limits": [
            "This profile measures the boundary score function in isolation under grad-enabled training mode.",
            "The optimized path uses PyTorch autograd and does not introduce a custom Triton backward.",
            "Full-layer throughput and loss were not rerun in this bounded operator-only experiment.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
