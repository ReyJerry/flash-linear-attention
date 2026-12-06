#!/usr/bin/env python3
"""H20 gates for D's fixed-route sparse-readout partial backward.

The timed path uses BF16 inputs, FP32 recurrent state/accumulation, the Triton
transition-first forward, fixed forward-selected IDs replayed in backward, and
the explicit sparse-readout VJP.  The official GDN WY/UT backward is included
only in the output-plus-final-state gate.  The script records cold and warmed
operator timings, a chunk-tile invariance gate, and the rank=-1 future-
perturbation gate.  It does not run an optimizer or a long training job.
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


RUNTIME_SOURCE_ROOT = Path(os.environ.get("FLA_RUNTIME_SOURCE_ROOT", "/workspace/flash-linear-attention"))
if str(RUNTIME_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_SOURCE_ROOT))

from fla.ops.state_moe.exact import exact_projected_state_routing


DEFAULT_RUN_ID = "refine_d_kernel_convergence_20261206"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_value(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def make_inputs(length: int, *, heads: int = 8, value_dim: int = 128, seed: int = 20261206):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    dtype = torch.bfloat16
    batch, key_dim, experts, index_dim = 1, 64, 16, 4
    q = torch.randn(batch, length, heads, key_dim, device="cuda", dtype=dtype, generator=generator, requires_grad=True)
    k = torch.randn(q.shape, device="cuda", dtype=dtype, generator=generator, requires_grad=True)
    v = torch.randn(batch, length, heads, value_dim, device="cuda", dtype=dtype, generator=generator, requires_grad=True)
    log_decay = torch.full((batch, length, heads), -0.05, device="cuda", dtype=dtype, requires_grad=True)
    beta = torch.full((batch, length, heads), 0.2, device="cuda", dtype=dtype, requires_grad=True)
    address = torch.randn(experts, key_dim, device="cuda", dtype=dtype, generator=generator, requires_grad=True)
    index_proj = torch.randn(key_dim, index_dim, device="cuda", dtype=dtype, generator=generator, requires_grad=True)
    gamma = torch.full((heads,), 0.1, device="cuda", dtype=dtype, requires_grad=True)
    return q, k, v, log_decay, beta, address, index_proj, gamma


def clear_grads(inputs) -> None:
    for tensor in inputs:
        tensor.grad = None


def run_step(inputs, *, chunk_size: int, include_final: bool) -> dict[str, Any]:
    clear_grads(inputs)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    output, final_state, _ = exact_projected_state_routing(
        *inputs,
        read_topk=2,
        index_dim=4,
        chunk_size=chunk_size,
        use_checkpoint=False,
        return_final_state=True,
        _use_triton_transition=True,
    )
    loss = output.float().square().mean()
    if include_final:
        loss = loss + 0.1 * final_state.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    grads_finite = all(tensor.grad is not None and torch.isfinite(tensor.grad.float()).all().item() for tensor in inputs)
    return {
        "seconds": elapsed,
        "tokens_per_second": inputs[0].shape[1] / elapsed,
        "loss": float(loss.detach().cpu()),
        "grads_finite": bool(grads_finite),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "output_finite": bool(torch.isfinite(output.float()).all().item()),
        "final_state_finite": bool(torch.isfinite(final_state.float()).all().item()),
    }


def timed_case(length: int, chunk_size: int, include_final: bool, *, warmup: int, repeats: int) -> dict[str, Any]:
    inputs = make_inputs(length, seed=20261206 + length + chunk_size + int(include_final))
    cold = run_step(inputs, chunk_size=chunk_size, include_final=include_final)
    warmups = [run_step(inputs, chunk_size=chunk_size, include_final=include_final) for _ in range(warmup)]
    samples = [run_step(inputs, chunk_size=chunk_size, include_final=include_final) for _ in range(repeats)]
    seconds = [sample["seconds"] for sample in samples]
    return {
        "length": length,
        "chunk_size": chunk_size,
        "include_final_state_loss": include_final,
        "cold": cold,
        "warmup": warmups,
        "samples": samples,
        "p50_seconds": statistics.median(seconds),
        "p90_seconds": percentile(seconds, 0.9),
        "p50_tokens_per_second": length / statistics.median(seconds),
        "all_finite": all(sample["grads_finite"] for sample in samples),
    }


def tile_invariance() -> dict[str, float | bool]:
    inputs = make_inputs(512, heads=2, value_dim=128, seed=20261271)
    detached = tuple(t.detach() for t in inputs)
    with torch.no_grad():
        output32, state32, _ = exact_projected_state_routing(
            *detached, read_topk=2, index_dim=4, chunk_size=32, use_checkpoint=False,
            return_final_state=True, _use_triton_transition=True,
        )
        output64, state64, _ = exact_projected_state_routing(
            *detached, read_topk=2, index_dim=4, chunk_size=64, use_checkpoint=False,
            return_final_state=True, _use_triton_transition=True,
        )
    output_delta = (output32.float() - output64.float()).abs()
    state_delta = (state32.float() - state64.float()).abs()
    return {
        "output_max_abs": float(output_delta.max().item()),
        "output_rms": float(output_delta.square().mean().sqrt().item()),
        "final_state_max_abs": float(state_delta.max().item()),
        "final_state_rms": float(state_delta.square().mean().sqrt().item()),
        "finite": bool(torch.isfinite(output32.float()).all() and torch.isfinite(state32.float()).all()),
    }


def future_perturbation() -> dict[str, Any]:
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 4, 2, 64, 128, 2, 4
    dtype = torch.bfloat16
    q = torch.zeros(batch, length, heads, key_dim, device="cuda", dtype=dtype)
    k = torch.zeros_like(q)
    q[:, 0, 0, 0] = -1
    q[:, 1:, 0, 0] = 1
    k[:, :2, 0, 0] = 1
    k[:, 2:, 0, 0] = -1
    v = torch.zeros(batch, length, heads, value_dim, device="cuda", dtype=dtype)
    v[:, 2:, 0, 0] = 32
    log_decay = torch.full((batch, length, heads), -0.05, device="cuda", dtype=dtype)
    beta = torch.full((batch, length, heads), 0.5, device="cuda", dtype=dtype)
    address = torch.zeros(experts, key_dim, device="cuda", dtype=dtype)
    address[0, 0] = 1
    address[1, 0] = -1
    index_proj = torch.zeros(key_dim, index_dim, device="cuda", dtype=dtype)
    index_proj[:index_dim, :index_dim] = torch.eye(index_dim, device="cuda", dtype=dtype)
    gamma = torch.zeros(heads, device="cuda", dtype=dtype)
    changed_v = v.clone()
    changed_v[:, 2:, 0, 0] = -32
    with torch.no_grad():
        _, _, baseline_meta = exact_projected_state_routing(
            q, k, v, log_decay, beta, address, index_proj, gamma,
            read_topk=1, index_dim=index_dim, chunk_size=4, use_checkpoint=False,
            return_metadata=True, _use_triton_transition=False,
        )
        _, _, changed_meta = exact_projected_state_routing(
            q, k, changed_v, log_decay, beta, address, index_proj, gamma,
            read_topk=1, index_dim=index_dim, chunk_size=4, use_checkpoint=False,
            return_metadata=True, _use_triton_transition=False,
        )
        baseline, _, _ = exact_projected_state_routing(
            q, k, v, log_decay, beta, address, index_proj, gamma,
            read_topk=1, index_dim=index_dim, chunk_size=4, use_checkpoint=False,
            _use_triton_transition=True,
        )
        changed, _, _ = exact_projected_state_routing(
            q, k, changed_v, log_decay, beta, address, index_proj, gamma,
            read_topk=1, index_dim=index_dim, chunk_size=4, use_checkpoint=False,
            _use_triton_transition=True,
        )
    prefix_delta = (baseline[:, :1].float() - changed[:, :1].float()).abs()
    return {
        "prefix_output_max_abs": float(prefix_delta.max().item()),
        "prefix_ids_equal": bool(torch.equal(baseline_meta.read_expert[:, :1], changed_meta.read_expert[:, :1])),
        "prefix_weights_max_abs": float((baseline_meta.read_weight[:, :1].float() - changed_meta.read_weight[:, :1].float()).abs().max().item()),
        "rank_minus_one": int(baseline_meta.read_to_write_rank[0, 0, 0].item()),
        "future_changes_suffix": bool(not torch.allclose(baseline[:, 2:], changed[:, 2:])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--git-code-sha", default=None)
    parser.add_argument("--runtime-source-root", type=Path, default=RUNTIME_SOURCE_ROOT)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(20261206)
    torch.cuda.set_device(0)
    results = {
        "run_id": args.run_id,
        "variant": "D transition-first fixed-route sparse-readout partial backward",
        "git_code_sha": args.git_code_sha or git_value(args.runtime_source_root, "rev-parse", "HEAD"),
        "source_file_sha256": sha256_file(args.runtime_source_root / "fla/ops/state_moe/exact.py"),
        "device": torch.cuda.get_device_name(0),
        "precision": "BF16 I/O with FP32 state and accumulation",
        "shape": {"heads": 8, "key_dim": 64, "value_dim": 128, "experts": 16, "read_topk": 2, "index_dim": 4},
        "formal_path": {
            "forward": "_compact_transition_kernel + _selected_state_kernel",
            "backward": "fixed selected IDs + explicit sparse-readout VJP",
            "final_state": "official GDN chunkwise WY/UT backward when d_final is present",
            "reference_backward": False,
            "full_state_snapshot": False,
            "fp64": False,
        },
        "cases": [
            timed_case(4096, 64, False, warmup=1, repeats=2),
            timed_case(512, 32, True, warmup=1, repeats=2),
            timed_case(512, 64, True, warmup=1, repeats=2),
        ],
        "tile_invariance": tile_invariance(),
        "future_perturbation": future_perturbation(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
