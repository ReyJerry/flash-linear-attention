#!/usr/bin/env python3
"""B write-first boundary-index operator gate.

This benchmark runs one official FLA write-only WY/UT transition and extracts
pre-write boundary Z by compact rank.  It does not launch an optimizer or a
long training job.  The existing r10 full-model numbers are included only as
an explicit scope comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


RUNTIME_SOURCE_ROOT = Path(__file__).resolve().parents[3]
sys.path[:] = [
    entry
    for entry in sys.path
    if entry not in {str(RUNTIME_SOURCE_ROOT), "/workspace", "/workspace/fla"}
    and not entry.startswith("/workspace/fla/")
]
sys.path.insert(0, str(RUNTIME_SOURCE_ROOT))
for module_name in tuple(sys.modules):
    if module_name == "fla" or module_name.startswith("fla."):
        del sys.modules[module_name]
fla_package = types.ModuleType("fla")
fla_package.__file__ = str(RUNTIME_SOURCE_ROOT / "fla" / "__init__.py")
fla_package.__path__ = [str(RUNTIME_SOURCE_ROOT / "fla")]
fla_package.__package__ = "fla"
fla_package.__version__ = "0.6.0"
sys.modules["fla"] = fla_package
import importlib
fla_utils = importlib.import_module("fla.utils")
if not hasattr(fla_utils, "has_usable_nvcc"):
    fla_utils.has_usable_nvcc = lambda: False
ops_package = types.ModuleType("fla.ops")
ops_package.__path__ = [str(RUNTIME_SOURCE_ROOT / "fla" / "ops")]
ops_package.__package__ = "fla.ops"
sys.modules["fla.ops"] = ops_package

from fla.ops.state_moe.boundary_index_only import (
    _boundary_index_only_scan_reference,
    boundary_index_only_scan,
    boundary_index_only_scan_write_first,
)


G64_R10 = {
    "p50_seconds": 0.506457,
    "p90_seconds": 0.511819,
    "global_tokens_per_second": 258801.684,
    "peak_allocated_gib": 8.0576,
}
B_R10 = {
    "p50_seconds": 2.482463,
    "p90_seconds": 2.938135,
    "global_tokens_per_second": 52799.172,
    "peak_allocated_gib": 23.9127,
    "throughput_ratio_vs_g64": 0.20386,
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_inputs(device: torch.device, length: int, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    batch, heads, key_dim, value_dim, experts = 1, 8, 64, 128, 16
    generator = torch.Generator(device=device)
    generator.manual_seed(20261207 + length)
    q = F.normalize(
        torch.randn(batch, length, heads, key_dim, device=device, dtype=dtype, generator=generator),
        dim=-1,
    )
    k = F.normalize(
        torch.randn(batch, length, heads, key_dim, device=device, dtype=dtype, generator=generator),
        dim=-1,
    )
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=dtype, generator=generator)
    log_decay = -0.08 * torch.rand(batch, length, heads, device=device, dtype=torch.float32, generator=generator)
    beta = 0.25 * torch.rand(batch, length, heads, device=device, dtype=torch.float32, generator=generator)
    write_idx = torch.arange(length, device=device, dtype=torch.int64).reshape(1, length).remainder(experts)
    return q, k, v, log_decay, beta, write_idx


def max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.float() - right.float()).abs().max().item())


def cpu_parity() -> dict[str, Any]:
    q, k, v, log_decay, beta, write_idx = make_inputs(torch.device("cpu"), 257, torch.float32)
    initial_state = torch.randn(1, 8, 16, 64, 128)
    with torch.inference_mode():
        actual, plan = boundary_index_only_scan_write_first(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=16,
            index_dim=4,
            refresh_interval=64,
            kernel_tile_size=64,
            initial_state=initial_state,
            use_official=False,
            return_plan=True,
        )
        expected = _boundary_index_only_scan_reference(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=16,
            index_dim=4,
            refresh_interval=64,
            kernel_tile_size=64,
            state=initial_state[..., :4],
            use_official=False,
        )
    return {
        "status": "passed" if max_abs(actual, expected) <= 2e-5 else "failed",
        "output_max_abs": max_abs(actual, expected),
        "owner_rows": int(plan["boundary_rank"].numel()),
        "write_rows": int(write_idx.numel()),
    }


def h20_output_parity() -> dict[str, Any]:
    q, k, v, log_decay, beta, write_idx = make_inputs(torch.device("cuda"), 512, torch.bfloat16)
    with torch.inference_mode():
        actual = boundary_index_only_scan_write_first(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=16,
            index_dim=4,
            refresh_interval=64,
            kernel_tile_size=64,
            use_official=True,
        )
        expected = boundary_index_only_scan(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=16,
            index_dim=4,
            refresh_interval=64,
            kernel_tile_size=64,
            use_official=True,
        )
    error = max_abs(actual, expected)
    return {
        "status": "passed" if error <= 3e-2 else "failed",
        "output_max_abs": error,
        "dtype": str(actual.dtype),
        "shape": list(actual.shape),
    }


def benchmark_length(length: int) -> dict[str, Any]:
    q, k, v, log_decay, beta, write_idx = make_inputs(torch.device("cuda"), length, torch.bfloat16)

    def run() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return boundary_index_only_scan_write_first(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=16,
            index_dim=4,
            refresh_interval=64,
            kernel_tile_size=64,
            use_official=True,
            return_plan=True,
        )

    with torch.inference_mode():
        torch.cuda.synchronize()
        cold_start = time.perf_counter()
        output, plan = run()
        torch.cuda.synchronize()
        cold_seconds = time.perf_counter() - cold_start
        del output, plan
        torch.cuda.empty_cache()
        for _ in range(3):
            run()
            torch.cuda.synchronize()
        samples: list[float] = []
        peak_allocated: list[float] = []
        plan = None
        for _ in range(7):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            output, plan = run()
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - start)
            peak_allocated.append(torch.cuda.max_memory_allocated() / 2**30)
            del output
            torch.cuda.empty_cache()

    ordered = sorted(samples)
    p50 = statistics.median(ordered)
    p90 = ordered[max(0, int(0.9 * len(ordered) - 1))]
    assert plan is not None
    owner_rows = int(plan["boundary_rank"].numel())
    owner_bytes = sum(
        plan[name].numel() * plan[name].element_size()
        for name in ("boundary_rank", "boundary_stream")
    )
    return {
        "status": "passed",
        "length": length,
        "samples_seconds": samples,
        "p50_seconds": p50,
        "p90_seconds": p90,
        "p50_tokens_per_second": length / p50,
        "cold_seconds": cold_seconds,
        "peak_allocated_gib_max": max(peak_allocated),
        "owner_metadata_rows": owner_rows,
        "owner_metadata_bytes": owner_bytes,
        "write_rows": length,
        "probe_rows": 0,
        "global_boundary_z_elements": int(length // 64 * 16 * 8 * 64 * 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    operator_file = RUNTIME_SOURCE_ROOT / "fla/ops/state_moe/boundary_index_only.py"
    result: dict[str, Any] = {
        "schema_version": 1,
        "run_id": "refine_b_kernel_convergence_write_first_20261207",
        "variant": "B write-first compact WY/UT boundary index r4",
        "formal_training_started": False,
        "backward_status": "direct_rank_adapter_only_inference_prototype",
        "contract": {
            "precision": "BF16_IO_FP32_accumulation_gate_decay",
            "refresh_interval": 64,
            "kernel_tile_size": 64,
            "experts": 16,
            "index_dim": 4,
            "read_topk": 2,
            "write_events_only": True,
            "probe_rows_in_transition": 0,
            "second_full_gdn_solve": False,
        },
        "source": {
            "operator_sha256": file_sha256(operator_file),
            "benchmark_sha256": file_sha256(Path(__file__)),
        },
        "comparison": {
            "g64_r10": G64_R10,
            "b_r10_full_model": B_R10,
            "scope_note": "new records are operator-only write-first boundary-index measurements; r10 is full-model e2e",
        },
    }
    try:
        result["cpu_parity"] = cpu_parity()
        if not torch.cuda.is_available():
            result["status"] = "blocked_cuda_unavailable"
        else:
            result["device"] = torch.cuda.get_device_name(0)
            result["h20_output_parity"] = h20_output_parity()
            result["t4096"] = benchmark_length(4096)
            result["t8192"] = benchmark_length(8192)
            result["status"] = (
                "passed_inference_only"
                if result["cpu_parity"]["status"] == "passed"
                and result["h20_output_parity"]["status"] == "passed"
                else "failed_parity"
            )
    except Exception as error:
        result["status"] = "blocked_exception"
        result["error"] = {"type": type(error).__name__, "message": str(error)}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] not in {"passed_inference_only", "blocked_cuda_unavailable"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
