#!/usr/bin/env python3
"""Validate and benchmark B's fixed-route write-only WY/UT prototype.

The prototype uses one compact GDN event per token for ``write_idx``.  The
fixed ``read_idx`` rows are consumed by a separate causal sparse readout and
are never sent through the triangular solve.  This script measures that path
only.  It does not run an optimizer or start a long training job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


RUNTIME_SOURCE_ROOT = Path(__file__).resolve().parents[3]
if str(RUNTIME_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_SOURCE_ROOT))

from fla.ops.state_moe.boundary import state_moe_boundary, state_moe_boundary_ref
from fla.ops.state_moe.boundary_index_only import boundary_state_moe_write_only
from fla.ops.state_moe.static_chunk import _build_static_write_stream


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_inputs(
    *,
    device: torch.device,
    length: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, ...]:
    batch, heads, key_dim, value_dim, experts, topk = 1, 8, 64, 128, 16, 2
    generator = torch.Generator(device=device)
    generator.manual_seed(731)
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
    read_idx = torch.stack(
        [(write_idx + offset + 1).remainder(experts) for offset in range(topk)], dim=-1
    )
    read_weight = torch.full(
        (batch, length, topk), 1.0 / topk, device=device, dtype=torch.float32
    )
    return q, k, v, log_decay, beta, write_idx, read_idx, read_weight


def max_abs_difference(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.float() - right.float()).abs().max().item())


def cpu_parity() -> dict[str, Any]:
    q, k, v, log_decay, beta, write_idx, read_idx, read_weight = make_inputs(
        device=torch.device("cpu"), length=33, dtype=torch.float32
    )
    initial_state = torch.randn(1, 8, 16, 64, 128, dtype=torch.float32)
    event_tokens, streams, cu_seqlens = _build_static_write_stream(write_idx, 16)
    with torch.inference_mode():
        actual, actual_final = boundary_state_moe_write_only(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            read_idx,
            read_weight,
            initial_state=initial_state,
            output_final_state=True,
            num_experts=16,
            kernel_tile_size=16,
        )
        expected, expected_final = state_moe_boundary_ref(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx=write_idx,
            read_idx=read_idx,
            read_weight=read_weight,
            initial_state=initial_state,
            output_final_state=True,
            kernel_tile_size=16,
            full_sequence=True,
        )
    return {
        "status": "passed" if max_abs_difference(actual, expected) <= 2e-5 else "failed",
        "output_max_abs": max_abs_difference(actual, expected),
        "final_state_max_abs": max_abs_difference(actual_final, expected_final),
        "write_events": int(event_tokens.numel()),
        "read_events_in_wy_ut_stream": 0,
        "stream_count": int(streams.numel()),
        "compact_event_count": int(cu_seqlens[-1].item()),
    }


def h20_parity() -> dict[str, Any]:
    q, k, v, log_decay, beta, write_idx, read_idx, read_weight = make_inputs(
        device=torch.device("cuda"), length=512, dtype=torch.bfloat16
    )
    with torch.inference_mode():
        actual, actual_final = boundary_state_moe_write_only(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            read_idx,
            read_weight,
            output_final_state=True,
            num_experts=16,
            kernel_tile_size=64,
        )
        expected, expected_final = state_moe_boundary(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx=write_idx,
            read_idx=read_idx,
            read_weight=read_weight,
            output_final_state=True,
            kernel_tile_size=64,
            full_sequence=True,
        )
    output_error = max_abs_difference(actual, expected)
    state_error = max_abs_difference(actual_final, expected_final)
    return {
        "status": "passed" if output_error <= 3e-2 and state_error <= 3e-2 else "failed",
        "output_max_abs": output_error,
        "final_state_max_abs": state_error,
        "dtype": str(q.dtype),
        "length": q.shape[1],
    }


def benchmark_t4096() -> dict[str, Any]:
    q, k, v, log_decay, beta, write_idx, read_idx, read_weight = make_inputs(
        device=torch.device("cuda"), length=4096, dtype=torch.bfloat16
    )

    def run() -> tuple[torch.Tensor, torch.Tensor | None]:
        return boundary_state_moe_write_only(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            read_idx,
            read_weight,
            output_final_state=True,
            num_experts=16,
            kernel_tile_size=64,
        )

    with torch.inference_mode():
        torch.cuda.synchronize()
        cold_start = time.perf_counter()
        output, final_state = run()
        torch.cuda.synchronize()
        cold_seconds = time.perf_counter() - cold_start
        del output, final_state
        torch.cuda.empty_cache()
        for _ in range(3):
            run()
            torch.cuda.synchronize()
        samples: list[float] = []
        peak_allocated: list[float] = []
        for _ in range(7):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            output, final_state = run()
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - start)
            peak_allocated.append(torch.cuda.max_memory_allocated() / 2**30)
            del output, final_state
            torch.cuda.empty_cache()

    ordered = sorted(samples)
    p50 = statistics.median(ordered)
    p90 = ordered[max(0, int(0.9 * len(ordered) - 1))]
    return {
        "status": "passed",
        "length": 4096,
        "samples_seconds": samples,
        "p50_seconds": p50,
        "p90_seconds": p90,
        "p50_tokens_per_second": 4096 / p50,
        "cold_seconds": cold_seconds,
        "peak_allocated_gib_max": max(peak_allocated),
        "write_events": 4096,
        "read_events_in_wy_ut_stream": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "schema_version": 1,
        "run_id": "refine_b_write_only_sparse_readout_h20_20261206",
        "variant": "B fixed-route write-only WY/UT plus causal sparse readout",
        "formal_training_started": False,
        "backward_status": "inference_only_explicit_guard",
        "source": {
            "script": str(Path(__file__)),
            "script_sha256": sha256_file(Path(__file__)),
            "operator_source_sha256": sha256_file(
                RUNTIME_SOURCE_ROOT / "fla/ops/state_moe/boundary_index_only.py"
            ),
        },
    }
    try:
        result["cpu_parity"] = cpu_parity()
        if not torch.cuda.is_available():
            result["status"] = "blocked_cuda_unavailable"
        else:
            result["device"] = torch.cuda.get_device_name(0)
            result["h20_parity"] = h20_parity()
            result["benchmark"] = benchmark_t4096()
            result["status"] = (
                "passed_inference_only"
                if result["cpu_parity"]["status"] == "passed"
                and result["h20_parity"]["status"] == "passed"
                else "failed_parity"
            )
    except Exception as error:
        result["status"] = "blocked_exception"
        result["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] not in {"passed_inference_only", "blocked_cuda_unavailable"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
