#!/usr/bin/env python3
"""Record the explicit transition-adjoint backend contract.

This is a CPU-only contract gate. It proves that the CPU reference remains
callable and that a CPU request for the Triton backend fails at the device
gate, without silently executing the reference path. The production CUDA
source path is recorded separately and remains pending H20 execution.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys
from datetime import datetime, timezone


REPO = pathlib.Path(__file__).resolve().parents[3]
OUTPUT = REPO / "iteration" / "state_moe_gdn_round1" / "runs" / "refine_transition_adjoint_backend_contract_20261206" / "raw_results.json"
CPU_GATE = REPO / "iteration" / "state_moe_gdn_round1" / "profiling" / "benchmark_shared_transition_adjoint_cpu.py"


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("transition_cpu_gate", CPU_GATE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    compile_files = [
        REPO / "fla" / "ops" / "state_moe" / "transition_adjoint.py",
        REPO / "fla" / "ops" / "state_moe" / "write_only_core.py",
        REPO / "fla" / "ops" / "common" / "chunk_delta_h.py",
        REPO / "tests" / "ops" / "test_state_moe_transition_adjoint.py",
    ]
    compile_run = subprocess.run(
        [sys.executable, "-m", "py_compile", *(str(path) for path in compile_files)],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )

    import torch

    benchmark = _load_benchmark_module()
    helpers = benchmark._load_cpu_modules()
    from fla.ops.state_moe.transition_adjoint import (
        TransitionAdjointBackendError,
        compact_transition_adjoint,
        triton_transition_adjoint_shape_gate,
    )

    write_plan, _, event_k, event_v, event_g, event_beta, initial, *_ = helpers._case()
    cpu_result = compact_transition_adjoint(
        event_k, event_v, event_g, event_beta, initial, write_plan,
        backend="cpu_reference",
    )
    status = triton_transition_adjoint_shape_gate(
        event_k, event_v, event_g, event_beta, initial, write_plan,
    )
    try:
        compact_transition_adjoint(
            event_k, event_v, event_g, event_beta, initial, write_plan,
            backend="triton",
        )
    except TransitionAdjointBackendError as exc:
        triton_request = {
            "status": "explicit_cpu_shape_gate_blocker",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    else:  # pragma: no cover
        triton_request = {"status": "failed_contract", "error": "silent fallback"}

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "run_id": "refine_transition_adjoint_backend_contract_20261206",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "source_files": {str(path.relative_to(REPO)): _sha256(path) for path in compile_files},
        "py_compile": {
            "status": "passed" if compile_run.returncode == 0 else "failed",
            "returncode": compile_run.returncode,
            "stderr": compile_run.stderr,
        },
        "cpu_reference": {
            "status": "passed",
            "backend": cpu_result.backend,
            "readiness": cpu_result.readiness,
            "transition_input_gradients_ready": cpu_result.transition_input_gradients_ready,
            "shape": {"events": write_plan.num_events, "heads": event_k.shape[1], "key_dim": event_k.shape[2], "value_dim": event_v.shape[2]},
        },
        "triton_shape_gate": status.as_dict(),
        "triton_request": triton_request,
        "cuda_available": bool(torch.cuda.is_available()),
        "formal_status": "SOURCE_CONNECTED_PENDING_H20_BF16_GATE",
        "production_path_source_audit": {
            "status": "source_connected_unverified_h20",
            "chunk_state_seed": "dht_chunks is consumed by official bwd_dhu reverse scan",
            "event_u_seed": "d_event_v_new is the ungated fwd_h.v_new cotangent and is injected before official bwd_dhu",
            "event_gate_seed": "d_event_g_cumsum is added before official reverse prefix",
            "direct_event_key_seed": "d_event_k is added after official WY/UT dk",
            "chunk_state_layout": "dht_chunks validates K-major/V-major state layout and WritePlan chunk count",
            "h20_execution": "not_run_local_cuda_unavailable",
        },
        "blockers": [
            "current-source H20 BF16 correctness and performance gate is pending",
            "NiceData H20 gate was not retried in this CPU-only contract run",
        ],
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
