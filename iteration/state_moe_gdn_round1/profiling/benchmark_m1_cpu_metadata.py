#!/usr/bin/env python3
"""Run the M1 compact metadata gate without importing Triton or full FLA."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "fla" / "ops" / "state_moe" / "mom_m1.py"
OUTPUT = ROOT / "iteration" / "state_moe_gdn_round1" / "runs" / "refine_m1_cpu_metadata_20261207" / "raw_results.json"


def load_builder():
    fla = types.ModuleType("fla")
    fla.__path__ = [str(ROOT / "fla")]
    ops = types.ModuleType("fla.ops")
    ops.__path__ = [str(ROOT / "fla" / "ops")]
    gdn = types.ModuleType("fla.ops.gated_delta_rule")
    gdn.chunk_gated_delta_rule = object()
    mom = types.ModuleType("fla.ops.state_moe.mom")
    mom._validate_inputs = object()
    sys.modules.update({"fla": fla, "fla.ops": ops, "fla.ops.gated_delta_rule": gdn, "fla.ops.state_moe.mom": mom})
    spec = importlib.util.spec_from_file_location("fla.ops.state_moe.mom_m1", SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def check_case(module, write_idx: torch.Tensor, experts: int) -> dict[str, object]:
    plan = module.build_m1_write_plan(write_idx, experts)
    inverse = plan["inverse"].long()
    sorted_tokens = plan["sorted_token_ids"]
    assert torch.equal(sorted_tokens[inverse], torch.arange(write_idx.numel()))
    assert plan["sorted_stream_ids"].numel() == write_idx.numel()
    assert plan["metadata_backend"] == "torch_stable_sort"
    return {
        "shape": list(write_idx.shape),
        "experts": experts,
        "write_rows": int(plan["write_rows"]),
        "nonempty_streams": int(plan["nonempty_streams"]),
        "empty_streams": int((plan["stream_counts"] == 0).sum()),
        "cu_seqlens": plan["cu_seqlens"].tolist(),
        "metadata_backend": plan["metadata_backend"],
    }


def main() -> None:
    module = load_builder()
    cases = [
        check_case(module, torch.tensor([[3, 0, 3, 1, 0, 7, 3], [1, 1, 6, 0, 6, 1, 0]], dtype=torch.int64), 8),
        check_case(module, torch.zeros((2, 7), dtype=torch.int32), 5),
    ]
    result = {
        "run_id": "refine_m1_cpu_metadata_20261207",
        "status": "passed_cpu_metadata_gate",
        "formal_training": False,
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "torch_version": torch.__version__,
        "cases": cases,
        "coverage": ["B>1", "empty streams", "stable inverse", "int32 inverse/cu_seqlens", "CPU reference backend"],
        "h20": "not_run_local_cpu_only",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
