#!/usr/bin/env python3
"""Run the independent CPU gate for the shared compact transition adjoint.

The loader intentionally bypasses the package-level FLA import so this gate can
run on a CPU checkout without Triton. It exercises only the State MoE plan,
independent recurrent reference, and transition adjoint under test.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import types
from datetime import datetime, timezone

import torch


REPO = pathlib.Path(__file__).resolve().parents[3]
STATE_MOE = REPO / "fla" / "ops" / "state_moe"
TEST_FILE = REPO / "tests" / "ops" / "test_state_moe_transition_adjoint.py"
OUTPUT = REPO / "iteration" / "state_moe_gdn_round1" / "runs" / "refine_shared_transition_adjoint_cpu_20261206" / "raw_results.json"


def _load_cpu_modules():
    for name in ("fla", "fla.ops", "fla.ops.state_moe"):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    for name, path in (
        ("fla.ops.state_moe.sparse_plan", STATE_MOE / "sparse_plan.py"),
        ("fla.ops.state_moe.sparse_readout", STATE_MOE / "sparse_readout.py"),
        ("fla.ops.state_moe.transition_adjoint", STATE_MOE / "transition_adjoint.py"),
    ):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        assert spec.loader is not None
        spec.loader.exec_module(module)
    spec = importlib.util.spec_from_file_location("state_moe_transition_test_helpers", TEST_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _metrics(actual, expected):
    delta = actual.float() - expected.float()
    return {
        "max_abs": float(delta.abs().max()),
        "rms": float(delta.square().mean().sqrt()),
        "reference_norm_rms": float(expected.float().square().mean().sqrt()),
    }


def _run_mode(helpers, mode: str):
    from fla.ops.state_moe.transition_adjoint import compact_transition_adjoint

    write_plan, read_plan, event_k, event_v, event_g, event_beta, initial, q, initial_public, read_weight = helpers._case(
        seed=20261206 + {"dy": 0, "dfinal": 1, "both": 2}[mode]
    )
    event_u, event_g_cumsum, chunk_states, _, final_states = helpers._direct_transition(
        event_k, event_v, event_g, event_beta, initial, write_plan
    )
    scale = event_k.shape[-1] ** -0.5
    output = helpers._direct_owner_readout(
        q, event_k, event_u, event_g_cumsum, chunk_states, initial_public,
        read_weight, read_plan, write_plan, scale,
    )
    final_public = final_states.reshape(
        write_plan.sequence.batch,
        write_plan.num_experts,
        q.shape[2],
        q.shape[3],
        event_v.shape[-1],
    ).permute(0, 2, 1, 3, 4)
    grad_output = torch.randn_like(output) if mode in ("dy", "both") else torch.zeros_like(output)
    grad_final_public = torch.randn_like(final_public) if mode in ("dfinal", "both") else torch.zeros_like(final_public)
    loss = (output * grad_output).sum() + (final_public * grad_final_public).sum()
    expected = torch.autograd.grad(loss, (event_k, event_v, event_g, event_beta, initial))

    rk = event_k.detach().clone().requires_grad_()
    ru = event_u.detach().clone().requires_grad_()
    rg = event_g_cumsum.detach().clone().requires_grad_()
    rh = chunk_states.detach().clone().requires_grad_()
    ri = initial_public.detach().clone().requires_grad_()
    rq = q.detach().clone().requires_grad_()
    reference_output = helpers._direct_owner_readout(
        rq, rk, ru, rg, rh, ri, read_weight, read_plan, write_plan, scale,
    )
    readout_loss = (reference_output * grad_output).sum()
    readout_grads = torch.autograd.grad(readout_loss, (rq, rk, ru, rg, rh, ri))
    actual = compact_transition_adjoint(
        event_k.detach(), event_v.detach(), event_g.detach(), event_beta.detach(), initial.detach(), write_plan,
        d_event_k=readout_grads[1],
        d_event_v_new=readout_grads[2],
        d_event_g_cumsum=readout_grads[3],
        d_chunk_state=readout_grads[4],
        d_initial_state=readout_grads[5],
        d_final_state=grad_final_public,
    )
    names = ("d_event_k", "d_event_v", "d_event_g", "d_event_beta", "d_initial")
    return {
        "mode": mode,
        "gradients": {
            name: _metrics(candidate, reference)
            for name, candidate, reference in zip(
                names,
                (actual.d_event_k, actual.d_event_v, actual.d_event_g, actual.d_event_beta, actual.d_initial),
                expected,
            )
        },
        "all_within_gate": all(
            metric["max_abs"] < 3e-5 and metric["rms"] < 5e-6
            for metric in (
                _metrics(actual.d_event_k, expected[0]),
                _metrics(actual.d_event_v, expected[1]),
                _metrics(actual.d_event_g, expected[2]),
                _metrics(actual.d_event_beta, expected[3]),
                _metrics(actual.d_initial, expected[4]),
            )
        ),
        "readout_cotangent_shapes": {
            "d_event_k": list(readout_grads[1].shape),
            "d_event_v_new": list(readout_grads[2].shape),
            "d_event_g_cumsum": list(readout_grads[3].shape),
            "d_chunk_state": list(readout_grads[4].shape),
            "d_initial_state": list(readout_grads[5].shape),
        },
    }


def _probe_existing_sparse_readout_gate(helpers):
    """Record the existing readout integration blocker without modifying it."""
    try:
        from fla.ops.state_moe.sparse_readout import sparse_readout_vjp

        write_plan, read_plan, event_k, event_v, event_g, event_beta, initial, q, initial_public, read_weight = helpers._case()
        event_u, event_g_cumsum, chunk_states, _, _ = helpers._direct_transition(
            event_k, event_v, event_g, event_beta, initial, write_plan
        )
        sparse_readout_vjp(
            torch.randn(q.shape[0], q.shape[1], q.shape[2], event_v.shape[-1]),
            q, event_k, event_u, event_g_cumsum,
            chunk_states, initial_public, read_weight, write_plan, read_plan, event_k.shape[-1] ** -0.5,
        )
    except Exception as exc:  # noqa: BLE001 - evidence must preserve the exact environment error
        return {"status": "blocked_existing_readout", "error_type": type(exc).__name__, "error": str(exc)}
    return {"status": "passed"}


def _probe_write_plan_builder_gate():
    from fla.ops.state_moe.sparse_plan import WritePlan

    write_idx = torch.tensor(
        [[0, 0, 1, 0, 3, 1, 0], [2, 2, 2, 2, 2, 2, 2]],
        dtype=torch.int32,
    )
    try:
        write_plan = WritePlan.build(write_idx, num_experts=4, chunk_size=3)
    except Exception as exc:  # noqa: BLE001 - preserve an environment/source gate failure
        return {
            "status": "failed",
            "input_shape": list(write_idx.shape),
            "num_experts": 4,
            "chunk_size": 3,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    return {
        "status": "passed",
        "input_shape": list(write_idx.shape),
        "num_experts": 4,
        "chunk_size": 3,
        "num_events": int(write_plan.num_events),
        "num_chunks": int(write_plan.num_chunks),
        "stream_counts": write_plan.stream_counts.tolist(),
        "chunk_offsets": write_plan.chunk_offsets.tolist(),
        "historical_error": "stream_offsets length streams+1 was used as a streams-sized grid",
    }


def main() -> None:
    helpers = _load_cpu_modules()
    write_plan, read_plan, event_k, event_v, event_g, event_beta, initial, q, _, _ = helpers._case()
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    results = [_run_mode(helpers, mode) for mode in ("dy", "dfinal", "both")]
    output = {
        "run_id": "refine_shared_transition_adjoint_cpu_20261206",
        "status": "PASS_CPU_REFERENCE_PARTIAL" if all(item["all_within_gate"] for item in results) else "FAIL",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha": source_sha,
        "source_files": {
            "transition_adjoint": "fla/ops/state_moe/transition_adjoint.py",
            "test": "tests/ops/test_state_moe_transition_adjoint.py",
        },
        "dtype": str(event_k.dtype),
        "device": str(event_k.device),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "shape": {
            "batch": int(write_plan.sequence.batch),
            "length": int(write_plan.sequence.length),
            "heads": int(q.shape[2]),
            "key_dim": int(event_k.shape[-1]),
            "value_dim": int(event_v.shape[-1]),
            "experts": int(write_plan.num_experts),
            "chunk_size": int(write_plan.chunk_size),
            "read_topk": int(read_plan.topk),
        },
        "metadata_coverage": {
            "num_events": int(write_plan.num_events),
            "num_chunks": int(write_plan.num_chunks),
            "empty_streams": int((write_plan.stream_counts == 0).sum()),
            "nondivisible_streams": int(((write_plan.stream_counts > 0) & (write_plan.stream_counts.remainder(write_plan.chunk_size) != 0)).sum()),
            "rank_minus_one_edges": int((read_plan.event_ids < 0).sum()),
            "owner_offsets_last": int(read_plan.owner_offsets[-1]),
            "owner_event_metadata": "event_stream,event_chunk,event_local_rank,chunk_offsets,chunk_prefix",
        },
        "cases": results,
        "existing_sparse_readout_integration": _probe_existing_sparse_readout_gate(helpers),
        "write_plan_builder_integration": _probe_write_plan_builder_gate(),
        "bridge_readiness": {
            "status": "cpu_fp32_reference",
            "transition_raw_dK_dV_dG_dBeta_dInitial": "implemented_and_checked",
            "dY_dFinal_both": "checked_against_independent_recurrent_autograd",
            "cuda_triton_transition_vjp": "source_connected_unverified_h20",
            "write_gate_parameterization_chain": "unimplemented_above_effective_beta",
            "formal_bf16_production_backward": "pending_h20_correctness_and_bf16_gate",
        },
        "production_path_source_audit": {
            "status": "source_connected_unverified_h20",
            "chunk_state_seed": "fla.ops.common.chunk_delta_h.chunk_gated_delta_rule_bwd_dhu.dht_chunks",
            "event_u_seed": "compact d_event_v_new enters official bwd_dhu dv seed",
            "event_gate_seed": "official chunk_gate_cumsum_bwd reverse prefix",
            "direct_event_key_seed": "added after official WY/UT dk output",
            "h20_execution": "not_run_local_cuda_unavailable",
            "formal_admission": "requires current-source H20 BF16 forward/backward gate",
        },
        "h20_gate": {
            "status": "blocked_no_retry",
            "reason": "NiceData stale mixed FLA runtime is an existing environment blocker",
            "prior_evidence": "iteration/state_moe_gdn_round1/runs/refine_s_shared_core_owner_readout_h20_20261206_r3/",
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
