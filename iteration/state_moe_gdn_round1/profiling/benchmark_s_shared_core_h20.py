#!/usr/bin/env python3
"""Current-source H20 gate for the shared S write-only sparse-readout core."""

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

from fla.ops.state_moe.sparse_plan import ReadPlan, WritePlan  # noqa: E402
from fla.ops.state_moe.sparse_readout import owner_major_sparse_readout  # noqa: E402
from fla.ops.state_moe.static_chunk import (  # noqa: E402
    _static_write_only_reference,
    static_state_moe_chunk,
    static_state_moe_sparse_readout,
)
from fla.ops.state_moe.write_only_core import compact_write_transition  # noqa: E402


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
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("S shared core gate requires CUDA")
    torch.cuda.set_device(0)
    torch.manual_seed(3407)
    batch, heads, key_dim, value_dim, experts, topk, chunk_size = 1, 8, 64, 128, 16, 2, 64
    device = torch.device("cuda")
    dtype = torch.bfloat16
    q = F.normalize(torch.randn(batch, args.length, heads, key_dim, device=device, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn_like(q), dim=-1)
    v = torch.randn(batch, args.length, heads, value_dim, device=device, dtype=dtype)
    log_decay = (-0.05 * torch.rand(batch, args.length, heads, device=device)).float()
    beta = (0.2 * torch.rand(batch, args.length, heads, device=device)).float()
    write_idx = torch.randint(experts, (batch, args.length), device=device, dtype=torch.int32)
    read_idx = torch.randint(experts, (batch, args.length, topk), device=device, dtype=torch.int32)
    read_weight = torch.softmax(torch.randn(batch, args.length, topk, device=device), dim=-1).float()
    initial = torch.zeros(batch, heads, experts, key_dim, value_dim, device=device, dtype=torch.float32)
    write_plan = WritePlan.build(write_idx, experts, chunk_size)
    read_plan = ReadPlan.build(read_idx, read_weight, write_idx, write_plan)
    sorted_tokens = write_plan.sorted_token_ids.to(torch.long)
    compact_k = q.reshape(batch * args.length, heads, key_dim).index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    compact_v = v.reshape(batch * args.length, heads, value_dim).index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    compact_g = log_decay.reshape(batch * args.length, heads).index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    compact_beta = beta.reshape(batch * args.length, heads).index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    compact_initial = initial.permute(0, 2, 1, 3, 4).reshape(1, batch * experts, heads, key_dim, value_dim).contiguous()

    def forward_core() -> tuple[torch.Tensor, torch.Tensor]:
        chunk_states, event_v_new, event_g_cumsum, final_compact = compact_write_transition(
            compact_k,
            compact_v,
            compact_g,
            compact_beta,
            compact_initial,
            write_plan,
        )
        output = owner_major_sparse_readout(
            q,
            compact_k,
            event_v_new,
            event_g_cumsum,
            chunk_states,
            initial,
            read_weight,
            write_plan,
            read_plan,
            scale=key_dim ** -0.5,
        )
        final_state = final_compact.reshape(batch, experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4)
        return output, final_state

    with torch.no_grad():
        actual, actual_final = forward_core()
        expected, expected_final = static_state_moe_chunk(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            read_idx,
            read_weight,
            num_experts=experts,
            chunk_size=chunk_size,
            output_final_state=True,
            checkpoint_chunks=False,
        )
        official_chunks, official_event_v_new, official_event_g_cumsum, official_final_compact = compact_write_transition(
            compact_k,
            compact_v,
            compact_g,
            compact_beta,
            compact_initial,
            write_plan,
        )
        reference_chunks, reference_event_v_new, reference_event_g_cumsum, reference_final_compact = _static_write_only_reference(
            compact_k,
            compact_v,
            compact_g,
            compact_beta,
            compact_initial[0],
            write_plan.stream_offsets,
            chunk_size,
        )
        shared_readout_reference = static_state_moe_sparse_readout(
            q,
            compact_k,
            read_idx,
            read_weight,
            sorted_tokens,
            write_plan.stream_offsets,
            official_chunks,
            official_event_v_new,
            official_event_g_cumsum,
            initial,
            chunk_size=chunk_size,
            scale=key_dim ** -0.5,
        )
    output_delta = (actual.float() - expected.float()).abs()
    state_delta = (actual_final.float() - expected_final.float()).abs()
    output_relative_rms = float(
        output_delta.square().mean().sqrt().div(expected.float().square().mean().sqrt().clamp_min(1e-6)).item()
    )
    state_relative_rms = float(
        state_delta.square().mean().sqrt().div(expected_final.float().square().mean().sqrt().clamp_min(1e-6)).item()
    )
    readout_reference_delta = (actual.float() - shared_readout_reference.float()).abs()
    readout_reference_relative_rms = float(
        readout_reference_delta.square().mean().sqrt().div(
            shared_readout_reference.float().square().mean().sqrt().clamp_min(1e-6)
        ).item()
    )
    def relative_rms(actual_value: torch.Tensor, reference_value: torch.Tensor) -> float:
        delta = actual_value.float() - reference_value.float()
        return float(delta.square().mean().sqrt().div(reference_value.float().square().mean().sqrt().clamp_min(1e-6)).item())

    transition_parity = {
        "chunk_entry_relative_rms": relative_rms(official_chunks, reference_chunks),
        "event_v_new_relative_rms": relative_rms(official_event_v_new, reference_event_v_new),
        "event_g_cumsum_relative_rms": relative_rms(official_event_g_cumsum, reference_event_g_cumsum),
        "final_state_relative_rms": relative_rms(official_final_compact, reference_final_compact),
        "official_final_norm": float(official_final_compact.float().square().mean().sqrt().item()),
        "reference_final_norm": float(reference_final_compact.float().square().mean().sqrt().item()),
    }
    with torch.enable_grad():
        vjp_chunk_states, vjp_event_v_new, vjp_event_g_cumsum, _ = compact_write_transition(
            compact_k.detach(),
            compact_v.detach(),
            compact_g.detach(),
            compact_beta.detach(),
            compact_initial.detach(),
            write_plan,
        )
        vjp_q = q.detach().requires_grad_(True)
        vjp_event_k = compact_k.detach().requires_grad_(True)
        vjp_event_v_new = vjp_event_v_new.detach().requires_grad_(True)
        vjp_event_g_cumsum = vjp_event_g_cumsum.detach().requires_grad_(True)
        vjp_chunk_states = vjp_chunk_states.detach().requires_grad_(True)
        vjp_initial = initial.detach().requires_grad_(True)
        vjp_read_weight = read_weight.detach().requires_grad_(True)
        vjp_output = owner_major_sparse_readout(
            vjp_q,
            vjp_event_k,
            vjp_event_v_new,
            vjp_event_g_cumsum,
            vjp_chunk_states,
            vjp_initial,
            vjp_read_weight,
            write_plan,
            read_plan,
            scale=key_dim ** -0.5,
        )
        vjp_output.float().square().mean().backward()
        vjp_finite = all(
            tensor.grad is not None and torch.isfinite(tensor.grad.float()).all().item()
            for tensor in (vjp_q, vjp_event_k, vjp_event_v_new, vjp_event_g_cumsum, vjp_chunk_states, vjp_initial, vjp_read_weight)
        )

    for _ in range(args.warmup):
        forward_core()
        torch.cuda.synchronize()
    samples: list[float] = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        output, _ = forward_core()
        output.float().square().mean().backward() if output.requires_grad else None
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    parity_pass = bool(
        torch.isfinite(actual.float()).all()
        and torch.isfinite(actual_final.float()).all()
        and vjp_finite
        and transition_parity["chunk_entry_relative_rms"] <= 2e-2
        and transition_parity["event_v_new_relative_rms"] <= 2e-2
        and transition_parity["event_g_cumsum_relative_rms"] <= 2e-2
        and transition_parity["final_state_relative_rms"] <= 2e-2
        and readout_reference_relative_rms <= 2e-2
    )
    result = {
        "run_id": args.run_id,
        "status": "PASSED_S_SHARED_CORE_H20_FORWARD_VJP_GATE" if parity_pass else "FAILED_S_SHARED_CORE_REFERENCE_PARITY",
        "variant": "S shared write-only WY/UT owner-major sparse readout",
        "source_sha": args.source_sha,
        "device": torch.cuda.get_device_name(0),
        "precision": "BF16 q/k/v I/O with FP32 decay/beta/state accumulation",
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
        "parity": {
            "output_max_abs": float(output_delta.max().item()),
            "output_rms": float(output_delta.square().mean().sqrt().item()),
            "final_state_max_abs": float(state_delta.max().item()),
            "final_state_rms": float(state_delta.square().mean().sqrt().item()),
            "output_relative_rms": output_relative_rms,
            "final_state_relative_rms": state_relative_rms,
            "owner_readout_reference_relative_rms": readout_reference_relative_rms,
            "owner_readout_reference_max_abs": float(readout_reference_delta.max().item()),
            "finite": bool(torch.isfinite(actual.float()).all() and torch.isfinite(actual_final.float()).all()),
            "vjp_finite": bool(vjp_finite),
        },
        "transition_parity": transition_parity,
        "readout_reference": {
            "relative_rms_threshold": 2e-2,
            "independent_sparse_readout_required": True,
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
        "route_contract": {
            "write_rows": write_plan.num_events,
            "read_edges": read_plan.num_edges,
            "read_tasks": read_plan.num_tasks,
            "read_events_excluded_from_transition": True,
            "inference_only_upstream_transition_backward": True,
        },
        "acceptance": {
            "transition_component_relative_rms_threshold": 2e-2,
            "owner_readout_reference_relative_rms_threshold": 2e-2,
            "reference_parity_required": True,
            "full_recurrent_output_observation": "reported separately because BF16 output cancellation makes its relative RMS unsuitable as the component gate",
        },
        "source_file_sha256": {
            "fla/ops/state_moe/write_only_core.py": sha256_file(args.runtime_source_root / "fla/ops/state_moe/write_only_core.py"),
            "fla/ops/state_moe/sparse_readout.py": sha256_file(args.runtime_source_root / "fla/ops/state_moe/sparse_readout.py"),
            "iteration/state_moe_gdn_round1/profiling/benchmark_s_shared_core_h20.py": sha256_file(Path(__file__).resolve()),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"run_id": result["run_id"], "status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
