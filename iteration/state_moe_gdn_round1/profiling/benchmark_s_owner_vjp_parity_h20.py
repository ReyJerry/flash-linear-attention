#!/usr/bin/env python3
"""Compare the owner-major Triton VJP with the existing analytic VJP on H20."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from fla.ops.state_moe.sparse_plan import ReadPlan, WritePlan
from fla.ops.state_moe.sparse_readout import (
    owner_major_sparse_readout_query_tiles,
    owner_major_sparse_readout_vjp_query_tiles,
    sparse_readout_vjp,
)
from fla.ops.state_moe.write_only_core import compact_write_transition


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--length", type=int, default=512)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("S owner VJP parity requires CUDA")
    torch.cuda.set_device(0)
    torch.manual_seed(3407)
    device = torch.device("cuda")
    batch, heads, key_dim, value_dim, experts, topk, chunk_size = 1, 8, 64, 128, 16, 2, 64
    q = F.normalize(torch.randn(batch, args.length, heads, key_dim, device=device, dtype=torch.bfloat16), dim=-1)
    k = F.normalize(torch.randn_like(q), dim=-1)
    v = torch.randn(batch, args.length, heads, value_dim, device=device, dtype=torch.bfloat16)
    log_decay = (-0.05 * torch.rand(batch, args.length, heads, device=device)).float()
    beta = (0.2 * torch.rand(batch, args.length, heads, device=device)).float()
    write_idx = torch.randint(experts, (batch, args.length), device=device, dtype=torch.int32)
    read_idx = torch.randint(experts, (batch, args.length, topk), device=device, dtype=torch.int32)
    read_weight = torch.softmax(torch.randn(batch, args.length, topk, device=device), dim=-1).float()
    write_plan = WritePlan.build(write_idx, experts, chunk_size)
    read_plan = ReadPlan.build(read_idx, read_weight, write_idx, write_plan)
    sorted_tokens = write_plan.sorted_token_ids.to(torch.long)
    event_k = k.reshape(args.length, heads, key_dim).index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    event_v = v.reshape(args.length, heads, value_dim).index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    event_g = log_decay.reshape(args.length, heads).index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    event_beta = beta.reshape(args.length, heads).index_select(0, sorted_tokens).unsqueeze(0).contiguous()
    initial = torch.zeros(batch, heads, experts, key_dim, value_dim, device=device, dtype=torch.float32)
    compact_initial = initial.permute(0, 2, 1, 3, 4).contiguous().to(torch.bfloat16)
    chunk_states, event_v_new, event_g_cumsum, _ = compact_write_transition(
        event_k, event_v, event_g, event_beta, compact_initial, write_plan,
    )
    grad_output = torch.randn(batch, args.length, heads, value_dim, device=device, dtype=torch.bfloat16)
    initial = initial.contiguous()
    scale = key_dim ** -0.5
    with torch.no_grad():
        _, candidate_edges = owner_major_sparse_readout_query_tiles(
            q, event_k, event_v_new, event_g_cumsum, chunk_states, initial,
            read_weight, write_plan, read_plan, scale, query_tile=16, return_edge_output=True,
        )
        reference = sparse_readout_vjp(
            grad_output, q, event_k, event_v_new, event_g_cumsum, chunk_states,
            initial, read_weight, write_plan, read_plan, scale,
        )
        candidate = owner_major_sparse_readout_vjp_query_tiles(
            grad_output, q, event_k, event_v_new, event_g_cumsum, chunk_states,
            initial, read_weight, write_plan, read_plan, scale, query_tile=16,
        )
        task_edges = read_plan.task_edge_ids.to(torch.long)
        task_query = read_plan.task_query_ids.to(torch.long)
        task_weights = read_weight.reshape(-1).index_select(0, task_edges).float()
        grad_tasks = grad_output.reshape(batch * args.length, heads, value_dim).index_select(0, task_query).float()
        response_tasks = candidate_edges / (task_weights[:, None, None] * scale)
        self_dread = torch.zeros_like(read_weight).reshape(-1)
        self_dread.index_add_(0, task_edges, (response_tasks * grad_tasks).sum(dim=(1, 2)) * scale)
    records = []
    all_passed = True
    for name, actual, expected in zip(
        ("dq", "devent_k", "devent_v", "devent_g", "dchunk", "dinitial", "dread"),
        candidate,
        reference,
    ):
        delta = (actual.float() - expected.float()).abs()
        reference_rms = expected.float().square().mean().sqrt().clamp_min(1e-6)
        relative_rms = delta.square().mean().sqrt() / reference_rms
        record = {
            "name": name,
            "max_abs": float(delta.max().item()),
            "rms": float(delta.square().mean().sqrt().item()),
            "relative_rms": float(relative_rms.item()),
            "finite": bool(torch.isfinite(actual.float()).all().item()),
        }
        records.append(record)
        all_passed = all_passed and record["finite"] and record["relative_rms"] < 3e-3
    result = {
        "run_id": f"refine_s_owner_vjp_parity_h20_{args.source_sha[:8]}_t{args.length}",
        "status": "passed_owner_vjp_parity" if all_passed else "failed_owner_vjp_parity",
        "source_sha": args.source_sha,
        "device": torch.cuda.get_device_name(0),
        "precision": "BF16 I/O with FP32 accumulation",
        "shape": {"length": args.length, "heads": heads, "key_dim": key_dim, "value_dim": value_dim, "experts": experts, "topk": topk, "chunk_size": chunk_size, "query_tile": 16},
        "initial_tasks": int(read_plan.owner_offsets[1].item()),
        "records": records,
        "dread_reference_head": reference[6].reshape(-1)[:32].float().tolist(),
        "dread_candidate_head": candidate[6].reshape(-1)[:32].float().tolist(),
        "dread_self_from_forward_head": self_dread[:32].float().tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"run_id": result["run_id"], "status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
