#!/usr/bin/env python3
"""Diagnostic correlation between S route occupancy and DDP step tails."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.distributed as dist

REPO = Path(__file__).resolve().parents[3]
PROFILE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(PROFILE_DIR))

import fla.layers.state_moe_static as state_moe_static_module  # noqa: E402
import fla.ops.state_moe.static_chunk as static_chunk_module  # noqa: E402
from benchmark_m1_kernel_convergence_h20 import (  # noqa: E402
    _profile_ddp_training,
    git_value,
    initialize_distributed,
    load_fineweb_batches,
    sha256_file,
)
from benchmark_s_aligned_full_model_h20 import SBackbone  # noqa: E402
from fla.ops.state_moe.sparse_plan import ReadPlan, WritePlan  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--data-root", default="/mnt/cephfs/akseli/fineweb-edu/sample/100BT")
    parser.add_argument("--tokenizer-root", default="/mnt/cephfs/akseli/tokenizer/TinyLlama_v1.1")
    parser.add_argument("--parquet", default="000_00000.parquet")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--measure-steps", type=int, default=3)
    parser.add_argument("--router-bias", action="store_true")
    args = parser.parse_args()
    rank, world_size, local_rank, distributed = initialize_distributed()
    if world_size != 8:
        raise ValueError(f"route diagnostic requires 8 ranks, got {world_size}")
    device = torch.device("cuda", local_rank)
    torch.manual_seed(3407)
    torch.cuda.manual_seed_all(3407)
    total_optimizer_steps = 1 + args.warmup_steps + args.measure_steps
    batches, data_meta = load_fineweb_batches(
        parquet_path=Path(args.data_root) / args.parquet,
        tokenizer_root=Path(args.tokenizer_root),
        row_start=rank * 128,
        sequence_count=total_optimizer_steps * 4,
        seq_len=4096,
        batch_size=1,
        device=device,
    )
    model = SBackbone(query_tile=16, router_bias=args.router_bias).to(device=device, dtype=torch.bfloat16).train()
    route_records: list[dict[str, int]] = []
    original = static_chunk_module.static_state_moe_write_only

    def wrapped(*positional, **keyword):
        write_idx = keyword["write_idx"] if "write_idx" in keyword else positional[5]
        read_idx = keyword["read_idx"] if "read_idx" in keyword else positional[6]
        read_weight = keyword["read_weight"] if "read_weight" in keyword else positional[7]
        num_experts = int(keyword.get("num_experts", 16))
        chunk_size = int(keyword.get("chunk_size", 64))
        write_plan = WritePlan.build(write_idx, num_experts, chunk_size)
        read_plan = ReadPlan.build(read_idx, read_weight, write_idx, write_plan)
        owner_counts = read_plan.owner_offsets[2:] - read_plan.owner_offsets[1:-1]
        expert_counts = write_plan.stream_counts.reshape(-1, num_experts).sum(dim=0).float()
        count_total = expert_counts.sum().clamp_min(1.0)
        write_e_eff = float((count_total.square() / expert_counts.square().sum().clamp_min(1.0)).item())
        write_max_share = float((expert_counts.max() / count_total).item())
        route_records.append({
            "call": len(route_records),
            "write_events": write_plan.num_events,
            "chunks": write_plan.num_chunks,
            "read_tasks": read_plan.num_tasks,
            "initial_tasks": int(read_plan.owner_offsets[1].item()),
            "max_owner_tasks": int(owner_counts.max().item()) if owner_counts.numel() else 0,
            "write_e_eff": write_e_eff,
            "write_max_share": write_max_share,
        })
        return original(*positional, **keyword)

    static_chunk_module.static_state_moe_write_only = wrapped
    state_moe_static_module.static_state_moe_write_only = wrapped
    profile = _profile_ddp_training(
        model,
        list(batches),
        rank=rank,
        world_size=world_size,
        distributed=distributed,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        grad_accumulation_steps=4,
        layer_mode=False,
    )
    gathered: list[object] = [None for _ in range(world_size)]
    if distributed:
        dist.all_gather_object(gathered, {"rank": rank, "routes": route_records, "profile": profile})
    else:
        gathered[0] = {"rank": rank, "routes": route_records, "profile": profile}
    if rank == 0:
        result = {
            "run_id": f"diagnose_s_tail_route_h20_{args.source_sha[:8]}",
            "status": "passed_route_tail_diagnostic",
            "source_sha": args.source_sha,
            "device": torch.cuda.get_device_name(device),
            "world_size": world_size,
            "data": data_meta,
            "rank_records": gathered,
            "source_file_sha256": {
                "fla/layers/state_moe_static.py": sha256_file(REPO / "fla/layers/state_moe_static.py"),
                "fla/ops/state_moe/static_chunk.py": sha256_file(REPO / "fla/ops/state_moe/static_chunk.py"),
                "iteration/state_moe_gdn_round1/profiling/diagnose_s_tail_route_h20.py": sha256_file(Path(__file__).resolve()),
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"run_id": result["run_id"], "status": result["status"], "output": str(args.output)}))
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
