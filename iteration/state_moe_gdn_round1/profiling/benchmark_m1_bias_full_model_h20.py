#!/usr/bin/env python3
"""Aligned M1 full-model smoke for the loss-free router-bias variant."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


REPO = Path(__file__).resolve().parents[3]
PROFILE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(PROFILE_DIR))

from benchmark_m1_kernel_convergence_h20 import (  # noqa: E402
    M1Backbone,
    _profile_ddp_training,
    initialize_distributed,
    load_fineweb_batches,
    route_health_snapshot,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-source-root", type=Path, default=REPO)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--data-root", default="/mnt/cephfs/akseli/fineweb-edu/sample/100BT")
    parser.add_argument("--tokenizer-root", default="/mnt/cephfs/akseli/tokenizer/TinyLlama_v1.1")
    parser.add_argument("--parquet", default="000_00000.parquet")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--measure-steps", type=int, default=3)
    parser.add_argument("--router-bias-update-interval", type=int, default=4)
    args = parser.parse_args()

    rank, world_size, local_rank, distributed = initialize_distributed()
    if world_size != 8:
        raise ValueError(f"M1 bias profile requires exactly 8 ranks, got {world_size}")
    device = torch.device("cuda", local_rank)
    torch.manual_seed(3407)
    torch.cuda.manual_seed_all(3407)
    total_steps = 1 + args.warmup_steps + args.measure_steps
    batches, data_meta = load_fineweb_batches(
        parquet_path=Path(args.data_root) / args.parquet,
        tokenizer_root=Path(args.tokenizer_root),
        row_start=rank * 128,
        sequence_count=total_steps * 4,
        seq_len=4096,
        batch_size=1,
        device=device,
    )
    model = M1Backbone(
        write_gate_mode="softmax_top1",
        router_bias_enabled=True,
        router_bias_step=0.05,
        router_bias_momentum=0.9,
        router_bias_max=2.0,
            router_bias_update_interval=args.router_bias_update_interval,
    ).to(device=device, dtype=torch.bfloat16).train()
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
    if rank == 0:
        profile["route_health_after_profile"] = route_health_snapshot(model, batches[0])
        result = {
            "run_id": f"refine_m1_bias_full_model_h20_{args.source_sha[:8]}",
            "variant": "M1 strict softmax_top1 loss-free EMA router bias aligned full-model smoke",
            "status": "passed_aligned_full_model_smoke",
            "formal_training": False,
            "source_sha": args.source_sha,
            "hardware": {"device": torch.cuda.get_device_name(device), "world_size": world_size, "backend": "nccl"},
            "shape": {"hidden_size": 1024, "layers": 24, "sequence_length": 4096, "heads": 8, "key_dim": 64, "value_dim": 128, "experts": 16, "write_topk": 1, "read_topk": 1, "chunk_size": 64, "dtype": "BF16 with FP32 accumulation"},
            "training_contract": {"global_batch_tokens": 131072, "gradient_accumulation_steps": 4, "micro_batch_size_per_rank": 1, "optimizer": "AdamW(fused=True)", "router_gate": "softmax_top1", "router_bias_enabled": True, "router_bias_step": 0.05, "router_bias_momentum": 0.9, "router_bias_max": 2.0, "router_bias_update_interval": args.router_bias_update_interval},
            "baseline": {"name": "G64 warmed 8xH20", "global_tokens_per_second": 258801.68, "p50_seconds": 0.506457},
            "data": data_meta,
            "profile": profile,
            "provenance": {"runtime_source_root": str(args.runtime_source_root), "source_sha": args.source_sha, "source_file_sha256": {"fla/layers/state_moe_mom.py": sha256_file(args.runtime_source_root / "fla/layers/state_moe_mom.py"), "iteration/state_moe_gdn_round1/profiling/benchmark_m1_bias_full_model_h20.py": sha256_file(Path(__file__).resolve())}},
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"run_id": result["run_id"], "status": result["status"], "output": str(args.output)}))
    if distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
