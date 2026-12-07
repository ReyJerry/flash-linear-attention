#!/usr/bin/env python3
"""Run a bounded 25M-token M2 BF16 route-health probe on 8 H20 GPUs."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW


REPO = Path(__file__).resolve().parents[3]
PROFILE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(PROFILE_DIR))

from benchmark_m1_kernel_convergence_h20 import (  # noqa: E402
    initialize_distributed,
    load_fineweb_batches,
    route_health_snapshot,
    sha256_file,
)
from benchmark_m2_aligned_full_model_h20 import M2Backbone  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-source-root", type=Path, default=REPO)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--data-root", default="/mnt/cephfs/akseli/fineweb-edu/sample/100BT")
    parser.add_argument("--tokenizer-root", default="/mnt/cephfs/akseli/tokenizer/TinyLlama_v1.1")
    parser.add_argument("--parquet", default="000_00000.parquet")
    parser.add_argument("--optimizer-steps", type=int, default=191)
    parser.add_argument("--router-bias-enabled", action="store_true")
    parser.add_argument("--router-bias-step", type=float, default=0.05)
    parser.add_argument("--router-bias-momentum", type=float, default=0.9)
    parser.add_argument("--router-bias-max", type=float, default=2.0)
    parser.add_argument("--router-bias-update-interval", type=int, default=1)
    args = parser.parse_args()

    rank, world_size, local_rank, distributed = initialize_distributed()
    if world_size != 8 or not distributed:
        raise ValueError(f"M2 route probe requires 8 DDP ranks, got {world_size}")
    device = torch.device("cuda", local_rank)
    torch.manual_seed(3407)
    torch.cuda.manual_seed_all(3407)
    grad_accumulation_steps = 4
    batches, data_meta = load_fineweb_batches(
        parquet_path=Path(args.data_root) / args.parquet,
        tokenizer_root=Path(args.tokenizer_root),
        row_start=rank * 128,
        sequence_count=args.optimizer_steps * grad_accumulation_steps,
        seq_len=4096,
        batch_size=1,
        device=device,
    )
    model = M2Backbone(
        router_bias_enabled=args.router_bias_enabled,
        router_bias_step=args.router_bias_step,
        router_bias_momentum=args.router_bias_momentum,
        router_bias_max=args.router_bias_max,
        router_bias_update_interval=args.router_bias_update_interval,
    ).to(device=device, dtype=torch.bfloat16).train()
    wrapped = DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    optimizer = AdamW(wrapped.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

    checkpoints: list[dict[str, object]] = []
    if rank == 0:
        checkpoints.append({"tokens": 0, "route_health": route_health_snapshot(wrapped, batches[0])})
    losses: list[float] = []
    for step in range(args.optimizer_steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(grad_accumulation_steps):
            sync_context = wrapped.no_sync() if micro < grad_accumulation_steps - 1 else contextlib.nullcontext()
            with sync_context:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = wrapped(batches[step * grad_accumulation_steps + micro])
                    loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), batches[step * grad_accumulation_steps + micro][:, 1:].reshape(-1)) / grad_accumulation_steps
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite M2 loss {loss.detach().item()}")
                loss.backward()
                step_loss = float((loss.detach() * grad_accumulation_steps).item())
        optimizer.step()
        losses.append(step_loss)
        if rank == 0 and (step + 1) % 25 == 0:
            print(json.dumps({"step": step + 1, "tokens": (step + 1) * 131072, "loss": step_loss}), flush=True)
    torch.cuda.synchronize()
    if rank == 0:
        checkpoints.append({"tokens": args.optimizer_steps * 131072, "route_health": route_health_snapshot(wrapped, batches[0])})
        result = {
            "run_id": f"refine_m2_route_health_25m_h20_{args.source_sha[:8]}",
            "status": "passed_m2_route_health_25m_probe",
            "formal_training": False,
            "source_sha": args.source_sha,
            "hardware": {"device": torch.cuda.get_device_name(device), "world_size": world_size, "backend": "nccl"},
            "precision": "BF16 model and inputs with official GDN FP32 accumulation",
            "shape": {"hidden_size": 1024, "layers": 24, "sequence_length": 4096, "heads": 8, "key_dim": 64, "value_dim": 128, "experts": 16, "write_topk": 1, "read_topk": 2, "chunk_size": 64},
            "training_contract": {"global_batch_tokens": 131072, "gradient_accumulation_steps": 4, "micro_batch_size_per_rank": 1, "optimizer": "AdamW(fused=True)", "lr": 3e-4, "betas": [0.9, 0.95], "weight_decay": 0.1, "seed": 3407, "route_mode": "m2", "include_write_in_read": True, "selected_write_gate": True, "router_bias_enabled": args.router_bias_enabled, "router_bias_step": args.router_bias_step, "router_bias_momentum": args.router_bias_momentum, "router_bias_max": args.router_bias_max, "router_bias_update_interval": args.router_bias_update_interval},
            "data": data_meta,
            "optimizer_steps": args.optimizer_steps,
            "effective_tokens": args.optimizer_steps * 131072,
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "loss_samples_every_25_steps": losses[24::25],
            "checkpoints": checkpoints,
            "provenance": {"runtime_source_root": str(args.runtime_source_root), "source_sha": args.source_sha, "source_file_sha256": {"fla/layers/state_moe_mom.py": sha256_file(args.runtime_source_root / "fla/layers/state_moe_mom.py"), "fla/ops/state_moe/mom.py": sha256_file(args.runtime_source_root / "fla/ops/state_moe/mom.py"), "iteration/state_moe_gdn_round1/profiling/train_m2_route_health_h20.py": sha256_file(Path(__file__).resolve())}},
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"run_id": result["run_id"], "status": result["status"], "output": str(args.output)}))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
