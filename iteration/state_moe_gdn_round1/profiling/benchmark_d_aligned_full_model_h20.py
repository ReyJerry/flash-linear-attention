#!/usr/bin/env python3
"""Aligned 8-GPU D full-model smoke using the current Triton layer path."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


REPO = Path(__file__).resolve().parents[3]
PROFILE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(PROFILE_DIR))

from benchmark_m1_kernel_convergence_h20 import (  # noqa: E402
    _profile_ddp_training,
    git_value,
    initialize_distributed,
    load_fineweb_batches,
    sha256_file,
)
from fla.layers.state_moe_exact import ExactProjectedStateRouting  # noqa: E402
from fla.modules import GatedMLP  # noqa: E402


class DBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(1024, eps=1e-5)
        self.attn = ExactProjectedStateRouting(
            hidden_size=1024,
            num_heads=8,
            head_dim=64,
            value_dim=128,
            num_experts=16,
            read_topk=2,
            index_dim=4,
            chunk_size=64,
            use_short_conv=True,
            conv_size=4,
            use_output_gate=True,
            residual_scale=1.0,
            ablation_mode="aligned",
            use_triton_transition=True,
        )
        self.mlp_norm = nn.RMSNorm(1024, eps=1e-5)
        self.mlp = GatedMLP(
            hidden_size=1024,
            intermediate_size=2816,
            hidden_act="swish",
            fuse_swiglu=False,
        )

    def _forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = self.attn(self.attn_norm(hidden_states), use_checkpoint=True)
        hidden_states = hidden_states + output
        return hidden_states + self.mlp(self.mlp_norm(hidden_states))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return checkpoint(self._forward, hidden_states, use_reentrant=False)


class DBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32000, 1024)
        self.layers = nn.ModuleList([DBlock() for _ in range(24)])
        self.final_norm = nn.RMSNorm(1024, eps=1e-5)
        self.lm_head = nn.Linear(1024, 32000, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return self.lm_head(self.final_norm(hidden_states))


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
    args = parser.parse_args()

    rank, world_size, local_rank, distributed = initialize_distributed()
    if world_size != 8:
        raise ValueError(f"D aligned smoke requires exactly 8 ranks, got {world_size}")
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
    model = DBackbone().to(device=device, dtype=torch.bfloat16).train()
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
        record = {
            "run_id": f"refine_d_aligned_full_model_h20_{args.source_sha[:8]}",
            "variant": "D exact projected-state aligned 340M-shaped full-model smoke",
            "status": "passed_aligned_full_model_smoke" if profile["status"] == "passed" else "failed_aligned_full_model_smoke",
            "formal_training": False,
            "source_sha": args.source_sha,
            "hardware": {"device": torch.cuda.get_device_name(device), "world_size": world_size, "backend": "nccl"},
            "shape": {
                "hidden_size": 1024,
                "layers": 24,
                "sequence_length": 4096,
                "heads": 8,
                "key_dim": 64,
                "value_dim": 128,
                "experts": 16,
                "read_topk": 2,
                "index_dim": 4,
                "chunk_size": 64,
                "dtype": "BF16 with FP32 accumulation",
            },
            "training_contract": {
                "global_batch_tokens": 131072,
                "gradient_accumulation_steps": 4,
                "micro_batch_size_per_rank": 1,
                "optimizer": "AdamW(fused=True)",
                "activation_checkpoint": "non-reentrant D layer checkpoint plus internal D chunk checkpoint",
            },
            "routing_contract": {
                "route": "exact projected-state scalar routing",
                "transition": "Triton transition-first with selected-state replay",
                "reference_backward_fallback": False,
                "fp64": False,
            },
            "baseline": {"name": "G64 warmed 8xH20", "global_tokens_per_second": 258801.68, "p50_seconds": 0.506457},
            "data": data_meta,
            "profile": profile,
            "route_health": {"status": "not_measured", "scope": "full-model smoke route snapshot not included in timing"},
            "provenance": {
                "controller_git_sha": git_value(args.runtime_source_root, "rev-parse", "HEAD"),
                "source_sha": args.source_sha,
                "source_file_sha256": {
                    "fla/layers/state_moe_exact.py": sha256_file(args.runtime_source_root / "fla/layers/state_moe_exact.py"),
                    "fla/ops/state_moe/exact.py": sha256_file(args.runtime_source_root / "fla/ops/state_moe/exact.py"),
                    "iteration/state_moe_gdn_round1/profiling/benchmark_d_aligned_full_model_h20.py": sha256_file(Path(__file__).resolve()),
                },
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps({"run_id": record["run_id"], "status": record["status"], "output": str(args.output)}))
    if distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
