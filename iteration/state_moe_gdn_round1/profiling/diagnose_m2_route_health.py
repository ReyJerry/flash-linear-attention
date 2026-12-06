#!/usr/bin/env python3
"""Collect sequence-level M2 route-health statistics on an aligned BF16 stack.

The entry point runs one real FineWeb-Edu sequence through a 24-layer,
hidden-1024 M2 backbone at T=4096, then backpropagates the standard shifted
next-token CE.  It records route metadata before any optimizer step, including
write/read distributions, effective expert capacity, state coupling, gate and
state-update ranges, and the router gradients produced by the same loss.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from fla.layers.state_moe_mom import StateMoEMoM
from fla.modules import GatedMLP


DEFAULT_DATA_ROOT = "/mnt/cephfs/akseli/fineweb-edu/sample/100BT"
DEFAULT_DATA_FILE = "000_00000.parquet"
DEFAULT_TOKENIZER_ROOT = "/mnt/cephfs/akseli/tokenizer/TinyLlama_v1.1"


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_value(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def load_fineweb_tokens(
    parquet_path: Path,
    tokenizer_root: Path,
    *,
    row_start: int,
    batch_size: int,
    sequence_length: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_root, local_files_only=True)
    parquet = pq.ParquetFile(parquet_path)
    required_tokens = batch_size * sequence_length
    token_stream: list[int] = []
    rows_seen = 0
    rows_used = 0
    for record_batch in parquet.iter_batches(columns=["text"], batch_size=32, use_threads=False):
        for text in record_batch.column("text").to_pylist():
            if rows_seen < row_start:
                rows_seen += 1
                continue
            token_stream.extend(
                tokenizer(text or "", add_special_tokens=False, return_attention_mask=False)["input_ids"]
            )
            rows_seen += 1
            rows_used += 1
            if len(token_stream) >= required_tokens:
                break
        if len(token_stream) >= required_tokens:
            break
    if len(token_stream) < required_tokens:
        raise RuntimeError(f"FineWeb shard has {len(token_stream)} tokens, need {required_tokens}")
    return torch.tensor(token_stream[:required_tokens], dtype=torch.long).reshape(batch_size, sequence_length), {
        "dataset": "FineWeb-Edu sample 100BT",
        "parquet_path": str(parquet_path),
        "parquet_rows_total": parquet.metadata.num_rows,
        "parquet_row_start": row_start,
        "parquet_rows_used": rows_used,
        "tokenizer_path": str(tokenizer_root),
        "tokenizer_name": tokenizer_root.name,
        "tokenizer_vocab_size": tokenizer.vocab_size,
    }


class M2DiagnosticBlock(nn.Module):
    def __init__(self, hidden_size: int, *, layer_idx: int, intermediate_size: int, **m2_kwargs):
        super().__init__()
        del layer_idx
        self.attn_norm = nn.RMSNorm(hidden_size, eps=1e-5)
        self.attn = StateMoEMoM(hidden_size=hidden_size, **m2_kwargs)
        self.mlp_norm = nn.RMSNorm(hidden_size, eps=1e-5)
        self.mlp = GatedMLP(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_act="swish",
            fuse_swiglu=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        attn_output = self.attn(
            self.attn_norm(hidden_states),
            return_route_metadata=True,
        )
        hidden_states = hidden_states + attn_output[0]
        hidden_states = hidden_states + self.mlp(self.mlp_norm(hidden_states))
        return hidden_states, attn_output[3]


class M2DiagnosticBackbone(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 32000,
        hidden_size: int = 1024,
        num_hidden_layers: int = 24,
        num_heads: int = 8,
        head_dim: int = 64,
        num_experts: int = 16,
        read_topk: int = 2,
        chunk_size: int = 64,
        intermediate_size: int = 2816,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                M2DiagnosticBlock(
                    hidden_size,
                    layer_idx=layer_idx,
                    intermediate_size=intermediate_size,
                    head_dim=head_dim,
                    num_heads=num_heads,
                    num_experts=num_experts,
                    read_topk=read_topk,
                    use_gate=True,
                    use_short_conv=True,
                    conv_size=4,
                    chunk_size=chunk_size,
                    include_write_in_read=True,
                    use_selected_write_gate=True,
                )
                for layer_idx in range(num_hidden_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(hidden_size, eps=1e-5)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        hidden_states = self.embed_tokens(input_ids)
        route_metadata = []
        for layer in self.layers:
            hidden_states, metadata = layer(hidden_states)
            route_metadata.append(metadata)
        logits = self.lm_head(self.final_norm(hidden_states))
        return logits, route_metadata


def effective_experts(probabilities: torch.Tensor) -> float:
    probabilities = probabilities.float()
    positive = probabilities[probabilities > 0]
    return float(torch.exp(-(positive * positive.log()).sum()).item())


def distribution(values: torch.Tensor, num_experts: int) -> tuple[list[int], list[float], float]:
    counts = torch.bincount(values.reshape(-1).long(), minlength=num_experts).cpu()
    probabilities = counts.float() / max(int(counts.sum().item()), 1)
    return counts.tolist(), probabilities.tolist(), effective_experts(probabilities)


def weighted_distribution(
    indices: torch.Tensor,
    weights: torch.Tensor,
    num_experts: int,
) -> tuple[list[float], float]:
    sums = torch.zeros(num_experts, device=indices.device, dtype=torch.float32)
    sums.scatter_add_(0, indices.reshape(-1).long(), weights.float().reshape(-1))
    probabilities = sums / sums.sum().clamp_min(1e-12)
    return probabilities.cpu().tolist(), effective_experts(probabilities)


def scalar_stats(value: torch.Tensor) -> dict[str, float]:
    value = value.float().detach()
    return {
        "min": float(value.min().item()),
        "mean": float(value.mean().item()),
        "max": float(value.max().item()),
        "std": float(value.std(unbiased=False).item()),
    }


def router_gradient_stats(layer: M2DiagnosticBlock) -> dict[str, Any]:
    gradient = layer.attn.router.weight.grad
    if gradient is None:
        return {"available": False, "finite": False}
    gradient = gradient.detach().float()
    per_expert = gradient.norm(dim=1)
    return {
        "available": True,
        "finite": bool(torch.isfinite(gradient).all().item()),
        "l2": float(gradient.norm().item()),
        "max_abs": float(gradient.abs().max().item()),
        "nonzero_expert_fraction": float((per_expert > 0).float().mean().item()),
        "per_expert_l2": per_expert.cpu().tolist(),
    }


def collect_layer_record(
    layer: M2DiagnosticBlock,
    metadata: dict[str, torch.Tensor],
    *,
    num_experts: int,
) -> dict[str, Any]:
    write_idx = metadata["write_idx"].detach()
    read_idx = metadata["read_idx"].detach()
    read_weight = metadata["read_weight"].detach()
    write_counts, write_fraction, write_e_eff = distribution(write_idx, num_experts)
    read_counts, read_fraction, read_e_eff = distribution(read_idx, num_experts)
    read_weight_fraction, weighted_read_e_eff = weighted_distribution(read_idx, read_weight, num_experts)
    write_in_read = (read_idx == write_idx.unsqueeze(-1)).any(dim=-1).float().mean()
    log_decay = metadata["log_decay"].detach().float()
    decay = log_decay.exp()
    return {
        "write_e_eff": write_e_eff,
        "read_e_eff": read_e_eff,
        "weighted_read_e_eff": weighted_read_e_eff,
        "write_counts": write_counts,
        "write_fraction": write_fraction,
        "read_counts": read_counts,
        "read_fraction": read_fraction,
        "read_weight_fraction": read_weight_fraction,
        "max_write_fraction": max(write_fraction),
        "write_in_read_fraction": float(write_in_read.item()),
        "write_gate": scalar_stats(metadata["write_gate"]),
        "beta_pre_gate": scalar_stats(metadata["beta_pre_gate"]),
        "beta": scalar_stats(metadata["beta"]),
        "log_decay": scalar_stats(log_decay),
        "decay": scalar_stats(decay),
        "router_gradient": router_gradient_stats(layer),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-source-root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path(DEFAULT_DATA_ROOT))
    parser.add_argument("--tokenizer-root", type=Path, default=Path(DEFAULT_TOKENIZER_ROOT))
    parser.add_argument("--row-start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--job-id")
    parser.add_argument("--test-job-id")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("M2 route-health diagnosis requires CUDA")
    if args.batch_size != 1 or args.sequence_length != 4096:
        raise ValueError("the aligned route-health entry point requires batch_size=1 and sequence_length=4096")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda", torch.cuda.current_device())
    input_ids, data_metadata = load_fineweb_tokens(
        args.data_root / DEFAULT_DATA_FILE,
        args.tokenizer_root,
        row_start=args.row_start,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
    )
    input_ids = input_ids.to(device=device)
    model = M2DiagnosticBackbone().to(device=device, dtype=torch.bfloat16)
    model.train()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits, route_metadata = model(input_ids)
        loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            input_ids[:, 1:].reshape(-1),
        )
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite CE loss {loss.detach().item()}")
    loss.backward()
    layer_records = [
        collect_layer_record(layer, metadata, num_experts=16)
        for layer, metadata in zip(model.layers, route_metadata, strict=True)
    ]
    output = {
        "schema_version": 1,
        "run_id": "refine_m2_sequence_route_health_20261206",
        "status": "passed",
        "formal_training": False,
        "long_training_started": False,
        "hardware": {
            "device": torch.cuda.get_device_name(device),
            "device_index": torch.cuda.current_device(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "shape": {
            "batch_size": args.batch_size,
            "sequence_length": args.sequence_length,
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "num_heads": 8,
            "head_dim": 64,
            "value_dim_per_head": 128,
            "num_experts": 16,
            "write_topk": 1,
            "read_topk": 2,
            "chunk_size": 64,
            "dtype": "BF16 mixed precision with FP32 route/state accumulation",
            "parameter_count": parameter_count,
        },
        "data": data_metadata,
        "objective": {
            "loss": "standard shifted next-token cross entropy",
            "loss_value": float(loss.detach().float().item()),
            "router_gradient_source": "loss.backward() before any optimizer step",
        },
        "execution": {
            "nicedata_job_id": args.job_id,
            "test_job_id": args.test_job_id,
            "optimizer_step": False,
        },
        "layers": layer_records,
        "provenance": {
            "controller_git_sha": git_value(args.runtime_source_root, "rev-parse", "HEAD"),
            "controller_git_branch": git_value(args.runtime_source_root, "rev-parse", "--abbrev-ref", "HEAD"),
            "runtime_source_root": str(args.runtime_source_root),
            "source_sha256": {
                "fla/layers/state_moe_mom.py": sha256_file(args.runtime_source_root / "fla/layers/state_moe_mom.py"),
                "fla/ops/state_moe/mom.py": sha256_file(args.runtime_source_root / "fla/ops/state_moe/mom.py"),
                "iteration/state_moe_gdn_round1/profiling/diagnose_m2_route_health.py": sha256_file(Path(__file__).resolve()),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "loss": output["objective"]["loss_value"], "layers": len(layer_records)}))


if __name__ == "__main__":
    main()

