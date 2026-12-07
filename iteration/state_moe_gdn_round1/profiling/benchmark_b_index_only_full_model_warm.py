#!/usr/bin/env python3
"""Warmed 340M BF16 full-model benchmark for B index-only routing.

This entry point mirrors the G64 FineWeb benchmark contract.  It builds the
24-layer causal language model in this file so the benchmark exercises the
real ``StateMoEBoundary(index_only_scan=True)`` path, rather than a stacked
operator or a synthetic layer loop.  The first optimizer step is reported as
cold/JIT time, and only the final warmed optimizer steps contribute to P50,
P90, and throughput.

The script is intentionally limited to a short benchmark window.  It does
not start a long training run or change any model or operator source.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import statistics
import time
import traceback
from datetime import timedelta
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from transformers import AutoTokenizer

from fla.layers.state_moe_boundary import StateMoEBoundary
from fla.modules import GatedMLP, RMSNorm


DEFAULT_DATA_ROOT = "/mnt/cephfs/akseli/fineweb-edu/sample/100BT"
DEFAULT_TOKENIZER_ROOT = "/mnt/cephfs/akseli/tokenizer/TinyLlama_v1.1"
DEFAULT_RUNTIME_SOURCE_ROOT = "/workspace/flash-linear-attention"
RUN_ID = "refine_b_index_only_full_model_warm_20261206"


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class BoundaryBlock(nn.Module):
    """Pre-norm residual block with the B State MoE mixer."""

    def __init__(self, hidden_size: int, layer_idx: int, *, use_checkpoint: bool = True) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(hidden_size, eps=1e-6)
        self.attn = StateMoEBoundary(
            hidden_size=hidden_size,
            head_dim=64,
            num_heads=8,
            num_experts=16,
            read_topk=2,
            index_dim=4,
            refresh_interval=64,
            kernel_tile_size=64,
            use_gate=True,
            use_short_conv=True,
            conv_size=4,
            norm_eps=1e-6,
            residual_scale=1.0,
            write_gate_mode="softmax_top1",
            index_only_scan=True,
            use_checkpoint=use_checkpoint,
        )
        self.mlp_norm = RMSNorm(hidden_size, eps=1e-6)
        self.mlp = GatedMLP(
            hidden_size=hidden_size,
            hidden_ratio=4,
            intermediate_size=None,
            hidden_act="swish",
            fuse_swiglu=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        normalized = self.attn_norm(hidden_states)
        mixed, _, _ = self.attn(
            hidden_states=normalized,
            use_cache=False,
            output_attentions=False,
        )
        hidden_states = residual + mixed
        residual = hidden_states
        hidden_states = self.mlp_norm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class BoundaryIndexOnlyForCausalLM(nn.Module):
    """The aligned 24-layer, 340M benchmark model for candidate B."""

    def __init__(
        self,
        *,
        vocab_size: int = 32000,
        hidden_size: int = 1024,
        num_hidden_layers: int = 24,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.embeddings = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [BoundaryBlock(hidden_size, layer_idx, use_checkpoint=use_checkpoint) for layer_idx in range(num_hidden_layers)]
        )
        self.norm = RMSNorm(hidden_size, eps=1e-6)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = self.embeddings(input_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        hidden_states = self.norm(hidden_states)
        if labels is None:
            return hidden_states
        logits = self.lm_head(hidden_states)
        return F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1),
        )


def initialize_distributed() -> tuple[int, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("B full-model benchmark requires CUDA")
    torch.cuda.set_device(local_rank)
    distributed = world_size > 1
    if distributed:
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(seconds=180),
        )
    return rank, world_size, local_rank, distributed


def load_fineweb_batches(
    *,
    parquet_path: Path,
    tokenizer_root: Path,
    row_start: int,
    sequence_count: int,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_root, local_files_only=True)
    parquet = pq.ParquetFile(parquet_path)
    required_tokens = sequence_count * batch_size * seq_len
    token_stream: list[int] = []
    rows_seen = 0
    rows_used = 0

    for record_batch in parquet.iter_batches(columns=["text"], batch_size=32, use_threads=False):
        texts = record_batch.column("text").to_pylist()
        for text in texts:
            if rows_seen < row_start:
                rows_seen += 1
                continue
            encoded = tokenizer(
                text or "",
                add_special_tokens=False,
                return_attention_mask=False,
            )["input_ids"]
            token_stream.extend(encoded)
            rows_seen += 1
            rows_used += 1
            if len(token_stream) >= required_tokens:
                break
        if len(token_stream) >= required_tokens:
            break

    if len(token_stream) < required_tokens:
        raise RuntimeError(
            f"FineWeb shard did not provide enough tokens: need {required_tokens}, got {len(token_stream)}"
        )

    flat = torch.tensor(token_stream[:required_tokens], dtype=torch.long)
    batches = flat.reshape(sequence_count, batch_size, seq_len).to(device=device, non_blocking=False)
    metadata = {
        "parquet_rows_total": parquet.metadata.num_rows,
        "parquet_row_start": row_start,
        "parquet_rows_used": rows_used,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_name": tokenizer_root.name,
        "pretokenized_sequences_per_rank": sequence_count,
        "pretokenized_tokens_per_rank": required_tokens,
    }
    return [batch for batch in batches], metadata


def source_metadata(runtime_source_root: Path, args: argparse.Namespace) -> dict[str, Any]:
    selected_files = [
        "fla/layers/state_moe_boundary.py",
        "fla/layers/state_moe_backbone.py",
        "fla/ops/state_moe/boundary.py",
        "fla/ops/state_moe/boundary_index_only.py",
        "fla/modules/causal_conv1d.py",
        "fla/modules/mlp.py",
        "fla/modules/norm.py",
    ]
    return {
        "controller_git_sha": args.controller_sha,
        "controller_git_branch": args.controller_branch,
        "controller_git_dirty_at_launch": False,
        "benchmark_script_sha256": args.script_sha256,
        "runtime_source_root": str(runtime_source_root),
        "runtime_source_commit_file": (
            (runtime_source_root / ".fla-source-commit").read_text(encoding="utf-8").strip()
            if (runtime_source_root / ".fla-source-commit").is_file()
            else None
        ),
        "runtime_selected_file_sha256": {
            relative: file_sha256(runtime_source_root / relative)
            for relative in selected_files
        },
        "runtime_source_note": (
            "The NiceData image exposes the B source tree without a .git directory. "
            "Selected-file hashes are recorded for exact runtime provenance."
        ),
    }


def run_optimizer_step(
    model: nn.Module,
    optimizer: AdamW,
    batches: list[torch.Tensor],
    first_batch: int,
    grad_accumulation_steps: int,
    distributed: bool,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    last_loss = 0.0
    for micro_idx in range(grad_accumulation_steps):
        sync_context = (
            model.no_sync()
            if distributed and micro_idx + 1 < grad_accumulation_steps
            else contextlib.nullcontext()
        )
        with sync_context:
            input_ids = batches[first_batch + micro_idx]
            loss = model(input_ids, labels=input_ids)
            loss = loss / grad_accumulation_steps
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss: {loss.detach().item()}")
            loss.backward()
            last_loss = float(loss.detach().item() * grad_accumulation_steps)
    optimizer.step()
    return last_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=os.environ.get("FINEWEB_EDU_ROOT", DEFAULT_DATA_ROOT))
    parser.add_argument("--parquet", default="000_00000.parquet")
    parser.add_argument(
        "--tokenizer-root",
        default=os.environ.get("FINEWEB_TOKENIZER_ROOT", DEFAULT_TOKENIZER_ROOT),
    )
    parser.add_argument("--runtime-source-root", default=DEFAULT_RUNTIME_SOURCE_ROOT)
    parser.add_argument("--batch-size-per-rank", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--grad-accumulation-steps", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measure-steps", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument(
        "--diagnostic-ddp",
        action="store_true",
        help="run exactly two optimizer steps with find_unused_parameters=True and no static graph",
    )
    parser.add_argument(
        "--dynamic-ddp",
        action="store_true",
        help="run the full warm profile with find_unused_parameters=False and static_graph=False",
    )
    parser.add_argument("--no-activation-checkpoint", action="store_true")
    parser.add_argument("--controller-sha", required=True)
    parser.add_argument("--controller-branch", default="research/state_moe_gdn_round1")
    parser.add_argument("--script-sha256", required=True)
    return parser.parse_args()


def write_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def failure_record(
    args: argparse.Namespace,
    error: BaseException,
    *,
    rank: int | None = None,
    world_size: int | None = None,
    local_rank: int | None = None,
    parameter_count: int | None = None,
) -> dict[str, Any]:
    global_batch_tokens = (
        world_size * args.batch_size_per_rank * args.seq_len * args.grad_accumulation_steps
        if world_size is not None
        else None
    )
    return {
        "schema_version": 1,
        "run_id": args.run_id,
        "variant": "B_boundary_index_only_full_model_warm",
        "status": "failed_full_model_benchmark",
        "failure": {
            "type": type(error).__name__,
            "message": str(error),
            "rank": rank,
            "traceback": traceback.format_exc(limit=40),
        },
        "hardware": torch.cuda.get_device_name(torch.cuda.current_device()) if torch.cuda.is_available() else None,
        "topology": {
            "world_size": world_size,
            "local_rank": local_rank,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "distributed_backend": "nccl" if world_size and world_size > 1 else None,
            "ddp_find_unused_parameters": True if args.diagnostic_ddp and world_size and world_size > 1 else False if world_size and world_size > 1 else None,
            "ddp_static_graph": False if args.diagnostic_ddp and world_size and world_size > 1 else True if world_size and world_size > 1 else None,
        },
        "model": {
            "parameters": parameter_count,
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "num_heads": 8,
            "head_dim": 64,
            "value_head_dim": 128,
            "index_only_scan": True,
            "write_gate_mode": "softmax_top1",
            "num_experts": 16,
            "read_topk": 2,
        },
        "training_contract": {
            "context_length": args.seq_len,
            "micro_batch_size_per_rank": args.batch_size_per_rank,
            "gradient_accumulation_steps": args.grad_accumulation_steps,
            "global_batch_tokens": global_batch_tokens,
            "benchmark_mode": "bounded_ddp_reducer_diagnosis" if args.diagnostic_ddp else "full_model_warm",
            "dtype": "bfloat16",
            "dataset": "FineWeb-Edu sample 100BT",
            "parquet": args.parquet,
        },
        "timing": {
            "cold_step_seconds": None,
            "steady_state_p50_seconds": None,
            "steady_state_p90_seconds": None,
            "steady_state_global_tokens_per_second": None,
            "accepted_throughput_result": False,
        },
        "provenance": {
            "controller_git_sha": args.controller_sha,
            "controller_git_branch": args.controller_branch,
            "benchmark_script_sha256": args.script_sha256,
            "runtime_source_root": args.runtime_source_root,
        },
    }


def main() -> None:
    args = parse_args()
    if args.diagnostic_ddp and args.dynamic_ddp:
        raise ValueError("diagnostic-ddp and dynamic-ddp are mutually exclusive")
    if args.seq_len != 4096:
        raise ValueError("the B refinement benchmark is fixed at seq_len=4096")
    if args.batch_size_per_rank != 1:
        raise ValueError("the B refinement benchmark is fixed at batch_size_per_rank=1")
    if args.grad_accumulation_steps != 4:
        raise ValueError("the B refinement benchmark is fixed at grad_accumulation_steps=4")
    if args.diagnostic_ddp:
        if args.warmup_steps < 0 or args.measure_steps < 1:
            raise ValueError("diagnostic mode requires at least one measured step")
    elif args.warmup_steps < 1 or args.measure_steps < 2:
        raise ValueError("use at least one warmup step and two steady-state samples")

    rank: int | None = None
    world_size: int | None = None
    local_rank: int | None = None
    parameter_count: int | None = None
    distributed = False
    try:
        rank, world_size, local_rank, distributed = initialize_distributed()
        device = torch.device("cuda", local_rank)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        total_optimizer_steps = 1 + args.warmup_steps + args.measure_steps
        sequences_per_rank = total_optimizer_steps * args.grad_accumulation_steps * args.batch_size_per_rank
        parquet_path = Path(args.data_root) / args.parquet
        tokenizer_root = Path(args.tokenizer_root)
        batches, data_meta = load_fineweb_batches(
            parquet_path=parquet_path,
            tokenizer_root=tokenizer_root,
            row_start=rank * 128,
            sequence_count=sequences_per_rank,
            seq_len=args.seq_len,
            batch_size=args.batch_size_per_rank,
            device=device,
        )

        model = BoundaryIndexOnlyForCausalLM(
            use_checkpoint=not args.no_activation_checkpoint
        ).to(device=device, dtype=torch.bfloat16)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        find_unused_parameters = bool(args.diagnostic_ddp)
        static_graph = not args.diagnostic_ddp and not args.dynamic_ddp
        if distributed:
            model = DistributedDataParallel(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=find_unused_parameters,
                static_graph=static_graph,
            )
        optimizer = AdamW(
            model.parameters(),
            lr=3e-4,
            betas=(0.9, 0.95),
            weight_decay=0.1,
            fused=True,
        )
        torch.cuda.reset_peak_memory_stats(device)
        if distributed:
            dist.barrier()
        torch.cuda.synchronize(device)

        step_times: list[float] = []
        warmup_times: list[float] = []
        loss_values: list[float] = []
        batch_cursor = 0

        start = time.perf_counter()
        loss_values.append(
            run_optimizer_step(
                model,
                optimizer,
                batches,
                batch_cursor,
                args.grad_accumulation_steps,
                distributed,
            )
        )
        torch.cuda.synchronize(device)
        cold_seconds = time.perf_counter() - start
        batch_cursor += args.grad_accumulation_steps

        for _ in range(args.warmup_steps):
            start = time.perf_counter()
            loss_values.append(
                run_optimizer_step(
                    model,
                    optimizer,
                    batches,
                    batch_cursor,
                    args.grad_accumulation_steps,
                    distributed,
                )
            )
            torch.cuda.synchronize(device)
            warmup_times.append(time.perf_counter() - start)
            batch_cursor += args.grad_accumulation_steps

        if distributed:
            dist.barrier()
        for _ in range(args.measure_steps):
            start = time.perf_counter()
            loss_values.append(
                run_optimizer_step(
                    model,
                    optimizer,
                    batches,
                    batch_cursor,
                    args.grad_accumulation_steps,
                    distributed,
                )
            )
            torch.cuda.synchronize(device)
            step_times.append(time.perf_counter() - start)
            batch_cursor += args.grad_accumulation_steps

        peak_allocated = torch.tensor(torch.cuda.max_memory_allocated(device), dtype=torch.float64, device=device)
        peak_reserved = torch.tensor(torch.cuda.max_memory_reserved(device), dtype=torch.float64, device=device)
        if distributed:
            dist.all_reduce(peak_allocated, op=dist.ReduceOp.MAX)
            dist.all_reduce(peak_reserved, op=dist.ReduceOp.MAX)

        record: dict[str, Any] = {
            "schema_version": 1,
            "run_id": args.run_id,
            "variant": "B_boundary_index_only_full_model_warm",
            "status": (
                "safety_only_pass_find_unused_parameters"
                if args.diagnostic_ddp and rank == 0
                else "passed_dynamic_ddp_profile"
                if args.dynamic_ddp and rank == 0
                else "passed"
                if rank == 0
                else "worker"
            ),
            "hardware": torch.cuda.get_device_name(device),
            "topology": {
                "world_size": world_size,
                "local_rank": local_rank,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "distributed_backend": "nccl" if distributed else None,
                "ddp_find_unused_parameters": find_unused_parameters if distributed else None,
                "ddp_static_graph": static_graph if distributed else None,
                "activation_checkpoint": not args.no_activation_checkpoint,
            },
            "model": {
                "parameters": parameter_count,
                "hidden_size": 1024,
                "num_hidden_layers": 24,
                "num_heads": 8,
                "head_dim": 64,
                "value_head_dim": 128,
                "dtype": "bfloat16",
                "index_only_scan": True,
                "write_gate_mode": "softmax_top1",
                "num_experts": 16,
                "read_topk": 2,
                "index_dim": 4,
                "refresh_interval": 64,
                "kernel_tile_size": 64,
            },
            "data": {
                "dataset": "FineWeb-Edu sample 100BT",
                "root": str(Path(args.data_root)),
                "parquet": str(parquet_path),
                "parquet_size_bytes": parquet_path.stat().st_size,
                "parquet_mtime_ns": parquet_path.stat().st_mtime_ns,
                "tokenizer_root": str(tokenizer_root),
                "tokenizer_config_sha256": file_sha256(tokenizer_root / "tokenizer_config.json"),
                **data_meta,
            },
            "training_contract": {
                "context_length": args.seq_len,
                "micro_batch_size_per_rank": args.batch_size_per_rank,
                "gradient_accumulation_steps": args.grad_accumulation_steps,
                "global_batch_tokens": world_size * args.batch_size_per_rank * args.seq_len * args.grad_accumulation_steps,
                "benchmark_mode": "bounded_ddp_reducer_diagnosis" if args.diagnostic_ddp else "dynamic_ddp_profile" if args.dynamic_ddp else "full_model_warm",
                "formal_training": not args.diagnostic_ddp,
                "optimizer": "AdamW(fused=True)",
                "lr": 3e-4,
                "betas": [0.9, 0.95],
                "weight_decay": 0.1,
                "seed": args.seed,
            },
            "timing": {
                "cold_step_seconds": cold_seconds if rank == 0 else None,
                "cold_step_includes_first_use_jit_or_autotune": True,
                "warmup_steps_excluded_from_steady_state": args.warmup_steps,
                "steady_state_steps": args.measure_steps,
                "steady_state_step_seconds": step_times if rank == 0 else [],
                "steady_state_p50_seconds": statistics.median(step_times) if rank == 0 else None,
                "steady_state_p90_seconds": percentile(step_times, 0.90) if rank == 0 else None,
                "steady_state_global_tokens_per_second": (
                    (world_size * args.batch_size_per_rank * args.seq_len * args.grad_accumulation_steps)
                    / statistics.median(step_times)
                    if rank == 0
                    else None
                ),
                "steady_state_global_tokens_per_second_samples": (
                    [
                        (world_size * args.batch_size_per_rank * args.seq_len * args.grad_accumulation_steps) / value
                        for value in step_times
                    ]
                    if rank == 0
                    else []
                ),
                "warmup_step_seconds": warmup_times if rank == 0 else [],
                "accepted_throughput_result": not args.diagnostic_ddp,
                "interpretation": (
                    "two optimizer steps only, find_unused_parameters=True overhead included, safety evidence only"
                    if args.diagnostic_ddp
                    else "find_unused_parameters=False and static_graph=False"
                    if args.dynamic_ddp
                    else "cold/JIT excluded from steady-state"
                ),
            },
            "loss": {
                "finite": all(torch.isfinite(torch.tensor(value)) for value in loss_values),
                "cold_step": loss_values[0],
                "last_step": loss_values[-1],
                "all_steps": loss_values if rank == 0 else [],
            },
            "memory": {
                "peak_allocated_gib_max_rank": float(peak_allocated.item() / 2**30),
                "peak_reserved_gib_max_rank": float(peak_reserved.item() / 2**30),
            },
            "provenance": source_metadata(Path(args.runtime_source_root), args),
        }

        if rank == 0:
            write_record(args.output, record)
            print(json.dumps(record, sort_keys=True))

        if distributed:
            dist.destroy_process_group()
    except BaseException as error:
        if rank in (None, 0):
            write_record(
                args.output,
                failure_record(
                    args,
                    error,
                    rank=rank,
                    world_size=world_size,
                    local_rank=local_rank,
                    parameter_count=parameter_count,
                ),
            )
        raise


if __name__ == "__main__":
    main()
