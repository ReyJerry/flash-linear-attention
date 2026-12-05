#!/usr/bin/env python3
"""Reproducible warmed full-model benchmark for the ordinary G64 GDN control.

The benchmark deliberately keeps the first optimizer step separate from the
steady-state samples. The first step is the cold/JIT observation. A bounded
warmup follows it, and only the final optimizer-step samples are used for P50,
P90, and throughput. FineWeb-Edu tokenization and GPU transfer happen before
the timed region.

Run this entry with ``torchrun`` on the fixed eight-H20 topology. It does not
modify model or operator code and it does not train past the requested short
benchmark window.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from transformers import AutoTokenizer
from transformers.optimization import get_cosine_schedule_with_warmup

from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetForCausalLM


DEFAULT_DATA_ROOT = "/mnt/cephfs/akseli/fineweb-edu/sample/100BT"
DEFAULT_TOKENIZER_ROOT = "/mnt/cephfs/akseli/tokenizer/TinyLlama_v1.1"
DEFAULT_RUNTIME_SOURCE_ROOT = "/workspace/fla"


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


def initialize_distributed() -> tuple[int, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if not torch.cuda.is_available():
        raise RuntimeError("G64 benchmark requires CUDA")
    torch.cuda.set_device(local_rank)
    if distributed:
        dist.init_process_group(backend="nccl")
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
            encoded = tokenizer(text or "", add_special_tokens=False, return_attention_mask=False)["input_ids"]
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


def make_model() -> GatedDeltaNetForCausalLM:
    config = GatedDeltaNetConfig(
        attn_mode="chunk",
        hidden_size=1024,
        expand_v=2.0,
        use_gate=True,
        use_short_conv=True,
        conv_size=4,
        head_dim=64,
        num_heads=8,
        num_v_heads=8,
        max_position_embeddings=4096,
        hidden_ratio=4,
        hidden_act="swish",
        num_hidden_layers=24,
        norm_eps=1e-6,
        use_cache=False,
        fuse_norm=True,
        fuse_swiglu=True,
        fuse_cross_entropy=True,
        fuse_linear_cross_entropy=False,
        vocab_size=32000,
        tie_word_embeddings=False,
    )
    return GatedDeltaNetForCausalLM(config)


def run_optimizer_step(
    model: torch.nn.Module,
    optimizer: AdamW,
    scheduler: Any,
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
            outputs = model(input_ids=input_ids, labels=input_ids, use_cache=False)
            loss = outputs.loss / grad_accumulation_steps
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss: {loss.detach().item()}")
            loss.backward()
            last_loss = float(loss.detach().item() * grad_accumulation_steps)
    optimizer.step()
    scheduler.step()
    if not torch.isfinite(torch.tensor(last_loss, device=batches[0].device)):
        raise FloatingPointError(f"non-finite reported loss: {last_loss}")
    return last_loss


def source_metadata(runtime_source_root: Path, controller_root: Path) -> dict[str, Any]:
    selected_files = [
        "fla/models/gated_deltanet/configuration_gated_deltanet.py",
        "fla/models/gated_deltanet/modeling_gated_deltanet.py",
        "fla/layers/gated_deltanet.py",
        "benchmarks/benchmark_training_throughput.py",
    ]
    runtime_hashes = {
        relative: file_sha256(runtime_source_root / relative)
        for relative in selected_files
    }
    return {
        "controller_git_sha": git_value(controller_root, "rev-parse", "HEAD"),
        "controller_git_branch": git_value(controller_root, "rev-parse", "--abbrev-ref", "HEAD"),
        "controller_git_dirty": bool(git_value(controller_root, "status", "--porcelain")),
        "runtime_source_root": str(runtime_source_root),
        "runtime_source_commit_file": (
            (runtime_source_root / ".fla-source-commit").read_text(encoding="utf-8").strip()
            if (runtime_source_root / ".fla-source-commit").is_file()
            else None
        ),
        "runtime_selected_file_sha256": runtime_hashes,
        "runtime_source_note": (
            "The H20 image exposes /workspace/fla without a .git directory. "
            "The GatedDeltaNet layer differs from the controller tree only by the "
            "causal_conv1d import path in the checked source snapshot."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=os.environ.get("FINEWEB_EDU_ROOT", DEFAULT_DATA_ROOT))
    parser.add_argument("--parquet", default="000_00000.parquet")
    parser.add_argument(
        "--tokenizer-root",
        default=os.environ.get("FINEWEB_TOKENIZER_ROOT", DEFAULT_TOKENIZER_ROOT),
    )
    parser.add_argument("--runtime-source-root", default=DEFAULT_RUNTIME_SOURCE_ROOT)
    parser.add_argument(
        "--controller-root",
        default=os.environ.get("CONTROLLER_ROOT", str(Path.cwd())),
        help="controller tree used for provenance; pass explicitly when the runner uploads this file",
    )
    parser.add_argument("--batch-size-per-rank", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--grad-accumulation-steps", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measure-steps", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seq_len != 4096:
        raise ValueError("the G64 refinement benchmark is fixed at seq_len=4096")
    if args.batch_size_per_rank != 1:
        raise ValueError("the G64 refinement benchmark is fixed at batch_size_per_rank=1")
    if args.grad_accumulation_steps != 4:
        raise ValueError("the G64 refinement benchmark is fixed at grad_accumulation_steps=4")
    if args.warmup_steps < 1 or args.measure_steps < 2:
        raise ValueError("use at least one warmup step and two steady-state samples")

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

    model = make_model().to(device=device, dtype=torch.bfloat16)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
    optimizer = AdamW(
        model.parameters(),
        lr=3e-4,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused=True,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, 0, 1024)
    torch.cuda.reset_peak_memory_stats(device)
    if distributed:
        dist.barrier()
    torch.cuda.synchronize(device)

    step_times: list[float] = []
    loss_values: list[float] = []
    batch_cursor = 0

    start = time.perf_counter()
    loss_values.append(
        run_optimizer_step(
            model,
            optimizer,
            scheduler,
            batches,
            batch_cursor,
            args.grad_accumulation_steps,
            distributed,
        )
    )
    torch.cuda.synchronize(device)
    cold_seconds = time.perf_counter() - start
    batch_cursor += args.grad_accumulation_steps

    warmup_times: list[float] = []
    for _ in range(args.warmup_steps):
        start = time.perf_counter()
        loss_values.append(
            run_optimizer_step(
                model,
                optimizer,
                scheduler,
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
                scheduler,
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
        "run_id": "refine_g64_fineweb_warm_entry_20261206",
        "variant": "G64_ordinary_gdn_full_model_warm",
        "status": "passed" if rank == 0 else "worker",
        "hardware": torch.cuda.get_device_name(device),
        "topology": {
            "world_size": world_size,
            "local_rank": local_rank,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "distributed_backend": "nccl" if distributed else None,
            "ddp_find_unused_parameters": False if distributed else None,
        },
        "model": {
            "parameters": parameter_count,
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "num_heads": 8,
            "head_dim": 64,
            "value_head_dim": 128,
            "dtype": "bfloat16",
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
        },
        "loss": {
            "finite": all(torch.isfinite(torch.tensor(value)) for value in loss_values),
            "cold_step": loss_values[0],
            "last_step": loss_values[-1],
        },
        "memory": {
            "peak_allocated_gib_max_rank": float(peak_allocated.item() / 2**30),
            "peak_reserved_gib_max_rank": float(peak_reserved.item() / 2**30),
        },
        "provenance": source_metadata(Path(args.runtime_source_root), Path(args.controller_root)),
    }

    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(record, sort_keys=True))

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
