#!/usr/bin/env python3
"""H20 operator, layer, and aligned full-model warm profile for strict M1."""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW

from fla.layers.state_moe_mom import StateMoEMoM
from fla.modules import GatedMLP
from fla.ops.state_moe.mom_m1 import build_m1_write_plan, chunk_state_moe_m1


G64_P50_SECONDS = 0.506457
G64_GLOBAL_TOKENS_PER_SECOND = 258801.68


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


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
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def clear_cuda() -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def initialize_distributed() -> tuple[int, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("M1 H20 benchmark requires CUDA")
    torch.cuda.set_device(local_rank)
    distributed = world_size > 1
    if distributed:
        dist.init_process_group(backend="nccl")
    return rank, world_size, local_rank, distributed


def route_inputs(batch: int, length: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device).manual_seed(20261206 + batch)
    q = torch.randn(batch, length, 8, 64, device=device, dtype=torch.bfloat16, generator=generator)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, 8, 128, device=device, dtype=torch.bfloat16, generator=generator)
    g = (-0.12 * torch.rand(batch, length, 8, device=device, generator=generator)).float()
    beta = torch.sigmoid(torch.randn(batch, length, 8, device=device, generator=generator)).float()
    token_ids = torch.arange(batch * length, device=device).reshape(batch, length)
    write_idx = ((token_ids * 5 + token_ids // 17) % 16).to(torch.int32)
    read_idx = write_idx.unsqueeze(-1)
    read_weight = torch.ones(batch, length, 1, device=device, dtype=torch.float32)
    return q, k, v, g, beta, write_idx, read_idx, read_weight


def kernel_event_count(fn: Callable[[], Any]) -> int | None:
    try:
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities, record_shapes=False, profile_memory=False) as profile:
            fn()
            torch.cuda.synchronize()
        return sum(item.count for item in profile.key_averages() if item.device_time_total > 0)
    except Exception:
        return None


def time_operator(
    base_inputs: tuple[torch.Tensor, ...],
    *,
    warmup_steps: int,
    measure_steps: int,
) -> dict[str, Any]:
    q, k, v, g, beta, write_idx, read_idx, read_weight = base_inputs

    def run() -> torch.Tensor:
        q_run = q.detach().requires_grad_(True)
        k_run = k.detach().requires_grad_(True)
        v_run = v.detach().requires_grad_(True)
        g_run = g.detach().requires_grad_(True)
        beta_run = beta.detach().requires_grad_(True)
        output, _ = chunk_state_moe_m1(
            q_run, k_run, v_run, g_run, beta_run,
            write_idx, read_idx, read_weight,
            num_experts=16,
        )
        output.float().square().mean().backward()
        return output

    plan = build_m1_write_plan(write_idx, 16)
    clear_cuda()
    start = time.perf_counter()
    run()
    torch.cuda.synchronize()
    cold = time.perf_counter() - start
    for _ in range(warmup_steps):
        run()
        torch.cuda.synchronize()
        clear_cuda()
    samples: list[float] = []
    allocated: list[float] = []
    reserved: list[float] = []
    for _ in range(measure_steps):
        clear_cuda()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
        allocated.append(torch.cuda.max_memory_allocated() / 2**30)
        reserved.append(torch.cuda.max_memory_reserved() / 2**30)
    return {
        "status": "passed",
        "cold_seconds": cold,
        "samples_seconds": samples,
        "p50_seconds": percentile(samples, 0.5),
        "p90_seconds": percentile(samples, 0.9),
        "peak_allocated_gib": max(allocated),
        "peak_reserved_gib": max(reserved),
        "cuda_kernel_event_count": kernel_event_count(run),
        "metadata": {
            "write_rows": int(plan["write_rows"]),
            "read_edges": int(plan["write_rows"]),
            "candidate_rows": int(plan["write_rows"]),
            "event_rows": int(plan["write_rows"]),
            "nonempty_streams": int(plan["nonempty_streams"]),
            "empty_streams": int(plan["stream_counts"].numel() - (plan["stream_counts"] > 0).sum().item()),
            "cu_seqlens_bytes": int(plan["cu_seqlens"].numel() * plan["cu_seqlens"].element_size()),
            "inverse_bytes": int(plan["inverse"].numel() * plan["inverse"].element_size()),
            "sorted_token_bytes": int(plan["sorted_token_ids"].numel() * plan["sorted_token_ids"].element_size()),
            "chunk_size": 64,
            "padded_rows": 0,
            "metadata_backend": plan["metadata_backend"],
        },
    }


class M1Block(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, write_gate_mode: str = "selected_sigmoid", router_noise_std: float = 0.0, router_bias_enabled: bool = False, router_bias_step: float = 0.05, router_bias_momentum: float = 0.9, router_bias_max: float = 2.0, router_bias_update_interval: int = 1) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(hidden_size, eps=1e-5)
        self.attn = StateMoEMoM(
            hidden_size=hidden_size,
            head_dim=64,
            num_heads=8,
            num_experts=16,
            read_topk=1,
            use_gate=True,
            use_short_conv=True,
            conv_size=4,
            chunk_size=64,
            route_mode="m1_strict",
            use_selected_write_gate=True,
            write_gate_mode=write_gate_mode,
            router_noise_std=router_noise_std,
            router_bias_enabled=router_bias_enabled,
            router_bias_step=router_bias_step,
            router_bias_momentum=router_bias_momentum,
            router_bias_max=router_bias_max,
            router_bias_update_interval=router_bias_update_interval,
        )
        self.mlp_norm = nn.RMSNorm(hidden_size, eps=1e-5)
        self.mlp = GatedMLP(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_act="swish",
            fuse_swiglu=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _, _ = self.attn(self.attn_norm(x))
        x = x + y
        return x + self.mlp(self.mlp_norm(x))


class M1Backbone(nn.Module):
    def __init__(self, write_gate_mode: str = "selected_sigmoid", router_noise_std: float = 0.0, router_bias_enabled: bool = False, router_bias_step: float = 0.05, router_bias_momentum: float = 0.9, router_bias_max: float = 2.0, router_bias_update_interval: int = 1) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32000, 1024)
        self.layers = nn.ModuleList([M1Block(1024, 2816, write_gate_mode, router_noise_std, router_bias_enabled, router_bias_step, router_bias_momentum, router_bias_max, router_bias_update_interval) for _ in range(24)])
        self.final_norm = nn.RMSNorm(1024, eps=1e-5)
        self.lm_head = nn.Linear(1024, 32000, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.final_norm(x))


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
    """Materialize the same deterministic FineWeb contract used by G64."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_root, local_files_only=True)
    parquet = pq.ParquetFile(parquet_path)
    required_tokens = sequence_count * batch_size * seq_len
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
        raise RuntimeError(
            f"FineWeb shard did not provide enough tokens: need {required_tokens}, got {len(token_stream)}"
        )
    flat = torch.tensor(token_stream[:required_tokens], dtype=torch.long)
    batches = flat.reshape(sequence_count, batch_size, seq_len).to(device=device, non_blocking=False)
    return batches.unbind(0), {
        "dataset": "FineWeb-Edu sample 100BT",
        "parquet": str(parquet_path),
        "parquet_rows_total": parquet.metadata.num_rows,
        "parquet_row_start": row_start,
        "parquet_rows_used": rows_used,
        "tokenizer_root": str(tokenizer_root),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "pretokenized_tokens_per_rank": required_tokens,
    }


def time_layer(device: torch.device, length: int, warmup_steps: int, measure_steps: int) -> dict[str, Any]:
    layer = StateMoEMoM(
        hidden_size=1024,
        head_dim=64,
        num_heads=8,
        num_experts=16,
        read_topk=1,
        use_gate=True,
        use_short_conv=True,
        conv_size=4,
        chunk_size=64,
        route_mode="m1_strict",
    ).to(device=device, dtype=torch.bfloat16)
    hidden = torch.randn(1, length, 1024, device=device, dtype=torch.bfloat16)

    def run() -> torch.Tensor:
        layer.zero_grad(set_to_none=True)
        x = hidden.detach().requires_grad_(True)
        output, _, _ = layer(x)
        output.float().square().mean().backward()
        return output

    clear_cuda()
    for _ in range(warmup_steps):
        run(); torch.cuda.synchronize(); clear_cuda()
    samples = []
    allocated = []
    reserved = []
    for _ in range(measure_steps):
        clear_cuda(); torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter(); run(); torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
        allocated.append(torch.cuda.max_memory_allocated() / 2**30)
        reserved.append(torch.cuda.max_memory_reserved() / 2**30)
    return {
        "status": "passed",
        "samples_seconds": samples,
        "p50_seconds": percentile(samples, 0.5),
        "p90_seconds": percentile(samples, 0.9),
        "peak_allocated_gib": max(allocated),
        "peak_reserved_gib": max(reserved),
        "tokens_per_second": length / percentile(samples, 0.5),
        "parameter_count": sum(p.numel() for p in layer.parameters()),
    }


def time_full_model(device: torch.device, length: int, warmup_steps: int, measure_steps: int) -> dict[str, Any]:
    model = M1Backbone().to(device=device, dtype=torch.bfloat16).train()
    input_ids = torch.randint(0, 32000, (1, length), device=device, dtype=torch.long)
    parameter_count = sum(p.numel() for p in model.parameters())

    def run() -> torch.Tensor:
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(input_ids)
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), input_ids[:, 1:].reshape(-1))
        loss.backward()
        return loss

    clear_cuda()
    cold_start = time.perf_counter(); run(); torch.cuda.synchronize()
    cold = time.perf_counter() - cold_start
    for _ in range(warmup_steps):
        run(); torch.cuda.synchronize(); clear_cuda()
    samples = []
    allocated = []
    reserved = []
    for _ in range(measure_steps):
        clear_cuda(); torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter(); loss = run(); torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
        allocated.append(torch.cuda.max_memory_allocated() / 2**30)
        reserved.append(torch.cuda.max_memory_reserved() / 2**30)
    p50 = percentile(samples, 0.5)
    return {
        "status": "passed",
        "cold_seconds": cold,
        "samples_seconds": samples,
        "p50_seconds": p50,
        "p90_seconds": percentile(samples, 0.9),
        "peak_allocated_gib": max(allocated),
        "peak_reserved_gib": max(reserved),
        "global_tokens_per_second_single_gpu": length / p50,
        "loss_last": float(loss.detach().float().item()),
        "parameter_count": parameter_count,
        "optimizer_included": False,
    }


def _optimizer_step(
    model: nn.Module,
    optimizer: AdamW,
    batches: list[torch.Tensor],
    first_batch: int,
    grad_accumulation_steps: int,
    distributed: bool,
    *,
    layer_mode: bool,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    last_loss = torch.zeros((), device=batches[0].device)
    for micro_idx in range(grad_accumulation_steps):
        sync_context = (
            model.no_sync()
            if distributed and micro_idx + 1 < grad_accumulation_steps
            else contextlib.nullcontext()
        )
        with sync_context:
            batch = batches[first_batch + micro_idx]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if layer_mode:
                    output, _, _ = model(batch)
                    loss = output.float().square().mean()
                else:
                    logits = model(batch)
                    loss = F.cross_entropy(
                        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                        batch[:, 1:].reshape(-1),
                    )
            loss = loss / grad_accumulation_steps
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite M1 loss: {loss.detach().item()}")
            loss.backward()
            last_loss = loss.detach() * grad_accumulation_steps
    optimizer.step()
    return float(last_loss.item())


def _profile_ddp_training(
    model: nn.Module,
    batches: list[torch.Tensor],
    *,
    rank: int,
    world_size: int,
    distributed: bool,
    warmup_steps: int,
    measure_steps: int,
    grad_accumulation_steps: int,
    layer_mode: bool,
) -> dict[str, Any]:
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    wrapped = DistributedDataParallel(
        model,
        device_ids=[torch.cuda.current_device()],
        output_device=torch.cuda.current_device(),
        find_unused_parameters=False,
    ) if distributed else model
    optimizer = AdamW(wrapped.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

    clear_cuda()
    if distributed:
        dist.barrier()
    start = time.perf_counter()
    loss_values = [_optimizer_step(
        wrapped,
        optimizer,
        batches,
        0,
        grad_accumulation_steps,
        distributed,
        layer_mode=layer_mode,
    )]
    torch.cuda.synchronize()
    cold_seconds = time.perf_counter() - start

    cursor = grad_accumulation_steps
    warmup_times: list[float] = []
    for _ in range(warmup_steps):
        start = time.perf_counter()
        loss_values.append(_optimizer_step(
            wrapped,
            optimizer,
            batches,
            cursor,
            grad_accumulation_steps,
            distributed,
            layer_mode=layer_mode,
        ))
        torch.cuda.synchronize()
        warmup_times.append(time.perf_counter() - start)
        cursor += grad_accumulation_steps

    if distributed:
        dist.barrier()
    samples: list[float] = []
    for _ in range(measure_steps):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        loss_values.append(_optimizer_step(
            wrapped,
            optimizer,
            batches,
            cursor,
            grad_accumulation_steps,
            distributed,
            layer_mode=layer_mode,
        ))
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
        cursor += grad_accumulation_steps

    peak_allocated = torch.tensor(torch.cuda.max_memory_allocated(), dtype=torch.float64, device=batches[0].device)
    peak_reserved = torch.tensor(torch.cuda.max_memory_reserved(), dtype=torch.float64, device=batches[0].device)
    if distributed:
        dist.all_reduce(peak_allocated, op=dist.ReduceOp.MAX)
        dist.all_reduce(peak_reserved, op=dist.ReduceOp.MAX)
    p50 = percentile(samples, 0.5)
    global_tokens = world_size * batches[0].shape[0] * batches[0].shape[1] * grad_accumulation_steps
    return {
        "status": "passed" if rank == 0 else "worker",
        "cold_seconds": cold_seconds if rank == 0 else None,
        "cold_includes_first_use_jit_and_optimizer_state": True,
        "warmup_seconds": warmup_times if rank == 0 else [],
        "samples_seconds": samples if rank == 0 else [],
        "p50_seconds": p50 if rank == 0 else None,
        "p90_seconds": percentile(samples, 0.9) if rank == 0 else None,
        "global_tokens_per_second": global_tokens / p50 if rank == 0 else None,
        "global_tokens_per_second_samples": [global_tokens / value for value in samples] if rank == 0 else [],
        "peak_allocated_gib_max_rank": float(peak_allocated.item() / 2**30),
        "peak_reserved_gib_max_rank": float(peak_reserved.item() / 2**30),
        "loss_last": loss_values[-1] if rank == 0 else None,
        "optimizer_included": True,
        "global_batch_tokens": global_tokens,
        "parameter_count": parameter_count,
    }


@torch.no_grad()
def route_health_snapshot(model: nn.Module, input_ids: torch.Tensor) -> dict[str, Any]:
    """Collect route statistics after a smoke profile without timing them."""
    base = model.module if isinstance(model, DistributedDataParallel) else model
    hidden_states = base.embed_tokens(input_ids)
    layers: list[dict[str, float | int]] = []
    for layer_index, block in enumerate(base.layers):
        normalized = block.attn_norm(hidden_states)
        metadata = block.attn.route_health_metadata(normalized, detach=True)
        write_idx = metadata["write_idx"].reshape(-1).to(torch.long)
        counts = torch.bincount(write_idx, minlength=16).float()
        probabilities = counts / counts.sum().clamp_min(1.0)
        active = probabilities > 0
        entropy = -(probabilities[active] * probabilities[active].log()).sum()
        layers.append({
            "layer": layer_index,
            "effective_experts": float(entropy.exp().item()),
            "active_experts": int(active.sum().item()),
            "max_write_share": float(probabilities.max().item()),
            "write_entropy_nats": float(entropy.item()),
            "write_gate_mean": float(metadata["write_gate"].float().mean().item()),
            "effective_beta_mean": float(metadata["beta"].float().mean().item()),
            "log_decay_mean": float(metadata["log_decay"].float().mean().item()),
            "read_write_overlap": 1.0,
        })
        hidden_states = block(hidden_states)
    effective_experts = [float(layer["effective_experts"]) for layer in layers]
    return {
        "scope": "after optimizer-inclusive aligned smoke; diagnostic pass excluded from timing",
        "layers": layers,
        "summary": {
            "effective_experts_min": min(effective_experts),
            "effective_experts_median": sorted(effective_experts)[len(effective_experts) // 2],
            "effective_experts_max": max(effective_experts),
            "max_write_share_max": max(float(layer["max_write_share"]) for layer in layers),
            "layers_with_effective_experts_below_2": sum(value < 2.0 for value in effective_experts),
        },
    }


def run_aligned_8gpu(args: argparse.Namespace) -> None:
    rank, world_size, local_rank, distributed = initialize_distributed()
    if world_size != 8:
        raise ValueError(f"M1 aligned benchmark requires exactly 8 ranks, got WORLD_SIZE={world_size}")
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    total_optimizer_steps = 1 + args.warmup_steps + args.measure_steps
    sequences_per_rank = total_optimizer_steps * args.grad_accumulation_steps * args.batch_size_per_rank
    batches, data_meta = load_fineweb_batches(
        parquet_path=Path(args.data_root) / args.parquet,
        tokenizer_root=Path(args.tokenizer_root),
        row_start=rank * 128,
        sequence_count=sequences_per_rank,
        seq_len=args.seq_len,
        batch_size=args.batch_size_per_rank,
        device=device,
    )
    hidden_batches = [
        torch.randn(args.batch_size_per_rank, args.seq_len, 1024, device=device, dtype=torch.bfloat16)
        for _ in range(sequences_per_rank)
    ]
    layer = StateMoEMoM(
        hidden_size=1024,
        head_dim=64,
        num_heads=8,
        num_experts=16,
        read_topk=1,
        use_gate=True,
        use_short_conv=True,
        conv_size=4,
        chunk_size=64,
        route_mode="m1_strict",
    ).to(device=device, dtype=torch.bfloat16).train()
    layer_profile = _profile_ddp_training(
        layer,
        hidden_batches,
        rank=rank,
        world_size=world_size,
        distributed=distributed,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        grad_accumulation_steps=args.grad_accumulation_steps,
        layer_mode=True,
    )
    full_model = M1Backbone().to(device=device, dtype=torch.bfloat16).train()
    full_model_profile = _profile_ddp_training(
        full_model,
        list(batches),
        rank=rank,
        world_size=world_size,
        distributed=distributed,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        grad_accumulation_steps=args.grad_accumulation_steps,
        layer_mode=False,
    )
    if rank == 0:
        full_model_profile["route_health_after_profile"] = route_health_snapshot(full_model, batches[0])
    if rank == 0:
        source_files = [
            "fla/layers/state_moe_mom.py",
            "fla/ops/state_moe/mom.py",
            "fla/ops/state_moe/mom_m1.py",
            "iteration/state_moe_gdn_round1/profiling/benchmark_m1_kernel_convergence_h20.py",
        ]
        record = {
            "schema_version": 2,
            "run_id": f"refine_m1_aligned_8gpu_h20_{git_value(args.runtime_source_root, 'rev-parse', '--short', 'HEAD')}",
            "variant": "M1 strict 8xH20 aligned layer and full-model training profile",
            "status": "passed_aligned_8gpu_layer_full_model_profile",
            "formal_training": False,
            "hardware": {
                "device": torch.cuda.get_device_name(device),
                "world_size": world_size,
                "local_rank": local_rank,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "distributed_backend": "nccl",
            },
            "shape": {
                "dtype": "BF16 model and inputs with official GDN FP32 accumulation",
                "hidden_size": 1024,
                "sequence_length": args.seq_len,
                "heads": 8,
                "key_dim": 64,
                "value_dim": 128,
                "experts": 16,
                "write_topk": 1,
                "read_topk": 1,
                "chunk_size": 64,
            },
            "training_contract": {
                "micro_batch_size_per_rank": args.batch_size_per_rank,
                "gradient_accumulation_steps": args.grad_accumulation_steps,
                "global_batch_tokens": world_size * args.batch_size_per_rank * args.seq_len * args.grad_accumulation_steps,
                "optimizer": "AdamW(fused=True)",
                "lr": 3e-4,
                "betas": [0.9, 0.95],
                "weight_decay": 0.1,
                "seed": args.seed,
            },
            "baseline": {
                "name": "G64 warmed 8xH20",
                "p50_seconds": G64_P50_SECONDS,
                "global_tokens_per_second": G64_GLOBAL_TOKENS_PER_SECOND,
                "source": "refine_g64_fineweb_warm_entry_20261206_r1/raw_results.json",
            },
            "data": data_meta,
            "layer_profile": layer_profile,
            "full_model_profile": full_model_profile,
            "provenance": {
                "source_sha": args.source_sha or git_value(args.runtime_source_root, "rev-parse", "HEAD"),
                "controller_git_sha": git_value(args.runtime_source_root, "rev-parse", "HEAD"),
                "controller_git_branch": git_value(args.runtime_source_root, "rev-parse", "--abbrev-ref", "HEAD"),
                "runtime_source_root": str(args.runtime_source_root),
                "runtime_source_sha256": {
                    relative: sha256_file(args.runtime_source_root / relative)
                    for relative in source_files
                },
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"run_id": record["run_id"], "status": record["status"], "output": str(args.output)}))
    dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("single", "aligned_8gpu"), default="single")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-source-root", type=Path, default=Path("."))
    parser.add_argument("--source-sha", default=None, help="commit containing the uploaded runtime source")
    parser.add_argument("--data-root", default="/mnt/cephfs/akseli/fineweb-edu/sample/100BT")
    parser.add_argument("--parquet", default="000_00000.parquet")
    parser.add_argument("--tokenizer-root", default="/mnt/cephfs/akseli/tokenizer/TinyLlama_v1.1")
    parser.add_argument("--batch-size-per-rank", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--grad-accumulation-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measure-steps", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "aligned_8gpu":
        if args.seq_len != 4096 or args.batch_size_per_rank != 1 or args.grad_accumulation_steps != 4:
            raise ValueError("aligned_8gpu is fixed at seq_len=4096, batch_size_per_rank=1, grad_accumulation_steps=4")
        if args.warmup_steps < 1 or args.measure_steps < 2:
            raise ValueError("aligned_8gpu requires at least one warmup step and two measured steps")
        run_aligned_8gpu(args)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("H20 benchmark requires CUDA")
    torch.manual_seed(20261206)
    torch.cuda.manual_seed_all(20261206)
    device = torch.device("cuda", torch.cuda.current_device())
    operator_records = {}
    for batch in (1, 2):
        inputs = route_inputs(batch, 4096, device)
        operator_records[f"B{batch}_T4096"] = time_operator(
            inputs,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
        )
    layer = time_layer(device, 4096, args.warmup_steps, args.measure_steps)
    full_model = time_full_model(device, 4096, 1, 3)
    source_files = [
        "fla/layers/state_moe_mom.py",
        "fla/ops/state_moe/mom.py",
        "fla/ops/state_moe/mom_m1.py",
        "iteration/state_moe_gdn_round1/profiling/benchmark_m1_kernel_convergence_h20.py",
    ]
    record = {
        "schema_version": 1,
        "run_id": "refine_m1_kernel_convergence_h20_20261206_r1",
        "status": "passed_operator_layer_full_model_profile",
        "formal_training": False,
        "hardware": {
            "device": torch.cuda.get_device_name(device),
            "device_index": torch.cuda.current_device(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "shape": {
            "dtype": "BF16 inputs with official GDN FP32 accumulation",
            "sequence_length": 4096,
            "heads": 8,
            "key_dim": 64,
            "value_dim": 128,
            "experts": 16,
            "write_topk": 1,
            "read_topk": 1,
            "chunk_size": 64,
        },
        "baseline": {
            "name": "G64 warmed 8xH20",
            "p50_seconds": G64_P50_SECONDS,
            "global_tokens_per_second": G64_GLOBAL_TOKENS_PER_SECOND,
            "source": "refine_g64_fineweb_warm_entry_20261206_r1/raw_results.json",
        },
        "operator_profiles": operator_records,
        "layer_profile": layer,
        "full_model_profile": full_model,
        "provenance": {
            "controller_git_sha": git_value(args.runtime_source_root, "rev-parse", "HEAD"),
            "controller_git_branch": git_value(args.runtime_source_root, "rev-parse", "--abbrev-ref", "HEAD"),
            "runtime_source_root": str(args.runtime_source_root),
            "runtime_source_sha256": {
                relative: sha256_file(args.runtime_source_root / relative)
                for relative in source_files
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"run_id": record["run_id"], "status": record["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
