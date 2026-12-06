#!/usr/bin/env python3
"""H20 operator, layer, and aligned full-model warm profile for strict M1."""

from __future__ import annotations

import argparse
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
import torch.nn as nn
import torch.nn.functional as F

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
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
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
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32000, 1024)
        self.layers = nn.ModuleList([M1Block(1024, 2816) for _ in range(24)])
        self.final_norm = nn.RMSNorm(1024, eps=1e-5)
        self.lm_head = nn.Linear(1024, 32000, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.final_norm(x))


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-source-root", type=Path, default=Path("."))
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--measure-steps", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
