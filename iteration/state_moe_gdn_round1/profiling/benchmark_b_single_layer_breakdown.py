#!/usr/bin/env python3
"""Break down the real B T4096 H20 single-layer path.

This profiler is intentionally self-contained and does not modify any core
operator.  It separates the production BF16 layer into projection,
ShortConvolution, write routing/top-1, index-only scan, boundary score, and
sparse readout.  It also measures the official chunkwise backward used by the
index-only scan and the complete layer forward/backward.

All timings are synchronized wall-clock measurements after warmup.  The
record contains cold samples, P50/P90, per-sample peak memory, and explicit
notes when a requested boundary cannot be isolated without changing the
production autograd graph.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import statistics
import time
import traceback
from pathlib import Path
from typing import Any, Callable

RUNTIME_SOURCE_ROOT = os.environ.get(
    "FLA_RUNTIME_SOURCE_ROOT",
    "/workspace/flash-linear-attention",
)
if RUNTIME_SOURCE_ROOT not in sys.path:
    sys.path.insert(0, RUNTIME_SOURCE_ROOT)

import torch
import torch.nn.functional as F
from einops import rearrange

from fla.layers.state_moe_boundary import StateMoEBoundary
from fla.ops.state_moe.boundary import (
    _boundary_read_logits_batched,
    _boundary_window,
    _stable_topk,
)
from fla.ops.state_moe.boundary_index_only import boundary_index_only_scan


SEQ_LEN = 4096
HIDDEN_SIZE = 1024
NUM_HEADS = 8
HEAD_DIM = 64
VALUE_DIM = 128
NUM_EXPERTS = 16
INDEX_DIM = 4
READ_TOPK = 2
REFRESH_INTERVAL = 64
KERNEL_TILE_SIZE = 64


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clear_cuda() -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def timed_call(
    name: str,
    fn: Callable[[], Any],
    *,
    warmup_steps: int,
    measure_steps: int,
    tokens: int = SEQ_LEN,
) -> dict[str, Any]:
    """Measure one stage, retaining no output between samples."""
    clear_cuda()
    try:
        torch.cuda.reset_peak_memory_stats()
        cold_start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        cold_seconds = time.perf_counter() - cold_start
        del result
        clear_cuda()

        for _ in range(warmup_steps):
            result = fn()
            torch.cuda.synchronize()
            del result
            clear_cuda()

        samples: list[float] = []
        peak_allocated: list[float] = []
        peak_reserved: list[float] = []
        incremental_allocated: list[float] = []
        for _ in range(measure_steps):
            clear_cuda()
            baseline_allocated = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = fn()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            samples.append(elapsed)
            peak_allocated_bytes = torch.cuda.max_memory_allocated()
            peak_reserved_bytes = torch.cuda.max_memory_reserved()
            peak_allocated.append(peak_allocated_bytes / 2**30)
            peak_reserved.append(peak_reserved_bytes / 2**30)
            incremental_allocated.append(
                max(0, peak_allocated_bytes - baseline_allocated) / 2**30
            )
            del result
            clear_cuda()

        return {
            "name": name,
            "status": "passed",
            "cold_seconds": cold_seconds,
            "warmup_steps": warmup_steps,
            "samples_seconds": samples,
            "p50_seconds": percentile(samples, 0.50),
            "p90_seconds": percentile(samples, 0.90),
            "p50_tokens_per_second": (
                tokens / percentile(samples, 0.50) if percentile(samples, 0.50) else None
            ),
            "peak_allocated_gib_max": max(peak_allocated),
            "peak_reserved_gib_max": max(peak_reserved),
            "incremental_allocated_gib_p50": percentile(incremental_allocated, 0.50),
            "incremental_allocated_gib_p90": percentile(incremental_allocated, 0.90),
            "peak_allocated_gib_samples": peak_allocated,
            "peak_reserved_gib_samples": peak_reserved,
        }
    except Exception as error:
        return {
            "name": name,
            "status": "blocked",
            "failure": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(limit=40),
            },
        }


def build_layer(device: torch.device) -> StateMoEBoundary:
    layer = StateMoEBoundary(
        hidden_size=HIDDEN_SIZE,
        head_dim=HEAD_DIM,
        num_heads=NUM_HEADS,
        num_experts=NUM_EXPERTS,
        read_topk=READ_TOPK,
        index_dim=INDEX_DIM,
        refresh_interval=REFRESH_INTERVAL,
        kernel_tile_size=KERNEL_TILE_SIZE,
        use_gate=True,
        use_short_conv=True,
        conv_size=4,
        norm_eps=1e-6,
        residual_scale=1.0,
        write_gate_mode="softmax_top1",
        index_only_scan=True,
    )
    return layer.to(device=device, dtype=torch.bfloat16).train()


def project_only(layer: StateMoEBoundary, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return layer.q_proj(hidden), layer.k_proj(hidden), layer.v_proj(hidden)


def shortconv_only(
    layer: StateMoEBoundary,
    projected: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, _ = layer.q_conv1d(projected[0])
    k, _ = layer.k_conv1d(projected[1])
    v, _ = layer.v_conv1d(projected[2])
    q = rearrange(q, "b t (h d) -> b t h d", h=NUM_HEADS)
    k = rearrange(k, "b t (h d) -> b t h d", h=NUM_HEADS)
    v = rearrange(v, "b t (h d) -> b t h d", h=NUM_HEADS)
    activation_dtype = q.dtype
    q = F.normalize(q.float(), p=2, dim=-1).to(dtype=activation_dtype)
    k = F.normalize(k.float(), p=2, dim=-1).to(dtype=activation_dtype)
    return q, k, v.to(dtype=activation_dtype)


def route_topk(
    layer: StateMoEBoundary,
    hidden: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    route_keys = F.normalize(layer.route_keys.float(), p=2, dim=-1)
    write_logits = torch.einsum("bthk,ek->bthe", k.float(), route_keys).mean(dim=2)
    write_idx = write_logits.argmax(dim=-1)
    write_gate = layer.compute_write_gate(
        write_logits,
        write_idx,
        mode="softmax_top1",
    )
    log_decay, beta = layer.compute_decay_beta(hidden, write_gate=write_gate)
    gamma = F.softplus(layer.gamma_proj(hidden).float())
    return route_keys, write_logits, write_idx, write_gate, log_decay, beta, gamma


def make_index_scan_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
) -> Callable[[], torch.Tensor]:
    state_index = torch.zeros(
        1,
        NUM_HEADS,
        NUM_EXPERTS,
        HEAD_DIM,
        INDEX_DIM,
        device=q.device,
        dtype=torch.float32,
    )

    def run() -> torch.Tensor:
        with torch.no_grad():
            return boundary_index_only_scan(
                q,
                k,
                v,
                log_decay,
                beta,
                write_idx,
                num_experts=NUM_EXPERTS,
                index_dim=INDEX_DIM,
                refresh_interval=REFRESH_INTERVAL,
                kernel_tile_size=KERNEL_TILE_SIZE,
                initial_state=state_index,
                use_official=True,
            )

    return run


def make_boundary_score_fn(
    q: torch.Tensor,
    boundary_states: torch.Tensor,
    route_keys: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
) -> Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    def run() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        route_logits = _boundary_read_logits_batched(
            q,
            boundary_states,
            route_keys,
            index_proj,
            gamma,
            HEAD_DIM**-0.5,
            REFRESH_INTERVAL,
        )
        with torch.no_grad():
            read_idx = _stable_topk(route_logits, READ_TOPK)
        route_logits = _boundary_read_logits_batched(
            q,
            boundary_states,
            route_keys,
            index_proj,
            gamma,
            HEAD_DIM**-0.5,
            REFRESH_INTERVAL,
        )
        read_weight = route_logits.gather(-1, read_idx).softmax(dim=-1)
        return route_logits, read_idx, read_weight

    return run


def make_sparse_readout_fn(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    route_keys: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
) -> Callable[[], tuple[torch.Tensor, torch.Tensor]]:
    def run() -> tuple[torch.Tensor, torch.Tensor]:
        return _boundary_window(
            state,
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            read_idx,
            read_weight,
            route_keys,
            index_proj,
            gamma,
            HEAD_DIM**-0.5,
            KERNEL_TILE_SIZE,
            True,
        )

    return run


def profile_official_backward(
    q_base: torch.Tensor,
    k_base: torch.Tensor,
    v_base: torch.Tensor,
    log_decay_base: torch.Tensor,
    beta_base: torch.Tensor,
    write_idx: torch.Tensor,
) -> Callable[[], None]:
    def run() -> None:
        q = q_base.detach().clone().requires_grad_(True)
        k = k_base.detach().clone().requires_grad_(True)
        v = v_base.detach().clone().requires_grad_(True)
        log_decay = log_decay_base.detach().clone().requires_grad_(True)
        beta = beta_base.detach().clone().requires_grad_(True)
        output = boundary_index_only_scan(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=NUM_EXPERTS,
            index_dim=INDEX_DIM,
            refresh_interval=REFRESH_INTERVAL,
            kernel_tile_size=KERNEL_TILE_SIZE,
            initial_state=None,
            use_official=True,
        )
        output.float().sum().backward()

    return run


def full_layer_forward_backward(
    layer: StateMoEBoundary,
    hidden_base: torch.Tensor,
) -> tuple[float, float, float]:
    layer.zero_grad(set_to_none=True)
    hidden = hidden_base.detach().clone().requires_grad_(True)
    start = time.perf_counter()
    output, _, _ = layer(hidden, use_cache=False)
    torch.cuda.synchronize()
    forward_seconds = time.perf_counter() - start
    loss = output.float().square().mean()
    start = time.perf_counter()
    loss.backward()
    torch.cuda.synchronize()
    backward_seconds = time.perf_counter() - start
    return forward_seconds, backward_seconds, forward_seconds + backward_seconds


def profile_full_layer(
    layer: StateMoEBoundary,
    hidden_base: torch.Tensor,
    *,
    warmup_steps: int,
    measure_steps: int,
) -> dict[str, Any]:
    clear_cuda()
    cold: dict[str, float] = {}
    try:
        torch.cuda.reset_peak_memory_stats()
        fwd, bwd, total = full_layer_forward_backward(layer, hidden_base)
        cold = {"forward_seconds": fwd, "backward_seconds": bwd, "total_seconds": total}
        clear_cuda()
        for _ in range(warmup_steps):
            full_layer_forward_backward(layer, hidden_base)
            clear_cuda()
        forward_samples: list[float] = []
        backward_samples: list[float] = []
        total_samples: list[float] = []
        peak_allocated: list[float] = []
        peak_reserved: list[float] = []
        for _ in range(measure_steps):
            clear_cuda()
            torch.cuda.reset_peak_memory_stats()
            fwd, bwd, total = full_layer_forward_backward(layer, hidden_base)
            forward_samples.append(fwd)
            backward_samples.append(bwd)
            total_samples.append(total)
            peak_allocated.append(torch.cuda.max_memory_allocated() / 2**30)
            peak_reserved.append(torch.cuda.max_memory_reserved() / 2**30)
            clear_cuda()
        return {
            "name": "complete_layer_forward_backward",
            "status": "passed",
            "cold": cold,
            "warmup_steps": warmup_steps,
            "measure_steps": measure_steps,
            "forward_samples_seconds": forward_samples,
            "backward_samples_seconds": backward_samples,
            "total_samples_seconds": total_samples,
            "forward_p50_seconds": percentile(forward_samples, 0.5),
            "forward_p90_seconds": percentile(forward_samples, 0.9),
            "backward_p50_seconds": percentile(backward_samples, 0.5),
            "backward_p90_seconds": percentile(backward_samples, 0.9),
            "total_p50_seconds": percentile(total_samples, 0.5),
            "total_p90_seconds": percentile(total_samples, 0.9),
            "total_p50_tokens_per_second": (
                SEQ_LEN / percentile(total_samples, 0.5)
                if percentile(total_samples, 0.5)
                else None
            ),
            "peak_allocated_gib_max": max(peak_allocated),
            "peak_reserved_gib_max": max(peak_reserved),
            "peak_allocated_gib_samples": peak_allocated,
            "peak_reserved_gib_samples": peak_reserved,
        }
    except Exception as error:
        return {
            "name": "complete_layer_forward_backward",
            "status": "blocked",
            "cold": cold,
            "failure": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(limit=40),
            },
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-source-root", type=Path, default=Path(RUNTIME_SOURCE_ROOT))
    parser.add_argument("--controller-sha", required=True)
    parser.add_argument("--controller-branch", default="research/state_moe_gdn_round1")
    parser.add_argument("--script-sha256", required=True)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measure-steps", type=int, default=7)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("B single-layer breakdown requires CUDA")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda", torch.cuda.current_device())
    layer = build_layer(device)
    hidden = torch.randn(
        1,
        SEQ_LEN,
        HIDDEN_SIZE,
        device=device,
        dtype=torch.bfloat16,
    )

    with torch.no_grad():
        projected = project_only(layer, hidden)
        q, k, v = shortconv_only(layer, projected)
        route_keys, write_logits, write_idx, write_gate, log_decay, beta, gamma = route_topk(
            layer, hidden, q, k
        )
        state = torch.zeros(
            1,
            NUM_HEADS,
            NUM_EXPERTS,
            HEAD_DIM,
            VALUE_DIM,
            device=device,
            dtype=torch.float32,
        )
        boundary_states = boundary_index_only_scan(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=NUM_EXPERTS,
            index_dim=INDEX_DIM,
            refresh_interval=REFRESH_INTERVAL,
            kernel_tile_size=KERNEL_TILE_SIZE,
            initial_state=state[..., :INDEX_DIM],
            use_official=True,
        )
        boundary_score_inputs = make_boundary_score_fn(
            q,
            boundary_states,
            route_keys,
            layer.index_proj,
            gamma,
        )()
        _, read_idx, read_weight = boundary_score_inputs

    stage_records: list[dict[str, Any]] = []
    stage_records.append(
        timed_call(
            "projection",
            lambda: project_only(layer, hidden),
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
        )
    )
    stage_records.append(
        timed_call(
            "ShortConv_layout_and_qk_normalization",
            lambda: shortconv_only(layer, projected),
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
        )
    )
    stage_records.append(
        timed_call(
            "write_route_top1_gate_decay_beta",
            lambda: route_topk(layer, hidden, q, k),
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
        )
    )

    index_fn = make_index_scan_fn(q, k, v, log_decay, beta, write_idx)
    stage_records.append(
        timed_call(
            "index_only_scan_forward_no_grad",
            index_fn,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
        )
    )

    q_score = q.detach().clone().requires_grad_(True)
    boundary_score_states = boundary_states.detach().clone().requires_grad_(True)
    route_keys_score = route_keys.detach().clone().requires_grad_(True)
    index_proj_score = layer.index_proj.detach().clone().requires_grad_(True)
    gamma_score = gamma.detach().clone().requires_grad_(True)
    stage_records.append(
        timed_call(
            "boundary_score_topk_read_weight_training_path",
            make_boundary_score_fn(
                q_score,
                boundary_score_states,
                route_keys_score,
                index_proj_score,
                gamma_score,
            ),
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
        )
    )

    sparse_q = q.detach().clone().requires_grad_(True)
    sparse_k = k.detach().clone().requires_grad_(True)
    sparse_v = v.detach().clone().requires_grad_(True)
    sparse_g = log_decay.detach().clone().requires_grad_(True)
    sparse_beta = beta.detach().clone().requires_grad_(True)
    sparse_state = state.detach().clone()
    sparse_weight = read_weight.detach().clone().requires_grad_(True)
    stage_records.append(
        timed_call(
            "official_sparse_readout_forward_training_path",
            make_sparse_readout_fn(
                sparse_state,
                sparse_q,
                sparse_k,
                sparse_v,
                sparse_g,
                sparse_beta,
                write_idx,
                read_idx,
                sparse_weight,
                route_keys,
                layer.index_proj,
                gamma,
            ),
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
        )
    )

    official_backward_fn = profile_official_backward(q, k, v, log_decay, beta, write_idx)
    stage_records.append(
        timed_call(
            "official_gdn_index_scan_backward",
            official_backward_fn,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
        )
    )

    full_layer_record = profile_full_layer(
        layer,
        hidden,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
    )

    source_files = [
        "fla/layers/state_moe_boundary.py",
        "fla/layers/state_moe_backbone.py",
        "fla/ops/state_moe/boundary.py",
        "fla/ops/state_moe/boundary_index_only.py",
    ]
    record = {
        "schema_version": 1,
        "run_id": "refine_b_single_layer_breakdown_h20_20261206",
        "variant": "B_boundary_index_only_single_layer_breakdown",
        "status": "passed_with_stage_records",
        "hardware": {
            "device": torch.cuda.get_device_name(device),
            "device_index": torch.cuda.current_device(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "shape": {
            "batch": 1,
            "sequence_length": SEQ_LEN,
            "hidden_size": HIDDEN_SIZE,
            "num_heads": NUM_HEADS,
            "head_dim": HEAD_DIM,
            "value_dim": VALUE_DIM,
            "num_experts": NUM_EXPERTS,
            "index_dim": INDEX_DIM,
            "read_topk": READ_TOPK,
            "refresh_interval": REFRESH_INTERVAL,
            "kernel_tile_size": KERNEL_TILE_SIZE,
            "dtype": "bfloat16 inputs, float32 accumulation/state",
            "qk_contract": "L2-normalized BF16",
            "route_contract": "normalized route keys, softmax_top1 write gate",
        },
        "measurement_contract": {
            "warmup_steps": args.warmup_steps,
            "measure_steps": args.measure_steps,
            "timing": "synchronized host wall clock around each isolated call",
            "memory": "CUDA peak allocated/reserved after reset per sample",
            "cold_sample": "first call after process initialization, JIT and autotune included",
            "stage_scope": {
                "projection": "q_proj/k_proj/v_proj only",
                "ShortConv_layout_and_qk_normalization": "three causal ShortConvolution calls plus reshape and production L2 normalization",
                "write_route_top1_gate_decay_beta": "write logits, hard Top-1, continuous gate, decay/beta, and gamma",
                "index_only_scan_forward_no_grad": "fast Triton index-only boundary checkpoint scan",
                "boundary_score_topk_read_weight_training_path": "differentiable segmented boundary score, Top-K, and read-weight construction",
                "official_sparse_readout_forward_training_path": "official GDN compact write/read transition and sparse output gather",
                "official_gdn_index_scan_backward": "custom index-only backward using official chunkwise GDN with R=4 probes",
                "complete_layer_forward_backward": "StateMoEBoundary forward and parameter/input backward",
            },
        },
        "stage_records": stage_records,
        "complete_layer_record": full_layer_record,
        "route_diagnostics": {
            "write_idx_unique_experts": int(write_idx.unique().numel()),
            "write_idx_max_expert_fraction": float(
                torch.bincount(write_idx.reshape(-1), minlength=NUM_EXPERTS).float().max().item()
                / write_idx.numel()
            ),
            "boundary_count": int(boundary_states.shape[1]),
            "read_idx_unique_experts": int(read_idx.unique().numel()),
        },
        "isolation_limits": [
            "Projection and ShortConv are isolated from the layer's later routing and state operators.",
            "Boundary score uses the actual training-path differentiable segmented implementation. The no-grad diagnostic Triton route-logit kernel is not substituted.",
            "Official index-scan backward is measured separately with an output-sum loss and R=4 probe factorization. It cannot be attributed to a single user-visible token output without changing the custom backward contract.",
            "Complete layer timing includes all parameter gradients and is the authoritative end-to-end single-layer training measurement.",
        ],
        "provenance": {
            "controller_git_sha": args.controller_sha,
            "controller_git_branch": args.controller_branch,
            "benchmark_script_sha256": args.script_sha256,
            "runtime_source_root": str(args.runtime_source_root),
            "runtime_selected_file_sha256": {
                relative: sha256_file(args.runtime_source_root / relative)
                for relative in source_files
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
