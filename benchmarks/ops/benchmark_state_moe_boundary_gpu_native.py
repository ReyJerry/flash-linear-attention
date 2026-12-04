# Copyright (c) 2026, State MoE GDN Round 1 contributors

"""Benchmark Boundary GPU-native route metadata and official GDN transition."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from fla.ops.state_moe.boundary import _build_compact_events
from fla.ops.state_moe.boundary import _build_dynamic_boundary_metadata
from fla.ops.state_moe.boundary import _write_indices
from fla.ops.state_moe.boundary import state_moe_boundary


def _inputs(args: argparse.Namespace):
    device = torch.device("cuda")
    dtype = getattr(torch, args.dtype)
    tokens = args.batch * args.length
    q = F.normalize(
        torch.randn(args.batch, args.length, args.heads, args.key_dim, device=device, dtype=torch.float32),
        p=2,
        dim=-1,
    ).to(dtype)
    k = F.normalize(
        torch.randn(args.batch, args.length, args.heads, args.key_dim, device=device, dtype=torch.float32),
        p=2,
        dim=-1,
    ).to(dtype)
    v = torch.randn(args.batch, args.length, args.heads, args.value_dim, device=device, dtype=dtype)
    log_decay = -torch.rand(args.batch, args.length, args.heads, device=device, dtype=torch.float32).mul(0.2)
    beta = torch.rand(args.batch, args.length, args.heads, device=device, dtype=torch.float32)
    if args.dynamic:
        route_keys = F.normalize(
            torch.randn(args.experts, args.key_dim, device=device, dtype=torch.float32), p=2, dim=-1
        )
        index_proj = torch.randn(args.key_dim, 4, device=device, dtype=torch.float32)
        gamma = torch.full((args.batch, args.length, args.heads), 0.25, device=device, dtype=torch.float32)
        return q, k, v, log_decay, beta, route_keys, index_proj, gamma

    write_idx = torch.arange(tokens, device=device, dtype=torch.int32).reshape(args.batch, args.length) % args.experts
    read_idx = torch.stack(
        [(write_idx + offset + 1).remainder(args.experts) for offset in range(args.topk)],
        dim=-1,
    )
    read_weight = torch.full(
        (args.batch, args.length, args.topk),
        1.0 / args.topk,
        device=device,
        dtype=torch.float32,
    )
    return q, k, v, log_decay, beta, write_idx, read_idx, read_weight


def _measure_metadata(args: argparse.Namespace, inputs):
    if args.dynamic:
        if args.windowed:
            return None, None
        q, k, v, log_decay, beta, route_keys, index_proj, gamma = inputs
        write_idx = _write_indices(k, route_keys)
        state = torch.zeros(
            args.batch,
            args.heads,
            args.experts,
            args.key_dim,
            args.value_dim,
            device=q.device,
            dtype=torch.float32,
        )

        def build_metadata():
            return _build_dynamic_boundary_metadata(
                state,
                q,
                k,
                v,
                log_decay,
                beta,
                write_idx,
                route_keys,
                index_proj,
                gamma,
                args.refresh_interval,
                args.topk,
                args.key_dim**-0.5,
                args.chunk_size,
                use_official=True,
                use_checkpoint=False,
            )

        for _ in range(args.warmup):
            metadata = build_metadata()
        torch.cuda.synchronize()
        elapsed = []
        for _ in range(args.repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            metadata = build_metadata()
            end.record()
            end.synchronize()
            elapsed.append(start.elapsed_time(end) / 1000.0)
        return statistics.median(elapsed), metadata

    _, _, _, _, _, write_idx, read_idx, _ = inputs
    if args.windowed:
        metadata_write = write_idx[:, : args.refresh_interval]
        metadata_read = read_idx[:, : args.refresh_interval]
    else:
        metadata_write = write_idx
        metadata_read = read_idx
    for _ in range(args.warmup):
        _build_compact_events(metadata_write, metadata_read, args.experts)
    torch.cuda.synchronize()
    elapsed = []
    for _ in range(args.repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        metadata = _build_compact_events(metadata_write, metadata_read, args.experts)
        end.record()
        end.synchronize()
        elapsed.append(start.elapsed_time(end) / 1000.0)
    return statistics.median(elapsed), metadata


def _run_forward(args: argparse.Namespace, inputs):
    if args.dynamic:
        return state_moe_boundary(
            *inputs[:5],
            route_keys=inputs[5],
            index_proj=inputs[6],
            gamma=inputs[7],
            refresh_interval=args.refresh_interval,
            kernel_tile_size=args.chunk_size,
            read_topk=args.topk,
            full_sequence=not args.windowed,
        )[0]
    return state_moe_boundary(
        *inputs[:5],
        write_idx=inputs[5],
        read_idx=inputs[6],
        read_weight=inputs[7],
        refresh_interval=args.refresh_interval,
        kernel_tile_size=args.chunk_size,
        read_topk=args.topk,
        full_sequence=not args.windowed,
    )[0]


def _run_forward_backward(args: argparse.Namespace, inputs):
    if args.dynamic:
        q, k, v, log_decay, beta, route_keys, index_proj, gamma = inputs
        differentiable = (
            q.detach().requires_grad_(),
            k.detach().requires_grad_(),
            v.detach().requires_grad_(),
            log_decay.detach().requires_grad_(),
            beta.detach().requires_grad_(),
            route_keys.detach().requires_grad_(),
            index_proj.detach().requires_grad_(),
            gamma.detach().requires_grad_(),
        )
        _run_forward(args, differentiable).float().square().mean().backward()
        return
    q, k, v, log_decay, beta, write_idx, read_idx, read_weight = inputs
    differentiable = (
        q.detach().requires_grad_(),
        k.detach().requires_grad_(),
        v.detach().requires_grad_(),
        log_decay.detach().requires_grad_(),
        beta.detach().requires_grad_(),
        write_idx,
        read_idx,
        read_weight.detach().requires_grad_(),
    )
    _run_forward(args, differentiable).float().square().mean().backward()


def _measure(args: argparse.Namespace, inputs, function):
    for _ in range(args.warmup):
        function(args, inputs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    for _ in range(args.repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function(args, inputs)
        end.record()
        end.synchronize()
        elapsed.append(start.elapsed_time(end) / 1000.0)
    return statistics.median(elapsed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--key-dim", type=int, default=64)
    parser.add_argument("--value-dim", type=int, default=128)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--refresh-interval", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, choices=(16, 32, 64), default=64)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--windowed",
        action="store_true",
        help="retain one compact GDN dispatch per refresh window for comparison",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="derive write and read routes from boundary checkpoints",
    )
    parser.add_argument("--output")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the H20 benchmark.")

    inputs = _inputs(args)
    metadata_seconds, metadata = _measure_metadata(args, inputs)
    forward_seconds = _measure(args, inputs, lambda a, x: _run_forward(a, x).float().sum())
    fwdbwd_seconds = _measure(args, inputs, _run_forward_backward)
    if args.dynamic:
        if metadata is None:
            candidate_count = None
            metadata_bytes = None
        else:
            boundary_states, dynamic_read_idx, dynamic_read_weight = metadata
            candidate_count = args.batch * args.length * args.topk
            metadata_bytes = sum(
                tensor.numel() * tensor.element_size()
                for tensor in (boundary_states, dynamic_read_idx, dynamic_read_weight)
            )
        compact_events = None
    else:
        event_tokens, _, streams, cu_seqlens, read_positions = metadata
        metadata_tokens = args.batch * (args.refresh_interval if args.windowed else args.length)
        candidate_count = metadata_tokens * (args.topk + 1)
        metadata_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (event_tokens, streams, cu_seqlens, read_positions)
        )
        compact_events = event_tokens.numel()
    row = {
        "variant": "B_boundary_gpu_native_compact_metadata",
        "batch": args.batch,
        "length": args.length,
        "heads": args.heads,
        "key_dim": args.key_dim,
        "value_dim": args.value_dim,
        "experts": args.experts,
        "read_topk": args.topk,
        "refresh_interval": args.refresh_interval,
        "chunk_size": args.chunk_size,
        "dtype": args.dtype,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "routing_mode": "dynamic_boundary" if args.dynamic else "explicit_metadata",
        "compact_events": compact_events,
        "candidate_events": candidate_count,
        "metadata_bytes": metadata_bytes,
        "metadata_seconds": metadata_seconds,
        "forward_seconds": forward_seconds,
        "fwdbwd_seconds": fwdbwd_seconds,
        "forward_tokens_per_second": args.batch * args.length / forward_seconds,
        "fwdbwd_tokens_per_second": args.batch * args.length / fwdbwd_seconds,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "metadata_path": (
            "batched_boundary_checkpoints+full_sequence_route_logits"
            if args.dynamic
            else "triton_candidate_keys+device_sort+prefix_event_ids+inverse_read_map"
        ),
        "transition_path": "official_gdn_chunkwise_wy_ut",
        "dispatch_path": (
            "refresh_window_loop"
            if args.windowed
            else (
                "write_only_boundary_scan+full_sequence_sparse_read"
                if args.dynamic
                else "full_sequence_single_gdn"
            )
        ),
        "metadata_scope": "refresh_windows" if args.windowed else "full_sequence",
        "formal_gate": "dynamic_boundary_fused_scan_pending" if args.dynamic else "dynamic_boundary_route_pending",
    }
    fieldnames = list(row)
    print(",".join(fieldnames))
    print(",".join(str(row[field]) for field in fieldnames))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
