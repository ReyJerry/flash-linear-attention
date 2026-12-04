#!/usr/bin/env python3
# Copyright (c) 2026, State MoE GDN Round 1 contributors

"""Benchmark the checkpointed Boundary State MoE forward and backward.

Example on one H20::

    python scripts/benchmark_state_moe_boundary.py --device cuda --dtype bfloat16 \
        --length 4096 --refresh-interval 64 --kernel-tile-size 64

The benchmark reports steady-state forward plus backward time and tokens per
second.  It intentionally keeps refresh interval and kernel tile size as
separate command-line parameters so their effect can be measured independently.
"""

from __future__ import annotations

import argparse
import time

import torch

from fla.ops.state_moe.boundary import state_moe_boundary


def _parse_dtype(name: str) -> torch.dtype:
    values = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    try:
        return values[name]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype {name!r}, choose from {sorted(values)}") from exc


def _make_inputs(args: argparse.Namespace):
    dtype = _parse_dtype(args.dtype)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    q = torch.randn(args.batch, args.length, args.heads, args.key_dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn(args.batch, args.length, args.heads, args.value_dim, device=device, dtype=dtype, requires_grad=True)
    log_decay = -torch.rand(args.batch, args.length, args.heads, device=device, dtype=dtype).mul_(0.3).requires_grad_()
    beta = torch.sigmoid(torch.randn(args.batch, args.length, args.heads, device=device, dtype=dtype)).requires_grad_()
    route_keys = torch.randn(args.experts, args.key_dim, device=device, dtype=dtype, requires_grad=True)
    index_proj = torch.randn(args.key_dim, args.index_dim, device=device, dtype=dtype, requires_grad=True)
    gamma = torch.full((args.batch, args.length, args.heads), 0.25, device=device, dtype=dtype, requires_grad=True)
    return q, k, v, log_decay, beta, route_keys, index_proj, gamma


def _run(args, inputs):
    output, _ = state_moe_boundary(
        *inputs[:6],
        index_proj=inputs[6],
        gamma=inputs[7],
        refresh_interval=args.refresh_interval,
        kernel_tile_size=args.kernel_tile_size,
        read_topk=args.read_topk,
    )
    loss = output.float().square().mean()
    loss.backward()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--key-dim", type=int, default=64)
    parser.add_argument("--value-dim", type=int, default=128)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--index-dim", type=int, default=4)
    parser.add_argument("--read-topk", type=int, default=2)
    parser.add_argument("--refresh-interval", type=int, default=64)
    parser.add_argument("--kernel-tile-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use --device cpu for a functional smoke benchmark.")
    inputs = _make_inputs(args)
    for _ in range(args.warmup):
        _run(args, inputs)
        for tensor in inputs:
            if tensor.grad is not None:
                tensor.grad = None
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()

    elapsed = []
    peak_allocated = []
    peak_reserved = []
    for _ in range(args.iterations):
        for tensor in inputs:
            if tensor.grad is not None:
                tensor.grad = None
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            _run(args, inputs)
            end_event.record()
            end_event.synchronize()
            elapsed.append(start_event.elapsed_time(end_event) / 1000.0)
            peak_allocated.append(torch.cuda.max_memory_allocated() / 2**30)
            peak_reserved.append(torch.cuda.max_memory_reserved() / 2**30)
        else:
            start = time.perf_counter()
            _run(args, inputs)
            elapsed.append(time.perf_counter() - start)

    elapsed.sort()
    seconds = elapsed[len(elapsed) // 2]
    tokens_per_second = args.batch * args.length / seconds
    print(f"device={args.device} dtype={args.dtype}")
    print(f"shape B={args.batch} T={args.length} H={args.heads} K={args.key_dim} V={args.value_dim} E={args.experts}")
    print(f"refresh_interval={args.refresh_interval} kernel_tile_size={args.kernel_tile_size} read_topk={args.read_topk}")
    print(f"steady_state_forward_backward_seconds={seconds:.6f}")
    print(f"steady_state_tokens_per_second={tokens_per_second:.2f}")
    if peak_allocated:
        print(f"peak_memory_allocated_gib={max(peak_allocated):.6f}")
        print(f"peak_memory_reserved_gib={max(peak_reserved):.6f}")


if __name__ == "__main__":
    main()
