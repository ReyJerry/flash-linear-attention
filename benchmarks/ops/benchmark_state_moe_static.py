# Copyright (c) 2026, State MoE GDN Round 1 contributors

"""Benchmark the independent static State MoE chunk-checkpoint path.

The benchmark reports separate forward and forward-plus-backward rows.  The
default configuration matches the Round 1 State MoE dimensions, while the
implementation remains a bounded chunk-recompute path for correctness and
memory accounting.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch

from fla.ops.state_moe.static_chunk import static_state_moe_chunk


def _inputs(args: argparse.Namespace):
    device = 'cuda'
    dtype = getattr(torch, args.dtype)
    q = torch.randn(args.batch, args.length, args.heads, args.key_dim, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn(args.batch, args.length, args.heads, args.value_dim, device=device, dtype=dtype)
    g = -torch.rand(args.batch, args.length, args.heads, device=device, dtype=dtype).mul(0.2)
    beta = torch.rand(args.batch, args.length, args.heads, device=device, dtype=dtype)
    write_idx = torch.randint(args.experts, (args.batch, args.length), device=device, dtype=torch.int32)
    read_idx = torch.randint(
        args.experts,
        (args.batch, args.length, args.topk),
        device=device,
        dtype=torch.int32,
    )
    read_weight = torch.softmax(
        torch.randn(args.batch, args.length, args.topk, device=device, dtype=torch.float32),
        dim=-1,
    )
    return q, k, v, g, beta, write_idx, read_idx, read_weight


def _forward(args: argparse.Namespace, inputs):
    with torch.no_grad():
        return static_state_moe_chunk(
            *inputs,
            num_experts=args.experts,
            chunk_size=args.chunk_size,
            checkpoint_chunks=args.checkpoint_chunks,
        )[0]


def _forward_backward(args: argparse.Namespace, inputs):
    q, k, v, g, beta, write_idx, read_idx, read_weight = inputs
    q = q.detach().requires_grad_()
    k = k.detach().requires_grad_()
    v = v.detach().requires_grad_()
    g = g.detach().requires_grad_()
    beta = beta.detach().requires_grad_()
    read_weight = read_weight.detach().requires_grad_()
    output, _ = static_state_moe_chunk(
        q,
        k,
        v,
        g,
        beta,
        write_idx,
        read_idx,
        read_weight,
        num_experts=args.experts,
        chunk_size=args.chunk_size,
        checkpoint_chunks=args.checkpoint_chunks,
    )
    output.float().square().mean().backward()


def _measure(args: argparse.Namespace, inputs, function, variant: str):
    torch.cuda.synchronize()
    cold_start = time.perf_counter()
    function(args, inputs)
    torch.cuda.synchronize()
    cold_seconds = time.perf_counter() - cold_start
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
    median_seconds = statistics.median(elapsed)
    return {
        'variant': variant,
        'batch': args.batch,
        'length': args.length,
        'heads': args.heads,
        'key_dim': args.key_dim,
        'value_dim': args.value_dim,
        'experts': args.experts,
        'topk': args.topk,
        'chunk_size': args.chunk_size,
        'dtype': args.dtype,
        'checkpoint_chunks': args.checkpoint_chunks,
        'warmup': args.warmup,
        'repeats': args.repeats,
        'cold_seconds': cold_seconds,
        'median_seconds': median_seconds,
        'tokens_per_second': args.batch * args.length / median_seconds,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
    }


def benchmark(args: argparse.Namespace):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the H20 benchmark.')
    inputs = _inputs(args)
    rows = [
        _measure(args, inputs, _forward, 'state_moe_static_chunk_fwd'),
        _measure(args, inputs, _forward_backward, 'state_moe_static_chunk_fwdbwd'),
    ]
    fieldnames = list(rows[0])
    print(','.join(fieldnames))
    for row in rows:
        print(','.join(str(row[field]) for field in fieldnames))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--length', type=int, default=4096)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--key-dim', type=int, default=64)
    parser.add_argument('--value-dim', type=int, default=128)
    parser.add_argument('--experts', type=int, default=16)
    parser.add_argument('--topk', type=int, default=2)
    parser.add_argument('--chunk-size', type=int, default=64)
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='bfloat16')
    parser.add_argument('--checkpoint-chunks', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--output')
    benchmark(parser.parse_args())
