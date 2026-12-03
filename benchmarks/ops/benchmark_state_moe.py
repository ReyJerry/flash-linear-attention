# Copyright (c) 2026, State MoE GDN Round 1 contributors

"""Warmed H20 benchmark for the compact State MoE forward path.

The benchmark includes GPU metadata construction, compact event dispatch,
sparse readout, and output aggregation.  The current bring-up backward is not
included because it intentionally uses the differentiable reference recurrence.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch

from fla.ops.state_moe import state_moe_recurrent


def _inputs(batch: int, length: int, heads: int, key_dim: int, value_dim: int, experts: int, kr: int, dtype: torch.dtype):
    device = 'cuda'
    q = torch.randn(batch, length, heads, key_dim, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=dtype)
    g = torch.randn(batch, length, heads, device=device, dtype=dtype).mul(-0.1)
    beta = torch.sigmoid(torch.randn(batch, length, heads, device=device, dtype=dtype))
    write_idx = torch.arange(batch * length, device=device, dtype=torch.int32).reshape(batch, length) % experts
    read_idx = torch.empty(batch, length, kr, device=device, dtype=torch.int32)
    for r in range(kr):
        read_idx[..., r] = (write_idx + r + 1) % experts
    read_weight = torch.full((batch, length, kr), 1 / kr, device=device, dtype=torch.float32)
    return q, k, v, g, beta, write_idx, read_idx, read_weight


def benchmark(args: argparse.Namespace):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this benchmark.')
    dtype = getattr(torch, args.dtype)
    inputs = _inputs(args.batch, args.length, args.heads, args.key_dim, args.value_dim, args.experts, args.kr, dtype)
    with torch.no_grad():
        torch.cuda.synchronize()
        cold_start = time.perf_counter()
        state_moe_recurrent(*inputs, num_experts=args.experts)
        torch.cuda.synchronize()
        cold_seconds = time.perf_counter() - cold_start
        for _ in range(args.warmup):
            state_moe_recurrent(*inputs, num_experts=args.experts)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        elapsed = []
        for _ in range(args.repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            state_moe_recurrent(*inputs, num_experts=args.experts)
            end.record()
            end.synchronize()
            elapsed.append(start.elapsed_time(end) / 1000)
        torch.cuda.synchronize()
    median_seconds = statistics.median(elapsed)
    row = {
        'variant': 'state_moe_compact_forward',
        'batch': args.batch,
        'length': args.length,
        'heads': args.heads,
        'key_dim': args.key_dim,
        'value_dim': args.value_dim,
        'experts': args.experts,
        'kr': args.kr,
        'dtype': args.dtype,
        'warmup': args.warmup,
        'repeats': args.repeats,
        'cold_seconds': cold_seconds,
        'median_seconds': median_seconds,
        'tokens_per_second': args.batch * args.length / median_seconds,
        'tokens_per_second_per_gpu': args.batch * args.length / median_seconds,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
        'backward_path': 'reference_bringup',
    }
    fieldnames = list(row)
    print(','.join(fieldnames))
    print(','.join(str(row[field]) for field in fieldnames))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--length', type=int, default=4096)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--key-dim', type=int, default=64)
    parser.add_argument('--value-dim', type=int, default=128)
    parser.add_argument('--experts', type=int, default=16)
    parser.add_argument('--kr', type=int, default=2)
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='bfloat16')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--output')
    benchmark(parser.parse_args())

