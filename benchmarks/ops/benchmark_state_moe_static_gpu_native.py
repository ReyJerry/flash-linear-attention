# Copyright (c) 2026, State MoE GDN Round 1 contributors

"""Benchmark S's GPU-native compact metadata and official GDN path.

The benchmark includes the fixed-capacity route candidate buffer, device-side
stable dispatch, sparse read gather, and the official GDN chunkwise forward
and backward.  It intentionally does not use ``static_state_moe_chunk``,
which remains the bounded PyTorch reference path.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import torch

from fla.ops.state_moe.mom import _build_compact_events, chunk_state_moe_mom


def _inputs(args: argparse.Namespace):
    device = torch.device('cuda')
    dtype = getattr(torch, args.dtype)
    tokens = args.batch * args.length
    q = torch.randn(args.batch, args.length, args.heads, args.key_dim, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn(args.batch, args.length, args.heads, args.value_dim, device=device, dtype=dtype)
    g = -torch.rand(args.batch, args.length, args.heads, device=device, dtype=torch.float32).mul(0.2)
    beta = torch.rand(args.batch, args.length, args.heads, device=device, dtype=torch.float32)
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
    return q, k, v, g, beta, write_idx, read_idx, read_weight


def _metadata(args, inputs):
    _, _, _, _, _, write_idx, read_idx, _ = inputs
    return _build_compact_events(write_idx, read_idx, args.experts)


def _measure_metadata(args, inputs):
    for _ in range(args.warmup):
        _metadata(args, inputs)
    torch.cuda.synchronize()
    elapsed = []
    for _ in range(args.repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        metadata = _metadata(args, inputs)
        end.record()
        end.synchronize()
        elapsed.append(start.elapsed_time(end) / 1000.0)
    event_tokens, _, streams, cu_seqlens, read_positions = metadata
    return statistics.median(elapsed), event_tokens, streams, cu_seqlens, read_positions


def _run_forward(args, inputs):
    return chunk_state_moe_mom(
        *inputs,
        num_experts=args.experts,
        chunk_size=args.chunk_size,
    )[0]


def _run_forward_backward(args, inputs):
    q, k, v, g, beta, write_idx, read_idx, read_weight = inputs
    differentiable = [
        q.detach().requires_grad_(),
        k.detach().requires_grad_(),
        v.detach().requires_grad_(),
        g.detach().requires_grad_(),
        beta.detach().requires_grad_(),
        write_idx,
        read_idx,
        read_weight.detach().requires_grad_(),
    ]
    output = _run_forward(args, differentiable)
    output.float().square().mean().backward()


def _measure(args, inputs, function):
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


def benchmark(args: argparse.Namespace):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the H20 benchmark.')
    inputs = _inputs(args)
    metadata_seconds, event_tokens, streams, cu_seqlens, read_positions = _measure_metadata(args, inputs)
    forward_seconds = _measure(args, inputs, lambda a, x: _run_forward(a, x).float().sum())
    fwdbwd_seconds = _measure(args, inputs, _run_forward_backward)
    state_bytes = args.batch * args.experts * args.heads * args.key_dim * args.value_dim * 4
    metadata_bytes = (
        event_tokens.numel() * event_tokens.element_size()
        + streams.numel() * streams.element_size()
        + cu_seqlens.numel() * cu_seqlens.element_size()
        + read_positions.numel() * read_positions.element_size()
    )
    row = {
        'variant': 'S_static_gpu_native_compact_metadata',
        'batch': args.batch,
        'length': args.length,
        'heads': args.heads,
        'key_dim': args.key_dim,
        'value_dim': args.value_dim,
        'experts': args.experts,
        'write_topk': 1,
        'read_topk': args.topk,
        'chunk_size': args.chunk_size,
        'dtype': args.dtype,
        'warmup': args.warmup,
        'repeats': args.repeats,
        'compact_events': event_tokens.numel(),
        'candidate_events': args.batch * args.length * (args.topk + 1),
        'metadata_bytes': metadata_bytes,
        'state_bytes_fp32': state_bytes,
        'metadata_seconds': metadata_seconds,
        'forward_seconds': forward_seconds,
        'fwdbwd_seconds': fwdbwd_seconds,
        'forward_tokens_per_second': args.batch * args.length / forward_seconds,
        'fwdbwd_tokens_per_second': args.batch * args.length / fwdbwd_seconds,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
        'metadata_path': 'triton_candidate_keys+device_sort+prefix_inverse',
        'transition_path': 'official_gdn_chunkwise_use_graph',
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
    parser.add_argument('--topk', type=int, default=2)
    parser.add_argument('--chunk-size', type=int, choices=(16, 32, 64), default=64)
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='bfloat16')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--output')
    benchmark(parser.parse_args())
