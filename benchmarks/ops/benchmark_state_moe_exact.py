# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Benchmark entry point for the Agent D exact projected-state candidate."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from fla.ops.state_moe.exact import benchmark_exact_projected_state_routing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--length', type=int, default=2048)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--key-dim', type=int, default=64)
    parser.add_argument('--value-dim', type=int, default=128)
    parser.add_argument('--experts', type=int, default=16)
    parser.add_argument('--index-dim', type=int, default=4)
    parser.add_argument('--read-topk', type=int, default=2)
    parser.add_argument('--chunk-size', type=int, default=64)
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='bfloat16')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--forward-only', action='store_true')
    parser.add_argument('--output')
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)
    row = benchmark_exact_projected_state_routing(
        batch=args.batch,
        length=args.length,
        heads=args.heads,
        key_dim=args.key_dim,
        value_dim=args.value_dim,
        experts=args.experts,
        index_dim=args.index_dim,
        read_topk=args.read_topk,
        chunk_size=args.chunk_size,
        dtype=dtype,
        warmup=args.warmup,
        repeats=args.repeats,
        backward=not args.forward_only,
    )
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
    main()
