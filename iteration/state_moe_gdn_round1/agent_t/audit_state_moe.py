# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Report source-level evidence for the State MoE read-weight race."""

from __future__ import annotations

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RECURRENT = ROOT / 'fla/ops/state_moe/recurrent.py'
LAYER = ROOT / 'fla/layers/state_moe.py'


def _line_number(source: str, needle: str) -> int:
    for number, line in enumerate(source.splitlines(), 1):
        if needle in line:
            return number
    raise ValueError(f'Could not find {needle!r}.')


def _line_number_after(source: str, needle: str, start_line: int) -> int:
    for number, line in enumerate(source.splitlines(), 1):
        if number > start_line and needle in line:
            return number
    raise ValueError(f'Could not find {needle!r} after line {start_line}.')


def _collision_evidence(heads: int = 2, value_dim: int = 128, value_tile: int = 16) -> tuple[int, int, list[int]]:
    num_tiles = (value_dim + value_tile - 1) // value_tile
    contributions = []
    for head in range(heads):
        for tile in range(num_tiles):
            # Distinct deterministic partials make an overwrite visible.
            contributions.append((head + 1) * (100 + tile))
    return len(contributions), 1, contributions


def collect_findings() -> list[str]:
    recurrent = RECURRENT.read_text()
    layer = LAYER.read_text()
    findings = []

    allocation_line = _line_number(recurrent, 'dread_weight = torch.zeros(B, T, Kr')
    kernel_write_line = _line_number(recurrent, 'dread_weight_ptr + batch * stride_dread_weight_b')
    bwd_start = _line_number(recurrent, 'def _state_moe_compact_bwd_kernel')
    program_line = _line_number_after(recurrent, 'tile_v = pid % num_v_tiles', bwd_start)
    head_line = _line_number_after(recurrent, 'head = head_batch % H', bwd_start)
    if 'dread_weight = torch.zeros(B, T, Kr' in recurrent:
        findings.append(
            f'FINDING [P0] recurrent.py:{allocation_line}: dread_weight has no head/value-tile partial dimensions.'
        )
    if 'stride_dread_weight_h' not in recurrent and 'stride_dread_weight_nv' not in recurrent:
        findings.append(
            f'FINDING [P0] recurrent.py:{kernel_write_line}: the write address omits head and value-tile strides; '
            f'program ids include tile_v at line {program_line} and head at line {head_line}.'
        )
    if 'tl.atomic_add(dread_weight_ptr' not in recurrent:
        findings.append(
            f'FINDING [P0] recurrent.py:{kernel_write_line}: the shared read-weight destination uses tl.store '
            'without an atomic reduction.'
        )
    if 'write_idx = write_logits.argmax' in layer:
        write_line = _line_number(layer, 'write_idx = write_logits.argmax')
        findings.append(
            f'FINDING [P1] state_moe.py:{write_line}: Write Top-1 is hard argmax, so write-router logits have no '
            'continuous gradient path.'
        )
    if 'ShortConvolution(hidden_size=hidden_size' in layer:
        conv_line = _line_number(layer, 'self.q_conv1d = ShortConvolution(hidden_size=hidden_size')
        findings.append(
            f'FINDING [P1] state_moe.py:{conv_line}: q/k short convolutions are sized from hidden_size while '
            'q_proj/k_proj emit key_dim.'
        )
    fp64_line = _line_number(recurrent, 'to(tl.float64)')
    reverse_line = _line_number(recurrent, 'state = tl.where(is_write, previous_state / alpha, state)')
    findings.append(
        f'FINDING [P1] recurrent.py:{fp64_line} and {reverse_line}: backward uses FP64 state and reconstructs '
        f'previous state by division from the final state, beginning at kernel line {bwd_start}.'
    )
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true', help='return failure when findings are present')
    args = parser.parse_args()

    writer_count, destination_count, contributions = _collision_evidence()
    print(f'root={ROOT}')
    print(f'writer_count={writer_count}')
    print(f'destination_count={destination_count}')
    print(f'expected_reduced_gradient={sum(contributions)}')
    print(f'possible_single_writer_values={sorted(set(contributions))}')
    for finding in collect_findings():
        print(finding)
    return 1 if args.strict and collect_findings() else 0


if __name__ == '__main__':
    raise SystemExit(main())
