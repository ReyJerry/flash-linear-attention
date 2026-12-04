# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Compare current H20 read-weight gradients with the reference recurrence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    if not torch.cuda.is_available():
        print(json.dumps({'status': 'skipped', 'reason': 'CUDA is unavailable'}))
        return 0

    sys.path.insert(0, str(ROOT))
    from fla.ops.state_moe import state_moe_recurrent, state_moe_recurrent_ref

    torch.manual_seed(17)
    device = torch.device('cuda')
    batch, length, heads, key_dim, value_dim, experts, read_topk = 1, 5, 2, 64, 128, 4, 2
    q = torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.float32, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=torch.float32, requires_grad=True)
    g = torch.full((batch, length, heads), -0.1, device=device, dtype=torch.float32, requires_grad=True)
    beta = torch.full((batch, length, heads), 0.2, device=device, dtype=torch.float32, requires_grad=True)
    write_idx = torch.zeros(batch, length, device=device, dtype=torch.int32)
    read_idx = torch.tensor([[[1, 2]] * length], device=device, dtype=torch.int32)
    read_weight = torch.tensor(
        [[[0.25, 0.75]] * length], device=device, dtype=torch.float32, requires_grad=True
    )
    initial_state = torch.randn(batch, heads, experts, key_dim, value_dim, device=device, dtype=torch.float32)
    upstream = torch.randn(batch, length, heads, value_dim, device=device, dtype=torch.float32)

    actual_output, _ = state_moe_recurrent(
        q, k, v, g, beta, write_idx, read_idx, read_weight,
        initial_state=initial_state, num_experts=experts,
    )
    actual_grad = torch.autograd.grad((actual_output * upstream).sum(), read_weight)[0]

    ref_weight = read_weight.detach().clone().requires_grad_()
    expected_output, _ = state_moe_recurrent_ref(
        q.detach(), k.detach(), v.detach(), g.detach(), beta.detach(), write_idx, read_idx, ref_weight,
        initial_state=initial_state, num_experts=experts,
    )
    expected_grad = torch.autograd.grad((expected_output * upstream).sum(), ref_weight)[0]

    max_abs = (actual_grad - expected_grad).abs().max().item()
    result = {
        'status': 'failed' if not torch.allclose(actual_grad, expected_grad, atol=2e-4, rtol=2e-4) else 'passed',
        'shape': [batch, length, heads, key_dim, value_dim],
        'value_tiles': value_dim // 16,
        'max_abs_read_weight_grad_error': max_abs,
        'actual_grad': actual_grad.detach().cpu().tolist(),
        'expected_grad': expected_grad.detach().cpu().tolist(),
    }
    print(json.dumps(result, indent=2))
    return int(result['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
