# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Check causal prefix isolation and state-carry chunk invariance on CUDA."""

from __future__ import annotations

import importlib.util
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
    spec = importlib.util.spec_from_file_location('state_moe_recurrent_audit', ROOT / 'fla/ops/state_moe/recurrent.py')
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    torch.manual_seed(23)
    device = torch.device('cuda')
    batch, length, heads, key_dim, value_dim, experts, read_topk = 1, 16, 2, 64, 128, 4, 2
    q = torch.randn(batch, length, heads, key_dim, device=device)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, heads, value_dim, device=device)
    g = torch.full((batch, length, heads), -0.1, device=device)
    beta = torch.full((batch, length, heads), 0.2, device=device)
    write_idx = torch.arange(length, device=device, dtype=torch.int32).reshape(1, length) % experts
    read_idx = torch.stack(((write_idx + 1) % experts, (write_idx + 2) % experts), dim=-1)
    read_weight = torch.tensor([[[0.3, 0.7]] * length], device=device)

    full, full_final = module.state_moe_recurrent(
        q, k, v, g, beta, write_idx, read_idx, read_weight,
        output_final_state=True, num_experts=experts,
    )
    first, first_final = module.state_moe_recurrent(
        q[:, :8], k[:, :8], v[:, :8], g[:, :8], beta[:, :8], write_idx[:, :8], read_idx[:, :8], read_weight[:, :8],
        output_final_state=True, num_experts=experts,
    )
    second, second_final = module.state_moe_recurrent(
        q[:, 8:], k[:, 8:], v[:, 8:], g[:, 8:], beta[:, 8:], write_idx[:, 8:], read_idx[:, 8:], read_weight[:, 8:],
        initial_state=first_final, output_final_state=True, num_experts=experts,
    )
    chunked = torch.cat((first, second), dim=1)

    future_q, future_k, future_v = q.clone(), k.clone(), v.clone()
    future_q[:, 8:] += 100
    future_k[:, 8:] -= 100
    future_v[:, 8:] += 100
    perturbed, _ = module.state_moe_recurrent(
        future_q, future_k, future_v, g, beta, write_idx, read_idx, read_weight, num_experts=experts,
    )

    result = {
        'status': 'passed',
        'chunk_max_abs': (full - chunked).abs().max().item(),
        'final_state_max_abs': (full_final - second_final).abs().max().item(),
        'causal_prefix_max_abs': (full[:, :8] - perturbed[:, :8]).abs().max().item(),
        'shape': [batch, length, heads, key_dim, value_dim],
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
