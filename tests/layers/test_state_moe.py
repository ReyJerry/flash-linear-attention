# Copyright (c) 2026, State MoE GDN Round 1 contributors

import pytest
import torch

from fla.layers.state_moe import StateMoE


def test_state_moe_layer_smoke():
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required for the Triton implementation.')
    layer = StateMoE(hidden_size=512, head_dim=64, num_heads=8, num_experts=16, read_topk=2, use_short_conv=False).cuda().to(torch.bfloat16)
    hidden_states = torch.randn(1, 64, 512, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    output, _, _ = layer(hidden_states)
    output.float().square().mean().backward()
    assert output.shape == hidden_states.shape
    assert all(torch.isfinite(parameter.grad.float()).all() for parameter in layer.parameters() if parameter.grad is not None)
    assert layer.route_keys.grad is not None

