# Copyright (c) 2026, State MoE GDN Round 1 contributors

import pytest
import torch

from fla.layers.state_moe_mom import StateMoEMoM


def test_m2_route_health_metadata_is_sequence_level_and_differentiable_on_cpu():
    torch.manual_seed(20261206)
    layer = StateMoEMoM(
        hidden_size=16,
        head_dim=4,
        num_heads=2,
        num_experts=4,
        read_topk=2,
        use_gate=False,
        use_short_conv=False,
    )
    hidden_states = torch.randn(2, 9, 16, requires_grad=True)
    metadata = layer.route_health_metadata(hidden_states)

    assert metadata['write_idx'].shape == (2, 9)
    assert metadata['read_idx'].shape == (2, 9, 2)
    assert metadata['read_weight'].shape == (2, 9, 2)
    assert metadata['write_gate'].shape == (2, 9)
    assert metadata['beta'].shape == (2, 9, 2)
    assert metadata['log_decay'].shape == (2, 9, 2)
    assert torch.equal(
        metadata['write_idx'].unsqueeze(-1).expand_as(metadata['read_idx']).eq(metadata['read_idx']).any(-1),
        torch.ones(2, 9, dtype=torch.bool),
    )
    torch.testing.assert_close(
        metadata['read_weight'].sum(dim=-1),
        torch.ones(2, 9),
    )
    loss = (
        metadata['read_weight'].square().mean()
        + metadata['write_gate'].mean()
        + metadata['beta'].square().mean()
        + metadata['log_decay'].square().mean()
    )
    loss.backward()
    assert layer.router.weight.grad is not None
    assert torch.isfinite(layer.router.weight.grad).all()
    assert torch.isfinite(hidden_states.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for the BF16 layer check.')
def test_m2_forward_route_health_metadata_and_router_gradient_on_h20():
    torch.manual_seed(20261206)
    device = torch.device('cuda')
    layer = StateMoEMoM(
        hidden_size=128,
        head_dim=4,
        num_heads=2,
        num_experts=4,
        read_topk=2,
        use_gate=False,
        use_short_conv=False,
        chunk_size=64,
    ).to(device=device, dtype=torch.bfloat16)
    hidden_states = torch.randn(1, 65, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    output, _, _, metadata = layer(hidden_states, return_route_metadata=True)

    assert output.shape == (1, 65, 128)
    assert metadata['write_idx'].shape == (1, 65)
    assert metadata['read_idx'].shape == (1, 65, 2)
    assert torch.isfinite(output.float()).all()
    assert torch.isfinite(metadata['read_weight']).all()
    assert torch.equal(
        metadata['write_idx'].unsqueeze(-1).expand_as(metadata['read_idx']).eq(metadata['read_idx']).any(-1),
        torch.ones(1, 65, device=device, dtype=torch.bool),
    )

    output.float().square().mean().backward()
    assert layer.router.weight.grad is not None
    assert torch.isfinite(layer.router.weight.grad.float()).all()
    assert torch.isfinite(hidden_states.grad.float()).all()

