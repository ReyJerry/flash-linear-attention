# Copyright (c) 2026, State MoE GDN Round 1 contributors

import pytest
import torch

from fla.layers.state_moe_backbone import StateMoEBackbone
from fla.layers.state_moe_boundary import StateMoEBoundary
from fla.layers.state_moe_static import StateMoEStatic


def test_softmax_top1_gate_is_finite_and_differentiable_for_all_logits():
    backbone = StateMoEBackbone(
        hidden_size=16,
        head_dim=4,
        num_heads=2,
        value_dim=8,
        use_gate=False,
        use_short_conv=False,
    )
    logits = torch.tensor(
        [[[0.5, -0.25, 0.125, -0.75], [0.25, 0.0, -0.5, -1.0]]],
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    expected_idx = logits.detach().argmax(dim=-1)

    gate = backbone.compute_write_gate(logits, mode='softmax_top1')
    gate.sum().backward()

    assert torch.equal(expected_idx, logits.detach().argmax(dim=-1))
    assert gate.dtype == torch.float32
    assert torch.isfinite(gate).all()
    assert (gate > 0).all()
    assert torch.isfinite(logits.grad.float()).all()
    assert (logits.grad.float().abs() > 0).all()


def test_softmax_top1_keeps_hard_selection_and_both_layers_accept_mode():
    torch.manual_seed(17)
    static = StateMoEStatic(
        hidden_size=16,
        head_dim=4,
        num_heads=2,
        num_experts=4,
        read_topk=2,
        use_gate=False,
        use_short_conv=False,
        write_gate_mode='softmax_top1',
    )
    boundary = StateMoEBoundary(
        hidden_size=16,
        head_dim=4,
        num_heads=2,
        num_experts=4,
        read_topk=2,
        index_dim=2,
        refresh_interval=4,
        kernel_tile_size=4,
        use_gate=False,
        use_short_conv=False,
        write_gate_mode='softmax_top1',
    )

    assert static.write_gate_mode == 'softmax_top1'
    assert boundary.write_gate_mode == 'softmax_top1'
    q = torch.randn(1, 7, 2, 4)
    k = torch.randn_like(q)
    static_write_idx, _, static_gate, _ = static._route(q, k)
    assert torch.isfinite(static_gate).all()
    assert static_write_idx.dtype == torch.int32

    write_logits = torch.einsum(
        'bthk,ek->bthe',
        k,
        torch.nn.functional.normalize(boundary.route_keys.float(), p=2, dim=-1),
    ).mean(dim=2)
    boundary_write_idx = write_logits.argmax(dim=-1)
    boundary_gate = boundary.compute_write_gate(
        write_logits,
        boundary_write_idx,
        mode=boundary.write_gate_mode,
    )
    assert torch.isfinite(boundary_gate).all()
    assert torch.equal(boundary_write_idx, write_logits.argmax(dim=-1))


def test_default_mode_matches_explicit_historical_selected_sigmoid():
    torch.manual_seed(23)
    default_layer = StateMoEStatic(
        hidden_size=16,
        head_dim=4,
        num_heads=2,
        num_experts=4,
        read_topk=2,
        use_gate=False,
        use_short_conv=False,
    )
    explicit_layer = StateMoEStatic(
        hidden_size=16,
        head_dim=4,
        num_heads=2,
        num_experts=4,
        read_topk=2,
        use_gate=False,
        use_short_conv=False,
        write_gate_mode='selected_sigmoid',
    )
    explicit_layer.load_state_dict(default_layer.state_dict())
    q = torch.randn(1, 7, 2, 4)
    k = torch.randn_like(q)

    default_route = default_layer._route(q, k)
    explicit_route = explicit_layer._route(q, k)
    for default_value, explicit_value in zip(default_route, explicit_route):
        torch.testing.assert_close(default_value, explicit_value, rtol=0.0, atol=0.0)


@pytest.mark.parametrize('layer_cls', [StateMoEStatic, StateMoEBoundary])
def test_write_gate_mode_is_validated(layer_cls):
    with pytest.raises(ValueError, match='write_gate_mode'):
        layer_cls(
            hidden_size=16,
            head_dim=4,
            num_heads=2,
            num_experts=4,
            write_gate_mode='unknown',
        )
