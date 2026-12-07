# Copyright (c) 2026, State MoE GDN Round 1 contributors

import pytest
import torch

from fla.layers.state_moe_mom import StateMoEMoM
from fla.ops.state_moe.mom import chunk_state_moe_mom, state_moe_mom_ref
from fla.ops.state_moe.mom_m1 import build_m1_write_plan, chunk_state_moe_m1


def test_m1_write_plan_is_stable_int32_and_lossless_for_empty_streams():
    write_idx = torch.tensor([[3, 0, 3, 1, 0, 7, 3], [1, 1, 6, 0, 6, 1, 0]], dtype=torch.int64)
    plan = build_m1_write_plan(write_idx, num_experts=8)
    sorted_tokens = plan['sorted_token_ids']
    inverse = plan['inverse']
    stream_ids = plan['sorted_stream_ids']

    assert sorted_tokens.numel() == write_idx.numel()
    assert inverse.dtype == torch.int32
    assert plan['cu_seqlens'].dtype == torch.int32
    assert torch.equal(sorted_tokens[inverse.long()], torch.arange(write_idx.numel()))
    assert bool((stream_ids[1:] >= stream_ids[:-1]).all())
    assert int(plan['stream_counts'][2]) == 0
    assert int(plan['stream_counts'][4]) == 0
    assert int(plan['stream_counts'][5]) == 0
    expected_counts = torch.bincount(plan['sorted_stream_ids'].long(), minlength=16).to(torch.int32)
    assert torch.equal(plan['stream_counts'], expected_counts)
    assert plan['write_rows'] == write_idx.numel()
    assert plan['metadata_backend'] == 'torch_stable_sort'


def test_m1_rejects_read_routes_that_are_not_strict_write_routes():
    write_idx = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    read_idx = torch.tensor([[[0], [0], [2]]], dtype=torch.int32)
    with pytest.raises(ValueError, match='read_idx'):
        chunk_state_moe_m1(
            torch.randn(1, 3, 1, 4),
            torch.randn(1, 3, 1, 4),
            torch.randn(1, 3, 1, 5),
            -0.1 * torch.ones(1, 3, 1),
            0.5 * torch.ones(1, 3, 1),
            write_idx,
            read_idx,
            torch.ones(1, 3, 1),
            num_experts=3,
        )


def test_m1_softmax_top1_write_gate_has_continuous_router_path_on_cpu():
    torch.manual_seed(20261207)
    layer = StateMoEMoM(
        hidden_size=16,
        head_dim=4,
        num_heads=2,
        num_experts=4,
        read_topk=1,
        use_gate=False,
        use_short_conv=False,
        route_mode='m1_strict',
        write_gate_mode='softmax_top1',
    )
    hidden = torch.randn(2, 9, 16, requires_grad=True)
    metadata = layer.route_health_metadata(hidden)
    assert torch.equal(metadata['read_idx'][..., 0], metadata['write_idx'])
    assert torch.isfinite(metadata['write_gate']).all()
    metadata['write_gate'].square().mean().backward()
    gradient = layer.router.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert (gradient.abs() > 0).sum().item() > layer.num_experts


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for M1 H20 tests.')
def test_m1_bf16_varlen_matches_reference_and_m2_singleton():
    torch.manual_seed(20261206)
    device = torch.device('cuda')
    B, T, H, K, V, E = 2, 19, 2, 8, 16, 4
    q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16)
    g = (-0.12 * torch.rand(B, T, H, device=device, dtype=torch.float32)).requires_grad_()
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)).requires_grad_()
    token_ids = torch.arange(B * T, device=device).reshape(B, T)
    write_idx = (token_ids * 3 + token_ids // 5).remainder(E).to(torch.int32)
    read_idx = write_idx.unsqueeze(-1)
    read_weight = torch.ones(B, T, 1, device=device, dtype=torch.float32)

    actual, actual_final = chunk_state_moe_m1(
        q, k, v, g, beta, write_idx, read_idx, read_weight,
        num_experts=E, output_final_state=True,
    )
    expected, expected_final = state_moe_mom_ref(
        q, k, v, g, beta, write_idx, read_idx, read_weight,
        num_experts=E, output_final_state=True,
    )
    singleton, singleton_final = chunk_state_moe_mom(
        q, k, v, g, beta, write_idx, read_idx, read_weight,
        num_experts=E, output_final_state=True, deduplicate_write_reads=True,
    )
    torch.testing.assert_close(actual.float(), expected.float(), atol=8e-2, rtol=8e-2)
    torch.testing.assert_close(actual_final, expected_final, atol=1.5e-1, rtol=1.5e-1)
    torch.testing.assert_close(actual.float(), singleton.float(), atol=8e-2, rtol=8e-2)
    torch.testing.assert_close(actual_final, singleton_final, atol=1.5e-1, rtol=1.5e-1)

    upstream = torch.randn_like(actual, dtype=torch.float32)
    (actual.float() * upstream).sum().backward()
    for tensor in (g, beta):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for M1 layer tests.')
def test_m1_layer_has_continuous_write_gate_gradient_and_causal_output():
    torch.manual_seed(20261206)
    device = torch.device('cuda')
    layer = StateMoEMoM(
        hidden_size=128,
        head_dim=4,
        num_heads=2,
        num_experts=4,
        read_topk=1,
        use_gate=False,
        use_short_conv=False,
        route_mode='m1_strict',
    ).to(device=device, dtype=torch.bfloat16)
    hidden = torch.randn(2, 65, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    output, _, _, metadata = layer(hidden, return_route_metadata=True)
    assert metadata['read_idx'].shape == (2, 65, 1)
    assert torch.equal(metadata['read_idx'][..., 0], metadata['write_idx'])
    torch.testing.assert_close(metadata['read_weight'], torch.ones_like(metadata['read_weight']))
    assert torch.isfinite(output.float()).all()
    output[:, :32].float().square().mean().backward(retain_graph=True)
    assert layer.router.weight.grad is not None
    assert torch.isfinite(layer.router.weight.grad.float()).all()

    changed = hidden.detach().clone()
    changed[:, 32:] += 3
    changed_output, _, _ = layer(changed)
    torch.testing.assert_close(output[:, :32].float(), changed_output[:, :32].float(), atol=8e-2, rtol=8e-2)
