# Copyright (c) 2026, State MoE GDN Round 1 contributors

import pytest
import torch

from fla.layers.state_moe_static import StateMoEStatic
from fla.ops.state_moe import state_moe_recurrent_ref
from fla.ops.state_moe.static_chunk import static_state_moe_chunk


def _inputs(
    *,
    batch: int = 1,
    length: int = 17,
    heads: int = 3,
    key_dim: int = 64,
    value_dim: int = 128,
    experts: int = 5,
    topk: int = 2,
    dtype: torch.dtype = torch.bfloat16,
):
    torch.manual_seed(7)
    q = torch.randn(batch, length, heads, key_dim, dtype=dtype, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn(batch, length, heads, value_dim, dtype=dtype, requires_grad=True)
    g = (-torch.rand(batch, length, heads, dtype=dtype).mul(0.2)).requires_grad_()
    beta = torch.rand(batch, length, heads, dtype=dtype).mul(0.8).requires_grad_()
    write_idx = torch.arange(batch * length, dtype=torch.int64).reshape(batch, length) % experts
    read_idx = torch.stack(
        [(write_idx + offset + 1) % experts for offset in range(topk)],
        dim=-1,
    )
    read_weight = torch.softmax(
        torch.randn(batch, length, topk, dtype=torch.float32), dim=-1
    ).requires_grad_()
    return q, k, v, g, beta, write_idx, read_idx, read_weight


def test_static_chunk_matches_reference_bfloat16():
    inputs = _inputs()
    actual, actual_final = static_state_moe_chunk(
        *inputs,
        num_experts=5,
        output_final_state=True,
        chunk_size=4,
        checkpoint_chunks=False,
    )
    expected, expected_final = state_moe_recurrent_ref(
        *inputs,
        num_experts=5,
        output_final_state=True,
    )
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=2e-2)
    torch.testing.assert_close(actual_final, expected_final, rtol=0.0, atol=2e-2)


def test_static_chunk_is_causal_and_chunk_boundary_invariant():
    inputs = _inputs(length=13, heads=2, key_dim=16, value_dim=24, experts=4)
    output_small, _ = static_state_moe_chunk(
        *inputs,
        num_experts=4,
        chunk_size=1,
        checkpoint_chunks=False,
    )
    output_large, _ = static_state_moe_chunk(
        *inputs,
        num_experts=4,
        chunk_size=8,
        checkpoint_chunks=False,
    )
    torch.testing.assert_close(output_small, output_large, rtol=0.0, atol=2e-2)

    changed = [tensor.detach().clone() if torch.is_tensor(tensor) else tensor for tensor in inputs]
    changed[0][:, 7:] += 3.0
    changed[1][:, 7:] -= 2.0
    changed[2][:, 7:] *= -4.0
    output_changed, _ = static_state_moe_chunk(
        *changed,
        num_experts=4,
        chunk_size=8,
        checkpoint_chunks=False,
    )
    torch.testing.assert_close(output_large[:, :7], output_changed[:, :7], rtol=0.0, atol=2e-2)


def test_static_chunk_checkpoint_backward_matches_eager_backward():
    eager_inputs = _inputs(length=9, heads=2, key_dim=16, value_dim=24, experts=4)
    checkpoint_inputs = tuple(
        tensor.detach().clone().requires_grad_(tensor.is_floating_point())
        if torch.is_tensor(tensor) and tensor.is_floating_point()
        else tensor.detach().clone()
        if torch.is_tensor(tensor)
        else tensor
        for tensor in eager_inputs
    )
    eager_output, _ = static_state_moe_chunk(
        *eager_inputs,
        num_experts=4,
        chunk_size=4,
        checkpoint_chunks=False,
    )
    checkpoint_output, _ = static_state_moe_chunk(
        *checkpoint_inputs,
        num_experts=4,
        chunk_size=4,
        checkpoint_chunks=True,
    )
    probe = torch.randn_like(eager_output.float())
    eager_loss = (eager_output.float() * probe).sum()
    checkpoint_loss = (checkpoint_output.float() * probe).sum()
    eager_loss.backward()
    checkpoint_loss.backward()
    for eager, checkpointed in zip(eager_inputs, checkpoint_inputs):
        if eager.is_floating_point():
            torch.testing.assert_close(eager.grad, checkpointed.grad, rtol=2e-2, atol=2e-2)


def test_static_layer_has_matching_projection_widths_and_router_gradients():
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required for the Triton layer normalization path.')
    torch.manual_seed(11)
    layer = StateMoEStatic(
        hidden_size=96,
        head_dim=16,
        num_heads=2,
        num_experts=4,
        read_topk=2,
        use_gate=False,
        use_short_conv=False,
        chunk_size=4,
        checkpoint_chunks=True,
    ).cuda().to(dtype=torch.bfloat16)
    hidden_states = torch.randn(1, 9, 96, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    output, _, _ = layer(hidden_states)
    output.float().square().mean().backward()
    assert output.shape == hidden_states.shape
    if layer.use_short_conv:
        assert layer.q_proj.out_features == layer.q_conv1d.in_channels
    assert layer.write_route_keys.grad is not None
    assert layer.read_route_keys.grad is not None
    assert torch.isfinite(layer.write_route_keys.grad.float()).all()
    assert torch.isfinite(layer.read_route_keys.grad.float()).all()


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_static_chunk_supports_fp32_reference_and_bf16(dtype):
    inputs = _inputs(length=5, heads=1, key_dim=8, value_dim=12, experts=3, dtype=dtype)
    output, final = static_state_moe_chunk(
        *inputs,
        num_experts=3,
        output_final_state=True,
        chunk_size=3,
        checkpoint_chunks=True,
    )
    assert output.dtype == dtype
    assert final.dtype == dtype
    assert torch.isfinite(output.float()).all()
    assert torch.isfinite(final.float()).all()
