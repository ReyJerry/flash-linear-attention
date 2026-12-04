# Copyright (c) 2026, State MoE GDN Round 1 contributors

import pytest
import torch

from fla.ops.gated_delta_rule import naive_recurrent_gated_delta_rule
from fla.ops.state_moe import state_moe_recurrent, state_moe_recurrent_ref


def _routes(batch: int, length: int, experts: int, kr: int, device: str):
    write_idx = torch.arange(batch * length, device=device, dtype=torch.int32).reshape(batch, length) % experts
    read_idx = torch.empty(batch, length, kr, device=device, dtype=torch.int32)
    for r in range(kr):
        read_idx[..., r] = (write_idx + r + 1) % experts
    read_weight = torch.full((batch, length, kr), 1.0 / kr, device=device)
    return write_idx, read_idx, read_weight


@pytest.mark.parametrize('shape', [(1, 11, 2, 8, 16), (2, 17, 1, 7, 13)])
def test_state_moe_recurrent_matches_reference(shape):
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required for the Triton implementation.')
    batch, length, heads, key_dim, value_dim = shape
    device = 'cuda'
    q = torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=torch.float32)
    g = torch.randn(batch, length, heads, device=device, dtype=torch.float32).mul(-0.2)
    beta = torch.sigmoid(torch.randn_like(g))
    write_idx, read_idx, read_weight = _routes(batch, length, 4, 2, device)
    initial_state = torch.randn(batch, heads, 4, key_dim, value_dim, device=device, dtype=torch.float32)

    actual, actual_final = state_moe_recurrent(
        q, k, v, g, beta, write_idx, read_idx, read_weight,
        initial_state=initial_state, output_final_state=True, num_experts=4,
    )
    expected, expected_final = state_moe_recurrent_ref(
        q, k, v, g, beta, write_idx, read_idx, read_weight,
        initial_state=initial_state, output_final_state=True, num_experts=4,
    )
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual_final, expected_final, atol=2e-5, rtol=2e-5)


def test_state_moe_e1_matches_gdn_reference():
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required for the Triton implementation.')
    batch, length, heads, key_dim, value_dim = 1, 13, 2, 8, 12
    device = 'cuda'
    q = torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=torch.float32)
    g = torch.randn(batch, length, heads, device=device, dtype=torch.float32).mul(-0.2)
    beta = torch.sigmoid(torch.randn(batch, length, heads, device=device, dtype=torch.float32))
    write_idx = torch.zeros(batch, length, device=device, dtype=torch.int32)
    read_idx = torch.zeros(batch, length, 1, device=device, dtype=torch.int32)
    read_weight = torch.ones(batch, length, 1, device=device, dtype=torch.float32)

    actual, actual_final = state_moe_recurrent(
        q, k, v, g, beta, write_idx, read_idx, read_weight,
        output_final_state=True, num_experts=1,
    )
    expected, expected_final = naive_recurrent_gated_delta_rule(
        q, k, v, beta, g, output_final_state=True,
    )
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual_final[:, :, 0], expected_final, atol=2e-5, rtol=2e-5)


def test_state_moe_backward_matches_reference():
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required for the Triton implementation.')
    torch.manual_seed(7)
    batch, length, heads, key_dim, value_dim, experts, kr = 1, 7, 1, 4, 5, 3, 2
    device = 'cuda'
    tensors = [
        torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.float32, requires_grad=True),
        torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.float32, requires_grad=True),
        torch.randn(batch, length, heads, value_dim, device=device, dtype=torch.float32, requires_grad=True),
        torch.randn(batch, length, heads, device=device, dtype=torch.float32).mul(-0.2).detach().requires_grad_(),
        torch.sigmoid(torch.randn(batch, length, heads, device=device, dtype=torch.float32)).detach().requires_grad_(),
        torch.softmax(torch.randn(batch, length, kr, device=device, dtype=torch.float32), dim=-1).detach().requires_grad_(),
    ]
    q, k, v, g, beta, read_weight = tensors
    write_idx, read_idx, _ = _routes(batch, length, experts, kr, device)
    actual, _ = state_moe_recurrent(q, k, v, g, beta, write_idx, read_idx, read_weight, num_experts=experts)
    actual.sum().backward()
    actual_grads = [x.grad.detach().clone() for x in tensors]

    ref_tensors = [x.detach().clone().requires_grad_() for x in tensors]
    ref, _ = state_moe_recurrent_ref(*ref_tensors[:5], write_idx, read_idx, ref_tensors[5], num_experts=experts)
    ref.sum().backward()
    for actual_grad, ref_tensor in zip(actual_grads, ref_tensors):
        torch.testing.assert_close(actual_grad, ref_tensor.grad, atol=2e-5, rtol=2e-5)


def test_state_moe_read_weight_gradient_reduces_heads_and_value_tiles():
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required for the Triton implementation.')
    torch.manual_seed(19)
    batch, length, heads, key_dim, value_dim, experts, kr = 1, 9, 3, 8, 32, 4, 2
    device = 'cuda'
    tensors = [
        torch.randn(batch, length, heads, key_dim, device=device, requires_grad=True),
        torch.randn(batch, length, heads, key_dim, device=device, requires_grad=True),
        torch.randn(batch, length, heads, value_dim, device=device, requires_grad=True),
        torch.randn(batch, length, heads, device=device).mul(-0.1).detach().requires_grad_(),
        torch.sigmoid(torch.randn(batch, length, heads, device=device)).detach().requires_grad_(),
        torch.softmax(torch.randn(batch, length, kr, device=device), dim=-1).detach().requires_grad_(),
    ]
    q, k, v, g, beta, read_weight = tensors
    write_idx = torch.arange(length, device=device, dtype=torch.int32).reshape(1, length) % experts
    read_idx = torch.empty(batch, length, kr, device=device, dtype=torch.int32)
    read_idx[..., 0] = write_idx
    read_idx[..., 1] = (write_idx + 2) % experts
    actual, _ = state_moe_recurrent(q, k, v, g, beta, write_idx, read_idx, read_weight, num_experts=experts)
    actual.sum().backward()
    actual_grad = read_weight.grad.detach().clone()
    refs = [tensor.detach().clone().requires_grad_() for tensor in tensors]
    expected, _ = state_moe_recurrent_ref(*refs[:5], write_idx, read_idx, refs[5], num_experts=experts)
    expected.sum().backward()
    torch.testing.assert_close(actual_grad, refs[5].grad, atol=2e-5, rtol=2e-5)

