# Copyright (c) 2026, State MoE GDN Round 1 contributors

import pytest
import torch

from fla.ops.state_moe.boundary import state_moe_boundary, state_moe_boundary_ref


def _inputs(batch=2, length=11, heads=2, key_dim=6, value_dim=9, experts=4, dtype=torch.float32):
    torch.manual_seed(23)
    q = torch.randn(batch, length, heads, key_dim, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, heads, value_dim, dtype=dtype)
    log_decay = -torch.rand(batch, length, heads, dtype=dtype).mul(0.3)
    beta = torch.sigmoid(torch.randn(batch, length, heads, dtype=dtype))
    route_keys = torch.randn(experts, key_dim, dtype=dtype)
    index_proj = torch.randn(key_dim, 3, dtype=dtype)
    gamma = torch.full((batch, length, heads), 0.25, dtype=dtype)
    return q, k, v, log_decay, beta, route_keys, index_proj, gamma


def test_boundary_matches_reference_and_exposes_checkpoints():
    inputs = _inputs()
    expected, expected_final, expected_meta = state_moe_boundary_ref(
        *inputs[:6],
        index_proj=inputs[6],
        gamma=inputs[7],
        refresh_interval=4,
        kernel_tile_size=3,
        read_topk=2,
        output_final_state=True,
        return_metadata=True,
    )
    actual, actual_final, actual_meta = state_moe_boundary(
        *inputs[:6],
        index_proj=inputs[6],
        gamma=inputs[7],
        refresh_interval=4,
        kernel_tile_size=3,
        read_topk=2,
        output_final_state=True,
        return_metadata=True,
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(actual_final, expected_final, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(actual_meta["read_idx"], expected_meta["read_idx"])
    assert actual_meta["boundary_indices"].tolist() == [0, 4, 8]
    assert actual_meta["boundary_checkpoints"].shape[1] == 3
    assert actual_meta["refresh_interval"] == 4
    assert actual_meta["kernel_tile_size"] == 3


def test_refresh_interval_is_independent_from_kernel_tile_size():
    inputs = _inputs(batch=1, length=13, heads=1, key_dim=5, value_dim=7, experts=3)
    call_args = (*inputs[:6],)
    call_kwargs = {"index_proj": inputs[6], "gamma": inputs[7], "read_topk": 2, "output_final_state": True}
    output_a, final_a = state_moe_boundary(*call_args, refresh_interval=4, kernel_tile_size=2, **call_kwargs)
    output_b, final_b = state_moe_boundary(*call_args, refresh_interval=4, kernel_tile_size=7, **call_kwargs)
    torch.testing.assert_close(output_a, output_b, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(final_a, final_b, atol=2e-6, rtol=2e-6)


def test_boundary_checkpoint_backward_matches_reference():
    torch.manual_seed(31)
    base = _inputs(batch=1, length=9, heads=1, key_dim=4, value_dim=5, experts=3)
    actual_inputs = [tensor.detach().clone().requires_grad_() for tensor in base]
    actual, actual_final = state_moe_boundary(
        *actual_inputs[:6],
        index_proj=actual_inputs[6],
        gamma=actual_inputs[7],
        refresh_interval=3,
        kernel_tile_size=2,
        read_topk=2,
        output_final_state=True,
    )
    (actual.square().float().mean() + 0.1 * actual_final.square().float().mean()).backward()
    actual_grads = [tensor.grad.detach().clone() for tensor in actual_inputs]

    reference_inputs = [tensor.detach().clone().requires_grad_() for tensor in base]
    expected, expected_final = state_moe_boundary_ref(
        *reference_inputs[:6],
        index_proj=reference_inputs[6],
        gamma=reference_inputs[7],
        refresh_interval=3,
        kernel_tile_size=2,
        read_topk=2,
        output_final_state=True,
    )
    (expected.square().float().mean() + 0.1 * expected_final.square().float().mean()).backward()
    for actual_grad, expected_input in zip(actual_grads, reference_inputs):
        torch.testing.assert_close(actual_grad, expected_input.grad, atol=3e-5, rtol=3e-5)
    assert actual_inputs[5].grad.abs().sum() > 0
    assert actual_inputs[6].grad.abs().sum() > 0


@pytest.mark.parametrize("length, refresh_interval", [(10, 4), (13, 5)])
def test_non_divisible_refresh_window(length, refresh_interval):
    inputs = _inputs(batch=1, length=length, heads=1, key_dim=4, value_dim=6, experts=4)
    output, final, metadata = state_moe_boundary(
        *inputs[:6],
        index_proj=inputs[6],
        gamma=inputs[7],
        refresh_interval=refresh_interval,
        kernel_tile_size=3,
        read_topk=2,
        output_final_state=True,
        return_metadata=True,
    )
    assert output.shape == (1, length, 1, 6)
    assert final.shape == (1, 1, 4, 4, 6)
    assert metadata["boundary_checkpoints"].shape[1] == (length + refresh_interval - 1) // refresh_interval
    assert torch.isfinite(output).all()
    assert torch.isfinite(final).all()


def test_bfloat16_forward_uses_finite_fp32_transition_accumulation():
    inputs = _inputs(batch=1, length=7, heads=1, key_dim=4, value_dim=8, experts=3, dtype=torch.bfloat16)
    output, final = state_moe_boundary(
        *inputs[:6],
        index_proj=inputs[6],
        gamma=inputs[7],
        refresh_interval=3,
        kernel_tile_size=2,
        read_topk=2,
        output_final_state=True,
    )
    expected, expected_final = state_moe_boundary_ref(
        *inputs[:6],
        index_proj=inputs[6],
        gamma=inputs[7],
        refresh_interval=3,
        kernel_tile_size=5,
        read_topk=2,
        output_final_state=True,
    )
    assert output.dtype == torch.bfloat16
    assert final.dtype == torch.bfloat16
    assert torch.isfinite(output.float()).all()
    assert torch.isfinite(final.float()).all()
    torch.testing.assert_close(output.float(), expected.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(final.float(), expected_final.float(), atol=2e-2, rtol=2e-2)
