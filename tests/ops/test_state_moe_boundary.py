# Copyright (c) 2026, State MoE GDN Round 1 contributors

import pytest
import torch

import fla.ops.state_moe.boundary as boundary_ops
from fla.ops.state_moe.boundary import _build_compact_events
from fla.ops.state_moe.boundary import _build_compact_write_events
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


def test_fixed_routes_use_one_full_sequence_transition(monkeypatch):
    inputs = _inputs(batch=1, length=12, heads=1, key_dim=4, value_dim=5, experts=3)
    write_idx = torch.tensor([[0, 1, 0, 2, 1, 0, 2, 2, 1, 0, 1, 2]], dtype=torch.long)
    read_idx = torch.stack(
        [(write_idx + 1).remainder(3), (write_idx + 2).remainder(3)], dim=-1
    )
    read_weight = torch.full(read_idx.shape, 0.5)
    call_lengths = []
    original = boundary_ops.naive_recurrent_gated_delta_rule

    def counted_transition(*args, **kwargs):
        call_lengths.append(args[0].shape[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(boundary_ops, "naive_recurrent_gated_delta_rule", counted_transition)
    full_output, full_final = state_moe_boundary_ref(
        *inputs[:5],
        write_idx=write_idx,
        read_idx=read_idx,
        read_weight=read_weight,
        refresh_interval=3,
        kernel_tile_size=2,
        output_final_state=True,
    )
    full_call_count = len(call_lengths)
    full_call_lengths = tuple(call_lengths)
    call_lengths.clear()
    windowed_output, windowed_final, _ = state_moe_boundary_ref(
        *inputs[:5],
        write_idx=write_idx,
        read_idx=read_idx,
        read_weight=read_weight,
        refresh_interval=3,
        kernel_tile_size=2,
        output_final_state=True,
        return_metadata=True,
    )

    assert full_call_count == 3
    assert full_call_lengths == (12, 12, 12)
    assert len(call_lengths) == full_call_count * 4
    torch.testing.assert_close(full_output, windowed_output, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(full_final, windowed_final, atol=2e-6, rtol=2e-6)


def test_dynamic_routes_batch_read_metadata_after_write_scan(monkeypatch):
    inputs = _inputs(batch=1, length=12, heads=1, key_dim=4, value_dim=5, experts=3)
    write_calls = []
    full_calls = []
    original_write = boundary_ops._compact_write_window_reference
    original_full = boundary_ops._compact_window_reference

    def counted_write(*args, **kwargs):
        write_calls.append(args[1].shape[1])
        return original_write(*args, **kwargs)

    def counted_full(*args, **kwargs):
        full_calls.append(args[1].shape[1])
        return original_full(*args, **kwargs)

    monkeypatch.setattr(boundary_ops, "_compact_write_window_reference", counted_write)
    monkeypatch.setattr(boundary_ops, "_compact_window_reference", counted_full)
    fast_output, fast_final, fast_meta = state_moe_boundary_ref(
        *inputs[:6],
        index_proj=inputs[6],
        gamma=inputs[7],
        refresh_interval=3,
        kernel_tile_size=2,
        read_topk=2,
        output_final_state=True,
        return_metadata=True,
    )
    assert write_calls == [3, 3, 3, 3]
    assert full_calls == [12]
    write_calls.clear()
    full_calls.clear()
    windowed_output, windowed_final, windowed_meta = state_moe_boundary_ref(
        *inputs[:6],
        index_proj=inputs[6],
        gamma=inputs[7],
        refresh_interval=3,
        kernel_tile_size=2,
        read_topk=2,
        output_final_state=True,
        return_metadata=True,
        full_sequence=False,
    )
    assert write_calls == []
    assert full_calls == [3, 3, 3, 3]
    torch.testing.assert_close(fast_output, windowed_output, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(fast_final, windowed_final, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(fast_meta["read_idx"], windowed_meta["read_idx"])
    torch.testing.assert_close(fast_meta["read_weight"], windowed_meta["read_weight"], atol=2e-6, rtol=2e-6)
    assert fast_meta["dispatch_path"] == "write_only_boundary_scan+full_sequence_sparse_read"


def test_public_dynamic_path_forwards_checkpoint_setting(monkeypatch):
    inputs = _inputs(batch=1, length=8, heads=1, key_dim=4, value_dim=5, experts=3)
    observed = []
    original = boundary_ops._build_dynamic_boundary_metadata

    def counted_metadata(*args, **kwargs):
        observed.append(args[-1])
        return original(*args, **kwargs)

    monkeypatch.setattr(boundary_ops, "_build_dynamic_boundary_metadata", counted_metadata)
    state_moe_boundary(
        *inputs[:6],
        index_proj=inputs[6],
        gamma=inputs[7],
        refresh_interval=3,
        kernel_tile_size=2,
        read_topk=2,
    )
    assert observed == [True]


def test_dynamic_reference_path_keeps_boundary_state_gradients():
    base = _inputs(batch=1, length=8, heads=1, key_dim=4, value_dim=5, experts=3)
    tensors = [tensor.detach().clone().requires_grad_() for tensor in base]
    output, final = state_moe_boundary_ref(
        *tensors[:6],
        index_proj=tensors[6],
        gamma=tensors[7],
        refresh_interval=3,
        kernel_tile_size=2,
        read_topk=2,
        output_final_state=True,
    )
    (output.square().float().mean() + 0.1 * final.square().float().mean()).backward()
    for tensor in tensors[1:5]:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_compact_write_events_preserve_batch_expert_causality():
    write_idx = torch.tensor([[1, 0, 1, 2], [2, 2, 0, 1]], dtype=torch.int64)
    event_tokens, event_is_write, streams, cu_seqlens = _build_compact_write_events(write_idx, num_experts=3)
    assert event_is_write.all()
    assert streams.tolist() == list(range(6))
    assert cu_seqlens.tolist() == [0, 1, 3, 4, 5, 6, 8]
    assert event_tokens.tolist() == [1, 0, 2, 3, 6, 7, 4, 5]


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


def test_compact_metadata_is_device_local_and_write_then_read():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    write_idx = torch.tensor([[0, 1, 0, 2]], device=device, dtype=torch.int64)
    read_idx = torch.tensor([[[0, 2], [1, 0], [2, 1], [0, 1]]], device=device, dtype=torch.int64)
    event_tokens, event_is_write, streams, cu_seqlens, read_positions = _build_compact_events(
        write_idx, read_idx, num_experts=4
    )
    assert event_tokens.device.type == device.type
    assert event_is_write.device.type == device.type
    assert streams.device.type == device.type
    assert cu_seqlens.device.type == device.type
    assert read_positions.device.type == device.type
    # The event shared by token 0 and expert 0 is marked as a write, so its
    # official GDN output observes the write before the read is gathered.
    read_positions = read_positions.reshape_as(read_idx)
    assert event_is_write[read_positions[0, 0, 0]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the Triton metadata path")
def test_gpu_native_boundary_metadata_matches_cpu_key_path():
    write_idx = torch.tensor(
        [[0, 1, 0, 2, 3, 1, 4], [2, 2, 1, 0, 4, 3, 0]],
        dtype=torch.int32,
    )
    read_idx = torch.tensor(
        [
            [[0, 2, 1], [1, 0, 3], [2, 4, 0], [3, 1, 2], [4, 0, 3], [1, 2, 4], [0, 3, 1]],
            [[2, 0, 4], [2, 1, 0], [1, 3, 2], [0, 2, 4], [4, 1, 0], [3, 0, 2], [0, 4, 1]],
        ],
        dtype=torch.int32,
    )
    cpu_metadata = _build_compact_events(write_idx, read_idx, num_experts=5)
    gpu_metadata = _build_compact_events(write_idx.cuda(), read_idx.cuda(), num_experts=5)
    for cpu_value, gpu_value in zip(cpu_metadata, gpu_metadata):
        torch.testing.assert_close(cpu_value, gpu_value.cpu())
    event_tokens, event_is_write, _, _, read_positions = gpu_metadata
    assert event_tokens.is_cuda
    assert event_is_write.is_cuda
    assert read_positions.is_cuda
    assert read_positions.numel() == read_idx.numel()


def test_boundary_future_perturbation_does_not_change_prefix():
    base = _inputs(batch=1, length=12, heads=1, key_dim=4, value_dim=6, experts=4)
    output, _ = state_moe_boundary(
        *base[:6],
        index_proj=base[6],
        gamma=base[7],
        refresh_interval=4,
        kernel_tile_size=3,
        read_topk=2,
    )
    changed = [tensor.clone() for tensor in base]
    changed[0][:, 8:] += 3.0
    changed[1][:, 8:] -= 2.0
    changed[2][:, 8:] *= -4.0
    changed[3][:, 8:] = changed[3][:, 8:] - 0.2
    changed[4][:, 8:] = changed[4][:, 8:].clamp(0.0, 1.0)
    output_changed, _ = state_moe_boundary(
        *changed[:6],
        index_proj=changed[6],
        gamma=changed[7],
        refresh_interval=4,
        kernel_tile_size=3,
        read_topk=2,
    )
    torch.testing.assert_close(output[:, :8], output_changed[:, :8], atol=2e-5, rtol=2e-5)


def test_boundary_router_and_transition_gradients_are_finite():
    base = _inputs(batch=1, length=10, heads=2, key_dim=5, value_dim=7, experts=4)
    tensors = [tensor.detach().clone().requires_grad_() for tensor in base]
    output, final = state_moe_boundary(
        *tensors[:6],
        index_proj=tensors[6],
        gamma=tensors[7],
        refresh_interval=4,
        kernel_tile_size=3,
        read_topk=2,
        output_final_state=True,
    )
    (output.float().square().mean() + 0.1 * final.float().square().mean()).backward()
    for tensor in tensors:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad.float()).all()
    assert tensors[5].grad.abs().sum() > 0
    assert tensors[6].grad.abs().sum() > 0
    assert tensors[7].grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the official chunk path")
def test_official_boundary_tile_sizes_match_bf16_reference():
    inputs = _inputs(batch=1, length=37, heads=2, key_dim=8, value_dim=16, experts=4, dtype=torch.bfloat16)
    inputs = tuple(tensor.cuda() for tensor in inputs)
    output_16, final_16 = state_moe_boundary(
        *inputs[:6], index_proj=inputs[6], gamma=inputs[7],
        refresh_interval=7, kernel_tile_size=16, read_topk=2, output_final_state=True,
    )
    output_32, final_32 = state_moe_boundary(
        *inputs[:6], index_proj=inputs[6], gamma=inputs[7],
        refresh_interval=7, kernel_tile_size=32, read_topk=2, output_final_state=True,
    )
    torch.testing.assert_close(output_16.float(), output_32.float(), atol=8e-2, rtol=8e-2)
    torch.testing.assert_close(final_16.float(), final_32.float(), atol=8e-2, rtol=8e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the official chunk path")
def test_official_boundary_backward_has_finite_router_gradients():
    base = _inputs(batch=1, length=29, heads=2, key_dim=8, value_dim=16, experts=4, dtype=torch.bfloat16)
    tensors = tuple(tensor.cuda().detach().requires_grad_() for tensor in base)
    output, final = state_moe_boundary(
        *tensors[:6],
        index_proj=tensors[6],
        gamma=tensors[7],
        refresh_interval=7,
        kernel_tile_size=16,
        read_topk=2,
        output_final_state=True,
    )
    (output.float().square().mean() + 0.1 * final.float().square().mean()).backward()
    for tensor in tensors:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad.float()).all()
    assert tensors[5].grad.abs().sum() > 0
    assert tensors[6].grad.abs().sum() > 0
    assert tensors[7].grad.abs().sum() > 0
