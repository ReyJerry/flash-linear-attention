# Copyright (c) 2026, State MoE GDN Round 1 contributors

import pytest
import torch

from fla.layers.state_moe_static import StateMoEStatic
from fla.ops.state_moe import state_moe_recurrent_ref
from fla.ops.state_moe.static_chunk import (
    _build_static_write_stream,
    _compact_static_writes,
    _static_write_only_reference,
    static_state_moe_chunk,
    static_state_moe_sparse_readout,
    static_state_moe_write_only,
)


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


def test_static_write_only_metadata_contains_only_write_events():
    write_idx = torch.tensor([[0, 0, 2, 0, 2]], dtype=torch.int32)
    event_tokens, streams, cu_seqlens = _build_static_write_stream(write_idx, num_experts=4)

    assert event_tokens.numel() == write_idx.numel()
    assert streams.tolist() == [0, 1, 2, 3]
    assert event_tokens.tolist() == [0, 1, 3, 2, 4]
    assert cu_seqlens.tolist() == [0, 3, 3, 5, 5]


def test_static_write_only_sparse_readout_matches_chunk_reference():
    inputs = _inputs(length=13, heads=2, key_dim=16, value_dim=24, experts=4, dtype=torch.float32)
    with torch.no_grad():
        actual, actual_final = static_state_moe_write_only(
            *inputs,
            num_experts=4,
            output_final_state=True,
            chunk_size=4,
        )
        expected, expected_final = static_state_moe_chunk(
            *inputs,
            num_experts=4,
            output_final_state=True,
            chunk_size=4,
            checkpoint_chunks=False,
        )
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=2e-5)
    torch.testing.assert_close(actual_final, expected_final, rtol=0.0, atol=2e-5)


def test_static_sparse_readout_autograd_fragment_has_finite_gradients():
    inputs = _inputs(length=13, heads=2, key_dim=16, value_dim=24, experts=4, dtype=torch.float32)
    q, k, v, decay, beta, write_idx, read_idx, read_weight = inputs
    event_tokens, _, cu_seqlens = _build_static_write_stream(write_idx, num_experts=4)
    _, event_k, event_v, event_g, event_beta = _compact_static_writes(
        q, k, v, decay, beta, event_tokens
    )
    initial_state = torch.zeros(1, 2, 4, 16, 24)
    with torch.no_grad():
        chunk_states, event_v_new, event_g_cumsum, _ = _static_write_only_reference(
            event_k,
            event_v,
            event_g,
            event_beta,
            initial_state.permute(0, 2, 1, 3, 4).reshape(4, 2, 16, 24),
            cu_seqlens,
            chunk_size=4,
        )

    differentiable = [
        q.detach().clone().requires_grad_(),
        event_k.detach().clone().requires_grad_(),
        event_v_new.detach().clone().requires_grad_(),
        event_g_cumsum.detach().clone().requires_grad_(),
        chunk_states.detach().clone().requires_grad_(),
        initial_state.detach().clone().requires_grad_(),
        read_weight.detach().clone().requires_grad_(),
    ]
    output = static_state_moe_sparse_readout(
        q=differentiable[0],
        event_k=differentiable[1],
        read_idx=read_idx,
        read_weight=differentiable[-1],
        event_tokens=event_tokens,
        cu_seqlens=cu_seqlens,
        chunk_states=differentiable[4],
        event_v_new=differentiable[2],
        event_g_cumsum=differentiable[3],
        initial_state=differentiable[5],
        chunk_size=4,
    )
    output.float().square().mean().backward()
    for tensor in differentiable:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad.float()).all()


def test_static_write_only_full_path_remains_inference_only():
    inputs = _inputs(length=5, heads=1, key_dim=8, value_dim=12, experts=3, dtype=torch.float32)
    with pytest.raises(RuntimeError, match='inference-only'):
        static_state_moe_write_only(
            *inputs,
            num_experts=3,
            chunk_size=4,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for the H20 autograd readout fragment.')
def test_static_sparse_readout_autograd_fragment_bf16_h20_shape():
    device = torch.device('cuda')
    batch, length, heads, key_dim, value_dim, experts, topk = 1, 5, 2, 8, 12, 3, 2
    q = torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    write_idx = torch.tensor([[0, 1, 2, 0, 1]], device=device, dtype=torch.int32)
    read_idx = torch.stack([(write_idx + offset + 1).remainder(experts) for offset in range(topk)], dim=-1)
    read_weight = torch.softmax(
        torch.randn(batch, length, topk, device=device, dtype=torch.float32), dim=-1
    ).requires_grad_()
    event_tokens, _, cu_seqlens = _build_static_write_stream(write_idx, num_experts=experts)
    event_count = event_tokens.numel()
    chunk_count = int((cu_seqlens[1:] - cu_seqlens[:-1]).clamp_min(0).add(3).div(4).sum().item())
    event_k = torch.randn(1, event_count, heads, key_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    event_v_new = torch.randn(1, event_count, heads, value_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    event_g_cumsum = (-0.1 * torch.rand(1, event_count, heads, device=device, dtype=torch.float32)).requires_grad_()
    chunk_states = torch.randn(1, chunk_count, heads, key_dim, value_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    initial_state = torch.randn(batch, heads, experts, key_dim, value_dim, device=device, dtype=torch.float32, requires_grad=True)

    output = static_state_moe_sparse_readout(
        q=q,
        event_k=event_k,
        read_idx=read_idx,
        read_weight=read_weight,
        event_tokens=event_tokens,
        cu_seqlens=cu_seqlens,
        chunk_states=chunk_states,
        event_v_new=event_v_new,
        event_g_cumsum=event_g_cumsum,
        initial_state=initial_state,
        chunk_size=4,
    )
    output.float().square().mean().backward()
    assert output.shape == (batch, length, heads, value_dim)
    assert torch.isfinite(output.float()).all()
    for tensor in (q, event_k, event_v_new, event_g_cumsum, chunk_states, initial_state, read_weight):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad.float()).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for the BF16 write-only path.')
def test_static_write_only_bf16_real_tile_shape_is_finite_and_causal():
    torch.manual_seed(31)
    device = torch.device('cuda')
    batch, length, heads, key_dim, value_dim, experts, topk = 1, 4096, 8, 64, 128, 16, 2
    q = torch.nn.functional.normalize(
        torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.bfloat16), dim=-1
    )
    k = torch.nn.functional.normalize(
        torch.randn_like(q), dim=-1
    )
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=torch.bfloat16)
    decay = -0.08 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)
    beta = 0.25 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)
    write_idx = torch.arange(length, device=device, dtype=torch.int32).reshape(1, length).remainder(experts)
    read_idx = torch.stack([(write_idx + offset + 1).remainder(experts) for offset in range(topk)], dim=-1)
    read_weight = torch.full((batch, length, topk), 1.0 / topk, device=device, dtype=torch.float32)

    with torch.inference_mode():
        output, final_state = static_state_moe_write_only(
            q, k, v, decay, beta, write_idx, read_idx, read_weight,
            num_experts=experts, output_final_state=True, chunk_size=64,
        )
        changed = q.clone()
        changed[:, length // 2:] += 0.5
        changed_output, _ = static_state_moe_write_only(
            changed, k, v, decay, beta, write_idx, read_idx, read_weight,
            num_experts=experts, chunk_size=64,
        )

    assert output.shape == (batch, length, heads, value_dim)
    assert final_state.shape == (batch, heads, experts, key_dim, value_dim)
    assert torch.isfinite(output.float()).all()
    assert torch.isfinite(final_state.float()).all()
    torch.testing.assert_close(output[:, : length // 2].float(), changed_output[:, : length // 2].float(), atol=1e-2, rtol=1e-2)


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for the write-only layer path.')
def test_static_layer_write_only_inference_flag():
    layer = StateMoEStatic(
        hidden_size=96,
        head_dim=16,
        num_heads=2,
        num_experts=4,
        read_topk=2,
        use_gate=False,
        use_short_conv=False,
        chunk_size=16,
        write_only_readout=True,
    ).cuda().to(dtype=torch.bfloat16)
    hidden_states = torch.randn(1, 33, 96, device='cuda', dtype=torch.bfloat16)
    with torch.inference_mode():
        output, _, _ = layer(hidden_states)
    assert output.shape == hidden_states.shape
    assert torch.isfinite(output.float()).all()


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
