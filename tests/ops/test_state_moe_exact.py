# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import pytest
import torch

from fla.layers.state_moe_exact import ExactProjectedStateRouting
from fla.ops.state_moe.exact import (
    _build_chunk_write_layout,
    _build_chunk_write_layout_reference,
    _build_compact_transition_adjoint_bridge,
    _run_transition_first_chunk_triton,
    _sparse_readout_partial_backward,
    build_exact_shared_plans,
    exact_projected_state_routing,
    exact_projected_state_routing_fixed_route,
    exact_projected_state_routing_shared,
    exact_projected_state_routing_reference,
)


def test_exact_shared_plan_mapping_checks_selected_rank():
    write_expert = torch.tensor([[0, 1, 0, 1], [1, 1, 0, 0]], dtype=torch.int32)
    read_expert = torch.tensor(
        [[[0, 1], [1, 0], [0, 1], [1, 0]], [[0, 1], [1, 0], [0, 1], [1, 0]]],
        dtype=torch.int32,
    )
    read_weight = torch.full_like(read_expert, 0.5, dtype=torch.float32)
    write_plan, read_plan = build_exact_shared_plans(
        write_expert,
        read_expert,
        read_weight,
        num_experts=2,
        chunk_size=2,
        selected_rank=None,
    )
    assert write_plan.num_events == write_expert.numel()
    assert read_plan.edge_ids.numel() == write_expert.numel() * read_expert.shape[-1]
    selected_rank = read_plan.latest_rank.reshape_as(read_expert)
    _, checked = build_exact_shared_plans(
        write_expert,
        read_expert,
        read_weight,
        num_experts=2,
        chunk_size=2,
        selected_rank=selected_rank,
    )
    assert torch.equal(checked.latest_rank.reshape_as(selected_rank), selected_rank)


def test_exact_fixed_route_shared_autograd_cpu_entry():
    torch.manual_seed(741)
    batch, length, heads, key_dim, value_dim, experts, read_topk = 2, 7, 2, 4, 6, 3, 2
    q = torch.randn(batch, length, heads, key_dim, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn(batch, length, heads, value_dim, requires_grad=True)
    log_decay = torch.full((batch, length, heads), -0.05, requires_grad=True)
    beta = torch.full((batch, length, heads), 0.2, requires_grad=True)
    write_expert = torch.tensor([[0, 1, 0, 1, 0, 2, 0], [2, 2, 1, 0, 1, 0, 2]], dtype=torch.int32)
    read_expert = torch.tensor(
        [
            [[0, 1], [1, 2], [0, 2], [1, 0], [2, 0], [0, 2], [1, 2]],
            [[2, 1], [2, 0], [1, 0], [0, 1], [1, 2], [0, 2], [2, 1]],
        ],
        dtype=torch.int32,
    )
    read_weight = torch.full((batch, length, read_topk), 0.5, requires_grad=True)
    write_gate = torch.full((batch, length), 0.8, requires_grad=True)
    output, final_state, _, _ = exact_projected_state_routing_fixed_route(
        q,
        k,
        v,
        log_decay,
        beta,
        write_expert,
        read_expert,
        read_weight,
        write_gate=write_gate,
        chunk_size=4,
        backend="cpu_reference",
    )
    (output.float().square().mean() + final_state.float().square().mean()).backward()
    for tensor in (q, k, v, log_decay, beta, read_weight, write_gate):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_exact_shared_route_cpu_entry_keeps_route_gradients():
    inputs = _inputs()
    output, final_state, metadata, write_plan, read_plan = exact_projected_state_routing_shared(
        *inputs,
        read_topk=2,
        index_dim=2,
        chunk_size=4,
        backend="cpu_reference",
    )
    assert metadata is not None
    assert write_plan.num_events == inputs[0].shape[0] * inputs[0].shape[1]
    assert read_plan.num_edges == inputs[0].shape[0] * inputs[0].shape[1] * 2
    (output.float().square().mean() + final_state.float().square().mean()).backward()
    for tensor in inputs:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def _inputs(dtype: torch.dtype = torch.float32, requires_grad: bool = True):
    torch.manual_seed(17)
    batch, length, heads, key_dim, value_dim, experts, index_dim = 2, 7, 2, 4, 6, 3, 2
    q = torch.randn(batch, length, heads, key_dim, dtype=dtype, requires_grad=requires_grad)
    k = torch.randn_like(q, requires_grad=requires_grad)
    v = torch.randn(batch, length, heads, value_dim, dtype=dtype, requires_grad=requires_grad)
    log_decay = torch.full((batch, length, heads), -0.08, dtype=dtype, requires_grad=requires_grad)
    beta = torch.full((batch, length, heads), 0.25, dtype=dtype, requires_grad=requires_grad)
    address = torch.randn(experts, key_dim, dtype=dtype, requires_grad=requires_grad)
    index_proj = torch.randn(key_dim, index_dim, dtype=dtype, requires_grad=requires_grad)
    gamma = torch.full((heads,), 0.15, dtype=dtype, requires_grad=requires_grad)
    return q, k, v, log_decay, beta, address, index_proj, gamma


def _loss(output: torch.Tensor, final_state: torch.Tensor | None) -> torch.Tensor:
    result = output.float().square().mean()
    if final_state is not None:
        result = result + 0.1 * final_state.float().square().mean()
    return result


def test_compact_write_layout_reference_is_stable():
    write_expert = torch.tensor([[2, 0, 2, 1, 0, 2]], dtype=torch.int64)
    event_tokens, event_mask, rank_by_token = _build_chunk_write_layout_reference(write_expert, experts=3)
    assert event_tokens.tolist() == [[[1, 4, 0, 0, 0, 0], [3, 0, 0, 0, 0, 0], [0, 2, 5, 0, 0, 0]]]
    assert event_mask.tolist() == [[[True, True, False, False, False, False], [True, False, False, False, False, False], [True, True, True, False, False, False]]]
    assert rank_by_token.tolist() == [[[-1, -1, 0], [0, -1, 0], [0, -1, 1], [0, 0, 1], [1, 0, 1], [1, 0, 2]]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU-native metadata requires CUDA')
def test_compact_write_layout_triton_matches_reference():
    write_expert = torch.tensor(
        [[2, 0, 2, 1, 0, 2, 1, 1], [0, 3, 3, 0, 2, 3, 1, 2]],
        device='cuda',
        dtype=torch.int64,
    )
    candidate = _build_chunk_write_layout(write_expert, experts=4)
    reference = _build_chunk_write_layout_reference(write_expert, experts=4)
    torch.cuda.synchronize()
    for candidate_tensor, reference_tensor in zip(candidate, reference):
        assert torch.equal(candidate_tensor, reference_tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU-native metadata requires CUDA')
def test_compact_write_layout_handles_strided_batch_chunks():
    full_write_expert = torch.tensor(
        [[2, 0, 2, 1, 0, 2, 1], [0, 3, 3, 0, 2, 3, 1]],
        device='cuda',
        dtype=torch.int64,
    )
    chunk_view = full_write_expert[:, 2:7]
    assert not chunk_view.is_contiguous()
    candidate = _build_chunk_write_layout(chunk_view, experts=4)
    reference = _build_chunk_write_layout_reference(chunk_view, experts=4)
    for candidate_tensor, reference_tensor in zip(candidate, reference):
        assert torch.equal(candidate_tensor, reference_tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Triton readout requires CUDA')
def test_triton_tiled_selected_readout_matches_buffered_readout():
    torch.manual_seed(20261207)
    batch, length, heads, key_dim, value_dim, experts, index_dim, read_topk = (
        1, 65, 2, 64, 128, 3, 4, 2
    )
    device = torch.device('cuda')
    q = torch.randn(batch, length, heads, key_dim, device=device)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, heads, value_dim, device=device)
    log_decay = torch.full((batch, length, heads), -0.05, device=device)
    beta = torch.full((batch, length, heads), 0.2, device=device)
    write_expert = torch.tensor(
        [[0, 1, 0, 2, 1, 2, 0] * 9 + [1, 2]], device=device, dtype=torch.int32
    )[:, :length]
    write_gate = torch.sigmoid(torch.randn(batch, length, device=device))
    address = torch.randn(experts, key_dim, device=device)
    index_proj = torch.randn(key_dim, index_dim, device=device)
    gamma = torch.full((heads,), 0.1, device=device)
    state = torch.zeros(batch, heads, experts, key_dim, value_dim, device=device)

    fused = _run_transition_first_chunk_triton(
        state,
        q,
        k,
        v,
        log_decay,
        beta,
        write_expert,
        write_gate,
        address,
        index_proj,
        gamma,
        key_dim**-0.5,
        index_dim,
        read_topk,
        1e-7,
        False,
        return_selected_state=False,
    )
    buffered = _run_transition_first_chunk_triton(
        state,
        q,
        k,
        v,
        log_decay,
        beta,
        write_expert,
        write_gate,
        address,
        index_proj,
        gamma,
        key_dim**-0.5,
        index_dim,
        read_topk,
        1e-7,
        False,
        return_selected_state=True,
    )

    torch.testing.assert_close(fused[0], buffered[0], rtol=3e-4, atol=3e-4)
    torch.testing.assert_close(fused[1], buffered[1], rtol=0.0, atol=0.0)


def test_exact_matches_reference_and_is_chunk_invariant():
    inputs = _inputs()
    reference, reference_state, _ = exact_projected_state_routing_reference(
        *inputs,
        read_topk=2,
        index_dim=2,
        chunk_size=7,
        use_checkpoint=False,
    )
    candidate, candidate_state, _ = exact_projected_state_routing(
        *inputs,
        read_topk=2,
        index_dim=2,
        chunk_size=3,
        use_checkpoint=False,
    )
    assert torch.allclose(candidate, reference, rtol=2e-5, atol=2e-6)
    assert torch.allclose(candidate_state, reference_state, rtol=2e-5, atol=2e-6)


def test_exact_checkpoint_backward_matches_reference_backward():
    reference_inputs = _inputs()
    candidate_inputs = tuple(t.detach().clone().requires_grad_() for t in reference_inputs)
    reference, reference_state, _ = exact_projected_state_routing_reference(
        *reference_inputs,
        read_topk=2,
        index_dim=2,
        chunk_size=7,
        use_checkpoint=False,
    )
    candidate, candidate_state, _ = exact_projected_state_routing(
        *candidate_inputs,
        read_topk=2,
        index_dim=2,
        chunk_size=3,
        use_checkpoint=True,
    )
    _loss(reference, reference_state).backward()
    _loss(candidate, candidate_state).backward()
    assert torch.allclose(candidate, reference, rtol=2e-5, atol=2e-6)
    for candidate_input, reference_input in zip(candidate_inputs, reference_inputs):
        assert candidate_input.grad is not None
        assert reference_input.grad is not None
        assert torch.allclose(candidate_input.grad, reference_input.grad, rtol=3e-4, atol=3e-5)
        assert torch.isfinite(candidate_input.grad).all()
    assert candidate_inputs[6].grad.abs().sum() > 0
    assert candidate_inputs[7].grad.abs().sum() > 0


def test_exact_route_metadata_is_compact_and_causal():
    inputs = _inputs(requires_grad=False)
    output, final_state, metadata = exact_projected_state_routing(
        *inputs,
        read_topk=2,
        index_dim=2,
        chunk_size=3,
        use_checkpoint=False,
        return_metadata=True,
    )
    assert final_state is not None
    assert metadata is not None
    assert metadata.write_expert.dtype == torch.int32
    assert metadata.write_tokens.shape == inputs[0].shape[:2]
    assert metadata.read_expert.shape == (*inputs[0].shape[:2], 2)
    assert torch.allclose(metadata.read_weight.sum(dim=-1), torch.ones_like(metadata.read_weight[..., 0]))
    assert torch.all(metadata.write_offsets[:, 1:] >= metadata.write_offsets[:, :-1])
    assert torch.all(metadata.read_to_write_rank >= -1)
    assert torch.all(metadata.read_to_write_rank < inputs[0].shape[1])
    sorted_key = metadata.write_experts.to(torch.long) * inputs[0].shape[1] + metadata.write_tokens.to(torch.long)
    assert torch.all(sorted_key[:, 1:] >= sorted_key[:, :-1])
    assert torch.isfinite(output).all()


def test_exact_rejects_fp64_formal_inputs():
    inputs = _inputs(dtype=torch.float32, requires_grad=False)
    with pytest.raises(TypeError, match='FP64'):
        exact_projected_state_routing(*tuple(t.double() for t in inputs), use_checkpoint=False)


def test_exact_bfloat16_backward_is_finite_without_fp64_state():
    inputs = _inputs(dtype=torch.bfloat16)
    output, final_state, _ = exact_projected_state_routing(
        *inputs,
        read_topk=2,
        index_dim=2,
        chunk_size=3,
        use_checkpoint=True,
    )
    _loss(output, final_state).backward()
    assert output.dtype == torch.bfloat16
    assert final_state is not None
    assert final_state.dtype == torch.float32
    assert torch.isfinite(output.float()).all()
    assert torch.isfinite(final_state).all()
    for tensor in inputs:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad.float()).all()


def test_exact_sparse_readout_partial_backward_matches_reference_adjoint():
    torch.manual_seed(20261206)
    batch, length, heads, key_dim, value_dim, experts, read_topk, index_dim = 1, 5, 2, 4, 6, 3, 2, 2
    q = torch.randn(batch, length, heads, key_dim)
    address = torch.randn(experts, key_dim)
    index_proj = torch.randn(key_dim, index_dim)
    gamma = torch.randn(heads)
    selected_expert = torch.tensor(
        [[[0, 2], [1, 2], [2, 0], [0, 1], [1, 2]]], dtype=torch.int32
    )
    selected_state = torch.randn(batch, length, read_topk, heads, key_dim, value_dim)
    grad_output = torch.randn(batch, length, heads, value_dim)
    scale = key_dim**-0.5

    explicit = _sparse_readout_partial_backward(
        q, address, index_proj, gamma, selected_expert, selected_state, grad_output, scale, index_dim
    )

    q_ref = q.detach().clone().requires_grad_()
    address_ref = address.detach().clone().requires_grad_()
    index_ref = index_proj.detach().clone().requires_grad_()
    gamma_ref = gamma.detach().clone().requires_grad_()
    state_ref = selected_state.detach().clone().requires_grad_()
    selected_address = address_ref.index_select(0, selected_expert.reshape(-1).long()).reshape(
        batch, length, read_topk, key_dim
    )
    projected_query = torch.einsum('bthk,kj->bthj', q_ref, index_ref)
    projected_state = state_ref[..., :index_dim]
    projected_query_state = torch.einsum('bthk,btrhkj->bthrj', q_ref, projected_state)
    dynamic = torch.einsum('bthj,bthrj->bthr', projected_query, projected_query_state)
    dynamic = dynamic * gamma_ref.reshape(1, 1, heads, 1)
    static = torch.einsum('bthk,btrk->bthr', q_ref, selected_address) * scale
    weights = torch.softmax((static + dynamic).mean(dim=2), dim=-1)
    values = torch.einsum('bthk,btrhkv->bthrv', q_ref * scale, state_ref)
    reference_output = (values * weights[:, :, None, :, None]).sum(dim=3)
    reference_loss = (reference_output * grad_output).sum()
    reference_grads = torch.autograd.grad(
        reference_loss, (q_ref, address_ref, index_ref, gamma_ref, state_ref)
    )

    for actual, expected in zip(explicit, reference_grads):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


def test_exact_transition_adjoint_bridge_aggregates_owner_and_rank_minus_one():
    write_expert = torch.tensor([[1, 0, 1, 2, 0]], dtype=torch.int32)
    event_tokens, event_mask, rank_by_token = _build_chunk_write_layout_reference(write_expert, experts=3)
    state = torch.zeros(1, 2, 3, 4, 5)
    selected_expert = torch.tensor([[[1, 0], [2, 1], [0, 2], [2, 0], [1, 2]]], dtype=torch.int32)
    selected_rank = torch.tensor([[[0, -1], [0, 1], [1, -1], [-1, 1], [1, 0]]], dtype=torch.int32)
    selected_has_write = selected_rank >= 0
    d_selected_state = torch.zeros(1, 5, 2, 2, 4, 5)
    d_selected_state[:, :, 0] = 1.0
    d_selected_state[:, :, 1] = 2.0

    bridge = _build_compact_transition_adjoint_bridge(
        d_selected_state,
        state,
        selected_expert,
        selected_rank,
        selected_has_write,
        (event_tokens, event_mask, rank_by_token),
    )

    assert bridge.transition_input_gradients_ready is False
    assert bridge.d_k is None and bridge.d_v is None
    # Selected ranks map to original write owners, while rank=-1 routes
    # accumulate into the corresponding initial state.
    assert torch.equal(bridge.event_owner_cotangent[0, 0], torch.full((2, 4, 5), 1.0))
    assert torch.equal(bridge.event_owner_cotangent[0, 2], torch.full((2, 4, 5), 3.0))
    assert torch.equal(bridge.event_owner_cotangent[0, 3], torch.full((2, 4, 5), 3.0))
    assert torch.equal(bridge.event_owner_cotangent[0, 4], torch.full((2, 4, 5), 3.0))
    assert torch.equal(bridge.initial_state_cotangent[0, :, 0], torch.full((2, 4, 5), 2.0))
    assert torch.equal(bridge.initial_state_cotangent[0, :, 2], torch.full((2, 4, 5), 3.0))
    torch.testing.assert_close(
        bridge.event_owner_cotangent.sum() + bridge.initial_state_cotangent.sum(),
        d_selected_state.sum(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='D2 transition kernel requires H20/CUDA')
def test_exact_d2_triton_transition_matches_bf16_reference():
    torch.manual_seed(20261205)
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 64, 2, 64, 128, 4, 4
    dtype = torch.bfloat16
    q = torch.randn(batch, length, heads, key_dim, device='cuda', dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, heads, value_dim, device='cuda', dtype=dtype)
    log_decay = torch.full((batch, length, heads), -0.05, device='cuda', dtype=dtype)
    beta = torch.full((batch, length, heads), 0.2, device='cuda', dtype=dtype)
    address = torch.randn(experts, key_dim, device='cuda', dtype=dtype)
    index_proj = torch.randn(key_dim, index_dim, device='cuda', dtype=dtype)
    gamma = torch.full((heads,), 0.1, device='cuda', dtype=dtype)
    inputs = (q, k, v, log_decay, beta, address, index_proj, gamma)
    with torch.no_grad():
        reference_output, reference_state, _ = exact_projected_state_routing(
            *inputs,
            read_topk=2,
            index_dim=index_dim,
            chunk_size=64,
            use_checkpoint=False,
        )
        candidate_output, candidate_state, _ = exact_projected_state_routing(
            *inputs,
            read_topk=2,
            index_dim=index_dim,
            chunk_size=64,
            use_checkpoint=False,
            _use_triton_transition=True,
        )
    assert candidate_output.dtype == dtype
    assert candidate_state.dtype == torch.float32
    assert torch.isfinite(candidate_output.float()).all()
    assert torch.isfinite(candidate_state).all()
    assert torch.allclose(candidate_output.float(), reference_output.float(), rtol=2e-2, atol=1e-2)
    assert torch.allclose(candidate_state, reference_state, rtol=2e-5, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='D2 transition kernel requires H20/CUDA')
def test_exact_d2_triton_rank_minus_one_does_not_read_future_write():
    torch.manual_seed(20261205)
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 4, 2, 64, 128, 2, 4
    dtype = torch.bfloat16
    q = torch.zeros(batch, length, heads, key_dim, device='cuda', dtype=dtype)
    k = torch.zeros_like(q)
    q[:, 0, 0, 0] = -1
    q[:, 1:, 0, 0] = 1
    k[:, :2, 0, 0] = 1
    k[:, 2:, 0, 0] = -1
    v = torch.zeros(batch, length, heads, value_dim, device='cuda', dtype=dtype)
    v[:, 2:, 0, 0] = 32
    log_decay = torch.full((batch, length, heads), -0.05, device='cuda', dtype=dtype)
    beta = torch.full((batch, length, heads), 0.5, device='cuda', dtype=dtype)
    address = torch.zeros(experts, key_dim, device='cuda', dtype=dtype)
    address[0, 0] = 1
    address[1, 0] = -1
    index_proj = torch.zeros(key_dim, index_dim, device='cuda', dtype=dtype)
    index_proj[:index_dim, :index_dim] = torch.eye(index_dim, device='cuda', dtype=dtype)
    gamma = torch.zeros(heads, device='cuda', dtype=dtype)

    _, _, baseline_metadata = exact_projected_state_routing(
        q, k, v, log_decay, beta, address, index_proj, gamma,
        read_topk=1, index_dim=index_dim, chunk_size=length,
        use_checkpoint=False, return_metadata=True, _use_triton_transition=False,
    )
    changed_v = v.clone()
    changed_v[:, 2:, 0, 0] = -32
    baseline, _, _ = exact_projected_state_routing(
        q, k, v, log_decay, beta, address, index_proj, gamma,
        read_topk=1, index_dim=index_dim, chunk_size=length,
        use_checkpoint=False, _use_triton_transition=True,
    )
    changed, _, _ = exact_projected_state_routing(
        q, k, changed_v, log_decay, beta, address, index_proj, gamma,
        read_topk=1, index_dim=index_dim, chunk_size=length,
        use_checkpoint=False, _use_triton_transition=True,
    )
    assert baseline_metadata is not None
    assert baseline_metadata.read_to_write_rank[0, 0, 0].item() == -1
    assert torch.allclose(changed[:, :1], baseline[:, :1], rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='D2 transition kernel requires H20/CUDA')
def test_exact_d2_saved_route_backward_is_finite():
    torch.manual_seed(20261205)
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 64, 2, 64, 128, 3, 4
    dtype = torch.bfloat16
    q = torch.randn(batch, length, heads, key_dim, device='cuda', dtype=dtype, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn(batch, length, heads, value_dim, device='cuda', dtype=dtype, requires_grad=True)
    log_decay = torch.full((batch, length, heads), -0.05, device='cuda', dtype=dtype, requires_grad=True)
    beta = torch.full((batch, length, heads), 0.2, device='cuda', dtype=dtype, requires_grad=True)
    address = torch.randn(experts, key_dim, device='cuda', dtype=dtype, requires_grad=True)
    index_proj = torch.randn(key_dim, index_dim, device='cuda', dtype=dtype, requires_grad=True)
    gamma = torch.full((heads,), 0.1, device='cuda', dtype=dtype, requires_grad=True)

    output, final_state, _ = exact_projected_state_routing(
        q,
        k,
        v,
        log_decay,
        beta,
        address,
        index_proj,
        gamma,
        read_topk=2,
        index_dim=index_dim,
        chunk_size=64,
        use_checkpoint=False,
        _use_triton_transition=True,
    )
    (output.float().square().mean() + 0.1 * final_state.float().square().mean()).backward()
    assert torch.isfinite(output.float()).all()
    assert torch.isfinite(final_state).all()
    for tensor in (q, k, v, log_decay, beta, address, index_proj, gamma):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad.float()).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='D3 sparse-readout partial backward requires H20/CUDA')
def test_exact_d3_sparse_readout_partial_backward_bf16_h20():
    torch.manual_seed(20261206)
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 128, 2, 64, 128, 4, 4
    dtype = torch.bfloat16
    inputs = (
        torch.randn(batch, length, heads, key_dim, device='cuda', dtype=dtype, requires_grad=True),
        torch.randn(batch, length, heads, key_dim, device='cuda', dtype=dtype, requires_grad=True),
        torch.randn(batch, length, heads, value_dim, device='cuda', dtype=dtype, requires_grad=True),
        torch.full((batch, length, heads), -0.05, device='cuda', dtype=dtype, requires_grad=True),
        torch.full((batch, length, heads), 0.2, device='cuda', dtype=dtype, requires_grad=True),
        torch.randn(experts, key_dim, device='cuda', dtype=dtype, requires_grad=True),
        torch.randn(key_dim, index_dim, device='cuda', dtype=dtype, requires_grad=True),
        torch.full((heads,), 0.1, device='cuda', dtype=dtype, requires_grad=True),
    )
    output, final_state, _ = exact_projected_state_routing(
        *inputs,
        read_topk=2,
        index_dim=index_dim,
        chunk_size=64,
        use_checkpoint=False,
        return_final_state=True,
        _use_triton_transition=True,
    )
    (output.float().square().mean() + 0.1 * final_state.float().square().mean()).backward()
    assert torch.isfinite(output.float()).all()
    assert torch.isfinite(final_state.float()).all()
    for tensor in inputs:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad.float()).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='official GDN backward requires CUDA')
def test_exact_d2_official_final_state_backward_matches_reference():
    torch.manual_seed(20261206)
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 64, 2, 64, 128, 3, 4
    dtype = torch.bfloat16

    def make_inputs():
        q = torch.randn(batch, length, heads, key_dim, device='cuda', dtype=dtype, requires_grad=True)
        k = torch.randn_like(q, requires_grad=True)
        v = torch.randn(batch, length, heads, value_dim, device='cuda', dtype=dtype, requires_grad=True)
        log_decay = torch.full((batch, length, heads), -0.05, device='cuda', dtype=dtype, requires_grad=True)
        beta = torch.full((batch, length, heads), 0.2, device='cuda', dtype=dtype, requires_grad=True)
        address = torch.randn(experts, key_dim, device='cuda', dtype=dtype, requires_grad=True)
        index_proj = torch.randn(key_dim, index_dim, device='cuda', dtype=dtype, requires_grad=True)
        gamma = torch.full((heads,), 0.1, device='cuda', dtype=dtype, requires_grad=True)
        return q, k, v, log_decay, beta, address, index_proj, gamma

    candidate_inputs = make_inputs()
    reference_inputs = tuple(t.detach().clone().requires_grad_() for t in candidate_inputs)
    _, candidate_state, _ = exact_projected_state_routing(
        *candidate_inputs,
        read_topk=2,
        index_dim=index_dim,
        chunk_size=64,
        use_checkpoint=False,
        _use_triton_transition=True,
    )
    _, reference_state, _ = exact_projected_state_routing(
        *reference_inputs,
        read_topk=2,
        index_dim=index_dim,
        chunk_size=64,
        use_checkpoint=False,
        _use_triton_transition=False,
    )
    (candidate_state.float().square().mean()).backward()
    (reference_state.float().square().mean()).backward()
    assert torch.allclose(candidate_state, reference_state, rtol=2e-2, atol=2e-2)
    for candidate, reference in zip(candidate_inputs, reference_inputs):
        if reference.grad is None:
            assert candidate.grad is None or torch.count_nonzero(candidate.grad).item() == 0
            continue
        assert candidate.grad is not None
        assert torch.isfinite(candidate.grad.float()).all()
        assert torch.allclose(candidate.grad.float(), reference.grad.float(), rtol=8e-2, atol=2e-2)


def test_exact_d2_backend_admission_rejects_unsupported_reference_shape():
    """Unsupported Triton admission must fail instead of falling back."""

    inputs = _inputs(dtype=torch.float32)
    with pytest.raises(RuntimeError, match='Triton path is unsupported'):
        exact_projected_state_routing(
            *inputs,
            read_topk=2,
            index_dim=2,
            chunk_size=3,
            use_checkpoint=False,
            _use_triton_transition=True,
        )


def test_exact_transition_first_is_causal_across_chunk_boundaries():
    inputs = _inputs(requires_grad=False)
    baseline, baseline_state, _ = exact_projected_state_routing(
        *inputs,
        read_topk=2,
        index_dim=2,
        chunk_size=3,
        use_checkpoint=False,
    )
    changed = list(inputs)
    changed[0] = changed[0].clone()
    changed[1] = changed[1].clone()
    changed[2] = changed[2].clone()
    changed[0][:, 5:] += 3.0
    changed[1][:, 5:] -= 2.0
    changed[2][:, 5:] += 1.5
    changed_output, changed_state, _ = exact_projected_state_routing(
        *changed,
        read_topk=2,
        index_dim=2,
        chunk_size=3,
        use_checkpoint=False,
    )
    assert torch.allclose(changed_output[:, :5], baseline[:, :5], rtol=2e-5, atol=2e-6)
    assert not torch.allclose(changed_output[:, 5:], baseline[:, 5:])
    assert not torch.allclose(changed_state, baseline_state)


def test_exact_layer_uses_shared_qk_projection_and_correct_value_shape():
    torch.manual_seed(3)
    layer = ExactProjectedStateRouting(
        hidden_size=16,
        num_heads=2,
        head_dim=4,
        value_dim=6,
        num_experts=3,
        read_topk=2,
        index_dim=2,
        chunk_size=3,
        use_short_conv=True,
    )
    hidden_states = torch.randn(2, 5, 16, requires_grad=True)
    output, final_state, metadata = layer(hidden_states, return_state=True, return_metadata=True, use_checkpoint=False)
    assert output.shape == hidden_states.shape
    assert final_state.shape == (2, 2, 3, 4, 6)
    assert metadata.read_expert.shape == (2, 5, 2)
    assert layer.qk_proj.out_features == 2 * layer.num_heads * layer.head_dim
    assert layer.v_proj.out_features == layer.num_heads * layer.value_dim
    output.square().mean().backward()
    assert torch.isfinite(hidden_states.grad).all()
