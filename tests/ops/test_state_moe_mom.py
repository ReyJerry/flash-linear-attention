# Copyright (c) 2026, State MoE GDN Round 1 contributors

import pytest
import torch

from fla.ops.state_moe.mom import _build_compact_events, chunk_state_moe_mom, state_moe_mom_ref


def _routes(batch: int, length: int, experts: int, read_topk: int, device: torch.device):
    token_ids = torch.arange(batch * length, device=device).reshape(batch, length)
    write_idx = token_ids.remainder(experts)
    read_idx = torch.stack([(write_idx + offset + 1).remainder(experts) for offset in range(read_topk)], dim=-1)
    read_weight = torch.softmax(torch.randn(batch, length, read_topk, device=device), dim=-1)
    return write_idx, read_idx, read_weight


def test_state_moe_mom_reference_write_then_read_and_budget():
    device = torch.device('cpu')
    q = torch.randn(1, 7, 1, 4, device=device)
    k = torch.randn_like(q)
    v = torch.randn(1, 7, 1, 5, device=device)
    g = -0.2 * torch.ones(1, 7, 1, device=device)
    beta = 0.5 * torch.ones_like(g)
    write_idx, read_idx, read_weight = _routes(1, 7, 3, 2, device)
    _, event_is_write, _, _, read_positions = _build_compact_events(write_idx, read_idx, num_experts=3)
    assert int(event_is_write.sum()) == 7
    assert read_positions.numel() == 14
    output, final_state = state_moe_mom_ref(
        q, k, v, g, beta, write_idx, read_idx, read_weight, num_experts=3, output_final_state=True,
    )
    assert output.shape == (1, 7, 1, 5)
    assert final_state.shape == (1, 1, 3, 4, 5)
    assert torch.isfinite(output).all()
    assert torch.isfinite(final_state).all()


def test_compact_metadata_is_stable_and_keeps_empty_stream_slots():
    write_idx = torch.tensor([[0, 1, 0, 2]], dtype=torch.int32)
    read_idx = torch.tensor(
        [[[0, 2], [1, 0], [2, 1], [1, 2]]],
        dtype=torch.int32,
    )
    event_tokens, event_is_write, streams, cu_seqlens, read_positions = _build_compact_events(
        write_idx,
        read_idx,
        num_experts=5,
    )

    # The stream table is fixed [batch, expert], even for experts with no
    # event.  A write/read collision has one event, ordered as write-first.
    assert streams.tolist() == [0, 1, 2, 3, 4]
    assert cu_seqlens.tolist() == [0, 3, 6, 9, 9, 9]
    assert event_tokens.tolist() == [0, 1, 2, 1, 2, 3, 0, 2, 3]
    assert event_is_write.tolist() == [True, False, True, True, False, False, False, False, True]
    assert read_positions.tolist() == [0, 6, 3, 1, 7, 4, 5, 8]


def test_compact_metadata_has_no_dense_expert_axis():
    write_idx = torch.tensor([[0, 1, 2, 3, 0]], dtype=torch.int32)
    read_idx = torch.tensor(
        [[[1, 2], [2, 3], [3, 0], [0, 1], [1, 2]]],
        dtype=torch.int32,
    )
    event_tokens, _, _, _, read_positions = _build_compact_events(
        write_idx,
        read_idx,
        num_experts=32,
    )
    assert event_tokens.numel() <= write_idx.numel() * 3
    assert read_positions.numel() == write_idx.numel() * 2


def test_m2_dispatch_removes_known_write_read_candidates(monkeypatch):
    write_idx = torch.tensor([[0, 1, 0, 2]], dtype=torch.int32)
    read_idx = torch.tensor(
        [[[0, 2], [1, 0], [2, 1], [1, 2]]],
        dtype=torch.int32,
    )
    sort_sizes = []
    original_sort = torch.sort

    def record_sort(input_tensor, *args, **kwargs):
        sort_sizes.append(input_tensor.numel())
        return original_sort(input_tensor, *args, **kwargs)

    monkeypatch.setattr(torch, 'sort', record_sort)
    generic = _build_compact_events(write_idx, read_idx, num_experts=4)
    compact = _build_compact_events(
        write_idx,
        read_idx,
        num_experts=4,
        deduplicate_write_reads=True,
    )

    for generic_value, compact_value in zip(generic, compact, strict=True):
        torch.testing.assert_close(generic_value, compact_value)
    assert sort_sizes == [12, 9]
    assert int((read_idx == write_idx.unsqueeze(-1)).sum()) == 3


def test_compact_metadata_uses_local_token_offsets_for_multiple_batches():
    write_idx = torch.tensor(
        [[0, 1, 2, 3], [0, 1, 2, 3]],
        dtype=torch.int32,
    )
    read_idx = torch.stack(
        [write_idx, (write_idx + 1).remainder(4)],
        dim=-1,
    )
    generic = _build_compact_events(write_idx, read_idx, num_experts=4)
    compact = _build_compact_events(
        write_idx,
        read_idx,
        num_experts=4,
        deduplicate_write_reads=True,
    )

    for generic_value, compact_value in zip(generic, compact, strict=True):
        torch.testing.assert_close(generic_value, compact_value)
    assert generic[3].tolist() == [0, 2, 4, 6, 8, 10, 12, 14, 16]
    assert generic[0].tolist() == [0, 3, 0, 1, 1, 2, 2, 3, 4, 7, 4, 5, 5, 6, 6, 7]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for the chunkwise implementation.')
def test_state_moe_mom_bf16_matches_reference():
    torch.manual_seed(11)
    device = torch.device('cuda')
    B, T, H, K, V, E, Kr = 1, 19, 2, 8, 16, 4, 2
    q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16)
    g = -0.15 * torch.rand(B, T, H, device=device, dtype=torch.float32)
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32))
    write_idx, read_idx, read_weight = _routes(B, T, E, Kr, device)
    actual, actual_final = chunk_state_moe_mom(
        q, k, v, g, beta, write_idx, read_idx, read_weight, num_experts=E, output_final_state=True,
    )
    expected, expected_final = state_moe_mom_ref(
        q, k, v, g, beta, write_idx, read_idx, read_weight, num_experts=E, output_final_state=True,
    )
    torch.testing.assert_close(actual.float(), expected.float(), atol=7e-2, rtol=7e-2)
    torch.testing.assert_close(actual_final, expected_final, atol=1.2e-1, rtol=1.2e-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for the chunkwise implementation.')
def test_state_moe_mom_bf16_gradients_match_reference():
    torch.manual_seed(17)
    device = torch.device('cuda')
    B, T, H, K, V, E, Kr = 1, 13, 2, 8, 16, 3, 2
    base = [
        torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16),
        torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16),
        torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16),
        -0.12 * torch.rand(B, T, H, device=device, dtype=torch.float32),
        torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)),
        torch.softmax(torch.randn(B, T, Kr, device=device, dtype=torch.float32), dim=-1),
    ]
    write_idx, read_idx, _ = _routes(B, T, E, Kr, device)
    actual_inputs = [x.detach().clone().requires_grad_() for x in base]
    actual, _ = chunk_state_moe_mom(
        *actual_inputs[:5], write_idx, read_idx, actual_inputs[5], num_experts=E,
    )
    upstream = torch.randn_like(actual, dtype=torch.float32)
    (actual.float() * upstream).sum().backward()
    actual_grads = [x.grad.detach().float() for x in actual_inputs]

    reference_inputs = [x.detach().clone().requires_grad_() for x in base]
    expected, _ = state_moe_mom_ref(
        *reference_inputs[:5], write_idx, read_idx, reference_inputs[5], num_experts=E,
    )
    (expected.float() * upstream).sum().backward()
    for actual_grad, reference_input in zip(actual_grads, reference_inputs):
        assert torch.isfinite(actual_grad).all()
        torch.testing.assert_close(actual_grad, reference_input.grad.float(), atol=2.5e-1, rtol=2.5e-1)

    assert actual_inputs[5].grad is not None
    assert actual_inputs[5].grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for the chunkwise implementation.')
def test_state_moe_mom_bf16_real_tile_shape_is_causal():
    torch.manual_seed(23)
    device = torch.device('cuda')
    B, T, H, K, V, E, Kr = 1, 65, 2, 64, 128, 4, 2
    q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16, requires_grad=True)
    g = (-0.08 * torch.rand(B, T, H, device=device, dtype=torch.float32)).requires_grad_()
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)).requires_grad_()
    write_idx, read_idx, read_weight = _routes(B, T, E, Kr, device)
    read_weight = read_weight.requires_grad_()

    output, final_state = chunk_state_moe_mom(
        q, k, v, g, beta, write_idx, read_idx, read_weight,
        num_experts=E, output_final_state=True, chunk_size=64,
    )
    assert output.shape == (B, T, H, V)
    assert final_state.shape == (B, H, E, K, V)
    assert torch.isfinite(output.float()).all()
    assert torch.isfinite(final_state.float()).all()

    changed_q = q.detach().clone()
    changed_k = k.detach().clone()
    changed_v = v.detach().clone()
    changed_q[:, 32:] += 3
    changed_k[:, 32:] -= 2
    changed_v[:, 32:] *= -4
    changed_output, _ = chunk_state_moe_mom(
        changed_q, changed_k, changed_v, g.detach(), beta.detach(),
        write_idx, read_idx, read_weight.detach(), num_experts=E, chunk_size=64,
    )
    torch.testing.assert_close(output[:, :32].float(), changed_output[:, :32].float(), atol=8e-2, rtol=8e-2)

    output.float().square().mean().backward()
    for tensor in (q, k, v, g, beta, read_weight):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad.float()).all()
