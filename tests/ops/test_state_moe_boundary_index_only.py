# Copyright (c) 2026, State MoE GDN Round 1 contributors

import pytest
import torch
import torch.nn.functional as F

from fla.ops.state_moe.boundary import state_moe_boundary_ref
from fla.ops.state_moe import boundary_index_only as boundary_index_only_module
from fla.ops.state_moe.boundary_index_only import (
    _boundary_index_only_scan_reference,
    _boundary_index_only_scan_chunkwise_backward,
    boundary_index_only_scan_write_first,
    boundary_index_write_first_adjoint,
    boundary_state_moe_write_only,
    boundary_index_only_scan,
)
from fla.ops.state_moe.static_chunk import _build_static_write_stream


def _inputs(device: torch.device, dtype: torch.dtype):
    torch.manual_seed(41)
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 11, 2, 6, 9, 4, 3
    q = torch.randn(batch, length, heads, key_dim, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=dtype)
    log_decay = -0.1 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)
    beta = torch.sigmoid(torch.randn(batch, length, heads, device=device, dtype=torch.float32))
    write_idx = torch.tensor([[0, 1, 0, 2, 3, 1, 2, 0, 3, 1, 2]], device=device)
    route_keys = torch.randn(experts, key_dim, device=device, dtype=torch.float32)
    index_proj = torch.randn(key_dim, index_dim, device=device, dtype=torch.float32)
    gamma = torch.full((batch, length, heads), 0.25, device=device, dtype=torch.float32)
    return q, k, v, log_decay, beta, write_idx, route_keys, index_proj, gamma


def test_index_only_scan_matches_full_boundary_projection():
    device = torch.device("cpu")
    q, k, v, decay, beta, write_idx, route_keys, index_proj, gamma = _inputs(device, torch.float32)
    _, _, metadata = state_moe_boundary_ref(
        q,
        k,
        v,
        decay,
        beta,
        route_keys,
        index_proj=index_proj,
        gamma=gamma,
        write_idx=write_idx,
        refresh_interval=4,
        kernel_tile_size=3,
        read_topk=2,
        return_metadata=True,
        full_sequence=False,
    )
    index_state = boundary_index_only_scan(
        q,
        k,
        v,
        decay,
        beta,
        write_idx,
        num_experts=4,
        index_dim=3,
        refresh_interval=4,
        kernel_tile_size=3,
        use_official=False,
    )
    expected = metadata["boundary_checkpoints"][..., :3]
    torch.testing.assert_close(index_state, expected, atol=2e-5, rtol=2e-5)


def test_write_first_boundary_z_matches_independent_reference_with_empty_streams_and_batch():
    torch.manual_seed(123)
    batch, length, heads, key_dim, value_dim, experts, index_dim = 2, 13, 3, 8, 24, 5, 4
    q = torch.randn(batch, length, heads, key_dim)
    k = F.normalize(torch.randn_like(q), dim=-1)
    v = torch.randn(batch, length, heads, value_dim)
    log_decay = -0.08 * torch.rand(batch, length, heads)
    beta = 0.25 * torch.rand(batch, length, heads)
    write_idx = torch.tensor(
        [[0] * length, [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2]],
        dtype=torch.long,
    )
    initial_state = torch.randn(batch, heads, experts, key_dim, value_dim)

    with torch.inference_mode():
        actual, plan = boundary_index_only_scan_write_first(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=experts,
            index_dim=index_dim,
            refresh_interval=5,
            kernel_tile_size=4,
            initial_state=initial_state,
            use_official=False,
            return_plan=True,
        )
        expected = _boundary_index_only_scan_reference(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=experts,
            index_dim=index_dim,
            refresh_interval=5,
            kernel_tile_size=4,
            state=initial_state[..., :index_dim],
            use_official=False,
        )
        adapter = boundary_index_write_first_adjoint(torch.randn_like(actual), plan)

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert int((plan["stream_counts"] == 0).sum()) == 3
    assert adapter["boundary_chunk"].shape == plan["boundary_rank"].shape
    assert adapter["valid_boundary"].dtype == torch.bool


def test_chunkwise_backward_probe_layout_matches_legacy_causal_merge(monkeypatch):
    """Direct stream insertion preserves the former probe/write event order."""
    torch.manual_seed(3407)
    batch, length, heads, key_dim, index_dim, experts = 2, 19, 2, 5, 3, 4
    refresh_interval = 5
    write_idx = torch.tensor(
        [
            [0, 1, 0, 3, 1, 2, 0, 3, 2, 1, 0, 3, 1, 2, 0, 3, 2, 1, 0],
            [3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 3, 2],
        ],
        dtype=torch.long,
    )
    q = torch.zeros(batch, length, heads, key_dim, requires_grad=True)
    k = torch.arange(batch * length * heads * key_dim, dtype=torch.float32).reshape(
        batch, length, heads, key_dim
    ).requires_grad_()
    v = torch.arange(batch * length * heads * index_dim, dtype=torch.float32).reshape(
        batch, length, heads, index_dim
    ).requires_grad_()
    log_decay = torch.zeros(batch, length, heads, requires_grad=True)
    beta = torch.ones(batch, length, heads, requires_grad=True)
    num_boundaries = (length + refresh_interval - 1) // refresh_interval
    grad_output = torch.zeros(
        batch, num_boundaries, heads, experts, key_dim, index_dim
    )
    for b in range(batch):
        for boundary in range(num_boundaries):
            for expert in range(experts):
                for value in range(index_dim):
                    grad_output[b, boundary, 0, expert, 0, value] = (
                        1000 + (((b * num_boundaries + boundary) * experts + expert) * index_dim + value)
                    )
    state = torch.zeros(batch, heads, experts, key_dim, index_dim, requires_grad=True)
    captured = {}

    def fake_chunk_gated_delta_rule(*, q, k, v, g, beta, **kwargs):
        captured["q"] = q.detach().clone()
        captured["k"] = k.detach().clone()
        captured["v"] = v.detach().clone()
        captured["g"] = g.detach().clone()
        captured["beta"] = beta.detach().clone()
        captured["cu_seqlens"] = kwargs["cu_seqlens"].detach().clone()
        return v, None

    monkeypatch.setattr(
        boundary_index_only_module,
        "chunk_gated_delta_rule",
        fake_chunk_gated_delta_rule,
    )
    _boundary_index_only_scan_chunkwise_backward(
        q,
        k,
        v,
        log_decay,
        beta,
        write_idx,
        state,
        grad_output,
        num_experts=experts,
        index_dim=index_dim,
        refresh_interval=refresh_interval,
        kernel_tile_size=4,
    )

    probe_count = batch * num_boundaries * experts * index_dim
    write_count = batch * length
    probe_ids = torch.arange(probe_count)
    probes_per_batch = num_boundaries * experts * index_dim
    probe_batch = probe_ids // probes_per_batch
    probe_offset = probe_ids.remainder(probes_per_batch)
    probe_boundary = probe_offset // (experts * index_dim)
    probe_offset = probe_offset.remainder(experts * index_dim)
    probe_expert = probe_offset // index_dim
    probe_stream = probe_batch * experts + probe_expert
    probe_time = probe_boundary * refresh_interval
    token_ids = torch.arange(write_count)
    token_batch = token_ids // length
    token_time = token_ids.remainder(length)
    write_stream = token_batch * experts + write_idx.reshape(-1)
    old_keys = torch.cat(
        (
            (probe_stream * length + probe_time) * 2,
            (write_stream * length + token_time) * 2 + 1,
        )
    )
    old_order = torch.argsort(old_keys, stable=True)
    old_probe_labels = torch.cat((probe_ids, torch.full((write_count,), -1))).index_select(0, old_order)
    old_write_labels = torch.cat((torch.full((probe_count,), -1), token_ids)).index_select(0, old_order)

    captured_probe_labels = captured["q"][0, :, 0, 0]
    captured_write_labels = captured["k"][0, :, 0, 0]
    torch.testing.assert_close(captured_probe_labels, torch.where(old_probe_labels >= 0, 1000 + old_probe_labels, 0).float())
    expected_write_values = torch.zeros_like(captured_write_labels)
    flat_k = k.detach().reshape(write_count, heads, key_dim)
    expected_write_values[old_write_labels >= 0] = flat_k[old_write_labels[old_write_labels >= 0], 0, 0]
    torch.testing.assert_close(captured_write_labels, expected_write_values)
    assert int(captured["cu_seqlens"][-1]) == write_count + probe_count


def test_write_first_boundary_z_is_causal_and_has_no_probe_rows():
    torch.manual_seed(124)
    batch, length, heads, key_dim, value_dim, experts = 1, 17, 2, 8, 12, 4
    q = torch.randn(batch, length, heads, key_dim)
    k = F.normalize(torch.randn_like(q), dim=-1)
    v = torch.randn(batch, length, heads, value_dim)
    log_decay = -0.08 * torch.rand(batch, length, heads)
    beta = 0.25 * torch.rand(batch, length, heads)
    write_idx = torch.arange(length).reshape(1, length).remainder(experts)
    changed_k = k.clone()
    changed_v = v.clone()
    changed_k[:, 9:] += 2.0
    changed_v[:, 9:] *= -3.0

    with torch.inference_mode():
        output, plan = boundary_index_only_scan_write_first(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=experts,
            index_dim=4,
            refresh_interval=4,
            kernel_tile_size=4,
            use_official=False,
            return_plan=True,
        )
        changed, changed_plan = boundary_index_only_scan_write_first(
            q,
            changed_k,
            changed_v,
            log_decay,
            beta,
            write_idx,
            num_experts=experts,
            index_dim=4,
            refresh_interval=4,
            kernel_tile_size=4,
            use_official=False,
            return_plan=True,
        )

    torch.testing.assert_close(output[:, :2], changed[:, :2], atol=2e-5, rtol=2e-5)
    assert plan["boundary_rank"].shape == (1, 5, experts)
    assert changed_plan["sort_keys"].numel() == batch * length


def test_write_only_fixed_routes_match_boundary_reference_and_keep_write_stream_only():
    device = torch.device("cpu")
    q, k, v, decay, beta, write_idx, _, _, _ = _inputs(device, torch.float32)
    read_idx = torch.stack(
        ((write_idx + 1) % 4, (write_idx + 2) % 4),
        dim=-1,
    )
    read_weight = torch.softmax(
        torch.arange(read_idx.numel(), dtype=torch.float32).reshape_as(read_idx), dim=-1
    )
    initial_state = torch.randn(1, 2, 4, 6, 9, dtype=torch.float32)

    event_tokens, streams, cu_seqlens = _build_static_write_stream(write_idx, 4)
    assert event_tokens.numel() == write_idx.numel()
    assert streams.numel() == 4
    assert int(cu_seqlens[-1]) == write_idx.numel()

    with torch.inference_mode():
        actual, actual_final = boundary_state_moe_write_only(
            q,
            k,
            v,
            decay,
            beta,
            write_idx,
            read_idx,
            read_weight,
            initial_state=initial_state,
            output_final_state=True,
            num_experts=4,
            kernel_tile_size=4,
        )
        expected, expected_final = state_moe_boundary_ref(
            q,
            k,
            v,
            decay,
            beta,
            write_idx=write_idx,
            read_idx=read_idx,
            read_weight=read_weight,
            initial_state=initial_state,
            output_final_state=True,
            kernel_tile_size=4,
            full_sequence=True,
        )

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual_final, expected_final, atol=2e-5, rtol=2e-5)


def test_write_only_fixed_routes_are_causal():
    device = torch.device("cpu")
    q, k, v, decay, beta, write_idx, _, _, _ = _inputs(device, torch.float32)
    read_idx = torch.stack(((write_idx + 1) % 4, (write_idx + 2) % 4), dim=-1)
    read_weight = torch.full((1, 11, 2), 0.5, dtype=torch.float32)
    changed = [tensor.clone() for tensor in (q, k, v, decay, beta)]
    changed[0][:, 6:] += 3.0
    changed[1][:, 6:] -= 2.0
    changed[2][:, 6:] *= -4.0
    changed[3][:, 6:] -= 0.05
    changed[4][:, 6:] *= 0.5

    with torch.inference_mode():
        output, _ = boundary_state_moe_write_only(
            q, k, v, decay, beta, write_idx, read_idx, read_weight,
            num_experts=4, kernel_tile_size=4,
        )
        changed_output, _ = boundary_state_moe_write_only(
            changed[0], changed[1], changed[2], changed[3], changed[4],
            write_idx, read_idx, read_weight,
            num_experts=4, kernel_tile_size=4,
        )

    torch.testing.assert_close(output[:, :6], changed_output[:, :6], atol=2e-5, rtol=2e-5)


def test_write_only_full_path_keeps_explicit_backward_boundary():
    device = torch.device("cpu")
    q, k, v, decay, beta, write_idx, _, _, _ = _inputs(device, torch.float32)
    read_idx = torch.stack(((write_idx + 1) % 4, (write_idx + 2) % 4), dim=-1)
    read_weight = torch.full((1, 11, 2), 0.5, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="inference-only"):
        boundary_state_moe_write_only(
            q, k, v, decay, beta, write_idx, read_idx, read_weight,
            num_experts=4, kernel_tile_size=4,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the BF16 index-only gate")
def test_index_only_scan_bf16_real_shape_is_finite_and_differentiable():
    device = torch.device("cuda")
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 2048, 8, 64, 128, 16, 4
    q = torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    decay = (-0.08 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)).requires_grad_()
    beta = (0.25 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)).requires_grad_()
    write_idx = torch.randint(experts, (batch, length), device=device)
    boundary = boundary_index_only_scan(
        q,
        k,
        v,
        decay,
        beta,
        write_idx,
        num_experts=experts,
        index_dim=index_dim,
        refresh_interval=64,
        kernel_tile_size=64,
        use_official=True,
    )
    boundary.float().square().mean().backward()
    assert boundary.dtype == torch.float32
    assert torch.isfinite(boundary).all()
    if q.grad is not None:
        assert torch.isfinite(q.grad.float()).all()
    for tensor in (k, v, decay, beta):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad.float()).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the write-first H20 gate")
def test_write_first_boundary_z_h20_bf16_matches_index_scan():
    device = torch.device("cuda")
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 512, 8, 64, 128, 16, 4
    torch.manual_seed(125)
    q = F.normalize(torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.bfloat16), dim=-1)
    k = F.normalize(torch.randn_like(q), dim=-1)
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=torch.bfloat16)
    log_decay = -0.08 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)
    beta = 0.25 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)
    write_idx = torch.arange(length, device=device, dtype=torch.int64).reshape(1, length).remainder(experts)

    with torch.inference_mode():
        actual = boundary_index_only_scan_write_first(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=experts,
            index_dim=index_dim,
            refresh_interval=64,
            kernel_tile_size=64,
            use_official=True,
        )
        expected = boundary_index_only_scan(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=experts,
            index_dim=index_dim,
            refresh_interval=64,
            kernel_tile_size=64,
            use_official=True,
        )

    assert actual.dtype == torch.float32
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the fixed-route B prototype")
def test_write_only_fixed_routes_h20_bf16_forward_output_parity():
    device = torch.device("cuda")
    batch, length, heads, key_dim, value_dim, experts, topk = 1, 512, 8, 64, 128, 16, 2
    torch.manual_seed(73)
    q = F.normalize(torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.bfloat16), dim=-1)
    k = F.normalize(torch.randn_like(q), dim=-1)
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=torch.bfloat16)
    decay = -0.08 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)
    beta = 0.25 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)
    write_idx = torch.arange(length, device=device, dtype=torch.int32).reshape(1, length).remainder(experts)
    read_idx = torch.stack(
        [(write_idx + offset + 1).remainder(experts) for offset in range(topk)], dim=-1
    )
    read_weight = torch.full((batch, length, topk), 1.0 / topk, device=device, dtype=torch.float32)

    with torch.inference_mode():
        actual, actual_final = boundary_state_moe_write_only(
            q, k, v, decay, beta, write_idx, read_idx, read_weight,
            num_experts=experts, output_final_state=True, kernel_tile_size=64,
        )
        expected, expected_final = state_moe_boundary_ref(
            q, k, v, decay, beta,
            write_idx=write_idx, read_idx=read_idx, read_weight=read_weight,
            output_final_state=True, kernel_tile_size=64, full_sequence=True,
        )

    assert torch.isfinite(actual.float()).all()
    assert torch.isfinite(actual_final.float()).all()
    torch.testing.assert_close(actual.float(), expected.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(actual_final.float(), expected_final.float(), atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the empty-stream Triton regression")
def test_index_only_scan_handles_empty_expert_streams():
    """Collapsed Top-1 writes must not load past the compact event buffer."""
    device = torch.device("cuda")
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 128, 2, 64, 128, 16, 4
    q = torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=torch.bfloat16)
    log_decay = -0.08 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)
    beta = 0.25 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)
    write_idx = torch.zeros(batch, length, device=device, dtype=torch.int64)
    with torch.no_grad():
        boundary = boundary_index_only_scan(
            q,
            k,
            v,
            log_decay,
            beta,
            write_idx,
            num_experts=experts,
            index_dim=index_dim,
            refresh_interval=64,
            kernel_tile_size=64,
            use_official=True,
        )
    assert boundary.shape == (batch, 2, heads, experts, key_dim, index_dim)
    assert torch.isfinite(boundary).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the chunkwise backward gate")
def test_index_only_scan_chunkwise_backward_matches_reference():
    device = torch.device("cuda")
    torch.manual_seed(3407)
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 256, 4, 64, 128, 16, 4
    q = F.normalize(torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.bfloat16), dim=-1)
    k = F.normalize(torch.randn_like(q), dim=-1)
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=torch.bfloat16)
    log_decay = -0.08 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)
    beta = 0.25 * torch.rand(batch, length, heads, device=device, dtype=torch.float32)
    write_idx = torch.randint(experts, (batch, length), device=device)

    fast_inputs = [tensor.detach().clone().requires_grad_() for tensor in (q, k, v, log_decay, beta)]
    fast = boundary_index_only_scan(
        *fast_inputs,
        write_idx,
        num_experts=experts,
        index_dim=index_dim,
        refresh_interval=64,
        kernel_tile_size=64,
        use_official=True,
    )
    fast.float().square().mean().backward()

    reference_inputs = [tensor.detach().clone().requires_grad_() for tensor in (q, k, v, log_decay, beta)]
    reference = _boundary_index_only_scan_reference(
        *reference_inputs,
        write_idx,
        num_experts=experts,
        index_dim=index_dim,
        refresh_interval=64,
        kernel_tile_size=64,
        state=torch.zeros(batch, heads, experts, key_dim, index_dim, device=device, dtype=torch.float32),
        use_official=True,
    )
    reference.float().square().mean().backward()

    torch.testing.assert_close(fast, reference, atol=2e-3, rtol=2e-2)
    for fast_input, reference_input in zip(fast_inputs[1:], reference_inputs[1:]):
        assert fast_input.grad is not None
        assert reference_input.grad is not None
        assert torch.isfinite(fast_input.grad.float()).all()
        torch.testing.assert_close(fast_input.grad.float(), reference_input.grad.float(), atol=2e-5, rtol=0.1)
