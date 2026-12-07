# Copyright (c) 2026, State MoE GDN Round 1 contributors

import torch

from fla.ops.state_moe.sparse_plan import ReadPlan, SequencePlan, WritePlan
from fla.ops.state_moe.sparse_readout import owner_major_sparse_readout, sparse_readout_vjp
from fla.ops.state_moe.static_chunk import (
    _compact_static_writes,
    _static_write_only_reference,
    static_state_moe_chunk,
)


def _routes(batch=2, length=19, experts=5, topk=2):
    write_idx = (torch.arange(batch * length, dtype=torch.int32).reshape(batch, length) * 3 + 1) % experts
    read_idx = torch.stack([(write_idx + 1 + slot) % experts for slot in range(topk)], dim=-1)
    read_weight = torch.softmax(torch.randn(batch, length, topk), dim=-1)
    return write_idx, read_idx, read_weight


def test_plans_keep_real_writes_and_build_initial_sentinel_owner():
    write_idx, read_idx, read_weight = _routes()
    write_idx[0, :3] = 0
    write_idx[1, :4] = 4
    sequence = SequencePlan.dense(2, write_idx.shape[1], write_idx.device)
    write_plan = WritePlan.build(write_idx, 5, chunk_size=4, sequence=sequence)
    read_plan = ReadPlan.build(read_idx, read_weight, write_idx, write_plan)

    assert write_plan.num_events == write_idx.numel()
    assert write_plan.num_chunks == sum(
        (int(count) + 3) // 4 for count in write_plan.stream_counts.tolist() if count
    )
    assert read_plan.edge_inverse.shape == read_idx.shape
    torch.testing.assert_close(read_plan.read_weight, read_weight)
    inverse = read_plan.edge_inverse.reshape(-1)
    valid_edges = inverse >= 0
    assert torch.equal(
        read_plan.task_edge_ids.index_select(0, inverse[valid_edges].to(torch.long)),
        torch.arange(inverse.numel(), dtype=torch.int32)[valid_edges],
    )
    task_weights = read_plan.read_weight.reshape(-1).index_select(
        0, read_plan.task_edge_ids.to(torch.long)
    )
    assert task_weights.numel() == read_plan.num_tasks
    assert int(read_plan.owner_offsets[0]) == 0
    assert int(read_plan.owner_offsets[-1]) == read_plan.num_tasks
    assert (read_plan.latest_rank >= -1).all()
    assert (read_plan.task_owner_chunk >= -1).all()
    assert (read_plan.owner_chunk == -1).any()
    sentinel_count = int((read_plan.task_owner_chunk < 0).sum())
    assert int(read_plan.owner_offsets[1]) == sentinel_count
    assert torch.equal(read_plan.task_owner_chunk[:sentinel_count], torch.full((sentinel_count,), -1, dtype=torch.int32))
    if sentinel_count < read_plan.num_tasks:
        assert (read_plan.task_owner_chunk[sentinel_count:] >= 0).all()
    assert write_plan.sorted_token_ids.dtype == torch.int32
    assert write_plan.stream_offsets.dtype == torch.int32


def test_empty_stream_and_invalid_tail_keep_chunk_offsets_and_sentinels():
    write_idx = torch.zeros(1, 7, dtype=torch.int32)
    read_idx = torch.ones(1, 7, 1, dtype=torch.int32)
    read_weight = torch.ones(1, 7, 1)
    sequence = SequencePlan.dense(1, 7, write_idx.device, valid_tokens=torch.tensor([5], dtype=torch.int32))
    write_plan = WritePlan.build(write_idx, num_experts=3, chunk_size=4, sequence=sequence)
    read_plan = ReadPlan.build(read_idx, read_weight, write_idx, write_plan)

    assert write_plan.stream_counts.tolist() == [5, 0, 0]
    assert write_plan.chunk_offsets.tolist() == [0, 4, 5]
    assert (read_plan.edge_inverse[0, 5:] == -1).all()
    assert (read_plan.owner_chunk == -1).all()
    assert read_plan.owner_offsets.tolist() == [0, read_plan.num_tasks]


def test_owner_readout_matches_independent_recurrent_reference():
    torch.manual_seed(13)
    batch, length, heads, key_dim, value_dim, experts, topk = 2, 13, 2, 8, 12, 4, 2
    q = torch.randn(batch, length, heads, key_dim)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, heads, value_dim)
    g = -0.08 * torch.rand(batch, length, heads)
    beta = 0.3 * torch.rand(batch, length, heads)
    write_idx, read_idx, read_weight = _routes(batch, length, experts, topk)
    write_plan = WritePlan.build(write_idx, experts, chunk_size=4)
    read_plan = ReadPlan.build(read_idx, read_weight, write_idx, write_plan)
    _, event_k, event_v, event_g, event_beta = _compact_static_writes(q, k, v, g, beta, write_plan.sorted_token_ids)
    initial = torch.randn(batch, heads, experts, key_dim, value_dim)
    compact_initial = initial.permute(0, 2, 1, 3, 4).reshape(batch * experts, heads, key_dim, value_dim)
    chunk_states, event_v_new, event_g_cumsum, final = _static_write_only_reference(
        event_k, event_v, event_g, event_beta, compact_initial, write_plan.stream_offsets, 4
    )
    actual = owner_major_sparse_readout(
        q, event_k, event_v_new, event_g_cumsum, chunk_states, initial, read_weight,
        write_plan, read_plan, scale=key_dim ** -0.5,
    )
    expected, expected_final = static_state_moe_chunk(
        q, k, v, g, beta, write_idx, read_idx, read_weight,
        num_experts=experts, output_final_state=True, chunk_size=4, checkpoint_chunks=False,
    )
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=2e-5)
    torch.testing.assert_close(
        final.reshape(batch, experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4),
        expected_final,
        rtol=0.0,
        atol=2e-5,
    )


def test_sparse_readout_vjp_covers_all_fixed_route_inputs():
    torch.manual_seed(17)
    batch, length, heads, key_dim, value_dim, experts, topk = 1, 9, 2, 6, 10, 4, 2
    q = torch.randn(batch, length, heads, key_dim, requires_grad=True)
    event_k = torch.randn(length, heads, key_dim, requires_grad=True)
    event_v = torch.randn(length, heads, value_dim, requires_grad=True)
    event_g = -0.1 * torch.rand(length, heads, requires_grad=True)
    initial = torch.randn(batch, heads, experts, key_dim, value_dim, requires_grad=True)
    write_idx, read_idx, read_weight = _routes(batch, length, experts, topk)
    write_plan = WritePlan.build(write_idx, experts, chunk_size=4)
    read_plan = ReadPlan.build(read_idx, read_weight, write_idx, write_plan)
    chunk_states = torch.randn(write_plan.num_chunks, heads, key_dim, value_dim, requires_grad=True)
    grad_output = torch.randn(batch, length, heads, value_dim)

    grads = sparse_readout_vjp(
        grad_output, q, event_k, event_v, event_g, chunk_states, initial, read_weight,
        write_plan, read_plan, scale=key_dim ** -0.5,
    )
    for gradient in grads:
        assert gradient is not None
        assert torch.isfinite(gradient.float()).all()
    assert grads[0].shape == q.shape
    assert grads[1].shape == event_k.shape
    assert grads[2].shape == event_v.shape
    assert grads[3].shape == event_g.shape
    assert grads[4].shape == chunk_states.shape
    assert grads[5].shape == initial.shape
    assert grads[6].shape == read_weight.shape
