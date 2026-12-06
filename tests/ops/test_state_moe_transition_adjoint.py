# Copyright (c) 2026, State MoE GDN Round 1 contributors

from __future__ import annotations

import torch

from fla.ops.state_moe.sparse_plan import ReadPlan, SequencePlan, WorkspacePlan, WritePlan
from fla.ops.state_moe.transition_adjoint import (
    TransitionAdjointBackendError,
    compact_transition_adjoint,
    compact_transition_adjoint_from_readout,
    triton_transition_adjoint_shape_gate,
)
from fla.ops.state_moe.sparse_readout import selected_state_vjp


def _manual_write_plan(write_idx: torch.Tensor, experts: int, chunk_size: int) -> WritePlan:
    """Build a small valid WritePlan without relying on the old builder path."""
    batch, length = write_idx.shape
    sequence = SequencePlan.dense(batch, length, write_idx.device)
    streams = batch * experts
    token_ids = []
    stream_ids = []
    token_times = []
    for batch_id in range(batch):
        for expert in range(experts):
            for time in range(length):
                if int(write_idx[batch_id, time]) == expert:
                    token_ids.append(batch_id * length + time)
                    stream_ids.append(batch_id * experts + expert)
                    token_times.append(time)
    sorted_token_ids = torch.tensor(token_ids, dtype=torch.int32)
    event_stream = torch.tensor(stream_ids, dtype=torch.int32)
    event_time = torch.tensor(token_times, dtype=torch.int32)
    stream_counts = torch.bincount(event_stream.to(torch.long), minlength=streams).to(torch.int32)
    stream_offsets = torch.cat((stream_counts.new_zeros(1), stream_counts.cumsum(0)))
    event_rank = torch.arange(sorted_token_ids.numel(), dtype=torch.int32)
    event_rank = event_rank - stream_offsets.index_select(0, event_stream.to(torch.long))
    chunk_counts = torch.div(stream_counts + chunk_size - 1, chunk_size, rounding_mode="floor")
    chunk_prefix = torch.cat((chunk_counts.new_zeros(1), chunk_counts.cumsum(0)))
    chunk_stream = []
    chunk_rank_start = []
    chunk_lengths = []
    chunk_starts = []
    for stream, count in enumerate(stream_counts.tolist()):
        for rank in range(0, count, chunk_size):
            chunk_stream.append(stream)
            chunk_rank_start.append(rank)
            chunk_lengths.append(min(chunk_size, count - rank))
            chunk_starts.append(int(stream_offsets[stream]) + rank)
    chunk_stream = torch.tensor(chunk_stream, dtype=torch.int32)
    chunk_rank_start = torch.tensor(chunk_rank_start, dtype=torch.int32)
    chunk_lengths = torch.tensor(chunk_lengths, dtype=torch.int32)
    if chunk_lengths.numel():
        chunk_offsets = torch.cat(
            (torch.tensor(chunk_starts, dtype=torch.int32),
             torch.tensor([chunk_starts[-1] + int(chunk_lengths[-1])], dtype=torch.int32))
        )
    else:
        chunk_offsets = torch.zeros(1, dtype=torch.int32)
    event_chunk = chunk_prefix[:-1].index_select(0, event_stream.to(torch.long))
    event_chunk = event_chunk + torch.div(event_rank, chunk_size, rounding_mode="floor")
    event_local_rank = torch.remainder(event_rank, chunk_size)
    workspace = WorkspacePlan(
        chunk_size=chunk_size,
        max_write_events=batch * length,
        max_read_edges=batch * length,
        max_chunks=streams * ((length + chunk_size - 1) // chunk_size),
        metadata_bytes=0,
    )
    return WritePlan(
        sequence=sequence,
        num_experts=experts,
        chunk_size=chunk_size,
        sorted_token_ids=sorted_token_ids,
        event_stream=event_stream,
        event_time=event_time,
        event_rank=event_rank,
        event_chunk=event_chunk,
        event_local_rank=event_local_rank,
        stream_offsets=stream_offsets,
        stream_counts=stream_counts,
        chunk_offsets=chunk_offsets,
        chunk_lengths=chunk_lengths,
        chunk_stream=chunk_stream,
        chunk_rank_start=chunk_rank_start,
        chunk_counts=chunk_counts,
        chunk_prefix=chunk_prefix,
        workspace=workspace,
    )


def _direct_transition(
    event_k: torch.Tensor,
    event_v: torch.Tensor,
    event_g: torch.Tensor,
    event_beta: torch.Tensor,
    initial: torch.Tensor,
    write_plan: WritePlan,
):
    states = initial
    event_u = []
    event_g_cumsum = []
    chunk_states = []
    event_after = []
    final_states = []
    log2 = torch.tensor(2.0).log()
    for stream in range(write_plan.num_streams):
        state = states[stream]
        start = int(write_plan.stream_offsets[stream])
        end = int(write_plan.stream_offsets[stream + 1])
        for chunk_start in range(start, end, write_plan.chunk_size):
            chunk_states.append(state)
            cumulative = torch.zeros(event_k.shape[1])
            for event in range(chunk_start, min(chunk_start + write_plan.chunk_size, end)):
                cumulative = cumulative + event_g[event] / log2
                event_g_cumsum.append(cumulative)
                pre = state * event_g[event].exp()[:, None, None]
                correction = torch.einsum("hk,hkv->hv", event_k[event], pre)
                residual = event_beta[event, :, None] * (event_v[event] - correction)
                event_u.append(residual)
                state = pre + event_k[event, :, :, None] * residual[:, None, :]
                event_after.append(state)
        states = states.clone()
        states[stream] = state
        final_states.append(state)
    return (
        torch.stack(event_u),
        torch.stack(event_g_cumsum),
        torch.stack(chunk_states),
        torch.stack(event_after),
        torch.stack(final_states),
    )


def _direct_owner_readout(
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_u: torch.Tensor,
    event_g_cumsum: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_public: torch.Tensor,
    read_weight: torch.Tensor,
    read_plan: ReadPlan,
    write_plan: WritePlan,
    scale: float,
) -> torch.Tensor:
    output = torch.zeros(q.shape[0], q.shape[1], q.shape[2], event_u.shape[-1])
    for batch in range(read_plan.batch):
        for time in range(read_plan.length):
            for slot in range(read_plan.topk):
                edge = (batch * read_plan.length + time) * read_plan.topk + slot
                event = int(read_plan.event_ids[edge])
                expert = int(read_plan.experts[edge])
                if event < 0:
                    state = initial_public[batch, :, expert]
                else:
                    owner = int(read_plan.owner_chunk[edge])
                    local = int(read_plan.owner_local_rank[edge])
                    start = int(write_plan.chunk_offsets[owner])
                    end = start + local + 1
                    end_gate = event_g_cumsum[event]
                    state = chunk_states[owner] * torch.exp2(end_gate)[:, None, None]
                    for current in range(start, end):
                        decay = torch.exp2(end_gate - event_g_cumsum[current])
                        state = state + decay[:, None, None] * event_k[current, :, :, None] * event_u[current, :, None, :]
                response = torch.einsum("hk,hkv->hv", q[batch, time], state)
                output[batch, time] = output[batch, time] + read_weight[batch, time, slot] * response * scale
    return output


def _case(seed: int = 20261206):
    torch.manual_seed(seed)
    batch, length, heads, key_dim, value_dim, experts, chunk_size, topk = 2, 7, 2, 4, 6, 4, 3, 2
    write_idx = torch.tensor([[0, 0, 1, 0, 3, 1, 0], [2, 2, 2, 2, 2, 2, 2]], dtype=torch.int32)
    read_idx = torch.tensor(
        [
            [[1, 2], [0, 2], [2, 3], [1, 3], [0, 1], [2, 3], [1, 2]],
            [[0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]],
        ],
        dtype=torch.int32,
    )
    read_weight = torch.softmax(torch.randn(batch, length, topk), dim=-1)
    write_plan = _manual_write_plan(write_idx, experts, chunk_size)
    read_plan = ReadPlan.build(read_idx, read_weight, write_idx, write_plan)
    events = write_plan.num_events
    event_k = torch.randn(events, heads, key_dim, requires_grad=True)
    event_v = torch.randn(events, heads, value_dim, requires_grad=True)
    event_g = (-0.1 * torch.rand(events, heads)).requires_grad_()
    event_beta = (0.2 * torch.rand(events, heads)).requires_grad_()
    compact_initial = torch.randn(batch * experts, heads, key_dim, value_dim, requires_grad=True)
    q = torch.randn(batch, length, heads, key_dim, requires_grad=True)
    initial_public = compact_initial.reshape(batch, experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4)
    return write_plan, read_plan, event_k, event_v, event_g, event_beta, compact_initial, q, initial_public, read_weight


def _errors(actual, expected):
    delta = actual.float() - expected.float()
    return float(delta.abs().max()), float(delta.square().mean().sqrt())


def test_selected_state_vjp_matches_fixed_route_state_reference():
    write_plan, read_plan, event_k, event_u, event_g, event_beta, initial, q, initial_public, _ = _case(seed=20261220)
    _, event_g_cumsum, chunk_states, _, _ = _direct_transition(
        event_k.detach(), event_u.detach(), event_g.detach(), event_beta.detach(), initial.detach(), write_plan
    )
    d_selected = torch.randn(
        read_plan.batch,
        read_plan.length,
        read_plan.topk,
        q.shape[2],
        event_k.shape[-1],
        event_u.shape[-1],
    )

    k_ref = event_k.detach().clone().requires_grad_()
    u_ref = event_u.detach().clone().requires_grad_()
    g_ref = event_g_cumsum.detach().clone().requires_grad_()
    chunk_ref = chunk_states.detach().clone().requires_grad_()
    initial_ref = initial_public.detach().clone().requires_grad_()
    selected_states = []
    for batch_id in range(read_plan.batch):
        row = []
        for time in range(read_plan.length):
            slots = []
            for slot in range(read_plan.topk):
                edge = (batch_id * read_plan.length + time) * read_plan.topk + slot
                event = int(read_plan.event_ids[edge])
                expert = int(read_plan.experts[edge])
                if event < 0:
                    state = initial_ref[batch_id, :, expert]
                else:
                    owner = int(read_plan.owner_chunk[edge])
                    local = int(read_plan.owner_local_rank[edge])
                    start = int(write_plan.chunk_offsets[owner])
                    end_g = g_ref[event]
                    state = chunk_ref[owner] * torch.exp2(end_g)[:, None, None]
                    for current in range(start, start + local + 1):
                        decay = torch.exp2(end_g - g_ref[current])
                        state = state + decay[:, None, None] * k_ref[current, :, :, None] * u_ref[current, :, None, :]
                slots.append(state)
            row.append(torch.stack(slots, dim=0))
        selected_states.append(torch.stack(row, dim=0))
    selected_states = torch.stack(selected_states, dim=0)
    (selected_states * d_selected).sum().backward()
    expected = (k_ref.grad, u_ref.grad, g_ref.grad, chunk_ref.grad, initial_ref.grad)

    actual = selected_state_vjp(
        d_selected,
        q.detach(),
        event_k.detach(),
        event_u.detach(),
        event_g_cumsum.detach(),
        chunk_states.detach(),
        initial_public.detach(),
        write_plan,
        read_plan,
    )
    for candidate, reference in zip((actual[1], actual[2], actual[3], actual[4], actual[5]), expected):
        max_error, rms_error = _errors(candidate, reference)
        assert max_error < 3e-5
        assert rms_error < 5e-6
    assert torch.count_nonzero(actual[0]) == 0
    assert torch.count_nonzero(actual[6]) == 0


def test_write_plan_builder_handles_batch_expert_chunk_geometry():
    write_idx = torch.tensor(
        [[0, 0, 1, 0, 3, 1, 0], [2, 2, 2, 2, 2, 2, 2]],
        dtype=torch.int32,
    )
    write_plan = WritePlan.build(write_idx, num_experts=4, chunk_size=3)
    assert write_plan.stream_counts.tolist() == [4, 2, 0, 1, 0, 0, 7, 0]
    assert write_plan.num_events == 14
    assert write_plan.num_chunks == 7
    assert write_plan.chunk_offsets.tolist() == [0, 3, 4, 6, 7, 10, 13, 14]


def test_transition_adjoint_backend_is_explicit_and_cpu_reference_is_stable():
    write_plan, _, event_k, event_v, event_g, event_beta, initial, _, _, _ = _case()
    default = compact_transition_adjoint(
        event_k, event_v, event_g, event_beta, initial, write_plan,
    )
    explicit = compact_transition_adjoint(
        event_k, event_v, event_g, event_beta, initial, write_plan,
        backend="cpu_reference",
    )
    assert default.backend == "independent_recurrent_reverse_scan"
    assert explicit.backend == default.backend


def test_transition_adjoint_splits_effective_beta_and_write_gate():
    write_plan, _, event_k, event_v, event_g, event_beta, initial, _, _, _ = _case(seed=731)
    events, heads, key_dim = event_k.shape
    value_dim = event_v.shape[-1]
    gate = (torch.rand(events) * 0.5 + 0.5).requires_grad_()
    event_k_ref = event_k.detach().requires_grad_()
    event_v_ref = event_v.detach().requires_grad_()
    event_g_ref = event_g.detach().requires_grad_()
    event_beta_ref = event_beta.detach().requires_grad_()
    initial_ref = initial.detach().requires_grad_()
    d_event_v_new = torch.randn(events, heads, value_dim)
    d_final_state = torch.randn(write_plan.num_streams, heads, key_dim, value_dim)

    states = [initial_ref[stream] for stream in range(write_plan.num_streams)]
    residuals = []
    for event in range(events):
        stream = int(write_plan.event_stream[event])
        state = states[stream]
        key = event_k_ref[event]
        value = event_v_ref[event]
        effective_beta = event_beta_ref[event] * gate[event]
        pre = state * event_g_ref[event].exp()[:, None, None]
        correction = torch.einsum("hk,hkv->hv", key, pre)
        residual = effective_beta[:, None] * (value - correction)
        residuals.append(residual)
        states[stream] = pre + key[:, :, None] * residual[:, None, :]
    loss = (torch.stack(residuals) * d_event_v_new).sum()
    loss = loss + (torch.stack(states) * d_final_state).sum()
    expected = torch.autograd.grad(
        loss, (event_beta_ref, gate, initial_ref), retain_graph=False
    )

    actual = compact_transition_adjoint(
        event_k.detach().unsqueeze(0),
        event_v.detach().unsqueeze(0),
        event_g.detach().unsqueeze(0),
        event_beta.detach().unsqueeze(0),
        initial.detach().unsqueeze(0),
        write_plan,
        d_event_v_new=d_event_v_new,
        d_final_state=d_final_state,
        event_gate=gate.detach(),
    )
    assert actual.d_event_gate is not None
    assert torch.allclose(actual.d_event_beta, expected[0], atol=1e-5, rtol=1e-5)
    assert torch.allclose(actual.d_event_gate, expected[1], atol=1e-5, rtol=1e-5)
    assert torch.allclose(actual.d_initial[0], expected[2], atol=1e-5, rtol=1e-5)
    assert torch.equal(default.d_event_k, explicit.d_event_k)
    assert torch.equal(default.d_initial, explicit.d_initial)


def test_triton_backend_has_no_silent_cpu_fallback():
    write_plan, _, event_k, event_v, event_g, event_beta, initial, _, _, _ = _case()
    status = triton_transition_adjoint_shape_gate(
        event_k, event_v, event_g, event_beta, initial, write_plan,
    )
    assert not status.shape_supported
    assert not status.implemented
    assert "CUDA" in status.reason
    try:
        compact_transition_adjoint(
            event_k, event_v, event_g, event_beta, initial, write_plan,
            backend="triton",
        )
    except TransitionAdjointBackendError as exc:
        assert "shape/device gate" in str(exc)
    else:  # pragma: no cover - this protects the no-fallback contract
        raise AssertionError("triton backend silently fell through to CPU reference")


def test_compact_transition_adjoint_matches_direct_recurrent_vjp():
    write_plan, _, event_k, event_v, event_g, event_beta, initial, _, _, _ = _case()
    event_u, event_g_cumsum, chunk_states, _, final_states = _direct_transition(
        event_k, event_v, event_g, event_beta, initial, write_plan
    )
    cotangents = [torch.randn_like(event_k), torch.randn_like(event_u), torch.randn_like(event_g_cumsum)]
    d_chunk = torch.randn_like(chunk_states)
    d_final = torch.randn_like(final_states)
    d_initial = torch.randn_like(initial)
    loss = (
        (event_k * cotangents[0]).sum()
        + (event_u * cotangents[1]).sum()
        + (event_g_cumsum * cotangents[2]).sum()
        + (chunk_states * d_chunk).sum()
        + (final_states * d_final).sum()
        + (initial * d_initial).sum()
    )
    expected = torch.autograd.grad(loss, (event_k, event_v, event_g, event_beta, initial))
    actual = compact_transition_adjoint(
        event_k.detach(), event_v.detach(), event_g.detach(), event_beta.detach(), initial.detach(), write_plan,
        d_event_k=cotangents[0], d_event_v_new=cotangents[1], d_event_g_cumsum=cotangents[2],
        d_chunk_state=d_chunk, d_initial_state=d_initial, d_final_state=d_final,
    )
    for candidate, reference in zip((actual.d_event_k, actual.d_event_v, actual.d_event_g, actual.d_event_beta, actual.d_initial), expected):
        max_error, rms_error = _errors(candidate, reference)
        assert max_error < 2e-5
        assert rms_error < 3e-6
    assert actual.transition_input_gradients_ready
    assert (write_plan.stream_counts == 0).any()
    assert (write_plan.stream_counts.remainder(write_plan.chunk_size) != 0).any()


def test_compact_transition_adjoint_matches_dy_dfinal_and_combined_reference():
    for mode in ("dy", "dfinal", "both"):
        write_plan, read_plan, event_k, event_v, event_g, event_beta, initial, q, initial_public, read_weight = _case(
            seed=20261206 + (0 if mode == "dy" else 1 if mode == "dfinal" else 2)
        )
        event_u, event_g_cumsum, chunk_states, event_after, final_states = _direct_transition(
            event_k, event_v, event_g, event_beta, initial, write_plan
        )
        scale = event_k.shape[-1] ** -0.5
        output = _direct_owner_readout(
            q, event_k, event_u, event_g_cumsum, chunk_states, initial_public, read_weight,
            read_plan, write_plan, scale,
        )
        final_public = final_states.reshape(write_plan.sequence.batch, write_plan.num_experts, q.shape[2], q.shape[3], event_v.shape[-1]).permute(0, 2, 1, 3, 4)
        grad_output = torch.randn_like(output) if mode in ("dy", "both") else torch.zeros_like(output)
        grad_final_public = torch.randn_like(final_public) if mode in ("dfinal", "both") else torch.zeros_like(final_public)
        loss = (output * grad_output).sum() + (final_public * grad_final_public).sum()
        expected = torch.autograd.grad(loss, (event_k, event_v, event_g, event_beta, initial))

        # Derive intermediate dU/dH/dG/dK/dInitial from an independent
        # owner-major expression, then feed them to the transition adjoint.
        rk = event_k.detach().clone().requires_grad_()
        ru = event_u.detach().clone().requires_grad_()
        rg = event_g_cumsum.detach().clone().requires_grad_()
        rh = chunk_states.detach().clone().requires_grad_()
        ri = initial_public.detach().clone().requires_grad_()
        rq = q.detach().clone().requires_grad_()
        reference_output = _direct_owner_readout(rq, rk, ru, rg, rh, ri, read_weight, read_plan, write_plan, scale)
        reference_read_loss = (reference_output * grad_output).sum()
        readout_grads = torch.autograd.grad(reference_read_loss, (rq, rk, ru, rg, rh, ri))
        actual = compact_transition_adjoint(
            event_k.detach(), event_v.detach(), event_g.detach(), event_beta.detach(), initial.detach(), write_plan,
            d_event_k=readout_grads[1], d_event_v_new=readout_grads[2], d_event_g_cumsum=readout_grads[3],
            d_chunk_state=readout_grads[4], d_initial_state=readout_grads[5], d_final_state=grad_final_public,
        )
        for candidate, reference in zip((actual.d_event_k, actual.d_event_v, actual.d_event_g, actual.d_event_beta, actual.d_initial), expected):
            max_error, rms_error = _errors(candidate, reference)
            assert max_error < 3e-5
            assert rms_error < 5e-6
        assert (read_plan.event_ids < 0).any()


def test_compact_transition_adjoint_from_readout_small_shape_integration():
    """Exercise the production sparse-readout VJP before the transition bridge."""
    write_plan, read_plan, event_k, event_v, event_g, event_beta, initial, q, initial_public, read_weight = _case(
        seed=20261210
    )
    event_u, event_g_cumsum, chunk_states, _, _ = _direct_transition(
        event_k, event_v, event_g, event_beta, initial, write_plan
    )
    scale = event_k.shape[-1] ** -0.5
    grad_output = torch.randn(q.shape[0], q.shape[1], q.shape[2], event_v.shape[-1])

    q_ref = q.detach().clone().requires_grad_()
    k_ref = event_k.detach().clone().requires_grad_()
    u_ref = event_u.detach().clone().requires_grad_()
    g_ref = event_g_cumsum.detach().clone().requires_grad_()
    h_ref = chunk_states.detach().clone().requires_grad_()
    initial_ref = initial_public.detach().clone().requires_grad_()
    weight_ref = read_weight.detach().clone().requires_grad_()
    reference_output = _direct_owner_readout(
        q_ref,
        k_ref,
        u_ref,
        g_ref,
        h_ref,
        initial_ref,
        weight_ref,
        read_plan,
        write_plan,
        scale,
    )
    reference_grads = torch.autograd.grad(
        (reference_output * grad_output).sum(),
        (q_ref, k_ref, u_ref, g_ref, h_ref, initial_ref, weight_ref),
    )

    result, readout_grads = compact_transition_adjoint_from_readout(
        grad_output,
        q.detach(),
        event_k.detach(),
        event_u.detach(),
        event_g_cumsum.detach(),
        chunk_states.detach(),
        initial_public.detach(),
        read_weight.detach(),
        write_plan,
        read_plan,
        event_k.detach(),
        event_v.detach(),
        event_g.detach(),
        event_beta.detach(),
        initial.detach(),
        scale=scale,
    )
    assert readout_grads is not None
    for actual, expected in zip(readout_grads, reference_grads):
        max_error, rms_error = _errors(actual, expected)
        assert max_error < 3e-5
        assert rms_error < 5e-6
    for gradient in (
        result.d_event_k,
        result.d_event_v,
        result.d_event_g,
        result.d_event_beta,
        result.d_initial,
    ):
        assert torch.isfinite(gradient.float()).all()
    assert result.readiness == "cpu_fp32_reference"
