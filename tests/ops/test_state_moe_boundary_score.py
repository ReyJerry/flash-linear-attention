# Copyright (c) 2026, State MoE GDN Round 1 contributors

import torch
import pytest

import fla.ops.state_moe.boundary as boundary_ops
from fla.ops.state_moe.boundary import _boundary_read_logits_batched
from fla.ops.state_moe.boundary import _stable_topk


def _score_inputs(
    *,
    batch: int = 2,
    length: int = 11,
    heads: int = 3,
    key_dim: int = 6,
    experts: int = 5,
    index_dim: int = 3,
):
    generator = torch.Generator().manual_seed(20261206)
    q = torch.randn(batch, length, heads, key_dim, generator=generator)
    boundary_count = (length + 3) // 3
    boundary_states = torch.randn(
        batch,
        boundary_count,
        heads,
        experts,
        key_dim,
        index_dim,
        generator=generator,
    )
    route_keys = torch.randn(experts, key_dim, generator=generator)
    index_proj = torch.randn(key_dim, index_dim, generator=generator)
    gamma = torch.rand(batch, length, heads, generator=generator) + 0.1
    return q, boundary_states, route_keys, index_proj, gamma


def _reference_segmented_score(
    q: torch.Tensor,
    boundary_states: torch.Tensor,
    route_keys: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    route_scale: float,
    refresh_interval: int,
) -> torch.Tensor:
    q_float = q.float()
    base = torch.einsum("bthk,ek->bthe", q_float, route_keys.float()) * route_scale
    segments = []
    for start in range(0, q.shape[1], refresh_interval):
        end = min(start + refresh_interval, q.shape[1])
        state_index = boundary_states[:, start // refresh_interval].float()
        index_value = torch.einsum(
            "bthk,bhekr->bther",
            q_float[:, start:end],
            state_index,
        )
        index_query = torch.einsum(
            "bthk,kr->bthr",
            q_float[:, start:end],
            index_proj.float(),
        )
        dynamic = (index_value * index_query.unsqueeze(-2)).sum(dim=-1)
        segments.append(
            (base[:, start:end] + gamma[:, start:end].float().unsqueeze(-1) * dynamic).mean(dim=2)
        )
    return torch.cat(segments, dim=1)


def test_batched_route_score_matches_segmented_reference_and_gradients():
    inputs = _score_inputs()
    q, states, route_keys, index_proj, gamma = [
        value.detach().clone().requires_grad_(True) for value in inputs
    ]
    reference = _reference_segmented_score(q, states, route_keys, index_proj, gamma, 0.5, 3)
    actual = _boundary_read_logits_batched(q, states, route_keys, index_proj, gamma, 0.5, 3)
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)

    grad_output = torch.randn_like(actual)
    reference_grads = torch.autograd.grad(reference, (q, states, route_keys, index_proj, gamma), grad_output)
    actual_grads = torch.autograd.grad(actual, (q, states, route_keys, index_proj, gamma), grad_output)
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        torch.testing.assert_close(actual_grad, reference_grad, atol=2e-6, rtol=2e-6)
        assert torch.isfinite(actual_grad).all()


def test_topk_and_read_weight_reuse_one_route_score(monkeypatch):
    q, states, route_keys, index_proj, gamma = _score_inputs(
        batch=1, length=8, heads=2, key_dim=4, experts=3, index_dim=2
    )
    calls = []
    original = boundary_ops._boundary_read_logits_batched

    def counted_score(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(boundary_ops, "_boundary_read_logits_batched", counted_score)
    logits = boundary_ops._boundary_read_logits_batched(
        q, states, route_keys, index_proj, gamma, 0.5, 3
    )
    with torch.no_grad():
        read_idx = _stable_topk(logits.detach(), 2)
    read_weight = logits.gather(-1, read_idx).softmax(dim=-1)
    assert len(calls) == 1
    assert read_idx.shape == (1, 8, 2)
    torch.testing.assert_close(read_weight.sum(dim=-1), torch.ones(1, 8))


def test_dynamic_metadata_constructs_score_once(monkeypatch):
    batch, length, heads, key_dim, value_dim, experts = 1, 8, 1, 4, 5, 3
    generator = torch.Generator().manual_seed(7)
    state = torch.zeros(batch, heads, experts, key_dim, value_dim)
    q = torch.randn(batch, length, heads, key_dim, generator=generator)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, heads, value_dim, generator=generator)
    log_decay = -torch.rand(batch, length, heads, generator=generator) * 0.2
    beta = torch.sigmoid(torch.randn(batch, length, heads, generator=generator))
    write_idx = torch.tensor([[0, 1, 0, 2, 1, 0, 2, 1]], dtype=torch.long)
    route_keys = torch.randn(experts, key_dim, generator=generator)
    index_proj = torch.randn(key_dim, 2, generator=generator)
    gamma = torch.full((batch, length, heads), 0.25)
    calls = []
    original = boundary_ops._boundary_read_logits_batched

    def counted_score(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(boundary_ops, "_boundary_read_logits_batched", counted_score)
    _, read_idx, read_weight = boundary_ops._build_dynamic_boundary_metadata(
        state,
        q,
        k,
        v,
        log_decay,
        beta,
        write_idx,
        route_keys,
        index_proj,
        gamma,
        3,
        2,
        0.5,
        2,
        False,
        False,
    )
    assert len(calls) == 1
    assert read_idx.shape == (batch, length, 2)
    torch.testing.assert_close(read_weight.sum(dim=-1), torch.ones(batch, length))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="H20 correctness requires CUDA")
def test_h20_bf16_real_shape_route_score_is_finite_and_matches_reference():
    batch, length, heads, key_dim, experts, index_dim, refresh_interval = 1, 4096, 8, 64, 16, 4, 64
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(20261206)
    q = torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.bfloat16, generator=generator)
    q = torch.nn.functional.normalize(q.float(), p=2, dim=-1).to(torch.bfloat16).detach().requires_grad_(True)
    boundary_states = torch.randn(
        batch,
        length // refresh_interval,
        heads,
        experts,
        key_dim,
        index_dim,
        device=device,
        dtype=torch.float32,
        generator=generator,
        requires_grad=True,
    )
    route_keys = torch.nn.functional.normalize(
        torch.randn(experts, key_dim, device=device, dtype=torch.float32, generator=generator),
        p=2,
        dim=-1,
    ).detach().requires_grad_(True)
    index_proj = torch.randn(key_dim, index_dim, device=device, dtype=torch.float32, generator=generator).detach().requires_grad_(True)
    gamma = (torch.rand(batch, length, heads, device=device, dtype=torch.float32, generator=generator) + 0.1).detach().requires_grad_(True)
    actual = _boundary_read_logits_batched(
        q,
        boundary_states,
        route_keys,
        index_proj,
        gamma,
        key_dim**-0.5,
        refresh_interval,
    )
    reference = _reference_segmented_score(
        q,
        boundary_states,
        route_keys,
        index_proj,
        gamma,
        key_dim**-0.5,
        refresh_interval,
    )
    torch.testing.assert_close(actual, reference, atol=3e-4, rtol=3e-3)
    with torch.no_grad():
        actual_idx = _stable_topk(actual, 2)
        reference_idx = _stable_topk(reference, 2)
        torch.testing.assert_close(actual_idx, reference_idx)
        actual_weight = actual.gather(-1, actual_idx).softmax(dim=-1)
        assert torch.isfinite(actual_weight).all()
        torch.testing.assert_close(actual_weight.sum(dim=-1), torch.ones(batch, length, device=device))
    actual.float().square().mean().backward()
    for tensor in (q, boundary_states, route_keys, index_proj, gamma):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()

