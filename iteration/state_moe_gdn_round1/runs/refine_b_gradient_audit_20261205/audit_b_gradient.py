import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

import torch


AUDIT_SOURCE = Path(sys.argv[1])
BOUNDARY_SHA256 = hashlib.sha256(AUDIT_SOURCE.read_bytes()).hexdigest()
spec = importlib.util.spec_from_file_location("boundary_audit_module", AUDIT_SOURCE)
boundary = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(boundary)


def make_inputs(dtype=torch.float32):
    torch.manual_seed(20261205)
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 10, 2, 4, 6, 4, 2
    q = torch.randn(batch, length, heads, key_dim, device="cuda", dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn(batch, length, heads, value_dim, device="cuda", dtype=dtype)
    log_decay = (-0.15 - 0.25 * torch.rand(batch, length, heads, device="cuda")).to(dtype)
    beta = (0.2 + 0.6 * torch.rand(batch, length, heads, device="cuda")).to(dtype)
    route_keys = torch.randn(experts, key_dim, device="cuda", dtype=torch.float32)
    index_proj = torch.randn(key_dim, index_dim, device="cuda", dtype=torch.float32)
    gamma = torch.full((batch, length, heads), 0.35, device="cuda", dtype=torch.float32)
    write_idx = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 0, 1]], device="cuda", dtype=torch.long)
    return q, k, v, log_decay, beta, route_keys, index_proj, gamma, write_idx


def clone_requires_grad(values):
    return [value.detach().clone().requires_grad_() for value in values]


def optional_prefix_norm(tensor):
    if tensor is None:
        return None
    return float(tensor[:, :3].float().norm().cpu())


def direct_write_checkpoints(q, k, v, log_decay, beta, write_idx, experts, index_dim):
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    state = torch.zeros(batch, heads, experts, key_dim, value_dim, device=q.device, dtype=torch.float32)
    checkpoints = []
    for token in range(length):
        if token % 3 == 0:
            checkpoints.append(state[..., :index_dim])
        decay = log_decay[:, token].float().exp().view(batch, heads, 1, 1)
        beta_token = beta[:, token].float()
        selected_idx = write_idx[:, token].view(batch, 1, 1, 1, 1).expand(-1, heads, -1, key_dim, value_dim)
        selected = state.gather(2, selected_idx).squeeze(2)
        selected = selected * decay
        key_token = k[:, token].float()
        value_token = v[:, token].float()
        residual = value_token - (selected * key_token.unsqueeze(-1)).sum(dim=-2)
        selected_next = selected + key_token.unsqueeze(-1) * (residual * beta_token.unsqueeze(-1)).unsqueeze(-2)
        state = state.scatter(2, selected_idx, selected_next.unsqueeze(2))
    return torch.stack(checkpoints, dim=1)


def route_loss(boundary_states, q, route_keys, index_proj, gamma, read_idx, state_weight, route_weight):
    batch, length, heads, key_dim = q.shape
    boundary_ids = torch.arange(length, device=q.device, dtype=torch.long) // 3
    state_index = boundary_states.index_select(1, boundary_ids)[..., : index_proj.shape[-1]].float()
    qf = q.float()
    base = torch.einsum("bthk,ek->bthe", qf, route_keys.float()) * (key_dim ** -0.5)
    index_query = torch.einsum("bthk,kr->bthr", qf, index_proj.float())
    index_value = torch.einsum("bthk,bthekr->bther", qf, state_index)
    dynamic = (index_value * index_query.unsqueeze(-2)).sum(dim=-1)
    logits = (base + gamma.float().unsqueeze(-1) * dynamic).mean(dim=2)
    read_weight = logits.gather(-1, read_idx).softmax(-1)
    return (boundary_states.float() * state_weight).sum() + (read_weight.float() * route_weight).sum()


def run_private(dtype, use_checkpoint):
    base = make_inputs(dtype)
    tensors = clone_requires_grad(base[:7])
    q, k, v, log_decay, beta, route_keys, index_proj = tensors
    gamma = base[7].detach().clone().requires_grad_()
    write_idx = base[8]
    state = torch.zeros(1, 2, 4, 4, 6, device="cuda", dtype=torch.float32)
    boundary_states, read_idx, _ = boundary._build_dynamic_boundary_metadata(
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
        4 ** -0.5,
        3,
        False,
        use_checkpoint,
    )
    torch.manual_seed(991)
    state_weight = torch.randn_like(boundary_states)
    route_weight = torch.randn_like(boundary._boundary_read_logits_batched(q, boundary_states, route_keys, index_proj, gamma, 4 ** -0.5, 3).gather(-1, read_idx).softmax(-1))
    loss = route_loss(boundary_states, q, route_keys, index_proj, gamma, read_idx, state_weight, route_weight)
    loss.backward()
    grads = [
        None if tensor.grad is None else tensor.grad.detach().float().cpu()
        for tensor in (*tensors, gamma)
    ]
    return {
        "loss": float(loss.detach().cpu()),
        "boundary_states": boundary_states.detach().float().cpu(),
        "read_idx": read_idx.detach().cpu(),
        "grads": grads,
        "grad_none": [index for index, grad in enumerate(grads) if grad is None],
        "grad_norms": [None if grad is None else float(grad.norm()) for grad in grads],
        "cross_window_grad_norm_q_tokens_0_2": optional_prefix_norm(tensors[0].grad),
        "cross_window_grad_norm_k_tokens_0_2": optional_prefix_norm(tensors[1].grad),
        "cross_window_grad_norm_v_tokens_0_2": optional_prefix_norm(tensors[2].grad),
    }


def run_private_state_only(use_checkpoint):
    base = make_inputs(torch.float32)
    tensors = clone_requires_grad(base[:5])
    q, k, v, log_decay, beta = tensors
    state = torch.zeros(1, 2, 4, 4, 6, device="cuda", dtype=torch.float32)
    boundary_states, _, _ = boundary._build_dynamic_boundary_metadata(
        state,
        q,
        k,
        v,
        log_decay,
        beta,
        base[8],
        base[5],
        base[6],
        base[7],
        3,
        2,
        4 ** -0.5,
        3,
        False,
        use_checkpoint,
    )
    torch.manual_seed(991)
    state_weight = torch.randn_like(boundary_states)
    loss = (boundary_states.float() * state_weight).sum()
    graph_requires_grad = bool(loss.requires_grad)
    if graph_requires_grad:
        loss.backward()
    return {
        "boundary_states": boundary_states.detach().float().cpu(),
        "grads": [None if tensor.grad is None else tensor.grad.detach().float().cpu() for tensor in tensors],
        "grad_none": [index for index, tensor in enumerate(tensors) if tensor.grad is None],
        "loss_requires_grad": graph_requires_grad,
    }


def compare_state_only(private, independent):
    pairs = [(private["boundary_states"], independent["boundary_states"])]
    grad_pairs = []
    for left, right in zip(private["grads"], independent["grads"]):
        if left is not None and right is not None:
            grad_pairs.append((left, right))
    pairs.extend(grad_pairs)
    return {
        "max_abs": max(float((left - right).abs().max()) for left, right in pairs),
        "max_rel": max(float(((left - right).abs() / right.abs().clamp_min(1e-8)).max()) for left, right in pairs),
        "private_grad_none": private["grad_none"],
        "independent_grad_none": independent["grad_none"],
        "private_loss_requires_grad": private["loss_requires_grad"],
    }


def compare(a, b):
    tensor_pairs = [(a["boundary_states"], b["boundary_states"])]
    tensor_pairs.extend(
        (left, right)
        for left, right in zip(a["grads"], b["grads"])
        if left is not None and right is not None
    )
    missing_gradient_mismatch = [
        index for index, (left, right) in enumerate(zip(a["grads"], b["grads"]))
        if (left is None) != (right is None)
    ]
    return {
        "max_abs": max(float((left - right).abs().max()) for left, right in tensor_pairs),
        "max_rel": max(float(((left - right).abs() / right.abs().clamp_min(1e-8)).max()) for left, right in tensor_pairs),
        "read_idx_equal": bool(torch.equal(a["read_idx"], b["read_idx"])),
        "loss_abs": abs(a["loss"] - b["loss"]),
        "grad_none_off": a["grad_none"],
        "grad_none_on": b["grad_none"],
        "missing_gradient_mismatch": missing_gradient_mismatch,
    }


def public_checkpoint_call_count():
    base = make_inputs(torch.float32)
    tensors = clone_requires_grad(base[:7])
    q, k, v, log_decay, beta, route_keys, index_proj = tensors
    gamma = base[7].detach().clone().requires_grad_()
    calls = []
    original_checkpoint = boundary.checkpoint

    def counted_checkpoint(*args, **kwargs):
        calls.append(True)
        return original_checkpoint(*args, **kwargs)

    boundary.checkpoint = counted_checkpoint
    try:
        output, final_state = boundary.state_moe_boundary(
            q, k, v, log_decay, beta, route_keys,
            index_proj=index_proj, gamma=gamma, refresh_interval=3,
            kernel_tile_size=3, read_topk=2, output_final_state=True,
        )
        loss = output.float().square().mean() + 0.1 * final_state.float().square().mean()
        loss.backward()
    finally:
        boundary.checkpoint = original_checkpoint
    return {
        "checkpoint_calls": len(calls),
        "output_finite": bool(torch.isfinite(output.float()).all()),
        "gradient_finite": all(tensor.grad is not None and torch.isfinite(tensor.grad.float()).all() for tensor in (*tensors, gamma)),
    }


def main():
    torch.cuda.set_device(0)
    results = {
        "source_sha256": BOUNDARY_SHA256,
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "triton": __import__("triton").__version__,
            "device": torch.cuda.get_device_name(0),
            "device_count": torch.cuda.device_count(),
            "platform": platform.platform(),
        },
        "shape": {"B": 1, "T": 10, "H": 2, "dk": 4, "dv": 6, "E": 4, "R": 2, "refresh": 3, "Kr": 2},
    }
    fp32_off = run_private(torch.float32, False)
    fp32_on = run_private(torch.float32, True)
    results["fp32_private_checkpoint_equivalence"] = compare(fp32_off, fp32_on)
    results["fp32_private_cross_window_gradients_off"] = {
        key: fp32_off[key] for key in fp32_off if key.startswith("cross_window_grad_norm")
    }
    results["fp32_private_cross_window_gradients_on"] = {
        key: fp32_on[key] for key in fp32_on if key.startswith("cross_window_grad_norm")
    }
    independent_state = make_inputs(torch.float32)
    independent_tensors = clone_requires_grad(independent_state[:5])
    independent_checkpoints = direct_write_checkpoints(*independent_tensors, independent_state[8], 4, 2)
    torch.manual_seed(991)
    independent_weight = torch.randn_like(independent_checkpoints)
    (independent_checkpoints.float() * independent_weight).sum().backward()
    independent_result = {
        "boundary_states": independent_checkpoints.detach().float().cpu(),
        "grads": [None if tensor.grad is None else tensor.grad.detach().float().cpu() for tensor in independent_tensors],
        "grad_none": [index for index, tensor in enumerate(independent_tensors) if tensor.grad is None],
    }
    results["fp32_state_only_checkpoint_on_vs_independent_backward"] = compare_state_only(
        run_private_state_only(True), independent_result
    )
    results["fp32_state_only_checkpoint_off_vs_independent_backward"] = compare_state_only(
        run_private_state_only(False), independent_result
    )
    direct_base = make_inputs(torch.float32)
    direct_tensors = clone_requires_grad(direct_base[:5])
    direct_checkpoints = direct_write_checkpoints(*direct_tensors, direct_base[8], 4, 2)
    private_tensors = clone_requires_grad(direct_base[:7])
    private_states, private_idx, _ = boundary._build_dynamic_boundary_metadata(
        torch.zeros(1, 2, 4, 4, 6, device="cuda"),
        *private_tensors[:5],
        direct_base[8],
        private_tensors[5], private_tensors[6], direct_base[7],
        3, 2, 4 ** -0.5, 3, False, False,
    )
    results["fp32_private_vs_independent_write_scan"] = {
        "checkpoint_max_abs": float((private_states.detach().float().cpu() - direct_checkpoints.detach().float().cpu()).abs().max()),
        "checkpoint_max_rel": float((((private_states.detach().float().cpu() - direct_checkpoints.detach().float().cpu()).abs()) / direct_checkpoints.detach().float().cpu().abs().clamp_min(1e-8)).max()),
    }
    results["bf16_private_checkpoint_equivalence"] = compare(run_private(torch.bfloat16, False), run_private(torch.bfloat16, True))
    results["public_dynamic_path_checkpoint_instrumentation"] = public_checkpoint_call_count()
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
