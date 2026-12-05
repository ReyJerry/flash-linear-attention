"""D P0 causal audit for the selected-state Triton path.

This file is an audit artifact. It imports a supplied exact.py snapshot and
does not modify the public source tree.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

import torch


def load_exact(path: str):
    spec = importlib.util.spec_from_file_location("audit_state_moe_exact", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_case():
    torch.manual_seed(20261205)
    batch, length, heads, key_dim, value_dim, experts, index_dim = 1, 16, 1, 64, 32, 3, 4
    device = torch.device("cuda")
    dtype = torch.bfloat16
    q = torch.zeros(batch, length, heads, key_dim, device=device, dtype=dtype)
    q[..., 0] = 1
    k = torch.zeros_like(q)
    k[:, 6, :, 0] = 1
    v = torch.zeros(batch, length, heads, value_dim, device=device, dtype=dtype)
    v[:, 6] = 2
    log_decay = torch.full((batch, length, heads), -0.05, device=device, dtype=dtype)
    beta = torch.ones((batch, length, heads), device=device, dtype=dtype)
    address = torch.zeros(experts, key_dim, device=device, dtype=dtype)
    address[0, 0] = -1
    address[1, 0] = 1
    index_proj = torch.zeros(key_dim, index_dim, device=device, dtype=dtype)
    gamma = torch.zeros(heads, device=device, dtype=dtype)
    state = torch.zeros(batch, heads, experts, key_dim, value_dim, device=device, dtype=torch.float32)
    write_expert = torch.zeros(batch, length, device=device, dtype=torch.int64)
    write_expert[:, 6] = 1
    write_gate = torch.ones(batch, length, device=device, dtype=torch.float32)
    return {
        "q": q,
        "k": k,
        "v": v,
        "log_decay": log_decay,
        "beta": beta,
        "address": address,
        "index_proj": index_proj,
        "gamma": gamma,
        "state": state,
        "write_expert": write_expert,
        "write_gate": write_gate,
        "scale": key_dim ** -0.5,
        "index_dim": index_dim,
        "read_topk": 1,
        "tie_break_epsilon": 1e-7,
    }


def run_direct(module, case, *, v_override=None):
    values = dict(case)
    if v_override is not None:
        values["v"] = v_override
    args = (
        values["state"], values["q"], values["k"], values["v"], values["log_decay"],
        values["beta"], values["write_expert"], values["write_gate"], values["address"],
        values["index_proj"], values["gamma"], values["scale"], values["index_dim"],
        values["read_topk"], values["tie_break_epsilon"], True,
    )
    return module._run_transition_first_chunk_triton(*args)


def tensor_stats(tensor: torch.Tensor) -> dict[str, object]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "max_abs": float(tensor.float().abs().max().item()),
        "finite": bool(torch.isfinite(tensor.float()).all().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exact", required=True)
    args = parser.parse_args()
    module = load_exact(args.exact)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    case = make_case()
    supported = bool(module._triton_transition_supported(
        case["state"], case["q"], case["index_dim"], case["q"].shape[1]
    ))
    if not supported:
        raise AssertionError("test shape is not supported by the Triton transition gate")

    fallback_calls = 0
    original_reference = module._run_transition_first_chunk

    def fail_reference(*unused):
        nonlocal fallback_calls
        fallback_calls += 1
        raise AssertionError("Triton selected-state test fell back to the reference path")

    module._run_transition_first_chunk = fail_reference
    try:
        baseline = run_direct(module, case)
        changed_v = case["v"].clone()
        changed_v[:, 6] = 7
        changed = run_direct(module, case, v_override=changed_v)
    finally:
        module._run_transition_first_chunk = original_reference
    torch.cuda.synchronize()

    baseline_output, _, baseline_selected, baseline_weights, *_ = baseline
    changed_output, _, changed_selected, changed_weights, *_ = changed
    _, _, rank_by_token = module._build_chunk_write_layout(case["write_expert"], experts=3)
    prefix_expert = baseline_selected[:, :6, 0]
    prefix_rank = rank_by_token.gather(-1, baseline_selected.clamp_min(0))[:, :6, 0]
    prefix_has_no_write = rank_by_token.gather(-1, baseline_selected.clamp_min(0))[:, :6, 0].eq(-1)
    prefix_output_diff = (changed_output[:, :6].float() - baseline_output[:, :6].float()).abs().max()
    prefix_route_equal = torch.equal(changed_selected[:, :6], baseline_selected[:, :6])
    prefix_weight_diff = (changed_weights[:, :6].float() - baseline_weights[:, :6].float()).abs().max()
    future_output_diff = (changed_output[:, 6:].float() - baseline_output[:, 6:].float()).abs().max()
    causal = bool(
        prefix_has_no_write.all().item()
        and prefix_route_equal
        and prefix_output_diff.item() == 0
        and prefix_weight_diff.item() == 0
        and future_output_diff.item() > 0
        and fallback_calls == 0
    )

    # Exercise the public switch. The wrapper records entry into the Triton
    # transition function and checks its support predicate on every call.
    transition_calls = []
    original_triton = module._run_transition_first_chunk_triton

    def record_triton(*triton_args):
        transition_calls.append({
            "supported": bool(module._triton_transition_supported(
                triton_args[0], triton_args[1], triton_args[12], triton_args[1].shape[1]
            )),
        })
        return original_triton(*triton_args)

    module._run_transition_first_chunk_triton = record_triton
    try:
        public_inputs = []
        for name in ("q", "k", "v", "log_decay", "beta", "address", "index_proj", "gamma"):
            tensor = case[name].detach().clone()
            tensor.requires_grad_(True)
            public_inputs.append(tensor)
        public_output, public_state, _ = module.exact_projected_state_routing(
            *public_inputs,
            read_topk=1,
            index_dim=case["index_dim"],
            chunk_size=case["q"].shape[1],
            use_checkpoint=False,
            return_metadata=False,
            _use_triton_transition=True,
        )
    finally:
        module._run_transition_first_chunk_triton = original_triton
    torch.cuda.synchronize()

    # Compare the selected IDs and weights produced by the Triton forward
    # route computation with the reference graph used by custom backward.
    forward_selected = None
    forward_weights = None
    backward_selected = None
    backward_weights = None
    original_triton = module._run_transition_first_chunk_triton
    original_reference = module._run_transition_first_chunk

    def capture_forward(*triton_args):
        nonlocal forward_selected, forward_weights
        result = original_triton(*triton_args)
        metadata = original_triton(*triton_args[:-1], True)
        forward_selected = metadata[2].detach().clone()
        forward_weights = metadata[3].detach().clone()
        return result

    def capture_backward(*reference_args):
        nonlocal backward_selected, backward_weights
        result = original_reference(*reference_args)
        with torch.no_grad():
            metadata = original_reference(*reference_args[:-1], True)
        backward_selected = metadata[2].detach().clone()
        backward_weights = metadata[3].detach().clone()
        return result

    module._run_transition_first_chunk_triton = capture_forward
    module._run_transition_first_chunk = capture_backward
    try:
        backward_inputs = []
        for name in ("q", "k", "v", "log_decay", "beta", "address", "index_proj", "gamma"):
            tensor = case[name].detach().clone()
            tensor.requires_grad_(True)
            backward_inputs.append(tensor)
        output, final_state, _ = module.exact_projected_state_routing(
            *backward_inputs,
            read_topk=1,
            index_dim=case["index_dim"],
            chunk_size=case["q"].shape[1],
            use_checkpoint=False,
            return_metadata=False,
            _use_triton_transition=True,
        )
        loss = output.float().square().mean() + 0.1 * final_state.float().square().mean()
        loss.backward()
    finally:
        module._run_transition_first_chunk_triton = original_triton
        module._run_transition_first_chunk = original_reference
    torch.cuda.synchronize()

    ids_equal = forward_selected is not None and backward_selected is not None and torch.equal(
        forward_selected, backward_selected
    )
    weights_max_abs = None
    if forward_weights is not None and backward_weights is not None:
        weights_max_abs = float((forward_weights.float() - backward_weights.float()).abs().max().item())
    grads_finite = all(t.grad is not None and torch.isfinite(t.grad.float()).all().item() for t in backward_inputs)

    result = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "triton": getattr(module.triton, "__version__", "unknown"),
        "shape": {"B": 1, "T": 16, "H": 1, "K": 64, "V": 32, "E": 3, "R": 4, "read_topk": 1},
        "triton_support_predicate": supported,
        "direct_selected_state_path": {"fallback_calls": fallback_calls, "actual_kernel_path": fallback_calls == 0},
        "rank_minus_one_causality": {
            "prefix_selected_expert": prefix_expert.tolist(),
            "prefix_selected_rank": prefix_rank.tolist(),
            "prefix_has_no_write": bool(prefix_has_no_write.all().item()),
            "prefix_output_max_abs_diff": float(prefix_output_diff.item()),
            "prefix_route_equal": prefix_route_equal,
            "prefix_weight_max_abs_diff": float(prefix_weight_diff.item()),
            "future_output_max_abs_diff": float(future_output_diff.item()),
            "pass": causal,
        },
        "public_use_triton_transition": {
            "calls": len(transition_calls),
            "records": transition_calls,
            "pass": bool(transition_calls) and all(item["supported"] for item in transition_calls),
        },
        "selected_id_forward_backward": {
            "forward_ids_captured": forward_selected is not None,
            "backward_ids_captured": backward_selected is not None,
            "ids_equal": ids_equal,
            "weights_max_abs_diff": weights_max_abs,
            "grads_finite": grads_finite,
            "pass": bool(ids_equal and weights_max_abs is not None and weights_max_abs == 0 and grads_finite),
        },
        "source_observation": {
            "custom_backward_recomputes_reference_route": True,
            "selected_ids_saved_in_custom_ctx": False,
            "note": "Forward/backward selected IDs are equal for deterministic inputs, but ctx.save_for_backward stores inputs and does not store selected IDs explicitly.",
        },
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
