"""D2 H20 gate for the compact Triton transition-first path."""

from __future__ import annotations

import json
import importlib.util
import sys

import torch


_EXACT_PATH = '/workspace/flash-linear-attention/fla/ops/state_moe/exact.py'
_SPEC = importlib.util.spec_from_file_location('state_moe_exact_d2', _EXACT_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f'cannot load {_EXACT_PATH}')
_EXACT = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _EXACT
_SPEC.loader.exec_module(_EXACT)
benchmark_exact_projected_state_routing = _EXACT.benchmark_exact_projected_state_routing
exact_projected_state_routing = _EXACT.exact_projected_state_routing


def make_inputs(batch, length, heads, key_dim, value_dim, experts, index_dim, dtype, requires_grad):
    q = torch.randn(batch, length, heads, key_dim, device='cuda', dtype=dtype, requires_grad=requires_grad)
    k = torch.randn_like(q, requires_grad=requires_grad)
    v = torch.randn(batch, length, heads, value_dim, device='cuda', dtype=dtype, requires_grad=requires_grad)
    log_decay = torch.full((batch, length, heads), -0.05, device='cuda', dtype=dtype, requires_grad=requires_grad)
    beta = torch.full((batch, length, heads), 0.2, device='cuda', dtype=dtype, requires_grad=requires_grad)
    address = torch.randn(experts, key_dim, device='cuda', dtype=dtype, requires_grad=requires_grad)
    index_proj = torch.randn(key_dim, index_dim, device='cuda', dtype=dtype, requires_grad=requires_grad)
    gamma = torch.full((heads,), 0.1, device='cuda', dtype=dtype, requires_grad=requires_grad)
    return q, k, v, log_decay, beta, address, index_proj, gamma


def main():
    torch.manual_seed(20261205)
    batch, length, heads, key_dim, value_dim, experts, index_dim, read_topk = 1, 128, 8, 64, 128, 16, 4, 2
    dtype = torch.bfloat16

    reference_inputs = make_inputs(batch, length, heads, key_dim, value_dim, experts, index_dim, dtype, False)
    triton_inputs = tuple(t.detach().clone().requires_grad_() for t in reference_inputs)
    with torch.no_grad():
        reference_output, reference_state, _ = exact_projected_state_routing(
            *reference_inputs,
            read_topk=read_topk,
            index_dim=index_dim,
            chunk_size=64,
            use_checkpoint=False,
        )
        triton_output, triton_state, _ = exact_projected_state_routing(
            *triton_inputs,
            read_topk=read_topk,
            index_dim=index_dim,
            chunk_size=64,
            use_checkpoint=False,
            _use_triton_transition=True,
        )
    torch.cuda.synchronize()
    forward = {
        'output_max_abs': float((triton_output.float() - reference_output.float()).abs().max()),
        'state_max_abs': float((triton_state.float() - reference_state.float()).abs().max()),
        'output_rms': float((triton_output.float() - reference_output.float()).square().mean().sqrt()),
        'state_rms': float((triton_state.float() - reference_state.float()).square().mean().sqrt()),
        'output_finite': bool(torch.isfinite(triton_output.float()).all()),
        'state_finite': bool(torch.isfinite(triton_state.float()).all()),
        'output_dtype': str(triton_output.dtype),
        'state_dtype': str(triton_state.dtype),
    }

    reference_inputs = make_inputs(batch, length, heads, key_dim, value_dim, experts, index_dim, dtype, True)
    triton_inputs = tuple(t.detach().clone().requires_grad_() for t in reference_inputs)
    reference_output, reference_state, _ = exact_projected_state_routing(
        *reference_inputs,
        read_topk=read_topk,
        index_dim=index_dim,
        chunk_size=64,
        use_checkpoint=False,
    )
    triton_output, triton_state, _ = exact_projected_state_routing(
        *triton_inputs,
        read_topk=read_topk,
        index_dim=index_dim,
        chunk_size=64,
        use_checkpoint=False,
        _use_triton_transition=True,
    )
    reference_loss = reference_output.float().square().mean() + 0.1 * reference_state.float().square().mean()
    triton_loss = triton_output.float().square().mean() + 0.1 * triton_state.float().square().mean()
    reference_loss.backward()
    triton_loss.backward()
    gradient_max_abs = {}
    names = ('q', 'k', 'v', 'log_decay', 'beta', 'address', 'index_proj', 'gamma')
    for name, reference_tensor, triton_tensor in zip(names, reference_inputs, triton_inputs):
        gradient_max_abs[name] = float((reference_tensor.grad.float() - triton_tensor.grad.float()).abs().max())
    backward = {
    'loss_abs': float((reference_loss - triton_loss).detach().abs()),
        'gradient_max_abs': gradient_max_abs,
        'all_grad_finite': all(bool(torch.isfinite(tensor.grad.float()).all()) for tensor in triton_inputs),
    }

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    triton_benchmark = benchmark_exact_projected_state_routing(
        batch=1,
        length=512,
        heads=heads,
        key_dim=key_dim,
        value_dim=value_dim,
        experts=experts,
        index_dim=index_dim,
        read_topk=read_topk,
        chunk_size=64,
        dtype=dtype,
        warmup=1,
        repeats=3,
        backward=True,
        use_triton_transition=True,
    )
    triton_peak = {
        'peak_allocated_gib_after_benchmark': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib_after_benchmark': torch.cuda.max_memory_reserved() / 2**30,
    }
    torch.cuda.reset_peak_memory_stats()
    reference_benchmark = benchmark_exact_projected_state_routing(
        batch=1,
        length=512,
        heads=heads,
        key_dim=key_dim,
        value_dim=value_dim,
        experts=experts,
        index_dim=index_dim,
        read_topk=read_topk,
        chunk_size=64,
        dtype=dtype,
        warmup=1,
        repeats=3,
        backward=True,
        use_triton_transition=False,
    )
    result = {
        'candidate': 'D2',
        'device': torch.cuda.get_device_name(),
        'precision': 'BF16 inputs with FP32 transition accumulation',
        'shape_correctness': {
            'B': batch,
            'T': length,
            'H': heads,
            'K': key_dim,
            'V': value_dim,
            'E': experts,
            'index_dim': index_dim,
            'read_topk': read_topk,
        },
        'forward': forward,
        'backward': backward,
        'benchmark_triton_forward_reference_backward': triton_benchmark,
        'benchmark_reference': reference_benchmark,
        'peak_triton': triton_peak,
        'triton_transition_forward_gate': True,
        'triton_formal_backward_gate': False,
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
