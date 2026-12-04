# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Benchmark the official FLA chunkwise GDN path in BF16.

The benchmark exercises the same gate, beta, Q/K normalization, and chunkwise
backward options used by :class:`fla.layers.GatedDeltaNet` in training. It
reports raw CUDA event samples and machine-readable metadata so results can be
joined to a training manifest.

Examples::

    python -m benchmarks.ops.agent_gdn.benchmark --case both --mode fwdbwd
    python -m benchmarks.ops.agent_gdn.benchmark --check-only --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class BenchmarkCase:
    """One ordinary GDN operator shape."""

    name: str
    batch: int
    seq_len: int
    heads: int
    key_dim: int
    value_dim: int
    chunk_size: int = 64

    @property
    def tokens(self) -> int:
        return self.batch * self.seq_len


DEFAULT_CASES = {
    'gdn64': BenchmarkCase(
        name='gdn64',
        batch=1,
        seq_len=2048,
        heads=8,
        key_dim=64,
        value_dim=128,
    ),
    'gdn128': BenchmarkCase(
        name='gdn128',
        batch=1,
        seq_len=2048,
        heads=4,
        key_dim=128,
        value_dim=256,
    ),
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _git_metadata() -> dict[str, Any]:
    root = _repo_root()
    metadata: dict[str, Any] = {'code_sha': None, 'git_branch': None, 'git_dirty': None}
    commands = {
        'code_sha': ['git', 'rev-parse', 'HEAD'],
        'git_branch': ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
    }
    try:
        for key, command in commands.items():
            result = subprocess.run(command, cwd=root, check=True, capture_output=True, text=True)
            metadata[key] = result.stdout.strip()
        dirty = subprocess.run(
            ['git', 'status', '--porcelain'],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        metadata['git_dirty'] = bool(dirty.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return metadata


def _make_tensor(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator,
    requires_grad: bool,
) -> torch.Tensor:
    tensor = torch.randn(shape, dtype=dtype, device=device, generator=generator)
    return tensor.requires_grad_(requires_grad)


def _make_inputs(case: BenchmarkCase, device: torch.device, seed: int, requires_grad: bool) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    q = _make_tensor(
        (case.batch, case.seq_len, case.heads, case.key_dim),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
        requires_grad=requires_grad,
    )
    k = _make_tensor(
        (case.batch, case.seq_len, case.heads, case.key_dim),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
        requires_grad=requires_grad,
    )
    v = _make_tensor(
        (case.batch, case.seq_len, case.heads, case.value_dim),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
        requires_grad=requires_grad,
    )
    g = _make_tensor(
        (case.batch, case.seq_len, case.heads),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
        requires_grad=requires_grad,
    )
    beta = _make_tensor(
        (case.batch, case.seq_len, case.heads),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
        requires_grad=requires_grad,
    )
    A_log = _make_tensor(
        (case.heads,),
        dtype=torch.float32,
        device=device,
        generator=generator,
        requires_grad=requires_grad,
    )
    A_log = (A_log.sigmoid() * 15.0 + 1.0).log().detach().requires_grad_(requires_grad)
    dt_bias = _make_tensor(
        (case.heads,),
        dtype=torch.float32,
        device=device,
        generator=generator,
        requires_grad=requires_grad,
    )
    grad_output = _make_tensor(
        (case.batch, case.seq_len, case.heads, case.value_dim),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
        requires_grad=False,
    )
    return {
        'q': q,
        'k': k,
        'v': v,
        'g': g,
        'beta': beta,
        'A_log': A_log,
        'dt_bias': dt_bias,
        'grad_output': grad_output,
    }


def _call_operator(
    case: BenchmarkCase,
    inputs: dict[str, torch.Tensor],
    *,
    output_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule(
        q=inputs['q'],
        k=inputs['k'],
        v=inputs['v'],
        g=inputs['g'],
        beta=inputs['beta'],
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        use_gate_in_kernel=True,
        A_log=inputs['A_log'],
        dt_bias=inputs['dt_bias'],
        state_v_first=True,
        chunk_size=case.chunk_size,
    )


def _clear_grads(inputs: dict[str, torch.Tensor]) -> None:
    for name, tensor in inputs.items():
        if name != 'grad_output' and tensor.requires_grad:
            tensor.grad = None


def _run_iteration(case: BenchmarkCase, inputs: dict[str, torch.Tensor], mode: str) -> torch.Tensor:
    if mode == 'fwdbwd':
        _clear_grads(inputs)
        with torch.enable_grad():
            output, _ = _call_operator(case, inputs, output_final_state=False)
            loss = (output.float() * inputs['grad_output'].float()).mean()
            loss.backward()
        return output
    with torch.no_grad():
        output, _ = _call_operator(case, inputs, output_final_state=False)
    return output


def _assert_finite(inputs: dict[str, torch.Tensor], output: torch.Tensor) -> None:
    if not torch.isfinite(output).all():
        raise RuntimeError('ordinary GDN produced a non-finite BF16 output')
    for name, tensor in inputs.items():
        if tensor.requires_grad and (tensor.grad is None or not torch.isfinite(tensor.grad).all()):
            raise RuntimeError(f'ordinary GDN produced a non-finite or missing gradient for {name}')


def _time_iteration(fn, device: torch.device) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    stream = torch.cuda.current_stream(device)
    start.record(stream)
    fn()
    end.record(stream)
    end.synchronize()
    elapsed_ms = start.elapsed_time(end)
    if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
        raise RuntimeError(f'invalid CUDA timing sample: {elapsed_ms}')
    return elapsed_ms


def benchmark_case(case: BenchmarkCase, *, device: torch.device, seed: int, mode: str, warmups: int, repeats: int) -> dict[str, Any]:
    inputs = _make_inputs(case, device, seed, requires_grad=mode == 'fwdbwd')
    for _ in range(warmups):
        _run_iteration(case, inputs, mode)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    samples_ms = [_time_iteration(lambda: _run_iteration(case, inputs, mode), device) for _ in range(repeats)]
    torch.cuda.synchronize(device)
    output = _run_iteration(case, inputs, mode)
    if mode == 'fwdbwd':
        _assert_finite(inputs, output)
    latency_ms = median(samples_ms)
    return {
        'case': asdict(case),
        'mode': mode,
        'dtype': 'bfloat16',
        'seed': seed,
        'latency_ms_p50': latency_ms,
        'latency_ms_samples': samples_ms,
        'tokens_per_second': case.tokens / (latency_ms / 1000.0),
        'peak_memory_gib': torch.cuda.max_memory_allocated(device) / 2**30,
    }


def check_operator(device: torch.device, seed: int, atol: float, rtol: float) -> dict[str, Any]:
    from fla.ops.gated_delta_rule import naive_recurrent_gated_delta_rule

    case = BenchmarkCase(name='check', batch=1, seq_len=128, heads=2, key_dim=64, value_dim=128)
    inputs = _make_inputs(case, device, seed, requires_grad=False)
    with torch.no_grad():
        actual, actual_final = _call_operator(case, inputs, output_final_state=True)
        q = F.normalize(inputs['q'].float(), p=2, dim=-1)
        k = F.normalize(inputs['k'].float(), p=2, dim=-1)
        beta = inputs['beta'].float().sigmoid()
        g = -inputs['A_log'].float().exp().view(1, 1, -1) * F.softplus(
            inputs['g'].float() + inputs['dt_bias'].float().view(1, 1, -1),
        )
        expected, expected_final = naive_recurrent_gated_delta_rule(
            q=q,
            k=k,
            v=inputs['v'].float(),
            beta=beta,
            g=g,
            output_final_state=True,
        )
    actual_final = actual_final.transpose(-1, -2)
    max_abs_output = (actual.float() - expected).abs().max().item()
    max_abs_state = (actual_final.float() - expected_final).abs().max().item()
    torch.testing.assert_close(actual.float(), expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(actual_final.float(), expected_final, atol=atol, rtol=rtol)

    train_inputs = _make_inputs(case, device, seed + 1, requires_grad=True)
    train_output = _run_iteration(case, train_inputs, 'fwdbwd')
    _assert_finite(train_inputs, train_output)
    return {
        'status': 'passed',
        'case': asdict(case),
        'dtype': 'bfloat16',
        'seed': seed,
        'max_abs_output': max_abs_output,
        'max_abs_final_state': max_abs_state,
        'atol': atol,
        'rtol': rtol,
    }


def _build_cases(args: argparse.Namespace) -> list[BenchmarkCase]:
    names = list(DEFAULT_CASES) if args.case == 'both' else [args.case]
    cases = []
    for name in names:
        case = DEFAULT_CASES[name]
        overrides = {}
        for field in ('batch', 'seq_len', 'chunk_size'):
            value = getattr(args, field)
            if value is not None:
                overrides[field] = value
        cases.append(replace(case, **overrides))
    return cases


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Benchmark the official FLA ordinary GDN chunk path in BF16.')
    parser.add_argument('--case', choices=['gdn64', 'gdn128', 'both'], default='gdn64')
    parser.add_argument('--mode', choices=['fwd', 'fwdbwd'], default='fwdbwd')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--warmups', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--batch', type=int)
    parser.add_argument('--seq-len', type=int)
    parser.add_argument('--chunk-size', type=int, choices=[16, 32, 64])
    parser.add_argument('--check', action='store_true', help='run BF16 forward/reference and finite-gradient checks first')
    parser.add_argument('--check-only', action='store_true', help='run checks without timing the benchmark cases')
    parser.add_argument('--check-atol', type=float, default=5e-2)
    parser.add_argument('--check-rtol', type=float, default=5e-2)
    parser.add_argument('--output', type=Path, help='write the JSON report to this path')
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.warmups < 0 or args.repeats <= 0:
        raise ValueError('--warmups must be non-negative and --repeats must be positive')
    if args.batch is not None and args.batch <= 0:
        raise ValueError('--batch must be positive')
    if args.seq_len is not None and args.seq_len <= 0:
        raise ValueError('--seq-len must be positive')
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('the BF16 GDN benchmark requires an available CUDA device')

    report: dict[str, Any] = {
        'status': 'passed',
        'benchmark': 'official_fla_chunk_gated_delta_rule',
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device),
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
        'seed': args.seed,
        'precision': 'bf16 mixed precision operator path',
        **_git_metadata(),
    }
    if args.check or args.check_only:
        report['correctness'] = check_operator(device, args.seed, args.check_atol, args.check_rtol)
    if not args.check_only:
        report['results'] = [
            benchmark_case(
                case,
                device=device,
                seed=args.seed,
                mode=args.mode,
                warmups=args.warmups,
                repeats=args.repeats,
            )
            for case in _build_cases(args)
        ]
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if args.output is None:
        print(rendered, end='')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding='utf-8')
        print(rendered, end='')


if __name__ == '__main__':
    main()
