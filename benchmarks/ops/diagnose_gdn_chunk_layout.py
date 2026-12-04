#!/usr/bin/env python3
"""Minimal H20 reproducer for the GDN chunk backward layout investigation.

The GDN mode exercises the public ``chunk_gated_delta_rule`` entry point with
the StateMoE S smoke shape. The direct TileLang mode exercises the legacy
``chunk_bwd_dqkwg`` backend with the same tensor shapes.
"""

from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F


B, T, H, K, V = 1, 4096, 8, 64, 128
DTYPE = torch.bfloat16


def run_gdn(use_graph: bool) -> dict[str, object]:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    torch.manual_seed(1234)
    q = torch.randn(B, T, H, K, device="cuda", dtype=DTYPE, requires_grad=True)
    k = torch.randn(B, T, H, K, device="cuda", dtype=DTYPE, requires_grad=True)
    v = torch.randn(B, T, H, V, device="cuda", dtype=DTYPE, requires_grad=True)
    g = F.logsigmoid(torch.randn(B, T, H, device="cuda", dtype=torch.float32)).requires_grad_()
    beta = torch.sigmoid(torch.randn(B, T, H, device="cuda", dtype=torch.float32)).requires_grad_()
    cu_seqlens = torch.tensor([0, T], device="cuda", dtype=torch.int32) if use_graph else None

    start = time.perf_counter()
    output, _ = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=K**-0.5,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        use_graph=use_graph,
        max_num_seqs=1 if use_graph else None,
        chunk_size=64,
    )
    torch.cuda.synchronize()
    result: dict[str, object] = {
        "mode": "gdn",
        "use_graph": use_graph,
        "forward_ms": (time.perf_counter() - start) * 1000,
        "output_shape": list(output.shape),
        "output_dtype": str(output.dtype),
        "forward_finite": bool(torch.isfinite(output).all()),
    }
    try:
        output.float().square().mean().backward()
        torch.cuda.synchronize()
        result["backward"] = "passed"
        result["grad_finite"] = all(
            tensor is None or bool(torch.isfinite(tensor).all())
            for tensor in (q.grad, k.grad, v.grad, g.grad, beta.grad)
        )
    except Exception as exc:
        result["backward"] = "failed"
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
    return result


def run_tilelang_direct() -> dict[str, object]:
    from fla.ops.common.backends.tilelang import chunk_bwd_dqkwg_tilelang

    torch.manual_seed(1234)
    chunk_size = 64
    q = torch.randn(B, T, H, K, device="cuda", dtype=DTYPE)
    k = torch.randn(B, T, H, K, device="cuda", dtype=DTYPE)
    v = torch.randn(B, T, H, V, device="cuda", dtype=DTYPE)
    do = torch.randn_like(v)
    g = torch.randn(B, T, H, device="cuda", dtype=torch.float32).mul_(-0.02)
    h = torch.randn(B * (T // chunk_size) * H, K, V, device="cuda", dtype=DTYPE)
    dh = torch.randn_like(h)
    w = torch.randn(B, T, H, K, device="cuda", dtype=DTYPE)
    dv = torch.randn_like(v)

    start = time.perf_counter()
    dq, dk, dw, dg = chunk_bwd_dqkwg_tilelang(
        q=q,
        k=k,
        v=v,
        do=do,
        h=h,
        dh=dh,
        w=w,
        g=g,
        dv=dv,
        scale=K**-0.5,
        chunk_size=chunk_size,
    )
    torch.cuda.synchronize()
    return {
        "mode": "tilelang_direct",
        "elapsed_s": time.perf_counter() - start,
        "dq_shape": list(dq.shape),
        "dk_shape": list(dk.shape),
        "dw_shape": list(dw.shape),
        "dg_shape": list(dg.shape),
        "finite": all(torch.isfinite(tensor).all().item() for tensor in (dq, dk, dw, dg)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("gdn", "tilelang-direct"), default="gdn")
    parser.add_argument("--use-graph", action="store_true")
    args = parser.parse_args()
    if args.mode == "gdn":
        result = run_gdn(args.use_graph)
    else:
        result = run_tilelang_direct()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
