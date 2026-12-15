#!/usr/bin/env python3
"""Round 3 Three-Family Layer & Full-Model Microbenchmark (Training Fwd/Bwd + O(1) Decode).

Benchmarks exact H20 hardware efficiency for:
  - Dense baselines: Official GDN, G64-Opt, KDA, GDN2
  - Family A: DS-StateMoE-GDN (Head ratios 0+8, 2+6, 4+4, 6+2)
  - Family B: DS-StateMoE-KDA (Head ratios 0+8, 2+6, 4+4, 6+2)
  - Family C: DS-StateMoE-GDN2 (Head ratios 0+8, 2+6, 4+4, 6+2)
  - 2x2 Shared x Routed decompositions
  - Sub-kernel breakdown for KDA / GDN2 routed kernels
  - O(1) Recurrent decode latency & State Cache bytes (B=1 and B=8)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch
import torch.nn as nn

from fla.layers.ds_state_moe import DSStateMoELayer
from fla.layers.gated_deltanet import GatedDeltaNet
from fla.layers.gdn2 import GatedDeltaNet2
from fla.layers.kda import KimiDeltaAttention
from fla.layers.state_moe_unified import G64OptimizedLayer, build_unified_model
from fla.models.cache_utils import Cache


def _cuda_time_ms(fn, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / float(iters)


def bench_layer_train(name: str, layer: nn.Module, *, batch: int, seq_len: int, hidden: int, warmup: int, iters: int) -> dict:
    layer = layer.cuda().train()
    x = torch.randn(batch, seq_len, hidden, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)

    def fwd_only():
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            layer(x)

    def fwd_bwd():
        x_in = x.detach().requires_grad_(True)
        layer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y, _, _ = layer(x_in)
        y.backward(dy)

    torch.cuda.reset_peak_memory_stats()
    fwd_ms = _cuda_time_ms(fwd_only, warmup=warmup, iters=iters)
    torch.cuda.reset_peak_memory_stats()
    fb_ms = _cuda_time_ms(fwd_bwd, warmup=warmup, iters=iters)
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    bwd_ms = max(0.0, fb_ms - fwd_ms)
    params = sum(p.numel() for p in layer.parameters())
    rec = {
        "name": name,
        "params_M": round(params / 1e6, 3),
        "fwd_ms": round(fwd_ms, 3),
        "bwd_ms": round(bwd_ms, 3),
        "fwd_bwd_ms": round(fb_ms, 3),
        "peak_mem_MiB": round(peak_mb, 1),
    }
    print(f"[train] {name:32s} params={rec['params_M']:5.2f}M  fwd={fwd_ms:6.2f}ms  bwd={bwd_ms:6.2f}ms  tot={fb_ms:6.2f}ms  peak={peak_mb:6.0f}MiB", flush=True)
    return rec


def bench_layer_decode(name: str, layer: nn.Module, *, batch: int, hidden: int, prefill_len: int = 128, decode_steps: int = 32) -> dict:
    layer = layer.cuda().eval()
    x_pre = torch.randn(batch, prefill_len, hidden, device="cuda", dtype=torch.bfloat16)
    x_tok = torch.randn(batch, 1, hidden, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        cache = Cache()
        layer(x_pre, past_key_values=cache, use_cache=True)
        # Warmup 4 decode steps
        for _ in range(4):
            layer(x_tok, past_key_values=cache, use_cache=True)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(decode_steps):
            layer(x_tok, past_key_values=cache, use_cache=True)
        end.record()
        torch.cuda.synchronize()
        step_ms = start.elapsed_time(end) / float(decode_steps)

    # Measure exact recurrent state cache bytes for layer 0
    state_bytes = 0
    st = cache[0] if len(cache) > 0 else {}
    rs = st.get("recurrent_state") if isinstance(st, dict) else None
    if isinstance(rs, torch.Tensor):
        state_bytes = rs.numel() * rs.element_size()
    elif rs is not None:
        for attr in ("shared_state", "routed_state", "index_state", "written_mask"):
            t = getattr(rs, attr, None)
            if isinstance(t, torch.Tensor):
                state_bytes += t.numel() * t.element_size()

    rec = {
        "name": name,
        "batch": batch,
        "decode_ms_per_step": round(step_ms, 4),
        "state_cache_KiB_per_layer": round(state_bytes / 1024.0, 1),
    }
    print(f"[decode B={batch:2d}] {name:28s} step={step_ms:7.4f}ms  state={rec['state_cache_KiB_per_layer']:7.1f}KiB", flush=True)
    return rec


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--num-experts", type=int, default=16)
    p.add_argument("--read-topk", type=int, default=6)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--output-json", type=str, required=True)
    args = p.parse_args()

    D, H, K = args.hidden, args.heads, args.head_dim
    ds_common = dict(
        hidden_size=D,
        head_dim=K,
        num_heads=H,
        expand_v=1.0,
        num_experts=args.num_experts,
        read_topk=args.read_topk,
        index_dim=4,
        chunk_size=64,
        refresh_interval=64,
        adaptive_k_mode="entmax15",
        adaptive_k_tau=0.75,
        allow_neg_eigval=True,
        layer_idx=0,
    )

    configs: list[tuple[str, nn.Module]] = [
        ("dense_gdn_official", GatedDeltaNet(hidden_size=D, expand_v=1.0, head_dim=K, num_heads=H, allow_neg_eigval=True, layer_idx=0)),
        ("dense_g64_opt", G64OptimizedLayer(hidden_size=D, expand_v=1.0, head_dim=K, num_heads=H, allow_neg_eigval=True, layer_idx=0)),
        ("dense_kda_official", KimiDeltaAttention(hidden_size=D, expand_v=1.0, head_dim=K, num_heads=H, allow_neg_eigval=True, layer_idx=0)),
        ("dense_gdn2_official", GatedDeltaNet2(hidden_size=D, expand_v=1.0, head_dim=K, num_heads=H, allow_neg_eigval=True, layer_idx=0)),
        # Family A: DS-GDN across head ratios
        ("ds_gdn_h0_r8", DSStateMoELayer(shared_backend="gdn", routed_backend="gdn_ew", num_shared_heads=0, out_gate_mode="gdn", **ds_common)),
        ("ds_gdn_h2_r6", DSStateMoELayer(shared_backend="gdn", routed_backend="gdn_ew", num_shared_heads=2, out_gate_mode="gdn", **ds_common)),
        ("ds_gdn_h4_r4", DSStateMoELayer(shared_backend="gdn", routed_backend="gdn_ew", num_shared_heads=4, out_gate_mode="gdn", **ds_common)),
        ("ds_gdn_h6_r2", DSStateMoELayer(shared_backend="gdn", routed_backend="gdn_ew", num_shared_heads=6, out_gate_mode="gdn", **ds_common)),
        # Family B: DS-KDA across head ratios
        ("ds_kda_h0_r8", DSStateMoELayer(shared_backend="kda", routed_backend="kda_ew", num_shared_heads=0, out_gate_mode="lowrank_sigmoid", **ds_common)),
        ("ds_kda_h2_r6", DSStateMoELayer(shared_backend="kda", routed_backend="kda_ew", num_shared_heads=2, out_gate_mode="lowrank_sigmoid", **ds_common)),
        ("ds_kda_h4_r4", DSStateMoELayer(shared_backend="kda", routed_backend="kda_ew", num_shared_heads=4, out_gate_mode="lowrank_sigmoid", **ds_common)),
        ("ds_kda_h6_r2", DSStateMoELayer(shared_backend="kda", routed_backend="kda_ew", num_shared_heads=6, out_gate_mode="lowrank_sigmoid", **ds_common)),
        # Family C: DS-GDN2 across head ratios
        ("ds_gdn2_h0_r8", DSStateMoELayer(shared_backend="gdn2", routed_backend="gdn2", num_shared_heads=0, out_gate_mode="lowrank_sigmoid", **ds_common)),
        ("ds_gdn2_h2_r6", DSStateMoELayer(shared_backend="gdn2", routed_backend="gdn2", num_shared_heads=2, out_gate_mode="lowrank_sigmoid", **ds_common)),
        ("ds_gdn2_h4_r4", DSStateMoELayer(shared_backend="gdn2", routed_backend="gdn2", num_shared_heads=4, out_gate_mode="lowrank_sigmoid", **ds_common)),
        ("ds_gdn2_h6_r2", DSStateMoELayer(shared_backend="gdn2", routed_backend="gdn2", num_shared_heads=6, out_gate_mode="lowrank_sigmoid", **ds_common)),
    ]

    train_res = []
    decode_res = []
    for name, mod in configs:
        train_res.append(bench_layer_train(name, mod, batch=args.batch, seq_len=args.seq_len, hidden=D, warmup=args.warmup, iters=args.iters))
        if name in ("dense_gdn_official", "dense_g64_opt", "dense_kda_official", "dense_gdn2_official", "ds_gdn_h4_r4", "ds_kda_h4_r4", "ds_gdn2_h4_r4", "ds_kda_h6_r2", "ds_gdn2_h6_r2"):
            for db in (1, 8):
                decode_res.append(bench_layer_decode(name, mod, batch=db, hidden=D))
        del mod
        torch.cuda.empty_cache()

    out = {
        "device": torch.cuda.get_device_name(0),
        "config": vars(args),
        "layer_train": train_res,
        "layer_decode": decode_res,
    }
    out_p = pathlib.Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
