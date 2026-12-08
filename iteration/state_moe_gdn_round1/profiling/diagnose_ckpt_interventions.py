#!/usr/bin/env python3
"""Causal checkpoint intervention & per-layer mechanistic audit for State MoE."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from fla.layers.state_moe_unified import (
    UnifiedStateMoELayer,
    build_unified_model,
    collect_route_diagnostics,
)


@torch.no_grad()
def eval_val_ce(
    model: torch.nn.Module,
    val_tokens: np.memmap,
    *,
    num_seqs: int,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_nll = 0.0
    total_tok = 0
    bucket_nll = [0.0, 0.0, 0.0, 0.0]
    bucket_tok = [0, 0, 0, 0]
    bsize = seq_len // 4
    for s0 in range(0, num_seqs, batch_size):
        s1 = min(num_seqs, s0 + batch_size)
        rows = [
            np.asarray(val_tokens[i * seq_len : (i + 1) * seq_len], dtype=np.int64)
            for i in range(s0, s1)
        ]
        x = torch.from_numpy(np.stack(rows, axis=0)).to(device=device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, use_cache=False)
            logits = out.logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = x[:, 1:]
        per_tok = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            reduction="none",
        ).view(shift_labels.shape)
        total_nll += float(per_tok.sum().item())
        total_tok += int(shift_labels.numel())
        for bi in range(4):
            lo = bi * bsize
            hi = min((bi + 1) * bsize, shift_labels.shape[1])
            if hi > lo:
                bucket_nll[bi] += float(per_tok[:, lo:hi].sum().item())
                bucket_tok[bi] += int(per_tok[:, lo:hi].numel())
    val_ce = total_nll / max(1, total_tok)
    buckets = {
        f"b{bi}": round(bucket_nll[bi] / max(1, bucket_tok[bi]), 5)
        for bi in range(4)
    }
    return {
        "val_ce": round(val_ce, 5),
        "val_ppl": round(math.exp(min(val_ce, 20.0)), 3),
        "scored_tokens": total_tok,
        "position_buckets": buckets,
    }


@torch.no_grad()
def measure_static_rerank_recall(
    model: torch.nn.Module,
    diag_batches: list[torch.Tensor],
) -> dict[str, Any]:
    """Measure how often dynamic Top-2 lies inside static Top-K (K=2,4,6,8)."""
    layers = [m for m in model.modules() if isinstance(m, UnifiedStateMoELayer)]
    if not layers:
        return {}
    ks = (2, 4, 6, 8)
    per_layer_hits = {m.layer_idx: {k: 0 for k in ks} for m in layers}
    per_layer_both = {m.layer_idx: {k: 0 for k in ks} for m in layers}
    per_layer_tot = {m.layer_idx: 0 for m in layers}
    for m in layers:
        m._capture_diagnostics = True
    model.eval()
    for batch in diag_batches:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model(input_ids=batch, use_cache=False)
        for m in layers:
            d = m.last_diagnostics or {}
            if "static_scores" not in d or "read_idx" not in d:
                continue
            st = d["static_scores"].float()  # [B, T, E]
            ri = d["read_idx"].long()  # [B, T, 2]
            num_e = st.shape[-1]
            per_layer_tot[m.layer_idx] += int(ri.shape[0] * ri.shape[1])
            for k in ks:
                k_eff = min(k, num_e)
                top_s = torch.topk(st, k=k_eff, dim=-1).indices  # [B, T, k]
                in0 = (top_s == ri[..., 0:1]).any(dim=-1)
                in1 = (top_s == ri[..., 1:2]).any(dim=-1)
                per_layer_hits[m.layer_idx][k] += int(in0.sum().item() + in1.sum().item())
                per_layer_both[m.layer_idx][k] += int((in0 & in1).sum().item())
    for m in layers:
        m._capture_diagnostics = False
        m.last_diagnostics = None

    summary: dict[str, Any] = {"global_edge_recall": {}, "global_both_recall": {}, "per_layer_both_k4": {}}
    tot_all = sum(per_layer_tot.values())
    if tot_all > 0:
        for k in ks:
            h_all = sum(per_layer_hits[idx][k] for idx in per_layer_hits)
            b_all = sum(per_layer_both[idx][k] for idx in per_layer_both)
            summary["global_edge_recall"][f"k{k}"] = round(h_all / (2.0 * tot_all), 5)
            summary["global_both_recall"][f"k{k}"] = round(b_all / float(tot_all), 5)
        for idx in sorted(per_layer_tot):
            if per_layer_tot[idx] > 0:
                summary["per_layer_both_k4"][f"L{idx}"] = round(
                    per_layer_both[idx][4] / float(per_layer_tot[idx]), 4
                )
    return summary


def build_model_from_ckpt(ckpt: dict[str, Any], candidate_override: str | None = None) -> torch.nn.Module:
    cfg = ckpt.get("config", {})
    cand = candidate_override or ckpt.get("candidate") or cfg.get("candidate")
    if cand is None:
        raise ValueError("Checkpoint missing config.candidate; pass --candidate")
    model = build_unified_model(
        cand,
        num_experts=int(cfg.get("num_experts", 16)),
        read_topk=int(cfg.get("read_topk", 2)),
        index_dim=int(cfg.get("index_dim", 4)),
        chunk_size=int(cfg.get("chunk_size", 64)),
        refresh_interval=int(cfg.get("refresh_interval", 64)),
        write_gate_mode=str(cfg.get("write_gate_mode", "softmax_top1")),
        write_gate_scale=float(cfg.get("write_gate_scale", 1.0)),
        router_bias_enabled=bool(cfg.get("router_bias_enabled", True)),
        router_bias_mode=str(cfg.get("router_bias_mode", "ema_legacy")),
        router_bias_step=float(cfg.get("router_bias_step", 0.05)),
        router_bias_momentum=float(cfg.get("router_bias_momentum", 0.9)),
        router_bias_max=float(cfg.get("router_bias_max", 2.0)),
        router_logit_scale=cfg.get("router_logit_scale", None),
        b_scalar_gamma=bool(cfg.get("b_scalar_gamma", False)),
        init_gamma=cfg.get("init_gamma", None),
        rerank_topk=cfg.get("rerank_topk", None),
        rms_norm_dynamic=bool(cfg.get("rms_norm_dynamic", False)),
        num_shared_heads=int(cfg.get("num_shared_heads", 0)),
        shared_address=bool(cfg.get("shared_address", True)),
        deterministic_tape=bool(cfg.get("deterministic_tape", False)),
        layer_schedule=str(cfg.get("layer_schedule", "all")),
    )
    model.load_state_dict(ckpt.get("model", ckpt.get("model_state_dict")), strict=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--candidate", type=str, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("/mnt/cephfs/akseli/state_moe_cache"))
    parser.add_argument("--full-val-seqs", type=int, default=264)
    parser.add_argument("--ablation-seqs", type=int, default=48)
    parser.add_argument("--diag-seqs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    manifest = json.loads((args.cache_dir / "manifest.json").read_text())
    seq_len = int(manifest["seq_len"])
    val_seqs_max = int(manifest["val_seqs"])
    val_tokens = np.memmap(manifest["val"]["path"], dtype=np.uint16, mode="r")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model_from_ckpt(ckpt, candidate_override=args.candidate).to(device=device)
    layers = [m for m in model.modules() if isinstance(m, UnifiedStateMoELayer)]

    full_n = min(args.full_val_seqs, val_seqs_max)
    abl_n = min(args.ablation_seqs, val_seqs_max)
    diag_n = min(args.diag_seqs, val_seqs_max)
    diag_batches = [
        torch.from_numpy(np.asarray(val_tokens[i * seq_len : (i + 1) * seq_len], dtype=np.int64))
        .unsqueeze(0)
        .to(device=device)
        for i in range(diag_n)
    ]

    base_full = eval_val_ce(model, val_tokens, num_seqs=full_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
    base_abl = eval_val_ce(model, val_tokens, num_seqs=abl_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
    diag = collect_route_diagnostics(model, diag_batches) if layers else {"enabled": False}
    recall = measure_static_rerank_recall(model, diag_batches)

    # Save original gammas and inspect learned gamma / router_bias distributions
    gamma_orig: dict[int, torch.Tensor] = {}
    layer_param_stats: list[dict[str, Any]] = []
    for m in layers:
        st: dict[str, Any] = {
            "layer_idx": m.layer_idx,
            "bias_min": round(float(m.router_bias.min().item()), 4),
            "bias_max": round(float(m.router_bias.max().item()), 4),
            "bias_std": round(float(m.router_bias.std().item()), 4),
        }
        if hasattr(m, "gamma") and m.gamma is not None:
            gamma_orig[m.layer_idx] = m.gamma.detach().clone()
            st["gamma_mean"] = round(float(m.gamma.mean().item()), 5)
            st["gamma_abs_mean"] = round(float(m.gamma.abs().mean().item()), 5)
            st["gamma_max"] = round(float(m.gamma.max().item()), 5)
            st["gamma_min"] = round(float(m.gamma.min().item()), 5)
        layer_param_stats.append(st)

    gamma0_global_full = None
    gamma0_per_layer: list[dict[str, Any]] = []
    gamma0_blocks: dict[str, Any] = {}
    if gamma_orig:
        # 1. Global gamma=0 ablation on FULL validation set
        with torch.no_grad():
            for m in layers:
                if m.layer_idx in gamma_orig:
                    m.gamma.zero_()
        gamma0_global_full = eval_val_ce(model, val_tokens, num_seqs=full_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
        gamma0_global_full["delta_val_ce"] = round(gamma0_global_full["val_ce"] - base_full["val_ce"], 5)
        with torch.no_grad():
            for m in layers:
                if m.layer_idx in gamma_orig:
                    m.gamma.copy_(gamma_orig[m.layer_idx])

        # 2. Block-level gamma=0 ablation (early 0..7, mid 8..15, late 16..23) on ablation set
        for bname, rng in (("early_0_7", range(0, 8)), ("mid_8_15", range(8, 16)), ("late_16_23", range(16, 24))):
            with torch.no_grad():
                for m in layers:
                    if m.layer_idx in rng and m.layer_idx in gamma_orig:
                        m.gamma.zero_()
            ev_b = eval_val_ce(model, val_tokens, num_seqs=abl_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
            gamma0_blocks[bname] = {
                "val_ce": ev_b["val_ce"],
                "delta_val_ce": round(ev_b["val_ce"] - base_abl["val_ce"], 5),
            }
            with torch.no_grad():
                for m in layers:
                    if m.layer_idx in rng and m.layer_idx in gamma_orig:
                        m.gamma.copy_(gamma_orig[m.layer_idx])

        # 3. Single-layer gamma=0 ablation across all 24 layers on ablation set
        for m in layers:
            if m.layer_idx not in gamma_orig:
                continue
            with torch.no_grad():
                m.gamma.zero_()
            ev_l = eval_val_ce(model, val_tokens, num_seqs=abl_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
            with torch.no_grad():
                m.gamma.copy_(gamma_orig[m.layer_idx])
            gamma0_per_layer.append({
                "layer_idx": m.layer_idx,
                "val_ce": ev_l["val_ce"],
                "delta_val_ce": round(ev_l["val_ce"] - base_abl["val_ce"], 5),
            })

    report = {
        "ckpt": str(args.ckpt),
        "next_step": ckpt.get("next_step"),
        "effective_tokens": ckpt.get("effective_tokens"),
        "config": ckpt.get("config"),
        "source_sha256": ckpt.get("source_sha256"),
        "base_full": base_full,
        "base_ablation_subset": base_abl,
        "gamma0_global_full": gamma0_global_full,
        "gamma0_blocks": gamma0_blocks,
        "gamma0_per_layer": gamma0_per_layer,
        "static_rerank_recall": recall,
        "layer_param_stats": layer_param_stats,
        "route_diagnostics": diag,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2))
    print(f"=== INTERVENTION AUDIT: {args.ckpt.name} ===")
    print(f"  base_full val_ce={base_full['val_ce']:.5f} ppl={base_full['val_ppl']:.3f} buckets={base_full['position_buckets']}")
    if gamma0_global_full is not None:
        print(f"  gamma0_global_full val_ce={gamma0_global_full['val_ce']:.5f} delta={gamma0_global_full['delta_val_ce']:+.5f}")
        print(f"  gamma0_blocks={gamma0_blocks}")
        top_pos = sorted(gamma0_per_layer, key=lambda r: r["delta_val_ce"], reverse=True)[:8]
        print(f"  top_gamma_layers={[(r['layer_idx'], r['delta_val_ce']) for r in top_pos]}")
    if recall:
        print(f"  static_rerank_edge_recall={recall.get('global_edge_recall')}")
        print(f"  static_rerank_both_recall={recall.get('global_both_recall')}")


if __name__ == "__main__":
    main()
