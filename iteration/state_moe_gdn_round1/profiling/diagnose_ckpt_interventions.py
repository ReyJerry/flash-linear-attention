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
from fla.ops.state_moe.exact_sparse_cand_tc import build_exact_safe_candidates


def paired_delta_ci(
    base_seq_ce: list[float],
    alt_seq_ce: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for (alt - base) over identical validation sequences."""
    n = min(len(base_seq_ce), len(alt_seq_ce))
    if n == 0:
        return {"delta": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "worse_seqs": 0, "total_seqs": 0}
    diffs = np.asarray(alt_seq_ce[:n], dtype=np.float64) - np.asarray(base_seq_ce[:n], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "delta": round(float(diffs.mean()), 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "worse_seqs": int((diffs > 0.0).sum()),
        "total_seqs": n,
    }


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
    pos_nll = [0.0, 0.0, 0.0, 0.0]
    pos_tok = [0, 0, 0, 0]
    per_seq_ce: list[float] = []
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
        per_seq_ce.extend(float(v) for v in per_tok.mean(dim=-1).cpu().tolist())
        for bi in range(4):
            lo = bi * bsize
            hi = min((bi + 1) * bsize, shift_labels.shape[1])
            if hi > lo:
                bucket_nll[bi] += float(per_tok[:, lo:hi].sum().item())
                bucket_tok[bi] += int(per_tok[:, lo:hi].numel())
        # Match unified_train_eval.py log-spaced position buckets
        for pi, (lo, hi) in enumerate(((0, 512), (512, 1024), (1024, 2048), (2048, shift_labels.shape[1]))):
            hi_c = min(hi, shift_labels.shape[1])
            if hi_c > lo:
                pos_nll[pi] += float(per_tok[:, lo:hi_c].sum().item())
                pos_tok[pi] += int(per_tok[:, lo:hi_c].numel())
    val_ce = total_nll / max(1, total_tok)
    buckets = {
        f"b{bi}": round(bucket_nll[bi] / max(1, bucket_tok[bi]), 5)
        for bi in range(4)
    }
    pos_buckets = {
        "pos_1_512": round(pos_nll[0] / max(1, pos_tok[0]), 5),
        "pos_513_1024": round(pos_nll[1] / max(1, pos_tok[1]), 5),
        "pos_1025_2048": round(pos_nll[2] / max(1, pos_tok[2]), 5),
        "pos_2049_4096": round(pos_nll[3] / max(1, pos_tok[3]), 5),
    }
    return {
        "val_ce": round(val_ce, 5),
        "val_ppl": round(math.exp(min(val_ce, 20.0)), 3),
        "scored_tokens": total_tok,
        "position_buckets": buckets,
        "aligned_position_buckets": pos_buckets,
        "per_seq_ce": [round(v, 6) for v in per_seq_ce],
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
    margin_samples: dict[int, list[np.ndarray]] = {m.layer_idx: [] for m in layers}
    prune_stats_acc: dict[int, list[dict[str, float]]] = {m.layer_idx: [] for m in layers}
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
            if num_e >= 3:
                top3 = torch.topk(st, k=3, dim=-1).values
                margin23 = (top3[..., 1] - top3[..., 2]).reshape(-1).cpu().numpy()
                margin_samples[m.layer_idx].append(margin23)
            if "gamma" in d and d["gamma"] is not None:
                scale = m.head_dim**-0.5
                _, _, pstat = build_exact_safe_candidates(
                    st, d["gamma"], read_topk=m.read_topk, scale=scale, dyn_bound=m.dyn_bound, max_cand=6
                )
                prune_stats_acc[m.layer_idx].append(pstat)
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

    summary: dict[str, Any] = {
        "global_edge_recall": {},
        "global_both_recall": {},
        "per_layer_both_k4": {},
        "static_margin_2_3": {},
        "tanh_cal_safe_prune_k6": {},
    }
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
            if margin_samples[idx]:
                arr = np.concatenate(margin_samples[idx])
                p10, p25, p50, p75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
                summary["static_margin_2_3"][f"L{idx}"] = {
                    "p10": round(float(p10), 4),
                    "p25": round(float(p25), 4),
                    "p50": round(float(p50), 4),
                    "p75": round(float(p75), 4),
                    "p90": round(float(p90), 4),
                }
            if prune_stats_acc[idx]:
                ps = prune_stats_acc[idx]
                summary["tanh_cal_safe_prune_k6"][f"L{idx}"] = {
                    "bound_m": round(float(np.mean([x["bound_m"] for x in ps])), 4),
                    "mean_active_experts": round(float(np.mean([x["mean_active_experts"] for x in ps])), 3),
                    "top2_only_fraction": round(float(np.mean([x["top2_only_fraction"] for x in ps])), 4),
                    "exact_safe_fraction_k6": round(float(np.mean([x["exact_safe_fraction"] for x in ps])), 4),
                }
    return summary


def build_model_from_ckpt(
    ckpt: dict[str, Any],
    candidate_override: str | None = None,
    ckpt_path: Path | None = None,
) -> torch.nn.Module:
    cfg = ckpt.get("config", {})
    cand = candidate_override or ckpt.get("candidate") or cfg.get("candidate")
    if cand is None and ckpt_path is not None:
        stem = ckpt_path.stem.lower()
        for prefix, name in (("ds_state_moe", "ds_state_moe"), ("ds_gdn2", "ds_gdn2"), ("ds_kda", "ds_kda"), ("ds_gdn", "ds_gdn"), ("g64_opt", "g64_opt"), ("gdn2", "gdn2"), ("kda", "kda"), ("mom", "mom"), ("g64", "g64"), ("g128", "g128"), ("m1", "m1"), ("m2", "m2"), ("d_", "d"), ("b_", "b"), ("s_", "s")):
            if stem.startswith(prefix):
                cand = name
                break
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
        rerank_mode=str(cfg.get("rerank_mode", "mask")),
        rms_norm_dynamic=bool(cfg.get("rms_norm_dynamic", False)),
        dyn_norm_mode=cfg.get("dyn_norm_mode", None),
        dyn_bound=float(cfg.get("dyn_bound", 2.0)),
        dyn_tau=float(cfg.get("dyn_tau", 0.05)),
        num_shared_heads=int(cfg.get("num_shared_heads", 0)),
        shared_address=bool(cfg.get("shared_address", True)),
        per_head_address=bool(cfg.get("per_head_address", False)),
        per_head_index_proj=bool(cfg.get("per_head_index_proj", False)),
        fuse_abg_proj=bool(cfg.get("fuse_abg_proj", False)),
        opt_gdn_layers=bool(cfg.get("opt_gdn_layers", False)),
        mask_unwritten_reads=bool(cfg.get("mask_unwritten_reads", False)),
        routed_dt_scale=float(cfg.get("routed_dt_scale", 1.0)),
        shared_dt_scale=float(cfg.get("shared_dt_scale", 1.0)),
        route_keys_init=str(cfg.get("route_keys_init", "normal")),
        parallel_gdn_stream=bool(cfg.get("parallel_gdn_stream", False)),
        episodic_dt_scale=float(cfg.get("episodic_dt_scale", 1.0)),
        ep_gate_init=float(cfg.get("ep_gate_init", 0.5)),
        dense_decay_floor=float(cfg.get("dense_decay_floor", 0.0)),
        deterministic_tape=bool(cfg.get("deterministic_tape", False)),
        layer_schedule=str(cfg.get("layer_schedule", "all")),
        read_topk_map=cfg.get("read_topk_map", None),
        adaptive_k_mode=str(cfg.get("adaptive_k_mode", "none")),
        adaptive_k_min=int(cfg.get("adaptive_k_min", 2)),
        adaptive_k_tau=float(cfg.get("adaptive_k_tau", 0.75)),
        adaptive_k_target=cfg.get("adaptive_k_target", None),
        adaptive_k_tau_step=float(cfg.get("adaptive_k_tau_step", 0.01)),
        expert_dt_bias_mode=str(cfg.get("expert_dt_bias_mode", "none")),
        allow_neg_eigval=bool(cfg.get("allow_neg_eigval", False)),
        shared_allow_neg_eigval=cfg.get("shared_allow_neg_eigval", None),
        routed_allow_neg_eigval=cfg.get("routed_allow_neg_eigval", None),
        gdn_layer_allow_neg_eigval=cfg.get("gdn_layer_allow_neg_eigval", None),
        shared_backend=str(cfg.get("shared_backend", "gdn")),
        routed_backend=str(cfg.get("routed_backend", "gdn_ew")),
        out_gate_mode=str(cfg.get("out_gate_mode", "gdn")),
        shared_heads_map=cfg.get("shared_heads_map", None),
        decoupled_write_gate=bool(cfg.get("decoupled_write_gate", False)),
        ew_gate_granularity=str(cfg.get("ew_gate_granularity", "channel")),
        hybrid_swa=bool(cfg.get("hybrid_swa", False)),
        hybrid_swa_parity=str(cfg.get("hybrid_swa_parity", "odd")),
        swa_window_size=int(cfg.get("swa_window_size", 2048)),
        swa_num_heads=cfg.get("swa_num_heads", None),
        swa_num_kv_heads=cfg.get("swa_num_kv_heads", None),
        swa_qk_norm=bool(cfg.get("swa_qk_norm", True)),
        swa_rope_theta=float(cfg.get("swa_rope_theta", 10000.0)),
        hidden_size=int(cfg.get("hidden_size", 1024)),
        num_hidden_layers=int(cfg.get("num_hidden_layers", 24)),
        num_heads=cfg.get("num_heads", None),
        head_dim=cfg.get("head_dim", None),
        expand_v=float(cfg.get("expand_v", 2.0)),
        intermediate_size=cfg.get("intermediate_size", None),
        norm_eps=float(cfg.get("norm_eps", 1e-6)),
        max_position_embeddings=max(4096, int(cfg.get("seq_len", 4096))),
    )
    model.load_state_dict(ckpt.get("model", ckpt.get("model_state_dict")), strict=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--candidate", type=str, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("/mnt/cephfs/akseli/state_moe_cache"))
    parser.add_argument("--full-val-seqs", type=int, default=264)
    parser.add_argument("--ablation-seqs", type=int, default=0, help="0 uses full-val-seqs (264)")
    parser.add_argument("--diag-seqs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--skip-per-layer", action="store_true")
    parser.add_argument("--skip-d-to-b", action="store_true")
    parser.add_argument("--skip-content-shuffle", action="store_true")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    manifest = json.loads((args.cache_dir / "manifest.json").read_text())
    seq_len = int(manifest["seq_len"])
    val_seqs_max = int(manifest["val_seqs"])
    val_tokens = np.memmap(manifest["val"]["path"], dtype=np.uint16, mode="r")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model_from_ckpt(ckpt, candidate_override=args.candidate, ckpt_path=args.ckpt).to(device=device)
    layers = [m for m in model.modules() if isinstance(m, UnifiedStateMoELayer)]

    full_n = min(args.full_val_seqs, val_seqs_max)
    abl_n = full_n if args.ablation_seqs <= 0 else min(args.ablation_seqs, val_seqs_max)
    diag_n = min(args.diag_seqs, val_seqs_max)
    diag_batches = [
        torch.from_numpy(np.asarray(val_tokens[i * seq_len : (i + 1) * seq_len], dtype=np.int64))
        .unsqueeze(0)
        .to(device=device)
        for i in range(diag_n)
    ]

    base_full = eval_val_ce(model, val_tokens, num_seqs=full_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
    base_abl = (
        base_full
        if abl_n == full_n
        else eval_val_ce(model, val_tokens, num_seqs=abl_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
    )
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
        if hasattr(m, "route_keys") and m.route_keys is not None:
            cn = torch.nn.functional.normalize(m.route_keys.detach().float(), dim=-1)
            gram = torch.matmul(cn, cn.transpose(-1, -2))
            e_n = gram.shape[-1]
            off_mask = ~torch.eye(e_n, device=gram.device, dtype=torch.bool)
            off_vals = gram[..., off_mask]
            pos_dot = cn.sum(dim=-1) / (cn.shape[-1] ** 0.5)
            st["centroid_cos_off_mean"] = round(float(off_vals.mean().item()), 4)
            st["centroid_cos_off_max"] = round(float(off_vals.max().item()), 4)
            st["centroid_pos_dot_std"] = round(float(pos_dot.std().item()), 4)
        if getattr(m, "parallel_gdn_stream", False):
            ep_b = m.ep_gate_proj.bias.detach().float()
            st["ep_gate_bias_eff_mean"] = round(float((2.0 * torch.sigmoid(ep_b)).mean().item()), 4)
            st["ep_gate_w_norm"] = round(float(m.ep_gate_proj.weight.detach().float().norm().item()), 4)
            dt_d = torch.nn.functional.softplus(m.dt_bias.detach().float()).mean().item()
            dt_e = torch.nn.functional.softplus(m.episodic_dt_bias.detach().float()).mean().item()
            st["dense_dt_mean"] = round(dt_d, 5)
            st["episodic_dt_mean"] = round(dt_e, 5)
        layer_param_stats.append(st)

    gamma0_global_full = None
    gamma0_per_layer: list[dict[str, Any]] = []
    gamma0_blocks: dict[str, Any] = {}
    gamma0_subsets: dict[str, Any] = {}
    d_to_b_global: dict[str, Any] = {}
    d_to_b_per_layer: list[dict[str, Any]] = []
    content_shuffle: dict[str, Any] = {}
    unwritten_mask_ablation: dict[str, Any] = {}
    ep_gate_zero_ablation: dict[str, Any] = {}
    dual_layers = [m for m in layers if getattr(m, "parallel_gdn_stream", False)]
    if dual_layers:
        for m in dual_layers:
            m._override_ep_gate_zero = True
        ev_ep0 = eval_val_ce(model, val_tokens, num_seqs=full_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
        for m in dual_layers:
            m._override_ep_gate_zero = False
        ep_gate_zero_ablation["global_ep_gate_zero_full"] = {
            "val_ce": ev_ep0["val_ce"],
            "delta_val_ce": round(ev_ep0["val_ce"] - base_full["val_ce"], 5),
            "paired_ci": paired_delta_ci(base_full["per_seq_ce"], ev_ep0["per_seq_ce"]),
            "aligned_position_buckets": ev_ep0["aligned_position_buckets"],
        }
        if not args.skip_per_layer:
            per_ep = []
            for m in dual_layers:
                m._override_ep_gate_zero = True
                ev_l = eval_val_ce(model, val_tokens, num_seqs=abl_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
                m._override_ep_gate_zero = False
                per_ep.append({"layer_idx": m.layer_idx, "delta_val_ce": round(ev_l["val_ce"] - base_abl["val_ce"], 5)})
            ep_gate_zero_ablation["per_layer"] = per_ep
    if layers:
        # 0. Zero-retrain causal history-aware unwritten-expert masking (eliminates sentinel reads)
        for m in layers:
            m._override_mask_unwritten_reads = True
        ev_um = eval_val_ce(model, val_tokens, num_seqs=abl_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
        for m in layers:
            m._override_mask_unwritten_reads = None
        unwritten_mask_ablation["global_mask_unwritten"] = {
            "val_ce": ev_um["val_ce"],
            "delta_val_ce": round(ev_um["val_ce"] - base_abl["val_ce"], 5),
            "paired_ci": paired_delta_ci(base_abl["per_seq_ce"], ev_um["per_seq_ce"]),
            "aligned_position_buckets": ev_um["aligned_position_buckets"],
        }
        l23_layers = [m for m in layers if m.layer_idx == 23]
        if l23_layers:
            for m in l23_layers:
                m._override_mask_unwritten_reads = True
            ev_um23 = eval_val_ce(model, val_tokens, num_seqs=abl_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
            for m in l23_layers:
                m._override_mask_unwritten_reads = None
            unwritten_mask_ablation["L23_mask_unwritten"] = {
                "val_ce": ev_um23["val_ce"],
                "delta_val_ce": round(ev_um23["val_ce"] - base_abl["val_ce"], 5),
                "paired_ci": paired_delta_ci(base_abl["per_seq_ce"], ev_um23["per_seq_ce"]),
                "aligned_position_buckets": ev_um23["aligned_position_buckets"],
            }
    if gamma_orig:
        # 1. Global gamma=0 ablation on FULL validation set
        with torch.no_grad():
            for m in layers:
                if m.layer_idx in gamma_orig:
                    m.gamma.zero_()
        gamma0_global_full = eval_val_ce(model, val_tokens, num_seqs=full_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
        gamma0_global_full["delta_val_ce"] = round(gamma0_global_full["val_ce"] - base_full["val_ce"], 5)
        gamma0_global_full["paired_ci"] = paired_delta_ci(base_full["per_seq_ce"], gamma0_global_full["per_seq_ce"])
        with torch.no_grad():
            for m in layers:
                if m.layer_idx in gamma_orig:
                    m.gamma.copy_(gamma_orig[m.layer_idx])

        # 2. Block-level gamma=0 ablation (early 0..7, mid 8..15, late 16..23)
        for bname, rng in (("early_0_7", range(0, 8)), ("mid_8_15", range(8, 16)), ("late_16_23", range(16, 24))):
            with torch.no_grad():
                for m in layers:
                    if m.layer_idx in rng and m.layer_idx in gamma_orig:
                        m.gamma.zero_()
            ev_b = eval_val_ce(model, val_tokens, num_seqs=abl_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
            gamma0_blocks[bname] = {
                "val_ce": ev_b["val_ce"],
                "delta_val_ce": round(ev_b["val_ce"] - base_abl["val_ce"], 5),
                "paired_ci": paired_delta_ci(base_abl["per_seq_ce"], ev_b["per_seq_ce"]),
                "aligned_position_buckets": ev_b["aligned_position_buckets"],
            }
            with torch.no_grad():
                for m in layers:
                    if m.layer_idx in rng and m.layer_idx in gamma_orig:
                        m.gamma.copy_(gamma_orig[m.layer_idx])

        # 2b. Joint multi-layer subset interventions (grounding heterogeneous GDN+S+B+D schedules)
        active_dyn_ids = sorted(gamma_orig.keys())
        subset_specs = {
            "keep_only_13_17": {i for i in active_dyn_ids if i not in {13, 17}},
            "keep_only_11_13_15_17": {i for i in active_dyn_ids if i not in {11, 13, 15, 17}},
            "keep_only_7_to_17": {i for i in active_dyn_ids if not (7 <= i <= 17)},
            "disable_early_0_6_and_23": {i for i in active_dyn_ids if i < 7 or i == 23},
            "disable_23_only": {i for i in active_dyn_ids if i == 23},
        }
        for sname, zero_set in subset_specs.items():
            if not zero_set or len(zero_set) == len(active_dyn_ids):
                continue
            with torch.no_grad():
                for m in layers:
                    if m.layer_idx in zero_set:
                        m.gamma.zero_()
            ev_s = eval_val_ce(model, val_tokens, num_seqs=abl_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
            gamma0_subsets[sname] = {
                "zeroed_layers": sorted(zero_set),
                "val_ce": ev_s["val_ce"],
                "delta_val_ce": round(ev_s["val_ce"] - base_abl["val_ce"], 5),
                "paired_ci": paired_delta_ci(base_abl["per_seq_ce"], ev_s["per_seq_ce"]),
                "aligned_position_buckets": ev_s["aligned_position_buckets"],
            }
            with torch.no_grad():
                for m in layers:
                    if m.layer_idx in zero_set:
                        m.gamma.copy_(gamma_orig[m.layer_idx])

        # 3. Single-layer gamma=0 ablation
        if not args.skip_per_layer:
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
                    "paired_ci": paired_delta_ci(base_abl["per_seq_ce"], ev_l["per_seq_ce"]),
                })

        # 4. Zero-retrain Exact-to-Boundary (D -> B) causal swap on D layers
        d_layers = [m for m in layers if m.arch_mode == "d"]
        if d_layers and not args.skip_d_to_b:
            for m_interval in (32, 64, 128):
                for m in d_layers:
                    m._override_arch_mode = "b"
                    m._override_refresh_interval = m_interval
                ev_db = eval_val_ce(model, val_tokens, num_seqs=abl_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
                for m in d_layers:
                    m._override_arch_mode = None
                    m._override_refresh_interval = None
                d_to_b_global[f"M{m_interval}"] = {
                    "val_ce": ev_db["val_ce"],
                    "delta_val_ce": round(ev_db["val_ce"] - base_abl["val_ce"], 5),
                    "paired_ci": paired_delta_ci(base_abl["per_seq_ce"], ev_db["per_seq_ce"]),
                    "aligned_position_buckets": ev_db["aligned_position_buckets"],
                }
            if not args.skip_per_layer:
                for m in d_layers:
                    m._override_arch_mode = "b"
                    m._override_refresh_interval = 64
                    ev_dl = eval_val_ce(model, val_tokens, num_seqs=abl_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
                    m._override_arch_mode = None
                    m._override_refresh_interval = None
                    d_to_b_per_layer.append({
                        "layer_idx": m.layer_idx,
                        "val_ce": ev_dl["val_ce"],
                        "delta_val_ce": round(ev_dl["val_ce"] - base_abl["val_ce"], 5),
                        "paired_ci": paired_delta_ci(base_abl["per_seq_ce"], ev_dl["per_seq_ce"]),
                    })

        # 5. State-content permutation interventions (preserving exact dynamic magnitude distribution)
        dyn_layers = [m for m in layers if m.arch_mode in ("b", "d")]
        if dyn_layers and not args.skip_content_shuffle:
            for shuf_mode in ("shuffle_expert", "shuffle_time"):
                for m in dyn_layers:
                    m._dynamic_intervention = shuf_mode
                ev_sh = eval_val_ce(model, val_tokens, num_seqs=abl_n, seq_len=seq_len, batch_size=args.batch_size, device=device)
                for m in dyn_layers:
                    m._dynamic_intervention = None
                content_shuffle[shuf_mode] = {
                    "val_ce": ev_sh["val_ce"],
                    "delta_val_ce": round(ev_sh["val_ce"] - base_abl["val_ce"], 5),
                    "paired_ci": paired_delta_ci(base_abl["per_seq_ce"], ev_sh["per_seq_ce"]),
                    "aligned_position_buckets": ev_sh["aligned_position_buckets"],
                }

    def _strip_per_seq(d: dict[str, Any] | None) -> dict[str, Any] | None:
        if d is None:
            return None
        return {k: v for k, v in d.items() if k != "per_seq_ce"}

    report = {
        "ckpt": str(args.ckpt),
        "next_step": ckpt.get("next_step"),
        "effective_tokens": ckpt.get("effective_tokens"),
        "config": ckpt.get("config"),
        "source_sha256": ckpt.get("source_sha256"),
        "ablation_seqs": abl_n,
        "base_full": base_full,
        "base_ablation_subset": _strip_per_seq(base_abl),
        "gamma0_global_full": _strip_per_seq(gamma0_global_full),
        "gamma0_blocks": gamma0_blocks,
        "gamma0_subsets": gamma0_subsets,
        "gamma0_per_layer": gamma0_per_layer,
        "d_to_b_global": d_to_b_global,
        "d_to_b_per_layer": d_to_b_per_layer,
        "content_shuffle": content_shuffle,
        "unwritten_mask_ablation": unwritten_mask_ablation,
        "ep_gate_zero_ablation": ep_gate_zero_ablation,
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
    if d_to_b_global:
        print(f"  d_to_b_global={ {k: v['delta_val_ce'] for k, v in d_to_b_global.items()} }")
    if content_shuffle:
        print(f"  content_shuffle={ {k: v['delta_val_ce'] for k, v in content_shuffle.items()} }")
    if recall:
        print(f"  static_rerank_edge_recall={recall.get('global_edge_recall')}")
        print(f"  static_rerank_both_recall={recall.get('global_both_recall')}")


if __name__ == "__main__":
    main()
