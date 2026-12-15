#!/usr/bin/env python3
"""Unified 8xH20 DDP benchmark, diagnostic probe, and 250M aligned training/eval harness.

Every candidate (g64, g128, m1, m2, s, b, d, and explicitly versioned variants)
runs inside the exact same 24-layer ~374M GatedDeltaNetForCausalLM backbone,
token stream, optimizer, cosine LR horizon, validation set (1,081,080 scored
tokens), and steady-state timing contract.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW

from fla.layers.state_moe_unified import (
    build_unified_model,
    collect_route_diagnostics,
    compute_centroid_sep_loss,
    step_router_bias,
)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * fraction
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    w = pos - lo
    return ordered[lo] * (1.0 - w) + ordered[hi] * w


def git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def collect_source_sha256() -> dict[str, str]:
    """Hash live imported State MoE production source files for airtight provenance."""
    import fla.layers.state_moe_unified as unified_mod

    repo_root = Path(unified_mod.__file__).resolve().parents[2]
    targets = [
        repo_root / "fla" / "layers" / "gated_deltanet.py",
        repo_root / "fla" / "models" / "gated_deltanet" / "modeling_gated_deltanet.py",
        repo_root / "fla" / "layers" / "state_moe_unified.py",
        repo_root / "fla" / "layers" / "ds_state_moe.py",
        Path(__file__).resolve(),
        *sorted((repo_root / "fla" / "ops" / "state_moe").glob("*.py")),
    ]
    out: dict[str, str] = {}
    for p in targets:
        if p.is_file():
            try:
                rel = str(p.relative_to(repo_root))
            except ValueError:
                rel = p.name
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    return out


def _sha256_file_if_missing(entry: dict[str, Any]) -> str:
    if entry.get("sha256"):
        return str(entry["sha256"])
    p = Path(entry["path"])
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_resume_compatibility(ckpt_cfg: dict[str, Any], cur_cfg: dict[str, Any]) -> list[str]:
    keys = (
        "seq_len",
        "tokens_per_step",
        "layer_schedule",
        "num_experts",
        "read_topk",
        "index_dim",
        "write_gate_mode",
        "router_bias_mode",
        "router_bias_max",
        "rms_norm_dynamic",
        "num_shared_heads",
        "parallel_gdn_stream",
        "dense_decay_floor",
        "hybrid_swa",
        "hybrid_swa_parity",
        "swa_window_size",
        "intermediate_size",
        "norm_eps",
        "adaptive_k_mode",
        "expert_dt_bias_mode",
        "allow_neg_eigval",
        "shared_allow_neg_eigval",
        "routed_allow_neg_eigval",
        "gdn_layer_allow_neg_eigval",
        "shared_backend",
        "routed_backend",
        "out_gate_mode",
        "shared_heads_map",
        "routed_dt_scale",
        "shared_dt_scale",
        "decoupled_write_gate",
        "ew_gate_granularity",
        "read_topk_map",
    )
    mismatches = []
    for k in keys:
        if k in ckpt_cfg and k in cur_cfg and ckpt_cfg[k] != cur_cfg[k]:
            mismatches.append(f"{k}: ckpt={ckpt_cfg[k]!r} vs run={cur_cfg[k]!r}")
    return mismatches


def save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: AdamW,
    next_step: int,
    effective_tokens: int,
    config: dict[str, Any],
    source_sha256: dict[str, str],
    eval_history: list[dict[str, Any]],
    train_losses: list[float],
) -> None:
    raw_model = model.module if hasattr(model, "module") else model
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "next_step": int(next_step),
        "effective_tokens": int(effective_tokens),
        "config": config,
        "source_sha256": source_sha256,
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "eval_history": eval_history,
        "train_losses": train_losses,
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all(),
    }
    torch.save(payload, tmp)
    tmp.replace(path)


def init_distributed() -> tuple[int, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    torch.cuda.set_device(local_rank)
    if distributed:
        dist.init_process_group(backend="nccl")
    return rank, world_size, local_rank, distributed


def lr_for_step(step: int, *, base_lr: float, warmup_steps: int, horizon_steps: int, min_lr_ratio: float = 0.1) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, horizon_steps - warmup_steps))))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def build_optimizer(
    model: torch.nn.Module, *, lr: float, weight_decay: float, gamma_lr_mult: float = 1.0
) -> AdamW:
    decay_params, no_decay_params, gamma_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if gamma_lr_mult != 1.0 and name.endswith(".gamma"):
            gamma_params.append(p)
        elif p.ndim < 2 or getattr(p, "_no_weight_decay", False) or "norm" in name or name.endswith(".bias"):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups: list[dict[str, Any]] = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if gamma_params:
        groups.append({"params": gamma_params, "weight_decay": 0.0, "lr_mult": float(gamma_lr_mult)})
    return AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=True)


@torch.no_grad()
def evaluate_heldout(
    model: torch.nn.Module,
    val_tokens: np.memmap,
    *,
    val_seqs: int,
    seq_len: int,
    rank: int,
    world_size: int,
    distributed: bool,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate exact FP32 held-out CE, PPL, 4 position buckets, and per-sequence CE sums."""
    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()

    local_indices = list(range(rank, val_seqs, world_size))
    seq_ce = torch.zeros(val_seqs, device=device, dtype=torch.float64)
    bucket_nll = torch.zeros(4, device=device, dtype=torch.float64)
    bucket_cnt = torch.zeros(4, device=device, dtype=torch.float64)
    extra_bucket_nll = torch.zeros(2, device=device, dtype=torch.float64)
    extra_bucket_cnt = torch.zeros(2, device=device, dtype=torch.float64)
    total_nll = torch.zeros((), device=device, dtype=torch.float64)
    total_cnt = torch.zeros((), device=device, dtype=torch.float64)

    for idx in local_indices:
        start = idx * seq_len
        arr = np.asarray(val_tokens[start : start + seq_len], dtype=np.int64)
        inp = torch.from_numpy(arr).unsqueeze(0).to(device=device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = raw_model(input_ids=inp, use_cache=False)
        logits = out.logits[:, :-1, :].float()  # [1, T-1, V]
        targets = inp[:, 1:]                    # [1, T-1]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").double()
        seq_ce[idx] = nll.mean()
        total_nll += nll.sum()
        total_cnt += nll.numel()
        # Exact 4 position buckets over target positions 0..4094 (1..4095)
        bucket_nll[0] += nll[:512].sum(); bucket_cnt[0] += min(512, nll.numel())
        bucket_nll[1] += nll[512:1024].sum(); bucket_cnt[1] += max(0, min(1024, nll.numel()) - 512)
        bucket_nll[2] += nll[1024:2048].sum(); bucket_cnt[2] += max(0, min(2048, nll.numel()) - 1024)
        bucket_nll[3] += nll[2048:4096].sum(); bucket_cnt[3] += max(0, min(4096, nll.numel()) - 2048)
        if nll.numel() > 4096:
            extra_bucket_nll[0] += nll[4096:8192].sum()
            extra_bucket_cnt[0] += max(0, min(8192, nll.numel()) - 4096)
            extra_bucket_nll[1] += nll[8192:].sum()
            extra_bucket_cnt[1] += max(0, nll.numel() - 8192)

    if distributed:
        dist.all_reduce(seq_ce, op=dist.ReduceOp.SUM)
        dist.all_reduce(bucket_nll, op=dist.ReduceOp.SUM)
        dist.all_reduce(bucket_cnt, op=dist.ReduceOp.SUM)
        dist.all_reduce(extra_bucket_nll, op=dist.ReduceOp.SUM)
        dist.all_reduce(extra_bucket_cnt, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_nll, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_cnt, op=dist.ReduceOp.SUM)

    if was_training:
        raw_model.train()

    mean_ce = float((total_nll / total_cnt.clamp_min(1.0)).item())
    buckets = {
        "pos_1_512": round(float((bucket_nll[0] / bucket_cnt[0].clamp_min(1.0)).item()), 6),
        "pos_513_1024": round(float((bucket_nll[1] / bucket_cnt[1].clamp_min(1.0)).item()), 6),
        "pos_1025_2048": round(float((bucket_nll[2] / bucket_cnt[2].clamp_min(1.0)).item()), 6),
        "pos_2049_4096": round(float((bucket_nll[3] / bucket_cnt[3].clamp_min(1.0)).item()), 6),
    }
    if float(extra_bucket_cnt[0].item()) > 0.0:
        buckets["pos_4097_8192"] = round(float((extra_bucket_nll[0] / extra_bucket_cnt[0].clamp_min(1.0)).item()), 6)
    if float(extra_bucket_cnt[1].item()) > 0.0:
        buckets["pos_8193_plus"] = round(float((extra_bucket_nll[1] / extra_bucket_cnt[1].clamp_min(1.0)).item()), 6)
    return {
        "val_ce": round(mean_ce, 6),
        "val_ppl": round(math.exp(min(mean_ce, 20.0)), 4),
        "scored_tokens": int(total_cnt.item()),
        "val_seqs": val_seqs,
        "position_buckets": buckets,
        "per_seq_ce": [round(float(x), 6) for x in seq_ce.cpu().tolist()],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=str, required=True)
    parser.add_argument("--mode", choices=("benchmark", "train"), default="benchmark")
    parser.add_argument("--cache-dir", type=Path, default=Path("/mnt/cephfs/akseli/state_moe_cache"))
    parser.add_argument("--val-cache-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=30)
    parser.add_argument("--train-steps", type=int, default=1907)
    parser.add_argument("--wall-budget-seconds", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=382)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-warmup-steps", type=int, default=381)
    parser.add_argument("--lr-horizon-steps", type=int, default=22888)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--num-experts", type=int, default=16)
    parser.add_argument("--read-topk", type=int, default=2)
    parser.add_argument("--index-dim", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--refresh-interval", type=int, default=64)
    parser.add_argument("--write-gate-mode", type=str, default="softmax_top1")
    parser.add_argument("--write-gate-scale", type=float, default=1.0)
    parser.add_argument("--no-router-bias", action="store_true")
    parser.add_argument("--router-bias-mode", choices=("ema_legacy", "integral", "sign_integral", "deadzone"), default="ema_legacy")
    parser.add_argument("--router-bias-step", type=float, default=0.05)
    parser.add_argument("--router-bias-momentum", type=float, default=0.9)
    parser.add_argument("--router-bias-max", type=float, default=2.0)
    parser.add_argument("--router-logit-scale", type=float, default=None)
    parser.add_argument("--b-scalar-gamma", action="store_true")
    parser.add_argument("--init-gamma", type=float, default=None)
    parser.add_argument("--rerank-topk", type=int, default=None)
    parser.add_argument("--rerank-mode", choices=("mask", "cand_sparse", "exact_margin_prune"), default="mask")
    parser.add_argument("--rerank-start-step", type=int, default=0, help="Curriculum warm-start: activate rerank_topk at this step")
    parser.add_argument("--rms-norm-dynamic", action="store_true")
    parser.add_argument("--dyn-norm-mode", choices=("none", "rms", "tanh_cal"), default=None)
    parser.add_argument("--dyn-bound", type=float, default=2.0)
    parser.add_argument("--dyn-tau", type=float, default=0.05)
    parser.add_argument("--num-shared-heads", type=int, default=0)
    parser.add_argument("--separate-address", action="store_true")
    parser.add_argument("--per-head-address", action="store_true")
    parser.add_argument("--per-head-index-proj", action="store_true")
    parser.add_argument("--fuse-abg-proj", action="store_true")
    parser.add_argument("--opt-gdn-layers", action="store_true")
    parser.add_argument("--vjp-bv", type=int, default=128)
    parser.add_argument("--vjp-num-warps", type=int, default=4)
    parser.add_argument("--mask-unwritten-reads", action="store_true")
    parser.add_argument("--routed-dt-scale", type=float, default=1.0)
    parser.add_argument("--shared-dt-scale", type=float, default=1.0)
    parser.add_argument("--route-keys-init", choices=("normal", "simplex"), default="normal")
    parser.add_argument("--centroid-sep-weight", type=float, default=0.0)
    parser.add_argument("--centroid-sep-margin", type=float, default=0.0)
    parser.add_argument("--gamma-lr-mult", type=float, default=1.0)
    parser.add_argument("--parallel-gdn-stream", action="store_true")
    parser.add_argument("--episodic-dt-scale", type=float, default=1.0)
    parser.add_argument("--ep-gate-init", type=float, default=0.5)
    parser.add_argument("--dense-decay-floor", type=float, default=0.0)
    parser.add_argument("--deterministic-tape", action="store_true")
    parser.add_argument("--layer-schedule", type=str, default="all")
    parser.add_argument("--read-topk-map", type=str, default=None)
    parser.add_argument("--shared-heads-map", type=str, default=None)
    parser.add_argument("--shared-backend", choices=("gdn", "kda", "gdn2"), default="gdn")
    parser.add_argument("--routed-backend", choices=("gdn_ew", "kda_ew", "gdn2"), default="gdn_ew")
    parser.add_argument("--out-gate-mode", choices=("gdn", "lowrank_sigmoid"), default="gdn")
    parser.add_argument("--adaptive-k-mode", choices=("none", "nucleus", "sparsemax", "entmax15", "softmax_scaled"), default="none")
    parser.add_argument("--adaptive-k-min", type=int, default=2)
    parser.add_argument("--adaptive-k-tau", type=float, default=0.75)
    parser.add_argument("--adaptive-k-target", type=float, default=None)
    parser.add_argument("--adaptive-k-tau-step", type=float, default=0.01)
    parser.add_argument("--expert-dt-bias-mode", choices=("none", "zeros", "multiscale", "archival"), default="none")
    parser.add_argument("--allow-neg-eigval", action="store_true")
    parser.add_argument("--shared-neg-eig", dest="shared_allow_neg_eigval", action="store_true", default=None)
    parser.add_argument("--no-shared-neg-eig", dest="shared_allow_neg_eigval", action="store_false")
    parser.add_argument("--routed-neg-eig", dest="routed_allow_neg_eigval", action="store_true", default=None)
    parser.add_argument("--no-routed-neg-eig", dest="routed_allow_neg_eigval", action="store_false")
    parser.add_argument("--gdn-layer-neg-eig", dest="gdn_layer_allow_neg_eigval", action="store_true", default=None)
    parser.add_argument("--no-gdn-layer-neg-eig", dest="gdn_layer_allow_neg_eigval", action="store_false")
    parser.add_argument("--decoupled-write-gate", action="store_true")
    parser.add_argument("--ew-gate-granularity", choices=("channel", "head"), default="channel")
    parser.add_argument("--hybrid-swa", action="store_true")
    parser.add_argument("--hybrid-swa-parity", choices=("odd", "even"), default="odd")
    parser.add_argument("--swa-window-size", type=int, default=2048)
    parser.add_argument("--swa-num-heads", type=int, default=None)
    parser.add_argument("--swa-num-kv-heads", type=int, default=None)
    parser.add_argument("--no-swa-qk-norm", action="store_true")
    parser.add_argument("--swa-rope-theta", type=float, default=10000.0)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--num-hidden-layers", type=int, default=24)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--head-dim", type=int, default=None)
    parser.add_argument("--expand-v", type=float, default=2.0)
    parser.add_argument("--intermediate-size", type=int, default=None)
    parser.add_argument("--norm-eps", type=float, default=1e-6)
    parser.add_argument("--save-ckpt", type=Path, default=None)
    parser.add_argument("--save-ckpt-every", type=int, default=0)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--init-weights-from", type=Path, default=None)
    parser.add_argument("--allow-config-mismatch", action="store_true")
    parser.add_argument("--diag-seqs", type=int, default=8)
    args = parser.parse_args()

    rank, world_size, local_rank, distributed = init_distributed()
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    manifest = json.loads((args.cache_dir / "manifest.json").read_text(encoding="utf-8"))
    val_manifest = (
        json.loads((args.val_cache_dir / "manifest.json").read_text(encoding="utf-8"))
        if args.val_cache_dir is not None
        else manifest
    )
    train_path = Path(manifest["train"]["path"])
    val_path = Path(val_manifest["val"]["path"])
    if not train_path.is_file():
        raise FileNotFoundError(f"Training token cache not found: {train_path}")
    if not val_path.is_file():
        raise FileNotFoundError(f"Validation token cache not found: {val_path}")
    train_sha256 = _sha256_file_if_missing(manifest["train"]) if rank == 0 else manifest["train"].get("sha256", "")
    val_sha256 = _sha256_file_if_missing(val_manifest["val"]) if rank == 0 else val_manifest["val"].get("sha256", "")
    train_tokens = np.memmap(train_path, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(val_path, dtype=np.uint16, mode="r")
    val_seqs = int(val_manifest.get("val_seqs", len(val_tokens) // args.seq_len))
    if val_seqs * args.seq_len > len(val_tokens):
        val_seqs = len(val_tokens) // args.seq_len

    total_steps = (1 + args.warmup_steps + args.measure_steps) if args.mode == "benchmark" else args.train_steps
    tokens_per_step = world_size * args.grad_accum * args.micro_batch_size * args.seq_len
    if args.mode == "train" and (total_steps * tokens_per_step) > len(train_tokens):
        raise ValueError(
            f"Requested {total_steps} steps x {tokens_per_step:,} tok/step = "
            f"{total_steps * tokens_per_step:,} tokens exceeds train cache size {len(train_tokens):,}"
        )

    model = build_unified_model(
        args.candidate,
        num_experts=args.num_experts,
        read_topk=args.read_topk,
        index_dim=args.index_dim,
        chunk_size=args.chunk_size,
        refresh_interval=args.refresh_interval,
        write_gate_mode=args.write_gate_mode,
        write_gate_scale=args.write_gate_scale,
        router_bias_enabled=not args.no_router_bias,
        router_bias_mode=args.router_bias_mode,
        router_bias_step=args.router_bias_step,
        router_bias_momentum=args.router_bias_momentum,
        router_bias_max=args.router_bias_max,
        router_logit_scale=args.router_logit_scale,
        b_scalar_gamma=args.b_scalar_gamma,
        init_gamma=args.init_gamma,
        rerank_topk=None if args.rerank_start_step > 0 else args.rerank_topk,
        rerank_mode=args.rerank_mode,
        rms_norm_dynamic=args.rms_norm_dynamic,
        dyn_norm_mode=args.dyn_norm_mode,
        dyn_bound=args.dyn_bound,
        dyn_tau=args.dyn_tau,
        num_shared_heads=args.num_shared_heads,
        shared_address=not args.separate_address,
        per_head_address=args.per_head_address,
        per_head_index_proj=args.per_head_index_proj,
        fuse_abg_proj=args.fuse_abg_proj,
        opt_gdn_layers=args.opt_gdn_layers,
        vjp_bv=args.vjp_bv,
        vjp_num_warps=args.vjp_num_warps,
        mask_unwritten_reads=args.mask_unwritten_reads,
        routed_dt_scale=args.routed_dt_scale,
        shared_dt_scale=args.shared_dt_scale,
        route_keys_init=args.route_keys_init,
        parallel_gdn_stream=args.parallel_gdn_stream,
        episodic_dt_scale=args.episodic_dt_scale,
        ep_gate_init=args.ep_gate_init,
        dense_decay_floor=args.dense_decay_floor,
        deterministic_tape=args.deterministic_tape,
        layer_schedule=args.layer_schedule,
        read_topk_map=args.read_topk_map,
        adaptive_k_mode=args.adaptive_k_mode,
        adaptive_k_min=args.adaptive_k_min,
        adaptive_k_tau=args.adaptive_k_tau,
        adaptive_k_target=args.adaptive_k_target,
        adaptive_k_tau_step=args.adaptive_k_tau_step,
        expert_dt_bias_mode=args.expert_dt_bias_mode,
        allow_neg_eigval=args.allow_neg_eigval,
        shared_allow_neg_eigval=args.shared_allow_neg_eigval,
        routed_allow_neg_eigval=args.routed_allow_neg_eigval,
        gdn_layer_allow_neg_eigval=args.gdn_layer_allow_neg_eigval,
        shared_backend=args.shared_backend,
        routed_backend=args.routed_backend,
        out_gate_mode=args.out_gate_mode,
        shared_heads_map=args.shared_heads_map,
        decoupled_write_gate=args.decoupled_write_gate,
        ew_gate_granularity=args.ew_gate_granularity,
        hybrid_swa=args.hybrid_swa,
        hybrid_swa_parity=args.hybrid_swa_parity,
        swa_window_size=args.swa_window_size,
        swa_num_heads=args.swa_num_heads,
        swa_num_kv_heads=args.swa_num_kv_heads,
        swa_qk_norm=not args.no_swa_qk_norm,
        swa_rope_theta=args.swa_rope_theta,
        gradient_checkpointing=args.gradient_checkpointing,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
        expand_v=args.expand_v,
        intermediate_size=args.intermediate_size,
        norm_eps=args.norm_eps,
        max_position_embeddings=max(4096, args.seq_len),
    ).to(device=device)
    param_count = sum(p.numel() for p in model.parameters())
    source_sha256 = collect_source_sha256()
    if distributed:
        model = DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False
        )
    optimizer = build_optimizer(
        model, lr=args.lr, weight_decay=args.weight_decay, gamma_lr_mult=args.gamma_lr_mult
    )

    max_train_seqs = len(train_tokens) // args.seq_len
    diag_batches = [
        torch.from_numpy(np.asarray(val_tokens[i * args.seq_len : (i + 1) * args.seq_len], dtype=np.int64))
        .unsqueeze(0)
        .to(device=device)
        for i in range(args.diag_seqs)
    ]

    def fetch_microbatch(step_idx: int, micro_idx: int) -> torch.Tensor:
        base_seq = (step_idx * args.grad_accum + micro_idx) * args.micro_batch_size
        if args.micro_batch_size == 1:
            global_seq = (base_seq * world_size + rank) % max_train_seqs
            start = global_seq * args.seq_len
            arr = np.asarray(train_tokens[start : start + args.seq_len], dtype=np.int64)
            return torch.from_numpy(arr).unsqueeze(0).to(device=device, non_blocking=True)
        rows = []
        for b_idx in range(args.micro_batch_size):
            global_seq = ((base_seq + b_idx) * world_size + rank) % max_train_seqs
            start = global_seq * args.seq_len
            rows.append(np.asarray(train_tokens[start : start + args.seq_len], dtype=np.int64))
        return torch.from_numpy(np.stack(rows, axis=0)).to(device=device, non_blocking=True)

    run_config = {
        "precision": "bfloat16-mixed-fp32-master",
        "seq_len": args.seq_len,
        "micro_batch_size": args.micro_batch_size,
        "grad_accum": args.grad_accum,
        "tokens_per_step": tokens_per_step,
        "total_steps": total_steps,
        "effective_tokens": total_steps * tokens_per_step,
        "lr": args.lr,
        "lr_warmup_steps": args.lr_warmup_steps,
        "lr_horizon_steps": args.lr_horizon_steps,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "num_experts": args.num_experts,
        "read_topk": args.read_topk,
        "index_dim": args.index_dim,
        "chunk_size": args.chunk_size,
        "refresh_interval": args.refresh_interval,
        "write_gate_mode": args.write_gate_mode,
        "write_gate_scale": args.write_gate_scale,
        "router_bias_enabled": not args.no_router_bias,
        "router_bias_mode": args.router_bias_mode,
        "router_bias_step": args.router_bias_step,
        "router_bias_momentum": args.router_bias_momentum,
        "router_bias_max": args.router_bias_max,
        "router_logit_scale": args.router_logit_scale,
        "b_scalar_gamma": args.b_scalar_gamma,
        "init_gamma": args.init_gamma,
        "rerank_topk": args.rerank_topk,
        "rerank_mode": args.rerank_mode,
        "rerank_start_step": args.rerank_start_step,
        "rms_norm_dynamic": args.rms_norm_dynamic,
        "dyn_norm_mode": args.dyn_norm_mode or ("rms" if args.rms_norm_dynamic else "none"),
        "dyn_bound": args.dyn_bound,
        "dyn_tau": args.dyn_tau,
        "num_shared_heads": args.num_shared_heads,
        "shared_address": not args.separate_address,
        "per_head_address": args.per_head_address,
        "per_head_index_proj": args.per_head_index_proj,
        "fuse_abg_proj": args.fuse_abg_proj,
        "opt_gdn_layers": args.opt_gdn_layers,
        "vjp_bv": args.vjp_bv,
        "vjp_num_warps": args.vjp_num_warps,
        "mask_unwritten_reads": args.mask_unwritten_reads,
        "routed_dt_scale": args.routed_dt_scale,
        "shared_dt_scale": args.shared_dt_scale,
        "route_keys_init": args.route_keys_init,
        "centroid_sep_weight": args.centroid_sep_weight,
        "centroid_sep_margin": args.centroid_sep_margin,
        "gamma_lr_mult": args.gamma_lr_mult,
        "parallel_gdn_stream": args.parallel_gdn_stream,
        "episodic_dt_scale": args.episodic_dt_scale,
        "ep_gate_init": args.ep_gate_init,
        "dense_decay_floor": args.dense_decay_floor,
        "deterministic_tape": args.deterministic_tape,
        "layer_schedule": args.layer_schedule,
        "read_topk_map": args.read_topk_map,
        "adaptive_k_mode": args.adaptive_k_mode,
        "adaptive_k_min": args.adaptive_k_min,
        "adaptive_k_tau": args.adaptive_k_tau,
        "adaptive_k_target": args.adaptive_k_target,
        "adaptive_k_tau_step": args.adaptive_k_tau_step,
        "expert_dt_bias_mode": args.expert_dt_bias_mode,
        "allow_neg_eigval": args.allow_neg_eigval,
        "shared_allow_neg_eigval": args.shared_allow_neg_eigval,
        "routed_allow_neg_eigval": args.routed_allow_neg_eigval,
        "gdn_layer_allow_neg_eigval": args.gdn_layer_allow_neg_eigval,
        "shared_backend": args.shared_backend,
        "routed_backend": args.routed_backend,
        "out_gate_mode": args.out_gate_mode,
        "shared_heads_map": args.shared_heads_map,
        "decoupled_write_gate": args.decoupled_write_gate,
        "ew_gate_granularity": args.ew_gate_granularity,
        "hybrid_swa": args.hybrid_swa,
        "hybrid_swa_parity": args.hybrid_swa_parity,
        "swa_window_size": args.swa_window_size,
        "swa_num_heads": args.swa_num_heads,
        "swa_num_kv_heads": args.swa_num_kv_heads,
        "swa_qk_norm": not args.no_swa_qk_norm,
        "swa_rope_theta": args.swa_rope_theta,
        "gradient_checkpointing": args.gradient_checkpointing,
        "candidate": args.candidate,
        "hidden_size": args.hidden_size,
        "num_hidden_layers": args.num_hidden_layers,
        "num_heads": args.num_heads,
        "head_dim": args.head_dim,
        "expand_v": args.expand_v,
        "intermediate_size": args.intermediate_size,
        "norm_eps": args.norm_eps,
        "wall_budget_seconds": args.wall_budget_seconds,
        "resume_ckpt": str(args.resume_ckpt) if args.resume_ckpt is not None else None,
        "init_weights_from": str(args.init_weights_from) if args.init_weights_from is not None else None,
        "val_cache_dir": str(args.val_cache_dir) if args.val_cache_dir is not None else str(args.cache_dir),
    }

    eval_history: list[dict[str, Any]] = []
    train_losses: list[float] = []
    start_step = 0
    bench_data_step_offset = 0
    if args.init_weights_from is not None:
        init_ckpt = torch.load(args.init_weights_from, map_location=device, weights_only=False)
        raw_model = model.module if hasattr(model, "module") else model
        missing, unexpected = raw_model.load_state_dict(init_ckpt["model"], strict=False)
        if rank == 0:
            print(
                f"[{args.candidate}] Warm-started weights from {args.init_weights_from} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})",
                flush=True,
            )
    if args.resume_ckpt is not None:
        ckpt = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        ckpt_cfg = ckpt.get("config", {})
        mismatches = _verify_resume_compatibility(ckpt_cfg, run_config)
        if mismatches and (not args.allow_config_mismatch) and args.mode == "train":
            raise ValueError("Resume checkpoint config mismatch: " + "; ".join(mismatches))
        raw_model = model.module if hasattr(model, "module") else model
        raw_model.load_state_dict(ckpt["model"])
        if args.mode == "benchmark":
            bench_data_step_offset = int(ckpt.get("next_step", 0))
            if rank == 0:
                print(
                    f"[{args.candidate}] Benchmarking trained checkpoint {args.resume_ckpt} "
                    f"(trained_step={bench_data_step_offset}, mismatch_notes={mismatches})",
                    flush=True,
                )
        else:
            optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt.get("next_step", 0))
            eval_history = list(ckpt.get("eval_history", []))
            train_losses = list(ckpt.get("train_losses", []))
            if "rng_cpu" in ckpt and ckpt["rng_cpu"] is not None:
                torch.set_rng_state(ckpt["rng_cpu"].cpu())
            if "rng_cuda" in ckpt and ckpt["rng_cuda"] is not None:
                cuda_states = ckpt["rng_cuda"]
                if isinstance(cuda_states, list) and local_rank < len(cuda_states):
                    torch.cuda.set_rng_state(cuda_states[local_rank].cpu(), device=device)
            if rank == 0:
                print(
                    f"[{args.candidate}] Resumed from {args.resume_ckpt} at step={start_step} "
                    f"tokens={start_step * tokens_per_step:,}",
                    flush=True,
                )

    if args.mode == "train" and start_step == 0:
        eval0 = evaluate_heldout(
            model, val_tokens, val_seqs=val_seqs, seq_len=args.seq_len,
            rank=rank, world_size=world_size, distributed=distributed, device=device,
        )
        diag0 = collect_route_diagnostics(model, diag_batches) if rank == 0 else None
        if rank == 0:
            eval_history.append({
                "step": 0,
                "tokens": 0,
                "val_ce": eval0["val_ce"],
                "val_ppl": eval0["val_ppl"],
                "position_buckets": eval0["position_buckets"],
                "route_health": {k: v for k, v in diag0.items() if k != "per_layer"} if diag0 else None,
            })
            print(f"[{args.candidate}] step=0 val_ce={eval0['val_ce']:.4f} ppl={eval0['val_ppl']:.2f}", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    if distributed:
        dist.barrier()
    torch.cuda.synchronize(device)

    step_times_s: list[float] = []
    non_finite_count = 0
    run_start = time.perf_counter()
    completed_steps = start_step
    last_lr = args.lr

    for step in range(start_step, total_steps):
        if args.rerank_topk is not None and args.rerank_start_step > 0:
            raw_m = model.module if hasattr(model, "module") else model
            want_k = args.rerank_topk if step >= args.rerank_start_step else None
            for mod in raw_m.modules():
                if hasattr(mod, "rerank_topk") and getattr(mod, "rerank_topk") != want_k:
                    mod.rerank_topk = want_k
            if rank == 0 and step == args.rerank_start_step:
                print(
                    f"[{args.candidate}] Curriculum step={step}: activating rerank_topk={args.rerank_topk} "
                    f"(mode={args.rerank_mode})",
                    flush=True,
                )
        cur_lr = lr_for_step(
            step, base_lr=args.lr, warmup_steps=args.lr_warmup_steps, horizon_steps=args.lr_horizon_steps
        )
        last_lr = cur_lr
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        for micro in range(args.grad_accum):
            sync_ctx = (
                model.no_sync() if (distributed and micro + 1 < args.grad_accum) else contextlib.nullcontext()
            )
            inp = fetch_microbatch(step + bench_data_step_offset, micro)
            with sync_ctx:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(input_ids=inp, labels=inp, use_cache=False)
                ce_micro = out.loss / float(args.grad_accum)
                loss_bwd = ce_micro
                if args.centroid_sep_weight > 0.0 and micro + 1 == args.grad_accum:
                    sep_loss = compute_centroid_sep_loss(
                        model, margin=args.centroid_sep_margin
                    )
                    loss_bwd = loss_bwd + float(args.centroid_sep_weight) * sep_loss
                loss_bwd.backward()
                loss_accum += ce_micro.detach().float()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        step_router_bias(model, distributed=distributed)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        step_times_s.append(dt)

        loss_val = float(loss_accum.item())
        if not math.isfinite(loss_val):
            non_finite_count += 1
            raise FloatingPointError(f"[{args.candidate}] Non-finite loss at step {step}: {loss_val}")
        train_losses.append(loss_val)
        completed_steps = step + 1

        if rank == 0 and (step < 5 or (step + 1) % 50 == 0 or step + 1 == total_steps):
            toks = (step + 1) * tokens_per_step
            recent = step_times_s[max(1, len(step_times_s) - 20):]
            med_ms = statistics.median(recent) * 1000.0 if recent else dt * 1000.0
            print(
                f"[{args.candidate}] step={step+1}/{total_steps} tokens={toks:,} "
                f"loss={loss_val:.4f} lr={cur_lr:.2e} dt={dt*1000:.1f}ms med20={med_ms:.1f}ms "
                f"tok/s={tokens_per_step/(med_ms/1000.0):,.0f}",
                flush=True,
            )

        if args.mode == "train" and args.eval_every > 0 and ((step + 1) % args.eval_every == 0) and (step + 1 < total_steps):
            ev = evaluate_heldout(
                model, val_tokens, val_seqs=val_seqs, seq_len=args.seq_len,
                rank=rank, world_size=world_size, distributed=distributed, device=device,
            )
            dg = collect_route_diagnostics(model, diag_batches) if rank == 0 else None
            if distributed:
                dist.barrier()
            if rank == 0:
                eval_history.append({
                    "step": step + 1,
                    "tokens": (step + 1) * tokens_per_step,
                    "lr": cur_lr,
                    "train_loss_last20": round(sum(train_losses[-20:]) / min(20, len(train_losses)), 6),
                    "val_ce": ev["val_ce"],
                    "val_ppl": ev["val_ppl"],
                    "position_buckets": ev["position_buckets"],
                    "route_health": {k: v for k, v in dg.items() if k != "per_layer"} if dg else None,
                })
                print(
                    f"[{args.candidate}] EVAL step={step+1} tokens={(step+1)*tokens_per_step:,} "
                    f"val_ce={ev['val_ce']:.4f} ppl={ev['val_ppl']:.2f} "
                    f"e_eff_med={dg.get('write_e_eff_median') if dg else 'n/a'}",
                    flush=True,
                )
        if (
            args.save_ckpt is not None
            and args.save_ckpt_every > 0
            and ((step + 1) % args.save_ckpt_every == 0)
            and (step + 1 < total_steps)
        ):
            if rank == 0:
                save_checkpoint(
                    args.save_ckpt,
                    model=model,
                    optimizer=optimizer,
                    next_step=step + 1,
                    effective_tokens=(step + 1) * tokens_per_step,
                    config=run_config,
                    source_sha256=source_sha256,
                    eval_history=eval_history,
                    train_losses=train_losses,
                )
            if distributed:
                dist.barrier()

        if args.mode == "train" and args.wall_budget_seconds > 0.0:
            elapsed_now = time.perf_counter() - run_start
            stop_flag = torch.tensor([1 if elapsed_now >= args.wall_budget_seconds else 0], device=device)
            if distributed:
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                if rank == 0:
                    print(
                        f"[{args.candidate}] Reached wall budget {args.wall_budget_seconds:.1f}s at "
                        f"step={completed_steps} tokens={completed_steps * tokens_per_step:,}",
                        flush=True,
                    )
                break

    if args.save_ckpt is not None and args.mode == "train":
        if rank == 0:
            save_checkpoint(
                args.save_ckpt,
                model=model,
                optimizer=optimizer,
                next_step=completed_steps,
                effective_tokens=completed_steps * tokens_per_step,
                config=run_config,
                source_sha256=source_sha256,
                eval_history=eval_history,
                train_losses=train_losses,
            )
            print(f"[{args.candidate}] Saved checkpoint to {args.save_ckpt}", flush=True)
        if distributed:
            dist.barrier()

    peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024.0**3)
    peak_res_gib = torch.cuda.max_memory_reserved(device) / (1024.0**3)
    if distributed:
        mem_t = torch.tensor([peak_alloc_gib, peak_res_gib], device=device, dtype=torch.float64)
        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
        peak_alloc_gib, peak_res_gib = float(mem_t[0].item()), float(mem_t[1].item())

    final_eval = None
    final_diag = None
    if args.mode == "train":
        final_eval = evaluate_heldout(
            model, val_tokens, val_seqs=val_seqs, seq_len=args.seq_len,
            rank=rank, world_size=world_size, distributed=distributed, device=device,
        )
    if rank == 0:
        final_diag = collect_route_diagnostics(model, diag_batches)

    if args.mode == "benchmark":
        steady_s = step_times_s[1 + args.warmup_steps :]
    else:
        steady_s = step_times_s[max(10, len(step_times_s) - 100) :]
    steady_ms = [x * 1000.0 for x in steady_s]
    p50_ms = percentile(steady_ms, 0.50)
    p90_ms = percentile(steady_ms, 0.90)
    mean_ms = statistics.mean(steady_ms) if steady_ms else 0.0

    if rank == 0:
        run_config["completed_steps"] = completed_steps
        run_config["completed_effective_tokens"] = completed_steps * tokens_per_step
        report = {
            "candidate": args.candidate,
            "mode": args.mode,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "git_sha": git_sha(Path.cwd()),
            "source_sha256": source_sha256,
            "device": torch.cuda.get_device_name(device),
            "world_size": world_size,
            "parameter_count": param_count,
            "config": run_config,
            "checkpoint_path": str(args.save_ckpt) if args.save_ckpt is not None else None,
            "data_manifest": {
                "train_sha256": train_sha256,
                "val_sha256": val_sha256,
                "val_scored_tokens": val_manifest.get("val_scored_tokens", val_seqs * (args.seq_len - 1)),
                "train_val_shard_overlap": manifest.get("train_val_shard_overlap", []),
            },
            "throughput": {
                "cold_step_ms": round(step_times_s[0] * 1000.0, 2) if step_times_s else 0.0,
                "steady_window_steps": len(steady_ms),
                "steady_p50_ms": round(p50_ms, 2),
                "steady_p90_ms": round(p90_ms, 2),
                "steady_mean_ms": round(mean_ms, 2),
                "steady_tokens_per_s_p50": round(tokens_per_step / max(p50_ms / 1000.0, 1e-9), 1),
                "steady_tokens_per_s_mean": round(tokens_per_step / max(mean_ms / 1000.0, 1e-9), 1),
                "peak_allocated_gib": round(peak_alloc_gib, 3),
                "peak_reserved_gib": round(peak_res_gib, 3),
                "total_wall_s": round(time.perf_counter() - run_start, 2),
            },
            "training": {
                "non_finite_count": non_finite_count,
                "completed_steps": completed_steps,
                "last_lr": last_lr,
                "first_loss": round(train_losses[0], 6) if train_losses else None,
                "last_loss": round(train_losses[-1], 6) if train_losses else None,
                "last20_loss_mean": round(sum(train_losses[-20:]) / min(20, len(train_losses)), 6) if train_losses else None,
                "step_times_ms_sample": [round(x * 1000.0, 2) for x in step_times_s[:20] + step_times_s[-20:]],
            },
            "eval_history": eval_history,
            "final_eval": final_eval,
            "final_route_diagnostics": final_diag,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        summary_print = {
            "candidate": args.candidate,
            "mode": args.mode,
            "params": param_count,
            "throughput": report["throughput"],
            "last20_loss": report["training"]["last20_loss_mean"],
            "final_val_ce": final_eval["val_ce"] if final_eval else None,
            "final_val_ppl": final_eval["val_ppl"] if final_eval else None,
            "final_buckets": final_eval["position_buckets"] if final_eval else None,
            "route_summary": (
                {k: v for k, v in final_diag.items() if k != "per_layer"} if final_diag else None
            ),
        }
        print("=== FINAL SUMMARY ===", flush=True)
        print(json.dumps(summary_print, indent=2), flush=True)

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
