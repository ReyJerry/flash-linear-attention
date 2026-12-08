#!/usr/bin/env python3
"""Reproducible aggregation and paired bootstrap CI analysis for State MoE runs."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


def paired_bootstrap_ci(
    cand_seq_ce: list[float],
    base_seq_ce: list[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    assert len(cand_seq_ce) == len(base_seq_ce) and len(cand_seq_ce) > 0
    n = len(cand_seq_ce)
    diff = [float(x) - float(y) for x, y in zip(cand_seq_ce, base_seq_ce)]
    rng = random.Random(seed)
    inv_n = 1.0 / n
    means = sorted(sum(diff[rng.randrange(n)] for _ in range(n)) * inv_n for _ in range(n_boot))
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    wins = sum(1 for d in diff if d < 0.0)
    return {
        "mean_delta": round(sum(diff) * inv_n, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "seq_wins": wins,
        "seq_total": n,
        "win_rate": round(wins / float(n), 4),
    }


def load_train_summary(path: Path) -> dict[str, Any]:
    d = json.loads(path.read_text())
    fe = d.get("final_eval", {}) or {}
    rh = d.get("final_route_diagnostics", {}) or {}
    tp = d.get("throughput", {}) or {}
    tr = d.get("training", {}) or {}
    cfg = d.get("config", {}) or {}
    return {
        "file": str(path),
        "name": path.stem,
        "candidate": d.get("candidate"),
        "params": d.get("params"),
        "tokens": d.get("effective_tokens") or cfg.get("tokens_per_step", 0) * int(d.get("train_steps", 0)),
        "val_ce": fe.get("val_ce"),
        "val_ppl": fe.get("val_ppl"),
        "buckets": fe.get("position_buckets") or {},
        "per_seq_ce": fe.get("per_seq_ce") or [],
        "non_finite": tr.get("non_finite_count"),
        "last20_loss": tr.get("last20_loss_mean"),
        "steady_p50_ms": tp.get("steady_p50_ms"),
        "steady_p90_ms": tp.get("steady_p90_ms"),
        "tokens_per_s": tp.get("steady_tokens_per_s_p50"),
        "peak_gib": tp.get("peak_allocated_gib"),
        "route": {k: v for k, v in rh.items() if k not in ("layers", "per_layer")},
        "eval_history": [(e.get("step"), e.get("tokens"), e.get("val_ce")) for e in d.get("eval_history", [])],
        "config": cfg,
        "source_sha256": d.get("source_sha256"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True, help="Baseline G64 JSON path")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Candidate train JSON paths")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON summary path")
    args = parser.parse_args()

    base = load_train_summary(args.base)
    out_rows = []
    print(f"BASE: {base['name']} val_ce={base['val_ce']:.6f} ppl={base['val_ppl']:.3f} b3={base['buckets'].get('pos_2049_4096')}")
    for rp in args.runs:
        r = load_train_summary(rp)
        delta = round(r["val_ce"] - base["val_ce"], 6) if (r["val_ce"] is not None and base["val_ce"] is not None) else None
        boot = (
            paired_bootstrap_ci(r["per_seq_ce"], base["per_seq_ce"])
            if (r["per_seq_ce"] and base["per_seq_ce"] and len(r["per_seq_ce"]) == len(base["per_seq_ce"]))
            else None
        )
        b_deltas = {
            k: round(r["buckets"][k] - base["buckets"][k], 5)
            for k in ("pos_1_512", "pos_513_1024", "pos_1025_2048", "pos_2049_4096")
            if k in r["buckets"] and k in base["buckets"]
        }
        row = {
            "name": r["name"],
            "val_ce": r["val_ce"],
            "delta_vs_base": delta,
            "bootstrap": boot,
            "bucket_deltas": b_deltas,
            "route": r["route"],
            "steady_p50_ms": r["steady_p50_ms"],
            "peak_gib": r["peak_gib"],
            "eval_history": r["eval_history"],
        }
        out_rows.append(row)
        ci_s = f"[{boot['ci95_lo']:+.5f}, {boot['ci95_hi']:+.5f}] wins={boot['seq_wins']}/{boot['seq_total']}" if boot else "N/A"
        rt = r["route"]
        print(
            f"  {r['name']:<32} ce={r['val_ce']:.5f} d={delta:+.5f} {ci_s} "
            f"b3={b_deltas.get('pos_2049_4096', float('nan')):+.5f} "
            f"e_eff={rt.get('write_e_eff_min')}/{rt.get('write_e_eff_median')} col={rt.get('collapsed_layers_lt2')} "
            f"flip={rt.get('gamma0_topk_flip_rate_mean')}"
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"base": base["name"], "rows": out_rows}, indent=2))


if __name__ == "__main__":
    main()
