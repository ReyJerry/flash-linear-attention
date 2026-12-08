#!/usr/bin/env python3
"""Paired-bootstrap analysis and summary table generator for aligned State MoE runs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def paired_bootstrap_ci(
    cand_seq_ce: list[float],
    ref_seq_ce: list[float],
    *,
    n_boot: int = 10000,
    seed: int = 3407,
) -> dict[str, float]:
    diff = [float(x) - float(y) for x, y in zip(cand_seq_ce, ref_seq_ce)]
    n = len(diff)
    mean_diff = sum(diff) / n
    rng = random.Random(seed)
    inv_n = 1.0 / n
    means = sorted(sum(rng.choices(diff, k=n)) * inv_n for _ in range(n_boot))
    q_lo = means[int(0.025 * (n_boot - 1))]
    q_hi = means[int(0.975 * (n_boot - 1))]
    return {
        "mean_delta": mean_diff,
        "ci95_low": q_lo,
        "ci95_high": q_hi,
        "p_better_than_ref": sum(1 for m in means if m < 0.0) / n_boot,
        "p_within_005": sum(1 for m in means if m <= 0.05) / n_boot,
        "p_within_002": sum(1 for m in means if m <= 0.02) / n_boot,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ref", type=str, default="g64")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    records = {}
    for p in sorted(args.run_dir.glob("*.json")):
        if p.name == "summary_analysis.json":
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if "candidate" in d and "final_eval" in d and d["final_eval"]:
            records[d["candidate"]] = d

    ref = records[args.ref]
    ref_p50 = ref["throughput"]["steady_p50_ms"]
    ref_ce = ref["final_eval"]["val_ce"]
    ref_seq = ref["final_eval"]["per_seq_ce"]
    ref_b = ref["final_eval"]["position_buckets"]

    summary = {}
    print(
        "| Candidate | Val CE | Delta vs G64 (95% CI) | PPL | P50 ms | P90 ms | % G64 | tok/s | Mem GiB | E_eff min/med | p_max | Seq med/p10 | Dyn/Stat | Flip |",
    )
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|")
    order = [args.ref] + [k for k in sorted(records.keys()) if k != args.ref]
    for cand in order:
        d = records[cand]
        fe = d["final_eval"]
        tp = d["throughput"]
        rh = d.get("final_route_diagnostics") or {}
        ratio = ref_p50 / tp["steady_p50_ms"] * 100.0
        if cand == args.ref:
            boot = {"mean_delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_better_than_ref": 0.0, "p_within_005": 1.0, "p_within_002": 1.0}
            ci_str = "0.0000 (ref)"
        else:
            boot = paired_bootstrap_ci(fe["per_seq_ce"], ref_seq)
            ci_str = f"{boot['mean_delta']:+.4f} [{boot['ci95_low']:+.4f}, {boot['ci95_high']:+.4f}]"
        b_deltas = {k: round(fe["position_buckets"][k] - ref_b[k], 5) for k in ref_b}
        summary[cand] = {
            "val_ce": fe["val_ce"],
            "val_ppl": fe["val_ppl"],
            "scored_tokens": fe["scored_tokens"],
            "delta_vs_ref": boot,
            "position_buckets": fe["position_buckets"],
            "position_bucket_deltas_vs_ref": b_deltas,
            "throughput": tp,
            "ratio_vs_g64": round(ratio / 100.0, 4),
            "route_health": {k: v for k, v in rh.items() if k != "per_layer"} if rh else None,
            "non_finite_count": d["training"]["non_finite_count"],
            "effective_tokens": d["config"]["effective_tokens"],
        }
        e_str = f"{rh.get('write_e_eff_min', '-')}/{rh.get('write_e_eff_median', '-')}" if rh.get("enabled") else "N/A"
        pm_str = f"{rh.get('write_p_max_max', 0):.3f}" if rh.get("enabled") else "N/A"
        sq_str = f"{rh.get('seq_e_eff_median_across_layers', '-')}/{rh.get('seq_e_eff_p10_min', '-')}" if rh.get("enabled") else "N/A"
        ds_str = f"{rh.get('dyn_to_static_std_mean', 0):.3f}" if rh.get("enabled") else "N/A"
        fl_str = f"{rh.get('gamma0_topk_flip_rate_mean', 0):.3f}" if rh.get("enabled") else "N/A"
        print(
            f"| {cand} | {fe['val_ce']:.4f} | {ci_str} | {fe['val_ppl']:.2f} | "
            f"{tp['steady_p50_ms']:.1f} | {tp['steady_p90_ms']:.1f} | {ratio:.1f}% | "
            f"{tp['steady_tokens_per_s_p50']:.0f} | {tp['peak_allocated_gib']:.2f} | "
            f"{e_str} | {pm_str} | {sq_str} | {ds_str} | {fl_str} |"
        )

    print("\n### Position Bucket Deltas vs G64 (nats; negative = better)")
    print("| Candidate | 1..512 | 513..1024 | 1025..2048 | 2049..4096 |")
    print("|---|---:|---:|---:|---:|")
    for cand in order:
        bd = summary[cand]["position_bucket_deltas_vs_ref"]
        pb = summary[cand]["position_buckets"]
        if cand == args.ref:
            print(f"| {cand} (abs) | {pb['pos_1_512']:.4f} | {pb['pos_513_1024']:.4f} | {pb['pos_1025_2048']:.4f} | {pb['pos_2049_4096']:.4f} |")
        else:
            print(f"| {cand} | {bd['pos_1_512']:+.4f} | {bd['pos_513_1024']:+.4f} | {bd['pos_1025_2048']:+.4f} | {bd['pos_2049_4096']:+.4f} |")

    if args.output_json is not None:
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
