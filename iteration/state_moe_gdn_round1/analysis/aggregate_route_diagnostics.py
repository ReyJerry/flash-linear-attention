#!/usr/bin/env python3
"""Aggregate route counts without uploading dataset contents or checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def summarize_counts(counts: list[int]) -> dict[str, float | int]:
    total = sum(counts)
    if total == 0:
        return {"p_max": float("nan"), "e_eff": float("nan"), "active_experts": 0}
    probabilities = [count / total for count in counts if count]
    entropy = -sum(probability * math.log(probability) for probability in probabilities)
    return {
        "p_max": max(probabilities),
        "e_eff": math.exp(entropy),
        "active_experts": sum(count > 0 for count in counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", nargs=2, metavar=("MODEL", "JSON"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = []
    for model, filename in args.input:
        payload = json.loads(Path(filename).read_text())
        layers = payload.get("layers", [])
        summaries = [summarize_counts(layer["write_counts"]) for layer in layers]
        p_max = [row["p_max"] for row in summaries if math.isfinite(row["p_max"])]
        e_eff = [row["e_eff"] for row in summaries if math.isfinite(row["e_eff"])]
        active = [row["active_experts"] for row in summaries]
        rows.append({
            "model": model,
            "source": filename,
            "layers": len(layers),
            "tokens": payload.get("tokens", ""),
            "p_max_max": max(p_max, default=""),
            "p_max_median": statistics.median(p_max) if p_max else "",
            "e_eff_min": min(e_eff, default=""),
            "e_eff_median": statistics.median(e_eff) if e_eff else "",
            "active_experts_min": min(active, default=""),
            "layers_p_max_ge_0_90": sum(value >= 0.90 for value in p_max),
            "layers_e_eff_lt_2": sum(value < 2.0 for value in e_eff),
        })

    fieldnames = list(rows[0]) if rows else ["model"]
    with Path(args.output).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
