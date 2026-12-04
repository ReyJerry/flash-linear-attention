#!/usr/bin/env python3
"""Audit the recorded G/M 250M runs without starting training.

This audit intentionally uses only committed configuration/source text and the
repository records. It does not import CUDA, Transformers, or NiceData code.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUN_ROOT = ROOT / "iteration" / "state_moe_gdn_round1"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def linear(inp: int, out: int, bias: bool = False) -> int:
    return inp * out + (out if bias else 0)


def gdn_parameter_reconstruction() -> dict[str, int]:
    h, layers, vocab, heads, key_head, value_expand, conv = 1024, 24, 32000, 8, 64, 2, 4
    key = heads * key_head
    value = heads * int(key_head * value_expand)
    intermediate = 256 * ((int(h * 4 * 2 / 3) + 255) // 256)
    attention = (
        linear(h, key) * 2
        + linear(h, value)
        + linear(h, heads) * 2
        + heads * 2
        + linear(h, value)
        + linear(value, h)
        + key * conv * 2
        + value * conv
        + 2 * heads
        + value // heads
        + 1024 * 2
    )
    mlp = 3 * h * intermediate
    per_layer = attention + mlp
    common = vocab * h + vocab * h + h
    return {
        "hidden_size": h,
        "layers": layers,
        "vocab_size": vocab,
        "num_heads": heads,
        "dk": key_head,
        "dv": int(key_head * value_expand),
        "intermediate_size": intermediate,
        "per_layer_parameters": per_layer,
        "common_embedding_lm_head_norm_parameters": common,
        "reconstructed_total_parameters": layers * per_layer + common,
    }


def mom_layer_reconstruction() -> dict[str, int | str]:
    h, heads, dk, experts, read_topk, conv = 1024, 8, 64, 16, 2, 4
    dv = 2 * dk
    key = heads * dk
    value = heads * dv
    params = (
        linear(h, key) * 2
        + linear(h, value)
        + linear(h, experts)
        + linear(h, heads) * 2
        + 2 * heads
        + key * conv * 2
        + value * conv
        + linear(h, value)  # output gate
        + value * h
        + heads  # A_log
        + heads  # dt_bias
        + dv  # gated output norm weight
    )
    return {
        "hidden_size": h,
        "num_heads": heads,
        "num_experts": experts,
        "write_topk": 1,
        "read_topk": read_topk,
        "dk": dk,
        "dv": dv,
        "key_projection_width": key,
        "value_projection_width": value,
        "state_layout": "[B,H,E,dk,dv]",
        "layer_parameters_from_state_moe_mom_py": params,
    }


def load_summary(name: str) -> dict:
    return json.loads((RUN_ROOT / "runs" / name / "summary.json").read_text())


def audit_records() -> dict:
    rows = list(csv.DictReader((RUN_ROOT / "EXPERIMENTS.csv").open(newline="")))
    selected = [
        row for row in rows
        if row["run_id"] in {
            "gdn_340_250M_16gpu", "mom_340_250M_16gpu",
            "gdn_340_250M_formal_16gpu", "mom_340_250M_formal_16gpu",
        }
    ]
    summaries = {
        "G_exploratory": load_summary("gdn_340_250M_16gpu"),
        "M_exploratory": load_summary("mom_340_250M_16gpu"),
        "G_formal": load_summary("gdn_340_250M_formal_16gpu"),
        "M_formal": load_summary("mom_340_250M_formal_16gpu"),
    }
    manifest = json.loads((RUN_ROOT / "agent_g" / "train_manifest.json").read_text())
    current_sha = git("rev-parse", "HEAD")
    g_source_sha = git("rev-parse", "f45015b7")
    m_candidate_sha = git("rev-parse", "fcf47213")
    m_dispatch_fix_sha = git("rev-parse", "f70da819")
    return {
        "audit_commit": current_sha,
        "records": selected,
        "summaries": summaries,
        "G_parameter_reconstruction": gdn_parameter_reconstruction(),
        "M_parameter_reconstruction": mom_layer_reconstruction(),
        "recorded_parameter_claims": {
            "G_old_fineweb_smoke": load_summary("gdn_340_fineweb_smoke").get("parameters"),
            "state_moe_fp64_smoke": load_summary("state_moe_fineweb_smoke_fp64_scale01").get("parameters"),
            "state_moe_bf16_smoke": load_summary("state_moe_fineweb_smoke_9b5a3f07").get("parameters"),
            "G_config_reconstruction": gdn_parameter_reconstruction()["reconstructed_total_parameters"],
        },
        "precision_and_shapes": {
            "G": {"dtype": "bfloat16", "dk": 64, "dv": 128, "heads": 8, "layers": 24},
            "M": {"dtype": "bfloat16", "dk": 64, "dv": 128, "heads": 8, "experts": 16, "write_topk": 1, "read_topk": 2},
        },
        "sha_checks": {
            "G_manifest_code_sha": manifest["code_sha"],
            "G_formal_summary_code_sha": summaries["G_formal"]["code_sha"],
            "G_candidate_commit_sha": g_source_sha,
            "M_formal_summary_code_sha": summaries["M_formal"]["code_sha"],
            "M_candidate_commit_sha": m_candidate_sha,
            "M_current_dispatch_fix_sha": m_dispatch_fix_sha,
            "current_HEAD": current_sha,
        },
        "validation_ce": {
            "G_exploratory": summaries["G_exploratory"].get("validation_ce"),
            "M_exploratory": summaries["M_exploratory"].get("validation_ce"),
            "G_formal": summaries["G_formal"].get("validation_ce"),
            "M_formal": summaries["M_formal"].get("validation_ce"),
            "status": "missing_independent_validation_ce",
        },
        "findings": [
            "G manifest SHA 9b6a6c2ab388e6922125b6a97f5af29f8976339c differs from formal summary SHA f45015b7.",
            "M formal summary points to fcf47213, while the current backward-compatible dispatch fix is f70da819.",
            "The four 250M CSV rows copied train_ce into val_ce. No independent validation dataset, step, or metric file is recorded.",
            "Historical parameter claims are inconsistent: 399724928 in the old G smoke, 374312960 in the BF16 StateMoE smoke, and 374461184 from the current G config reconstruction. The 250M summaries do not carry a parameter count.",
            "No M1/M2 split is recorded. The committed StateMoEMoM layer has hard write Top-1 and soft read Top-2, with 16 experts.",
            "The exploratory G/M runs used 65,536 global tokens. The formal G/M runs used 131,072 global tokens.",
        ],
    }


def render_markdown(report: dict) -> str:
    g = report["G_parameter_reconstruction"]
    m = report["M_parameter_reconstruction"]
    s = report["sha_checks"]
    lines = [
        "# G/M 250M local audit",
        "",
        f"Audit generated at repository HEAD `{report['audit_commit']}`.",
        "No training or GPU job was started.",
        "",
        "## Reconstructed shapes and parameters",
        "",
        f"- G ordinary GDN uses 24 layers, 8 heads, `dk=64`, `dv=128`, hidden size 1024, and reconstructed total parameters `{g['reconstructed_total_parameters']}`.",
        f"- Recorded parameter claims are inconsistent across historical harnesses: G old FineWeb smoke `{report['recorded_parameter_claims']['G_old_fineweb_smoke']}`, StateMoE BF16 smoke `{report['recorded_parameter_claims']['state_moe_bf16_smoke']}`, and the source-based reconstruction `{report['recorded_parameter_claims']['G_config_reconstruction']}`. The 250M summaries contain no parameter count, so the formal runs cannot be certified against one single exact total.",
        f"- M StateMoEMoM uses 16 experts, hard write Top-1, soft read Top-2, `dk=64`, `dv=128`, and state layout `{m['state_layout']}`.",
        f"- The committed M layer contributes `{m['layer_parameters_from_state_moe_mom_py']}` parameters per layer. A complete M model parameter total is not independently reconstructible from the recorded training harness because its model wrapper and full parameter manifest are absent.",
        "",
        "## Training records",
        "",
        "| run | GPU | global batch tokens | effective tokens | train CE | validation CE field | code SHA |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["records"]:
        summary = report["summaries"]["G_formal" if row["run_id"] == "gdn_340_250M_formal_16gpu" else "M_formal" if row["run_id"] == "mom_340_250M_formal_16gpu" else "G_exploratory" if row["run_id"] == "gdn_340_250M_16gpu" else "M_exploratory"]
        lines.append(f"| `{row['run_id']}` | {summary.get('gpu_count','')} | {summary.get('global_batch_tokens', summary.get('actual_global_batch_tokens',''))} | {summary.get('effective_tokens', summary.get('total_tokens',''))} | {summary.get('last_sampled_train_ce', summary.get('last_train_ce',''))} | `{row['val_ce'] or 'missing'}` | `{summary.get('code_sha','')}` |")
    lines += [
        "",
        "## SHA and validation findings",
        "",
        f"- G manifest SHA is `{s['G_manifest_code_sha']}`, while the formal 250M summary records `{s['G_formal_summary_code_sha']}`.",
        f"- M formal 250M records `{s['M_formal_summary_code_sha']}`. The current graph-mode/backward-compatible dispatch fix is `{s['M_current_dispatch_fix_sha']}`.",
        "- The repository contains no independent validation CE for these runs. The CSV values equal the sampled training CE and must not be treated as validation measurements.",
        "- M1/M2 are absent as separate recorded configurations. The committed layer semantics are write Top-1 and read Top-2.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "python3 iteration/state_moe_gdn_round1/agent_gm/audit_250m.py \\",
        "  --json iteration/state_moe_gdn_round1/runs/gm_250m_audit/audit.json \\",
        "  --markdown iteration/state_moe_gdn_round1/runs/gm_250m_audit/AUDIT.md",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    report = audit_records()
    rendered_json = json.dumps(report, indent=2, sort_keys=True) + "\n"
    rendered_md = render_markdown(report)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered_json)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(rendered_md)
    if not args.json and not args.markdown:
        print(rendered_md)


if __name__ == "__main__":
    main()
