#!/usr/bin/env python3
"""Reproducible, source-only fairness audit for the Round 1 candidates.

The audit intentionally avoids importing FLA or launching a model.  It reads
the current layer source and committed run metadata, records hashes, and
emits a JSON evidence bundle plus a Markdown report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent

SOURCES = {
    "G": "fla/layers/gated_deltanet.py",
    "M": "fla/layers/state_moe_mom.py",
    "S": "fla/layers/state_moe_static.py",
    "B": "fla/layers/state_moe_boundary.py",
    "D": "fla/layers/state_moe_exact.py",
}

RUNS = {
    "G": "iteration/state_moe_gdn_round1/runs/gdn_340_250M_formal_16gpu/summary.json",
    "M": "iteration/state_moe_gdn_round1/runs/mom_340_250M_formal_16gpu/summary.json",
    "S": "iteration/state_moe_gdn_round1/runs/s_static_clean_340M_bf16_shortconv_r3/summary.json",
    "B": "iteration/state_moe_gdn_round1/runs/b_boundary_full_sequence_h20/summary.json",
    "D": "iteration/state_moe_gdn_round1/runs/d_exact_streaming_state_history_20261205/raw_results.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def source_facts(name: str, text: str) -> dict[str, object]:
    def has(pattern: str) -> bool:
        return re.search(pattern, text, re.MULTILINE) is not None

    if name == "G":
        return {
            "projection": "q_proj/key_dim, k_proj/key_dim, v_proj/value_dim",
            "qkv_bias": False,
            "shortconv": "q=key_dim, k=key_dim, v=value_dim, activation=silu, conv_size=4 default",
            "decay": "a_proj passed to official GDN kernel with A_log and dt_bias",
            "beta": "b_proj passed to official GDN kernel, sigmoid in kernel",
            "A_log": "uniform A in [0,16], log(A), no weight decay",
            "dt_bias": "inverse-softplus of log-uniform dt in [1e-3,1e-1], no weight decay",
            "initialization": "q/k/v/a/b/g/o Linear layers use module defaults in this layer; A_log/dt_bias use the explicit GDN ranges above",
            "output": "FusedRMSNormGated(swish) plus g_proj when use_gate=True, then o_proj",
            "residual_scale": "no layer-local residual_scale multiplier",
            "routing": "ordinary GDN, no expert routing",
            "dims": "formal record omits dimensions; agent audit reconstructs H=8, dk=64, dv=128",
            "checks": {"has_A_log": has(r"self\.A_log"), "has_dt_bias": has(r"self\.dt_bias")},
        }
    if name == "M":
        return {
            "projection": "q_proj/key_dim, k_proj/key_dim, v_proj/value_dim",
            "qkv_bias": False,
            "shortconv": "q=key_dim, k=key_dim, v=value_dim, activation=silu, conv_size=4 default",
            "decay": "-exp(A_log) * softplus(a_proj + dt_bias), FP32 gate arithmetic",
            "beta": "sigmoid(b_proj), FP32 gate arithmetic",
            "A_log": "uniform A in [0,16], log(A), no weight decay",
            "dt_bias": "inverse-softplus of log-uniform dt in [1e-3,1e-1], no weight decay",
            "initialization": "q/k/v/router/a/b/g/o Linear layers use module defaults; A_log/dt_bias use the explicit GDN ranges above",
            "output": "FusedRMSNormGated(swish) plus g_proj when use_gate=True, then o_proj",
            "residual_scale": "output multiplied by residual_scale, default 1.0",
            "routing": "shared router, write Top-1, read Top-2, E=16",
            "dims": "H=8, dk=64, dv=128",
            "checks": {"has_A_log": has(r"self\.A_log"), "has_dt_bias": has(r"self\.dt_bias")},
        }
    if name == "S":
        return {
            "projection": "q_proj/key_dim, k_proj/key_dim, v_proj/projected_value_dim",
            "qkv_bias": False,
            "shortconv": "q=key_dim, k=key_dim, v=projected_value_dim, activation=silu, conv_size=4 default",
            "decay": "-softplus(a_proj - 4.0), no A_log or dt_bias",
            "beta": "sigmoid(b_proj) multiplied by continuous selected write_gate",
            "A_log": "absent",
            "dt_bias": "absent",
            "initialization": "q/k/v/a/b/o Xavier uniform with gain 2^-2.5; route tables normal with std=dk^-0.5",
            "output": "FusedRMSNormGated(swish) plus g_proj when use_gate=True, then o_proj",
            "residual_scale": "output multiplied by residual_scale, default 1.0",
            "routing": "independent write/read route keys, write Top-1, read Top-2, E=16",
            "dims": "H=8, dk=64, dv=128",
            "checks": {"has_A_log": has(r"self\.A_log"), "has_dt_bias": has(r"self\.dt_bias")},
        }
    if name == "B":
        return {
            "projection": "q_proj/key_dim, k_proj/key_dim, v_proj/value_dim",
            "qkv_bias": False,
            "shortconv": "q=key_dim, k=key_dim, v=value_dim, activation=silu, conv_size=4 default",
            "decay": "-softplus(a_proj - 4.0), no A_log or dt_bias",
            "beta": "sigmoid(b_proj - 4.0)",
            "A_log": "absent",
            "dt_bias": "absent",
            "initialization": "q/k/v/a/b/o Linear layers use module defaults; route_keys/index_proj use module-default normal; gamma_proj weight=0 and bias=inv-softplus(0.25)",
            "output": "FusedRMSNormGated(swish) plus g_proj when use_gate=True, then o_proj",
            "residual_scale": "output multiplied by residual_scale, default 1.0",
            "routing": "boundary index routing, index_dim=4, read Top-2, E=16; write Top-1 is operator convention and is not explicit in the run config",
            "dims": "H=8, dk=64, dv=128",
            "checks": {"has_A_log": has(r"self\.A_log"), "has_dt_bias": has(r"self\.dt_bias")},
        }
    return {
        "projection": "qk_proj/2*key_dim combined projection, v_proj/projected_value_dim",
        "qkv_bias": False,
        "shortconv": "disabled by default; optional custom depthwise q/k/v convolution",
        "decay": "-softplus(decay_proj), no A_log or dt_bias",
        "beta": "sigmoid(beta_proj)",
        "A_log": "absent",
        "dt_bias": "absent",
        "initialization": "qk/v/beta/decay/o/g Xavier uniform; address/index normal with std=dk^-0.5; gamma initialized to 0.1",
        "output": "LayerNorm(value_dim), optional g_proj with silu, then o_proj",
        "residual_scale": "no layer-local residual_scale multiplier",
        "routing": "exact projected state routing, E=16, index_dim=4, read Top-2; one write event per token",
        "dims": "H=8, dk=64, dv=128",
        "checks": {"has_A_log": has(r"self\.A_log"), "has_dt_bias": has(r"self\.dt_bias")},
    }


def load_run(path: Path) -> dict[str, object]:
    with path.open() as handle:
        return json.load(handle)


def training_facts(name: str, data: dict[str, object]) -> dict[str, object]:
    if name in {"G", "M"}:
        return {
            "status": data.get("status"),
            "code_sha": data.get("code_sha"),
            "gpu_count": data.get("gpu_count"),
            "global_batch_tokens": data.get("global_batch_tokens"),
            "effective_tokens": data.get("effective_tokens"),
            "train_ce": data.get("last_sampled_train_ce"),
            "validation_ce": data.get("validation_ce"),
            "dtype": data.get("dtype"),
            "training_evidence": "250M-token formal screening point",
        }
    if name == "S":
        return {
            "status": data.get("status"),
            "code_sha": data.get("code_sha"),
            "gpu_count": data.get("gpu_count"),
            "global_batch_tokens": data.get("global_batch_tokens"),
            "effective_tokens": data.get("effective_tokens"),
            "train_ce": data.get("last_train_ce"),
            "validation_ce": data.get("validation_ce"),
            "dtype": data.get("dtype"),
            "training_evidence": "50-step smoke, 6.55M tokens",
        }
    return {
        "status": data.get("status") or data.get("benchmark", {}).get("state"),
        "code_sha": data.get("code_sha") or data.get("base_commit"),
        "gpu_count": None,
        "global_batch_tokens": None,
        "effective_tokens": None,
        "train_ce": None,
        "validation_ce": None,
        "dtype": data.get("dtype") or data.get("precision"),
        "training_evidence": "operator correctness/benchmark only; no training loss",
    }


def build_evidence() -> dict[str, object]:
    candidates = {}
    for name, rel in SOURCES.items():
        path = ROOT / rel
        candidates[name] = {
            "source_path": rel,
            "source_sha256": sha256(path),
            "source": source_facts(name, path.read_text()),
        }
        run_path = ROOT / RUNS[name]
        run = load_run(run_path)
        candidates[name]["run_path"] = RUNS[name]
        candidates[name]["run_sha256"] = sha256(run_path)
        candidates[name]["run"] = training_facts(name, run)

    return {
        "audit": "Round 1 public fairness audit",
        "repository": str(ROOT),
        "git_head": git("rev-parse", "HEAD"),
        "git_branch": git("branch", "--show-current"),
        "git_status_clean": not bool(git("status", "--porcelain")),
        "generated_from": "source files and committed run metadata only",
        "candidates": candidates,
        "direct_loss_comparison": {
            "currently_permitted": [],
            "reason": "No pair has both a uniform backbone contract and independent validation CE recorded in committed evidence.",
        },
    }


def report(evidence: dict[str, object]) -> str:
    c = evidence["candidates"]
    lines = [
        "# G/M/S/B/D 公共公平性审计",
        "",
        f"审计基于仓库 `{evidence['git_head']}`，分支 `{evidence['git_branch']}`。",
        "脚本只读取当前层源码和已提交 run 元数据，没有导入模型、启动 GPU 任务或修改算子代码。",
        "",
        "## 结论",
        "",
        "当前没有一对候选同时满足统一 backbone 契约、相同训练证据和独立 validation CE，因此不能把已有 train CE 或 smoke CE 作为 G/M/S/B/D 的直接架构排序依据。",
        "G/M 的 250M 记录可以作为同批次训练观察点，但两者没有独立 validation CE，且 M 的记录 SHA `fcf47213` 早于当前 backward dispatch 修复 `f70da819`。",
        "S 只有 50-step、6.55M-token smoke。B/D 没有训练 loss，只有算子正确性或性能证据。",
        "",
        "## 实际层级契约",
        "",
        "| 候选 | Q/K/V projection | ShortConv | decay / beta | A_log / dt_bias | 初始化 | output gate / norm | residual scale | State budget |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in "GMSBD":
        s = c[name]["source"]
        lines.append(f"| {name} | {s['projection']} | {s['shortconv']} | {s['decay']} / {s['beta']} | {s['A_log']} / {s['dt_bias']} | {s['initialization']} | {s['output']} | {s['residual_scale']} | {s['routing']}; {s['dims']} |")

    lines += [
        "",
        "## 训练证据与 provenance",
        "",
        "| 候选 | 证据 | code SHA | global batch | effective tokens | train CE | validation CE | GPU |",
        "|---|---|---|---:|---:|---:|---|---:|",
    ]
    for name in "GMSBD":
        r = c[name]["run"]
        lines.append(f"| {name} | {r['training_evidence']} | `{r['code_sha'] or 'missing'}` | {r['global_batch_tokens'] or 'missing'} | {r['effective_tokens'] or 'missing'} | {r['train_ce'] if r['train_ce'] is not None else 'missing'} | {r['validation_ce'] if r['validation_ce'] is not None else 'missing'} | {r['gpu_count'] or 'missing'} |")

    lines += [
        "",
        "## 会破坏直接 loss 比较的差异",
        "",
        "1. **Decay / beta 参数化不同。** G/M 使用 `A_log` 与 `dt_bias` 的官方 GDN 形式。S/B 使用 `-softplus(proj - 4)`，S 还把 beta 乘以连续 write gate。D 使用独立的 `decay_proj` 和 `beta_proj`。这会改变初始记忆时间常数和写入强度。",
        "2. **初始化不同。** S 显式使用 Xavier gain `2^-2.5`，B 的 gamma 从 `softplus^-1(0.25)` 开始，D 使用 Xavier uniform 和固定 gamma=0.1，G/M 的 projection 和 router 大多保留 Linear 默认初始化。相同 seed 不能消除这些初始分布差异。",
        "3. **输出变换不同。** G/M/S/B 默认是 gated RMSNorm with swish。D 是 LayerNorm，再使用可选的 SiLU output gate。D 还没有层级 residual scale 字段。",
        "4. **ShortConv 口径不同。** G/M/S/B 的设计和 S smoke 启用了 q/k/v ShortConv，D 默认关闭。D 的可选卷积实现也不是同一个 `ShortConvolution` 类。",
        "5. **Projection 组织不同。** G/M/S/B 是独立 q/k/v 线性层。D 把 q/k 合并成一个 `qk_proj`，并使用另一套 beta/decay 投影。参数量和初始化路径需要单独对齐后才能比较。",
        "6. **训练覆盖不同。** G/M 各有 249,954,304 effective tokens，S 只有 6,553,600 tokens，B/D 没有训练 loss。不同训练长度、GPU 数、吞吐和编译开销不能混入架构质量结论。",
        "7. **Validation CE 缺失。** G/M 正式记录和 S smoke 的 `validation_ce` 均为空。已有 G/M CSV 的旧值已被审计清空，不能用 train CE 代替 held-out CE。",
        "8. **Code SHA provenance 不完整。** G/M 250M 记录绑定旧 SHA，S smoke 的 clean-source manifest 绑定 `f70da819`，当前仓库 HEAD 是更晚的整合提交。B/D 是当前候选的算子 benchmark，不能推断对应 full-model loss。",
        "",
        "## 公平比较所需的最低修复",
        "",
        "- 为 G/M/S/B/D 固定一份共同的 q/k/v projection、ShortConv、norm、output gate、residual scale 和 decay/beta 初始化契约，并在每个 run summary 中记录实际参数计数。",
        "- 明确 G 的普通 GDN `dk=128` 控制与 `dk=64` 控制，不能把 `dk=64` G 结果直接标成唯一普通 GDN 基线。",
        "- 给所有进入 loss 矩阵的候选记录同一数据顺序、seed、global batch、LR schedule、effective tokens、code SHA 和独立 validation CE。",
        "- 在 B/D 完成 formal training gate 前，只报告算子正确性、端到端 benchmark 和显存，不报告架构 loss 优劣。",
        "",
        "## 可追溯输入",
        "",
    ]
    for name in "GMSBD":
        lines.append(f"- {name}: source `{c[name]['source_path']}` SHA256 `{c[name]['source_sha256']}`; run `{c[name]['run_path']}` SHA256 `{c[name]['run_sha256']}`")
    lines += [
        "",
        "重跑命令：`python3 iteration/state_moe_gdn_round1/agent_audit/fairness_audit.py`。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    evidence = build_evidence()
    (args.output_dir / "fairness_audit.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
    (args.output_dir / "FAIRNESS_AUDIT.md").write_text(report(evidence))
    print(json.dumps({"git_head": evidence["git_head"], "output_dir": str(args.output_dir), "git_status_clean": evidence["git_status_clean"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
