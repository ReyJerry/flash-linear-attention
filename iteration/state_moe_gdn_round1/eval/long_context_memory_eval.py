#!/usr/bin/env python3
"""Section 6 Long-Context Generalization, Associative Memory Probes, and Recurrent Decode Benchmark.

Evaluates any trained G64, G64_opt, S, B, D, or heterogeneous checkpoint on:
1. Chunked streaming length generalization (4K -> 8K / 16K / 32K / 64K) via FLA Cache.
2. Natural-context multi-fact associative recall, distractor interference, and
   key-overwrite probes with optional causal gamma=0 and D->B interventions.
3. Real O(1) single-step recurrent decode latency, throughput, peak HBM, and
   prefill-vs-decode logit parity.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from fla.layers.state_moe_unified import UnifiedStateMoELayer
from fla.models.cache_utils import Cache
from iteration.state_moe_gdn_round1.profiling.diagnose_ckpt_interventions import build_model_from_ckpt


def _percentile(values: list[float], frac: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    pos = (len(s) - 1) * frac
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    w = pos - lo
    return s[lo] * (1.0 - w) + s[hi] * w


@torch.no_grad()
def eval_streaming_length_generalization(
    model: torch.nn.Module,
    val_tokens: np.memmap,
    *,
    eval_lengths: list[int],
    chunk_len: int = 4096,
    max_seqs_per_len: int = 32,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate 4K-trained checkpoints on 4K..64K contexts using exact Cache continuity."""
    model.eval()
    total_val_tokens = len(val_tokens)
    bucket_edges = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
    results: dict[str, Any] = {}

    for seq_len in eval_lengths:
        n_avail = total_val_tokens // seq_len
        n_seqs = min(max_seqs_per_len, n_avail)
        if n_seqs <= 0:
            continue
        n_buckets = len(bucket_edges) - 1
        b_nll = [0.0] * n_buckets
        b_cnt = [0] * n_buckets
        tot_nll = 0.0
        tot_cnt = 0
        per_seq_ce: list[float] = []

        for s_idx in range(n_seqs):
            raw = np.asarray(val_tokens[s_idx * seq_len : (s_idx + 1) * seq_len], dtype=np.int64)
            seq_t = torch.from_numpy(raw).unsqueeze(0).to(device=device)
            cache = Cache()
            prev_last_logit: torch.Tensor | None = None
            seq_nll = 0.0
            seq_tok = 0

            for c0 in range(0, seq_len, chunk_len):
                c1 = min(seq_len, c0 + chunk_len)
                chunk_ids = seq_t[:, c0:c1]
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(input_ids=chunk_ids, past_key_values=cache, use_cache=True)
                    logits = out.logits.float()  # [1, cl, V]

                # Boundary prediction from last token of previous chunk to first token of current chunk
                if prev_last_logit is not None:
                    b_loss = float(F.cross_entropy(prev_last_logit, chunk_ids[:, 0]).item())
                    pos = c0 - 1
                    seq_nll += b_loss
                    seq_tok += 1
                    for bi in range(n_buckets):
                        if bucket_edges[bi] <= pos < bucket_edges[bi + 1]:
                            b_nll[bi] += b_loss
                            b_cnt[bi] += 1
                            break

                if logits.shape[1] > 1:
                    per_tok = F.cross_entropy(
                        logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                        chunk_ids[:, 1:].reshape(-1),
                        reduction="none",
                    )
                    seq_nll += float(per_tok.sum().item())
                    seq_tok += int(per_tok.numel())
                    for bi in range(n_buckets):
                        lo_g = max(c0, bucket_edges[bi])
                        hi_g = min(c1 - 1, bucket_edges[bi + 1])
                        if hi_g > lo_g:
                            sl = per_tok[lo_g - c0 : hi_g - c0]
                            b_nll[bi] += float(sl.sum().item())
                            b_cnt[bi] += int(sl.numel())

                prev_last_logit = logits[:, -1, :].detach()

            tot_nll += seq_nll
            tot_cnt += seq_tok
            per_seq_ce.append(round(seq_nll / max(1, seq_tok), 6))

        buckets = {}
        for bi in range(n_buckets):
            if b_cnt[bi] > 0:
                buckets[f"pos_{bucket_edges[bi] + 1}_{bucket_edges[bi + 1]}"] = round(
                    b_nll[bi] / b_cnt[bi], 5
                )
        mean_ce = tot_nll / max(1, tot_cnt)
        results[f"L{seq_len}"] = {
            "seq_len": seq_len,
            "num_seqs": n_seqs,
            "scored_tokens": tot_cnt,
            "val_ce": round(mean_ce, 5),
            "val_ppl": round(math.exp(min(mean_ce, 20.0)), 3),
            "position_buckets": buckets,
            "per_seq_ce": per_seq_ce,
        }
    return results


@torch.no_grad()
def eval_associative_recall_and_overwrite(
    model: torch.nn.Module,
    val_tokens: np.memmap,
    *,
    context_lengths: list[int],
    num_facts_list: list[int],
    num_trials: int = 32,
    key_len: int = 4,
    val_len: int = 4,
    chunk_len: int = 4096,
    device: torch.device,
    seed: int = 2026,
) -> dict[str, Any]:
    """Natural-text in-context associative recall, multi-fact interference, and overwrite probes.

    Extracts real natural-text distractor blocks and unique multi-token (key, value)
    spans from ``val_tokens`` so pretrained causal LMs exhibit genuine in-context
    copying without external tokenizers.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    n_tok = len(val_tokens)

    def _eval_suffix_logits(seq_ids: list[int], query_start: int) -> torch.Tensor:
        seq_t = torch.tensor(seq_ids, dtype=torch.long, device=device).unsqueeze(0)
        total_len = seq_t.shape[1]
        if total_len <= chunk_len:
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(input_ids=seq_t, use_cache=False).logits.float()
            return logits[:, query_start - 1 : -1, :]
        cache = Cache()
        collected = []
        prev_last: torch.Tensor | None = None
        for c0 in range(0, total_len, chunk_len):
            c1 = min(total_len, c0 + chunk_len)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = model(input_ids=seq_t[:, c0:c1], past_key_values=cache, use_cache=True).logits.float()
            if prev_last is not None:
                pos = c0 - 1
                if query_start - 1 <= pos < total_len - 1:
                    collected.append(prev_last.unsqueeze(1))
            lo_pos = max(c0, query_start - 1)
            hi_pos = min(c1 - 1, total_len - 1)
            if hi_pos > lo_pos:
                collected.append(lg[:, lo_pos - c0 : hi_pos - c0, :])
            prev_last = lg[:, -1, :].detach()
        return torch.cat(collected, dim=1)

    def _sample_unique_spans(count: int, span_len: int) -> list[list[int]]:
        spans: list[list[int]] = []
        seen: set[tuple[int, ...]] = set()
        while len(spans) < count:
            pos = int(rng.integers(0, max(1, n_tok - span_len - 1)))
            sp = [int(x) for x in val_tokens[pos : pos + span_len]]
            key_tup = tuple(sp)
            if len(set(sp)) >= max(2, span_len - 1) and key_tup not in seen:
                seen.add(key_tup)
                spans.append(sp)
        return spans

    recall_results: dict[str, Any] = {}
    for ctx_len in context_lengths:
        for n_facts in num_facts_list:
            nlls: list[float] = []
            acc1: list[float] = []
            acc5: list[float] = []
            for _ in range(num_trials):
                keys = _sample_unique_spans(n_facts, key_len)
                vals = _sample_unique_spans(n_facts, val_len)
                bg_start = int(rng.integers(0, max(1, n_tok - ctx_len - 64)))
                bg = [int(x) for x in val_tokens[bg_start : bg_start + ctx_len]]
                # Insert facts evenly across the first 75% of the context
                seq = list(bg)
                stride = max(key_len + val_len + 4, (int(ctx_len * 0.75)) // max(1, n_facts))
                for fi in range(n_facts):
                    ins = min(len(seq) - (key_len + val_len + 1), fi * stride + 8)
                    seq[ins : ins + key_len + val_len] = keys[fi] + vals[fi]
                q_idx = int(rng.integers(0, n_facts))
                q_key, q_val = keys[q_idx], vals[q_idx]
                query_start = len(seq) + key_len
                seq_full = seq + q_key + q_val
                lg = _eval_suffix_logits(seq_full, query_start)  # [1, val_len, V]
                tgt = torch.tensor(q_val, dtype=torch.long, device=device)
                loss_t = float(F.cross_entropy(lg[0], tgt).item())
                top5 = torch.topk(lg[0], k=5, dim=-1).indices
                nlls.append(loss_t)
                acc1.append(float((top5[:, 0] == tgt).float().mean().item()))
                acc5.append(float((top5 == tgt.unsqueeze(-1)).any(dim=-1).float().mean().item()))
            recall_results[f"L{ctx_len}_F{n_facts}"] = {
                "mean_nll": round(statistics.mean(nlls), 5),
                "top1_acc": round(statistics.mean(acc1), 4),
                "top5_acc": round(statistics.mean(acc5), 4),
                "trials": num_trials,
            }

    # Key-overwrite probe (old_val early -> new_val mid-context -> query at end)
    overwrite_results: dict[str, Any] = {}
    for ctx_len in context_lengths:
        new_nlls: list[float] = []
        old_nlls: list[float] = []
        prefer_new: list[float] = []
        for _ in range(num_trials):
            k_span = _sample_unique_spans(1, key_len)[0]
            old_v, new_v = _sample_unique_spans(2, val_len)
            bg_start = int(rng.integers(0, max(1, n_tok - ctx_len - 64)))
            seq = [int(x) for x in val_tokens[bg_start : bg_start + ctx_len]]
            p1 = max(8, ctx_len // 8)
            p2 = max(p1 + key_len + val_len + 16, ctx_len // 2)
            seq[p1 : p1 + key_len + val_len] = k_span + old_v
            seq[p2 : p2 + key_len + val_len] = k_span + new_v
            query_start = len(seq) + key_len
            lg_new = _eval_suffix_logits(seq + k_span + new_v, query_start)
            lg_old = _eval_suffix_logits(seq + k_span + old_v, query_start)
            nll_new = float(F.cross_entropy(lg_new[0], torch.tensor(new_v, dtype=torch.long, device=device)).item())
            nll_old = float(F.cross_entropy(lg_old[0], torch.tensor(old_v, dtype=torch.long, device=device)).item())
            new_nlls.append(nll_new)
            old_nlls.append(nll_old)
            prefer_new.append(1.0 if nll_new < nll_old else 0.0)
        overwrite_results[f"L{ctx_len}"] = {
            "new_val_nll": round(statistics.mean(new_nlls), 5),
            "old_val_nll": round(statistics.mean(old_nlls), 5),
            "prefer_new_rate": round(statistics.mean(prefer_new), 4),
            "trials": num_trials,
        }

    return {"associative_recall": recall_results, "key_overwrite": overwrite_results}


@torch.no_grad()
def benchmark_recurrent_decode_and_parity(
    model: torch.nn.Module,
    val_tokens: np.memmap,
    *,
    prefill_len: int = 256,
    decode_steps: int = 64,
    batch_sizes: list[int],
    device: torch.device,
) -> dict[str, Any]:
    """Measure O(1) single-step recurrent decode latency, HBM, and prefill/decode parity."""
    model.eval()
    # 1. Exact prefill + decode parity check on B=1, total_len = prefill_len + 16
    parity_steps = 16
    total_p = prefill_len + parity_steps
    seq = torch.from_numpy(np.asarray(val_tokens[:total_p], dtype=np.int64)).unsqueeze(0).to(device=device)
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        full_logits = model(input_ids=seq, use_cache=False).logits.float()
        cache = Cache()
        pre_logits = model(input_ids=seq[:, :prefill_len], past_key_values=cache, use_cache=True).logits.float()
        dec_list = []
        for t in range(prefill_len, total_p):
            step_lg = model(input_ids=seq[:, t : t + 1], past_key_values=cache, use_cache=True).logits.float()
            dec_list.append(step_lg)
    dec_logits = torch.cat([pre_logits, *dec_list], dim=1)
    diff_all = (full_logits - dec_logits).abs()
    diff_dec = (full_logits[:, prefill_len:] - dec_logits[:, prefill_len:]).abs()
    top1_agree = float(
        (full_logits[:, prefill_len:].argmax(dim=-1) == dec_logits[:, prefill_len:].argmax(dim=-1))
        .float()
        .mean()
        .item()
    )
    parity = {
        "prefill_len": prefill_len,
        "decode_steps": parity_steps,
        "max_abs_diff_all": round(float(diff_all.max().item()), 5),
        "max_abs_diff_decode": round(float(diff_dec.max().item()), 5),
        "mean_abs_diff_decode": round(float(diff_dec.mean().item()), 6),
        "top1_token_agreement": round(top1_agree, 4),
    }

    # 2. Decode throughput and HBM microbenchmark
    bench: dict[str, Any] = {}
    for bs in batch_sizes:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        rows = [
            np.asarray(val_tokens[i * (prefill_len + decode_steps) : (i + 1) * (prefill_len + decode_steps)], dtype=np.int64)
            for i in range(bs)
        ]
        x = torch.from_numpy(np.stack(rows, axis=0)).to(device=device)
        cache = Cache()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_pre0 = time.perf_counter()
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            model(input_ids=x[:, :prefill_len], past_key_values=cache, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        step_ms: list[float] = []
        for s in range(decode_steps):
            tok = x[:, prefill_len + s : prefill_len + s + 1]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                model(input_ids=tok, past_key_values=cache, use_cache=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
        steady = step_ms[min(8, len(step_ms) // 4) :]
        p50 = _percentile(steady, 0.50)
        p90 = _percentile(steady, 0.90)
        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0**3) if device.type == "cuda" else 0.0
        peak_res = torch.cuda.max_memory_reserved(device) / (1024.0**3) if device.type == "cuda" else 0.0
        bench[f"B{bs}"] = {
            "batch_size": bs,
            "prefill_len": prefill_len,
            "prefill_ms": round(prefill_ms, 2),
            "decode_p50_ms": round(p50, 3),
            "decode_p90_ms": round(p90, 3),
            "decode_tok_per_s_p50": round((bs * 1000.0) / max(p50, 1e-6), 1),
            "peak_allocated_gib": round(peak_alloc, 3),
            "peak_reserved_gib": round(peak_res, 3),
        }
    return {"parity": parity, "decode_bench": bench}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--candidate", type=str, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("/mnt/cephfs/akseli/state_moe_cache"))
    parser.add_argument("--eval-lengths", type=str, default="4096,8192,16384,32768")
    parser.add_argument("--max-seqs-per-len", type=int, default=16)
    parser.add_argument("--chunk-len", type=int, default=4096)
    parser.add_argument("--probe-lengths", type=str, default="1024,4096,8192")
    parser.add_argument("--probe-facts", type=str, default="4,16")
    parser.add_argument("--probe-trials", type=int, default=24)
    parser.add_argument("--decode-batches", type=str, default="1,8")
    parser.add_argument("--decode-prefill-len", type=int, default=256)
    parser.add_argument("--decode-steps", type=int, default=48)
    parser.add_argument("--gamma0", action="store_true", help="Zero all dynamic gammas for causal long-context intervention")
    parser.add_argument("--ep-gate0", action="store_true", help="Zero all Dual-Stream SSE-D episodic gates for causal long-context intervention")
    parser.add_argument("--d-to-b", type=int, default=0, help="If >0, swap D layers to B with refresh_interval=M")
    parser.add_argument("--skip-length-gen", action="store_true")
    parser.add_argument("--skip-probes", action="store_true")
    parser.add_argument("--skip-decode", action="store_true")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((args.cache_dir / "manifest.json").read_text(encoding="utf-8"))
    val_tokens = np.memmap(manifest["val"]["path"], dtype=np.uint16, mode="r")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model_from_ckpt(ckpt, candidate_override=args.candidate, ckpt_path=args.ckpt).to(device=device)

    if args.gamma0:
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, UnifiedStateMoELayer) and hasattr(m, "gamma") and m.gamma is not None:
                    m.gamma.zero_()
    if args.ep_gate0:
        for m in model.modules():
            if isinstance(m, UnifiedStateMoELayer) and getattr(m, "parallel_gdn_stream", False):
                m._override_ep_gate_zero = True
    if args.d_to_b > 0:
        for m in model.modules():
            if isinstance(m, UnifiedStateMoELayer) and m.arch_mode == "d":
                m._override_arch_mode = "b"
                m._override_refresh_interval = int(args.d_to_b)

    report: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "candidate": args.candidate or ckpt.get("config", {}).get("candidate"),
        "next_step": ckpt.get("next_step"),
        "effective_tokens": ckpt.get("effective_tokens"),
        "intervention": {"gamma0": args.gamma0, "ep_gate0": args.ep_gate0, "d_to_b": args.d_to_b},
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    if not args.skip_length_gen:
        lengths = [int(x) for x in args.eval_lengths.split(",") if x.strip()]
        report["length_generalization"] = eval_streaming_length_generalization(
            model,
            val_tokens,
            eval_lengths=lengths,
            chunk_len=args.chunk_len,
            max_seqs_per_len=args.max_seqs_per_len,
            device=device,
        )
    if not args.skip_probes:
        p_lens = [int(x) for x in args.probe_lengths.split(",") if x.strip()]
        p_facts = [int(x) for x in args.probe_facts.split(",") if x.strip()]
        report["memory_probes"] = eval_associative_recall_and_overwrite(
            model,
            val_tokens,
            context_lengths=p_lens,
            num_facts_list=p_facts,
            num_trials=args.probe_trials,
            chunk_len=args.chunk_len,
            device=device,
        )
    if not args.skip_decode:
        batches = [int(x) for x in args.decode_batches.split(",") if x.strip()]
        report["recurrent_decode"] = benchmark_recurrent_decode_and_parity(
            model,
            val_tokens,
            prefill_len=args.decode_prefill_len,
            decode_steps=args.decode_steps,
            batch_sizes=batches,
            device=device,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"=== LONG-CONTEXT & DECODE EVAL: {args.ckpt.name} ===")
    if "length_generalization" in report:
        print("  length_gen:", {k: v["val_ce"] for k, v in report["length_generalization"].items()})
    if "memory_probes" in report:
        print("  recall_top1:", {k: v["top1_acc"] for k, v in report["memory_probes"]["associative_recall"].items()})
        print("  overwrite_pref_new:", {k: v["prefer_new_rate"] for k, v in report["memory_probes"]["key_overwrite"].items()})
    if "recurrent_decode" in report:
        print("  decode_parity:", report["recurrent_decode"]["parity"])
        print("  decode_bench:", report["recurrent_decode"]["decode_bench"])


if __name__ == "__main__":
    main()
