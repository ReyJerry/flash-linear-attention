#!/usr/bin/env python3
"""Paper-grade offline evaluation suite for State MoE Pure Linear & 1:1 SWA Hybrid models.

Runs 100% offline against pre-staged Ceph caches (/mnt/cephfs/akseli/eval/ and
/mnt/cephfs/akseli/state_moe_cache*) with fixed deterministic seeds, saving full
per-item raw records for paired bootstrap 95% confidence intervals.

Supported --tasks (comma-separated):
  - lm          : Primary Val CE, Confirmatory Val CE, WikiText-2 PPL, LAMBADA-OpenAI (PPL + Acc)
  - downstream  : Zero-shot MCQA (HellaSwag, PIQA, ARC-Easy, ARC-Challenge, WinoGrande, OBQA, BoolQ)
  - memory      : True Autoregressive MQAR (first-tok, TF full EM, AR free-gen EM),
                  Beyond-SWA-Window distance sweep (d=512..6144), and Key Overwrite (AR new EM + old intrusion)
  - ruler       : Real RULER (niah_single_1/2/3, niah_multikey_1/2, vt across 1K..32K) + Based (FDA/SWDE)
  - long_gen    : Streaming length generalization (4K -> 8K/16K/32K/64K) on state_moe_cache_long64k
  - decode      : O(1) recurrent decode latency/HBM + exact State Cache vs SWA KV Cache byte breakdown

Supports causal interventions (--gamma0, --d-to-b M, --shuffle-expert) on any task.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F

from fla.layers.attn import Attention as SWAAttention
from fla.layers.ds_state_moe import DSStateMoELayer
from fla.layers.state_moe_unified import UnifiedStateMoELayer
from fla.models.cache_utils import Cache
from iteration.state_moe_gdn_round1.eval.long_context_memory_eval import (
    benchmark_recurrent_decode_and_parity,
    eval_streaming_length_generalization,
)
from iteration.state_moe_gdn_round1.profiling.diagnose_ckpt_interventions import (
    build_model_from_ckpt,
    eval_val_ce,
)


def _load_arrow_split(pattern: str) -> list[dict[str, Any]]:
    """Load an offline HuggingFace Arrow file directly via datasets.Dataset.from_file."""
    from datasets import Dataset

    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Offline Arrow split not found: {pattern}")
    ds = Dataset.from_file(matches[0])
    return [ds[i] for i in range(len(ds))]


def _load_tokenizer(tokenizer_root: Path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_root), local_files_only=True)
    return tok


@torch.no_grad()
def _score_logprob_continuation(
    model: torch.nn.Module,
    ctx_ids: list[int],
    cont_ids: list[int],
    *,
    max_len: int = 4096,
    device: torch.device,
) -> tuple[float, int, bool]:
    """Compute exact FP32 sum log-prob of continuation tokens given context, plus greedy exact match."""
    if not cont_ids:
        return 0.0, 0, True
    if len(ctx_ids) + len(cont_ids) > max_len:
        ctx_ids = ctx_ids[-(max_len - len(cont_ids)) :]
    if not ctx_ids:
        ctx_ids = [1]
    full = ctx_ids + cont_ids
    inp = torch.tensor(full, dtype=torch.long, device=device).unsqueeze(0)
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits = model(input_ids=inp, use_cache=False).logits.float()
    c_len = len(ctx_ids)
    m_len = len(cont_ids)
    pred_logits = logits[0, c_len - 1 : c_len - 1 + m_len, :]
    target = inp[0, c_len : c_len + m_len]
    log_probs = F.log_softmax(pred_logits, dim=-1)
    tok_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    greedy_exact = bool((pred_logits.argmax(dim=-1) == target).all().item())
    return float(tok_lp.sum().item()), m_len, greedy_exact


@torch.no_grad()
def _greedy_generate_cached(
    model: torch.nn.Module,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    chunk_len: int = 4096,
    device: torch.device,
) -> tuple[list[int], torch.Tensor]:
    """True autoregressive greedy generation via exact FLA Cache (returns generated ids + first-token logits)."""
    seq_t = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    total_len = seq_t.shape[1]
    cache = Cache()
    last_logits = None
    for c0 in range(0, total_len, chunk_len):
        c1 = min(total_len, c0 + chunk_len)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(input_ids=seq_t[:, c0:c1], past_key_values=cache, use_cache=True)
            last_logits = out.logits[:, -1, :].float()
    first_logits = last_logits
    gen: list[int] = []
    cur_logits = last_logits
    for _ in range(max_new_tokens):
        nxt = int(cur_logits.argmax(dim=-1).item())
        gen.append(nxt)
        if len(gen) >= max_new_tokens:
            break
        tok_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(input_ids=tok_t, past_key_values=cache, use_cache=True)
            cur_logits = out.logits[:, -1, :].float()
    return gen, first_logits


@torch.no_grad()
def eval_wikitext2_and_lambada(
    model: torch.nn.Module,
    tokenizer,
    *,
    eval_root: Path,
    lambada_limit: int = 1000,
    chunk_len: int = 4096,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate WikiText-2 test PPL (streaming) and LAMBADA-OpenAI test PPL & last-word accuracy."""
    model.eval()
    hf_ds = eval_root / "huggingface" / "datasets"

    # 1. WikiText-2 document-level test PPL
    wt_rows = _load_arrow_split(
        str(hf_ds / "EleutherAI___wikitext_document_level/wikitext-2-raw-v1/*/*/wikitext_document_level-test.arrow")
    )
    wt_text = "\n\n".join(r["page"] for r in wt_rows if r.get("page"))
    wt_ids = tokenizer.encode(wt_text, add_special_tokens=False)
    wt_nll = 0.0
    wt_cnt = 0
    cache = Cache()
    prev_last: torch.Tensor | None = None
    seq_t = torch.tensor(wt_ids, dtype=torch.long, device=device).unsqueeze(0)
    for c0 in range(0, seq_t.shape[1], chunk_len):
        c1 = min(seq_t.shape[1], c0 + chunk_len)
        ch = seq_t[:, c0:c1]
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lg = model(input_ids=ch, past_key_values=cache, use_cache=True).logits.float()
        if prev_last is not None:
            wt_nll += float(F.cross_entropy(prev_last, ch[:, 0]).item())
            wt_cnt += 1
        if lg.shape[1] > 1:
            per = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), ch[:, 1:].reshape(-1), reduction="sum")
            wt_nll += float(per.item())
            wt_cnt += int(ch.shape[1] - 1)
        prev_last = lg[:, -1, :].detach()
    wt_ce = wt_nll / max(1, wt_cnt)

    # 2. LAMBADA-OpenAI test (last word exact match + PPL)
    lam_rows = _load_arrow_split(str(hf_ds / "EleutherAI___lambada_openai/default/*/*/lambada_openai-test.arrow"))
    if lambada_limit > 0:
        lam_rows = lam_rows[:lambada_limit]
    lam_nll_sum = 0.0
    lam_tok_sum = 0
    lam_correct: list[int] = []
    lam_item_nll: list[float] = []
    for row in lam_rows:
        txt = row["text"].strip()
        parts = txt.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        ctx_str, target_word = parts[0], " " + parts[1]
        ctx_ids = tokenizer.encode(ctx_str, add_special_tokens=True)
        full_ids = tokenizer.encode(ctx_str + target_word, add_special_tokens=True)
        cont_ids = full_ids[len(ctx_ids) :]
        if not cont_ids:
            cont_ids = tokenizer.encode(target_word, add_special_tokens=False)
        lp, n_t, exact = _score_logprob_continuation(model, ctx_ids, cont_ids, device=device)
        lam_nll_sum += -lp
        lam_tok_sum += n_t
        lam_correct.append(1 if exact else 0)
        lam_item_nll.append(round(-lp, 5))
    lam_ce = lam_nll_sum / max(1, len(lam_correct))
    return {
        "wikitext2": {
            "ce": round(wt_ce, 5),
            "ppl": round(math.exp(min(wt_ce, 20.0)), 3),
            "scored_tokens": wt_cnt,
        },
        "lambada_openai": {
            "n_items": len(lam_correct),
            "word_acc": round(sum(lam_correct) / max(1, len(lam_correct)), 5),
            "word_ppl": round(math.exp(min(lam_ce, 20.0)), 3),
            "tok_ppl": round(math.exp(min(lam_nll_sum / max(1, lam_tok_sum), 20.0)), 3),
            "per_item_correct": lam_correct,
        },
    }


@torch.no_grad()
def eval_downstream_mcqa(
    model: torch.nn.Module,
    tokenizer,
    *,
    eval_root: Path,
    max_per_task: int = 500,
    device: torch.device,
) -> dict[str, Any]:
    """Offline zero-shot commonsense MCQA matching lm-eval / GDN2 protocol."""
    model.eval()
    hf_ds = eval_root / "huggingface" / "datasets"
    results: dict[str, Any] = {}

    def _run_mc(task_name: str, items: list[tuple[str, list[str], int]], norm_by_char: bool = True) -> None:
        if max_per_task > 0:
            items = items[:max_per_task]
        acc_raw_list: list[int] = []
        acc_norm_list: list[int] = []
        for ctx_str, choices, gold in items:
            ctx_ids = tokenizer.encode(ctx_str, add_special_tokens=True)
            raw_scores = []
            norm_scores = []
            for ch in choices:
                ch_str = ch if ch.startswith(" ") else (" " + ch)
                full_ids = tokenizer.encode(ctx_str + ch_str, add_special_tokens=True)
                cont_ids = full_ids[len(ctx_ids) :]
                if not cont_ids:
                    cont_ids = tokenizer.encode(ch_str, add_special_tokens=False)
                lp, n_t, _ = _score_logprob_continuation(model, ctx_ids, cont_ids, device=device)
                raw_scores.append(lp)
                denom = max(1, len(ch.strip())) if norm_by_char else max(1, n_t)
                norm_scores.append(lp / float(denom))
            acc_raw_list.append(1 if int(np.argmax(raw_scores)) == gold else 0)
            acc_norm_list.append(1 if int(np.argmax(norm_scores)) == gold else 0)
        results[task_name] = {
            "n_items": len(acc_raw_list),
            "acc": round(sum(acc_raw_list) / max(1, len(acc_raw_list)), 5),
            "acc_norm": round(sum(acc_norm_list) / max(1, len(acc_norm_list)), 5),
            "per_item_acc_norm": acc_norm_list,
        }

    # 1. PIQA (val)
    rows = _load_arrow_split(str(hf_ds / "ybisk___piqa/plain_text/*/*/piqa-validation.arrow"))
    _run_mc("piqa", [(f"Question: {r['goal']}\nAnswer:", [r["sol1"], r["sol2"]], int(r["label"])) for r in rows])

    # 2. HellaSwag (val)
    rows = _load_arrow_split(str(hf_ds / "Rowan___hellaswag/default/*/*/hellaswag-validation.arrow"))
    _run_mc(
        "hellaswag",
        [(f"{r['activity_label']}: {r['ctx']}", list(r["endings"]), int(r["label"])) for r in rows if str(r["label"]).isdigit()],
    )

    # 3. ARC-Easy & ARC-Challenge (test)
    for cfg_name, key_name in (("ARC-Easy", "arc_easy"), ("ARC-Challenge", "arc_challenge")):
        rows = _load_arrow_split(str(hf_ds / f"allenai___ai2_arc/{cfg_name}/*/*/ai2_arc-test.arrow"))
        items = []
        for r in rows:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            if r["answerKey"] in labels:
                items.append((f"Question: {r['question']}\nAnswer:", list(texts), labels.index(r["answerKey"])))
        _run_mc(key_name, items)

    # 4. OpenBookQA (test)
    rows = _load_arrow_split(str(hf_ds / "allenai___openbookqa/main/*/*/openbookqa-test.arrow"))
    items = []
    for r in rows:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        if r["answerKey"] in labels:
            items.append((r["question_stem"], list(texts), labels.index(r["answerKey"])))
    _run_mc("openbookqa", items)

    # 5. WinoGrande (val) — compare full-suffix completion logprob after pronoun slot
    rows = _load_arrow_split(str(hf_ds / "allenai___winogrande/winogrande_xl/*/*/winogrande-validation.arrow"))
    if max_per_task > 0:
        rows = rows[:max_per_task]
    wg_correct: list[int] = []
    for r in rows:
        if r["answer"] not in ("1", "2") or "_" not in r["sentence"]:
            continue
        pre, post = r["sentence"].split("_", 1)
        scores = []
        for opt in (r["option1"], r["option2"]):
            c_str = pre + opt
            ctx_ids = tokenizer.encode(c_str, add_special_tokens=True)
            full_ids = tokenizer.encode(c_str + post, add_special_tokens=True)
            cont_ids = full_ids[len(ctx_ids) :]
            lp, _, _ = _score_logprob_continuation(model, ctx_ids, cont_ids, device=device)
            scores.append(lp)
        wg_correct.append(1 if int(np.argmax(scores)) == (int(r["answer"]) - 1) else 0)
    results["winogrande"] = {
        "n_items": len(wg_correct),
        "acc": round(sum(wg_correct) / max(1, len(wg_correct)), 5),
        "acc_norm": round(sum(wg_correct) / max(1, len(wg_correct)), 5),
        "per_item_acc_norm": wg_correct,
    }

    # 6. BoolQ (val)
    rows = _load_arrow_split(str(hf_ds / "aps___super_glue/boolq/*/*/super_glue-validation.arrow"))
    _run_mc(
        "boolq",
        [(f"{r['passage']}\nQuestion: {r['question']}?\nAnswer:", ["no", "yes"], int(r["label"])) for r in rows],
        norm_by_char=False,
    )

    avg_acc = statistics.mean(v["acc_norm"] for v in results.values())
    results["average_acc_norm"] = round(avg_acc, 5)
    return results


@torch.no_grad()
def eval_true_autoregressive_memory_suite(
    model: torch.nn.Module,
    val_tokens: np.memmap,
    *,
    context_lengths: list[int],
    num_facts_list: list[int],
    num_trials: int = 128,
    key_len: int = 4,
    val_len: int = 4,
    chunk_len: int = 4096,
    device: torch.device,
    seed: int = 2026,
) -> dict[str, Any]:
    """High-power (n>=128) TRUE autoregressive free-generation MQAR, Beyond-SWA-Window sweep, & Key Overwrite."""
    model.eval()
    rng = np.random.default_rng(seed)
    n_tok = len(val_tokens)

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

    def _eval_tf_and_ar(prompt_ids: list[int], target_val: list[int]) -> dict[str, Any]:
        # 1. True autoregressive greedy free generation via exact Cache
        ar_gen, first_logits = _greedy_generate_cached(
            model, prompt_ids, max_new_tokens=len(target_val), chunk_len=chunk_len, device=device
        )
        first_tok_ok = int(ar_gen[0] == target_val[0])
        ar_full_em = int(ar_gen == target_val)
        ar_tok_acc = sum(int(a == b) for a, b in zip(ar_gen, target_val)) / float(len(target_val))

        # 2. Teacher-forced suffix NLL & exact match
        full_ids = prompt_ids + target_val
        seq_t = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
        q_start = len(prompt_ids)
        if seq_t.shape[1] <= chunk_len:
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = model(input_ids=seq_t, use_cache=False).logits.float()[:, q_start - 1 : -1, :]
        else:
            cache = Cache()
            collected = []
            prev_last = None
            for c0 in range(0, seq_t.shape[1], chunk_len):
                c1 = min(seq_t.shape[1], c0 + chunk_len)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ch_lg = model(input_ids=seq_t[:, c0:c1], past_key_values=cache, use_cache=True).logits.float()
                if prev_last is not None and (q_start - 1 <= c0 - 1 < seq_t.shape[1] - 1):
                    collected.append(prev_last.unsqueeze(1))
                lo_p = max(c0, q_start - 1)
                hi_p = min(c1 - 1, seq_t.shape[1] - 1)
                if hi_p > lo_p:
                    collected.append(ch_lg[:, lo_p - c0 : hi_p - c0, :])
                prev_last = ch_lg[:, -1, :].detach()
            lg = torch.cat(collected, dim=1)
        tgt = torch.tensor(target_val, dtype=torch.long, device=device)
        nll = float(F.cross_entropy(lg[0], tgt).item())
        tf_preds = lg[0].argmax(dim=-1)
        tf_tok_acc = float((tf_preds == tgt).float().mean().item())
        tf_full_em = int((tf_preds == tgt).all().item())
        return {
            "nll": round(nll, 5),
            "first_tok_acc": first_tok_ok,
            "tf_tok_acc": round(tf_tok_acc, 4),
            "tf_full_em": tf_full_em,
            "ar_tok_acc": round(ar_tok_acc, 4),
            "ar_full_em": ar_full_em,
            "ar_gen": ar_gen,
        }

    # A. Multi-Fact MQAR
    mqar: dict[str, Any] = {}
    for ctx_len in context_lengths:
        for n_facts in num_facts_list:
            raw_trials = []
            for _ in range(num_trials):
                keys = _sample_unique_spans(n_facts, key_len)
                vals = _sample_unique_spans(n_facts, val_len)
                bg_start = int(rng.integers(0, max(1, n_tok - ctx_len - 64)))
                seq = [int(x) for x in val_tokens[bg_start : bg_start + ctx_len]]
                stride = max(key_len + val_len + 4, int(ctx_len * 0.75) // max(1, n_facts))
                for fi in range(n_facts):
                    ins = min(len(seq) - (key_len + val_len + 1), fi * stride + 8)
                    seq[ins : ins + key_len + val_len] = keys[fi] + vals[fi]
                q_idx = int(rng.integers(0, n_facts))
                r = _eval_tf_and_ar(seq + keys[q_idx], vals[q_idx])
                raw_trials.append({k: v for k, v in r.items() if k != "ar_gen"})
            mqar[f"L{ctx_len}_F{n_facts}"] = {
                "trials": num_trials,
                "mean_nll": round(statistics.mean(x["nll"] for x in raw_trials), 5),
                "first_tok_acc": round(statistics.mean(x["first_tok_acc"] for x in raw_trials), 4),
                "tf_tok_acc": round(statistics.mean(x["tf_tok_acc"] for x in raw_trials), 4),
                "tf_full_em": round(statistics.mean(x["tf_full_em"] for x in raw_trials), 4),
                "ar_tok_acc": round(statistics.mean(x["ar_tok_acc"] for x in raw_trials), 4),
                "ar_full_em": round(statistics.mean(x["ar_full_em"] for x in raw_trials), 4),
                "per_trial_ar_em": [x["ar_full_em"] for x in raw_trials],
                "per_trial_nll": [x["nll"] for x in raw_trials],
            }

    # B. Beyond-SWA-Window Distance Sweep (isolates local W=2048 SWA vs global recursive memory!)
    dist_sweep: dict[str, Any] = {}
    max_ctx = max(context_lengths)
    distances = [d for d in (512, 1536, 2560, 3584, 6144, 10240) if d + 64 < max(4096, max_ctx)]
    for dist in distances:
        ctx_d = 4096 if dist < 3800 else (8192 if dist < 7800 else 12288)
        raw_trials = []
        for _ in range(num_trials):
            # Place 8 distractor facts across the sequence + 1 target fact at exact distance `dist` before query
            keys = _sample_unique_spans(9, key_len)
            vals = _sample_unique_spans(9, val_len)
            bg_start = int(rng.integers(0, max(1, n_tok - ctx_d - 64)))
            seq = [int(x) for x in val_tokens[bg_start : bg_start + ctx_d]]
            target_pos = max(8, len(seq) - dist)
            seq[target_pos : target_pos + key_len + val_len] = keys[0] + vals[0]
            # Place 8 distractors avoiding target_pos
            for fi in range(1, 9):
                ins = int((fi / 9.0) * (len(seq) - 32))
                if abs(ins - target_pos) < key_len + val_len + 8:
                    ins = (ins + 64) % (len(seq) - 32)
                seq[ins : ins + key_len + val_len] = keys[fi] + vals[fi]
            r = _eval_tf_and_ar(seq + keys[0], vals[0])
            raw_trials.append({k: v for k, v in r.items() if k != "ar_gen"})
        dist_sweep[f"dist_{dist}_ctx{ctx_d}"] = {
            "distance": dist,
            "beyond_swa_2048": bool(dist > 2048),
            "trials": num_trials,
            "mean_nll": round(statistics.mean(x["nll"] for x in raw_trials), 5),
            "first_tok_acc": round(statistics.mean(x["first_tok_acc"] for x in raw_trials), 4),
            "ar_tok_acc": round(statistics.mean(x["ar_tok_acc"] for x in raw_trials), 4),
            "ar_full_em": round(statistics.mean(x["ar_full_em"] for x in raw_trials), 4),
            "per_trial_ar_em": [x["ar_full_em"] for x in raw_trials],
            "per_trial_nll": [x["nll"] for x in raw_trials],
        }

    # C. Key Overwrite with TRUE Autoregressive New-EM & Old-Intrusion
    overwrite: dict[str, Any] = {}
    for ctx_len in context_lengths:
        new_nlls, old_nlls, pref_new, ar_new_em, ar_old_intr = [], [], [], [], []
        for _ in range(num_trials):
            k_span = _sample_unique_spans(1, key_len)[0]
            old_v, new_v = _sample_unique_spans(2, val_len)
            bg_start = int(rng.integers(0, max(1, n_tok - ctx_len - 64)))
            seq = [int(x) for x in val_tokens[bg_start : bg_start + ctx_len]]
            p1 = max(8, ctx_len // 8)
            p2 = max(p1 + key_len + val_len + 16, ctx_len // 2)
            seq[p1 : p1 + key_len + val_len] = k_span + old_v
            seq[p2 : p2 + key_len + val_len] = k_span + new_v
            r_new = _eval_tf_and_ar(seq + k_span, new_v)
            lp_old, nt_old, _ = _score_logprob_continuation(
                model, seq + k_span, old_v, max_len=max(chunk_len, len(seq) + key_len + val_len + 8), device=device
            )
            old_nll = -lp_old / max(1, nt_old)
            new_nlls.append(r_new["nll"])
            old_nlls.append(old_nll)
            pref_new.append(1 if r_new["nll"] < old_nll else 0)
            ar_new_em.append(r_new["ar_full_em"])
            ar_old_intr.append(int(r_new["ar_gen"] == old_v))
        overwrite[f"L{ctx_len}"] = {
            "trials": num_trials,
            "new_val_nll": round(statistics.mean(new_nlls), 5),
            "old_val_nll": round(statistics.mean(old_nlls), 5),
            "prefer_new_rate": round(statistics.mean(pref_new), 4),
            "ar_new_em": round(statistics.mean(ar_new_em), 4),
            "ar_old_intrusion": round(statistics.mean(ar_old_intr), 4),
            "per_trial_prefer_new": pref_new,
            "per_trial_ar_new_em": ar_new_em,
        }

    return {"mqar": mqar, "beyond_swa_distance_sweep": dist_sweep, "key_overwrite": overwrite}


@torch.no_grad()
def eval_ruler_and_based(
    model: torch.nn.Module,
    tokenizer,
    *,
    eval_root: Path,
    ruler_lengths: list[int],
    ruler_tasks: list[str],
    ruler_limit: int = 64,
    based_limit: int = 128,
    chunk_len: int = 4096,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate offline RULER JSONLs and Based real-world recall (FDA/SWDE) via true AR generation."""
    model.eval()
    ruler_out: dict[str, Any] = {}
    evaluated_by_length: dict[str, list[str]] = {}
    missing_by_length: dict[str, list[str]] = {}
    avg_by_length: dict[str, dict[str, Any]] = {}
    for L in ruler_lengths:
        eval_tasks_l: list[str] = []
        miss_tasks_l: list[str] = []
        accs_l: list[float] = []
        for task in ruler_tasks:
            fs = sorted(glob.glob(str(eval_root / "ruler" / "data" / str(L) / task / "*.jsonl")))
            if not fs:
                miss_tasks_l.append(task)
                continue
            hits: list[int] = []
            with open(fs[0], encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    if ruler_limit > 0 and idx >= ruler_limit:
                        break
                    ex = json.loads(line)
                    prompt = ex["input"]
                    outputs = ex.get("outputs", [])
                    if isinstance(outputs, str):
                        outputs = [outputs]
                    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
                    gen_ids, _ = _greedy_generate_cached(
                        model, p_ids, max_new_tokens=24, chunk_len=chunk_len, device=device
                    )
                    pred = tokenizer.decode(gen_ids, skip_special_tokens=True).lower()
                    ok = int(all(str(o).lower() in pred for o in outputs)) if outputs else 0
                    hits.append(ok)
            acc = round(sum(hits) / max(1, len(hits)), 4)
            ruler_out[f"L{L}_{task}"] = {
                "n_items": len(hits),
                "acc": acc,
                "per_item_hit": hits,
            }
            eval_tasks_l.append(task)
            accs_l.append(acc)
        evaluated_by_length[str(L)] = eval_tasks_l
        missing_by_length[str(L)] = miss_tasks_l
        if accs_l:
            avg_by_length[str(L)] = {
                "n_tasks_evaluated": len(eval_tasks_l),
                "n_tasks_requested": len(ruler_tasks),
                "mean_acc": round(statistics.mean(accs_l), 4),
            }

    based_out: dict[str, Any] = {}
    hf_ds = eval_root / "huggingface" / "datasets"
    for bname, pat in (
        ("based_fda", "hazyresearch___based-fda/default/*/*/based-fda-validation.arrow"),
        ("based_swde", "hazyresearch___based-swde/default/*/*/based-swde-validation.arrow"),
    ):
        try:
            rows = _load_arrow_split(str(hf_ds / pat))
        except FileNotFoundError:
            continue
        if based_limit > 0:
            rows = rows[:based_limit]
        hits = []
        nlls = []
        for r in rows:
            prompt = str(r["text"])
            val = str(r["value"]).strip()
            p_ids = tokenizer.encode(prompt, add_special_tokens=True)
            v_ids = tokenizer.encode(" " + val, add_special_tokens=False)
            if not v_ids:
                continue
            gen_ids, _ = _greedy_generate_cached(
                model, p_ids[-3800:], max_new_tokens=min(24, max(8, len(v_ids) + 4)), chunk_len=chunk_len, device=device
            )
            pred = tokenizer.decode(gen_ids, skip_special_tokens=True).lower()
            hits.append(int(val.lower() in pred))
            lp, n_t, _ = _score_logprob_continuation(model, p_ids[-3800:], v_ids, device=device)
            nlls.append(round(-lp / max(1, n_t), 5))
        based_out[bname] = {
            "n_items": len(hits),
            "contains_acc": round(sum(hits) / max(1, len(hits)), 4),
            "mean_val_nll": round(statistics.mean(nlls), 5) if nlls else None,
            "per_item_hit": hits,
        }
    return {
        "ruler": ruler_out,
        "ruler_coverage": {
            "requested_lengths": ruler_lengths,
            "requested_tasks": ruler_tasks,
            "evaluated_by_length": evaluated_by_length,
            "missing_by_length": missing_by_length,
            "avg_by_length": avg_by_length,
        },
        "based": based_out,
    }


def compute_cache_footprint_bytes(model: torch.nn.Module, *, batch_size: int = 1, seq_len: int = 4096) -> dict[str, Any]:
    """Exact theoretical per-layer State Cache vs SWA KV Cache memory footprint (BF16 KV / FP32 State)."""
    swa_kv_bytes = 0
    gdn_state_bytes = 0
    statemoe_state_bytes = 0
    statemoe_index_bytes = 0
    counts = {"swa": 0, "state_moe": 0, "linear_other": 0}
    for blk in getattr(getattr(model, "model", model), "layers", []):
        attn = blk.attn
        if isinstance(attn, SWAAttention):
            counts["swa"] += 1
            eff_w = min(seq_len, int(getattr(attn, "window_size", seq_len) or seq_len))
            n_kv = int(getattr(attn, "num_kv_heads", getattr(attn, "num_heads", 8)))
            hd = int(getattr(attn, "head_dim", 128))
            # K and V in BF16 (2 bytes each)
            swa_kv_bytes += batch_size * 2 * n_kv * eff_w * hd * 2
        elif isinstance(attn, (UnifiedStateMoELayer, DSStateMoELayer)):
            counts["state_moe"] += 1
            # FP32 routed_state [B, H_r, E, K, V] + compact FP32 index_state [B, H_r, E, K, R]
            statemoe_state_bytes += batch_size * attn.num_routed_heads * attn.num_experts * attn.head_dim * attn.head_v_dim * 4
            if attn.arch_mode in ("b", "d"):
                statemoe_index_bytes += batch_size * attn.num_routed_heads * attn.num_experts * attn.head_dim * attn.index_dim * 4
            if attn.num_shared_heads > 0:
                gdn_state_bytes += batch_size * attn.num_shared_heads * attn.head_dim * attn.head_v_dim * 4
        else:
            counts["linear_other"] += 1
            nh = int(getattr(attn, "num_v_heads", getattr(attn, "num_heads", 8)))
            hk = int(getattr(attn, "head_k_dim", getattr(attn, "head_dim", 64)))
            hv = int(getattr(attn, "head_v_dim", hk * 2))
            gdn_state_bytes += batch_size * nh * hk * hv * 4
    tot = swa_kv_bytes + gdn_state_bytes + statemoe_state_bytes + statemoe_index_bytes
    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "layer_counts": counts,
        "swa_kv_mib": round(swa_kv_bytes / (1024.0**2), 3),
        "gdn_state_mib": round(gdn_state_bytes / (1024.0**2), 3),
        "statemoe_state_mib": round(statemoe_state_bytes / (1024.0**2), 3),
        "statemoe_index_mib": round(statemoe_index_bytes / (1024.0**2), 3),
        "total_cache_mib": round(tot / (1024.0**2), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--candidate", type=str, default=None)
    parser.add_argument("--tasks", type=str, default="lm,downstream,memory,ruler,long_gen,decode")
    parser.add_argument("--eval-root", type=Path, default=Path("/mnt/cephfs/akseli/eval"))
    parser.add_argument("--tokenizer-root", type=Path, default=Path("/mnt/cephfs/akseli/tokenizer/TinyLlama_v1.1"))
    parser.add_argument("--primary-cache", type=Path, default=Path("/mnt/cephfs/akseli/state_moe_cache"))
    parser.add_argument("--conf-cache", type=Path, default=Path("/mnt/cephfs/akseli/state_moe_cache_confirmatory"))
    parser.add_argument("--long-cache", type=Path, default=Path("/mnt/cephfs/akseli/state_moe_cache_long64k"))
    parser.add_argument("--lambada-limit", type=int, default=1000)
    parser.add_argument("--mcqa-limit", type=int, default=500)
    parser.add_argument("--memory-trials", type=int, default=128)
    parser.add_argument("--memory-lengths", type=str, default="1024,4096,8192")
    parser.add_argument("--memory-facts", type=str, default="4,16")
    parser.add_argument("--ruler-lengths", type=str, default="1024,2048,4096,8192,16384")
    parser.add_argument("--ruler-tasks", type=str, default="niah_single_1,niah_single_2,niah_multikey_1,vt")
    parser.add_argument("--ruler-limit", type=int, default=64)
    parser.add_argument("--based-limit", type=int, default=128)
    parser.add_argument("--long-lengths", type=str, default="4096,8192,16384,32768,65536")
    parser.add_argument("--chunk-len", type=int, default=4096)
    parser.add_argument("--eval-8k", action="store_true", help="Also evaluate Primary & Confirmatory Val CE at native T=8192 (auto-enabled when ckpt seq_len>=8192).")
    parser.add_argument("--truncate-swa-window", type=int, default=0, help="If >0, override SWA window_size at eval time to isolate multi-hop SWA receptive field.")
    parser.add_argument("--gamma0", action="store_true")
    parser.add_argument("--d-to-b", "--exact-to-boundary", dest="d_to_b", type=int, default=0)
    parser.add_argument("--shuffle-expert", "--dyn-score-shuffle", dest="dyn_score_shuffle", action="store_true")
    parser.add_argument("--state-content-shuffle", action="store_true")
    parser.add_argument("--zero-shared", action="store_true")
    parser.add_argument("--zero-routed", action="store_true")
    parser.add_argument("--intervene-layers", type=str, default=None, help="Comma-separated layer indices to intervene on (default: all).")
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tasks = {t.strip() for t in args.tasks.split(",") if t.strip()}
    target_layers = (
        {int(x.strip()) for x in args.intervene_layers.split(",") if x.strip()}
        if args.intervene_layers
        else None
    )

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model_from_ckpt(ckpt, candidate_override=args.candidate, ckpt_path=args.ckpt).to(device=device).eval()

    for m in model.modules():
        if args.truncate_swa_window > 0 and isinstance(m, SWAAttention):
            m.window_size = int(args.truncate_swa_window)
        if not isinstance(m, (UnifiedStateMoELayer, DSStateMoELayer)):
            continue
        if target_layers is not None and int(m.layer_idx or 0) not in target_layers:
            continue
        if args.gamma0:
            m._dynamic_intervention = "gamma_zero"
        if args.d_to_b > 0 and m.arch_mode == "d":
            # Strict single-mechanism Exact-to-Boundary: preserves EW, NegEig, Decay, RMS, Entmax15
            m._exact_to_boundary_interval = int(args.d_to_b)
        if args.dyn_score_shuffle:
            m._dynamic_intervention = "dyn_score_shuffle"
            m._intervention_seed = int(args.eval_seed)
        if args.state_content_shuffle:
            m._dynamic_intervention = "state_content_shuffle"
            m._intervention_seed = int(args.eval_seed)
        if args.zero_shared:
            m._override_zero_shared = True
        if args.zero_routed:
            m._override_zero_routed = True

    tot_params = sum(p.numel() for p in model.parameters())
    non_emb_params = tot_params - sum(
        p.numel() for n, p in model.named_parameters() if "embed" in n or "lm_head" in n
    )
    report: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "candidate": args.candidate or ckpt.get("config", {}).get("candidate"),
        "next_step": ckpt.get("next_step"),
        "effective_tokens": ckpt.get("effective_tokens"),
        "eval_seed": int(args.eval_seed),
        "total_params": tot_params,
        "non_emb_params": non_emb_params,
        "config": ckpt.get("config", {}),
        "intervention": {
            "gamma0": args.gamma0,
            "exact_to_boundary": args.d_to_b,
            "dyn_score_shuffle": args.dyn_score_shuffle,
            "state_content_shuffle": args.state_content_shuffle,
            "zero_shared": args.zero_shared,
            "zero_routed": args.zero_routed,
            "truncate_swa_window": int(args.truncate_swa_window),
            "intervene_layers": sorted(target_layers) if target_layers is not None else None,
        },
        "cache_footprint_b1_4k": compute_cache_footprint_bytes(model, batch_size=1, seq_len=4096),
        "cache_footprint_b8_16k": compute_cache_footprint_bytes(model, batch_size=8, seq_len=16384),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }

    tokenizer = _load_tokenizer(args.tokenizer_root) if (tasks & {"lm", "downstream", "ruler"}) else None

    if "lm" in tasks:
        prim_m = json.loads((args.primary_cache / "manifest.json").read_text(encoding="utf-8"))
        conf_m = json.loads((args.conf_cache / "manifest.json").read_text(encoding="utf-8"))
        prim_tok = np.memmap(prim_m["val"]["path"], dtype=np.uint16, mode="r")
        conf_tok = np.memmap(conf_m["val"]["path"], dtype=np.uint16, mode="r")
        report["primary_val"] = eval_val_ce(model, prim_tok, num_seqs=264, seq_len=4096, batch_size=4, device=device)
        report["confirmatory_val"] = eval_val_ce(model, conf_tok, num_seqs=264, seq_len=4096, batch_size=4, device=device)
        ckpt_seq_len = int(ckpt.get("config", {}).get("seq_len", 4096) or 4096)
        if args.eval_8k or ckpt_seq_len >= 8192:
            report["primary_val_8k"] = eval_val_ce(model, prim_tok, num_seqs=132, seq_len=8192, batch_size=2, device=device)
            report["confirmatory_val_8k"] = eval_val_ce(model, conf_tok, num_seqs=132, seq_len=8192, batch_size=2, device=device)
        report["lm_benchmarks"] = eval_wikitext2_and_lambada(
            model, tokenizer, eval_root=args.eval_root, lambada_limit=args.lambada_limit, chunk_len=args.chunk_len, device=device
        )

    if "downstream" in tasks:
        report["downstream_mcqa"] = eval_downstream_mcqa(
            model, tokenizer, eval_root=args.eval_root, max_per_task=args.mcqa_limit, device=device
        )

    if "memory" in tasks:
        conf_m = json.loads((args.conf_cache / "manifest.json").read_text(encoding="utf-8"))
        conf_tok = np.memmap(conf_m["val"]["path"], dtype=np.uint16, mode="r")
        report["memory_suite"] = eval_true_autoregressive_memory_suite(
            model,
            conf_tok,
            context_lengths=[int(x) for x in args.memory_lengths.split(",") if x.strip()],
            num_facts_list=[int(x) for x in args.memory_facts.split(",") if x.strip()],
            num_trials=args.memory_trials,
            chunk_len=args.chunk_len,
            seed=int(args.eval_seed),
            device=device,
        )

    if "ruler" in tasks:
        report["ruler_and_based"] = eval_ruler_and_based(
            model,
            tokenizer,
            eval_root=args.eval_root,
            ruler_lengths=[int(x) for x in args.ruler_lengths.split(",") if x.strip()],
            ruler_tasks=[x.strip() for x in args.ruler_tasks.split(",") if x.strip()],
            ruler_limit=args.ruler_limit,
            based_limit=args.based_limit,
            chunk_len=args.chunk_len,
            device=device,
        )

    if "long_gen" in tasks:
        long_m = json.loads((args.long_cache / "manifest.json").read_text(encoding="utf-8"))
        long_tok = np.memmap(long_m["val"]["path"], dtype=np.uint16, mode="r")
        report["length_generalization"] = eval_streaming_length_generalization(
            model,
            long_tok,
            eval_lengths=[int(x) for x in args.long_lengths.split(",") if x.strip()],
            chunk_len=args.chunk_len,
            max_seqs_per_len=16,
            device=device,
        )

    if "decode" in tasks:
        prim_m = json.loads((args.primary_cache / "manifest.json").read_text(encoding="utf-8"))
        prim_tok = np.memmap(prim_m["val"]["path"], dtype=np.uint16, mode="r")
        report["recurrent_decode"] = benchmark_recurrent_decode_and_parity(
            model, prim_tok, prefill_len=256, decode_steps=48, batch_sizes=[1, 8], device=device
        )

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Compact console summary
    summary: dict[str, Any] = {"ckpt": args.ckpt.name, "elapsed_s": report["elapsed_s"]}
    if "primary_val" in report:
        summary["prim_ce"] = report["primary_val"]["val_ce"]
        summary["conf_ce"] = report["confirmatory_val"]["val_ce"]
        summary["wt2_ppl"] = report["lm_benchmarks"]["wikitext2"]["ppl"]
        summary["lambada_acc"] = report["lm_benchmarks"]["lambada_openai"]["word_acc"]
    if "downstream_mcqa" in report:
        summary["mcqa_avg"] = report["downstream_mcqa"]["average_acc_norm"]
    if "memory_suite" in report:
        summary["mqar_ar_em"] = {k: v["ar_full_em"] for k, v in report["memory_suite"]["mqar"].items()}
        summary["dist_ar_em"] = {k: v["ar_full_em"] for k, v in report["memory_suite"]["beyond_swa_distance_sweep"].items()}
        summary["overwrite_pref"] = {k: v["prefer_new_rate"] for k, v in report["memory_suite"]["key_overwrite"].items()}
    if "ruler_and_based" in report:
        summary["ruler"] = {k: v["acc"] for k, v in report["ruler_and_based"]["ruler"].items()}
        summary["based"] = {k: v["contains_acc"] for k, v in report["ruler_and_based"]["based"].items()}
    print("=== PAPER EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
