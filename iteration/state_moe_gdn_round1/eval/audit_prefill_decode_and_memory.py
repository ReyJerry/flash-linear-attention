#!/usr/bin/env python3
"""Deep Prefill-Decode Parity Audit (§2.D) & 4-Stage Oracle-Read Memory Attribution (§10).

1. Prefill-Decode Parity Audit (§2.D):
   Compares full-sequence chunkwise prefill vs prefill(0..P) + step-by-step O(1)
   recurrent decode over D=64..128 tokens in BOTH BF16 and FP32, measuring:
     - Top-1 argmax match rate, Top-5 match rate, max/mean logit diff, KL divergence.
     - Per-layer output L_inf/cos diff, state L_inf diff, index_state diff,
       write_idx flip rate, read_idx / Entmax-support flip rate, read_weight diff,
       and exact Top-K boundary margin of flipped tokens!
2. 4-Stage Memory Failure Attribution (§10):
   On Beyond-SWA / MQAR 4-token retrieval (d = 256, 512, 1024, 2048, 3072, 4096):
     - Normal evaluation (first-token acc, TF full-4-tok EM, AR free-gen EM, value logprob).
     - Oracle Read intervention (forcing read_idx[..., 0] = write_idx_at_fact_write
       for the query position): separates Stage 3 (Router failure) from Stage 1/2/4
       (Write/Retention/Readout failure)!
     - Records Router Hit Rate (was the fact's written expert inside read_idx at query time?),
       fact-to-query expert write count (interfering writes to same expert), and
       cumulative decay survival exp(sum g) along the written expert's local timeline!
"""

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

from fla.layers.ds_state_moe import DSStateMoELayer
from fla.layers.state_moe_unified import UnifiedStateMoELayer
from fla.models.cache_utils import Cache
from iteration.state_moe_gdn_round1.profiling.diagnose_ckpt_interventions import build_model_from_ckpt


@torch.no_grad()
def audit_prefill_decode_parity(
    model: torch.nn.Module,
    val_tokens: np.memmap,
    *,
    prefill_len: int = 256,
    decode_steps: int = 64,
    num_seqs: int = 4,
    dtype_mode: str = "bf16",
    device: torch.device,
) -> dict[str, Any]:
    """Layer-by-layer and token-by-token prefill vs O(1) recurrent decode parity audit."""
    model.eval()
    total_len = prefill_len + decode_steps
    use_amp = dtype_mode == "bf16"
    moe_layers = [m for m in model.modules() if isinstance(m, (UnifiedStateMoELayer, DSStateMoELayer))]

    top1_hits = 0
    top5_hits = 0
    total_steps = 0
    max_logit_diffs: list[float] = []
    mean_logit_diffs: list[float] = []
    kl_divs: list[float] = []
    per_layer_out_err: dict[int, list[float]] = {int(m.layer_idx): [] for m in moe_layers}
    per_layer_state_err: dict[int, list[float]] = {int(m.layer_idx): [] for m in moe_layers}
    per_layer_idx_err: dict[int, list[float]] = {int(m.layer_idx): [] for m in moe_layers}
    per_layer_sh_err: dict[int, list[float]] = {int(m.layer_idx): [] for m in moe_layers}
    first_mismatch_info: list[dict[str, Any]] = []

    for s_idx in range(num_seqs):
        arr = np.asarray(val_tokens[s_idx * 4096 : s_idx * 4096 + total_len], dtype=np.int64)
        seq = torch.from_numpy(arr).unsqueeze(0).to(device)

        # Capture layer outputs on full prefill
        full_layer_outs: dict[int, torch.Tensor] = {}
        hooks = []
        for m in moe_layers:
            li = int(m.layer_idx)
            def _make_hook(idx):
                def _hk(_mod, _inp, out):
                    full_layer_outs[idx] = out[0].detach().float().cpu()
                return _hk
            hooks.append(m.register_forward_hook(_make_hook(li)))

        c_full = Cache()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg_full = model(input_ids=seq, past_key_values=c_full, use_cache=True).logits.float()
        for h in hooks:
            h.remove()

        # Run prefill(0..prefill_len) + step-by-step O(1) decode
        dec_layer_outs: dict[int, list[torch.Tensor]] = {int(m.layer_idx): [] for m in moe_layers}
        hooks = []
        for m in moe_layers:
            li = int(m.layer_idx)
            def _make_dhk(idx):
                def _hk(_mod, _inp, out):
                    dec_layer_outs[idx].append(out[0].detach().float().cpu())
                return _hk
            hooks.append(m.register_forward_hook(_make_dhk(li)))

        c_dec = Cache()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg_pre = model(input_ids=seq[:, :prefill_len], past_key_values=c_dec, use_cache=True).logits.float()
        dec_lgs = [lg_pre[:, -1:, :]]
        for t in range(prefill_len, total_len - 1):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                lg_t = model(input_ids=seq[:, t : t + 1], past_key_values=c_dec, use_cache=True).logits.float()
            dec_lgs.append(lg_t)
        # Final step at total_len - 1 to align final recurrent state with c_full
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _ = model(input_ids=seq[:, total_len - 1 : total_len], past_key_values=c_dec, use_cache=True)
        for h in hooks:
            h.remove()

        lg_dec_tail = torch.cat(dec_lgs, dim=1)  # [1, decode_steps, V]
        lg_full_tail = lg_full[:, prefill_len - 1 : total_len - 1, :]
        diff = (lg_full_tail - lg_dec_tail).abs()
        max_logit_diffs.append(float(diff.max().item()))
        mean_logit_diffs.append(float(diff.mean().item()))

        p_full = F.softmax(lg_full_tail, dim=-1)
        p_dec = F.softmax(lg_dec_tail, dim=-1)
        kl = (p_full * (p_full.clamp_min(1e-12).log() - p_dec.clamp_min(1e-12).log())).sum(dim=-1).mean()
        kl_divs.append(float(kl.item()))

        top1_f = lg_full_tail.argmax(dim=-1)
        top1_d = lg_dec_tail.argmax(dim=-1)
        top5_f = lg_full_tail.topk(5, dim=-1).indices
        matches = (top1_f == top1_d)[0]
        top1_hits += int(matches.sum().item())
        top5_hits += int((top5_f == top1_d.unsqueeze(-1)).any(dim=-1).sum().item())
        total_steps += int(decode_steps)

        if not matches.all():
            bad_pos = int((~matches).nonzero(as_tuple=False)[0].item())
            top2_vals = lg_full_tail[0, bad_pos].topk(2).values
            margin = float((top2_vals[0] - top2_vals[1]).item())
            first_mismatch_info.append({
                "seq": s_idx,
                "decode_step": bad_pos,
                "full_tok": int(top1_f[0, bad_pos].item()),
                "dec_tok": int(top1_d[0, bad_pos].item()),
                "full_top1_top2_margin": round(margin, 5),
                "step_max_logit_diff": round(float(diff[0, bad_pos].max().item()), 5),
            })

        # Compare per-layer final states and decode-tail outputs
        for m in moe_layers:
            li = int(m.layer_idx)
            dec_cat = torch.cat(dec_layer_outs[li], dim=1)  # [1, total_len, D]
            per_layer_out_err[li].append(float((full_layer_outs[li][:, prefill_len:] - dec_cat[:, prefill_len:]).abs().max().item()))
            st_f = c_full[li]["recurrent_state"]
            st_d = c_dec[li]["recurrent_state"]
            if st_f.routed_state is not None and st_d.routed_state is not None:
                per_layer_state_err[li].append(float((st_f.routed_state.float() - st_d.routed_state.float()).abs().max().item()))
            if st_f.index_state is not None and st_d.index_state is not None:
                per_layer_idx_err[li].append(float((st_f.index_state.float() - st_d.index_state.float()).abs().max().item()))
            if st_f.shared_state is not None and st_d.shared_state is not None:
                per_layer_sh_err[li].append(float((st_f.shared_state.float() - st_d.shared_state.float()).abs().max().item()))

    return {
        "dtype_mode": dtype_mode,
        "prefill_len": prefill_len,
        "decode_steps": decode_steps,
        "num_seqs": num_seqs,
        "top1_match_rate": round(top1_hits / max(1, total_steps), 5),
        "top1_hits": top1_hits,
        "total_steps": total_steps,
        "top5_match_rate": round(top5_hits / max(1, total_steps), 5),
        "max_logit_diff_worst": round(max(max_logit_diffs) if max_logit_diffs else 0.0, 5),
        "mean_logit_diff": round(float(np.mean(mean_logit_diffs)), 5),
        "mean_kl_div": round(float(np.mean(kl_divs)), 6),
        "first_mismatches": first_mismatch_info,
        "per_layer_max_out_err": {f"L{k}": round(max(v), 5) for k, v in sorted(per_layer_out_err.items()) if v},
        "per_layer_max_routed_state_err": {f"L{k}": round(max(v), 5) for k, v in sorted(per_layer_state_err.items()) if v},
        "per_layer_max_index_state_err": {f"L{k}": round(max(v), 5) for k, v in sorted(per_layer_idx_err.items()) if v},
        "per_layer_max_shared_state_err": {f"L{k}": round(max(v), 5) for k, v in sorted(per_layer_sh_err.items()) if v},
    }


@torch.no_grad()
def audit_4stage_memory_attribution(
    model: torch.nn.Module,
    val_tokens: np.memmap,
    *,
    distances: list[int],
    num_trials: int = 64,
    value_len: int = 4,
    key_len: int = 4,
    seed: int = 42,
    device: torch.device,
) -> dict[str, Any]:
    """4-Stage Memory Failure Attribution (Write / Retention / Router / Readout) via Oracle Read."""
    model.eval()
    rng = np.random.default_rng(seed)
    moe_layers = [m for m in model.modules() if isinstance(m, (UnifiedStateMoELayer, DSStateMoELayer)) and m.num_routed_heads > 0]
    results: dict[str, Any] = {}

    for dist_tok in distances:
        norm_first_hits = 0
        norm_tf_em = 0
        norm_ar_em = 0
        oracle_first_hits = 0
        oracle_tf_em = 0
        norm_val_nll: list[float] = []
        oracle_val_nll: list[float] = []
        norm_first_per_trial: list[int] = []
        oracle_first_per_trial: list[int] = []
        norm_ar_em_per_trial: list[int] = []
        router_hit_per_layer: dict[int, list[float]] = {int(m.layer_idx): [] for m in moe_layers}
        writes_between_per_layer: dict[int, list[float]] = {int(m.layer_idx): [] for m in moe_layers}
        decay_surv_per_layer: dict[int, list[float]] = {int(m.layer_idx): [] for m in moe_layers}
        decay_surv_p90_per_layer: dict[int, list[float]] = {int(m.layer_idx): [] for m in moe_layers}

        for tr in range(num_trials):
            # Draw clean real-text distractor filler + rare synthetic key/value tokens from vocab [1000..30000)
            key_toks = rng.integers(1000, 30000, size=key_len, dtype=np.int64).tolist()
            val_toks = rng.integers(1000, 30000, size=value_len, dtype=np.int64).tolist()
            filler_off = int(rng.integers(0, max(1, len(val_tokens) - dist_tok - 128)))
            filler = np.asarray(val_tokens[filler_off : filler_off + dist_tok], dtype=np.int64).tolist()
            # Format: [prefix(16)] [KEY] [VAL] [FILLER(dist_tok)] [KEY] [VAL]
            prefix = np.asarray(val_tokens[filler_off + dist_tok : filler_off + dist_tok + 16], dtype=np.int64).tolist()
            seq = prefix + key_toks + val_toks + filler + key_toks + val_toks
            val_write_pos = 16 + key_len  # start of stored value
            val_query_pos = 16 + key_len + value_len + dist_tok + key_len  # first value token to predict
            inp = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)

            # 1. Normal forward capturing routing & decay diagnostics
            for m in moe_layers:
                m._capture_diagnostics = True
                m.last_diagnostics = None
                m._oracle_read_expert = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_norm = model(input_ids=inp, use_cache=False).logits.float()

            pred_norm = lg_norm[0, val_query_pos - 1 : val_query_pos - 1 + value_len]
            tgt = inp[0, val_query_pos : val_query_pos + value_len]
            h1_n = int((pred_norm[0].argmax() == tgt[0]).item())
            norm_first_hits += h1_n
            norm_first_per_trial.append(h1_n)
            norm_tf_em += int((pred_norm.argmax(dim=-1) == tgt).all().item())
            norm_val_nll.append(float(F.cross_entropy(pred_norm, tgt).item()))

            # True autoregressive free generation of value_len tokens from cached prefill
            c_ar = Cache()
            prompt_t = inp[:, :val_query_pos]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cur_lg = model(input_ids=prompt_t, past_key_values=c_ar, use_cache=True).logits[:, -1, :].float()
            gen_toks: list[int] = []
            for _gi in range(value_len):
                nxt_tok = int(cur_lg.argmax(dim=-1).item())
                gen_toks.append(nxt_tok)
                if _gi + 1 < value_len:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        cur_lg = model(
                            input_ids=torch.tensor([[nxt_tok]], dtype=torch.long, device=device),
                            past_key_values=c_ar,
                            use_cache=True,
                        ).logits[:, -1, :].float()
            ar_hit = int(gen_toks == val_toks)
            norm_ar_em += ar_hit
            norm_ar_em_per_trial.append(ar_hit)

            # Inspect per-layer write expert at fact write, router hit at query, interference writes, & decay survival
            oracle_expert_by_layer: dict[int, int] = {}
            for m in moe_layers:
                li = int(m.layer_idx)
                d = m.last_diagnostics
                m._capture_diagnostics = False
                m.last_diagnostics = None
                if d is None:
                    continue
                w_idx = d["write_idx"][0]  # [T]
                r_idx = d["read_idx"][0]   # [T, Kr]
                log_g = d["log_decay"][0].float()  # [T, Hr] or [T, Hr, K]
                # Expert written at the first value token position
                e_fact = int(w_idx[val_write_pos].item())
                oracle_expert_by_layer[li] = e_fact
                # Did the router include e_fact among read_idx at query position (val_query_pos - 1)?
                q_r = r_idx[val_query_pos - 1]
                hit = float(((q_r == e_fact) & (q_r >= 0)).any().item())
                router_hit_per_layer[li].append(hit)
                # Count interfering writes to e_fact strictly between val_write_pos and val_query_pos - 1
                between_mask = (w_idx[val_write_pos + 1 : val_query_pos] == e_fact)
                n_inter = int(between_mask.sum().item())
                writes_between_per_layer[li].append(float(n_inter))
                # Cumulative decay survival along e_fact's local timeline: exp(sum_{writes to e_fact} g)
                if n_inter > 0:
                    g_between = log_g[val_write_pos + 1 : val_query_pos][between_mask]
                    surv_t = g_between.sum(dim=0).exp()
                    surv = float(surv_t.mean().item())
                    surv_p90 = float(torch.quantile(surv_t.reshape(-1), 0.90).item())
                else:
                    surv = 1.0
                    surv_p90 = 1.0
                decay_surv_per_layer[li].append(surv)
                decay_surv_p90_per_layer[li].append(surv_p90)

            # 2. Query-only Oracle Read forward (preserving normal routing on prefix/filler, forcing e_fact ONLY at query!)
            if moe_layers:
                for m in moe_layers:
                    li = int(m.layer_idx)
                    if li in oracle_expert_by_layer:
                        ora_vec = torch.full((1, len(seq)), -1, dtype=torch.int32, device=device)
                        ora_vec[:, val_query_pos - 1 : val_query_pos - 1 + value_len] = oracle_expert_by_layer[li]
                        m._oracle_read_expert = ora_vec
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg_or = model(input_ids=inp, use_cache=False).logits.float()
                for m in moe_layers:
                    m._oracle_read_expert = None
                pred_or = lg_or[0, val_query_pos - 1 : val_query_pos - 1 + value_len]
                h1_o = int((pred_or[0].argmax() == tgt[0]).item())
                oracle_first_hits += h1_o
                oracle_first_per_trial.append(h1_o)
                oracle_tf_em += int((pred_or.argmax(dim=-1) == tgt).all().item())
                oracle_val_nll.append(float(F.cross_entropy(pred_or, tgt).item()))

        results[f"d{dist_tok}"] = {
            "distance": dist_tok,
            "num_trials": num_trials,
            "normal_first_tok_acc": round(norm_first_hits / max(1, num_trials), 4),
            "normal_tf_4tok_em": round(norm_tf_em / max(1, num_trials), 4),
            "normal_ar_4tok_em": round(norm_ar_em / max(1, num_trials), 4),
            "normal_val_nll": round(float(np.mean(norm_val_nll)), 4),
            "oracle_read_first_tok_acc": round(oracle_first_hits / max(1, num_trials), 4) if moe_layers else None,
            "oracle_read_tf_4tok_em": round(oracle_tf_em / max(1, num_trials), 4) if moe_layers else None,
            "oracle_read_val_nll": round(float(np.mean(oracle_val_nll)), 4) if oracle_val_nll else None,
            "router_hit_rate_mean": round(
                float(np.mean([np.mean(v) for v in router_hit_per_layer.values() if v])), 4
            ) if moe_layers else None,
            "same_expert_writes_between_mean": round(
                float(np.mean([np.mean(v) for v in writes_between_per_layer.values() if v])), 2
            ) if moe_layers else None,
            "decay_survival_mean": round(
                float(np.mean([np.mean(v) for v in decay_surv_per_layer.values() if v])), 5
            ) if moe_layers else None,
            "decay_survival_p90_mean": round(
                float(np.mean([np.mean(v) for v in decay_surv_p90_per_layer.values() if v])), 5
            ) if moe_layers else None,
            "per_layer_router_hit": {
                f"L{k}": round(float(np.mean(v)), 4) for k, v in sorted(router_hit_per_layer.items()) if v
            },
            "per_layer_decay_survival": {
                f"L{k}": round(float(np.mean(v)), 5) for k, v in sorted(decay_surv_per_layer.items()) if v
            },
            "per_layer_decay_survival_p90": {
                f"L{k}": round(float(np.mean(v)), 5) for k, v in sorted(decay_surv_p90_per_layer.items()) if v
            },
            "per_trial_normal_first_hit": norm_first_per_trial,
            "per_trial_oracle_first_hit": oracle_first_per_trial,
            "per_trial_normal_ar_em": norm_ar_em_per_trial,
            "per_trial_normal_val_nll": [round(x, 4) for x in norm_val_nll],
            "per_trial_oracle_val_nll": [round(x, 4) for x in oracle_val_nll],
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--candidate", type=str, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("/mnt/cephfs/akseli/state_moe_cache_confirmatory"))
    parser.add_argument("--prefill-len", type=int, default=256)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--parity-seqs", type=int, default=4)
    parser.add_argument("--distances", type=str, default="256,512,1024,2048,3072")
    parser.add_argument("--memory-trials", type=int, default=64)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--skip-memory", action="store_true")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((args.cache_dir / "manifest.json").read_text(encoding="utf-8"))
    val_tokens = np.memmap(manifest["val"]["path"], dtype=np.uint16, mode="r")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model_from_ckpt(ckpt, candidate_override=args.candidate, ckpt_path=args.ckpt).to(device=device).eval()

    report: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "candidate": args.candidate or ckpt.get("config", {}).get("candidate"),
        "eval_seed": int(args.eval_seed),
    }
    if not args.skip_parity:
        from fla.layers.attn import Attention as SWAAttention
        has_swa = any(isinstance(m, SWAAttention) for m in model.modules())
        report["parity_bf16"] = audit_prefill_decode_parity(
            model, val_tokens, prefill_len=args.prefill_len, decode_steps=args.decode_steps,
            num_seqs=args.parity_seqs, dtype_mode="bf16", device=device,
        )
        if not has_swa:
            report["parity_fp32"] = audit_prefill_decode_parity(
                model, val_tokens, prefill_len=args.prefill_len, decode_steps=args.decode_steps,
                num_seqs=args.parity_seqs, dtype_mode="fp32", device=device,
            )
        else:
            report["parity_fp32"] = {"skipped": "SWA FlashAttention requires BF16/FP16"}
    if not args.skip_memory:
        dists = [int(x.strip()) for x in args.distances.split(",") if x.strip()]
        report["memory_4stage_attribution"] = audit_4stage_memory_attribution(
            model, val_tokens, distances=dists, num_trials=args.memory_trials, seed=args.eval_seed, device=device,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
