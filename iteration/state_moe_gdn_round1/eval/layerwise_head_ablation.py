#!/usr/bin/env python3
"""Per-Layer & Joint Causal Profile for DSStateMoELayer (§6.C Layer-Wise Head Ratio).

Measures exact single-mechanism Val CE deltas (and B4 2K-4K deltas) per layer:
  1. zero_routed: zeros only the Routed State Bank output branch at layer l.
  2. zero_shared: zeros only the Shared Dense output branch at layer l.
  3. gamma_zero:  zeros only the dynamic content score weight gamma at layer l.
  4. state_content_shuffle: deranges routed expert states at layer l.
  5. Block-level (early / mid / late) joint ablations for Pure (24L) and Hybrid (12L).
"""

from __future__ import annotations

import argparse
import json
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
from iteration.state_moe_gdn_round1.profiling.diagnose_ckpt_interventions import build_model_from_ckpt


@torch.no_grad()
def eval_subset(
    model: torch.nn.Module,
    val_tokens: np.memmap,
    *,
    num_seqs: int,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    tot_nll = 0.0
    tot_cnt = 0
    b4_nll = 0.0
    b4_cnt = 0
    per_seq: list[float] = []
    for start_idx in range(0, num_seqs, batch_size):
        end_idx = min(num_seqs, start_idx + batch_size)
        rows = [
            np.asarray(val_tokens[i * seq_len : (i + 1) * seq_len], dtype=np.int64)
            for i in range(start_idx, end_idx)
        ]
        inp = torch.from_numpy(np.stack(rows, axis=0)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
        targets = inp[:, 1:]
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).reshape(targets.shape)
        for bi in range(nll.shape[0]):
            per_seq.append(float(nll[bi].mean().item()))
        tot_nll += float(nll.double().sum().item())
        tot_cnt += int(nll.numel())
        if nll.shape[1] > 2048:
            b4_nll += float(nll[:, 2048:4096].double().sum().item())
            b4_cnt += int(nll[:, 2048:4096].numel())
    return {
        "val_ce": round(tot_nll / max(1, tot_cnt), 6),
        "b4_ce": round(b4_nll / max(1, b4_cnt), 6) if b4_cnt > 0 else 0.0,
        "per_seq": per_seq,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("/mnt/cephfs/akseli/state_moe_cache_3b"))
    parser.add_argument("--num-seqs", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((args.cache_dir / "manifest.json").read_text(encoding="utf-8"))
    val_tokens = np.memmap(manifest["val"]["path"], dtype=np.uint16, mode="r")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model_from_ckpt(ckpt, ckpt_path=args.ckpt)
    model.load_state_dict(ckpt["model"])
    model.to(device=device)
    model.eval()

    ds_layers = [m for m in model.modules() if isinstance(m, (DSStateMoELayer, UnifiedStateMoELayer))]
    base = eval_subset(
        model, val_tokens, num_seqs=args.num_seqs, seq_len=args.seq_len, batch_size=args.batch_size, device=device
    )
    print(f"[{args.ckpt.name}] BASE val_ce={base['val_ce']:.6f} b4={base['b4_ce']:.6f} (n={args.num_seqs})", flush=True)

    per_layer: list[dict[str, Any]] = []
    for m in ds_layers:
        rec: dict[str, Any] = {
            "layer_idx": int(m.layer_idx),
            "num_shared": int(m.num_shared_heads),
            "num_routed": int(m.num_routed_heads),
        }
        # 1. zero_routed
        m._override_zero_routed = True
        ev_zr = eval_subset(
            model, val_tokens, num_seqs=args.num_seqs, seq_len=args.seq_len, batch_size=args.batch_size, device=device
        )
        m._override_zero_routed = False
        rec["zero_routed_dCE"] = round(ev_zr["val_ce"] - base["val_ce"], 6)
        rec["zero_routed_dB4"] = round(ev_zr["b4_ce"] - base["b4_ce"], 6)

        # 2. zero_shared
        m._override_zero_shared = True
        ev_zs = eval_subset(
            model, val_tokens, num_seqs=args.num_seqs, seq_len=args.seq_len, batch_size=args.batch_size, device=device
        )
        m._override_zero_shared = False
        rec["zero_shared_dCE"] = round(ev_zs["val_ce"] - base["val_ce"], 6)
        rec["zero_shared_dB4"] = round(ev_zs["b4_ce"] - base["b4_ce"], 6)

        # 3. gamma_zero (strict dynamic score off)
        m._dynamic_intervention = "gamma_zero"
        ev_gz = eval_subset(
            model, val_tokens, num_seqs=args.num_seqs, seq_len=args.seq_len, batch_size=args.batch_size, device=device
        )
        m._dynamic_intervention = None
        rec["gamma0_dCE"] = round(ev_gz["val_ce"] - base["val_ce"], 6)
        rec["gamma0_dB4"] = round(ev_gz["b4_ce"] - base["b4_ce"], 6)

        # 4. state_content_shuffle
        m._dynamic_intervention = "state_content_shuffle"
        ev_sc = eval_subset(
            model, val_tokens, num_seqs=args.num_seqs, seq_len=args.seq_len, batch_size=args.batch_size, device=device
        )
        m._dynamic_intervention = None
        rec["state_shuf_dCE"] = round(ev_sc["val_ce"] - base["val_ce"], 6)
        rec["state_shuf_dB4"] = round(ev_sc["b4_ce"] - base["b4_ce"], 6)

        rec["routed_share_of_total"] = round(
            max(0.0, rec["zero_routed_dCE"]) / max(1e-8, max(0.0, rec["zero_routed_dCE"]) + max(0.0, rec["zero_shared_dCE"])),
            4,
        )
        per_layer.append(rec)
        print(
            f"  L{m.layer_idx:02d}: zero_rt={rec['zero_routed_dCE']:+.5f} (B4 {rec['zero_routed_dB4']:+.5f}) | "
            f"zero_sh={rec['zero_shared_dCE']:+.5f} | g0={rec['gamma0_dCE']:+.5f} | "
            f"st_shuf={rec['state_shuf_dCE']:+.5f} | rt_share={rec['routed_share_of_total']:.2f}",
            flush=True,
        )

    # Third-of-depth joint block ablations
    n_l = len(ds_layers)
    t1, t2 = n_l // 3, (2 * n_l) // 3
    blocks = {
        "early": ds_layers[:t1],
        "mid": ds_layers[t1:t2],
        "late": ds_layers[t2:],
    }
    block_summary: dict[str, Any] = {}
    for bname, blayers in blocks.items():
        if not blayers:
            continue
        for m in blayers:
            m._override_zero_routed = True
        ev_zr = eval_subset(
            model, val_tokens, num_seqs=args.num_seqs, seq_len=args.seq_len, batch_size=args.batch_size, device=device
        )
        for m in blayers:
            m._override_zero_routed = False
            m._override_zero_shared = True
        ev_zs = eval_subset(
            model, val_tokens, num_seqs=args.num_seqs, seq_len=args.seq_len, batch_size=args.batch_size, device=device
        )
        for m in blayers:
            m._override_zero_shared = False
            m._dynamic_intervention = "state_content_shuffle"
        ev_sc = eval_subset(
            model, val_tokens, num_seqs=args.num_seqs, seq_len=args.seq_len, batch_size=args.batch_size, device=device
        )
        for m in blayers:
            m._dynamic_intervention = None
        block_summary[bname] = {
            "layers": [int(m.layer_idx) for m in blayers],
            "zero_routed_dCE": round(ev_zr["val_ce"] - base["val_ce"], 6),
            "zero_routed_dB4": round(ev_zr["b4_ce"] - base["b4_ce"], 6),
            "zero_shared_dCE": round(ev_zs["val_ce"] - base["val_ce"], 6),
            "state_shuf_dCE": round(ev_sc["val_ce"] - base["val_ce"], 6),
        }

    out = {
        "ckpt": str(args.ckpt),
        "num_seqs": args.num_seqs,
        "base": {"val_ce": base["val_ce"], "b4_ce": base["b4_ce"]},
        "per_layer": per_layer,
        "blocks": block_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Blocks:", json.dumps(block_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
