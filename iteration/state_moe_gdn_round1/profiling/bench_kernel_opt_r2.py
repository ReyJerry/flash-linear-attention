#!/usr/bin/env python3
"""Round 2 H20 Triton Kernel Optimization & Fused O(1) Decode Benchmark.

Measures:
1. State-MoE-EW (v_pregated=True) vs Coupled Exact-D single-layer fwd+bwd latency.
2. Split Readout VJP K4 & Entmax-1.5 tuning grid (split_p1_qb, HOIST_HU, split_p2_bv, split_p2_warps, rows_per_task).
3. Full 24L Fused 4-Launch O(1) Triton Decode latency & tok/s (B=1, 8, 32) for Pure Linear & 1:1 SWA Hybrid.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

import fla.ops.state_moe.sparse_readout_tc as srtc
from fla.layers.state_moe_unified import build_unified_model
from fla.models.utils import Cache
from fla.ops.state_moe.exact_tc import fast_exact_projected_state_routing


def bench_exact_op(device: torch.device) -> dict:
    B, T, H, K, V, E, R = 2, 4096, 8, 64, 128, 16, 4
    torch.manual_seed(42)
    q = F.normalize(torch.randn((B, T, H, K), device=device), dim=-1).bfloat16()
    k = F.normalize(torch.randn((B, T, H, K), device=device), dim=-1).bfloat16()
    v = (0.5 * torch.randn((B, T, H, V), device=device)).bfloat16()
    g = -F.softplus(torch.randn((B, T, H), device=device) - 2.0)
    beta = torch.sigmoid(torch.randn((B, T, H), device=device))
    addr = F.normalize(torch.randn((E, K), device=device), dim=-1)
    ip = torch.randn((K, R), device=device) * (K ** -0.5)
    gam = torch.full((H,), 3.5, device=device)
    go = torch.randn((B, T, H, V), device=device, dtype=torch.bfloat16)

    out = {}
    cases = [
        ("coupled_K2", 2, "none", 0.75, False),
        ("coupled_K4", 4, "none", 0.75, False),
        ("ew_K4", 4, "none", 0.75, True),
        ("ew_entmax15_K4_tau8.5", 4, "entmax15", 8.5, True),
        ("ew_entmax15_K4_tau11.0", 4, "entmax15", 11.0, True),
        ("ew_entmax15_K6_tau9.5", 6, "entmax15", 9.5, True),
        ("ew_sparsemax_K4_tau5.5", 4, "sparsemax", 5.5, True),
    ]
    for label, kr, ak_mode, ak_tau, v_pre in cases:
        q1, k1, v1 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        g1, b1 = g.clone().requires_grad_(True), beta.clone().requires_grad_(True)
        a1, ip1, gm1 = addr.clone().requires_grad_(True), ip.clone().requires_grad_(True), gam.clone().requires_grad_(True)
        pend = torch.zeros(2, device=device)
        for _ in range(5):
            o, _ = fast_exact_projected_state_routing(
                q1, k1, v1, g1, b1, a1, ip1, gm1, read_topk=kr, index_dim=R,
                route_scale=4.0, normalize_qk=False, normalize_address=False,
                rms_norm_dynamic=True, beta_is_effective=True, vjp_bv=64,
                adaptive_k_mode=ak_mode, adaptive_k_min=1, adaptive_k_tau=ak_tau,
                pending_active_edges=pend, v_pregated=v_pre,
            )
            o.backward(go)
            for t_ in (q1, k1, v1, g1, b1, a1, ip1, gm1):
                t_.grad = None
        pend.zero_()
        torch.cuda.synchronize()
        ts = []
        for _ in range(25):
            t0 = time.perf_counter()
            o, _ = fast_exact_projected_state_routing(
                q1, k1, v1, g1, b1, a1, ip1, gm1, read_topk=kr, index_dim=R,
                route_scale=4.0, normalize_qk=False, normalize_address=False,
                rms_norm_dynamic=True, beta_is_effective=True, vjp_bv=64,
                adaptive_k_mode=ak_mode, adaptive_k_min=1, adaptive_k_tau=ak_tau,
                pending_active_edges=pend, v_pregated=v_pre,
            )
            o.backward(go)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
            for t_ in (q1, k1, v1, g1, b1, a1, ip1, gm1):
                t_.grad = None
        ts.sort()
        avg_k = float(pend[0].item() / max(1.0, pend[1].item()))
        out[label] = {"p50_ms": round(ts[12], 3), "avg_k": round(avg_k, 3)}
    return out


def bench_vjp_tuning(device: torch.device) -> dict:
    """Tune Split Readout VJP directly for K4 and Entmax-1.5 on real H20."""
    B, T, H, K, V, E = 2, 4096, 8, 64, 128, 16
    torch.manual_seed(42)
    q = F.normalize(torch.randn((B, T, H, K), device=device), dim=-1).bfloat16()
    k = F.normalize(torch.randn((B, T, H, K), device=device), dim=-1).bfloat16()
    v = (0.5 * torch.randn((B, T, H, V), device=device)).bfloat16()
    g = -F.softplus(torch.randn((B, T, H), device=device) - 2.0)
    beta = torch.sigmoid(torch.randn((B, T, H), device=device))
    go = torch.randn((B, T, H, V), device=device, dtype=torch.bfloat16)
    write_idx = torch.randint(0, E, (B, T), device=device, dtype=torch.int32)
    read_idx_k4 = torch.randint(0, E, (B, T, 4), device=device, dtype=torch.int32)
    rw_k4 = torch.softmax(torch.randn((B, T, 4), device=device), dim=-1)

    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
    from fla.ops.state_moe.boundary_tc import build_read_plan_from_write_components, build_write_plan_components
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2

    wcomp = build_write_plan_components(write_idx, E, chunk_size=64)
    ek, ev, eg, eb = srtc.gather_compact_kvgb(k, v, g, beta, wcomp["sorted_token_ids"])
    egc = chunk_local_cumsum(g=eg, chunk_size=64, scale=RCP_LN2, cu_seqlens=wcomp["cu_seqlens_pad"], chunk_indices=wcomp["chunk_indices"], output_dtype=torch.float32, use_gate=False)
    w_wy, u_wy, _ = chunk_gated_delta_rule_fwd_intra(k=ek, v=ev, g=egc, beta=eb, cu_seqlens=wcomp["cu_seqlens_pad"], chunk_indices=wcomp["chunk_indices"], chunk_size=64)
    cs, evn, _ = chunk_gated_delta_rule_fwd_h(k=ek, w=w_wy, u=u_wy, g=egc, initial_state=None, output_final_state=False, chunk_size=64, cu_seqlens=wcomp["cu_seqlens"], chunk_indices=wcomp["chunk_indices"], chunk_offsets=wcomp["chunk_prefix"].to(torch.long))
    plans = build_read_plan_from_write_components(wcomp, read_idx_k4, E, chunk_size=64, has_initial_state=False)

    res = {}
    orig_hoist = srtc._SPLIT_P1_HOIST_HU
    for rows_t in (128, 256):
        oq = srtc.build_compact_owner_queue(plans.owner_offsets, plans.num_chunks, plans.num_edges, offset_base=1, rows_per_task=rows_t)
        for p1_qb in (32, 64):
            for hoist in (False, True):
                for p2_bv, p2_w in ((64, 4), (128, 4), (128, 8)):
                    srtc._SPLIT_P1_HOIST_HU = hoist
                    key = f"r{rows_t}_p1qb{p1_qb}_h{int(hoist)}_p2bv{p2_bv}_w{p2_w}"
                    try:
                        for _ in range(5):
                            srtc.compact_owner_readout_vjp_tc(
                                grad_output=go, q=q, event_k=ek, event_v_new=evn, event_g_cumsum=egc,
                                chunk_states=cs, initial_state=None, read_weight=rw_k4,
                                chunk_offsets=plans.chunk_offsets, chunk_lengths=plans.chunk_lengths,
                                owner_offsets=plans.owner_offsets, task_edge_ids=plans.task_edge_ids,
                                task_owner_local_rank=plans.task_owner_local_rank,
                                num_chunks=plans.num_chunks, num_edges=plans.num_edges, chunk_size=64,
                                scale=K ** -0.5, rows_per_task=rows_t, owner_queue=oq,
                                use_split_vjp=True, split_p1_qb=p1_qb, split_p1_warps=4,
                                split_p2_bv=p2_bv, split_p2_warps=p2_w,
                            )
                        torch.cuda.synchronize()
                        ts = []
                        for _ in range(25):
                            t0 = time.perf_counter()
                            srtc.compact_owner_readout_vjp_tc(
                                grad_output=go, q=q, event_k=ek, event_v_new=evn, event_g_cumsum=egc,
                                chunk_states=cs, initial_state=None, read_weight=rw_k4,
                                chunk_offsets=plans.chunk_offsets, chunk_lengths=plans.chunk_lengths,
                                owner_offsets=plans.owner_offsets, task_edge_ids=plans.task_edge_ids,
                                task_owner_local_rank=plans.task_owner_local_rank,
                                num_chunks=plans.num_chunks, num_edges=plans.num_edges, chunk_size=64,
                                scale=K ** -0.5, rows_per_task=rows_t, owner_queue=oq,
                                use_split_vjp=True, split_p1_qb=p1_qb, split_p1_warps=4,
                                split_p2_bv=p2_bv, split_p2_warps=p2_w,
                            )
                            torch.cuda.synchronize()
                            ts.append((time.perf_counter() - t0) * 1000.0)
                        ts.sort()
                        res[key] = round(ts[12], 3)
                    except Exception as exc:
                        res[key] = f"ERR:{exc}"
    srtc._SPLIT_P1_HOIST_HU = orig_hoist
    return res


def bench_decode(device: torch.device) -> dict:
    dec = {}
    for name, kw in [
        ("g64_official", dict(candidate="g64")),
        ("g64_opt", dict(candidate="g64_opt", fuse_abg_proj=True)),
        ("late7_k4_fused_dec", dict(candidate="d", layer_schedule="preset:d_late7", read_topk=4, opt_gdn_layers=True, fuse_abg_proj=True, rms_norm_dynamic=True)),
        ("late7_ew_entmax15_dec", dict(candidate="d", layer_schedule="preset:d_late7", read_topk=4, decoupled_write_gate=True, adaptive_k_mode="entmax15", adaptive_k_tau=9.0, opt_gdn_layers=True, fuse_abg_proj=True, rms_norm_dynamic=True)),
        ("gdn_h_swa", dict(candidate="g64_opt", hybrid_swa=True, swa_window_size=2048, fuse_abg_proj=True)),
        ("statemoe_h_12d_fused_dec", dict(candidate="d", hybrid_swa=True, swa_window_size=2048, layer_schedule="all", read_topk=4, opt_gdn_layers=True, fuse_abg_proj=True, rms_norm_dynamic=True)),
        ("statemoe_h_12d_ew_entmax15_dec", dict(candidate="d", hybrid_swa=True, swa_window_size=2048, layer_schedule="all", read_topk=4, decoupled_write_gate=True, adaptive_k_mode="entmax15", adaptive_k_tau=9.0, opt_gdn_layers=True, fuse_abg_proj=True, rms_norm_dynamic=True)),
    ]:
        m = build_unified_model(**kw).to(device).eval()
        res_b = {}
        for bs in (1, 8, 32):
            inp_pre = torch.randint(0, 32000, (bs, 256), device=device)
            inp_tok = torch.randint(0, 32000, (bs, 1), device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cache = Cache()
                _ = m(input_ids=inp_pre, past_key_values=cache, use_cache=True)
                for _ in range(5):
                    _ = m(input_ids=inp_tok, past_key_values=cache, use_cache=True)
                torch.cuda.synchronize()
                ts = []
                for _ in range(32):
                    t0 = time.perf_counter()
                    _ = m(input_ids=inp_tok, past_key_values=cache, use_cache=True)
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t0) * 1000.0)
                ts.sort()
                res_b[f"B{bs}_p50_ms"] = round(ts[16], 3)
                res_b[f"B{bs}_tok_s"] = round(bs * 1000.0 / ts[16], 1)
        dec[name] = res_b
        del m
        torch.cuda.empty_cache()
    return dec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    out = {
        "device": torch.cuda.get_device_name(device),
        "exact_op_ew_vs_coupled": bench_exact_op(device),
        "split_vjp_k4_tuning": bench_vjp_tuning(device),
        "fused_24l_decode_bench": bench_decode(device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
