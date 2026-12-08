#!/usr/bin/env python3
"""H20 verification, causality, C_t invariance, and operator benchmark for B-TC, D-TC, and M2-TC."""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.state_moe.boundary import state_moe_boundary_ref
from fla.ops.state_moe.boundary_tc import fast_boundary_state_moe
from fla.ops.state_moe.exact import exact_projected_state_routing
from fla.ops.state_moe.exact_tc import fast_exact_projected_state_routing
from fla.ops.state_moe.mom_m1 import chunk_state_moe_m1
from fla.ops.state_moe.sparse_readout_tc import fast_write_only_sparse_readout


def rel_err(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    af = a.detach().float()
    bf = b.detach().float()
    diff = (af - bf).abs()
    max_abs = float(diff.max().item())
    denom = float(bf.norm().item())
    rel_l2 = float(diff.norm().item() / max(denom, 1e-8))
    cos = float(F.cosine_similarity(af.reshape(-1), bf.reshape(-1), dim=0).item()) if af.numel() > 0 else 1.0
    return {"max_abs": round(max_abs, 6), "rel_l2": round(rel_l2, 6), "cos": round(cos, 6)}


def verify_boundary() -> dict:
    device = torch.device("cuda")
    res = {}

    # B1 & B2: Non-multiple T=137, B=2, refresh_interval=32 != chunk_size=64, nonzero init, gamma [B,T,H]
    torch.manual_seed(1101)
    B, T, H, K, V, E, R = 2, 137, 2, 64, 128, 8, 4
    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), dim=-1)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16) * 0.5
    g = -0.10 * torch.rand(B, T, H, device=device, dtype=torch.float32) - 0.01
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32))
    route_keys = F.normalize(torch.randn(E, K, device=device, dtype=torch.float32), dim=-1)
    index_proj = torch.randn(K, R, device=device, dtype=torch.float32) * (K**-0.5)
    gamma = F.softplus(torch.randn(B, T, H, device=device, dtype=torch.float32) * 0.3)
    init = torch.randn(B, H, E, K, V, device=device, dtype=torch.bfloat16) * 0.25
    grad_o = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16)
    grad_f = torch.randn(B, H, E, K, V, device=device, dtype=torch.bfloat16) * 0.1
    scale = K**-0.5

    def run_b(use_tc: bool, **kw):
        ts = [x.detach().clone().requires_grad_(True) for x in (q, k, v, g, beta, route_keys, index_proj, gamma, init)]
        if use_tc:
            out, fin, meta = fast_boundary_state_moe(
                ts[0], ts[1], ts[2], ts[3], ts[4], ts[5],
                index_proj=ts[6], gamma=ts[7], initial_state=ts[8],
                refresh_interval=32, read_topk=2, chunk_size=64, scale=scale,
                output_final_state=True, return_metadata=True, **kw,
            )
        else:
            out, fin, meta = state_moe_boundary_ref(
                ts[0], ts[1], ts[2], ts[3], ts[4], ts[5],
                index_proj=ts[6], gamma=ts[7], initial_state=ts[8],
                refresh_interval=32, kernel_tile_size=64, read_topk=2, scale=scale,
                output_final_state=True, return_metadata=True,
            )
        loss = (out.float() * grad_o.float()).sum() + (fin.float() * grad_f.float()).sum()
        loss.backward()
        return out, fin, meta, [t.grad for t in ts]

    out_tc, fin_tc, meta_tc, gr_tc = run_b(True)
    out_ref, fin_ref, meta_ref, gr_ref = run_b(False)
    names = ["dq", "dk", "dv", "dg", "dbeta", "d_route_keys", "d_index_proj", "d_gamma", "d_init"]
    idx_match = float((meta_tc["read_idx"].long() == meta_ref["read_idx"].long()).float().mean().item())
    res["b_nonmult_w32_c64_vs_ref"] = {
        "read_idx_match_rate": idx_match,
        "fwd": rel_err(out_tc, out_ref),
        "final_state": rel_err(fin_tc, fin_ref),
        "read_weight": rel_err(meta_tc["read_weight"], meta_ref["read_weight"]),
        **{n: rel_err(a, b) for n, a, b in zip(names, gr_tc, gr_ref)},
    }

    # Isolated cross-window index-only gradient check (loss ONLY on read_logits, zero content grad)
    ts_tc = [x.detach().clone().requires_grad_(True) for x in (q, k, v, g, beta, route_keys, index_proj, gamma, init)]
    _, _, meta_io = fast_boundary_state_moe(
        ts_tc[0], ts_tc[1], ts_tc[2], ts_tc[3], ts_tc[4], ts_tc[5],
        index_proj=ts_tc[6], gamma=ts_tc[7], initial_state=ts_tc[8],
        refresh_interval=32, read_topk=2, chunk_size=64, scale=scale,
        index_only_scan=True, return_metadata=True,
    )
    grad_rw = torch.randn_like(meta_io["read_weight"])
    (meta_io["read_weight"] * grad_rw).sum().backward()

    # Independent differentiable FP32 recurrent oracle for cross-window read_weight
    ts_rf = [x.detach().clone().requires_grad_(True) for x in (q, k, v, g, beta, route_keys, index_proj, gamma, init)]
    q_r, k_r, v_r, g_r, b_r, rk_r, ip_r, gm_r, init_r = [x.float() for x in ts_rf]
    state_r = init_r
    w_idx_ref = meta_io["write_idx"].long()
    r_idx_ref = meta_io["read_idx"].long()
    rw_list = []
    for w0 in range(0, T, 32):
        w1 = min(T, w0 + 32)
        z_b = state_r[..., :R]
        qw = q_r[:, w0:w1]
        base_w = torch.einsum("bthk,ek->bthe", qw, rk_r) * scale
        iq_w = torch.einsum("bthk,kr->bthr", qw, ip_r)
        iv_w = torch.einsum("bthk,bhekr->bther", qw, z_b)
        dyn_w = (iv_w * iq_w.unsqueeze(-2)).sum(dim=-1)
        logits_w = (base_w + gm_r[:, w0:w1].unsqueeze(-1) * dyn_w).mean(dim=2)
        rw_w = torch.softmax(logits_w.gather(-1, r_idx_ref[:, w0:w1]), dim=-1)
        rw_list.append(rw_w)
        for t in range(w0, w1):
            wt = w_idx_ref[:, t]
            idx_g = wt[:, None, None, None, None].expand(B, H, 1, K, V)
            sw = state_r.gather(2, idx_g).squeeze(2) * g_r[:, t].exp()[:, :, None, None]
            kt = k_r[:, t]
            ut = b_r[:, t, :, None] * (v_r[:, t] - torch.einsum("bhk,bhkv->bhv", kt, sw))
            state_r = state_r.scatter(2, idx_g, (sw + kt[:, :, :, None] * ut[:, :, None, :]).unsqueeze(2))
    rw_ref_all = torch.cat(rw_list, dim=1)
    (rw_ref_all * grad_rw).sum().backward()
    res["b_index_only_cross_window_grad"] = {
        "dv_nonzero_norm": round(float(ts_tc[2].grad.float().norm().item()), 6),
        "dk_nonzero_norm": round(float(ts_tc[1].grad.float().norm().item()), 6),
        **{n: rel_err(a.grad, b.grad) for n, a, b in zip(names, ts_tc, ts_rf)},
    }

    # gamma=0 == strict S-TC
    gamma0 = torch.zeros_like(gamma)
    o_b0, _, m_b0 = fast_boundary_state_moe(
        q, k, v, g, beta, route_keys, index_proj=index_proj, gamma=gamma0,
        initial_state=init, refresh_interval=32, read_topk=2, chunk_size=64, scale=scale, return_metadata=True,
    )
    o_s0, _ = fast_write_only_sparse_readout(
        q, k, v, g, beta, m_b0["write_idx"], m_b0["read_idx"], m_b0["read_weight"],
        num_experts=E, chunk_size=64, scale=scale, initial_state=init,
    )
    res["b_gamma0_eq_s_tc"] = rel_err(o_b0, o_s0)
    print("[DONE] verify_boundary", flush=True)
    return res


def verify_exact() -> dict:
    device = torch.device("cuda")
    res = {}

    # D1: Non-multiple T=137, B=2, nonzero init, output_final_state=True vs token-by-token reference
    torch.manual_seed(2201)
    B, T, H, K, V, E, R = 2, 137, 2, 64, 128, 8, 4
    q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16) * 0.5
    g = -0.10 * torch.rand(B, T, H, device=device, dtype=torch.float32) - 0.01
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32))
    address = torch.randn(E, K, device=device, dtype=torch.float32) * (K**-0.5)
    index_proj = torch.randn(K, R, device=device, dtype=torch.float32) * (K**-0.5)
    gamma = torch.full((H,), 0.4, device=device, dtype=torch.float32)
    init = torch.randn(B, H, E, K, V, device=device, dtype=torch.bfloat16) * 0.25
    grad_o = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16)
    grad_f = torch.randn(B, H, E, K, V, device=device, dtype=torch.bfloat16) * 0.1

    def run_d_tc(ct: int = 64, forced_read=None):
        ts = [x.detach().clone().requires_grad_(True) for x in (q, k, v, g, beta, address, index_proj, gamma, init)]
        out, fin, meta = fast_exact_projected_state_routing(
            ts[0], ts[1], ts[2], ts[3], ts[4], ts[5], ts[6], ts[7],
            read_topk=2, index_dim=R, routing_chunk_size=ct, write_chunk_size=64,
            initial_state=ts[8], output_final_state=True, forced_read_idx=forced_read, return_metadata=True,
        )
        loss = (out.float() * grad_o.float()).sum() + (fin.float() * grad_f.float()).sum()
        loss.backward()
        return out, fin, meta, [t.grad for t in ts]

    def run_d_ref():
        ts = [x.detach().clone().requires_grad_(True) for x in (q, k, v, g, beta, address, index_proj, gamma, init)]
        out, fin, meta = exact_projected_state_routing(
            ts[0], ts[1], ts[2], ts[3], ts[4], ts[5], ts[6], ts[7],
            read_topk=2, index_dim=R, chunk_size=64,
            initial_state=ts[8], use_checkpoint=False, return_final_state=True,
            return_metadata=True, _transition_first=False,
        )
        loss = (out.float() * grad_o.float()).sum() + (fin.float() * grad_f.float()).sum()
        loss.backward()
        return out, fin, meta, [t.grad for t in ts]

    out_tc, fin_tc, meta_tc, gr_tc = run_d_tc(ct=64)
    out_ref, fin_ref, meta_ref, gr_ref = run_d_ref()
    names = ["dq", "dk", "dv", "dg", "dbeta", "d_address", "d_index_proj", "d_gamma", "d_init"]
    idx_match = float((meta_tc["read_idx"].long() == meta_ref.read_expert.long()).float().mean().item())
    res["d_nonmult_T137_vs_token_ref"] = {
        "read_idx_match_rate": idx_match,
        "read_scores": rel_err(meta_tc["read_scores"], meta_ref.read_scores),
        "dynamic_scores": rel_err(meta_tc["dynamic_scores"], meta_ref.dynamic_read_scores),
        "fwd": rel_err(out_tc, out_ref),
        "final_state": rel_err(fin_tc, fin_ref),
        **{n: rel_err(a, b) for n, a, b in zip(names, gr_tc, gr_ref)},
    }

    # D2: C_t invariance (CT=32 vs CT=64 vs CT=128)
    out_32, fin_32, meta_32, gr_32 = run_d_tc(ct=32)
    out_128, fin_128, meta_128, gr_128 = run_d_tc(ct=128)
    res["d_ct32_vs_ct64"] = {
        "read_idx_match_rate": float((meta_32["read_idx"] == meta_tc["read_idx"]).float().mean().item()),
        "read_scores": rel_err(meta_32["read_scores"], meta_tc["read_scores"]),
        "fwd": rel_err(out_32, out_tc),
        **{n: rel_err(a, b) for n, a, b in zip(names, gr_32, gr_tc)},
    }
    res["d_ct128_vs_ct64"] = {
        "read_idx_match_rate": float((meta_128["read_idx"] == meta_tc["read_idx"]).float().mean().item()),
        "read_scores": rel_err(meta_128["read_scores"], meta_tc["read_scores"]),
        "fwd": rel_err(out_128, out_tc),
        **{n: rel_err(a, b) for n, a, b in zip(names, gr_128, gr_tc)},
    }

    # D3: Strict causality (future perturbation at t >= 73 must cause EXACT 0 diff for t < 73)
    t_cut = 73
    k_pert = k.clone()
    v_pert = v.clone()
    g_pert = g.clone()
    k_pert[:, t_cut:] = torch.randn_like(k_pert[:, t_cut:])
    v_pert[:, t_cut:] = torch.randn_like(v_pert[:, t_cut:])
    g_pert[:, t_cut:] = -0.5
    o_orig, _, m_orig = fast_exact_projected_state_routing(
        q, k, v, g, beta, address, index_proj, gamma,
        read_topk=2, index_dim=R, routing_chunk_size=64, initial_state=None, return_metadata=True,
    )
    o_pert, _, m_pert = fast_exact_projected_state_routing(
        q, k_pert, v_pert, g_pert, beta, address, index_proj, gamma,
        read_topk=2, index_dim=R, routing_chunk_size=64, initial_state=None, return_metadata=True,
    )
    res["d_causality_future_pert"] = {
        "prefix_output_max_abs": float((o_orig[:, :t_cut] - o_pert[:, :t_cut]).abs().max().item()),
        "prefix_scores_max_abs": float((m_orig["read_scores"][:, :t_cut] - m_pert["read_scores"][:, :t_cut]).abs().max().item()),
        "prefix_read_idx_exact": bool(torch.equal(m_orig["read_idx"][:, :t_cut], m_pert["read_idx"][:, :t_cut])),
        "suffix_output_changed": float((o_orig[:, t_cut:] - o_pert[:, t_cut:]).abs().max().item()),
    }

    # D4: gamma=0 == strict S-TC
    gamma0 = torch.zeros_like(gamma)
    o_d0, _, m_d0 = fast_exact_projected_state_routing(
        q, k, v, g, beta, address, index_proj, gamma0,
        read_topk=2, index_dim=R, routing_chunk_size=64, initial_state=init, return_metadata=True,
    )
    q_n = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(q.dtype)
    k_n = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(k.dtype)
    o_s0, _ = fast_write_only_sparse_readout(
        q_n, k_n, v, g, beta * m_d0["write_gate"].unsqueeze(-1),
        m_d0["write_idx"], m_d0["read_idx"], m_d0["read_weight"],
        num_experts=E, chunk_size=64, initial_state=init,
    )
    res["d_gamma0_eq_s_tc"] = rel_err(o_d0, o_s0)
    print("[DONE] verify_exact", flush=True)
    return res


def bench_op(fn, warmup: int = 8, iters: int = 25) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    fwds, bwds, tots = [], [], []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e0.record()
        loss = fn(split_event=e1)
        loss.backward()
        e2.record()
        torch.cuda.synchronize()
        fwds.append(e0.elapsed_time(e1))
        bwds.append(e1.elapsed_time(e2))
        tots.append(e0.elapsed_time(e2))
    fwds.sort(); bwds.sort(); tots.sort()
    m = iters // 2
    return {"fwd_ms": round(fwds[m], 4), "bwd_ms": round(bwds[m], 4), "total_ms": round(tots[m], 4)}


def run_all_op_benchmarks() -> dict:
    device = torch.device("cuda")
    H, K, V, E, R = 8, 64, 128, 16, 4
    out = {}
    for length in (4096, 8192):
        torch.manual_seed(700 + length)
        q = F.normalize(torch.randn(1, length, H, K, device=device, dtype=torch.bfloat16), dim=-1)
        k = F.normalize(torch.randn(1, length, H, K, device=device, dtype=torch.bfloat16), dim=-1)
        v = torch.randn(1, length, H, V, device=device, dtype=torch.bfloat16) * 0.5
        g = -0.05 * torch.rand(1, length, H, device=device, dtype=torch.float32) - 0.005
        beta = torch.sigmoid(torch.randn(1, length, H, device=device, dtype=torch.float32))
        route_keys = F.normalize(torch.randn(E, K, device=device, dtype=torch.float32), dim=-1)
        index_proj = torch.randn(K, R, device=device, dtype=torch.float32) * (K**-0.5)
        gamma_bth = F.softplus(torch.randn(1, length, H, device=device, dtype=torch.float32) * 0.2)
        gamma_h = torch.full((H,), 0.2, device=device, dtype=torch.float32)
        write_idx = torch.randint(0, E, (1, length), device=device, dtype=torch.int32)
        r0 = write_idx
        r1 = (r0 + 1 + torch.randint(0, E - 1, (1, length), device=device, dtype=torch.int32)) % E
        read_idx = torch.stack([r0, r1], dim=-1)
        read_weight = torch.softmax(torch.randn(1, length, 2, device=device, dtype=torch.float32), dim=-1)
        grad_o = torch.randn(1, length, H, V, device=device, dtype=torch.bfloat16)

        def make_fn(kind: str):
            def _run(split_event=None):
                tq = q.detach().requires_grad_(True)
                tk = k.detach().requires_grad_(True)
                tv = v.detach().requires_grad_(True)
                tg = g.detach().requires_grad_(True)
                tb = beta.detach().requires_grad_(True)
                if kind == "g64":
                    y, _ = chunk_gated_delta_rule(tq, tk, tv, tg, tb, use_qk_l2norm_in_kernel=True, state_v_first=True)
                elif kind == "m1":
                    y, _ = chunk_state_moe_m1(tq, tk, tv, tg, tb, write_idx, None, None, num_experts=E, validate_routes=False, state_v_first=True)
                elif kind == "m2_s_tc":
                    trw = read_weight.detach().requires_grad_(True)
                    y, _ = fast_write_only_sparse_readout(tq, tk, tv, tg, tb, write_idx, read_idx, trw, num_experts=E)
                elif kind == "b_tc":
                    trk = route_keys.detach().requires_grad_(True)
                    tip = index_proj.detach().requires_grad_(True)
                    tgm = gamma_bth.detach().requires_grad_(True)
                    y, _ = fast_boundary_state_moe(tq, tk, tv, tg, tb, trk, index_proj=tip, gamma=tgm, write_idx=write_idx, refresh_interval=64, read_topk=2)
                elif kind == "d_tc":
                    trk = route_keys.detach().requires_grad_(True)
                    tip = index_proj.detach().requires_grad_(True)
                    tgm = gamma_h.detach().requires_grad_(True)
                    y, _ = fast_exact_projected_state_routing(tq, tk, tv, tg, tb, trk, tip, tgm, read_topk=2, index_dim=R, routing_chunk_size=64, normalize_qk=False, normalize_address=False, write_idx=write_idx, write_gate=torch.ones(1, length, device=device))
                else:
                    raise ValueError(kind)
                loss = (y * grad_o).sum()
                if split_event is not None:
                    split_event.record()
                    return loss
                loss.backward()
                return None
            return _run

        g64_m = bench_op(make_fn("g64"))
        entry = {"g64": g64_m}
        for kind in ("m1", "m2_s_tc", "b_tc", "d_tc"):
            m = bench_op(make_fn(kind))
            entry[kind] = {**m, "ratio_vs_g64": round(m["total_ms"] / g64_m["total_ms"], 3)}
        out[f"T{length}_balanced"] = entry
        print(f"[DONE] bench T{length}: {entry}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()
    report = {
        "device": torch.cuda.get_device_name(0),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "boundary": verify_boundary(),
        "exact": verify_exact(),
        "benchmarks": run_all_op_benchmarks(),
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print("=== SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
