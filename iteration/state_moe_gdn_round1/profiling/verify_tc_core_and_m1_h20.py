#!/usr/bin/env python3
"""H20 verification, component VJP parity, and micro-benchmark for TC sparse readout & M1."""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
from fla.ops.state_moe.mom import state_moe_mom_ref
from fla.ops.state_moe.mom_m1 import chunk_state_moe_m1
from fla.ops.state_moe.sparse_readout_tc import (
    build_fast_write_read_plans,
    compact_owner_readout_fwd_tc,
    compact_owner_readout_vjp_tc,
    fast_write_only_sparse_readout,
    gather_compact_kvgb,
)
from fla.ops.state_moe.static_chunk import static_state_moe_chunk
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2


def exact_fp32_readout_reference(
    q: torch.Tensor,
    event_k: torch.Tensor,
    event_u: torch.Tensor,
    event_g: torch.Tensor,
    chunk_states: torch.Tensor,
    initial_state: torch.Tensor | None,
    read_weight: torch.Tensor,
    plans,
    scale: float,
) -> torch.Tensor:
    """Independent exact FP32 autograd reference for sparse readout VJP parity."""
    batch, length, heads, key_dim = q.shape
    value_dim = event_u.shape[-1]
    topk = read_weight.shape[-1]
    q_flat = q.reshape(batch * length, heads, key_dim)
    rw_flat = read_weight.reshape(batch * length * topk)
    edge_out = torch.zeros((batch * length * topk, heads, value_dim), device=q.device, dtype=torch.float32)
    owner_offsets = plans.owner_offsets.tolist()
    chunk_offsets = plans.chunk_offsets.tolist()
    chunk_lengths = plans.chunk_lengths.tolist()
    for owner in range(plans.num_chunks):
        e0, e1 = owner_offsets[owner + 1], owner_offsets[owner + 2]
        if e0 >= e1:
            continue
        eids = plans.task_edge_ids[e0:e1].long()
        qids = eids // topk
        loc = plans.task_owner_local_rank[e0:e1].long()
        cs = chunk_offsets[owner]
        cl = chunk_lengths[owner]
        q_sub = q_flat.index_select(0, qids)  # [M, H, K]
        k_c = event_k[cs : cs + cl]           # [L, H, K]
        u_c = event_u[cs : cs + cl]           # [L, H, V]
        g_c = event_g[cs : cs + cl]           # [L, H]
        g_end = g_c.index_select(0, loc)      # [M, H]
        base = torch.einsum("mhk,hkv->mhv", q_sub, chunk_states[owner]) * torch.exp2(g_end).unsqueeze(-1)
        scores = torch.einsum("mhk,lhk->mhl", q_sub, k_c)
        pos = torch.arange(cl, device=q.device)
        mask = pos[None, :] <= loc[:, None]
        decay = torch.where(mask[:, None, :], torch.exp2((g_end[:, :, None] - g_c.transpose(0, 1)[None, :, :]).clamp(max=0.0)), 0.0)
        local = torch.einsum("mhl,lhv->mhv", scores * decay, u_c)
        y = (base + local) * scale * rw_flat.index_select(0, eids)[:, None, None]
        edge_out = edge_out.index_add(0, eids, y)
    if initial_state is not None and plans.init_offsets is not None:
        init_offsets = plans.init_offsets.tolist()
        num_experts = initial_state.shape[2]
        for stream in range(batch * num_experts):
            e0, e1 = init_offsets[stream], init_offsets[stream + 1]
            if e0 >= e1:
                continue
            b_id, e_id = stream // num_experts, stream % num_experts
            eids = plans.task_edge_ids[e0:e1].long()
            qids = eids // topk
            q_sub = q_flat.index_select(0, qids)
            y = torch.einsum("mhk,hkv->mhv", q_sub, initial_state[b_id, :, e_id]) * scale * rw_flat.index_select(0, eids)[:, None, None]
            edge_out = edge_out.index_add(0, eids, y)
    return edge_out.reshape(batch, length, topk, heads, value_dim).sum(dim=2)


def rel_err(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    af = a.detach().float()
    bf = b.detach().float()
    diff = (af - bf).abs()
    max_abs = float(diff.max().item())
    denom = float(bf.norm().item())
    rel_l2 = float(diff.norm().item() / max(denom, 1e-8))
    cos = float(F.cosine_similarity(af.reshape(-1), bf.reshape(-1), dim=0).item()) if af.numel() > 0 else 1.0
    return {"max_abs": max_abs, "rel_l2": rel_l2, "cos": cos}


def make_routes(batch: int, length: int, num_experts: int, topk: int, regime: str, device: torch.device, seed: int):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    if regime == "balanced":
        write_idx = torch.randint(0, num_experts, (batch, length), generator=gen, device=device, dtype=torch.int32)
        r0 = torch.randint(0, num_experts, (batch, length), generator=gen, device=device, dtype=torch.int32)
        r1 = (r0 + 1 + torch.randint(0, max(1, num_experts - 1), (batch, length), generator=gen, device=device, dtype=torch.int32)) % num_experts
        read_idx = torch.stack([r0, r1], dim=-1) if topk == 2 else r0.unsqueeze(-1)
    elif regime == "skewed50":
        u = torch.rand((batch, length), generator=gen, device=device)
        other = torch.randint(1, num_experts, (batch, length), generator=gen, device=device, dtype=torch.int32)
        write_idx = torch.where(u < 0.5, torch.zeros_like(other), other)
        u0 = torch.rand((batch, length), generator=gen, device=device)
        r0 = torch.where(u0 < 0.5, torch.zeros_like(other), torch.randint(1, num_experts, (batch, length), generator=gen, device=device, dtype=torch.int32))
        r1 = (r0 + 1) % num_experts
        read_idx = torch.stack([r0, r1], dim=-1) if topk == 2 else r0.unsqueeze(-1)
    elif regime == "collapsed100":
        write_idx = torch.zeros((batch, length), device=device, dtype=torch.int32)
        if topk == 2:
            r0 = torch.zeros((batch, length), device=device, dtype=torch.int32)
            r1 = torch.ones((batch, length), device=device, dtype=torch.int32) % num_experts
            read_idx = torch.stack([r0, r1], dim=-1)
        else:
            read_idx = write_idx.unsqueeze(-1)
    else:
        raise ValueError(regime)
    rw_logits = torch.randn((batch, length, topk), generator=gen, device=device, dtype=torch.float32)
    read_weight = torch.softmax(rw_logits, dim=-1)
    return write_idx, read_idx, read_weight


def check_component_vjp(
    name: str,
    *,
    batch: int,
    length: int,
    heads: int,
    key_dim: int,
    value_dim: int,
    num_experts: int,
    topk: int,
    regime: str,
    with_init: bool,
    zero_some_weights: bool,
    bv: int,
    deterministic_tape: bool,
    strong_decay: bool,
    seed: int,
) -> dict:
    device = torch.device("cuda")
    torch.manual_seed(seed)
    q = F.normalize(torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.bfloat16), dim=-1)
    k = F.normalize(torch.randn(batch, length, heads, key_dim, device=device, dtype=torch.bfloat16), dim=-1)
    v = torch.randn(batch, length, heads, value_dim, device=device, dtype=torch.bfloat16) * 0.5
    decay_scale = 0.8 if strong_decay else 0.08
    g = (-decay_scale * torch.rand(batch, length, heads, device=device, dtype=torch.float32) - 0.01)
    beta = torch.sigmoid(torch.randn(batch, length, heads, device=device, dtype=torch.float32))
    write_idx, read_idx, read_weight = make_routes(batch, length, num_experts, topk, regime, device, seed + 17)
    if zero_some_weights:
        read_weight = read_weight.clone()
        read_weight[:, ::3, 0] = 0.0
        read_weight[:, ::5, -1] = 0.0
    initial_state = (
        torch.randn(batch, heads, num_experts, key_dim, value_dim, device=device, dtype=torch.bfloat16) * 0.2
        if with_init
        else None
    )

    plans = build_fast_write_read_plans(
        write_idx, read_idx, num_experts, chunk_size=64, has_initial_state=with_init
    )
    event_k, event_v, event_g, event_beta = gather_compact_kvgb(k, v, g, beta, plans.sorted_token_ids)
    cu_seqlens = plans.stream_offsets.to(torch.long)
    event_g_cumsum = chunk_local_cumsum(
        g=event_g, chunk_size=64, scale=RCP_LN2, cu_seqlens=cu_seqlens,
        chunk_indices=plans.chunk_indices, output_dtype=torch.float32, use_gate=False,
    )
    w, u, _ = chunk_gated_delta_rule_fwd_intra(
        k=event_k, v=event_v, g=event_g_cumsum, beta=event_beta,
        cu_seqlens=cu_seqlens, chunk_indices=plans.chunk_indices, chunk_size=64,
    )
    compact_initial = (
        initial_state.permute(0, 2, 1, 3, 4).reshape(batch * num_experts, heads, key_dim, value_dim).contiguous()
        if with_init
        else None
    )
    chunk_states, event_v_new, _ = chunk_gated_delta_rule_fwd_h(
        k=event_k, w=w, u=u, g=event_g_cumsum, initial_state=compact_initial,
        output_final_state=False, chunk_size=64, cu_seqlens=cu_seqlens, chunk_indices=plans.chunk_indices,
    )
    scale = key_dim ** -0.5

    # TC forward & VJP
    out_tc = compact_owner_readout_fwd_tc(
        q=q,
        event_k=event_k,
        event_v_new=event_v_new,
        event_g_cumsum=event_g_cumsum,
        chunk_states=chunk_states,
        initial_state=initial_state,
        read_weight=read_weight,
        chunk_offsets=plans.chunk_offsets,
        chunk_lengths=plans.chunk_lengths,
        owner_offsets=plans.owner_offsets,
        task_edge_ids=plans.task_edge_ids,
        task_owner_local_rank=plans.task_owner_local_rank,
        num_chunks=plans.num_chunks,
        num_edges=plans.num_edges,
        chunk_size=64,
        scale=scale,
        init_offsets=plans.init_offsets,
        num_streams=batch * num_experts,
        bv=bv,
    )
    grad_out = torch.randn_like(out_tc)
    dq_tc, dek_tc, deu_tc, deg_tc, dh_tc, dinit_tc, drw_tc = compact_owner_readout_vjp_tc(
        grad_output=grad_out,
        q=q,
        event_k=event_k,
        event_v_new=event_v_new,
        event_g_cumsum=event_g_cumsum,
        chunk_states=chunk_states,
        initial_state=initial_state,
        read_weight=read_weight,
        chunk_offsets=plans.chunk_offsets,
        chunk_lengths=plans.chunk_lengths,
        owner_offsets=plans.owner_offsets,
        task_edge_ids=plans.task_edge_ids,
        task_owner_local_rank=plans.task_owner_local_rank,
        num_chunks=plans.num_chunks,
        num_edges=plans.num_edges,
        chunk_size=64,
        scale=scale,
        init_offsets=plans.init_offsets,
        num_streams=batch * num_experts,
        bv=bv,
        deterministic_tape=deterministic_tape,
    )

    # Exact FP32 autograd reference
    q_r = q.detach().float().requires_grad_(True)
    ek_r = event_k.squeeze(0).detach().float().requires_grad_(True)
    eu_r = event_v_new.squeeze(0).detach().float().requires_grad_(True)
    eg_r = event_g_cumsum.squeeze(0).detach().float().requires_grad_(True)
    h_r = chunk_states.squeeze(0).detach().float().requires_grad_(True)
    rw_r = read_weight.detach().float().requires_grad_(True)
    init_r = (
        initial_state.detach().float().requires_grad_(True)
        if with_init
        else None
    )
    out_ref = exact_fp32_readout_reference(
        q=q_r,
        event_k=ek_r,
        event_u=eu_r,
        event_g=eg_r,
        chunk_states=h_r,
        initial_state=init_r,
        read_weight=rw_r,
        plans=plans,
        scale=scale,
    )
    (out_ref * grad_out.float()).sum().backward()

    res = {
        "name": name,
        "fwd": rel_err(out_tc, out_ref),
        "dq": rel_err(dq_tc, q_r.grad),
        "d_event_k": rel_err(dek_tc, ek_r.grad),
        "d_event_u": rel_err(deu_tc, eu_r.grad),
        "d_event_g": rel_err(deg_tc, eg_r.grad),
        "d_chunk_states": rel_err(dh_tc, h_r.grad),
        "d_read_weight": rel_err(drw_tc, rw_r.grad),
    }
    if with_init:
        res["d_initial"] = rel_err(dinit_tc, init_r.grad)
    return res


def check_e2e_parity() -> dict:
    device = torch.device("cuda")
    results = {}

    # 1. End-to-end fast_write_only_sparse_readout vs static_state_moe_chunk (nonzero init + final_state)
    torch.manual_seed(101)
    B, T, H, K, V, E = 2, 193, 2, 64, 128, 8
    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), dim=-1)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16) * 0.5
    g = -0.15 * torch.rand(B, T, H, device=device, dtype=torch.float32) - 0.01
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32))
    write_idx, read_idx, read_weight = make_routes(B, T, E, 2, "skewed50", device, 102)
    init = torch.randn(B, H, E, K, V, device=device, dtype=torch.bfloat16) * 0.2
    grad_o = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16)
    grad_f = torch.randn(B, H, E, K, V, device=device, dtype=torch.bfloat16) * 0.1

    def run_fn(fn, **kw):
        tensors = [x.detach().clone().requires_grad_(True) for x in (q, k, v, g, beta, read_weight, init)]
        out, fin = fn(tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], write_idx, read_idx, tensors[5], initial_state=tensors[6], output_final_state=True, num_experts=E, **kw)
        loss = (out.float() * grad_o.float()).sum() + (fin.float() * grad_f.float()).sum()
        loss.backward()
        return out, fin, [t.grad for t in tensors]

    out_tc, fin_tc, grads_tc = run_fn(fast_write_only_sparse_readout, deterministic_tape=False)
    out_tape, fin_tape, grads_tape = run_fn(fast_write_only_sparse_readout, deterministic_tape=True)
    out_ref, fin_ref, grads_ref = run_fn(static_state_moe_chunk, checkpoint_chunks=False)
    names = ["dq", "dk", "dv", "dg", "dbeta", "d_read_weight", "d_init"]
    results["s_e2e_split_vs_ref"] = {
        "fwd": rel_err(out_tc, out_ref),
        "final_state": rel_err(fin_tc, fin_ref),
        **{n: rel_err(a, b) for n, a, b in zip(names, grads_tc, grads_ref)},
    }
    results["s_e2e_tape_vs_split"] = {
        "fwd": rel_err(out_tape, out_tc),
        "final_state": rel_err(fin_tape, fin_tc),
        **{n: rel_err(a, b) for n, a, b in zip(names, grads_tape, grads_tc)},
    }

    # 2. E=1 GDN exact recovery for S-TC and M1-opt
    torch.manual_seed(202)
    B1, T1, H1 = 1, 256, 8
    q1 = F.normalize(torch.randn(B1, T1, H1, K, device=device, dtype=torch.bfloat16), dim=-1)
    k1 = F.normalize(torch.randn(B1, T1, H1, K, device=device, dtype=torch.bfloat16), dim=-1)
    v1 = torch.randn(B1, T1, H1, V, device=device, dtype=torch.bfloat16) * 0.5
    g1 = -0.1 * torch.rand(B1, T1, H1, device=device, dtype=torch.float32) - 0.01
    b1 = torch.sigmoid(torch.randn(B1, T1, H1, device=device, dtype=torch.float32))
    w1 = torch.zeros(B1, T1, device=device, dtype=torch.int32)
    r1 = w1.unsqueeze(-1)
    rw1 = torch.ones(B1, T1, 1, device=device, dtype=torch.float32)
    go1 = torch.randn(B1, T1, H1, V, device=device, dtype=torch.bfloat16)

    def run_gdn():
        ts = [x.detach().clone().requires_grad_(True) for x in (q1, k1, v1, g1, b1)]
        o, _ = chunk_gated_delta_rule(ts[0], ts[1], ts[2], ts[3], ts[4], use_qk_l2norm_in_kernel=False, state_v_first=True)
        (o.float() * go1.float()).sum().backward()
        return o, [t.grad for t in ts]

    def run_s_e1():
        ts = [x.detach().clone().requires_grad_(True) for x in (q1, k1, v1, g1, b1)]
        o, _ = fast_write_only_sparse_readout(ts[0], ts[1], ts[2], ts[3], ts[4], w1, r1, rw1, num_experts=1)
        (o.float() * go1.float()).sum().backward()
        return o, [t.grad for t in ts]

    def run_m1_e1():
        ts = [x.detach().clone().requires_grad_(True) for x in (q1, k1, v1, g1, b1)]
        o, _ = chunk_state_moe_m1(ts[0], ts[1], ts[2], ts[3], ts[4], w1, None, None, num_experts=1, validate_routes=False)
        (o.float() * go1.float()).sum().backward()
        return o, [t.grad for t in ts]

    # Note: M1 uses use_qk_l2norm_in_kernel=True while inputs q1, k1 are already unit-norm!
    o_gdn, gr_gdn = run_gdn()
    o_s1, gr_s1 = run_s_e1()
    o_m1, gr_m1 = run_m1_e1()
    n5 = ["dq", "dk", "dv", "dg", "dbeta"]
    results["s_e1_vs_gdn"] = {"fwd": rel_err(o_s1, o_gdn), **{n: rel_err(a, b) for n, a, b in zip(n5, gr_s1, gr_gdn)}}
    results["m1_e1_vs_gdn"] = {"fwd": rel_err(o_m1, o_gdn), **{n: rel_err(a, b) for n, a, b in zip(n5, gr_m1, gr_gdn)}}

    # 3. M1-opt multi-expert parity vs state_moe_mom_ref (with nonzero initial_state + final_state)
    torch.manual_seed(303)
    wm, _, _ = make_routes(B, T, E, 1, "skewed50", device, 304)
    rm = wm.unsqueeze(-1)
    rwm = torch.ones(B, T, 1, device=device, dtype=torch.float32)
    ts_a = [x.detach().clone().requires_grad_(True) for x in (q, k, v, g, beta, init)]
    oa, fa = chunk_state_moe_m1(
        ts_a[0], ts_a[1], ts_a[2], ts_a[3], ts_a[4], wm, None, None,
        initial_state=ts_a[5], output_final_state=True, num_experts=E, validate_routes=False, state_v_first=True,
    )
    ((oa.float() * grad_o.float()).sum() + (fa.float() * grad_f.float()).sum()).backward()

    ts_b = [x.detach().clone().requires_grad_(True) for x in (q, k, v, g, beta, init)]
    ob, fb = state_moe_mom_ref(
        ts_b[0], ts_b[1], ts_b[2], ts_b[3], ts_b[4], wm, rm, rwm,
        initial_state=ts_b[5], output_final_state=True, num_experts=E,
    )
    ((ob.float() * grad_o.float()).sum() + (fb.float() * grad_f.float()).sum()).backward()
    n6 = ["dq", "dk", "dv", "dg", "dbeta", "d_init"]
    results["m1_multi_expert_vs_ref"] = {
        "fwd": rel_err(oa, ob),
        "final_state": rel_err(fa, fb),
        **{n: rel_err(a.grad, b.grad) for n, a, b in zip(n6, ts_a, ts_b)},
    }
    return results


def bench_op(fn, warmup: int = 8, iters: int = 25) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    fwd_times, bwd_times, tot_times = [], [], []
    for _ in range(iters):
        s0 = torch.cuda.Event(enable_timing=True)
        s1 = torch.cuda.Event(enable_timing=True)
        s2 = torch.cuda.Event(enable_timing=True)
        s0.record()
        loss = fn(split_events=(s1,))
        loss.backward()
        s2.record()
        torch.cuda.synchronize()
        fwd_times.append(s0.elapsed_time(s1))
        bwd_times.append(s1.elapsed_time(s2))
        tot_times.append(s0.elapsed_time(s2))
    fwd_times.sort()
    bwd_times.sort()
    tot_times.sort()
    mid = iters // 2
    return {
        "fwd_ms": round(fwd_times[mid], 4),
        "bwd_ms": round(bwd_times[mid], 4),
        "total_ms": round(tot_times[mid], 4),
    }


def run_benchmarks() -> dict:
    device = torch.device("cuda")
    H, K, V, E = 8, 64, 128, 16
    out = {}
    for length in (512, 2048, 4096, 8192):
        regimes = ("balanced", "skewed50", "collapsed100") if length == 4096 else ("balanced",)
        for regime in regimes:
            torch.manual_seed(400 + length)
            q = F.normalize(torch.randn(1, length, H, K, device=device, dtype=torch.bfloat16), dim=-1)
            k = F.normalize(torch.randn(1, length, H, K, device=device, dtype=torch.bfloat16), dim=-1)
            v = torch.randn(1, length, H, V, device=device, dtype=torch.bfloat16) * 0.5
            g = -0.05 * torch.rand(1, length, H, device=device, dtype=torch.float32) - 0.005
            beta = torch.sigmoid(torch.randn(1, length, H, device=device, dtype=torch.float32))
            write_idx, read_idx, read_weight = make_routes(1, length, E, 2, regime, device, 500 + length)
            grad_o = torch.randn(1, length, H, V, device=device, dtype=torch.bfloat16)

            def make_runner(mode: str, **kw):
                def _run(split_events=None):
                    tq = q.detach().requires_grad_(True)
                    tk = k.detach().requires_grad_(True)
                    tv = v.detach().requires_grad_(True)
                    tg = g.detach().requires_grad_(True)
                    tb = beta.detach().requires_grad_(True)
                    if mode == "g64":
                        y, _ = chunk_gated_delta_rule(tq, tk, tv, tg, tb, use_qk_l2norm_in_kernel=True, state_v_first=True)
                    elif mode == "m1":
                        y, _ = chunk_state_moe_m1(tq, tk, tv, tg, tb, write_idx, None, None, num_experts=E, validate_routes=False, state_v_first=True)
                    elif mode == "s_tc":
                        trw = read_weight.detach().requires_grad_(True)
                        y, _ = fast_write_only_sparse_readout(tq, tk, tv, tg, tb, write_idx, read_idx, trw, num_experts=E, **kw)
                    else:
                        raise ValueError(mode)
                    loss = (y * grad_o).sum()
                    if split_events is not None:
                        split_events[0].record()
                        return loss
                    loss.backward()
                    return None
                return _run

            key = f"T{length}_{regime}"
            entry = {}
            g64_m = bench_op(make_runner("g64"))
            m1_m = bench_op(make_runner("m1"))
            entry["g64"] = g64_m
            entry["m1_opt"] = {**m1_m, "ratio_vs_g64": round(m1_m["total_ms"] / g64_m["total_ms"], 3)}
            configs = [("s_tc_split_bv128_r256", {"bv": 128, "rows_per_task_bwd": 256, "deterministic_tape": False})]
            if length == 4096:
                configs.extend([
                    ("s_tc_split_bv64_r256", {"bv": 64, "rows_per_task_bwd": 256, "deterministic_tape": False}),
                    ("s_tc_split_bv128_r128", {"bv": 128, "rows_per_task_bwd": 128, "deterministic_tape": False}),
                    ("s_tc_split_bv128_r512", {"bv": 128, "rows_per_task_bwd": 512, "deterministic_tape": False}),
                    ("s_tc_tape_bv128_r256", {"bv": 128, "rows_per_task_bwd": 256, "deterministic_tape": True}),
                ])
            for cname, ckw in configs:
                sm = bench_op(make_runner("s_tc", **ckw))
                entry[cname] = {**sm, "ratio_vs_g64": round(sm["total_ms"] / g64_m["total_ms"], 3)}
            out[key] = entry
    return out


def profile_t4096() -> dict:
    device = torch.device("cuda")
    H, K, V, E, T = 8, 64, 128, 16, 4096
    torch.manual_seed(999)
    q = F.normalize(torch.randn(1, T, H, K, device=device, dtype=torch.bfloat16), dim=-1)
    k = F.normalize(torch.randn(1, T, H, K, device=device, dtype=torch.bfloat16), dim=-1)
    v = torch.randn(1, T, H, V, device=device, dtype=torch.bfloat16) * 0.5
    g = -0.05 * torch.rand(1, T, H, device=device, dtype=torch.float32) - 0.005
    beta = torch.sigmoid(torch.randn(1, T, H, device=device, dtype=torch.float32))
    write_idx, read_idx, read_weight = make_routes(1, T, E, 2, "balanced", device, 1000)
    grad_o = torch.randn(1, T, H, V, device=device, dtype=torch.bfloat16)

    profiles = {}
    for label in ("g64", "m1_opt", "s_tc_split", "s_tc_tape"):
        for _ in range(5):
            tq, tk, tv, tg, tb, trw = [x.detach().requires_grad_(True) for x in (q, k, v, g, beta, read_weight)]
            if label == "g64":
                y, _ = chunk_gated_delta_rule(tq, tk, tv, tg, tb, use_qk_l2norm_in_kernel=True, state_v_first=True)
            elif label == "m1_opt":
                y, _ = chunk_state_moe_m1(tq, tk, tv, tg, tb, write_idx, None, None, num_experts=E, validate_routes=False, state_v_first=True)
            elif label == "s_tc_split":
                y, _ = fast_write_only_sparse_readout(tq, tk, tv, tg, tb, write_idx, read_idx, trw, num_experts=E, deterministic_tape=False)
            else:
                y, _ = fast_write_only_sparse_readout(tq, tk, tv, tg, tb, write_idx, read_idx, trw, num_experts=E, deterministic_tape=True)
            (y * grad_o).sum().backward()
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        ) as prof:
            tq, tk, tv, tg, tb, trw = [x.detach().requires_grad_(True) for x in (q, k, v, g, beta, read_weight)]
            if label == "g64":
                y, _ = chunk_gated_delta_rule(tq, tk, tv, tg, tb, use_qk_l2norm_in_kernel=True, state_v_first=True)
            elif label == "m1_opt":
                y, _ = chunk_state_moe_m1(tq, tk, tv, tg, tb, write_idx, None, None, num_experts=E, validate_routes=False, state_v_first=True)
            elif label == "s_tc_split":
                y, _ = fast_write_only_sparse_readout(tq, tk, tv, tg, tb, write_idx, read_idx, trw, num_experts=E, deterministic_tape=False)
            else:
                y, _ = fast_write_only_sparse_readout(tq, tk, tv, tg, tb, write_idx, read_idx, trw, num_experts=E, deterministic_tape=True)
            (y * grad_o).sum().backward()
            torch.cuda.synchronize()
        rows = []
        for evt in sorted(prof.key_averages(), key=lambda e: e.self_device_time_total, reverse=True)[:18]:
            if evt.self_device_time_total > 0:
                rows.append({
                    "name": evt.key[:80],
                    "cuda_us": round(evt.self_device_time_total, 2),
                    "cpu_us": round(evt.self_cpu_time_total, 2),
                    "calls": evt.count,
                })
        profiles[label] = rows
    return profiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    report = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "component_vjp": [],
    }
    cases = [
        dict(name="balanced_T512_bv128_split", batch=1, length=512, heads=8, key_dim=64, value_dim=128, num_experts=16, topk=2, regime="balanced", with_init=False, zero_some_weights=False, bv=128, deterministic_tape=False, strong_decay=False, seed=11),
        dict(name="balanced_T512_bv128_tape", batch=1, length=512, heads=8, key_dim=64, value_dim=128, num_experts=16, topk=2, regime="balanced", with_init=False, zero_some_weights=False, bv=128, deterministic_tape=True, strong_decay=False, seed=11),
        dict(name="skewed_B2_T257_init_w0_bv64_split", batch=2, length=257, heads=2, key_dim=64, value_dim=128, num_experts=8, topk=2, regime="skewed50", with_init=True, zero_some_weights=True, bv=64, deterministic_tape=False, strong_decay=True, seed=22),
        dict(name="skewed_B2_T257_init_w0_bv128_tape", batch=2, length=257, heads=2, key_dim=64, value_dim=128, num_experts=8, topk=2, regime="skewed50", with_init=True, zero_some_weights=True, bv=128, deterministic_tape=True, strong_decay=True, seed=22),
        dict(name="collapsed100_T512_init_bv128_split", batch=1, length=512, heads=4, key_dim=64, value_dim=128, num_experts=8, topk=2, regime="collapsed100", with_init=True, zero_some_weights=True, bv=128, deterministic_tape=False, strong_decay=False, seed=33),
        dict(name="collapsed100_T512_init_bv128_tape", batch=1, length=512, heads=4, key_dim=64, value_dim=128, num_experts=8, topk=2, regime="collapsed100", with_init=True, zero_some_weights=True, bv=128, deterministic_tape=True, strong_decay=False, seed=33),
    ]
    for c in cases:
        report["component_vjp"].append(check_component_vjp(**c))
    report["e2e_parity"] = check_e2e_parity()
    report["benchmarks"] = run_benchmarks()
    report["profiler_t4096"] = profile_t4096()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({
        "component_vjp": [
            {k: (round(v["rel_l2"], 5) if isinstance(v, dict) else v) for k, v in item.items()}
            for item in report["component_vjp"]
        ],
        "e2e_parity": {
            k: {m: round(v["rel_l2"], 5) for m, v in d.items()}
            for k, d in report["e2e_parity"].items()
        },
        "benchmarks": report["benchmarks"],
    }, indent=2))
    print("=== PROFILER T4096 TOP KERNELS ===")
    for label, rows in report["profiler_t4096"].items():
        print(f"--- {label} ---")
        for r in rows[:10]:
            print(f"  {r['cuda_us']:8.1f} us (cpu {r['cpu_us']:7.1f} us, x{r['calls']:2d}) {r['name']}")


if __name__ == "__main__":
    main()
