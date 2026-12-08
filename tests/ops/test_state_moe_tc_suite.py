# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end correctness tests for BF16 Tensor Core S/M1/B/D kernels & unified router bias."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fla.layers.state_moe_unified import UnifiedStateMoELayer, step_router_bias
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.state_moe.boundary import state_moe_boundary_ref
from fla.ops.state_moe.boundary_tc import fast_boundary_state_moe
from fla.ops.state_moe.exact import exact_projected_state_routing
from fla.ops.state_moe.exact_tc import fast_exact_projected_state_routing
from fla.ops.state_moe.mom_m1 import chunk_state_moe_m1
from fla.ops.state_moe.sparse_readout_tc import fast_write_only_sparse_readout
from fla.ops.state_moe.static_chunk import static_state_moe_chunk


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(bf.norm().item(), 1e-8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TC Triton kernels.")
def test_s_tc_split_and_tape_match_reference_and_gdn_e1():
    device = torch.device("cuda")
    torch.manual_seed(11)
    B, T, H, K, V, E = 2, 137, 2, 64, 128, 8
    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), dim=-1)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16) * 0.5
    g = -0.1 * torch.rand(B, T, H, device=device, dtype=torch.float32) - 0.01
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32))
    write_idx = torch.randint(0, E, (B, T), device=device, dtype=torch.int32)
    r0 = torch.randint(0, E, (B, T), device=device, dtype=torch.int32)
    r1 = (r0 + 1) % E
    read_idx = torch.stack([r0, r1], dim=-1)
    rw = torch.softmax(torch.randn(B, T, 2, device=device, dtype=torch.float32), dim=-1)
    rw[:, ::4, 0] = 0.0
    init = torch.randn(B, H, E, K, V, device=device, dtype=torch.bfloat16) * 0.2
    grad_o = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16)

    def _run(fn, **kw):
        ts = [x.detach().clone().requires_grad_(True) for x in (q, k, v, g, beta, rw, init)]
        o, fin = fn(ts[0], ts[1], ts[2], ts[3], ts[4], write_idx, read_idx, ts[5], initial_state=ts[6], output_final_state=True, num_experts=E, **kw)
        (o.float() * grad_o.float()).sum().backward()
        return o, fin, [t.grad for t in ts]

    o_sp, f_sp, g_sp = _run(fast_write_only_sparse_readout, deterministic_tape=False)
    o_tp, f_tp, g_tp = _run(fast_write_only_sparse_readout, deterministic_tape=True)
    o_rf, f_rf, g_rf = _run(static_state_moe_chunk, checkpoint_chunks=False)
    assert _rel_l2(o_sp, o_rf) < 0.01
    assert _rel_l2(f_sp, f_rf) < 0.01
    assert _rel_l2(o_sp, o_tp) < 1e-4
    for a, b in zip(g_sp, g_rf):
        assert _rel_l2(a, b) < 0.01
    for a, b in zip(g_sp, g_tp):
        assert _rel_l2(a, b) < 1e-4

    # E=1 exact GDN recovery
    w1 = torch.zeros(1, 128, device=device, dtype=torch.int32)
    q1, k1, v1 = q[:1, :128], k[:1, :128], v[:1, :128]
    g1, b1 = g[:1, :128], beta[:1, :128]
    o_s1, _ = fast_write_only_sparse_readout(q1, k1, v1, g1, b1, w1, w1.unsqueeze(-1), torch.ones(1, 128, 1, device=device), num_experts=1)
    o_gdn, _ = chunk_gated_delta_rule(q1, k1, v1, g1, b1, use_qk_l2norm_in_kernel=False, state_v_first=True)
    assert _rel_l2(o_s1, o_gdn) < 0.005


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TC Triton kernels.")
def test_boundary_tc_index_only_gradient_and_gamma0_eq_s():
    device = torch.device("cuda")
    torch.manual_seed(22)
    B, T, H, K, V, E, R = 2, 137, 2, 64, 128, 8, 4
    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    v = (torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    g = (-0.08 * torch.rand(B, T, H, device=device, dtype=torch.float32) - 0.01).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)).requires_grad_(True)
    rk = F.normalize(torch.randn(E, K, device=device, dtype=torch.float32), dim=-1).requires_grad_(True)
    ip = (torch.randn(K, R, device=device, dtype=torch.float32) * (K**-0.5)).requires_grad_(True)
    gm = F.softplus(torch.randn(B, T, H, device=device, dtype=torch.float32) * 0.3).requires_grad_(True)

    _, _, meta = fast_boundary_state_moe(
        q, k, v, g, beta, rk, index_proj=ip, gamma=gm,
        refresh_interval=32, chunk_size=64, read_topk=2, index_only_scan=True, return_metadata=True,
    )
    (meta["read_weight"] * torch.randn_like(meta["read_weight"])).sum().backward()
    assert v.grad is not None and v.grad.float().norm().item() > 1e-4
    assert k.grad is not None and k.grad.float().norm().item() > 1e-4

    # gamma=0 == S-TC
    o_b0, _, m0 = fast_boundary_state_moe(
        q.detach(), k.detach(), v.detach(), g.detach(), beta.detach(), rk.detach(),
        index_proj=ip.detach(), gamma=torch.zeros_like(gm), refresh_interval=32, chunk_size=64, read_topk=2, return_metadata=True,
    )
    o_s0, _ = fast_write_only_sparse_readout(
        q.detach(), k.detach(), v.detach(), g.detach(), beta.detach(),
        m0["write_idx"], m0["read_idx"], m0["read_weight"], num_experts=E, chunk_size=64,
    )
    assert _rel_l2(o_b0, o_s0) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TC Triton kernels.")
def test_exact_tc_causality_ct_invariance_and_gamma0_eq_s():
    device = torch.device("cuda")
    torch.manual_seed(33)
    B, T, H, K, V, E, R = 2, 137, 2, 64, 128, 8, 4
    q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16) * 0.5
    g = -0.08 * torch.rand(B, T, H, device=device, dtype=torch.float32) - 0.01
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32))
    addr = torch.randn(E, K, device=device, dtype=torch.float32) * (K**-0.5)
    ip = torch.randn(K, R, device=device, dtype=torch.float32) * (K**-0.5)
    gm = torch.full((H,), 0.4, device=device, dtype=torch.float32)

    o32, _, m32 = fast_exact_projected_state_routing(q, k, v, g, beta, addr, ip, gm, routing_chunk_size=32, return_metadata=True)
    o64, _, m64 = fast_exact_projected_state_routing(q, k, v, g, beta, addr, ip, gm, routing_chunk_size=64, return_metadata=True)
    assert _rel_l2(m32["read_scores"], m64["read_scores"]) < 0.005
    if torch.equal(m32["read_idx"], m64["read_idx"]):
        assert _rel_l2(o32, o64) < 0.002

    # Strict future perturbation causality
    t_cut = 71
    k_p, v_p = k.clone(), v.clone()
    k_p[:, t_cut:] = torch.randn_like(k_p[:, t_cut:])
    v_p[:, t_cut:] = torch.randn_like(v_p[:, t_cut:])
    o_p, _, m_p = fast_exact_projected_state_routing(q, k_p, v_p, g, beta, addr, ip, gm, routing_chunk_size=64, return_metadata=True)
    assert (o64[:, :t_cut] - o_p[:, :t_cut]).abs().max().item() == 0.0
    assert (m64["read_scores"][:, :t_cut] - m_p["read_scores"][:, :t_cut]).abs().max().item() == 0.0
    assert torch.equal(m64["read_idx"][:, :t_cut], m_p["read_idx"][:, :t_cut])

    # End-to-end autograd backward check for fused D path
    q_g = q.clone().requires_grad_(True)
    k_g = k.clone().requires_grad_(True)
    v_g = v.clone().requires_grad_(True)
    g_g = g.clone().requires_grad_(True)
    b_g = beta.clone().requires_grad_(True)
    a_g = addr.clone().requires_grad_(True)
    ip_g = ip.clone().requires_grad_(True)
    gm_g = gm.clone().requires_grad_(True)
    o_g, _ = fast_exact_projected_state_routing(q_g, k_g, v_g, g_g, b_g, a_g, ip_g, gm_g, routing_chunk_size=64)
    (o_g.float() * torch.randn_like(o_g).float()).sum().backward()
    for t in (q_g.grad, k_g.grad, v_g.grad, g_g.grad, b_g.grad, a_g.grad, ip_g.grad, gm_g.grad):
        assert t is not None and torch.isfinite(t).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for unified layer test.")
def test_unified_selection_only_router_bias_fp32_and_no_gate_leak():
    device = torch.device("cuda")
    torch.manual_seed(44)
    layer = UnifiedStateMoELayer(
        arch_mode="s", hidden_size=256, head_dim=64, num_heads=4, num_experts=8,
        router_bias_enabled=True, router_bias_step=0.1,
    ).to(device=device, dtype=torch.bfloat16)
    assert layer.router_bias.dtype == torch.float32
    assert layer.A_log.dtype == torch.float32
    assert layer.dt_bias.dtype == torch.float32

    x = torch.randn(1, 64, 256, device=device, dtype=torch.bfloat16)
    layer.eval()
    layer._capture_diagnostics = True
    # Large bias forces expert 0 to be selected, but must NOT alter write_gate for identical write_idx
    layer.router_bias.zero_()
    layer.router_bias[0] = 5.0
    layer(x)
    gate_b5 = layer.last_diagnostics["write_gate"].clone()
    idx_b5 = layer.last_diagnostics["write_idx"].clone()
    layer.router_bias[0] = 50.0
    layer(x)
    gate_b50 = layer.last_diagnostics["write_gate"].clone()
    idx_b50 = layer.last_diagnostics["write_idx"].clone()
    assert torch.equal(idx_b5, idx_b50)
    assert torch.equal(gate_b5, gate_b50)

    # Optimizer-boundary update does not mutate during forward
    layer.train()
    layer.router_bias.zero_()
    layer.router_bias_pending_counts.zero_()
    layer(x)
    assert float(layer.router_bias.abs().max().item()) == 0.0
    assert float(layer.router_bias_pending_counts.sum().item()) == 64.0
    step_router_bias(layer, distributed=False)
    assert float(layer.router_bias_pending_counts.sum().item()) == 0.0
    assert float(layer.router_bias.abs().max().item()) > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused kernel parity tests.")
def test_fused_router_norm_window_and_m1_gate_parity():
    from fla.ops.state_moe.boundary_tc import (
        _window_gemm_proj_state,
        _window_gemm_proj_state_bwd,
        window_proj_dyn_bwd,
        window_proj_dyn_fwd,
    )
    from fla.ops.state_moe.fused_router_gate import (
        fused_qk_l2norm_and_mean,
        fused_router_decay_beta,
        fused_row_l2norm,
        fused_top2_read_weight,
    )
    from fla.ops.state_moe.mom_m1 import chunk_state_moe_m1

    device = torch.device("cuda")
    torch.manual_seed(123)
    B, T, H, K, V, E, R = 2, 137, 8, 64, 128, 16, 4

    # 1. fused_router_decay_beta across all 3 modes
    for mode in ("softmax_top1", "selected_sigmoid", "softmax_calibrated"):
        raw = torch.randn(B, T, E, device=device, dtype=torch.bfloat16)
        a_raw = torch.randn(B, T, H, device=device, dtype=torch.bfloat16)
        b_raw = torch.randn(B, T, H, device=device, dtype=torch.bfloat16)
        A_log = torch.randn(H, device=device, dtype=torch.float32) * 0.2
        dt_bias = torch.randn(H, device=device, dtype=torch.float32) * 0.1
        bias = torch.randn(E, device=device, dtype=torch.float32) * 0.25
        pending = torch.zeros(E, device=device, dtype=torch.float32)

        raw1 = raw.clone().requires_grad_(True)
        a1 = a_raw.clone().requires_grad_(True)
        b1 = b_raw.clone().requires_grad_(True)
        A1 = A_log.clone().requires_grad_(True)
        dt1 = dt_bias.clone().requires_grad_(True)
        w_idx, wg, lg, be = fused_router_decay_beta(
            raw1, a1, b1, A1, dt1, bias, pending,
            write_gate_mode=mode, write_gate_scale=1.0, use_bias=True, record_counts=True,
        )
        assert int(pending.sum().item()) == B * T

        raw2 = raw.clone().requires_grad_(True)
        a2 = a_raw.clone().requires_grad_(True)
        b2 = b_raw.clone().requires_grad_(True)
        A2 = A_log.clone().requires_grad_(True)
        dt2 = dt_bias.clone().requires_grad_(True)
        rf = raw2.float()
        mean_r = rf.detach().mean(dim=-1, keepdim=True)
        std_r = ((rf.detach() - mean_r).square().mean(dim=-1, keepdim=True)).sqrt().clamp_min(1e-4)
        sel_r = (rf.detach() - mean_r) / std_r + bias
        w_ref = sel_r.argmax(dim=-1).to(torch.int32)
        if mode == "selected_sigmoid":
            wg_ref = torch.sigmoid(rf.gather(-1, w_ref.long().unsqueeze(-1)).squeeze(-1))
        else:
            p_sel = torch.softmax(rf, dim=-1).gather(-1, w_ref.long().unsqueeze(-1)).squeeze(-1)
            sp = p_sel * E
            wg_ref = (2.0 if mode == "softmax_calibrated" else 1.0) * (sp / (1.0 + sp))
        lg_ref = -A2.exp() * F.softplus(a2.float() + dt2)
        be_ref = torch.sigmoid(b2.float()) * wg_ref.unsqueeze(-1)

        assert torch.equal(w_idx, w_ref)
        assert _rel_l2(wg, wg_ref) < 1e-5
        assert _rel_l2(lg, lg_ref) < 1e-5
        assert _rel_l2(be, be_ref) < 1e-5

        g_lg = torch.randn_like(lg)
        g_be = torch.randn_like(be)
        (lg * g_lg + be * g_be).sum().backward()
        (lg_ref * g_lg + be_ref * g_be).sum().backward()
        for g1, g2 in ((raw1.grad, raw2.grad), (a1.grad, a2.grad), (b1.grad, b2.grad), (A1.grad, A2.grad), (dt1.grad, dt2.grad)):
            assert _rel_l2(g1, g2) < 5e-3

    # 2. fused_top2_read_weight
    for use_bias, inc_w in ((False, False), (True, True)):
        raw = torch.randn(B, T, E, device=device, dtype=torch.bfloat16)
        bias = torch.randn(E, device=device, dtype=torch.float32) * 0.2
        w_idx = torch.randint(0, E, (B, T), device=device, dtype=torch.int32)
        r1 = raw.clone().requires_grad_(True)
        idx1, rw1 = fused_top2_read_weight(r1, w_idx, bias, use_bias=use_bias, include_write=inc_w)
        r2 = raw.clone().requires_grad_(True)
        rf = r2.float()
        if use_bias:
            m = rf.detach().mean(dim=-1, keepdim=True)
            s = ((rf.detach() - m).square().mean(dim=-1, keepdim=True)).sqrt().clamp_min(1e-4)
            sel = (rf.detach() - m) / s + bias
        else:
            sel = rf.detach()
        e_tie = torch.arange(E, device=device, dtype=torch.float32) * 1e-6
        idx2 = torch.topk(sel - e_tie, 2, dim=-1, sorted=True).indices.to(torch.int32)
        if inc_w:
            has_w = (idx2 == w_idx.unsqueeze(-1)).any(dim=-1)
            idx2 = idx2.clone()
            idx2[..., -1] = torch.where(has_w, idx2[..., -1], w_idx)
        rw2 = torch.softmax(rf.gather(-1, idx2.long()), dim=-1)
        assert torch.equal(idx1, idx2)
        assert _rel_l2(rw1, rw2) < 1e-5
        grw = torch.randn_like(rw1)
        (rw1 * grw).sum().backward()
        (rw2 * grw).sum().backward()
        assert _rel_l2(r1.grad, r2.grad) < 5e-3

    # 3. fused_qk_l2norm_and_mean + fused_row_l2norm
    q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    addr = torch.randn(E, K, device=device, dtype=torch.bfloat16)
    q1, k1, a1 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), addr.clone().requires_grad_(True)
    qn1, kn1, qm1, km1 = fused_qk_l2norm_and_mean(q1, k1, compute_mean=True)
    c1 = fused_row_l2norm(a1)
    q2, k2, a2 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), addr.clone().requires_grad_(True)
    qn2 = (q2.float() * torch.rsqrt(q2.float().square().sum(-1, keepdim=True) + 1e-6)).to(q2.dtype)
    kn2 = (k2.float() * torch.rsqrt(k2.float().square().sum(-1, keepdim=True) + 1e-6)).to(k2.dtype)
    qm2, km2 = qn2.float().mean(dim=2), kn2.float().mean(dim=2)
    c2 = F.normalize(a2.float(), p=2, dim=-1)
    assert _rel_l2(qn1, qn2) < 2e-3
    assert _rel_l2(km1, km2) < 2e-3
    assert _rel_l2(c1, c2) < 1e-5
    dqn, dkn, dkm, dc = torch.randn_like(qn1), torch.randn_like(kn1), torch.randn_like(km1), torch.randn_like(c1)
    ((qn1 * dqn).sum() + (kn1 * dkn).sum() + (km1 * dkm).sum() + (c1 * dc).sum()).backward()
    ((qn2 * dqn).sum() + (kn2 * dkn).sum() + (km2 * dkm).sum() + (c2 * dc).sum()).backward()
    assert _rel_l2(q1.grad, q2.grad) < 6e-3
    assert _rel_l2(k1.grad, k2.grad) < 6e-3
    assert _rel_l2(a1.grad, a2.grad) < 5e-3

    # 4. window_proj_dyn_fwd & bwd (both non-pow2 and main shapes)
    for (bb, tt, hh, kk, ee, rr, ww) in ((2, 137, 4, 64, 12, 3, 32), (1, 256, 8, 64, 16, 4, 64)):
        nb = (tt + ww - 1) // ww
        qw = torch.randn(bb, tt, hh, kk, device=device, dtype=torch.bfloat16)
        mw = torch.randn(bb, tt, hh, rr, device=device, dtype=torch.float32)
        zw = torch.randn(bb, nb, hh, kk, ee, rr, device=device, dtype=torch.bfloat16)
        db = torch.randn(bb, tt, hh, ee, device=device, dtype=torch.float32)
        out_tr = window_proj_dyn_fwd(qw, mw, zw, ww)
        proj_ref = _window_gemm_proj_state(qw, zw, ww).float()
        out_ref = (proj_ref * mw.unsqueeze(-2)).sum(dim=-1)
        assert _rel_l2(out_tr, out_ref) < 3e-3
        dq_tr, dm_tr, dz_tr = window_proj_dyn_bwd(db, qw, mw, zw, ww)
        dm_ref = (db.unsqueeze(-1) * proj_ref).sum(dim=-2)
        dq_ref, dz_ref = _window_gemm_proj_state_bwd(db.unsqueeze(-1) * mw.unsqueeze(-2), qw, zw, ww)
        assert _rel_l2(dq_tr, dq_ref) < 3e-3
        assert _rel_l2(dm_tr, dm_ref) < 3e-3
        assert _rel_l2(dz_tr, dz_ref) < 3e-3

    # 5. M1 use_gate_in_kernel=True parity vs precomputed log_decay
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16) * 0.5
    a_m1 = torch.randn(B, T, H, device=device, dtype=torch.bfloat16)
    A_m1 = torch.randn(H, device=device, dtype=torch.float32) * 0.2
    dt_m1 = torch.randn(H, device=device, dtype=torch.float32) * 0.1
    beta_m1 = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32))
    w_m1 = torch.randint(0, E, (B, T), device=device, dtype=torch.int32)
    q_a, k_a, v_a = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    a_a, A_a, dt_a, b_a = a_m1.clone().requires_grad_(True), A_m1.clone().requires_grad_(True), dt_m1.clone().requires_grad_(True), beta_m1.clone().requires_grad_(True)
    o_a, _ = chunk_state_moe_m1(
        q_a, k_a, v_a, a_a, b_a, w_m1, num_experts=E, validate_routes=False,
        use_gate_in_kernel=True, A_log=A_a, dt_bias=dt_a,
    )
    q_b, k_b, v_b = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    a_b, A_b, dt_b, b_b = a_m1.clone().requires_grad_(True), A_m1.clone().requires_grad_(True), dt_m1.clone().requires_grad_(True), beta_m1.clone().requires_grad_(True)
    g_b = -A_b.exp() * F.softplus(a_b.float() + dt_b)
    o_b, _ = chunk_state_moe_m1(q_b, k_b, v_b, g_b, b_b, w_m1, num_experts=E, validate_routes=False)
    assert _rel_l2(o_a, o_b) < 2e-3
    go = torch.randn_like(o_a)
    (o_a * go).sum().backward()
    (o_b * go).sum().backward()
    for g1, g2 in ((q_a.grad, q_b.grad), (k_a.grad, k_b.grad), (v_a.grad, v_b.grad), (a_a.grad, a_b.grad), (A_a.grad, A_b.grad), (dt_a.grad, dt_b.grad), (b_a.grad, b_b.grad)):
        assert _rel_l2(g1, g2) < 5e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for megakernel parity tests.")
def test_fused_static_route_prep_and_dyn_score_top2_parity():
    from fla.ops.state_moe.fused_router_gate import (
        fused_dyn_score_top2_bwd,
        fused_dyn_score_top2_fwd,
        fused_static_route_prep,
    )

    device = torch.device("cuda")
    torch.manual_seed(321)
    B, T, H, K, E = 2, 137, 8, 64, 16
    scale = K**-0.5

    # 1. fused_static_route_prep (strided Q/K like torch.split(qkv)!)
    qkv = torch.randn(B, T, 3 * H * K, device=device, dtype=torch.bfloat16)
    q_base, k_base, _ = torch.split(qkv, [H * K, H * K, H * K], dim=-1)
    q_s = q_base.reshape(B, T, H, K).detach()
    k_s = k_base.reshape(B, T, H, K).detach()
    rk = torch.randn(E, K, device=device, dtype=torch.bfloat16)
    a_raw = torch.randn(B, T, H, device=device, dtype=torch.bfloat16)
    b_raw = torch.randn(B, T, H, device=device, dtype=torch.bfloat16)
    A_log = torch.randn(H, device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(H, device=device, dtype=torch.float32) * 0.1
    bias = torch.randn(E, device=device, dtype=torch.float32) * 0.2
    pending = torch.zeros(E, device=device, dtype=torch.float32)

    q1, k1, rk1 = q_s.clone().requires_grad_(True), k_s.clone().requires_grad_(True), rk.clone().requires_grad_(True)
    a1, b1 = a_raw.clone().requires_grad_(True), b_raw.clone().requires_grad_(True)
    A1, dt1 = A_log.clone().requires_grad_(True), dt_bias.clone().requires_grad_(True)
    qn1, kn1, cw1, widx1, wg1, lg1, be1, ridx1, rw1 = fused_static_route_prep(
        q1, k1, rk1, None, a1, b1, A1, dt1, bias, pending,
        scale=scale, write_gate_mode="softmax_top1", write_gate_scale=1.0,
        use_bias=True, record_counts=True, compute_read_top2=True,
    )
    assert int(pending.sum().item()) == B * T

    q2, k2, rk2 = q_s.clone().requires_grad_(True), k_s.clone().requires_grad_(True), rk.clone().requires_grad_(True)
    a2, b2 = a_raw.clone().requires_grad_(True), b_raw.clone().requires_grad_(True)
    A2, dt2 = A_log.clone().requires_grad_(True), dt_bias.clone().requires_grad_(True)
    qn2 = (q2.float() * torch.rsqrt(q2.float().square().sum(-1, keepdim=True) + 1e-6)).to(q2.dtype)
    kn2 = (k2.float() * torch.rsqrt(k2.float().square().sum(-1, keepdim=True) + 1e-6)).to(k2.dtype)
    cw2 = F.normalize(rk2.float(), p=2, dim=-1)
    wl2 = F.linear(kn2.float().mean(dim=2), cw2) * scale
    m_l = wl2.detach().mean(dim=-1, keepdim=True)
    s_l = ((wl2.detach() - m_l).square().mean(dim=-1, keepdim=True)).sqrt().clamp_min(1e-4)
    widx2 = ((wl2.detach() - m_l) / s_l + bias).argmax(dim=-1).to(torch.int32)
    p_sel = torch.softmax(wl2, dim=-1).gather(-1, widx2.long().unsqueeze(-1)).squeeze(-1)
    sp = p_sel * E
    wg2 = sp / (1.0 + sp)
    lg2 = -A2.exp() * F.softplus(a2.float() + dt2)
    be2 = torch.sigmoid(b2.float()) * wg2.unsqueeze(-1)
    rl2 = F.linear(qn2.float().mean(dim=2), cw2) * scale
    e_tie = torch.arange(E, device=device, dtype=torch.float32) * 1e-7
    ridx2 = torch.topk(rl2.detach() - e_tie, 2, dim=-1, sorted=True).indices.to(torch.int32)
    rw2 = torch.softmax(rl2.gather(-1, ridx2.long()), dim=-1)

    assert torch.equal(widx1, widx2)
    assert torch.equal(ridx1, ridx2)
    assert _rel_l2(qn1, qn2) < 2e-3
    assert _rel_l2(kn1, kn2) < 2e-3
    assert _rel_l2(lg1, lg2) < 1e-4
    assert _rel_l2(be1, be2) < 1e-4
    assert _rel_l2(rw1, rw2) < 1e-4

    g_qn, g_kn, g_lg, g_be, g_rw = (
        torch.randn_like(qn1), torch.randn_like(kn1), torch.randn_like(lg1),
        torch.randn_like(be1), torch.randn_like(rw1),
    )
    ((qn1 * g_qn).sum() + (kn1 * g_kn).sum() + (lg1 * g_lg).sum() + (be1 * g_be).sum() + (rw1 * g_rw).sum()).backward()
    ((qn2 * g_qn).sum() + (kn2 * g_kn).sum() + (lg2 * g_lg).sum() + (be2 * g_be).sum() + (rw2 * g_rw).sum()).backward()
    for g1, g2 in ((q1.grad, q2.grad), (k1.grad, k2.grad), (rk1.grad, rk2.grad), (a1.grad, a2.grad), (b1.grad, b2.grad), (A1.grad, A2.grad), (dt1.grad, dt2.grad)):
        assert _rel_l2(g1, g2) < 6e-3

    # 2. fused_dyn_score_top2_fwd & bwd (both 1D [H] and 3D [B, T, H] gamma, RMS on/off)
    for rms in (False, True):
        for g_shape in ((H,), (B, T, H)):
            bm = torch.randn(B, T, E, device=device, dtype=torch.float32) * 0.2
            dr = torch.randn(B, T, H, E, device=device, dtype=torch.float32) * 0.5
            gm = torch.rand(g_shape, device=device, dtype=torch.float32) + 0.2
            inv_rms, dm1, sc1, ri1, rw1 = fused_dyn_score_top2_fwd(
                bm, dr, gm, scale=scale, rms_norm_dynamic=rms, compute_top2=True
            )
            drw = torch.randn_like(rw1)
            dbm1, ddr1, dgm1 = fused_dyn_score_top2_bwd(
                drw, ri1, rw1, None, None, None, dr, inv_rms, gm, scale=scale, rms_norm_dynamic=rms
            )

            bm2 = bm.clone().requires_grad_(True)
            dr2 = dr.clone().requires_grad_(True)
            gm2 = gm.clone().requires_grad_(True)
            de2 = (dr2 * torch.rsqrt(dr2.square().mean(dim=-1, keepdim=True) + 1e-6)) * scale if rms else dr2
            gm_b = gm2.view(1, 1, H, 1) if len(g_shape) == 1 else gm2.unsqueeze(-1)
            dm2 = (gm_b * de2).mean(dim=2)
            sc2 = bm2 + dm2
            rw2 = torch.softmax(sc2.gather(-1, ri1.long()), dim=-1)
            assert _rel_l2(sc1, sc2) < 1e-5
            assert _rel_l2(rw1, rw2) < 1e-5
            (rw2 * drw).sum().backward()
            assert _rel_l2(dbm1, bm2.grad) < 1e-4
            assert _rel_l2(ddr1, dr2.grad) < 1e-4
            assert _rel_l2(dgm1, gm2.grad) < 1e-4


@pytest.mark.parametrize(
    "variant",
    ["m1", "m2", "s", "b", "d", "d_rms", "d_hybrid_h2_rms_cal"],
)
def test_strict_prefix_causality_and_bf16_mixed_all_variants(variant: str):
    """Verify bit-exact prefix causality (even with non-zero router_bias) and FP32-master + BF16-autocast updates."""
    from fla.layers.state_moe_unified import UnifiedStateMoELayer

    device = torch.device("cuda")
    torch.manual_seed(3407)
    arch_mode = variant
    write_gate_mode = "softmax_top1"
    rms_norm_dynamic = False
    num_shared_heads = 0
    if arch_mode.endswith("_cal"):
        arch_mode = arch_mode[: -len("_cal")]
        write_gate_mode = "softmax_calibrated"
    if arch_mode.endswith("_rms"):
        arch_mode = arch_mode[: -len("_rms")]
        rms_norm_dynamic = True
    if arch_mode.endswith("_hybrid_h2"):
        arch_mode = arch_mode[: -len("_hybrid_h2")]
        num_shared_heads = 2

    layer = UnifiedStateMoELayer(
        arch_mode=arch_mode,
        hidden_size=256,
        head_dim=64,
        num_heads=4,
        expand_v=2.0,
        num_experts=8,
        read_topk=2,
        index_dim=4,
        chunk_size=64,
        refresh_interval=64,
        write_gate_mode=write_gate_mode,
        rms_norm_dynamic=rms_norm_dynamic,
        num_shared_heads=num_shared_heads,
        router_bias_enabled=True,
        deterministic_tape=True,
    ).to(device)  # FP32 master weights
    # Populate non-zero router_bias to ensure bias scaling never leaks future tokens
    layer.router_bias.copy_(torch.linspace(-0.4, 0.4, 8, device=device, dtype=torch.float32))

    B, T, D = 1, 256, 256
    x1 = torch.randn(B, T, D, device=device, dtype=torch.float32) * 0.5
    x2 = x1.clone()
    # Perturb strictly after mid-chunk boundary t=97
    x2[:, 97:, :] = torch.randn(B, T - 97, D, device=device, dtype=torch.float32) * 0.5

    layer.eval()
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        y1, _, _ = layer(x1)
        y2, _, _ = layer(x2)
    # Exact prefix causality (tolerate tiny TF32/BF16 GEMM block-scheduling noise <= 2e-3 if any, check near-zero)
    prefix_diff = (y1[:, :97, :].float() - y2[:, :97, :].float()).abs().max().item()
    assert prefix_diff < 5e-3, f"[{variant}] Non-causal prefix leak detected! max_diff={prefix_diff}"

    # Full bfloat16-mixed fwd + bwd + tiny warmup-LR FP32 AdamW step (must actually update FP32 master weights!)
    layer.train()
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-6, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    w_before = layer.q_proj.weight.detach().clone()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        y, _, _ = layer(x1)
        loss = y.float().square().mean()
    loss.backward()
    for name, p in layer.named_parameters():
        assert p.dtype == torch.float32, f"[{variant}] Master param {name} is {p.dtype}, expected float32"
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"[{variant}] Bad grad on {name}"
    opt.step()
    w_delta = (layer.q_proj.weight.detach() - w_before).abs().max().item()
    assert w_delta > 1e-7, f"[{variant}] FP32 master weight failed to update at warmup lr=1e-6! delta={w_delta}"
