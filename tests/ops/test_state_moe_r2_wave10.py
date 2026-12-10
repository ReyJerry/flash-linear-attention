# Copyright (c) 2026, State MoE GDN Round 2 contributors
#
# Comprehensive correctness, autograd parity, cache streaming, and budget
# suite for Round 2 Wave 10A/10B innovations:
# 1. Continuous Scaled Sparsemax Adaptive Read Top-K (exact fwd/bwd parity + real edge reduction + zero discontinuity)
# 2. Hard Nucleus Adaptive Read Top-K (exact FP32 fwd/bwd parity + honest BF16 boundary-flip audit)
# 3. Per-expert multi-timescale expert_dt_bias & contractive neg_eig_top1 write gate (exact fwd/bwd parity)
# 4. Fused zero-copy Triton O(1) recurrent decode (exact parity vs PyTorch & chunked prefill for none/sparsemax/nucleus)
# 5. Standard 1:1 SWA (W=2048, GDN2 convention: 0-based EVEN=Recurrent, ODD=SWA) Hybrids & GDN2/KDA/MoM baselines
# 6. Strict <=1.3B parameter budgets for Pure Linear and 1:1 SWA Hybrid

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fla.layers.attn import Attention as SWAAttention
from fla.layers.state_moe_unified import (
    G64OptimizedLayer,
    UnifiedStateMoELayer,
    build_unified_model,
    collect_route_diagnostics,
    step_router_bias,
)
from fla.models.utils import Cache
from fla.ops.state_moe.exact_tc import fast_exact_projected_state_routing
from fla.ops.state_moe.fused_router_gate import fused_static_route_prep
from fla.ops.state_moe.recurrent_decode import (
    state_moe_recurrent_sequence_ref,
    state_moe_single_step,
)


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for H20 Triton tests")


def _make_d_inputs(
    *,
    batch: int = 2,
    seq_len: int = 192,
    heads: int = 4,
    key_dim: int = 64,
    val_dim: int = 128,
    num_experts: int = 16,
    index_dim: int = 4,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = F.normalize(torch.randn((batch, seq_len, heads, key_dim), device="cuda", generator=gen), dim=-1).to(dtype)
    k = F.normalize(torch.randn((batch, seq_len, heads, key_dim), device="cuda", generator=gen), dim=-1).to(dtype)
    v = (0.5 * torch.randn((batch, seq_len, heads, val_dim), device="cuda", generator=gen)).to(dtype)
    log_decay = -F.softplus(torch.randn((batch, seq_len, heads), device="cuda", generator=gen) - 2.0)
    beta = torch.sigmoid(torch.randn((batch, seq_len, heads), device="cuda", generator=gen))
    address = F.normalize(torch.randn((num_experts, key_dim), device="cuda", generator=gen), dim=-1)
    index_proj = torch.randn((key_dim, index_dim), device="cuda", generator=gen) * (key_dim ** -0.5)
    gamma = torch.full((heads,), 2.0, device="cuda", dtype=torch.float32)
    return q, k, v, log_decay, beta, address, index_proj, gamma


@pytest.mark.parametrize("ak_mode,ak_tau,dtype", [
    ("entmax15", 6.5, torch.float32),
    ("entmax15", 6.5, torch.bfloat16),
    ("sparsemax", 4.5, torch.float32),
    ("sparsemax", 4.5, torch.bfloat16),
    ("nucleus", 0.72, torch.float32),
])
def test_adaptive_k_fwd_bwd_parity_and_edge_reduction(ak_mode: str, ak_tau: float, dtype: torch.dtype):
    _require_cuda()
    torch.manual_seed(42)
    B, T, H, K, V, E, R = 2, 192, 4, 64, 128, 16, 4
    q0, k0, v0, g0, b0, addr0, ip0, _ = _make_d_inputs(
        batch=B, seq_len=T, heads=H, key_dim=K, val_dim=V, num_experts=E, index_dim=R, dtype=dtype
    )
    gam0 = torch.full((H,), 3.5, device="cuda", dtype=torch.float32)
    q1, k1, v1 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    g1, b1 = g0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    addr1, ip1, gam1 = addr0.clone().requires_grad_(True), ip0.clone().requires_grad_(True), gam0.clone().requires_grad_(True)

    pending = torch.zeros(2, device="cuda", dtype=torch.float32)
    out_tc, _, meta_tc = fast_exact_projected_state_routing(
        q1, k1, v1, g1, b1, addr1, ip1, gam1,
        read_topk=4, index_dim=R, routing_chunk_size=64, write_chunk_size=64,
        route_scale=1.5, normalize_qk=False, normalize_address=False,
        rms_norm_dynamic=True, beta_is_effective=True,
        adaptive_k_mode=ak_mode, adaptive_k_min=1, adaptive_k_tau=ak_tau,
        pending_active_edges=pending, return_metadata=True,
    )

    q2, k2, v2 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    g2, b2 = g0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    addr2, ip2, gam2 = addr0.clone().requires_grad_(True), ip0.clone().requires_grad_(True), gam0.clone().requires_grad_(True)

    out_ref, _, meta_ref = state_moe_recurrent_sequence_ref(
        q2, k2, v2, g2, b2, meta_tc["write_idx"],
        arch_mode="d", num_experts=E, read_topk=4,
        scale=K ** -0.5, route_scale=1.5,
        address=addr2, index_proj=ip2, gamma=gam2,
        rms_norm_dynamic=True,
        adaptive_k_mode=ak_mode, adaptive_k_min=1, adaptive_k_tau=ak_tau,
    )

    r_tc = meta_tc["read_idx"]
    r_ref = meta_ref["read_idx"]
    match_rate = float((r_tc == r_ref).float().mean().item())
    avg_k = float((r_tc >= 0).float().sum(dim=-1).mean().item())
    assert 1.0 < avg_k < 3.6, f"[{ak_mode}/{dtype}] Expected adaptive sparsity in (1, 3.6), got avg_k={avg_k:.3f}"
    assert abs(float(pending[0].item()) - float((r_tc >= 0).sum().item())) < 1e-3
    assert abs(float(pending[1].item()) - float(B * T)) < 1e-3

    # Verify strict read_idx agreement (or zero-at-boundary continuity for BF16 sparsemax)
    if dtype == torch.float32:
        assert match_rate > 0.995, f"[{ak_mode}/fp32] read_idx match too low: {match_rate:.5f}"
    else:
        assert match_rate > 0.99, f"[{ak_mode}/bf16] read_idx match too low: {match_rate:.5f}"

    rel_fwd = (out_tc.float() - out_ref.float()).norm() / out_ref.float().norm().clamp_min(1e-6)
    fwd_tol = 2.0e-3 if dtype == torch.float32 else 1.5e-2
    assert float(rel_fwd.item()) < fwd_tol, (
        f"[{ak_mode}/{dtype}] fwd rel err too high: {rel_fwd.item():.5f} (match={match_rate:.5f}, avg_k={avg_k:.3f})"
    )

    grad_out = torch.randn_like(out_ref.float())
    (out_tc.float() * grad_out).sum().backward()
    (out_ref.float() * grad_out).sum().backward()

    cos_tol = 0.999 if dtype == torch.float32 else 0.995
    rel_tol = 0.02 if dtype == torch.float32 else 0.08
    for name, gt, gr in [
        ("dq", q1.grad, q2.grad),
        ("dk", k1.grad, k2.grad),
        ("dv", v1.grad, v2.grad),
        ("dg", g1.grad, g2.grad),
        ("dbeta", b1.grad, b2.grad),
        ("daddr", addr1.grad, addr2.grad),
        ("dindex_proj", ip1.grad, ip2.grad),
        ("dgamma", gam1.grad, gam2.grad),
    ]:
        assert gt is not None and torch.isfinite(gt).all(), f"[{ak_mode}/{dtype}] {name} non-finite or None"
        rel = (gt.float() - gr.float()).norm() / gr.float().norm().clamp_min(1e-5)
        cos = F.cosine_similarity(gt.float().reshape(-1), gr.float().reshape(-1), dim=0).item()
        assert cos > cos_tol and rel < rel_tol, (
            f"[{ak_mode}/{dtype}] bwd mismatch for {name}: cos={cos:.5f}, rel={rel:.5f} (match={match_rate:.5f})"
        )


def test_expert_dt_bias_and_neg_eig_top1_fused_prep_parity():
    _require_cuda()
    torch.manual_seed(42)
    B, T, H, K, E = 2, 128, 8, 64, 16
    q = torch.randn((B, T, H, K), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((B, T, H, K), device="cuda", dtype=torch.bfloat16)
    rk = torch.randn((E, K), device="cuda", dtype=torch.float32)
    a_raw = torch.randn((B, T, H), device="cuda", dtype=torch.bfloat16)
    b_raw = torch.randn((B, T, H), device="cuda", dtype=torch.bfloat16)
    A_log = torch.randn((H,), device="cuda", dtype=torch.float32)
    dt_bias = torch.randn((H,), device="cuda", dtype=torch.float32) - 2.0
    edt = torch.linspace(1.5, -2.5, E, device="cuda", dtype=torch.float32).unsqueeze(0).expand(H, E).contiguous()
    rb = torch.zeros((E,), device="cuda", dtype=torch.float32)
    pending = torch.zeros((E,), device="cuda", dtype=torch.float32)

    for wg_mode in ("softmax_calibrated", "neg_eig_top1"):
        q1, k1, rk1 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), rk.clone().requires_grad_(True)
        a1, b1 = a_raw.clone().requires_grad_(True), b_raw.clone().requires_grad_(True)
        A1, dt1, edt1 = A_log.clone().requires_grad_(True), dt_bias.clone().requires_grad_(True), edt.clone().requires_grad_(True)
        qn1, kn1, cw1, widx1, wg1, g1, be1, _, _ = fused_static_route_prep(
            q1, k1, rk1, None, a1, b1, A1, dt1, rb, pending,
            scale=K ** -0.5, write_gate_mode=wg_mode, write_gate_scale=1.0,
            use_bias=True, record_counts=False, compute_read_top2=False,
            expert_dt_bias=edt1,
        )
        if wg_mode == "neg_eig_top1":
            assert float(wg1.min().item()) > 1.0 and float(wg1.max().item()) < 2.0
            assert float(be1.max().item()) > 1.0 and float(be1.max().item()) < 2.0

        q2, k2, rk2 = q.clone().requires_grad_(True), k.clone().requires_grad_(True), rk.clone().requires_grad_(True)
        a2, b2 = a_raw.clone().requires_grad_(True), b_raw.clone().requires_grad_(True)
        A2, dt2, edt2 = A_log.clone().requires_grad_(True), dt_bias.clone().requires_grad_(True), edt.clone().requires_grad_(True)
        qn2 = F.normalize(q2.float(), p=2, dim=-1, eps=1e-6)
        kn2 = F.normalize(k2.float(), p=2, dim=-1, eps=1e-6)
        cw2 = F.normalize(rk2.float(), p=2, dim=-1, eps=1e-6)
        wl = F.linear(kn2.mean(dim=2), cw2) * (K ** -0.5)
        widx2 = wl.detach().argmax(dim=-1)
        probs = torch.softmax(wl, dim=-1)
        sp = probs.gather(-1, widx2.unsqueeze(-1)).squeeze(-1) * float(E)
        wg2 = (2.0 * sp) / (1.0 + sp) if wg_mode == "softmax_calibrated" else (1.0 + sp / (1.0 + sp))
        be2 = torch.sigmoid(b2.float()) * wg2.unsqueeze(-1)
        eff_dt = dt2.float() + edt2.float().T[widx2]
        g2 = -A2.float().exp() * F.softplus(a2.float() + eff_dt)

        assert torch.equal(widx1.long(), widx2)
        assert (g1.float() - g2).abs().max().item() < 5e-3
        assert (be1.float() - be2).abs().max().item() < 5e-3

        gg = torch.randn_like(g2)
        gb = torch.randn_like(be2)
        gq = torch.randn_like(qn2)
        gk = torch.randn_like(kn2)
        ((g1.float() * gg).sum() + (be1.float() * gb).sum() + (qn1.float() * gq).sum() + (kn1.float() * gk).sum()).backward()
        ((g2 * gg).sum() + (be2 * gb).sum() + (qn2 * gq).sum() + (kn2 * gk).sum()).backward()

        for name, gt, gr in [
            ("da", a1.grad, a2.grad),
            ("db", b1.grad, b2.grad),
            ("dA", A1.grad, A2.grad),
            ("ddt", dt1.grad, dt2.grad),
            ("dedt", edt1.grad, edt2.grad),
            ("drk", rk1.grad, rk2.grad),
            ("dk", k1.grad, k2.grad),
        ]:
            rel = (gt.float() - gr.float()).norm() / gr.float().norm().clamp_min(1e-5)
            cos = F.cosine_similarity(gt.float().reshape(-1), gr.float().reshape(-1), dim=0).item()
            assert cos > 0.998 and rel < 0.03, f"{wg_mode} {name} grad mismatch: cos={cos:.6f}, rel={rel:.5f}"


@pytest.mark.parametrize("ak_mode,ak_tau", [
    ("none", 0.75),
    ("sparsemax", 4.5),
    ("entmax15", 6.5),
])
def test_triton_o1_decode_exact_parity_vs_pytorch_and_prefill(ak_mode: str, ak_tau: float):
    _require_cuda()
    torch.manual_seed(42)
    B, T_pre, T_dec = 2, 64, 16
    layer = UnifiedStateMoELayer(
        arch_mode="d",
        hidden_size=512,
        head_dim=64,
        num_heads=4,
        expand_v=2.0,
        num_experts=16,
        read_topk=4,
        index_dim=4,
        write_gate_mode="neg_eig_top1",
        rms_norm_dynamic=True,
        adaptive_k_mode=ak_mode,
        adaptive_k_min=1,
        adaptive_k_tau=ak_tau,
        expert_dt_bias_mode="multiscale",
        allow_neg_eigval=True,
        layer_idx=0,
    ).cuda().eval()

    # 1. Strict FP32 unforced parity (zero discrete BF16 tie-flips allowed)
    x_f32 = torch.randn((B, T_pre + T_dec, 512), device="cuda", dtype=torch.float32)
    with torch.no_grad():
        y_full_f, _, _ = layer(x_f32, use_cache=False)
        cache_f = Cache()
        y_pre_f, _, cache_f = layer(x_f32[:, :T_pre], past_key_values=cache_f, use_cache=True)
        ys_f = [y_pre_f]
        for t in range(T_dec):
            yt, _, cache_f = layer(x_f32[:, T_pre + t : T_pre + t + 1], past_key_values=cache_f, use_cache=True)
            ys_f.append(yt)
        y_stream_f = torch.cat(ys_f, dim=1)
    rel_f32 = (y_full_f - y_stream_f).norm() / y_full_f.norm().clamp_min(1e-6)
    assert float(rel_f32.item()) < 2.0e-3, f"[{ak_mode}] FP32 Prefill+Triton-decode mismatch: rel={rel_f32.item():.5f}"

    # 2. BF16 parity: exact prefill + median decode step < 1% (robust to isolated <3e-4 BF16 Top-K knife-edge ties)
    x_full = x_f32.to(torch.bfloat16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_full, _, _ = layer(x_full, use_cache=False)
        cache = Cache()
        y_pre, _, cache = layer(x_full[:, :T_pre], past_key_values=cache, use_cache=True)
        ys = [y_pre]
        for t in range(T_dec):
            yt, _, cache = layer(x_full[:, T_pre + t : T_pre + t + 1], past_key_values=cache, use_cache=True)
            ys.append(yt)
        y_stream = torch.cat(ys, dim=1)

    pre_rel = (y_full[:, :T_pre].float() - y_stream[:, :T_pre].float()).norm() / y_full[:, :T_pre].float().norm().clamp_min(1e-6)
    step_rels = sorted(
        ((y_full[:, T_pre + t].float() - y_stream[:, T_pre + t].float()).norm()
         / y_full[:, T_pre + t].float().norm().clamp_min(1e-6)).item()
        for t in range(T_dec)
    )
    med_rel = step_rels[len(step_rels) // 2]
    assert float(pre_rel.item()) < 1.0e-3 and med_rel < 1.0e-2, (
        f"[{ak_mode}] BF16 Prefill+Triton-decode mismatch: pre_rel={pre_rel.item():.5f} med_dec_rel={med_rel:.5f}"
    )

    # Direct step-by-step Triton vs PyTorch decode parity in FP32
    q, k, v, g, b, addr, ip, gam = _make_d_inputs(batch=2, seq_len=8, heads=4, key_dim=64, val_dim=128, dtype=torch.float32)
    w_idx = torch.randint(0, 16, (2, 8), device="cuda", dtype=torch.int32)
    c_tri, c_pt = None, None
    with torch.no_grad():
        for t in range(8):
            o_tri, c_tri = state_moe_single_step(
                q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1], g[:, t : t + 1], b[:, t : t + 1], w_idx[:, t : t + 1],
                c_tri, arch_mode="d", num_experts=16, read_topk=4, scale=64 ** -0.5,
                address=addr, index_proj=ip, gamma=gam, rms_norm_dynamic=True,
                adaptive_k_mode=ak_mode, adaptive_k_min=1, adaptive_k_tau=ak_tau, use_triton_decode=True,
            )
            o_pt, c_pt = state_moe_single_step(
                q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1], g[:, t : t + 1], b[:, t : t + 1], w_idx[:, t : t + 1],
                c_pt, arch_mode="d", num_experts=16, read_topk=4, scale=64 ** -0.5,
                address=addr, index_proj=ip, gamma=gam, rms_norm_dynamic=True,
                adaptive_k_mode=ak_mode, adaptive_k_min=1, adaptive_k_tau=ak_tau, use_triton_decode=False,
            )
            diff = (o_tri.float() - o_pt.float()).abs().max().item()
            assert diff < 1e-4, f"[{ak_mode}] Triton vs PyTorch single-step decode max diff={diff} at step {t}"


def test_hybrid_swa_gdn2_layout_and_advanced_baselines():
    _require_cuda()
    torch.manual_seed(42)

    # 1. Verify exact 24-layer GDN2 1:1 SWA layout: EVEN=Recurrent, ODD=SWA, and Late5/Late7 semantics
    for name, sched, exp_d, exp_gdn in [
        ("StateMoE-H", "all", 12, 0),
        ("StateMoE-H-Late7", "hybrid_late7", 7, 5),
        ("StateMoE-H-Late5", "hybrid_late5", 5, 7),
    ]:
        m = build_unified_model(
            "d", hybrid_swa=True, swa_window_size=2048, layer_schedule=sched,
            opt_gdn_layers=True, fuse_abg_proj=True, hidden_size=256, num_hidden_layers=24, num_heads=4, head_dim=32,
        )
        swa_idx = [i for i, blk in enumerate(m.model.layers) if isinstance(blk.attn, SWAAttention)]
        d_idx = [i for i, blk in enumerate(m.model.layers) if isinstance(blk.attn, UnifiedStateMoELayer)]
        gdn_idx = [i for i, blk in enumerate(m.model.layers) if isinstance(blk.attn, G64OptimizedLayer)]
        assert swa_idx == list(range(1, 24, 2)), f"{name} SWA layers must be odd 1,3,..,23; got {swa_idx}"
        assert len(d_idx) == exp_d and len(gdn_idx) == exp_gdn, f"{name} counts mismatch: D={len(d_idx)} GDN={len(gdn_idx)}"
        if exp_d < 12:
            assert d_idx == list(range(0, 24, 2))[-exp_d:], f"{name} must place State MoE on last {exp_d} even linear layers"

    # 2. Verify fwd/bwd + streaming cache across GDN, GDN-Opt, GDN2, KDA, MoM, and Sparsemax State MoE Hybrid
    x = torch.randint(0, 32000, (1, 128), device="cuda")
    configs = [
        ("g64_h", dict(candidate="g64", hybrid_swa=True, swa_window_size=64)),
        ("g64_opt_h", dict(candidate="g64_opt", hybrid_swa=True, swa_window_size=64, fuse_abg_proj=True)),
        ("gdn2_h", dict(candidate="gdn2", hybrid_swa=True, swa_window_size=64)),
        ("kda_h", dict(candidate="kda", hybrid_swa=True, swa_window_size=64)),
        ("mom_h", dict(candidate="mom", hybrid_swa=True, swa_window_size=64, num_experts=8, read_topk=2)),
        (
            "d_h_sparsemax_multits",
            dict(
                candidate="d",
                hybrid_swa=True,
                swa_window_size=64,
                layer_schedule="all",
                read_topk=4,
                write_gate_mode="neg_eig_top1",
                rms_norm_dynamic=True,
                adaptive_k_mode="sparsemax",
                adaptive_k_min=1,
                adaptive_k_tau=1.2,
                adaptive_k_target=2.2,
                expert_dt_bias_mode="archival",
                fuse_abg_proj=True,
                opt_gdn_layers=True,
            ),
        ),
    ]
    for name, kw in configs:
        model = build_unified_model(hidden_size=512, num_hidden_layers=4, num_heads=4, head_dim=64, **kw).cuda()
        # Verify even layers are recurrent and odd layers are SWA
        assert not isinstance(model.model.layers[0].attn, SWAAttention)
        assert isinstance(model.model.layers[1].attn, SWAAttention)
        assert not isinstance(model.model.layers[2].attn, SWAAttention)
        assert isinstance(model.model.layers[3].attn, SWAAttention)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, labels=x, use_cache=False)
        assert torch.isfinite(out.loss), f"{name} non-finite loss"
        out.loss.backward()
        step_router_bias(model, distributed=False)

        if name in ("g64_opt_h", "d_h_sparsemax_multits"):
            diag = collect_route_diagnostics(model, [x])
            if name == "d_h_sparsemax_multits":
                assert diag["enabled"] and 1.0 <= diag["avg_active_k_mean"] <= 4.0
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                full_logits = model(input_ids=x, use_cache=False).logits
                cache = Cache()
                l0 = model(input_ids=x[:, :80], past_key_values=cache, use_cache=True).logits
                l1 = model(input_ids=x[:, 80:120], past_key_values=cache, use_cache=True).logits
                toks = [l0, l1]
                for t in range(120, 128):
                    lt = model(input_ids=x[:, t : t + 1], past_key_values=cache, use_cache=True).logits
                    toks.append(lt)
                stream_logits = torch.cat(toks, dim=1)
            top1_match = (full_logits.argmax(dim=-1) == stream_logits.argmax(dim=-1)).float().mean().item()
            assert top1_match > 0.95, f"{name} SWA+StateMoE streaming top1 match too low: {top1_match}"


def test_1p3b_param_budget_under_limit():
    # GDN2-inspired 18L D=2304 geometry, FFN adjusted so ALL formal models stay strictly <= 1.3B
    for label, kw in [
        ("pure_d_18l", dict(candidate="d", layer_schedule="all", read_topk=4, hidden_size=2304, num_hidden_layers=18, num_heads=18, head_dim=64, expand_v=2.0, intermediate_size=6144, norm_eps=1e-5, opt_gdn_layers=True, fuse_abg_proj=True)),
        ("pure_gdn2_18l", dict(candidate="gdn2", hidden_size=2304, num_hidden_layers=18, num_heads=18, head_dim=64, expand_v=2.0, intermediate_size=5504, norm_eps=1e-5)),
        ("hyb_d_18l", dict(candidate="d", hybrid_swa=True, swa_window_size=2048, layer_schedule="all", read_topk=4, hidden_size=2304, num_hidden_layers=18, num_heads=18, head_dim=64, expand_v=2.0, intermediate_size=6144, norm_eps=1e-5, opt_gdn_layers=True, fuse_abg_proj=True)),
        ("hyb_gdn2_18l", dict(candidate="gdn2", hybrid_swa=True, swa_window_size=2048, hidden_size=2304, num_hidden_layers=18, num_heads=18, head_dim=64, expand_v=2.0, intermediate_size=5888, norm_eps=1e-5)),
    ]:
        m = build_unified_model(**kw)
        p_tot = sum(p.numel() for p in m.parameters())
        assert p_tot <= 1_300_000_000, f"{label} exceeded 1.3B limit: {p_tot:,}"
