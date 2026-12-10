# Copyright (c) 2026, State MoE GDN Round 2 contributors
#
# Correctness, autograd VJP, extreme-regime stability, and fused O(1) decode
# parity suite for Wave 11 innovations:
# 1. State-MoE-EW: GDN2-inspired Decoupled Erase-Write Exact-D (v_pregated=True)
#    in FP32 & BF16, including pure additive write (beta_erase -> 0), negative-
#    eigenvalue reflection (beta_erase in (1, 2)), and C^1 Entmax-1.5 Adaptive-K.
# 2. Fused 4-launch Triton O(1) decode (fused_static_route_prep + inplace_write
#    with folded written_mask + decode_static_and_index + fused_dyn_score_top2_fwd
#    + sparse_read) exact parity vs PyTorch decode and chunked prefill.

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fla.layers.state_moe_unified import UnifiedStateMoELayer, build_unified_model
from fla.models.utils import Cache
from fla.ops.state_moe.exact_tc import fast_exact_projected_state_routing
from fla.ops.state_moe.write_only_ew import fused_ew_pregate
from fla.ops.state_moe.recurrent_decode import (
    state_moe_recurrent_sequence_ref,
    state_moe_single_step,
)


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for H20 Triton tests")


@pytest.mark.parametrize("regime,ak_mode,dtype", [
    ("standard", "none", torch.float32),
    ("standard", "none", torch.bfloat16),
    ("neg_eig", "entmax15", torch.float32),
    ("neg_eig", "entmax15", torch.bfloat16),
    ("pure_additive", "none", torch.float32),
])
def test_state_moe_ew_decoupled_erase_write_fwd_bwd_parity(regime: str, ak_mode: str, dtype: torch.dtype):
    _require_cuda()
    torch.manual_seed(42)
    B, T, H, K, V, E, R = 2, 192, 4, 64, 128, 16, 4
    gen = torch.Generator(device="cuda").manual_seed(42)
    q0 = F.normalize(torch.randn((B, T, H, K), device="cuda", generator=gen), dim=-1).to(dtype)
    k0 = F.normalize(torch.randn((B, T, H, K), device="cuda", generator=gen), dim=-1).to(dtype)
    v_raw = 0.5 * torch.randn((B, T, H, V), device="cuda", generator=gen)
    w_gate = torch.sigmoid(torch.randn((B, T, H, V), device="cuda", generator=gen))
    v_pre0 = (v_raw * w_gate).to(dtype)
    g0 = -F.softplus(torch.randn((B, T, H), device="cuda", generator=gen) - 2.0)
    if regime == "neg_eig":
        b0 = 2.0 * torch.sigmoid(torch.randn((B, T, H), device="cuda", generator=gen))
    elif regime == "pure_additive":
        # Extreme regime: beta_erase ~ 1e-4 (would divide-by-zero in naive v_tilde = w*v/beta!)
        b0 = 1e-4 * torch.sigmoid(torch.randn((B, T, H), device="cuda", generator=gen))
    else:
        b0 = torch.sigmoid(torch.randn((B, T, H), device="cuda", generator=gen))
    addr0 = F.normalize(torch.randn((E, K), device="cuda", generator=gen), dim=-1)
    ip0 = torch.randn((K, R), device="cuda", generator=gen) * (K ** -0.5)
    gam0 = torch.full((H,), 3.5, device="cuda", dtype=torch.float32)

    q1, k1, v1 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v_pre0.clone().requires_grad_(True)
    g1, b1 = g0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    addr1, ip1, gam1 = addr0.clone().requires_grad_(True), ip0.clone().requires_grad_(True), gam0.clone().requires_grad_(True)

    out_tc, final_tc, meta_tc = fast_exact_projected_state_routing(
        q1, k1, v1, g1, b1, addr1, ip1, gam1,
        read_topk=4, index_dim=R, routing_chunk_size=64, write_chunk_size=64,
        route_scale=1.5, normalize_qk=False, normalize_address=False,
        rms_norm_dynamic=True, beta_is_effective=True,
        adaptive_k_mode=ak_mode, adaptive_k_min=1, adaptive_k_tau=6.5,
        output_final_state=True, v_pregated=True, return_metadata=True,
    )

    q2, k2, v2 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v_pre0.clone().requires_grad_(True)
    g2, b2 = g0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    addr2, ip2, gam2 = addr0.clone().requires_grad_(True), ip0.clone().requires_grad_(True), gam0.clone().requires_grad_(True)

    out_ref, cache_ref, meta_ref = state_moe_recurrent_sequence_ref(
        q2, k2, v2, g2, b2, meta_tc["write_idx"],
        arch_mode="d", num_experts=E, read_topk=4,
        scale=K ** -0.5, route_scale=1.5,
        address=addr2, index_proj=ip2, gamma=gam2,
        rms_norm_dynamic=True,
        adaptive_k_mode=ak_mode, adaptive_k_min=1, adaptive_k_tau=6.5,
        v_pregated=True,
    )

    assert torch.isfinite(out_tc).all() and torch.isfinite(final_tc).all()
    rel_st = (final_tc.float() - cache_ref.routed_state.float()).norm() / cache_ref.routed_state.float().norm().clamp_min(1e-6)
    st_tol = 2.0e-3 if dtype == torch.float32 else 5.0e-3
    assert float(rel_st.item()) < st_tol, f"[{regime}/{ak_mode}/{dtype}] final_state rel err={rel_st.item():.5f}"

    if dtype == torch.float32:
        rel_fwd = (out_tc.float() - out_ref.float()).norm() / out_ref.float().norm().clamp_min(1e-6)
        assert float(rel_fwd.item()) < 2.0e-3, f"[{regime}/{ak_mode}/{dtype}] fwd rel err={rel_fwd.item():.5f}"
        out_bwd_tc = out_tc
    else:
        # Verify unforced BF16 routing score & Top-K agreement, then verify exact BF16 VJP on identical Top-K support
        score_diff = (meta_tc["read_scores"].float() - meta_ref["read_scores"].float()).abs().max().item()
        ridx_mismatch = (meta_tc["read_idx"] != meta_ref["read_idx"]).float().mean().item()
        assert score_diff < 2.0e-2 and ridx_mismatch < 0.025, (
            f"[{regime}/{ak_mode}/bf16] score_diff={score_diff:.5f} ridx_mismatch={ridx_mismatch:.4f}"
        )
        if ak_mode == "none":
            q1, k1, v1 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v_pre0.clone().requires_grad_(True)
            g1, b1 = g0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
            addr1, ip1, gam1 = addr0.clone().requires_grad_(True), ip0.clone().requires_grad_(True), gam0.clone().requires_grad_(True)
            out_bwd_tc, _ = fast_exact_projected_state_routing(
                q1, k1, v1, g1, b1, addr1, ip1, gam1,
                read_topk=4, index_dim=R, routing_chunk_size=64, write_chunk_size=64,
                route_scale=1.5, normalize_qk=False, normalize_address=False,
                rms_norm_dynamic=True, beta_is_effective=True,
                forced_read_idx=meta_ref["read_idx"],
                output_final_state=False, v_pregated=True, return_metadata=False,
            )
            rel_fwd = (out_bwd_tc.float() - out_ref.float()).norm() / out_ref.float().norm().clamp_min(1e-6)
            assert float(rel_fwd.item()) < 1.0e-2, f"[{regime}/{ak_mode}/bf16] forced fwd rel err={rel_fwd.item():.5f}"
        else:
            # C^1 Entmax-1.5 is tested strictly UNFORCED even in BF16 (smooth weighting suppresses top-K edge jumps)
            out_bwd_tc = out_tc
            rel_fwd = (out_tc.float() - out_ref.float()).norm() / out_ref.float().norm().clamp_min(1e-6)
            assert float(rel_fwd.item()) < 2.5e-2, f"[{regime}/{ak_mode}/bf16] unforced fwd rel err={rel_fwd.item():.5f}"

    grad_out = torch.randn_like(out_ref.float())
    (out_bwd_tc.float() * grad_out).sum().backward()
    (out_ref.float() * grad_out).sum().backward()

    cos_tol = 0.999 if dtype == torch.float32 else 0.995
    rel_tol_base = 0.02 if dtype == torch.float32 else 0.08
    for name, gt, gr in [
        ("dq", q1.grad, q2.grad),
        ("dk", k1.grad, k2.grad),
        ("dv_pre", v1.grad, v2.grad),
        ("dg", g1.grad, g2.grad),
        ("dbeta_erase", b1.grad, b2.grad),
        ("daddr", addr1.grad, addr2.grad),
        ("dindex_proj", ip1.grad, ip2.grad),
        ("dgamma", gam1.grad, gam2.grad),
    ]:
        assert gt is not None and torch.isfinite(gt).all(), f"[{regime}/{dtype}] {name} non-finite"
        rel = (gt.float() - gr.float()).norm() / gr.float().norm().clamp_min(1e-5)
        cos = F.cosine_similarity(gt.float().reshape(-1), gr.float().reshape(-1), dim=0).item()
        rel_tol = 0.12 if (dtype != torch.float32 and name == "dgamma" and ak_mode != "none") else rel_tol_base
        assert cos > cos_tol and rel < rel_tol, f"[{regime}/{dtype}] {name} mismatch: cos={cos:.5f} rel={rel:.5f}"


@pytest.mark.parametrize("ak_mode,mask_unwritten,decoupled,num_shared", [
    ("none", False, True, 0),
    ("entmax15", False, True, 0),
    ("entmax15", False, True, 1),
    ("sparsemax", True, False, 0),
])
def test_fused_o1_decode_router_and_ew_layer_prefill_parity(
    ak_mode: str, mask_unwritten: bool, decoupled: bool, num_shared: int
):
    _require_cuda()
    torch.manual_seed(42)
    B, T_pre, T_dec = 2, 64, 16
    layer = UnifiedStateMoELayer(
        arch_mode="d",
        hidden_size=512,
        head_dim=64,
        num_heads=4,
        num_shared_heads=num_shared,
        expand_v=2.0,
        num_experts=16,
        read_topk=4,
        index_dim=4,
        write_gate_mode="softmax_calibrated",
        rms_norm_dynamic=True,
        mask_unwritten_reads=mask_unwritten,
        adaptive_k_mode=ak_mode,
        adaptive_k_min=1,
        adaptive_k_tau=6.5 if ak_mode == "entmax15" else 4.5,
        expert_dt_bias_mode="multiscale",
        allow_neg_eigval=True,
        decoupled_write_gate=decoupled,
        layer_idx=0,
    ).cuda()

    x = torch.randn((B, T_pre + T_dec, 512), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y, _, _ = layer(x, use_cache=False)
    y.float().square().mean().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    if decoupled:
        assert layer.w_proj[0].weight.grad is not None and torch.isfinite(layer.w_proj[0].weight.grad).all()
        assert layer.w_proj[1].weight.grad is not None and torch.isfinite(layer.w_proj[1].weight.grad).all()

    layer.eval()
    x_f32 = x.detach().float()
    # 1. Strict FP32 unforced prefill+decode parity (zero discrete BF16 tie-flips allowed)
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
    assert float(rel_f32.item()) < 2.0e-3, (
        f"[{ak_mode}/mask={mask_unwritten}/ew={decoupled}/sh={num_shared}] FP32 prefill+decode rel={rel_f32.item():.5f}"
    )

    # 2. BF16 prefill+decode parity: exact prefill + median step error < 1% (quantifying near-tie BF16 flips)
    x_d = x.detach()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_full, _, _ = layer(x_d, use_cache=False)
        cache = Cache()
        y_pre, _, cache = layer(x_d[:, :T_pre], past_key_values=cache, use_cache=True)
        ys = [y_pre]
        for t in range(T_dec):
            yt, _, cache = layer(x_d[:, T_pre + t : T_pre + t + 1], past_key_values=cache, use_cache=True)
            ys.append(yt)
        y_stream = torch.cat(ys, dim=1)
    pre_rel = (y_full[:, :T_pre].float() - y_stream[:, :T_pre].float()).norm() / y_full[:, :T_pre].float().norm().clamp_min(1e-6)
    step_rels = sorted(
        ((y_full[:, T_pre + t].float() - y_stream[:, T_pre + t].float()).norm()
         / y_full[:, T_pre + t].float().norm().clamp_min(1e-6)).item()
        for t in range(T_dec)
    )
    med_step_rel = step_rels[len(step_rels) // 2]
    assert float(pre_rel.item()) < 1.0e-3 and med_step_rel < 1.0e-2, (
        f"[{ak_mode}/mask={mask_unwritten}/ew={decoupled}/sh={num_shared}] BF16 pre_rel={pre_rel.item():.5f} med_dec_rel={med_step_rel:.5f}"
    )

    # Direct single-step Triton fused decode vs PyTorch decode parity in FP32
    q = F.normalize(torch.randn((2, 8, 4, 64), device="cuda"), dim=-1)
    k = F.normalize(torch.randn((2, 8, 4, 64), device="cuda"), dim=-1)
    v = 0.5 * torch.randn((2, 8, 4, 128), device="cuda")
    g = -F.softplus(torch.randn((2, 8, 4), device="cuda") - 2.0)
    b = 1.5 * torch.sigmoid(torch.randn((2, 8, 4), device="cuda"))
    addr = F.normalize(torch.randn((16, 64), device="cuda"), dim=-1)
    ip = torch.randn((64, 4), device="cuda") * (64 ** -0.5)
    gam = torch.full((4,), 2.0, device="cuda")
    w_idx = torch.randint(0, 16, (2, 8), device="cuda", dtype=torch.int32)
    c_tri, c_pt = None, None
    with torch.no_grad():
        for t in range(8):
            o_tri, c_tri = state_moe_single_step(
                q[:, t:t+1], k[:, t:t+1], v[:, t:t+1], g[:, t:t+1], b[:, t:t+1], w_idx[:, t:t+1],
                c_tri, arch_mode="d", num_experts=16, read_topk=4, scale=64**-0.5,
                address=addr, index_proj=ip, gamma=gam, rms_norm_dynamic=True,
                mask_unwritten_reads=mask_unwritten,
                adaptive_k_mode=ak_mode, adaptive_k_min=1, adaptive_k_tau=6.5 if ak_mode == "entmax15" else 4.5,
                use_triton_decode=True, v_pregated=decoupled,
            )
            o_pt, c_pt = state_moe_single_step(
                q[:, t:t+1], k[:, t:t+1], v[:, t:t+1], g[:, t:t+1], b[:, t:t+1], w_idx[:, t:t+1],
                c_pt, arch_mode="d", num_experts=16, read_topk=4, scale=64**-0.5,
                address=addr, index_proj=ip, gamma=gam, rms_norm_dynamic=True,
                mask_unwritten_reads=mask_unwritten,
                adaptive_k_mode=ak_mode, adaptive_k_min=1, adaptive_k_tau=6.5 if ak_mode == "entmax15" else 4.5,
                use_triton_decode=False, v_pregated=decoupled,
            )
            diff = (o_tri.float() - o_pt.float()).abs().max().item()
            assert diff < 1e-4, f"[{ak_mode}/ew={decoupled}] Triton fused decode vs PyTorch diff={diff} at t={t}"


@pytest.mark.parametrize("half_scale,dtype", [(False, torch.float32), (True, torch.bfloat16)])
def test_fused_ew_pregate_fwd_bwd_parity(half_scale: bool, dtype: torch.dtype):
    _require_cuda()
    torch.manual_seed(42)
    B, T, H, V = 2, 128, 6, 128
    v0 = torch.randn((B, T, H, V), device="cuda", dtype=dtype)
    wl0 = torch.randn((B, T, H, V), device="cuda", dtype=dtype)
    wg0 = torch.rand((B, T), device="cuda", dtype=torch.float32) + 0.5

    v1, wl1, wg1 = v0.clone().requires_grad_(True), wl0.clone().requires_grad_(True), wg0.clone().requires_grad_(True)
    v2, wl2, wg2 = v0.clone().requires_grad_(True), wl0.clone().requires_grad_(True), wg0.clone().requires_grad_(True)

    y_tri = fused_ew_pregate(v1, wl1, wg1, half_scale=half_scale)
    w_s = (0.5 * wg2.float()) if half_scale else wg2.float()
    y_ref = (v2.float() * (torch.sigmoid(wl2.float()) * w_s[:, :, None, None])).to(dtype)

    tol = 1e-5 if dtype == torch.float32 else 1e-2
    assert (y_tri.float() - y_ref.float()).abs().max().item() < tol
    grad_y = torch.randn_like(y_tri)
    (y_tri.float() * grad_y.float()).sum().backward()
    (y_ref.float() * grad_y.float()).sum().backward()
    for name, gt, gr in [("dv", v1.grad, v2.grad), ("dwl", wl1.grad, wl2.grad), ("dwg", wg1.grad, wg2.grad)]:
        rel = (gt.float() - gr.float()).norm() / gr.float().norm().clamp_min(1e-6)
        assert float(rel.item()) < (1e-4 if dtype == torch.float32 else 1.5e-2), f"{name} rel={rel.item()}"


@pytest.mark.parametrize("ak_mode", ["none", "entmax15"])
def test_head_ew_dual_system_prefill_decode_and_bwd_parity(ak_mode: str):
    """Verify H_shared=4 + H_routed=4 head-level EW (zero FFN shrinkage) fwd/bwd and O(1) decode parity."""
    _require_cuda()
    torch.manual_seed(123)
    layer = UnifiedStateMoELayer(
        arch_mode="d",
        hidden_size=512,
        head_dim=64,
        num_heads=8,
        expand_v=2.0,
        num_experts=8,
        read_topk=4,
        index_dim=4,
        chunk_size=64,
        num_shared_heads=4,
        decoupled_write_gate=True,
        ew_gate_granularity="head",
        expert_dt_bias_mode="zeros",
        adaptive_k_mode=ak_mode,
        adaptive_k_min=2,
        adaptive_k_tau=8.0,
        write_gate_mode="softmax_calibrated",
        layer_idx=0,
    ).cuda()
    assert isinstance(layer.w_proj, torch.nn.Linear) and layer.w_proj.out_features == 4

    # 1. BF16 mixed-precision forward + backward finite check (including w_proj grads)
    x_tr = torch.randn((2, 128, 512), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_tr, _, _ = layer(x_tr, use_cache=False)
        loss = y_tr.float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(x_tr.grad).all()
    assert layer.w_proj.weight.grad is not None and torch.isfinite(layer.w_proj.weight.grad).all()
    assert layer.w_proj.weight.grad.abs().sum().item() > 0.0

    # 2. Strict FP32 unforced prefill-vs-O(1) decode parity
    layer.eval()
    T_pre, T_dec = 64, 16
    x_eval = torch.randn((2, T_pre + T_dec, 512), device="cuda", dtype=torch.float32)
    with torch.no_grad():
        y_full, _, _ = layer(x_eval, use_cache=False)
        cache = Cache()
        y_pre, _, cache = layer(x_eval[:, :T_pre], past_key_values=cache, use_cache=True)
        ys = [y_pre]
        for t in range(T_dec):
            yt, _, cache = layer(x_eval[:, T_pre + t : T_pre + t + 1], past_key_values=cache, use_cache=True)
            ys.append(yt)
        y_stream = torch.cat(ys, dim=1)
    rel = (y_full - y_stream).norm() / y_full.norm().clamp_min(1e-6)
    assert float(rel.item()) < 2.0e-3, f"[{ak_mode}] Head-EW Dual-System FP32 decode rel={rel.item():.6f}"

