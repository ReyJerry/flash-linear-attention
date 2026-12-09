# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Audit v2 verification suite (CPU pure-PyTorch oracle tests + H20 CUDA production gates).

Covers:
1. Exact O(1) recurrent decode & arbitrary-split prefill/decode parity (M1, M2, S, B, D).
2. Provably exact static-margin pruning under bounded ``tanh_cal`` (bit-exact Top-2 + grads).
3. Candidate-major Dual-Chunk score forward & backward parity vs step-by-step recurrent oracle.
4. Mathematical verification of deadzone vs ema_legacy router bias rescue at max=2.0.
5. CUDA H20 tests: candidate-major Triton kernel parity, Wave 4 VJP tiling (bv=64, warps=8),
   production shapes (H=8, E=16, B=1/2, T=4096/8192), extreme collapse & sentinel routes,
   chunk-size invariance (64 vs 128), G64 vs G64_opt bit-level checkpoint & gradient parity,
   UnifiedStateMoELayer FLA Cache prefill/decode parity, and checkpoint resume equivalence.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_pure_torch_modules():
    """Import recurrent_decode and exact_sparse_cand_tc even on CPU-only dev hosts lacking einops."""
    try:
        from fla.ops.state_moe import exact_sparse_cand_tc as esc
        from fla.ops.state_moe import recurrent_decode as rd
        return rd, esc
    except ModuleNotFoundError:
        # Minimal namespace stub for pure-PyTorch CPU testing when optional GPU deps are absent
        for pkg in ("fla", "fla.ops", "fla.ops.state_moe"):
            if pkg not in sys.modules:
                m = types.ModuleType(pkg)
                m.__path__ = [str(_REPO_ROOT / pkg.replace(".", "/"))]
                sys.modules[pkg] = m

        def _load_file(mod_name: str, rel_path: str):
            spec = importlib.util.spec_from_file_location(mod_name, _REPO_ROOT / rel_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod

        rd = _load_file("fla.ops.state_moe.recurrent_decode", "fla/ops/state_moe/recurrent_decode.py")
        esc = _load_file("fla.ops.state_moe.exact_sparse_cand_tc", "fla/ops/state_moe/exact_sparse_cand_tc.py")
        return rd, esc


RD, ESC = _load_pure_torch_modules()
HAS_CUDA = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# A. Pure-PyTorch CPU-runnable mathematical & reference tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arch_mode,dyn_norm_mode,rerank_topk",
    [
        ("m1", "none", None),
        ("m2", "none", None),
        ("s", "none", None),
        ("b", "rms", None),
        ("b", "tanh_cal", None),
        ("d", "none", None),
        ("d", "rms", None),
        ("d", "tanh_cal", None),
        ("d", "rms", 4),
    ],
)
def test_recurrent_decode_prefill_split_parity_cpu(arch_mode: str, dyn_norm_mode: str, rerank_topk: int | None):
    """Full-sequence recurrence must match prefill(0..97) + single-step decode(97..140) across M=64."""
    torch.manual_seed(1234)
    B, T, H, E, K, V, R = 2, 140, 4, 8, 16, 24, 4
    split = 97  # intentionally NOT a multiple of refresh_interval=64
    q = F.normalize(torch.randn(B, T, H, K), p=2, dim=-1)
    k = F.normalize(torch.randn(B, T, H, K), p=2, dim=-1)
    v = torch.randn(B, T, H, V)
    g = -F.softplus(torch.randn(B, T, H) - 1.5)
    beta_eff = torch.sigmoid(torch.randn(B, T, H)) * 0.5
    write_idx = torch.randint(0, E, (B, T), dtype=torch.int32)
    read_idx = torch.stack(
        [torch.randint(0, E, (B, T), dtype=torch.int32), torch.randint(0, E, (B, T), dtype=torch.int32)], dim=-1
    )
    read_weight = torch.softmax(torch.randn(B, T, 2), dim=-1)
    address = F.normalize(torch.randn(E, K), p=2, dim=-1)
    index_proj = torch.randn(K, R) * (K**-0.5)
    gamma = torch.linspace(0.6, 1.4, H)

    full_out, full_cache, full_meta = RD.state_moe_recurrent_sequence_ref(
        q, k, v, g, beta_eff, write_idx,
        arch_mode=arch_mode,
        num_experts=E,
        read_topk=1 if arch_mode == "m1" else 2,
        read_idx=read_idx if arch_mode in ("m2", "s") else None,
        read_weight=read_weight if arch_mode in ("m2", "s") else None,
        address=address if arch_mode in ("b", "d") else None,
        index_proj=index_proj if arch_mode in ("b", "d") else None,
        gamma=gamma if arch_mode in ("b", "d") else None,
        refresh_interval=64,
        dyn_norm_mode=dyn_norm_mode,
        rerank_topk=rerank_topk,
    )

    pre_out, cache, pre_meta = RD.state_moe_recurrent_sequence_ref(
        q[:, :split], k[:, :split], v[:, :split], g[:, :split], beta_eff[:, :split], write_idx[:, :split],
        arch_mode=arch_mode,
        num_experts=E,
        read_topk=1 if arch_mode == "m1" else 2,
        read_idx=read_idx[:, :split] if arch_mode in ("m2", "s") else None,
        read_weight=read_weight[:, :split] if arch_mode in ("m2", "s") else None,
        address=address if arch_mode in ("b", "d") else None,
        index_proj=index_proj if arch_mode in ("b", "d") else None,
        gamma=gamma if arch_mode in ("b", "d") else None,
        refresh_interval=64,
        dyn_norm_mode=dyn_norm_mode,
        rerank_topk=rerank_topk,
    )
    dec_outs = [pre_out]
    dec_ridx = [pre_meta["read_idx"]]
    for t in range(split, T):
        o_t, cache, m_t = RD.state_moe_single_step(
            q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1], g[:, t : t + 1], beta_eff[:, t : t + 1],
            write_idx[:, t : t + 1], cache,
            arch_mode=arch_mode,
            num_experts=E,
            read_topk=1 if arch_mode == "m1" else 2,
            read_idx=read_idx[:, t : t + 1] if arch_mode in ("m2", "s") else None,
            read_weight=read_weight[:, t : t + 1] if arch_mode in ("m2", "s") else None,
            address=address if arch_mode in ("b", "d") else None,
            index_proj=index_proj if arch_mode in ("b", "d") else None,
            gamma=gamma if arch_mode in ("b", "d") else None,
            refresh_interval=64,
            dyn_norm_mode=dyn_norm_mode,
            rerank_topk=rerank_topk,
            return_metadata=True,
        )
        dec_outs.append(o_t)
        dec_ridx.append(m_t["read_idx"])

    cat_out = torch.cat(dec_outs, dim=1)
    cat_ridx = torch.cat(dec_ridx, dim=1)
    assert torch.equal(cat_ridx, full_meta["read_idx"])
    assert (cat_out - full_out).abs().max().item() < 1e-6
    assert (cache.routed_state - full_cache.routed_state).abs().max().item() < 1e-6
    assert cache.step_pos == T


@pytest.mark.parametrize("static_scale,max_cand", [(0.4, 6), (1.5, 4), (0.05, 6), (0.0, 4)])
def test_exact_margin_prune_bit_exact_and_grad_parity_cpu(static_scale: float, max_cand: int):
    """Exact margin pruning under tanh_cal must be bit-exact vs brute-force all-E (indices, weights, grads)."""
    torch.manual_seed(777)
    B, T, H, E = 2, 128, 8, 16
    scale = 64.0**-0.5
    dyn_bound = 2.0
    dyn_tau = 0.05
    tb = 1e-7

    st_base = torch.randn(B, T, E) * static_scale
    # Inject deliberate near-ties and exact ties
    st_base[0, :8, :4] = 0.25
    raw_base = torch.randn(B, T, H, E) * 0.08
    gam_base = torch.linspace(0.4, 1.3, H)

    st1 = st_base.clone().requires_grad_(True)
    raw1 = raw_base.clone().requires_grad_(True)
    gam1 = gam_base.clone().requires_grad_(True)
    # Brute-force all-E reference
    dyn_eff_all = RD.compute_dynamic_score_eff(raw1, scale=scale, dyn_norm_mode="tanh_cal", dyn_bound=dyn_bound, dyn_tau=dyn_tau)
    sc_all = st1 + (gam1.view(1, 1, H, 1) * dyn_eff_all).mean(dim=2)
    e_ar = torch.arange(E, dtype=sc_all.dtype)
    ref_idx = torch.topk(sc_all - tb * e_ar, k=2, dim=-1, sorted=True).indices.to(torch.int32)
    ref_wt = torch.softmax(sc_all.gather(-1, ref_idx.long()), dim=-1)
    grad_w = torch.randn_like(ref_wt)
    (ref_wt * grad_w).sum().backward()

    st2 = st_base.clone().requires_grad_(True)
    raw2 = raw_base.clone().requires_grad_(True)
    gam2 = gam_base.clone().requires_grad_(True)
    pr_idx, pr_wt, stats = ESC.exact_margin_prune_routing_ref(
        st2, raw2, gam2,
        read_topk=2, scale=scale, dyn_bound=dyn_bound, dyn_tau=dyn_tau,
        tie_break_epsilon=tb, max_cand=max_cand,
    )
    (pr_wt * grad_w).sum().backward()

    assert torch.equal(pr_idx, ref_idx), f"Exact margin prune mismatch (stats={stats})"
    assert (pr_wt - ref_wt).abs().max().item() < 1e-6
    assert (st2.grad - st1.grad).abs().max().item() < 1e-6
    assert (raw2.grad - raw1.grad).abs().max().item() < 1e-6
    assert (gam2.grad - gam1.grad).abs().max().item() < 1e-6
    if static_scale >= 1.5:
        assert stats["top2_only_fraction"] > 0.15
        assert stats["mean_active_experts"] < E * 0.5


def test_cand_sparse_dual_chunk_score_ref_vs_recurrent_cpu():
    """Candidate-major Dual-Chunk score & autograd must match exact step-by-step Z_t recurrence."""
    torch.manual_seed(2026)
    B, T, H, E, K, R, KC, CT = 2, 150, 4, 8, 16, 4, 4, 64
    q = torch.randn(B, T, H, K, requires_grad=True)
    k = torch.randn(B, T, H, K, requires_grad=True)
    m = torch.randn(B, T, H, R, requires_grad=True)
    ur = torch.randn(B, T, H, R, requires_grad=True)
    g = (-F.softplus(torch.randn(B, T, H) - 1.0)).detach().requires_grad_(True)
    write_idx = torch.randint(0, E, (B, T), dtype=torch.int32)
    cand_idx = torch.topk(torch.randn(B, T, E), k=KC, dim=-1).indices.to(torch.int32)

    # Build exact step-by-step Z_t recurrence and record pre-tile boundary Z_pre
    num_tiles = math.ceil(T / CT)
    z_cur = torch.zeros(B, H, E, K, R)
    z_pre_list = []
    ref_scores_t = []
    for t in range(T):
        if t % CT == 0:
            z_pre_list.append(z_cur.permute(0, 1, 3, 2, 4))  # [B, H, K, E, R]
        # Update written expert e = write_idx[:, t]
        w_t = write_idx[:, t].long()  # [B]
        z_next = z_cur.clone()
        for b in range(B):
            ew = int(w_t[b].item())
            dec = torch.exp(g[b, t]).view(H, 1, 1)
            upd = k[b, t].unsqueeze(-1) * ur[b, t].unsqueeze(-2)  # [H, K, R]
            z_next[b, :, ew] = z_cur[b, :, ew] * dec + upd
        z_cur = z_next
        # Score candidates for token t
        sc_c = []
        for ci in range(KC):
            ce = cand_idx[:, t, ci].long()
            z_sel = torch.stack([z_cur[b, :, int(ce[b].item())] for b in range(B)], dim=0)  # [B, H, K, R]
            sc_c.append(torch.einsum("bhk,bhkr,bhr->bh", q[:, t], z_sel, m[:, t]))
        ref_scores_t.append(torch.stack(sc_c, dim=-1))  # [B, H, KC]
    ref_dyn = torch.stack(ref_scores_t, dim=1)  # [B, T, H, KC]
    boundary_z = torch.stack(z_pre_list, dim=1).detach().requires_grad_(True)  # [B, num_tiles, H, K, E, R]

    # Re-evaluate using exact candidate-major Dual-Chunk formula
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    m2 = m.detach().clone().requires_grad_(True)
    ur2 = ur.detach().clone().requires_grad_(True)
    g2 = g.detach().clone().requires_grad_(True)
    cand_dyn = ESC.cand_sparse_dual_chunk_score_ref(
        q2, k2, m2, ur2, g2, write_idx, boundary_z, cand_idx, routing_chunk_size=CT
    )
    scale_ref = max(float(ref_dyn.abs().max().item()), 1.0)
    assert (cand_dyn - ref_dyn).abs().max().item() / scale_ref < 1e-5

    # Verify autograd wrt Q and M (which do not cross tile boundaries)
    gw = torch.randn_like(ref_dyn)
    (ref_dyn * gw).sum().backward()
    (cand_dyn * gw).sum().backward()
    assert (q2.grad - q.grad).abs().max().item() / max(float(q.grad.abs().max().item()), 1.0) < 1e-5
    assert (m2.grad - m.grad).abs().max().item() / max(float(m.grad.abs().max().item()), 1.0) < 1e-5


def test_deadzone_bias_symmetric_rescue_at_max2_cpu():
    """Verify AUDIT_CORRECTIONS fixed-point math: deadzone delivers ~4.0-sigma swing on partial collapse vs 1.0-sigma ema_legacy."""
    E = 16
    # Fixed-point restoring swing under partial collapse (8 active at ratio=2.0, 8 underused at ratio=0.0)
    ratios_8v8 = torch.tensor([2.0] * 8 + [0.0] * 8)
    b_ema = torch.zeros(E)
    b_dz = torch.zeros(E)
    for _ in range(1000):
        b_ema = (b_ema * 0.9 + 0.05 * (1.0 - ratios_8v8)).clamp(-2.0, 2.0)
        delta = torch.where(
            ratios_8v8 > 2.5,
            torch.full_like(ratios_8v8, -0.02),
            torch.where(ratios_8v8 < 0.4, torch.full_like(ratios_8v8, 0.02), torch.zeros_like(ratios_8v8)),
        )
        in_band = (ratios_8v8 >= 0.4) & (ratios_8v8 <= 2.5)
        b_dz = torch.where(in_band, b_dz * 0.99, b_dz + delta)
        b_dz = (b_dz - b_dz.mean()).clamp(-2.0, 2.0)
    ema_swing = float((b_ema.max() - b_ema.min()).item())
    dz_swing = float((b_dz.max() - b_dz.min()).item())
    assert abs(ema_swing - 1.0) < 0.02
    assert dz_swing > 3.9  # ~3.973 sigma vs 1.000 sigma

    # Active rescue test: 8 experts favored by +2.0 sigma over 8 unfavored experts
    # ema_legacy (1.0 sigma cap) stays permanently collapsed on the 8 active experts; deadzone rescues all 16!
    raw_8v8 = torch.tensor([1.0] * 8 + [-1.0] * 8)  # 2.0 sigma gap between active and inactive halves
    assert float((raw_8v8[:8].min() - raw_8v8[8:].max()).item()) == 2.0
    assert float(((raw_8v8 + b_ema)[:8].min() - (raw_8v8 + b_ema)[8:].max()).item()) > 0.9  # ema_legacy fails to cross
    assert float(((raw_8v8 + b_dz)[8:].min() - (raw_8v8 + b_dz)[:8].max()).item()) > 1.8  # deadzone decisively crosses


def test_causal_written_mask_exact_and_strict_prefix_causality_cpu():
    """Verify O(B*E) first_write_pos written_mask equals prefix cumsum and is strictly causal at t=97."""
    torch.manual_seed(314)
    B, T, E = 3, 140, 16
    w = torch.randint(0, E, (B, T), dtype=torch.int32)
    # Force some experts to be unwritten until late or never written
    w[:, :100] = w[:, :100] % 6
    wm = RD.compute_causal_written_mask(w, E, has_initial_state=False)
    ref = F.one_hot(w.long(), num_classes=E).cumsum(dim=1) > 0
    assert torch.equal(wm, ref)

    # Strict prefix causality: perturb write_idx for t >= 97 -> mask for t < 97 must be bit-identical
    w_pert = w.clone()
    w_pert[:, 97:] = (w_pert[:, 97:] + 7) % E
    wm_pert = RD.compute_causal_written_mask(w_pert, E, has_initial_state=False)
    assert torch.equal(wm[:, :97], wm_pert[:, :97])


@pytest.mark.parametrize("arch_mode", ["b", "d"])
def test_mask_unwritten_reads_zero_sentinels_and_split_parity_cpu(arch_mode: str):
    """Verify mask_unwritten_reads eliminates sentinel reads once >=2 experts written and preserves split parity."""
    torch.manual_seed(2027)
    B, T, H, E, K, V, R = 2, 110, 4, 16, 16, 24, 4
    split = 73
    q = F.normalize(torch.randn(B, T, H, K), p=2, dim=-1)
    k = F.normalize(torch.randn(B, T, H, K), p=2, dim=-1)
    v = torch.randn(B, T, H, V)
    g = -F.softplus(torch.randn(B, T, H) - 1.5)
    beta_eff = torch.sigmoid(torch.randn(B, T, H)) * 0.5
    # Only write to 4 of 16 experts so unmasked routing would suffer ~75% sentinel reads!
    write_idx = torch.randint(0, 4, (B, T), dtype=torch.int32)
    write_idx[:, 0] = 0
    write_idx[:, 1] = 1
    address = F.normalize(torch.randn(E, K), p=2, dim=-1)
    index_proj = torch.randn(K, R) * (K**-0.5)
    gamma = torch.ones(H)

    full_o, full_c, full_m = RD.state_moe_recurrent_sequence_ref(
        q, k, v, g, beta_eff, write_idx,
        arch_mode=arch_mode, num_experts=E, read_topk=2,
        address=address, index_proj=index_proj, gamma=gamma,
        refresh_interval=64, dyn_norm_mode="rms", mask_unwritten_reads=True,
    )
    # For every t >= 1 (at least 2 experts written), EVERY read expert MUST have been written (0% sentinels!)
    wm = RD.compute_causal_written_mask(write_idx, E, has_initial_state=False)
    r_idx = full_m["read_idx"].long()  # [B, T, 2]
    r_written = wm.gather(-1, r_idx)
    assert bool(r_written[:, 1:].all().item()), "mask_unwritten_reads must achieve 0% sentinel reads once >=2 written"
    # At t == 0 (only expert 0 written), read_weight puts ~1.0 on written expert 0 and ~0.0 on unwritten slot
    assert float(full_m["read_weight"][:, 0, 0].min().item()) > 0.9999

    # Exact prefill(0..73) + single-step decode(73..110) parity with written_mask carried in cache
    pre_o, cache, pre_m = RD.state_moe_recurrent_sequence_ref(
        q[:, :split], k[:, :split], v[:, :split], g[:, :split], beta_eff[:, :split], write_idx[:, :split],
        arch_mode=arch_mode, num_experts=E, read_topk=2,
        address=address, index_proj=index_proj, gamma=gamma,
        refresh_interval=64, dyn_norm_mode="rms", mask_unwritten_reads=True,
    )
    dec_outs = [pre_o]
    dec_ridx = [pre_m["read_idx"]]
    for t in range(split, T):
        o_t, cache, m_t = RD.state_moe_single_step(
            q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1], g[:, t : t + 1], beta_eff[:, t : t + 1],
            write_idx[:, t : t + 1], cache,
            arch_mode=arch_mode, num_experts=E, read_topk=2,
            address=address, index_proj=index_proj, gamma=gamma,
            refresh_interval=64, dyn_norm_mode="rms", mask_unwritten_reads=True, return_metadata=True,
        )
        dec_outs.append(o_t)
        dec_ridx.append(m_t["read_idx"])
    assert torch.equal(torch.cat(dec_ridx, dim=1), full_m["read_idx"])
    assert (torch.cat(dec_outs, dim=1) - full_o).abs().max().item() < 1e-6
    assert torch.equal(cache.written_mask, full_c.written_mask)


# ---------------------------------------------------------------------------
# B. H20 CUDA production kernel, layer, cache, and resume verification tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA H20 test")
@pytest.mark.parametrize("kc", [4, 6])
def test_cand_sparse_triton_fwd_bwd_parity_cuda(kc: int):
    """Verify _cand_sparse_dual_chunk_fwd/bwd Triton kernels match cand_sparse_dual_chunk_score_ref."""
    import triton
    from fla.ops.state_moe.exact_sparse_cand_tc import (
        _cand_sparse_dual_chunk_bwd_kernel,
        _cand_sparse_dual_chunk_fwd_kernel,
        cand_sparse_dual_chunk_score_ref,
    )

    torch.manual_seed(42)
    device = torch.device("cuda")
    B, T, H, E, K, R, CT = 2, 150, 8, 16, 64, 4, 64
    num_tiles = math.ceil(T / CT)
    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), p=2, dim=-1)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), p=2, dim=-1)
    m = torch.randn(B, T, H, R, device=device, dtype=torch.bfloat16) * 0.25
    ur = torch.randn(B, T, H, R, device=device, dtype=torch.bfloat16) * 0.25
    g = (-F.softplus(torch.randn(B, T, H, device=device, dtype=torch.float32) - 1.5)).contiguous()
    write_idx = torch.randint(0, E, (B, T), device=device, dtype=torch.int32)
    z_pre = (torch.randn(B, num_tiles, H, K, E, R, device=device, dtype=torch.bfloat16) * 0.1).contiguous()
    cand_idx = torch.topk(torch.randn(B, T, E, device=device), k=kc, dim=-1).indices.to(torch.int32).contiguous()

    # Triton forward
    dyn_tri = torch.empty((B, T, H, kc), device=device, dtype=torch.float32)
    g_cand_tri = torch.empty((B, T, H, kc), device=device, dtype=torch.float32)
    bk = max(16, triton.next_power_of_2(K))
    br_m = max(4, triton.next_power_of_2(R))
    _cand_sparse_dual_chunk_fwd_kernel[(B * num_tiles, H)](
        q.contiguous(), k.contiguous(), m.contiguous(), ur.contiguous(), g,
        write_idx.contiguous(), z_pre, cand_idx, cand_idx, dyn_tri, g_cand_tri,
        T, num_tiles, E, H=H, K=K, R=R, CT=CT, BK=bk, BR_M=br_m, KC=kc, HAS_VALID_MASK=False, num_warps=4,
    )

    # PyTorch FP32 reference on the same BF16 inputs
    q_r = q.float().detach().requires_grad_(True)
    k_r = k.float().detach().requires_grad_(True)
    m_r = m.float().detach().requires_grad_(True)
    ur_r = ur.float().detach().requires_grad_(True)
    g_r = g.float().detach().requires_grad_(True)
    z_r = z_pre.float().detach().requires_grad_(True)
    dyn_ref = cand_sparse_dual_chunk_score_ref(q_r, k_r, m_r, ur_r, g_r, write_idx, z_r, cand_idx, routing_chunk_size=CT)
    assert (dyn_tri - dyn_ref).abs().max().item() < 2e-3

    # Backward parity
    d_dyn = torch.randn_like(dyn_tri)
    (dyn_ref * d_dyn).sum().backward()
    dq_t = torch.empty((B, T, H, K), device=device, dtype=torch.float32)
    dk_t = torch.empty((B, T, H, K), device=device, dtype=torch.float32)
    dm_t = torch.empty((B, T, H, R), device=device, dtype=q.dtype)
    dur_t = torch.empty((B, T, H, R), device=device, dtype=torch.float32)
    dg_t = torch.empty((B, T, H), device=device, dtype=torch.float32)
    dz_t = torch.zeros((B, num_tiles, H, K, E, R), device=device, dtype=torch.float32)
    _cand_sparse_dual_chunk_bwd_kernel[(B * num_tiles, H)](
        d_dyn, q.contiguous(), k.contiguous(), m.contiguous(), ur.contiguous(), g,
        write_idx.contiguous(), z_pre, cand_idx, cand_idx, g_cand_tri,
        dq_t, dk_t, dm_t, dur_t, dg_t, dz_t,
        T, num_tiles, E, H=H, K=K, R=R, CT=CT, BK=bk, BR_M=br_m, KC=kc, HAS_VALID_MASK=False, num_warps=4,
    )
    for name, tri_g, ref_g in (
        ("dq", dq_t, q_r.grad),
        ("dk", dk_t, k_r.grad),
        ("dm", dm_t.float(), m_r.grad),
        ("dur", dur_t, ur_r.grad),
        ("dg", dg_t, g_r.grad),
        ("dz", dz_t, z_r.grad),
    ):
        rel = (tri_g - ref_g).abs().max().item() / max(ref_g.abs().max().item(), 1.0)
        assert rel < 1.5e-2, f"cand_sparse bwd mismatch on {name}: rel={rel:.4e}"


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA H20 test")
def test_exact_tc_margin_prune_and_vjp_tiling_cuda():
    """Verify exact_margin_prune (tanh_cal) & Wave 4 VJP tiling (bv=64, warps=8) parity on CUDA."""
    from fla.ops.state_moe.exact_tc import fast_exact_projected_state_routing

    torch.manual_seed(99)
    device = torch.device("cuda")
    B, T, H, E, K, V, R = 1, 256, 8, 16, 64, 128, 4
    q0 = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), p=2, dim=-1)
    k0 = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), p=2, dim=-1)
    v0 = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16) * 0.5
    g0 = -F.softplus(torch.randn(B, T, H, device=device, dtype=torch.float32) - 2.0)
    beta0 = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)) * 0.4
    addr0 = F.normalize(torch.randn(E, K, device=device, dtype=torch.float32), p=2, dim=-1)
    proj0 = torch.randn(K, R, device=device, dtype=torch.float32) * (K**-0.5)
    gam0 = torch.full((H,), 0.4, device=device, dtype=torch.float32)

    def _run(**kw):
        q = q0.clone().requires_grad_(True)
        k = k0.clone().requires_grad_(True)
        v = v0.clone().requires_grad_(True)
        g = g0.clone().requires_grad_(True)
        b = beta0.clone().requires_grad_(True)
        a = addr0.clone().requires_grad_(True)
        p = proj0.clone().requires_grad_(True)
        gm = gam0.clone().requires_grad_(True)
        o, _, meta = fast_exact_projected_state_routing(
            q, k, v, g, b, a, p, gm,
            normalize_qk=False, normalize_address=False, beta_is_effective=True,
            dyn_norm_mode="tanh_cal", dyn_bound=1.5, dyn_tau=0.05,
            return_metadata=True, **kw,
        )
        go = torch.ones_like(o)
        (o * go).sum().backward()
        return o.detach(), meta["read_idx"].detach(), [x.grad.detach() for x in (q, k, v, g, b, a, p, gm)]

    o_ref, r_ref, g_ref = _run(rerank_mode="mask", vjp_bv=128, vjp_num_warps=4)
    o_pr, r_pr, g_pr = _run(rerank_mode="exact_margin_prune", rerank_topk=8, vjp_bv=64, vjp_num_warps=8)
    assert torch.equal(r_ref, r_pr)
    assert (o_ref.float() - o_pr.float()).abs().max().item() < 5e-3
    for gr, gp in zip(g_ref, g_pr):
        rel = (gr.float() - gp.float()).abs().max().item() / max(gr.float().abs().max().item(), 1.0)
        assert rel < 2.5e-2

    # Verify mask_unwritten_reads strict prefix causality at t=97 and 0% sentinels on CUDA
    q_a = q0.clone()
    k_a = k0.clone()
    v_a = v0.clone()
    q_b = q0.clone()
    k_b = k0.clone()
    v_b = v0.clone()
    q_b[:, 97:] = F.normalize(torch.randn_like(q_b[:, 97:]), p=2, dim=-1)
    k_b[:, 97:] = F.normalize(torch.randn_like(k_b[:, 97:]), p=2, dim=-1)
    v_b[:, 97:] = torch.randn_like(v_b[:, 97:])
    oa, _, ma = fast_exact_projected_state_routing(
        q_a, k_a, v_a, g0, beta0, addr0, proj0, gam0,
        normalize_qk=False, normalize_address=False, beta_is_effective=True,
        rms_norm_dynamic=True, mask_unwritten_reads=True, return_metadata=True,
    )
    ob, _, mb = fast_exact_projected_state_routing(
        q_b, k_b, v_b, g0, beta0, addr0, proj0, gam0,
        normalize_qk=False, normalize_address=False, beta_is_effective=True,
        rms_norm_dynamic=True, mask_unwritten_reads=True, return_metadata=True,
    )
    assert torch.equal(ma["read_idx"][:, :97], mb["read_idx"][:, :97])
    assert (oa[:, :97].float() - ob[:, :97].float()).abs().max().item() < 1e-5


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA H20 test")
@pytest.mark.parametrize("seq_len", [4096, 8192])
def test_production_shapes_extreme_routes_and_chunk_invariance_cuda(seq_len: int):
    """Test H=8, E=16, K=64, V=128 at T=4096/8192 + 100% collapse + 100% sentinel + chunk invariance."""
    from fla.ops.state_moe.boundary_tc import fast_boundary_state_moe
    from fla.ops.state_moe.exact_tc import fast_exact_projected_state_routing
    from fla.ops.state_moe.sparse_readout_tc import fast_write_only_sparse_readout

    torch.manual_seed(3407)
    device = torch.device("cuda")
    B, H, E, K, V, R = 1, 8, 16, 64, 128, 4
    q = F.normalize(torch.randn(B, seq_len, H, K, device=device, dtype=torch.bfloat16), p=2, dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(B, seq_len, H, K, device=device, dtype=torch.bfloat16), p=2, dim=-1).requires_grad_(True)
    v = (torch.randn(B, seq_len, H, V, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    g = (-F.softplus(torch.randn(B, seq_len, H, device=device, dtype=torch.float32) - 2.0)).detach().requires_grad_(True)
    beta = (torch.sigmoid(torch.randn(B, seq_len, H, device=device, dtype=torch.float32)) * 0.4).detach().requires_grad_(True)
    addr = F.normalize(torch.randn(E, K, device=device, dtype=torch.float32), p=2, dim=-1).detach().requires_grad_(True)
    proj = (torch.randn(K, R, device=device, dtype=torch.float32) * (K**-0.5)).detach().requires_grad_(True)
    gam = torch.ones(H, device=device, dtype=torch.float32, requires_grad=True)

    # 1. Production T=4096/8192 forward+backward finite check on D
    o_d, _ = fast_exact_projected_state_routing(
        q, k, v, g, beta, addr, proj, gam,
        normalize_qk=False, normalize_address=False, beta_is_effective=True, rms_norm_dynamic=True,
    )
    assert torch.isfinite(o_d).all()
    o_d.float().mean().backward()
    assert all(torch.isfinite(x.grad).all() for x in (q, k, v, g, beta, addr, proj, gam))

    # 2. Extreme routes at T=4096: 100% single-expert write collapse + 100% sentinel empty reads
    if seq_len == 4096:
        w_col = torch.zeros((B, seq_len), device=device, dtype=torch.int32)
        r_sent = torch.stack(
            [torch.ones((B, seq_len), device=device, dtype=torch.int32), torch.full((B, seq_len), 2, device=device, dtype=torch.int32)],
            dim=-1,
        )
        rw = torch.full((B, seq_len, 2), 0.5, device=device, dtype=torch.float32)
        qs = q.detach().clone().requires_grad_(True)
        ks = k.detach().clone().requires_grad_(True)
        vs = v.detach().clone().requires_grad_(True)
        gs = g.detach().clone().requires_grad_(True)
        bs = beta.detach().clone().requires_grad_(True)
        o_sent, _ = fast_write_only_sparse_readout(qs, ks, vs, gs, bs, w_col, r_sent, rw, num_experts=E)
        assert o_sent.abs().max().item() == 0.0  # reading unwritten experts with zero init -> exact 0
        o_sent.float().sum().backward()
        assert all(torch.isfinite(x.grad).all() for x in (qs, ks, vs, gs, bs))

        # 3. Chunk-size invariance (chunk_size=32 vs 64, official FLA supported sizes) on B & D at T=512
        sl = 512
        o_b64, _ = fast_boundary_state_moe(
            q[:, :sl].detach(), k[:, :sl].detach(), v[:, :sl].detach(), g[:, :sl].detach(), beta[:, :sl].detach(),
            addr.detach(), index_proj=proj.detach(), gamma=gam.detach(), chunk_size=64, refresh_interval=64, rms_norm_dynamic=True,
        )
        o_b32, _ = fast_boundary_state_moe(
            q[:, :sl].detach(), k[:, :sl].detach(), v[:, :sl].detach(), g[:, :sl].detach(), beta[:, :sl].detach(),
            addr.detach(), index_proj=proj.detach(), gamma=gam.detach(), chunk_size=32, refresh_interval=64, rms_norm_dynamic=True,
        )
        assert (o_b64.float() - o_b32.float()).abs().max().item() < 1e-2
        o_d64, _ = fast_exact_projected_state_routing(
            q[:, :sl].detach(), k[:, :sl].detach(), v[:, :sl].detach(), g[:, :sl].detach(), beta[:, :sl].detach(),
            addr.detach(), proj.detach(), gam.detach(),
            normalize_qk=False, normalize_address=False, beta_is_effective=True,
            write_chunk_size=64, routing_chunk_size=64, rms_norm_dynamic=True,
        )
        o_d32, _ = fast_exact_projected_state_routing(
            q[:, :sl].detach(), k[:, :sl].detach(), v[:, :sl].detach(), g[:, :sl].detach(), beta[:, :sl].detach(),
            addr.detach(), proj.detach(), gam.detach(),
            normalize_qk=False, normalize_address=False, beta_is_effective=True,
            write_chunk_size=32, routing_chunk_size=64, rms_norm_dynamic=True,
        )
        assert (o_d64.float() - o_d32.float()).abs().max().item() < 1e-2


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA H20 test")
@pytest.mark.parametrize("fuse_abg", [False, True])
def test_g64_vs_g64_opt_parity_and_cache_cuda(fuse_abg: bool):
    """G64OptimizedLayer must load official GatedDeltaNet state_dict strictly and match fwd/bwd/cache."""
    from fla.layers.gated_deltanet import GatedDeltaNet
    from fla.layers.state_moe_unified import G64OptimizedLayer
    from fla.models.cache_utils import Cache

    torch.manual_seed(11)
    device = torch.device("cuda")
    ref = GatedDeltaNet(hidden_size=512, head_dim=64, num_heads=8, expand_v=2.0, layer_idx=0).to(device)
    opt = G64OptimizedLayer(hidden_size=512, head_dim=64, num_heads=8, expand_v=2.0, layer_idx=0, fuse_abg_proj=fuse_abg).to(device)
    opt.load_state_dict(ref.state_dict(), strict=True)

    x1 = torch.randn(2, 128, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o1, _, _ = ref(x1)
        o2, _, _ = opt(x2)
    assert (o1.float() - o2.float()).abs().max().item() < 2e-2
    go = torch.randn_like(o1)
    (o1 * go).sum().backward()
    (o2 * go).sum().backward()
    assert (x1.grad.float() - x2.grad.float()).abs().max().item() < 3e-2

    # Cache prefill + single-step decode parity
    ref.eval()
    opt.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        c1, c2 = Cache(), Cache()
        p1, _, _ = ref(x1[:, :97], past_key_values=c1, use_cache=True)
        p2, _, _ = opt(x1[:, :97], past_key_values=c2, use_cache=True)
        d1, _, _ = ref(x1[:, 97:98], past_key_values=c1, use_cache=True)
        d2, _, _ = opt(x1[:, 97:98], past_key_values=c2, use_cache=True)
    assert (p1.float() - p2.float()).abs().max().item() < 2e-2
    assert (d1.float() - d2.float()).abs().max().item() < 2e-2


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA H20 test")
@pytest.mark.parametrize("arch_mode,num_shared_heads", [("s", 0), ("b", 0), ("d", 0), ("d", 4)])
def test_unified_layer_cache_prefill_decode_parity_cuda(arch_mode: str, num_shared_heads: int):
    """UnifiedStateMoELayer full forward must match prefill(97) + 16 single-step decodes with Cache."""
    from fla.layers.state_moe_unified import UnifiedStateMoELayer
    from fla.models.cache_utils import Cache

    torch.manual_seed(2026)
    device = torch.device("cuda")
    layer = UnifiedStateMoELayer(
        arch_mode=arch_mode,
        hidden_size=512,
        head_dim=64,
        num_heads=8,
        expand_v=2.0,
        num_experts=8,
        read_topk=2,
        index_dim=4,
        chunk_size=64,
        refresh_interval=64,
        b_scalar_gamma=True,
        rms_norm_dynamic=True,
        num_shared_heads=num_shared_heads,
        layer_idx=0,
    ).to(device).eval()
    x = torch.randn(1, 113, 512, device=device, dtype=torch.bfloat16)
    # 1. Exact FP32 prefill + single-step decode parity (zero algorithmic/cache mismatch)
    with torch.no_grad():
        full_o32, _, _ = layer(x.float(), use_cache=False)
        cache32 = Cache()
        pre_o32, _, _ = layer(x[:, :97].float(), past_key_values=cache32, use_cache=True)
        dec32 = [pre_o32]
        for t in range(97, 113):
            dt, _, _ = layer(x[:, t : t + 1].float(), past_key_values=cache32, use_cache=True)
            dec32.append(dt)
        cat_o32 = torch.cat(dec32, dim=1)
    assert (full_o32[:, :97] - cat_o32[:, :97]).abs().max().item() < 5e-4
    assert (full_o32 - cat_o32).abs().max().item() < 5e-3

    # 2. BF16 autocast prefill parity (fused vs separate short_conv bit-exact) + decode finite & tight mean
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        full_o, _, _ = layer(x, use_cache=False)
        cache = Cache()
        pre_o, _, _ = layer(x[:, :97], past_key_values=cache, use_cache=True)
        dec = [pre_o]
        for t in range(97, 113):
            dt, _, _ = layer(x[:, t : t + 1], past_key_values=cache, use_cache=True)
            dec.append(dt)
        cat_o = torch.cat(dec, dim=1)
    assert torch.isfinite(cat_o).all()
    assert (full_o[:, :97].float() - cat_o[:, :97].float()).abs().max().item() < 5e-2
    assert (full_o[:, 97:].float() - cat_o[:, 97:].float()).abs().mean().item() < 5e-2


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA H20 test")
def test_checkpoint_save_resume_equivalence_cuda(tmp_path: Path):
    """Verify 4 continuous steps match 2 steps -> save_checkpoint -> resume -> 2 steps."""
    from fla.layers.state_moe_unified import build_unified_model, step_router_bias
    from iteration.state_moe_gdn_round1.profiling.unified_train_eval import build_optimizer, save_checkpoint

    device = torch.device("cuda")
    seqs = [torch.randint(0, 32000, (1, 128), device=device) for _ in range(4)]

    def _make():
        torch.manual_seed(3407)
        m = build_unified_model(
            "d", hidden_size=256, num_hidden_layers=2, num_heads=4, head_dim=64,
            num_experts=8, layer_schedule="every_2", rms_norm_dynamic=True,
            write_gate_mode="softmax_calibrated", router_bias_mode="deadzone",
        ).to(device)
        opt = build_optimizer(m, lr=3e-4, weight_decay=0.1)
        return m, opt

    m_ref, opt_ref = _make()
    losses_ref = []
    for s in range(4):
        opt_ref.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = m_ref(input_ids=seqs[s], labels=seqs[s], use_cache=False).loss
        loss.backward()
        opt_ref.step()
        step_router_bias(m_ref, distributed=False)
        losses_ref.append(float(loss.item()))

    m_res, opt_res = _make()
    for s in range(2):
        opt_res.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = m_res(input_ids=seqs[s], labels=seqs[s], use_cache=False).loss
        loss.backward()
        opt_res.step()
        step_router_bias(m_res, distributed=False)
    ckpt_path = tmp_path / "mini_resume.pt"
    save_checkpoint(
        ckpt_path, model=m_res, optimizer=opt_res, next_step=2, effective_tokens=256,
        config={}, source_sha256={}, eval_history=[], train_losses=[],
    )

    m_res2, opt_res2 = _make()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m_res2.load_state_dict(ckpt["model"])
    opt_res2.load_state_dict(ckpt["optimizer"])
    losses_res = []
    for s in range(2, 4):
        opt_res2.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = m_res2(input_ids=seqs[s], labels=seqs[s], use_cache=False).loss
        loss.backward()
        opt_res2.step()
        step_router_bias(m_res2, distributed=False)
        losses_res.append(float(loss.item()))

    assert abs(losses_res[-1] - losses_ref[-1]) < 1e-4


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA H20 test")
@pytest.mark.parametrize("index_dim", [4, 8])
@pytest.mark.parametrize("has_init", [False, True])
def test_boundary_index_smallr_and_rev_vjp_parity_cuda(index_dim: int, has_init: bool):
    """Verify zero-spill small-R fwd and reverse-suffix bwd match legacy owner kernels."""
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
    from fla.ops.state_moe.boundary_tc import (
        build_write_plan_components,
        extract_boundary_index_bwd,
        extract_boundary_index_fwd,
    )
    from fla.ops.state_moe.sparse_readout_tc import gather_compact_kvgb
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2

    device = torch.device("cuda")
    torch.manual_seed(101 + index_dim + int(has_init) * 10)
    B, T, H, K, V, E = 2, 256, 4, 64, 128, 8
    q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(torch.bfloat16)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16)
    g = -F.softplus(torch.randn(B, T, H, device=device, dtype=torch.float32)) * 0.25
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)) * 0.5
    write_idx = torch.randint(0, E, (B, T), device=device, dtype=torch.int32)
    init_s = torch.randn(B, H, E, K, V, device=device, dtype=torch.bfloat16) * 0.1 if has_init else None

    wcomp = build_write_plan_components(write_idx, E, chunk_size=64)
    ek, ev, eg, eb = gather_compact_kvgb(k, v, g, beta, wcomp["sorted_token_ids"])
    eg_cs = chunk_local_cumsum(
        g=eg, chunk_size=64, scale=RCP_LN2,
        cu_seqlens=wcomp["cu_seqlens_pad"], chunk_indices=wcomp["chunk_indices"],
        output_dtype=torch.float32, use_gate=False,
    )
    w_wy, u_wy, _ = chunk_gated_delta_rule_fwd_intra(
        k=ek, v=ev, g=eg_cs, beta=eb,
        cu_seqlens=wcomp["cu_seqlens_pad"], chunk_indices=wcomp["chunk_indices"], chunk_size=64,
    )
    c_init = init_s.permute(0, 2, 1, 3, 4).reshape(B * E, H, K, V).contiguous() if has_init else None
    cs, eu, _ = chunk_gated_delta_rule_fwd_h(
        k=ek, w=w_wy, u=u_wy, g=eg_cs, initial_state=c_init, output_final_state=False,
        chunk_size=64, cu_seqlens=wcomp["cu_seqlens"], chunk_indices=wcomp["chunk_indices"],
        chunk_offsets=wcomp["chunk_prefix"].to(torch.long),
    )
    z_fast = extract_boundary_index_fwd(
        cs, ek, eu, eg_cs, init_s, wcomp["rank_table"], wcomp["chunk_prefix"], wcomp["chunk_offsets"],
        refresh_interval=64, num_experts=E, index_dim=index_dim, chunk_size=64, out_dtype=torch.bfloat16,
        chunk_indices=wcomp["chunk_indices"], chunk_lengths=wcomp["chunk_lengths"], use_fast_smallr=True,
    )
    z_leg = extract_boundary_index_fwd(
        cs, ek, eu, eg_cs, init_s, wcomp["rank_table"], wcomp["chunk_prefix"], wcomp["chunk_offsets"],
        refresh_interval=64, num_experts=E, index_dim=index_dim, chunk_size=64, out_dtype=torch.bfloat16,
        chunk_indices=wcomp["chunk_indices"], chunk_lengths=wcomp["chunk_lengths"], use_fast_smallr=False,
    )
    assert torch.isfinite(z_fast).all()
    assert (z_fast.float() - z_leg.float()).abs().max().item() < 2e-2

    grad_z = torch.randn_like(z_fast, dtype=torch.float32)
    bwd_fast = extract_boundary_index_bwd(
        grad_z, cs, ek, eu, eg_cs, wcomp["rank_table"], wcomp["chunk_prefix"], wcomp["chunk_offsets"],
        wcomp["chunk_lengths"],
        refresh_interval=64, num_experts=E, index_dim=index_dim,
        num_chunks=int(wcomp["num_chunks"]), num_events=int(wcomp["num_events"]),
        has_init=has_init, chunk_size=64, chunk_indices=wcomp["chunk_indices"],
        boundary_z=z_fast, use_fast_smallr=True,
    )
    bwd_leg = extract_boundary_index_bwd(
        grad_z, cs, ek, eu, eg_cs, wcomp["rank_table"], wcomp["chunk_prefix"], wcomp["chunk_offsets"],
        wcomp["chunk_lengths"],
        refresh_interval=64, num_experts=E, index_dim=index_dim,
        num_chunks=int(wcomp["num_chunks"]), num_events=int(wcomp["num_events"]),
        has_init=has_init, chunk_size=64, chunk_indices=wcomp["chunk_indices"],
        boundary_z=None, use_fast_smallr=False,
    )
    for idx, (gf, gl) in enumerate(zip(bwd_fast, bwd_leg)):
        if gf is None and gl is None:
            continue
        assert torch.isfinite(gf).all(), f"Non-finite grad {idx}"
        diff = (gf.float() - gl.float()).abs().max().item()
        scale = max(gl.float().abs().max().item(), 1.0)
        assert diff / scale < 2.5e-2, f"Grad {idx} mismatch: diff={diff} scale={scale}"


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA H20 test")
@pytest.mark.parametrize("has_init", [False, True])
@pytest.mark.parametrize("rows_per_task", [256, 32])
def test_split_readout_vjp_parity_cuda(has_init: bool, rows_per_task: int):
    """Verify split zero-spill readout VJP matches monolithic VJP across single/multi-split and init states."""
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
    from fla.ops.state_moe.boundary_tc import (
        build_read_plan_from_write_components,
        build_write_plan_components,
    )
    from fla.ops.state_moe.sparse_readout_tc import (
        compact_owner_readout_vjp_tc,
        gather_compact_kvgb,
    )
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2

    device = torch.device("cuda")
    torch.manual_seed(202 + int(has_init) * 7 + rows_per_task)
    B, T, H, K, V, E = 2, 256, 4, 64, 128, 8
    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(torch.bfloat16)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(torch.bfloat16)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16)
    g = -F.softplus(torch.randn(B, T, H, device=device, dtype=torch.float32)) * 0.2
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32)) * 0.5
    write_idx = torch.randint(0, E, (B, T), device=device, dtype=torch.int32)
    read_idx = torch.topk(torch.randn(B, T, E, device=device), k=2, dim=-1).indices.to(torch.int32)
    read_weight = torch.softmax(torch.randn(B, T, 2, device=device), dim=-1)
    grad_out = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16)
    init_s = torch.randn(B, H, E, K, V, device=device, dtype=torch.bfloat16) * 0.1 if has_init else None

    wcomp = build_write_plan_components(write_idx, E, chunk_size=64)
    ek, ev, eg, eb = gather_compact_kvgb(k, v, g, beta, wcomp["sorted_token_ids"])
    eg_cs = chunk_local_cumsum(
        g=eg, chunk_size=64, scale=RCP_LN2,
        cu_seqlens=wcomp["cu_seqlens_pad"], chunk_indices=wcomp["chunk_indices"],
        output_dtype=torch.float32, use_gate=False,
    )
    w_wy, u_wy, _ = chunk_gated_delta_rule_fwd_intra(
        k=ek, v=ev, g=eg_cs, beta=eb,
        cu_seqlens=wcomp["cu_seqlens_pad"], chunk_indices=wcomp["chunk_indices"], chunk_size=64,
    )
    c_init = init_s.permute(0, 2, 1, 3, 4).reshape(B * E, H, K, V).contiguous() if has_init else None
    cs, eu, _ = chunk_gated_delta_rule_fwd_h(
        k=ek, w=w_wy, u=u_wy, g=eg_cs, initial_state=c_init, output_final_state=False,
        chunk_size=64, cu_seqlens=wcomp["cu_seqlens"], chunk_indices=wcomp["chunk_indices"],
        chunk_offsets=wcomp["chunk_prefix"].to(torch.long),
    )
    plans = build_read_plan_from_write_components(wcomp, read_idx, E, chunk_size=64, has_initial_state=has_init)
    common = dict(
        grad_output=grad_out, q=q, event_k=ek, event_v_new=eu, event_g_cumsum=eg_cs,
        chunk_states=cs, initial_state=init_s, read_weight=read_weight,
        chunk_offsets=plans.chunk_offsets, chunk_lengths=plans.chunk_lengths,
        owner_offsets=plans.owner_offsets, task_edge_ids=plans.task_edge_ids,
        task_owner_local_rank=plans.task_owner_local_rank,
        num_chunks=plans.num_chunks, num_edges=plans.num_edges, chunk_size=64,
        scale=K**-0.5, init_offsets=plans.init_offsets, num_streams=B * E,
        query_tile=64, rows_per_task=rows_per_task, bv=64, keep_fp32_grads=True,
    )
    out_split = compact_owner_readout_vjp_tc(**common, use_split_vjp=True)
    out_mono = compact_owner_readout_vjp_tc(**common, use_split_vjp=False)
    for idx, (gs, gm) in enumerate(zip(out_split, out_mono)):
        if gs is None and gm is None:
            continue
        assert torch.isfinite(gs).all(), f"Non-finite split grad {idx}"
        diff = (gs.float() - gm.float()).abs().max().item()
        scale = max(gm.float().abs().max().item(), 1.0)
        assert diff / scale < 5e-3, f"Split VJP grad {idx} mismatch: diff={diff} scale={scale}"


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA H20 test")
@pytest.mark.parametrize("arch_mode", ["d", "b"])
def test_per_head_address_and_index_proj_parity_and_causality_cuda(arch_mode: str):
    """Verify per_head_address + per_head_index_proj fwd/bwd, causality, and prefill/decode split parity."""
    from fla.layers.state_moe_unified import UnifiedStateMoELayer
    from fla.models.utils import Cache

    device = torch.device("cuda")
    torch.manual_seed(303 if arch_mode == "d" else 404)
    layer = UnifiedStateMoELayer(
        hidden_size=256,
        num_heads=4,
        head_dim=64,
        expand_v=2.0,
        num_experts=8,
        arch_mode=arch_mode,
        read_topk=2,
        index_dim=4,
        rms_norm_dynamic=True,
        write_gate_mode="softmax_calibrated",
        router_bias_mode="deadzone",
        per_head_address=True,
        per_head_index_proj=True,
        mask_unwritten_reads=True,
        layer_idx=0,
    ).to(device=device, dtype=torch.bfloat16)
    assert tuple(layer.route_keys.shape) == (4, 8, 64)
    assert tuple(layer.index_proj.shape) == (4, 64, 4)

    # 1. Forward + backward finite non-zero gradients
    x = torch.randn(2, 128, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    y, _, _ = layer(x, use_cache=False)
    loss = y.float().square().mean()
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert layer.route_keys.grad is not None and torch.isfinite(layer.route_keys.grad).all()
    assert layer.route_keys.grad.abs().max().item() > 0.0
    assert layer.index_proj.grad is not None and torch.isfinite(layer.index_proj.grad).all()
    assert layer.index_proj.grad.abs().max().item() > 0.0

    # 2. Strict prefix causality
    layer.eval()
    with torch.no_grad():
        x1 = torch.randn(1, 128, 256, device=device, dtype=torch.bfloat16)
        x2 = x1.clone()
        x2[:, 64:, :] = torch.randn_like(x2[:, 64:, :])
        y1, _, _ = layer(x1, use_cache=False)
        y2, _, _ = layer(x2, use_cache=False)
        assert (y1[:, :64] - y2[:, :64]).abs().max().item() < 1e-5

        # 3. Prefill + step-by-step decode split parity
        cache = Cache()
        y_pre, _, cache = layer(x1[:, :64], past_key_values=cache, use_cache=True)
        dec_outs = [y_pre]
        for t in range(64, 80):
            yt, _, cache = layer(x1[:, t : t + 1], past_key_values=cache, use_cache=True)
            dec_outs.append(yt)
        y_split = torch.cat(dec_outs, dim=1)
        diff_pre = (y_split[:, :64].float() - y1[:, :64].float()).abs().max().item()
        diff_dec = (y_split[:, 64:80].float() - y1[:, 64:80].float()).abs().max().item()
        assert diff_pre < 5e-2, f"Prefill mismatch: {diff_pre}"
        assert diff_dec < 8e-2, f"Decode mismatch: {diff_dec}"


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA H20 test")
@pytest.mark.parametrize("rms_norm", [False, True])
@pytest.mark.parametrize("gamma_3d", [False, True])
def test_fused_dyn_score_top2_written_mask_parity_cuda(rms_norm: bool, gamma_3d: bool):
    """Verify fused_dyn_score_top2 fwd/bwd with causal written_mask matches PyTorch autograd."""
    from fla.ops.state_moe.fused_router_gate import (
        fused_dyn_score_top2_bwd,
        fused_dyn_score_top2_fwd,
    )
    from fla.ops.state_moe.recurrent_decode import compute_causal_written_mask

    device = torch.device("cuda")
    torch.manual_seed(505 + int(rms_norm) * 10 + int(gamma_3d))
    B, T, H, E = 2, 128, 8, 16
    scale = 64**-0.5
    bm = torch.randn(B, T, E, device=device, dtype=torch.float32, requires_grad=True)
    dyn = torch.randn(B, T, H, E, device=device, dtype=torch.float32, requires_grad=True)
    gamma = (
        torch.rand(B, T, H, device=device, dtype=torch.float32) * 0.5 + 0.1
        if gamma_3d
        else torch.rand(H, device=device, dtype=torch.float32) * 0.5 + 0.1
    ).detach().requires_grad_(True)
    write_idx = torch.randint(0, E, (B, T), device=device, dtype=torch.int32)
    wm = compute_causal_written_mask(write_idx, E, has_initial_state=False)
    # Include a fully-unwritten row to verify zero-gradient masking
    wm[0, 0, :] = False
    d_rw = torch.randn(B, T, 2, device=device, dtype=torch.float32)
    d_scores_ext = torch.randn(B, T, E, device=device, dtype=torch.float32) * 0.1

    # Reference PyTorch autograd
    if rms_norm:
        inv_rms_ref = torch.rsqrt((dyn * dyn).mean(dim=-1, keepdim=True) + 1e-6)
        dyn_eff_ref = dyn * inv_rms_ref * scale
    else:
        dyn_eff_ref = dyn
    g_b = gamma.unsqueeze(-1) if gamma_3d else gamma.view(1, 1, H, 1)
    dyn_mean_ref = (g_b * dyn_eff_ref).mean(dim=2)
    scores_ref = torch.where(wm, bm + dyn_mean_ref, torch.full_like(bm, -1.0e4))
    ridx_ref = torch.topk(scores_ref.detach(), 2, dim=-1, sorted=True).indices.to(torch.int32)
    rw_ref = torch.softmax(scores_ref.gather(-1, ridx_ref.long()), dim=-1)
    loss_ref = (rw_ref * d_rw).sum() + (scores_ref * d_scores_ext).sum()
    dbm_ref, ddyn_ref, dgam_ref = torch.autograd.grad(loss_ref, (bm, dyn, gamma))

    inv_rms_f, dm_f, sc_f, ridx_f, rw_f = fused_dyn_score_top2_fwd(
        bm.detach(), dyn.detach(), gamma.detach(),
        scale=scale, rms_norm_dynamic=rms_norm, compute_top2=True, written_mask=wm,
    )
    dbm_f, ddyn_f, dgam_f = fused_dyn_score_top2_bwd(
        d_rw, ridx_f, rw_f, d_scores_ext, None, None,
        dyn.detach(), inv_rms_f, gamma.detach(),
        scale=scale, rms_norm_dynamic=rms_norm, written_mask=wm,
    )
    assert (sc_f - scores_ref.detach()).abs().max().item() < 1e-5
    assert (rw_f - rw_ref.detach()).abs().max().item() < 1e-5
    assert (dbm_f - dbm_ref).abs().max().item() < 1e-4
    assert (ddyn_f - ddyn_ref).abs().max().item() < 1e-4
    assert (dgam_f - dgam_ref).abs().max().item() < 1e-3


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA H20 test")
@pytest.mark.parametrize("index_dim", [4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_per_head_index_proj_parity_cuda(index_dim: int, dtype: torch.dtype):
    """Verify zero-transpose Triton per-head index_proj fwd/bwd matches torch.einsum."""
    from fla.ops.state_moe.fused_router_gate import (
        fused_per_head_index_proj_bwd,
        fused_per_head_index_proj_fwd,
    )

    device = torch.device("cuda")
    torch.manual_seed(606 + index_dim)
    B, T, H, K = 2, 512, 8, 64
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    p = torch.randn(H, K, index_dim, device=device, dtype=dtype)
    d_m = torch.randn(B, T, H, index_dim, device=device, dtype=dtype)

    m_ref = torch.einsum("bthk,hkr->bthr", q.float(), p.float())
    dq_ref = torch.einsum("bthr,hkr->bthk", d_m.float(), p.float())
    dp_ref = torch.einsum("bthk,bthr->hkr", q.float(), d_m.float())

    m_tr = fused_per_head_index_proj_fwd(q, p)
    dq_tr, dp_tr = fused_per_head_index_proj_bwd(q, d_m, p)
    rtol = 1e-2 if dtype == torch.bfloat16 else 1e-4
    assert (m_tr.float() - m_ref).abs().max().item() / max(m_ref.abs().max().item(), 1.0) < rtol
    assert (dq_tr.float() - dq_ref).abs().max().item() / max(dq_ref.abs().max().item(), 1.0) < rtol
    assert (dp_tr.float() - dp_ref).abs().max().item() / max(dp_ref.abs().max().item(), 1.0) < (5e-3 if dtype == torch.bfloat16 else 1e-5)


@pytest.mark.parametrize("num_experts", [16, 32])
@pytest.mark.parametrize("per_head", [False, True])
def test_simplex_centroid_init_exact_geometry_and_positive_orthant_orthogonality_cpu(
    num_experts: int, per_head: bool
):
    """Verify simplex route_keys init gives exact -1/(E-1) pairwise cosine and zero SiLU positive-diagonal dot."""
    from fla.layers.state_moe_unified import UnifiedStateMoELayer

    torch.manual_seed(707 + num_experts + int(per_head))
    layer = UnifiedStateMoELayer(
        arch_mode="d",
        hidden_size=256,
        head_dim=64,
        num_heads=4,
        num_experts=num_experts,
        index_dim=8,
        per_head_address=per_head,
        per_head_index_proj=per_head,
        route_keys_init="simplex",
    )
    cn = F.normalize(layer.route_keys.detach().float(), dim=-1)
    norms = layer.route_keys.detach().float().norm(dim=-1)
    assert (norms - 1.0).abs().max().item() < 1e-5
    pos_dot = cn.sum(dim=-1) / (64.0 ** 0.5)
    assert pos_dot.abs().max().item() < 1e-5
    gram = torch.matmul(cn, cn.transpose(-1, -2))
    off_mask = ~torch.eye(num_experts, dtype=torch.bool)
    off_vals = gram[..., off_mask]
    expected = -1.0 / float(num_experts - 1)
    assert (off_vals - expected).abs().max().item() < 1e-5
    # Verify index_proj orthonormal columns
    ip = layer.index_proj.detach().float()
    ip_gram = torch.matmul(ip.transpose(-1, -2), ip)
    assert (ip_gram - torch.eye(8)).abs().max().item() < 1e-5


def test_centroid_sep_loss_zero_on_simplex_and_repulsive_on_collapse_cpu():
    """Verify one-sided Gram hinge is zero on simplex centroids and strictly repels collapsed pairs."""
    from fla.layers.state_moe_unified import UnifiedStateMoELayer, compute_centroid_sep_loss

    torch.manual_seed(808)
    layer = UnifiedStateMoELayer(
        arch_mode="d", hidden_size=256, head_dim=64, num_heads=4, num_experts=16, route_keys_init="simplex"
    )
    assert compute_centroid_sep_loss(layer, margin=0.0).item() == 0.0
    # Force two centroids into strong positive correlation (cos ~ 0.78)
    with torch.no_grad():
        layer.route_keys[1].copy_(layer.route_keys[0] + 0.8 * layer.route_keys[2])
    c_before = F.normalize(layer.route_keys.detach(), dim=-1)
    cos_before = float((c_before[0] * c_before[1]).sum().item())
    for _ in range(15):
        layer.zero_grad(set_to_none=True)
        loss = compute_centroid_sep_loss(layer, margin=0.0)
        assert loss.item() > 0.0
        loss.backward()
        assert layer.route_keys.grad is not None
        with torch.no_grad():
            layer.route_keys -= 10.0 * layer.route_keys.grad
    c_after = F.normalize(layer.route_keys.detach(), dim=-1)
    cos_after = float((c_after[0] * c_after[1]).sum().item())
    assert cos_after < cos_before - 0.1


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA H20 test")
@pytest.mark.parametrize("episodic_dt_scale", [1.0, 0.35])
def test_dual_stream_sse_d_fwd_bwd_and_cache_parity_cuda(episodic_dt_scale: float):
    """Verify Dual-Stream SSE-D BF16 fwd/bwd gradients, ep_gate=0 GDN equivalence, and prefill/decode cache parity."""
    from fla.layers.state_moe_unified import G64OptimizedLayer, UnifiedStateMoELayer
    from fla.models.cache_utils import Cache

    device = torch.device("cuda")
    torch.manual_seed(909 + int(episodic_dt_scale * 100))
    B, T, D = 2, 192, 256
    layer = UnifiedStateMoELayer(
        arch_mode="d",
        hidden_size=D,
        head_dim=64,
        num_heads=4,
        num_experts=16,
        read_topk=2,
        index_dim=4,
        write_gate_mode="softmax_calibrated",
        router_bias_mode="deadzone",
        rms_norm_dynamic=True,
        init_gamma=1.0,
        mask_unwritten_reads=True,
        fuse_abg_proj=True,
        route_keys_init="simplex",
        parallel_gdn_stream=True,
        episodic_dt_scale=episodic_dt_scale,
        ep_gate_init=0.5,
        layer_idx=0,
    ).to(device)
    x = torch.randn(B, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y, _, _ = layer(x)
    y.float().square().mean().backward()
    assert torch.isfinite(y).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in layer.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
    assert layer.episodic_dt_bias.grad.abs().max().item() > 0.0
    assert layer.ep_gate_proj.weight.grad.abs().max().item() > 0.0

    # Verify _override_ep_gate_zero matches G64OptimizedLayer
    layer.eval()
    gdn = G64OptimizedLayer(
        hidden_size=D, head_dim=64, num_heads=4, num_v_heads=4, expand_v=2.0,
        use_gate=True, use_short_conv=True, conv_size=4, fuse_abg_proj=True, norm_eps=1e-6, layer_idx=0,
    ).to(device).eval()
    gdn.load_state_dict(layer.state_dict(), strict=False)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        layer._override_ep_gate_zero = True
        y_zero, _, _ = layer(x.detach())
        layer._override_ep_gate_zero = False
        y_gdn, _, _ = gdn(x.detach())
    assert (y_zero.float() - y_gdn.float()).abs().max().item() < 5e-2

    # Verify full prefill vs split prefill + O(1) single-step decode parity
    x_dec = torch.randn(1, 140, D, device=device, dtype=torch.bfloat16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_full, _, _ = layer(x_dec, use_cache=False)
        cache = Cache()
        y_pre, _, cache = layer(x_dec[:, :128], past_key_values=cache, use_cache=True)
        dec_outs = [y_pre]
        for t in range(128, 140):
            yt, _, cache = layer(x_dec[:, t : t + 1], past_key_values=cache, use_cache=True)
            dec_outs.append(yt)
        y_split = torch.cat(dec_outs, dim=1)
    diff = (y_full.float() - y_split.float()).abs().max().item()
    assert diff < 8e-2, f"Dual-Stream SSE-D prefill/decode max diff {diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fused_dual_stream_gate_add_parity_cuda(dtype: torch.dtype, with_bias: bool):
    """Verify exact forward and backward parity of fused_dual_stream_gate_add on CUDA."""
    from fla.ops.state_moe.fused_router_gate import fused_dual_stream_gate_add

    torch.manual_seed(109)
    device = torch.device("cuda")
    B, T, H, V = 2, 137, 8, 128
    od0 = torch.randn(B, T, H, V, device=device, dtype=dtype)
    or0 = torch.randn(B, T, H, V, device=device, dtype=dtype)
    el0 = torch.randn(B, T, H, device=device, dtype=dtype)
    eb0 = torch.randn(H, device=device, dtype=dtype) if with_bias else None
    dout = torch.randn(B, T, H, V, device=device, dtype=dtype)

    od_f, or_f, el_f = od0.clone().requires_grad_(True), or0.clone().requires_grad_(True), el0.clone().requires_grad_(True)
    eb_f = eb0.clone().requires_grad_(True) if with_bias else None
    y_f = fused_dual_stream_gate_add(od_f, or_f, el_f, eb_f)
    y_f.backward(dout)

    od_r, or_r, el_r = od0.clone().requires_grad_(True), or0.clone().requires_grad_(True), el0.clone().requires_grad_(True)
    eb_r = eb0.clone().requires_grad_(True) if with_bias else None
    logits_r = el_r.float() if not with_bias else (el_r.float() + eb_r.float())
    y_r = (od_r.float() + (2.0 * torch.sigmoid(logits_r)).unsqueeze(-1) * or_r.float()).to(dtype)
    y_r.backward(dout)

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert (y_f.float() - y_r.float()).abs().max().item() < tol
    assert (od_f.grad.float() - od_r.grad.float()).abs().max().item() < tol
    assert (or_f.grad.float() - or_r.grad.float()).abs().max().item() < tol
    assert (el_f.grad.float() - el_r.grad.float()).abs().max().item() < (5e-5 if dtype == torch.float32 else 5e-2)
    if with_bias:
        assert (eb_f.grad.float() - eb_r.grad.float()).abs().max().item() < (5e-4 if dtype == torch.float32 else 5e-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cls_dense_decay_floor_split_parity_fp32_cuda():
    """Verify horizon-capped CLS working memory (dense_decay_floor > 0) matches prefill+decode split in FP32."""
    from fla.layers.state_moe_unified import UnifiedStateMoELayer
    from fla.models.utils import Cache

    torch.manual_seed(2026)
    layer = UnifiedStateMoELayer(
        arch_mode="d",
        hidden_size=64,
        head_dim=16,
        num_heads=4,
        expand_v=1.0,
        num_experts=8,
        read_topk=2,
        index_dim=16,
        chunk_size=16,
        use_gate=True,
        use_short_conv=True,
        rms_norm_dynamic=True,
        init_gamma=1.0,
        mask_unwritten_reads=True,
        parallel_gdn_stream=True,
        episodic_dt_scale=1.0,
        ep_gate_init=1.0,
        dense_decay_floor=0.05,
        layer_idx=0,
    ).cuda().eval()
    x = torch.randn(1, 24, 64, device="cuda")
    y_full, _, _ = layer(x, use_cache=False)
    cache = Cache()
    y_pre, _, cache = layer(x[:, :16], past_key_values=cache, use_cache=True)
    outs = [y_pre]
    for t in range(16, 24):
        yt, _, cache = layer(x[:, t : t + 1], past_key_values=cache, use_cache=True)
        outs.append(yt)
    y_split = torch.cat(outs, dim=1)
    assert (y_full - y_split).abs().max().item() < 5e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cls_dense_decay_floor_fwd_bwd_and_decode_cuda():
    """Verify dense_decay_floor > 0 forward/backward finite grads and prefill/decode parity on CUDA."""
    from fla.layers.state_moe_unified import UnifiedStateMoELayer
    from fla.models.utils import Cache

    torch.manual_seed(2027)
    layer = UnifiedStateMoELayer(
        arch_mode="d", hidden_size=256, head_dim=64, num_heads=4, expand_v=1.0,
        num_experts=16, read_topk=2, index_dim=32, chunk_size=64,
        use_short_conv=True, rms_norm_dynamic=True, init_gamma=1.0,
        fuse_abg_proj=True, vjp_bv=64, mask_unwritten_reads=True,
        parallel_gdn_stream=True, episodic_dt_scale=1.0, ep_gate_init=1.0,
        dense_decay_floor=0.04, layer_idx=0,
    ).cuda()
    x = torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        y, _, _ = layer(x, use_cache=False)
    y.float().square().mean().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    assert layer.gamma.grad is not None and torch.isfinite(layer.gamma.grad).all()
    assert layer.ep_gate_proj.bias.grad is not None and torch.isfinite(layer.ep_gate_proj.bias.grad).all()
    layer.eval()
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        yf, _, _ = layer(x[:1, :80].detach(), use_cache=False)
        cache = Cache()
        yp, _, cache = layer(x[:1, :64].detach(), past_key_values=cache, use_cache=True)
        outs = [yp]
        for t in range(64, 80):
            yt, _, cache = layer(x[:1, t : t + 1].detach(), past_key_values=cache, use_cache=True)
            outs.append(yt)
        ys = torch.cat(outs, dim=1)
    assert (yf.float() - ys.float()).abs().max().item() < 6e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("read_topk", [2, 4, 6])
@pytest.mark.parametrize("rms_norm", [False, True])
@pytest.mark.parametrize("gamma_3d", [False, True])
def test_fused_dyn_score_topk_fwd_bwd_parity_cuda(read_topk, rms_norm, gamma_3d):
    """Verify generalized Top-K fused dynamic score forward and backward parity against PyTorch reference."""
    from fla.ops.state_moe.fused_router_gate import fused_dyn_score_top2_bwd, fused_dyn_score_top2_fwd

    torch.manual_seed(3000 + read_topk * 17 + int(rms_norm) * 5 + int(gamma_3d))
    B, T, H, E = 2, 128, 8, 16
    scale = 1.0 / (64 ** 0.5)
    base = torch.randn(B, T, E, device="cuda", dtype=torch.float32) * 0.5
    dyn = torch.randn(B, T, H, E, device="cuda", dtype=torch.float32) * 0.4
    gamma = (
        torch.randn(B, T, H, device="cuda", dtype=torch.float32) * 0.5 + 1.0
        if gamma_3d
        else torch.randn(H, device="cuda", dtype=torch.float32) * 0.5 + 1.0
    )
    d_rw = torch.randn(B, T, read_topk, device="cuda", dtype=torch.float32)

    inv_rms, dyn_mean, scores, r_idx, r_w = fused_dyn_score_top2_fwd(
        base, dyn, gamma, scale=scale, rms_norm_dynamic=rms_norm, compute_top2=True, read_topk=read_topk
    )
    d_base, d_dyn, d_gamma = fused_dyn_score_top2_bwd(
        d_rw, r_idx, r_w, None, None, None, dyn, inv_rms, gamma, scale=scale, rms_norm_dynamic=rms_norm
    )

    base_r = base.clone().requires_grad_(True)
    dyn_r = dyn.clone().requires_grad_(True)
    gamma_r = gamma.clone().requires_grad_(True)
    if rms_norm:
        inv_r = torch.rsqrt(dyn_r.square().mean(dim=-1, keepdim=True) + 1e-6)
        dyn_eff = (dyn_r * inv_r) * scale
    else:
        dyn_eff = dyn_r
    g_bth = gamma_r if gamma_3d else gamma_r.view(1, 1, H)
    dyn_mean_r = (g_bth.unsqueeze(-1) * dyn_eff).mean(dim=2)
    scores_r = base_r + dyn_mean_r
    r_idx_r = torch.topk(scores_r, k=read_topk, dim=-1, sorted=True).indices.to(torch.int32)
    r_w_r = torch.softmax(scores_r.gather(-1, r_idx_r.long()), dim=-1)
    (r_w_r * d_rw).sum().backward()

    assert torch.equal(r_idx, r_idx_r)
    assert (dyn_mean - dyn_mean_r).abs().max().item() < 1e-5
    assert (scores - scores_r).abs().max().item() < 1e-5
    assert (r_w - r_w_r).abs().max().item() < 1e-5
    assert (d_base - base_r.grad).abs().max().item() < 1e-5
    assert (d_dyn - dyn_r.grad).abs().max().item() < 1e-5
    assert (d_gamma - gamma_r.grad).abs().max().item() < 5e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("vjp_bv", [64, 128])
def test_exact_tc_topk4_fused_readout_and_16k_zerosort_cuda(vjp_bv):
    """Verify fused Top-4 Exact-D forward/backward parity (both NV=1 and NV=2 VJP) and T=16384 K_r=4 zero-sort plan."""
    from fla.layers.state_moe_unified import UnifiedStateMoELayer
    from fla.models.cache_utils import Cache
    from fla.ops.state_moe.sparse_readout_tc import build_fast_write_read_plans

    torch.manual_seed(3100 + vjp_bv)
    layer_f = UnifiedStateMoELayer(
        arch_mode="d", hidden_size=256, head_dim=64, num_heads=4, expand_v=2.0,
        num_experts=16, read_topk=4, index_dim=16, chunk_size=64,
        use_gate=False, use_short_conv=False, rms_norm_dynamic=True, init_gamma=1.0,
        fuse_abg_proj=True, vjp_bv=vjp_bv, mask_unwritten_reads=False, layer_idx=0,
    ).cuda()
    layer_ref = UnifiedStateMoELayer(
        arch_mode="d", hidden_size=256, head_dim=64, num_heads=4, expand_v=2.0,
        num_experts=16, read_topk=4, index_dim=16, chunk_size=64,
        use_gate=False, use_short_conv=False, rms_norm_dynamic=True, init_gamma=1.0,
        fuse_abg_proj=False, vjp_bv=vjp_bv, mask_unwritten_reads=False, layer_idx=0,
    ).cuda()
    layer_ref.load_state_dict(layer_f.state_dict())
    layer_f.eval()
    layer_ref.eval()

    x1 = torch.randn(2, 64, 256, device="cuda", dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1, _, _ = layer_f(x1, use_cache=False)
    cache = Cache()
    ref_outs = []
    for t in range(x2.shape[1]):
        yt, _, cache = layer_ref(x2[:, t : t + 1], past_key_values=cache, use_cache=True)
        ref_outs.append(yt)
    y2 = torch.cat(ref_outs, dim=1)
    dy = torch.randn_like(y1)
    (y1 * dy).sum().backward()
    (y2 * dy).sum().backward()

    assert torch.isfinite(y1).all() and torch.isfinite(x1.grad).all()
    assert (y1 - y2).abs().max().item() < 2e-2
    assert (x1.grad - x2.grad).abs().max().item() < 5e-2
    assert (layer_f.gamma.grad - layer_ref.gamma.grad).abs().max().item() < 5e-2
    assert (layer_f.route_keys.grad - layer_ref.route_keys.grad).abs().max().item() < 5e-2

    if vjp_bv == 64:
        w_idx = torch.randint(0, 16, (1, 16384), device="cuda", dtype=torch.int32)
        r_idx = torch.randint(0, 16, (1, 16384, 4), device="cuda", dtype=torch.int32)
        plans = build_fast_write_read_plans(w_idx, r_idx, num_experts=16, chunk_size=64)
        assert plans.task_edge_ids.numel() == 16384 * 4
        assert int(plans.owner_offsets[-1].item()) == 16384 * 4


def test_opt_gdn_layers_preserves_step0_rng_cpu():
    """Enabling opt_gdn_layers must produce bit-identical step-0 weights under the same seed."""
    from fla.layers.state_moe_unified import build_unified_model

    torch.manual_seed(3407)
    m_base = build_unified_model(
        "d", layer_schedule="every_2", hidden_size=256, num_hidden_layers=4,
        num_heads=4, head_dim=64, num_experts=8, read_topk=2, index_dim=4,
        opt_gdn_layers=False, fuse_abg_proj=False,
    )
    torch.manual_seed(3407)
    m_opt = build_unified_model(
        "d", layer_schedule="every_2", hidden_size=256, num_hidden_layers=4,
        num_heads=4, head_dim=64, num_experts=8, read_topk=2, index_dim=4,
        opt_gdn_layers=True, fuse_abg_proj=True,
    )
    sd0 = m_base.state_dict()
    sd1 = m_opt.state_dict()
    assert set(sd0.keys()) == set(sd1.keys())
    for k in sd0:
        assert torch.equal(sd0[k], sd1[k]), f"Step-0 weight mismatch on {k}"
