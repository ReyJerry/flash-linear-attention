# Copyright (c) 2026, State MoE Round 3 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Comprehensive H20 Verification Gate for Round 3 State MoE (KDA-EW, GDN2, DSStateMoELayer, Interventions)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fla.layers.ds_state_moe import DSStateMoELayer
from fla.layers.state_moe_unified import build_unified_model, collect_route_diagnostics, step_router_bias
from fla.models.cache_utils import Cache
from fla.ops.state_moe.exact_gk_tc import fast_exact_gk_state_moe, naive_exact_gk_state_moe_ref
from fla.ops.state_moe.exact_tc import fast_exact_projected_state_routing


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton State MoE tests")


def _make_gk_inputs(
    *,
    mode: str,
    B: int = 2,
    T: int = 137,
    H: int = 4,
    E: int = 8,
    K: int = 64,
    V: int = 64,
    R: int = 4,
    dtype: torch.dtype = torch.float32,
    with_init: bool = False,
    seed: int = 42,
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = F.normalize(torch.randn(B, T, H, K, device="cuda", generator=g, dtype=torch.float32), dim=-1).to(dtype).requires_grad_(True)
    k = F.normalize(torch.randn(B, T, H, K, device="cuda", generator=g, dtype=torch.float32), dim=-1).to(dtype).requires_grad_(True)
    v = (0.5 * torch.randn(B, T, H, V, device="cuda", generator=g, dtype=torch.float32)).to(dtype).requires_grad_(True)
    log_decay = (-0.05 - 0.35 * torch.rand(B, T, H, K, device="cuda", generator=g, dtype=torch.float32)).requires_grad_(True)
    if mode == "kda_ew":
        b_erase = (0.1 + 1.4 * torch.rand(B, T, H, device="cuda", generator=g, dtype=torch.float32)).requires_grad_(True)
        w_write = (0.1 + 0.8 * torch.rand(B, T, H, device="cuda", generator=g, dtype=torch.float32)).requires_grad_(True)
    else:
        b_erase = (0.1 + 1.4 * torch.rand(B, T, H, K, device="cuda", generator=g, dtype=torch.float32)).to(dtype).requires_grad_(True)
        w_write = (0.1 + 0.8 * torch.rand(B, T, H, V, device="cuda", generator=g, dtype=torch.float32)).to(dtype).requires_grad_(True)
    address = F.normalize(torch.randn(E, K, device="cuda", generator=g, dtype=torch.float32), dim=-1).requires_grad_(True)
    index_proj = (0.3 * torch.randn(K, R, device="cuda", generator=g, dtype=torch.float32)).requires_grad_(True)
    gamma = (0.8 + 0.4 * torch.rand(H, device="cuda", generator=g, dtype=torch.float32)).requires_grad_(True)
    h0 = (
        (0.2 * torch.randn(B, H, E, K, V, device="cuda", generator=g, dtype=torch.float32)).requires_grad_(True)
        if with_init
        else None
    )
    write_idx = torch.randint(0, E, (B, T), device="cuda", generator=g, dtype=torch.int32)
    return q, k, v, log_decay, b_erase, w_write, address, index_proj, gamma, h0, write_idx


@pytest.mark.parametrize("mode", ["kda_ew", "gdn2"])
@pytest.mark.parametrize("with_init", [False, True])
@pytest.mark.parametrize("ak_mode", ["none", "entmax15", "softmax_scaled"])
def test_exact_gk_fwd_bwd_parity_fp32_vs_fp64_ref(mode: str, with_init: bool, ak_mode: str):
    """Verify exact forward AND all 10 input gradients against independent FP64 recurrence."""
    q, k, v, g, b, w, addr, ip, gam, h0, widx = _make_gk_inputs(
        mode=mode, B=2, T=137, H=4, E=8, K=64, V=64, R=4, dtype=torch.float32, with_init=with_init, seed=42
    )
    tau = 1.84 if ak_mode == "softmax_scaled" else 0.75
    # First obtain exact routing from ref (fixed read_idx avoids discrete argmax flips across fp32/fp64)
    with torch.no_grad():
        _, _, ref_meta0 = naive_exact_gk_state_moe_ref(
            q, k, v, g, b, w, addr, ip, gam,
            mode=mode, read_topk=4, index_dim=4, routing_chunk_size=64,
            initial_state=h0, write_idx=widx, rms_norm_dynamic=True,
            adaptive_k_mode=ak_mode, adaptive_k_tau=tau,
        )
    forced_ridx = ref_meta0["read_idx"].to(torch.int32)

    out_ref, st_ref, meta_ref = naive_exact_gk_state_moe_ref(
        q, k, v, g, b, w, addr, ip, gam,
        mode=mode, read_topk=4, index_dim=4, routing_chunk_size=64,
        initial_state=h0, write_idx=widx, forced_read_idx=forced_ridx,
        rms_norm_dynamic=True, adaptive_k_mode=ak_mode, adaptive_k_tau=tau,
    )
    rng_w = torch.Generator(device="cuda").manual_seed(99)
    do = torch.randn_like(out_ref, dtype=torch.float32)
    dst = torch.randn_like(st_ref, dtype=torch.float32)
    loss_ref = (out_ref * do.double()).sum() + 0.1 * (st_ref * dst.double()).sum()
    inputs = [q, k, v, g, b, w, addr, ip, gam] + ([h0] if with_init else [])
    grads_ref = torch.autograd.grad(loss_ref, inputs, retain_graph=False)

    out_tri, st_tri, meta_tri = fast_exact_gk_state_moe(
        q, k, v, g, b, w, addr, ip, gam,
        mode=mode, read_topk=4, index_dim=4, routing_chunk_size=64, write_chunk_size=64,
        normalize_qk=False, normalize_address=False,
        initial_state=h0, output_final_state=True,
        write_idx=widx, forced_read_idx=forced_ridx,
        rms_norm_dynamic=True, return_metadata=True,
        adaptive_k_mode=ak_mode, adaptive_k_tau=tau,
    )
    loss_tri = (out_tri.float() * do).sum() + 0.1 * (st_tri.float() * dst).sum()
    grads_tri = torch.autograd.grad(loss_tri, inputs, retain_graph=False)

    assert (out_tri.float() - out_ref.float()).abs().max().item() < 2e-3
    assert (st_tri.float() - st_ref.float()).abs().max().item() < 2e-3
    assert (meta_tri["read_weight"].float() - meta_ref["read_weight"].float()).abs().max().item() < 5e-4

    names = ["dq", "dk", "dv", "dg", "db", "dw", "daddr", "dip", "dgam"] + (["dh0"] if with_init else [])
    for name, gt, gr in zip(names, grads_tri, grads_ref):
        diff = (gt.float() - gr.float()).abs().max().item()
        rel = diff / (gr.float().abs().max().item() + 1e-6)
        assert diff < 5e-3 or rel < 5e-3, f"{mode} init={with_init} ak={ak_mode} {name}: max_diff={diff:.4e} rel={rel:.4e}"


@pytest.mark.parametrize("mode", ["kda_ew", "gdn2"])
@pytest.mark.parametrize("K", [64, 128])
def test_exact_gk_bf16_and_boundary_only_index(mode: str, K: int):
    """Verify BF16 training fwd+bwd (K=64 and K=128) and strict boundary_only_index=True parity."""
    q, k, v, g, b, w, addr, ip, gam, _, widx = _make_gk_inputs(
        mode=mode, B=2, T=137, H=4, E=16, K=K, V=128, R=4, dtype=torch.bfloat16, with_init=False, seed=42
    )
    out, st, meta = fast_exact_gk_state_moe(
        q, k, v, g, b, w, addr, ip, gam,
        mode=mode, read_topk=6, index_dim=4, routing_chunk_size=64, write_chunk_size=64,
        normalize_qk=False, normalize_address=False, output_final_state=True,
        write_idx=widx, rms_norm_dynamic=True, return_metadata=True,
        adaptive_k_mode="entmax15", adaptive_k_tau=0.75,
    )
    (out.float().sum() + 0.01 * st.float().sum()).backward()
    for t in (q, k, v, g, b, w, addr, ip, gam):
        assert t.grad is not None and torch.isfinite(t.grad).all()

    # Strict boundary_only_index=True parity vs FP64 ref
    q32, k32, v32, g32, b32, w32, a32, ip32, gm32, _, widx32 = _make_gk_inputs(
        mode=mode, B=1, T=137, H=2, E=8, K=64, V=64, R=4, dtype=torch.float32, with_init=False, seed=123
    )
    out_r, st_r, _ = naive_exact_gk_state_moe_ref(
        q32, k32, v32, g32, b32, w32, a32, ip32, gm32,
        mode=mode, read_topk=4, index_dim=4, routing_chunk_size=64,
        write_idx=widx32, rms_norm_dynamic=True, adaptive_k_mode="entmax15", boundary_only_index=True,
    )
    out_t, st_t, _ = fast_exact_gk_state_moe(
        q32, k32, v32, g32, b32, w32, a32, ip32, gm32,
        mode=mode, read_topk=4, index_dim=4, routing_chunk_size=64, write_chunk_size=64,
        normalize_qk=False, normalize_address=False, output_final_state=True,
        write_idx=widx32, rms_norm_dynamic=True, return_metadata=True,
        adaptive_k_mode="entmax15", boundary_only_index=True,
    )
    assert (out_t.float() - out_r.float()).abs().max().item() < 2e-3
    assert (st_t.float() - st_r.float()).abs().max().item() < 2e-3
    out_t.sum().backward()
    assert q32.grad is not None and torch.isfinite(q32.grad).all()


@pytest.mark.parametrize("mode", ["kda_ew", "gdn2"])
def test_exact_gk_strict_causality(mode: str):
    """Perturbing token t=97 must leave outputs 0..96 bitwise identical."""
    q, k, v, g, b, w, addr, ip, gam, _, widx = _make_gk_inputs(
        mode=mode, B=1, T=140, H=4, E=8, K=64, V=64, R=4, dtype=torch.bfloat16, seed=7
    )
    with torch.no_grad():
        out1, _ = fast_exact_gk_state_moe(
            q, k, v, g, b, w, addr, ip, gam,
            mode=mode, read_topk=4, normalize_qk=False, normalize_address=False,
            write_idx=widx, adaptive_k_mode="entmax15",
        )
        q2, k2, v2, g2 = q.clone(), k.clone(), v.clone(), g.clone()
        q2[:, 97:] = -q2[:, 97:]
        k2[:, 97:] = -k2[:, 97:]
        v2[:, 97:] = -v2[:, 97:]
        g2[:, 97:] = g2[:, 97:] - 1.0
        out2, _ = fast_exact_gk_state_moe(
            q2, k2, v2, g2, b, w, addr, ip, gam,
            mode=mode, read_topk=4, normalize_qk=False, normalize_address=False,
            write_idx=widx, adaptive_k_mode="entmax15",
        )
    assert torch.equal(out1[:, :97], out2[:, :97]), f"Causality violation in {mode}!"


@pytest.mark.parametrize(
    "sh_be,rt_be,hs",
    [
        ("gdn", "gdn_ew", 4),
        ("kda", "kda_ew", 4),
        ("gdn2", "gdn2", 4),
        ("gdn", "kda_ew", 4),
        ("kda", "gdn_ew", 4),
        ("gdn", "gdn2", 4),
        ("gdn2", "gdn_ew", 4),
        ("kda", "kda_ew", 0),
        ("kda", "kda_ew", 8),
        ("gdn2", "gdn2", 0),
        ("gdn2", "gdn2", 8),
    ],
)
def test_ds_state_moe_layer_train_decode_and_interventions(sh_be: str, rt_be: str, hs: int):
    """End-to-end training fwd+bwd, prefill-vs-decode parity, and causal interventions for DSStateMoELayer."""
    torch.manual_seed(42)
    layer = DSStateMoELayer(
        shared_backend=sh_be,
        routed_backend=rt_be,
        hidden_size=256,
        head_dim=32,
        num_heads=8,
        expand_v=2.0,
        num_shared_heads=hs,
        num_experts=8,
        read_topk=4,
        index_dim=4,
        chunk_size=64,
        refresh_interval=64,
        adaptive_k_mode="entmax15",
        adaptive_k_tau=0.75,
        allow_neg_eigval=True,
        layer_idx=0,
    ).cuda()

    # 1. BF16 training fwd+bwd
    x = torch.randn(2, 130, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y, _, _ = layer(x)
    y.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for n, p in layer.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad for {sh_be}/{rt_be}/hs={hs}: {n}"

    # 2. Prefill vs step-by-step O(1) Triton decode parity (FP32)
    layer.eval()
    x_eval = torch.randn(1, 96, 256, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        c_full = Cache()
        y_full, _, _ = layer(x_eval, past_key_values=c_full, use_cache=True)

        c_dec = Cache()
        y_pre, _, _ = layer(x_eval[:, :80], past_key_values=c_dec, use_cache=True)
        ys = [y_pre]
        for t in range(80, 96):
            yt, _, _ = layer(x_eval[:, t : t + 1], past_key_values=c_dec, use_cache=True)
            ys.append(yt)
        y_dec = torch.cat(ys, dim=1)
        max_diff = (y_full - y_dec).abs().max().item()
        assert max_diff < 5e-3, f"Decode parity drift for {sh_be}/{rt_be}/hs={hs}: max_diff={max_diff:.4e}"

    # 3. Single-mechanism causal interventions (when routed heads exist)
    if hs < 8:
        with torch.no_grad():
            for hook_name, setter in (
                ("gamma_zero", lambda m: setattr(m, "_dynamic_intervention", "gamma_zero")),
                ("exact_to_boundary", lambda m: setattr(m, "_exact_to_boundary_interval", 64)),
                ("dyn_score_shuffle", lambda m: setattr(m, "_dynamic_intervention", "dyn_score_shuffle")),
                ("state_content_shuffle", lambda m: setattr(m, "_dynamic_intervention", "state_content_shuffle")),
            ):
                layer._dynamic_intervention = None
                layer._exact_to_boundary_interval = None
                setter(layer)
                yi, _, _ = layer(x_eval)
                assert torch.isfinite(yi).all(), f"Non-finite output under {hook_name}"
            layer._dynamic_intervention = None
            layer._exact_to_boundary_interval = None


def test_build_unified_model_ds_families_and_head_map():
    """Verify build_unified_model for ds_gdn, ds_kda, ds_gdn2 + shared_heads_map + router bias + diagnostics."""
    for cand in ("ds_gdn", "ds_kda", "ds_gdn2"):
        model = build_unified_model(
            cand,
            hidden_size=256,
            num_hidden_layers=4,
            num_heads=8,
            head_dim=32,
            expand_v=2.0,
            num_experts=8,
            read_topk=4,
            num_shared_heads=4,
            shared_heads_map="0-1:6,2-3:2",
            adaptive_k_mode="entmax15",
            allow_neg_eigval=True,
            hybrid_swa=True,
        ).cuda()
        inp = torch.randint(0, 1000, (1, 128), device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, labels=inp)
        out.loss.backward()
        step_router_bias(model, distributed=False)
        diag = collect_route_diagnostics(model, [inp])
        assert diag["enabled"] and diag["num_layers"] == 2
        # Verify per-layer head map applied to linear layers 0 and 2 (layers 1 and 3 are SWA)
        assert model.model.layers[0].attn.num_shared_heads == 6
        assert model.model.layers[2].attn.num_shared_heads == 2
