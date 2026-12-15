# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Fused Triton kernels for GDN-aligned decay, beta, selection-only router bias, and Top-K gates.

Replaces ~60 eager PyTorch fwd+bwd launches per layer with 1 forward + 1 backward
Triton kernel while preserving exact FP32 gate/decay math and zero bias leak into
``write_gate`` or ``read_weight``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_router_decay_beta_fwd_kernel(
    raw_logits_ptr,
    a_raw_ptr,
    b_raw_ptr,
    A_log_ptr,
    dt_bias_ptr,
    router_bias_ptr,
    pending_counts_ptr,
    out_write_idx_ptr,
    out_write_gate_ptr,
    out_log_decay_ptr,
    out_beta_eff_ptr,
    total_tokens,
    E: tl.constexpr,
    H: tl.constexpr,
    BE: tl.constexpr,
    BH: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GATE_MODE: tl.constexpr,        # 0=softmax_top1, 1=selected_sigmoid, 2=softmax_calibrated
    GATE_SCALE: tl.constexpr,
    USE_BIAS: tl.constexpr,
    RECORD_COUNTS: tl.constexpr,
    COMPUTE_DECAY: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    n_off = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_n = n_off < total_tokens
    e_off = tl.arange(0, BE)
    valid_e = e_off < E
    h_off = tl.arange(0, BH)
    valid_h = h_off < H

    # 1. Load unbiased raw_logits [BLOCK_N, BE]
    l_addr = n_off[:, None] * E + e_off[None, :]
    l_mask = valid_n[:, None] & valid_e[None, :]
    raw_l = tl.load(raw_logits_ptr + l_addr, mask=l_mask, other=0.0).to(tl.float32)

    # 2. Scale-invariant selection-only argmax (bias NEVER enters write_gate)
    if USE_BIAS:
        mean_l = tl.sum(tl.where(valid_e[None, :], raw_l, 0.0), axis=1) / E
        diff_l = tl.where(valid_e[None, :], raw_l - mean_l[:, None], 0.0)
        var_l = tl.sum(diff_l * diff_l, axis=1) / E
        inv_std = 1.0 / tl.maximum(tl.sqrt(var_l), 1e-4)
        bias_e = tl.load(router_bias_ptr + e_off, mask=valid_e, other=0.0).to(tl.float32)
        sel_l = diff_l * inv_std[:, None] + bias_e[None, :]
    else:
        sel_l = raw_l
    sel_masked = tl.where(valid_e[None, :], sel_l, -1e30)
    write_idx = tl.argmax(sel_masked, axis=1).to(tl.int32)
    tl.store(out_write_idx_ptr + n_off, write_idx, mask=valid_n)

    if RECORD_COUNTS:
        is_w = (e_off[None, :] == write_idx[:, None]) & valid_n[:, None] & valid_e[None, :]
        blk_cnt = tl.sum(is_w.to(tl.float32), axis=0)
        tl.atomic_add(pending_counts_ptr + e_off, blk_cnt, mask=valid_e)

    # 3. Unbiased write_gate
    is_sel = (e_off[None, :] == write_idx[:, None]) & valid_e[None, :]
    if GATE_MODE == 1:
        sel_raw = tl.sum(tl.where(is_sel, raw_l, 0.0), axis=1)
        write_gate = GATE_SCALE * tl.sigmoid(sel_raw)
    elif GATE_MODE == 3:
        raw_masked = tl.where(valid_e[None, :], raw_l, -1e30)
        max_l = tl.max(raw_masked, axis=1)
        exp_l = tl.where(valid_e[None, :], tl.exp(raw_l - max_l[:, None]), 0.0)
        sum_exp = tl.sum(exp_l, axis=1)
        p_sel = tl.sum(tl.where(is_sel, exp_l, 0.0), axis=1) / sum_exp
        sp = p_sel * E
        write_gate = GATE_SCALE * (1.0 + sp / (1.0 + sp))
    else:
        raw_masked = tl.where(valid_e[None, :], raw_l, -1e30)
        max_l = tl.max(raw_masked, axis=1)
        exp_l = tl.where(valid_e[None, :], tl.exp(raw_l - max_l[:, None]), 0.0)
        sum_exp = tl.sum(exp_l, axis=1)
        p_sel = tl.sum(tl.where(is_sel, exp_l, 0.0), axis=1) / sum_exp
        sp = p_sel * E
        eff_scale = (2.0 * GATE_SCALE) if GATE_MODE == 2 else GATE_SCALE
        write_gate = eff_scale * (sp / (1.0 + sp))
    tl.store(out_write_gate_ptr + n_off, write_gate, mask=valid_n)

    # 4. GDN-native log_decay & beta_eff
    h_addr = n_off[:, None] * H + h_off[None, :]
    h_mask = valid_n[:, None] & valid_h[None, :]
    if COMPUTE_DECAY:
        a_raw = tl.load(a_raw_ptr + h_addr, mask=h_mask, other=0.0).to(tl.float32)
        A_log = tl.load(A_log_ptr + h_off, mask=valid_h, other=0.0).to(tl.float32)
        dt_b = tl.load(dt_bias_ptr + h_off, mask=valid_h, other=0.0).to(tl.float32)
        x_a = a_raw + dt_b[None, :]
        sp_a = tl.where(x_a > 20.0, x_a, tl.log(1.0 + tl.exp(x_a)))
        log_decay = -tl.exp(A_log)[None, :] * sp_a
        tl.store(out_log_decay_ptr + h_addr, log_decay, mask=h_mask)

    b_raw = tl.load(b_raw_ptr + h_addr, mask=h_mask, other=0.0).to(tl.float32)
    beta_eff = tl.sigmoid(b_raw) * write_gate[:, None]
    tl.store(out_beta_eff_ptr + h_addr, beta_eff, mask=h_mask)


@triton.jit
def _fused_router_decay_beta_bwd_kernel(
    d_log_decay_ptr,
    d_beta_eff_ptr,
    d_write_gate_ext_ptr,
    raw_logits_ptr,
    a_raw_ptr,
    b_raw_ptr,
    A_log_ptr,
    dt_bias_ptr,
    write_idx_ptr,
    write_gate_ptr,
    d_raw_logits_ptr,
    d_a_raw_ptr,
    d_b_raw_ptr,
    d_A_log_ptr,
    d_dt_bias_ptr,
    total_tokens,
    E: tl.constexpr,
    H: tl.constexpr,
    BE: tl.constexpr,
    BH: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GATE_MODE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    COMPUTE_DECAY: tl.constexpr,
    HAS_EXT_WG: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    n_off = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_n = n_off < total_tokens
    e_off = tl.arange(0, BE)
    valid_e = e_off < E
    h_off = tl.arange(0, BH)
    valid_h = h_off < H
    h_addr = n_off[:, None] * H + h_off[None, :]
    h_mask = valid_n[:, None] & valid_h[None, :]

    # 1. Decay backward
    if COMPUTE_DECAY:
        dg = tl.load(d_log_decay_ptr + h_addr, mask=h_mask, other=0.0).to(tl.float32)
        a_raw = tl.load(a_raw_ptr + h_addr, mask=h_mask, other=0.0).to(tl.float32)
        A_log = tl.load(A_log_ptr + h_off, mask=valid_h, other=0.0).to(tl.float32)
        dt_b = tl.load(dt_bias_ptr + h_off, mask=valid_h, other=0.0).to(tl.float32)
        x_a = a_raw + dt_b[None, :]
        sp_a = tl.where(x_a > 20.0, x_a, tl.log(1.0 + tl.exp(x_a)))
        eA = tl.exp(A_log)[None, :]
        sig_a = tl.sigmoid(x_a)
        da = dg * (-eA * sig_a)
        dA_tok = dg * (-eA * sp_a)
        tl.store(d_a_raw_ptr + h_addr, da.to(d_a_raw_ptr.dtype.element_ty), mask=h_mask)
        tl.atomic_add(d_dt_bias_ptr + h_off, tl.sum(tl.where(h_mask, da, 0.0), axis=0), mask=valid_h)
        tl.atomic_add(d_A_log_ptr + h_off, tl.sum(tl.where(h_mask, dA_tok, 0.0), axis=0), mask=valid_h)

    # 2. Beta backward -> d_b_raw & d_write_gate
    db_eff = tl.load(d_beta_eff_ptr + h_addr, mask=h_mask, other=0.0).to(tl.float32)
    b_raw = tl.load(b_raw_ptr + h_addr, mask=h_mask, other=0.0).to(tl.float32)
    bp = tl.sigmoid(b_raw)
    wg = tl.load(write_gate_ptr + n_off, mask=valid_n, other=0.0).to(tl.float32)
    db_raw = db_eff * wg[:, None] * bp * (1.0 - bp)
    tl.store(d_b_raw_ptr + h_addr, db_raw.to(d_b_raw_ptr.dtype.element_ty), mask=h_mask)

    d_wg = tl.sum(tl.where(h_mask, db_eff * bp, 0.0), axis=1)
    if HAS_EXT_WG:
        d_wg += tl.load(d_write_gate_ext_ptr + n_off, mask=valid_n, other=0.0).to(tl.float32)

    # 3. Unbiased write_gate backward -> d_raw_logits
    l_addr = n_off[:, None] * E + e_off[None, :]
    l_mask = valid_n[:, None] & valid_e[None, :]
    raw_l = tl.load(raw_logits_ptr + l_addr, mask=l_mask, other=0.0).to(tl.float32)
    w_idx = tl.load(write_idx_ptr + n_off, mask=valid_n, other=0).to(tl.int32)
    is_sel = (e_off[None, :] == w_idx[:, None]) & valid_e[None, :]
    if GATE_MODE == 1:
        sel_raw = tl.sum(tl.where(is_sel, raw_l, 0.0), axis=1)
        s_val = tl.sigmoid(sel_raw)
        d_sel = d_wg * GATE_SCALE * s_val * (1.0 - s_val)
        d_raw_l = tl.where(is_sel, d_sel[:, None], 0.0)
    else:
        raw_masked = tl.where(valid_e[None, :], raw_l, -1e30)
        max_l = tl.max(raw_masked, axis=1)
        exp_l = tl.where(valid_e[None, :], tl.exp(raw_l - max_l[:, None]), 0.0)
        p = exp_l / tl.sum(exp_l, axis=1)[:, None]
        p_sel = tl.sum(tl.where(is_sel, p, 0.0), axis=1)
        sp = p_sel * E
        eff_scale = (2.0 * GATE_SCALE) if GATE_MODE == 2 else GATE_SCALE
        d_p_sel = d_wg * eff_scale * (E / ((1.0 + sp) * (1.0 + sp)))
        d_raw_l = (d_p_sel * p_sel)[:, None] * (is_sel.to(tl.float32) - p)
    tl.store(d_raw_logits_ptr + l_addr, d_raw_l.to(d_raw_logits_ptr.dtype.element_ty), mask=l_mask)


@triton.jit
def _fused_top2_read_fwd_kernel(
    raw_logits_ptr,
    write_idx_ptr,
    router_bias_ptr,
    out_read_idx_ptr,
    out_read_weight_ptr,
    total_tokens,
    E: tl.constexpr,
    BE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_BIAS: tl.constexpr,
    INCLUDE_WRITE: tl.constexpr,
):
    """Fused Top-2 read expert selection + unbiased softmax read_weight."""
    pid = tl.program_id(0).to(tl.int64)
    n_off = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_n = n_off < total_tokens
    e_off = tl.arange(0, BE)
    valid_e = e_off < E

    l_addr = n_off[:, None] * E + e_off[None, :]
    l_mask = valid_n[:, None] & valid_e[None, :]
    raw_l = tl.load(raw_logits_ptr + l_addr, mask=l_mask, other=0.0).to(tl.float32)

    if USE_BIAS:
        mean_l = tl.sum(tl.where(valid_e[None, :], raw_l, 0.0), axis=1) / E
        diff_l = tl.where(valid_e[None, :], raw_l - mean_l[:, None], 0.0)
        var_l = tl.sum(diff_l * diff_l, axis=1) / E
        inv_std = 1.0 / tl.maximum(tl.sqrt(var_l), 1e-4)
        bias_e = tl.load(router_bias_ptr + e_off, mask=valid_e, other=0.0).to(tl.float32)
        sel_l = diff_l * inv_std[:, None] + bias_e[None, :]
    else:
        sel_l = raw_l

    # Deterministic Top-2 via two argmax passes (E <= 32, tiny in registers!)
    sel_m1 = tl.where(valid_e[None, :], sel_l, -1e30)
    r0 = tl.argmax(sel_m1, axis=1).to(tl.int32)
    sel_m2 = tl.where(valid_e[None, :] & (e_off[None, :] != r0[:, None]), sel_l, -1e30)
    r1 = tl.argmax(sel_m2, axis=1).to(tl.int32)

    if INCLUDE_WRITE:
        w = tl.load(write_idx_ptr + n_off, mask=valid_n, other=0).to(tl.int32)
        has_w = (r0 == w) | (r1 == w)
        r1 = tl.where(has_w, r1, w)

    v0 = tl.sum(tl.where((e_off[None, :] == r0[:, None]) & valid_e[None, :], raw_l, 0.0), axis=1)
    v1 = tl.sum(tl.where((e_off[None, :] == r1[:, None]) & valid_e[None, :], raw_l, 0.0), axis=1)
    # Softmax([v0, v1]) = [sigmoid(v0 - v1), sigmoid(v1 - v0)]
    w0 = tl.sigmoid(v0 - v1)
    w1 = 1.0 - w0

    tl.store(out_read_idx_ptr + n_off * 2, r0, mask=valid_n)
    tl.store(out_read_idx_ptr + n_off * 2 + 1, r1, mask=valid_n)
    tl.store(out_read_weight_ptr + n_off * 2, w0, mask=valid_n)
    tl.store(out_read_weight_ptr + n_off * 2 + 1, w1, mask=valid_n)


@triton.jit
def _fused_top2_read_bwd_kernel(
    d_read_weight_ptr,
    read_idx_ptr,
    read_weight_ptr,
    d_raw_logits_ptr,
    total_tokens,
    E: tl.constexpr,
    BE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    n_off = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_n = n_off < total_tokens
    e_off = tl.arange(0, BE)
    valid_e = e_off < E

    r0 = tl.load(read_idx_ptr + n_off * 2, mask=valid_n, other=0).to(tl.int32)
    r1 = tl.load(read_idx_ptr + n_off * 2 + 1, mask=valid_n, other=0).to(tl.int32)
    w0 = tl.load(read_weight_ptr + n_off * 2, mask=valid_n, other=0.0).to(tl.float32)
    w1 = tl.load(read_weight_ptr + n_off * 2 + 1, mask=valid_n, other=0.0).to(tl.float32)
    dw0 = tl.load(d_read_weight_ptr + n_off * 2, mask=valid_n, other=0.0).to(tl.float32)
    dw1 = tl.load(d_read_weight_ptr + n_off * 2 + 1, mask=valid_n, other=0.0).to(tl.float32)
    dot = w0 * dw0 + w1 * dw1
    dl0 = w0 * (dw0 - dot)
    dl1 = w1 * (dw1 - dot)

    d_l = tl.where(e_off[None, :] == r0[:, None], dl0[:, None], 0.0)
    d_l = d_l + tl.where(e_off[None, :] == r1[:, None], dl1[:, None], 0.0)
    l_addr = n_off[:, None] * E + e_off[None, :]
    l_mask = valid_n[:, None] & valid_e[None, :]
    tl.store(d_raw_logits_ptr + l_addr, d_l.to(d_raw_logits_ptr.dtype.element_ty), mask=l_mask)


@triton.jit
def _fused_qk_l2norm_mean_fwd_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    q_mean_ptr,
    k_mean_ptr,
    stride_qt,
    stride_kt,
    eps,
    H: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    COMPUTE_MEAN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h_off = tl.arange(0, BH)
    k_off = tl.arange(0, BK)
    valid_h = h_off < H
    valid_k = k_off < K
    hk_mask = valid_h[:, None] & valid_k[None, :]
    base_hk = pid * H * K + h_off[:, None] * K + k_off[None, :]

    q_val = tl.load(q_ptr + pid * stride_qt + h_off[:, None] * K + k_off[None, :], mask=hk_mask, other=0.0).to(tl.float32)
    q_rstd = tl.rsqrt(tl.sum(q_val * q_val, axis=1) + eps)
    q_n = (q_val * q_rstd[:, None]).to(q_out_ptr.dtype.element_ty)
    tl.store(q_out_ptr + base_hk, q_n, mask=hk_mask)
    tl.store(q_rstd_ptr + pid * H + h_off, q_rstd, mask=valid_h)

    k_val = tl.load(k_ptr + pid * stride_kt + h_off[:, None] * K + k_off[None, :], mask=hk_mask, other=0.0).to(tl.float32)
    k_rstd = tl.rsqrt(tl.sum(k_val * k_val, axis=1) + eps)
    k_n = (k_val * k_rstd[:, None]).to(k_out_ptr.dtype.element_ty)
    tl.store(k_out_ptr + base_hk, k_n, mask=hk_mask)
    tl.store(k_rstd_ptr + pid * H + h_off, k_rstd, mask=valid_h)

    if COMPUTE_MEAN:
        q_m = tl.sum(tl.where(hk_mask, q_n.to(tl.float32), 0.0), axis=0) / H
        k_m = tl.sum(tl.where(hk_mask, k_n.to(tl.float32), 0.0), axis=0) / H
        tl.store(q_mean_ptr + pid * K + k_off, q_m, mask=valid_k)
        tl.store(k_mean_ptr + pid * K + k_off, k_m, mask=valid_k)


@triton.jit
def _fused_qk_l2norm_mean_bwd_kernel(
    dq_n_ptr,
    dk_n_ptr,
    dq_mean_ptr,
    dk_mean_ptr,
    q_n_ptr,
    q_rstd_ptr,
    k_n_ptr,
    k_rstd_ptr,
    dx_q_ptr,
    dx_k_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    HAS_DQ_N: tl.constexpr,
    HAS_DK_N: tl.constexpr,
    HAS_DQ_MEAN: tl.constexpr,
    HAS_DK_MEAN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h_off = tl.arange(0, BH)
    k_off = tl.arange(0, BK)
    valid_h = h_off < H
    valid_k = k_off < K
    hk_mask = valid_h[:, None] & valid_k[None, :]
    base_hk = pid * H * K + h_off[:, None] * K + k_off[None, :]

    if HAS_DQ_N:
        dq = tl.load(dq_n_ptr + base_hk, mask=hk_mask, other=0.0).to(tl.float32)
    else:
        dq = tl.zeros((BH, BK), dtype=tl.float32)
    if HAS_DQ_MEAN:
        dq_m = tl.load(dq_mean_ptr + pid * K + k_off, mask=valid_k, other=0.0).to(tl.float32) / H
        dq = dq + dq_m[None, :]
    q_n = tl.load(q_n_ptr + base_hk, mask=hk_mask, other=0.0).to(tl.float32)
    q_rstd = tl.load(q_rstd_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
    dx_q = (dq - tl.sum(tl.where(hk_mask, dq * q_n, 0.0), axis=1)[:, None] * q_n) * q_rstd[:, None]
    tl.store(dx_q_ptr + base_hk, dx_q.to(dx_q_ptr.dtype.element_ty), mask=hk_mask)

    if HAS_DK_N:
        dk = tl.load(dk_n_ptr + base_hk, mask=hk_mask, other=0.0).to(tl.float32)
    else:
        dk = tl.zeros((BH, BK), dtype=tl.float32)
    if HAS_DK_MEAN:
        dk_m = tl.load(dk_mean_ptr + pid * K + k_off, mask=valid_k, other=0.0).to(tl.float32) / H
        dk = dk + dk_m[None, :]
    k_n = tl.load(k_n_ptr + base_hk, mask=hk_mask, other=0.0).to(tl.float32)
    k_rstd = tl.load(k_rstd_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
    dx_k = (dk - tl.sum(tl.where(hk_mask, dk * k_n, 0.0), axis=1)[:, None] * k_n) * k_rstd[:, None]
    tl.store(dx_k_ptr + base_hk, dx_k.to(dx_k_ptr.dtype.element_ty), mask=hk_mask)


@triton.jit
def _fused_row_l2norm_fwd_kernel(
    x_ptr,
    y_ptr,
    rstd_ptr,
    eps,
    E: tl.constexpr,
    K: tl.constexpr,
    BE: tl.constexpr,
    BK: tl.constexpr,
):
    e_off = tl.arange(0, BE)
    k_off = tl.arange(0, BK)
    mask = (e_off[:, None] < E) & (k_off[None, :] < K)
    addr = e_off[:, None] * K + k_off[None, :]
    x = tl.load(x_ptr + addr, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.maximum(tl.sqrt(tl.sum(x * x, axis=1)), eps)
    y = x * rstd[:, None]
    tl.store(y_ptr + addr, y, mask=mask)
    tl.store(rstd_ptr + e_off, rstd, mask=e_off < E)


@triton.jit
def _fused_row_l2norm_bwd_kernel(
    dy_ptr,
    y_ptr,
    rstd_ptr,
    dx_ptr,
    E: tl.constexpr,
    K: tl.constexpr,
    BE: tl.constexpr,
    BK: tl.constexpr,
):
    e_off = tl.arange(0, BE)
    k_off = tl.arange(0, BK)
    mask = (e_off[:, None] < E) & (k_off[None, :] < K)
    addr = e_off[:, None] * K + k_off[None, :]
    dy = tl.load(dy_ptr + addr, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + addr, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + e_off, mask=e_off < E, other=0.0).to(tl.float32)
    dx = (dy - tl.sum(tl.where(mask, dy * y, 0.0), axis=1)[:, None] * y) * rstd[:, None]
    tl.store(dx_ptr + addr, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _mega_static_route_prep_fwd_kernel(
    q_ptr,
    k_ptr,
    c_w_ptr,
    c_r_ptr,
    a_raw_ptr,
    b_raw_ptr,
    A_log_ptr,
    dt_bias_ptr,
    expert_dt_ptr,
    router_bias_ptr,
    pending_counts_ptr,
    q_out_ptr,
    k_out_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    q_mean_ptr,
    k_mean_ptr,
    w_logits_ptr,
    out_write_idx_ptr,
    out_write_gate_ptr,
    out_log_decay_ptr,
    out_beta_eff_ptr,
    out_read_idx_ptr,
    out_read_weight_ptr,
    stride_qt,
    stride_kt,
    total_tokens,
    scale,
    eps,
    E: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BE: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    GATE_MODE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    USE_BIAS: tl.constexpr,
    RECORD_COUNTS: tl.constexpr,
    COMPUTE_READ_TOP2: tl.constexpr,
    SHARED_ADDR: tl.constexpr,
    HAS_EXPERT_DT: tl.constexpr,
):
    """Single-launch fused Q/K L2Norm + address logits + router bias + decay + beta + optional Top-2 read."""
    base_tok = tl.program_id(0).to(tl.int64) * BLOCK_T
    h_off = tl.arange(0, BH)
    k_off = tl.arange(0, BK)
    e_off = tl.arange(0, BE)
    valid_h = h_off < H
    valid_k = k_off < K
    valid_e = e_off < E
    hk_mask = valid_h[:, None] & valid_k[None, :]
    ek_mask = valid_e[:, None] & valid_k[None, :]
    c_w = tl.load(c_w_ptr + e_off[:, None] * K + k_off[None, :], mask=ek_mask, other=0.0).to(tl.float32)
    if USE_BIAS:
        bias_e = tl.load(router_bias_ptr + e_off, mask=valid_e, other=0.0).to(tl.float32)
    A_log = tl.load(A_log_ptr + h_off, mask=valid_h, other=0.0).to(tl.float32)
    eA = tl.exp(A_log)
    dt_b = tl.load(dt_bias_ptr + h_off, mask=valid_h, other=0.0).to(tl.float32)
    if COMPUTE_READ_TOP2:
        if SHARED_ADDR:
            c_r = c_w
        else:
            c_r = tl.load(c_r_ptr + e_off[:, None] * K + k_off[None, :], mask=ek_mask, other=0.0).to(tl.float32)
    if RECORD_COUNTS:
        cnt_acc = tl.zeros((BE,), dtype=tl.float32)

    for i in range(BLOCK_T):
        pid = base_tok + i
        if pid < total_tokens:
            base_hk = pid * H * K + h_off[:, None] * K + k_off[None, :]
            q_val = tl.load(q_ptr + pid * stride_qt + h_off[:, None] * K + k_off[None, :], mask=hk_mask, other=0.0).to(tl.float32)
            q_rstd = tl.rsqrt(tl.sum(q_val * q_val, axis=1) + eps)
            q_n = (q_val * q_rstd[:, None]).to(q_out_ptr.dtype.element_ty)
            tl.store(q_out_ptr + base_hk, q_n, mask=hk_mask)
            tl.store(q_rstd_ptr + pid * H + h_off, q_rstd, mask=valid_h)

            k_val = tl.load(k_ptr + pid * stride_kt + h_off[:, None] * K + k_off[None, :], mask=hk_mask, other=0.0).to(tl.float32)
            k_rstd = tl.rsqrt(tl.sum(k_val * k_val, axis=1) + eps)
            k_n = (k_val * k_rstd[:, None]).to(k_out_ptr.dtype.element_ty)
            tl.store(k_out_ptr + base_hk, k_n, mask=hk_mask)
            tl.store(k_rstd_ptr + pid * H + h_off, k_rstd, mask=valid_h)

            k_mean = tl.sum(tl.where(hk_mask, k_n.to(tl.float32), 0.0), axis=0) / H
            tl.store(k_mean_ptr + pid * K + k_off, k_mean, mask=valid_k)

            w_logits = tl.sum(c_w * k_mean[None, :], axis=1) * scale
            tl.store(w_logits_ptr + pid * E + e_off, w_logits, mask=valid_e)

            if USE_BIAS:
                mean_l = tl.sum(tl.where(valid_e, w_logits, 0.0), axis=0) / E
                diff_l = tl.where(valid_e, w_logits - mean_l, 0.0)
                var_l = tl.sum(diff_l * diff_l, axis=0) / E
                inv_std = 1.0 / tl.maximum(tl.sqrt(var_l), 1e-4)
                sel_l = diff_l * inv_std + bias_e
            else:
                sel_l = w_logits
            w_idx = tl.argmax(tl.where(valid_e, sel_l, -1e30), axis=0).to(tl.int32)
            tl.store(out_write_idx_ptr + pid, w_idx)

            is_sel = (e_off == w_idx) & valid_e
            if RECORD_COUNTS:
                cnt_acc = cnt_acc + tl.where(is_sel, 1.0, 0.0)
            if GATE_MODE == 1:
                sel_raw = tl.sum(tl.where(is_sel, w_logits, 0.0), axis=0)
                wg = GATE_SCALE * tl.sigmoid(sel_raw)
            elif GATE_MODE == 3:
                max_l = tl.max(tl.where(valid_e, w_logits, -1e30), axis=0)
                exp_l = tl.where(valid_e, tl.exp(w_logits - max_l), 0.0)
                p_sel = tl.sum(tl.where(is_sel, exp_l, 0.0), axis=0) / tl.sum(exp_l, axis=0)
                sp = p_sel * E
                wg = GATE_SCALE * (1.0 + sp / (1.0 + sp))
            else:
                max_l = tl.max(tl.where(valid_e, w_logits, -1e30), axis=0)
                exp_l = tl.where(valid_e, tl.exp(w_logits - max_l), 0.0)
                p_sel = tl.sum(tl.where(is_sel, exp_l, 0.0), axis=0) / tl.sum(exp_l, axis=0)
                sp = p_sel * E
                eff_scale = (2.0 * GATE_SCALE) if GATE_MODE == 2 else GATE_SCALE
                wg = eff_scale * (sp / (1.0 + sp))
            tl.store(out_write_gate_ptr + pid, wg)

            a_raw = tl.load(a_raw_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
            if HAS_EXPERT_DT:
                edt = tl.load(expert_dt_ptr + h_off * E + w_idx, mask=valid_h, other=0.0).to(tl.float32)
                x_a = a_raw + dt_b + edt
            else:
                x_a = a_raw + dt_b
            sp_a = tl.where(x_a > 20.0, x_a, tl.log(1.0 + tl.exp(x_a)))
            lg = -eA * sp_a
            tl.store(out_log_decay_ptr + pid * H + h_off, lg, mask=valid_h)

            b_raw = tl.load(b_raw_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
            be = tl.sigmoid(b_raw) * wg
            tl.store(out_beta_eff_ptr + pid * H + h_off, be, mask=valid_h)

            if COMPUTE_READ_TOP2:
                q_mean = tl.sum(tl.where(hk_mask, q_n.to(tl.float32), 0.0), axis=0) / H
                tl.store(q_mean_ptr + pid * K + k_off, q_mean, mask=valid_k)
                r_logits = tl.sum(c_r * q_mean[None, :], axis=1) * scale
                r0 = tl.argmax(tl.where(valid_e, r_logits, -1e30), axis=0).to(tl.int32)
                r1 = tl.argmax(tl.where(valid_e & (e_off != r0), r_logits, -1e30), axis=0).to(tl.int32)
                v0 = tl.sum(tl.where(valid_e & (e_off == r0), r_logits, 0.0), axis=0)
                v1 = tl.sum(tl.where(valid_e & (e_off == r1), r_logits, 0.0), axis=0)
                w0 = tl.sigmoid(v0 - v1)
                tl.store(out_read_idx_ptr + pid * 2, r0)
                tl.store(out_read_idx_ptr + pid * 2 + 1, r1)
                tl.store(out_read_weight_ptr + pid * 2, w0)
                tl.store(out_read_weight_ptr + pid * 2 + 1, 1.0 - w0)
    if RECORD_COUNTS:
        tl.atomic_add(pending_counts_ptr + e_off, cnt_acc, mask=valid_e)


@triton.jit
def _mega_static_route_prep_bwd_kernel(
    dq_n_ptr,
    dk_n_ptr,
    d_lg_ptr,
    d_be_ptr,
    d_wg_ext_ptr,
    d_rw_ptr,
    q_n_ptr,
    q_rstd_ptr,
    k_n_ptr,
    k_rstd_ptr,
    c_w_ptr,
    c_r_ptr,
    w_logits_ptr,
    a_raw_ptr,
    b_raw_ptr,
    A_log_ptr,
    dt_bias_ptr,
    expert_dt_ptr,
    write_idx_ptr,
    write_gate_ptr,
    read_idx_ptr,
    read_weight_ptr,
    dx_q_ptr,
    dx_k_ptr,
    d_a_ptr,
    d_b_ptr,
    d_A_ptr,
    d_dt_ptr,
    d_expert_dt_ptr,
    d_wl_ptr,
    d_rl_ptr,
    total_tokens,
    scale,
    E: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BE: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    GATE_MODE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    HAS_DQ_N: tl.constexpr,
    HAS_DK_N: tl.constexpr,
    HAS_DLG: tl.constexpr,
    HAS_DBE: tl.constexpr,
    HAS_EXT_WG: tl.constexpr,
    COMPUTE_READ_TOP2: tl.constexpr,
    SHARED_ADDR: tl.constexpr,
    HAS_EXPERT_DT: tl.constexpr,
):
    """Single-launch fused backward for _mega_static_route_prep_fwd_kernel."""
    base_tok = tl.program_id(0).to(tl.int64) * BLOCK_T
    h_off = tl.arange(0, BH)
    k_off = tl.arange(0, BK)
    e_off = tl.arange(0, BE)
    valid_h = h_off < H
    valid_k = k_off < K
    valid_e = e_off < E
    hk_mask = valid_h[:, None] & valid_k[None, :]
    ek_mask = valid_e[:, None] & valid_k[None, :]
    c_w = tl.load(c_w_ptr + e_off[:, None] * K + k_off[None, :], mask=ek_mask, other=0.0).to(tl.float32)
    if COMPUTE_READ_TOP2:
        if SHARED_ADDR:
            c_r = c_w
        else:
            c_r = tl.load(c_r_ptr + e_off[:, None] * K + k_off[None, :], mask=ek_mask, other=0.0).to(tl.float32)
    if HAS_DLG:
        A_log = tl.load(A_log_ptr + h_off, mask=valid_h, other=0.0).to(tl.float32)
        eA = tl.exp(A_log)
        dt_b = tl.load(dt_bias_ptr + h_off, mask=valid_h, other=0.0).to(tl.float32)
        d_dt_acc = tl.zeros((BH,), dtype=tl.float32)
        d_A_acc = tl.zeros((BH,), dtype=tl.float32)
        if HAS_EXPERT_DT:
            d_edt_acc = tl.zeros((BH, BE), dtype=tl.float32)

    for i in range(BLOCK_T):
        pid = base_tok + i
        if pid < total_tokens:
            base_hk = pid * H * K + h_off[:, None] * K + k_off[None, :]
            w_idx = tl.load(write_idx_ptr + pid).to(tl.int32)
            is_sel = (e_off == w_idx) & valid_e
            # 1. Decay backward
            if HAS_DLG:
                dg = tl.load(d_lg_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
                a_raw = tl.load(a_raw_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
                if HAS_EXPERT_DT:
                    edt = tl.load(expert_dt_ptr + h_off * E + w_idx, mask=valid_h, other=0.0).to(tl.float32)
                    x_a = a_raw + dt_b + edt
                else:
                    x_a = a_raw + dt_b
                sp_a = tl.where(x_a > 20.0, x_a, tl.log(1.0 + tl.exp(x_a)))
                da = dg * (-eA * tl.sigmoid(x_a))
                dA_tok = dg * (-eA * sp_a)
                tl.store(d_a_ptr + pid * H + h_off, da.to(d_a_ptr.dtype.element_ty), mask=valid_h)
                d_dt_acc = d_dt_acc + da
                d_A_acc = d_A_acc + dA_tok
                if HAS_EXPERT_DT:
                    d_edt_acc = d_edt_acc + da[:, None] * is_sel[None, :].to(tl.float32)
            else:
                tl.store(d_a_ptr + pid * H + h_off, tl.zeros((BH,), dtype=d_a_ptr.dtype.element_ty), mask=valid_h)

            # 2. Beta & write_gate backward
            b_raw = tl.load(b_raw_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
            bp = tl.sigmoid(b_raw)
            wg = tl.load(write_gate_ptr + pid).to(tl.float32)
            if HAS_DBE:
                db_eff = tl.load(d_be_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
            else:
                db_eff = tl.zeros((BH,), dtype=tl.float32)
            db_raw = db_eff * wg * bp * (1.0 - bp)
            tl.store(d_b_ptr + pid * H + h_off, db_raw.to(d_b_ptr.dtype.element_ty), mask=valid_h)

            d_wg = tl.sum(tl.where(valid_h, db_eff * bp, 0.0), axis=0)
            if HAS_EXT_WG:
                d_wg = d_wg + tl.load(d_wg_ext_ptr + pid).to(tl.float32)

            w_logits = tl.load(w_logits_ptr + pid * E + e_off, mask=valid_e, other=0.0).to(tl.float32)
            if GATE_MODE == 1:
                sel_raw = tl.sum(tl.where(is_sel, w_logits, 0.0), axis=0)
                s_val = tl.sigmoid(sel_raw)
                d_wl = tl.where(is_sel, d_wg * GATE_SCALE * s_val * (1.0 - s_val), 0.0)
            else:
                max_l = tl.max(tl.where(valid_e, w_logits, -1e30), axis=0)
                exp_l = tl.where(valid_e, tl.exp(w_logits - max_l), 0.0)
                p = exp_l / tl.sum(exp_l, axis=0)
                p_sel = tl.sum(tl.where(is_sel, p, 0.0), axis=0)
                sp = p_sel * E
                eff_scale = (2.0 * GATE_SCALE) if GATE_MODE == 2 else GATE_SCALE
                d_p_sel = d_wg * eff_scale * (E / ((1.0 + sp) * (1.0 + sp)))
                d_wl = tl.where(valid_e, (d_p_sel * p_sel) * (is_sel.to(tl.float32) - p), 0.0)
            tl.store(d_wl_ptr + pid * E + e_off, d_wl, mask=valid_e)

            # 3. K L2Norm backward fused with write_logits -> k_mean cotangent
            dk_m = tl.sum((d_wl * scale)[:, None] * c_w, axis=0) / H
            if HAS_DK_N:
                dk = tl.load(dk_n_ptr + base_hk, mask=hk_mask, other=0.0).to(tl.float32) + dk_m[None, :]
            else:
                dk = dk_m[None, :] + tl.zeros((BH, BK), dtype=tl.float32)
            k_n = tl.load(k_n_ptr + base_hk, mask=hk_mask, other=0.0).to(tl.float32)
            k_rstd = tl.load(k_rstd_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
            dx_k = (dk - tl.sum(tl.where(hk_mask, dk * k_n, 0.0), axis=1)[:, None] * k_n) * k_rstd[:, None]
            tl.store(dx_k_ptr + base_hk, dx_k.to(dx_k_ptr.dtype.element_ty), mask=hk_mask)

            # 4. Q L2Norm backward fused with optional Top-2 read_logits -> q_mean cotangent
            if HAS_DQ_N:
                dq = tl.load(dq_n_ptr + base_hk, mask=hk_mask, other=0.0).to(tl.float32)
            else:
                dq = tl.zeros((BH, BK), dtype=tl.float32)
            if COMPUTE_READ_TOP2:
                r0 = tl.load(read_idx_ptr + pid * 2).to(tl.int32)
                r1 = tl.load(read_idx_ptr + pid * 2 + 1).to(tl.int32)
                w0 = tl.load(read_weight_ptr + pid * 2).to(tl.float32)
                w1 = tl.load(read_weight_ptr + pid * 2 + 1).to(tl.float32)
                dw0 = tl.load(d_rw_ptr + pid * 2).to(tl.float32)
                dw1 = tl.load(d_rw_ptr + pid * 2 + 1).to(tl.float32)
                dot = w0 * dw0 + w1 * dw1
                dl0 = w0 * (dw0 - dot)
                dl1 = w1 * (dw1 - dot)
                d_rl = tl.where(e_off == r0, dl0, 0.0) + tl.where(e_off == r1, dl1, 0.0)
                tl.store(d_rl_ptr + pid * E + e_off, d_rl, mask=valid_e)
                dq_m = tl.sum((d_rl * scale)[:, None] * c_r, axis=0) / H
                dq = dq + dq_m[None, :]
            q_n = tl.load(q_n_ptr + base_hk, mask=hk_mask, other=0.0).to(tl.float32)
            q_rstd = tl.load(q_rstd_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
            dx_q = (dq - tl.sum(tl.where(hk_mask, dq * q_n, 0.0), axis=1)[:, None] * q_n) * q_rstd[:, None]
            tl.store(dx_q_ptr + base_hk, dx_q.to(dx_q_ptr.dtype.element_ty), mask=hk_mask)
    if HAS_DLG:
        tl.atomic_add(d_dt_ptr + h_off, d_dt_acc, mask=valid_h)
        tl.atomic_add(d_A_ptr + h_off, d_A_acc, mask=valid_h)
        if HAS_EXPERT_DT:
            he_mask = valid_h[:, None] & valid_e[None, :]
            tl.atomic_add(d_expert_dt_ptr + h_off[:, None] * E + e_off[None, :], d_edt_acc, mask=he_mask)


@triton.jit
def _fused_dyn_score_top2_fwd_kernel(
    base_mean_ptr,
    dyn_raw_ptr,
    gamma_ptr,
    written_mask_ptr,
    out_inv_rms_ptr,
    out_dyn_mean_ptr,
    out_scores_ptr,
    out_read_idx_ptr,
    out_read_weight_ptr,
    scale,
    adaptive_tau,
    total_tokens,
    H: tl.constexpr,
    E: tl.constexpr,
    KR: tl.constexpr,
    BH: tl.constexpr,
    BE: tl.constexpr,
    BKR: tl.constexpr,
    BLOCK_T: tl.constexpr,
    RMS_NORM: tl.constexpr,
    GAMMA_IS_3D: tl.constexpr,
    COMPUTE_TOP2: tl.constexpr,
    HAS_WRITTEN_MASK: tl.constexpr,
    ADAPTIVE_K_MODE: tl.constexpr,
    K_MIN: tl.constexpr,
):
    """Fused (base_mean, dynamic_raw, gamma, optional RMSNorm) -> (dyn_mean, scores, read_idx, read_weight)."""
    t_start = tl.program_id(0).to(tl.int64) * BLOCK_T
    h_off = tl.arange(0, BH)
    e_off = tl.arange(0, BE)
    valid_h = h_off < H
    valid_e = e_off < E
    he_mask = valid_h[:, None] & valid_e[None, :]

    if not GAMMA_IS_3D:
        gm_const = tl.load(gamma_ptr + h_off, mask=valid_h, other=0.0).to(tl.float32)

    for t_step in range(BLOCK_T):
        pid = t_start + t_step
        if pid < total_tokens:
            bm = tl.load(base_mean_ptr + pid * E + e_off, mask=valid_e, other=0.0).to(tl.float32)
            dyn = tl.load(dyn_raw_ptr + pid * H * E + h_off[:, None] * E + e_off[None, :], mask=he_mask, other=0.0).to(tl.float32)
            if GAMMA_IS_3D:
                gm = tl.load(gamma_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
            else:
                gm = gm_const

            if RMS_NORM:
                inv_rms = tl.rsqrt(tl.sum(tl.where(he_mask, dyn * dyn, 0.0), axis=1) / E + 1e-6)
                tl.store(out_inv_rms_ptr + pid * H + h_off, inv_rms, mask=valid_h)
                dyn_eff = dyn * inv_rms[:, None] * scale
            else:
                dyn_eff = dyn

            dyn_mean = tl.sum(tl.where(he_mask, gm[:, None] * dyn_eff, 0.0), axis=0) / H
            scores = bm + dyn_mean
            if HAS_WRITTEN_MASK:
                wm = tl.load(written_mask_ptr + pid * E + e_off, mask=valid_e, other=0)
                scores = tl.where(wm != 0, scores, -1.0e4)
            tl.store(out_dyn_mean_ptr + pid * E + e_off, dyn_mean, mask=valid_e)
            tl.store(out_scores_ptr + pid * E + e_off, scores, mask=valid_e)

            if COMPUTE_TOP2:
                if KR == 2 and (ADAPTIVE_K_MODE == 0):
                    r0 = tl.argmax(tl.where(valid_e, scores, -1e30), axis=0).to(tl.int32)
                    r1 = tl.argmax(tl.where(valid_e & (e_off != r0), scores, -1e30), axis=0).to(tl.int32)
                    v0 = tl.sum(tl.where(valid_e & (e_off == r0), scores, 0.0), axis=0)
                    v1 = tl.sum(tl.where(valid_e & (e_off == r1), scores, 0.0), axis=0)
                    w0 = tl.sigmoid(v0 - v1)
                    tl.store(out_read_idx_ptr + pid * 2, r0)
                    tl.store(out_read_idx_ptr + pid * 2 + 1, r1)
                    tl.store(out_read_weight_ptr + pid * 2, w0)
                    tl.store(out_read_weight_ptr + pid * 2 + 1, 1.0 - w0)
                else:
                    k_off = tl.arange(0, BKR)
                    valid_k = k_off < KR
                    avail = valid_e
                    rk_vec = tl.zeros((BKR,), dtype=tl.int32)
                    vk_vec = tl.full((BKR,), -1e30, dtype=tl.float32)
                    for k_i in tl.static_range(KR):
                        rk = tl.argmax(tl.where(avail, scores, -1e30), axis=0).to(tl.int32)
                        vk = tl.sum(tl.where(avail & (e_off == rk), scores, 0.0), axis=0)
                        rk_vec = tl.where(k_off == k_i, rk, rk_vec)
                        vk_vec = tl.where(k_off == k_i, vk, vk_vec)
                        avail = avail & (e_off != rk)
                    if ADAPTIVE_K_MODE == 2:
                        # Continuous zero-at-boundary Scaled Sparsemax on Top-KR logits
                        z_vec = tl.where(valid_k, vk_vec * adaptive_tau, 0.0)
                        csum = tl.cumsum(z_vec, axis=0)
                        k_1 = (k_off + 1).to(tl.float32)
                        cond = valid_k & ((1.0 + k_1 * z_vec) > csum)
                        k_star = tl.maximum(tl.max(tl.where(cond, k_off + 1, 0), axis=0), 1)
                        sum_star = tl.sum(tl.where(k_off == (k_star - 1), csum, 0.0), axis=0)
                        theta = (sum_star - 1.0) / k_star.to(tl.float32)
                        act_k = valid_k & (k_off < k_star)
                        w_vec = tl.where(act_k, tl.maximum(z_vec - theta, 0.0), 0.0)
                        rk_out = tl.where(act_k, rk_vec, -1)
                        tl.store(out_read_idx_ptr + pid * KR + k_off, rk_out, mask=valid_k)
                        tl.store(out_read_weight_ptr + pid * KR + k_off, w_vec, mask=valid_k)
                    elif ADAPTIVE_K_MODE == 3:
                        # C^1 smooth exact-sparse Scaled 1.5-Entmax on Top-KR logits (closed-form quadratic)
                        vmax = tl.max(tl.where(valid_k, vk_vec, -1e30), axis=0)
                        u_vec = tl.where(valid_k, (vk_vec - vmax) * (0.5 * adaptive_tau), 0.0)
                        k_1 = (k_off + 1).to(tl.float32)
                        csum = tl.cumsum(u_vec, axis=0)
                        csum2 = tl.cumsum(u_vec * u_vec, axis=0)
                        mean_m = csum / k_1
                        ss_m = tl.maximum(csum2 - k_1 * mean_m * mean_m, 0.0)
                        diff_mu = mean_m - u_vec
                        f_at_um = ss_m + k_1 * diff_mu * diff_mu
                        cond = valid_k & (f_at_um < 1.0)
                        k_star = tl.maximum(tl.max(tl.where(cond, k_off + 1, 0), axis=0), 1)
                        is_star = k_off == (k_star - 1)
                        mean_star = tl.sum(tl.where(is_star, mean_m, 0.0), axis=0)
                        ss_star = tl.sum(tl.where(is_star, ss_m, 0.0), axis=0)
                        theta = mean_star - tl.sqrt(tl.maximum(1.0 - ss_star, 0.0) / k_star.to(tl.float32))
                        act_k = valid_k & (k_off < k_star)
                        diff_pos = tl.where(act_k, tl.maximum(u_vec - theta, 0.0), 0.0)
                        w_vec = diff_pos * diff_pos
                        rk_out = tl.where(act_k, rk_vec, -1)
                        tl.store(out_read_idx_ptr + pid * KR + k_off, rk_out, mask=valid_k)
                        tl.store(out_read_weight_ptr + pid * KR + k_off, w_vec, mask=valid_k)
                    elif ADAPTIVE_K_MODE == 4:
                        # Temperature / score-scale-matched Softmax on Top-KR logits
                        vmax = tl.max(tl.where(valid_k, vk_vec, -1e30), axis=0)
                        ex = tl.where(valid_k, tl.exp((vk_vec - vmax) * adaptive_tau), 0.0)
                        inv_s = 1.0 / tl.sum(ex, axis=0)
                        w_vec = ex * inv_s
                        tl.store(out_read_idx_ptr + pid * KR + k_off, rk_vec, mask=valid_k)
                        tl.store(out_read_weight_ptr + pid * KR + k_off, w_vec, mask=valid_k)
                    else:
                        vmax = tl.max(tl.where(valid_k, vk_vec, -1e30), axis=0)
                        ex = tl.where(valid_k, tl.exp(vk_vec - vmax), 0.0)
                        inv_s = 1.0 / tl.sum(ex, axis=0)
                        p_vec = ex * inv_s
                        if ADAPTIVE_K_MODE == 1:
                            cum_before = tl.cumsum(p_vec, axis=0) - p_vec
                            act_k = valid_k & ((k_off < K_MIN) | (cum_before < adaptive_tau))
                            ex_act = tl.where(act_k, ex, 0.0)
                            w_vec = ex_act / tl.sum(ex_act, axis=0)
                            rk_out = tl.where(act_k, rk_vec, -1)
                            tl.store(out_read_idx_ptr + pid * KR + k_off, rk_out, mask=valid_k)
                            tl.store(out_read_weight_ptr + pid * KR + k_off, w_vec, mask=valid_k)
                        else:
                            tl.store(out_read_idx_ptr + pid * KR + k_off, rk_vec, mask=valid_k)
                            tl.store(out_read_weight_ptr + pid * KR + k_off, p_vec, mask=valid_k)


@triton.jit
def _fused_dyn_score_top2_bwd_kernel(
    d_rw_ptr,
    read_idx_ptr,
    read_weight_ptr,
    d_scores_ext_ptr,
    d_static_ext_ptr,
    d_dyn_mean_ext_ptr,
    dyn_raw_ptr,
    inv_rms_ptr,
    gamma_ptr,
    written_mask_ptr,
    d_base_mean_ptr,
    d_dyn_raw_ptr,
    d_gamma_ptr,
    scale,
    adaptive_tau,
    total_tokens,
    H: tl.constexpr,
    E: tl.constexpr,
    KR: tl.constexpr,
    BH: tl.constexpr,
    BE: tl.constexpr,
    BKR: tl.constexpr,
    BLOCK_T: tl.constexpr,
    RMS_NORM: tl.constexpr,
    GAMMA_IS_3D: tl.constexpr,
    HAS_DRW: tl.constexpr,
    HAS_DSCORES: tl.constexpr,
    HAS_DSTATIC: tl.constexpr,
    HAS_DDYN_MEAN: tl.constexpr,
    HAS_WRITTEN_MASK: tl.constexpr,
    ADAPTIVE_K_MODE: tl.constexpr,
):
    """Fused backward for _fused_dyn_score_top2_fwd_kernel -> (d_base_mean, d_dyn_raw, d_gamma)."""
    t_start = tl.program_id(0).to(tl.int64) * BLOCK_T
    h_off = tl.arange(0, BH)
    e_off = tl.arange(0, BE)
    valid_h = h_off < H
    valid_e = e_off < E
    he_mask = valid_h[:, None] & valid_e[None, :]

    if not GAMMA_IS_3D:
        gm_const = tl.load(gamma_ptr + h_off, mask=valid_h, other=0.0).to(tl.float32)
        d_gm_acc = tl.zeros((BH,), dtype=tl.float32)

    for t_step in range(BLOCK_T):
        pid = t_start + t_step
        if pid < total_tokens:
            if HAS_DRW:
                if KR == 2 and (ADAPTIVE_K_MODE == 0):
                    r0 = tl.load(read_idx_ptr + pid * 2).to(tl.int32)
                    r1 = tl.load(read_idx_ptr + pid * 2 + 1).to(tl.int32)
                    w0 = tl.load(read_weight_ptr + pid * 2).to(tl.float32)
                    w1 = tl.load(read_weight_ptr + pid * 2 + 1).to(tl.float32)
                    dw0 = tl.load(d_rw_ptr + pid * 2).to(tl.float32)
                    dw1 = tl.load(d_rw_ptr + pid * 2 + 1).to(tl.float32)
                    dot = w0 * dw0 + w1 * dw1
                    dl0 = w0 * (dw0 - dot)
                    dl1 = w1 * (dw1 - dot)
                    d_shared = tl.where(e_off == r0, dl0, 0.0) + tl.where(e_off == r1, dl1, 0.0)
                else:
                    k_off = tl.arange(0, BKR)
                    valid_k = k_off < KR
                    rk_vec = tl.load(read_idx_ptr + pid * KR + k_off, mask=valid_k, other=-1).to(tl.int32)
                    w_vec = tl.load(read_weight_ptr + pid * KR + k_off, mask=valid_k, other=0.0).to(tl.float32)
                    dw_vec = tl.load(d_rw_ptr + pid * KR + k_off, mask=valid_k, other=0.0).to(tl.float32)
                    if ADAPTIVE_K_MODE == 2:
                        act_k = valid_k & (rk_vec >= 0)
                        n_act = tl.maximum(tl.sum(act_k.to(tl.float32), axis=0), 1.0)
                        mean_dw = tl.sum(tl.where(act_k, dw_vec, 0.0), axis=0) / n_act
                        dl_vec = tl.where(act_k, adaptive_tau * (dw_vec - mean_dw), 0.0)
                    elif ADAPTIVE_K_MODE == 3:
                        act_k = valid_k & (rk_vec >= 0)
                        sq_w = tl.where(act_k, tl.sqrt(tl.maximum(w_vec, 0.0)), 0.0)
                        sum_sq = tl.maximum(tl.sum(sq_w, axis=0), 1e-12)
                        mean_dw = tl.sum(sq_w * dw_vec, axis=0) / sum_sq
                        dl_vec = tl.where(act_k, adaptive_tau * sq_w * (dw_vec - mean_dw), 0.0)
                    elif ADAPTIVE_K_MODE == 4:
                        dot = tl.sum(tl.where(valid_k, w_vec * dw_vec, 0.0), axis=0)
                        dl_vec = tl.where(valid_k, adaptive_tau * w_vec * (dw_vec - dot), 0.0)
                    else:
                        dot = tl.sum(tl.where(valid_k, w_vec * dw_vec, 0.0), axis=0)
                        dl_vec = tl.where(valid_k, w_vec * (dw_vec - dot), 0.0)
                    match = valid_k[:, None] & (e_off[None, :] == rk_vec[:, None])
                    d_shared = tl.sum(tl.where(match, dl_vec[:, None], 0.0), axis=0)
            else:
                d_shared = tl.zeros((BE,), dtype=tl.float32)

            if HAS_DSCORES:
                d_shared = d_shared + tl.load(d_scores_ext_ptr + pid * E + e_off, mask=valid_e, other=0.0).to(tl.float32)
            if HAS_WRITTEN_MASK:
                wm = tl.load(written_mask_ptr + pid * E + e_off, mask=valid_e, other=0)
                d_shared = tl.where(wm != 0, d_shared, 0.0)

            d_bm = d_shared
            if HAS_DSTATIC:
                d_bm = d_bm + tl.load(d_static_ext_ptr + pid * E + e_off, mask=valid_e, other=0.0).to(tl.float32)
            tl.store(d_base_mean_ptr + pid * E + e_off, d_bm, mask=valid_e)

            d_dm = d_shared
            if HAS_DDYN_MEAN:
                d_dm = d_dm + tl.load(d_dyn_mean_ext_ptr + pid * E + e_off, mask=valid_e, other=0.0).to(tl.float32)
            d_dm_h = d_dm / H

            dyn = tl.load(dyn_raw_ptr + pid * H * E + h_off[:, None] * E + e_off[None, :], mask=he_mask, other=0.0).to(tl.float32)
            if GAMMA_IS_3D:
                gm = tl.load(gamma_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
            else:
                gm = gm_const

            if RMS_NORM:
                inv_rms = tl.load(inv_rms_ptr + pid * H + h_off, mask=valid_h, other=0.0).to(tl.float32)
                u_norm = dyn * inv_rms[:, None]
                dyn_eff = u_norm * scale
            else:
                u_norm = dyn
                dyn_eff = dyn

            d_gm = tl.sum(tl.where(he_mask, d_dm_h[None, :] * dyn_eff, 0.0), axis=1)
            if GAMMA_IS_3D:
                tl.store(d_gamma_ptr + pid * H + h_off, d_gm, mask=valid_h)
            else:
                d_gm_acc += d_gm

            d_dyn_eff = d_dm_h[None, :] * gm[:, None]
            if RMS_NORM:
                d_u = d_dyn_eff * scale
                c_rms = tl.sum(tl.where(he_mask, d_u * u_norm, 0.0), axis=1) / E
                d_dyn = inv_rms[:, None] * (d_u - u_norm * c_rms[:, None])
            else:
                d_dyn = d_dyn_eff
            tl.store(d_dyn_raw_ptr + pid * H * E + h_off[:, None] * E + e_off[None, :], d_dyn, mask=he_mask)

    if not GAMMA_IS_3D:
        tl.atomic_add(d_gamma_ptr + h_off, d_gm_acc, mask=valid_h)


@triton.jit
def _fused_split_qkvab_heads_fwd_kernel(
    qkv_ptr,
    a_ptr,
    b_ptr,
    qs_ptr,
    ks_ptr,
    vs_ptr,
    as_ptr,
    bs_ptr,
    qs_rstd_ptr,
    ks_rstd_ptr,
    qr_ptr,
    kr_ptr,
    vr_ptr,
    ar_ptr,
    br_ptr,
    total_tokens,
    H: tl.constexpr,
    HS: tl.constexpr,
    HR: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BLOCK_T: tl.constexpr,
    NORM_SHARED_QK_BETA: tl.constexpr,
):
    """Split packed QKV + (a, b) into contiguous shared [HS] (with optional L2Norm+sigmoid) and routed [HR] heads."""
    pid_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    t_off = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    valid_t = t_off < total_tokens
    k_off = tl.arange(0, BK)
    v_off = tl.arange(0, BV)
    valid_k = k_off < K
    valid_v = v_off < V

    key_dim = H * K
    d_qkv = 2 * key_dim + H * V
    q_in = tl.load(
        qkv_ptr + t_off[:, None] * d_qkv + h * K + k_off[None, :],
        mask=valid_t[:, None] & valid_k[None, :],
        other=0.0,
    )
    k_in = tl.load(
        qkv_ptr + t_off[:, None] * d_qkv + key_dim + h * K + k_off[None, :],
        mask=valid_t[:, None] & valid_k[None, :],
        other=0.0,
    )
    v_in = tl.load(
        qkv_ptr + t_off[:, None] * d_qkv + 2 * key_dim + h * V + v_off[None, :],
        mask=valid_t[:, None] & valid_v[None, :],
        other=0.0,
    )
    a_in = tl.load(a_ptr + t_off * H + h, mask=valid_t, other=0.0)
    b_in = tl.load(b_ptr + t_off * H + h, mask=valid_t, other=0.0)

    if h < HS:
        if NORM_SHARED_QK_BETA:
            qf = q_in.to(tl.float32)
            kf = k_in.to(tl.float32)
            qr = tl.rsqrt(tl.sum(tl.where(valid_k[None, :], qf * qf, 0.0), axis=1) + 1e-6)
            kr = tl.rsqrt(tl.sum(tl.where(valid_k[None, :], kf * kf, 0.0), axis=1) + 1e-6)
            tl.store(qs_rstd_ptr + t_off * HS + h, qr, mask=valid_t)
            tl.store(ks_rstd_ptr + t_off * HS + h, kr, mask=valid_t)
            q_out = (qf * qr[:, None]).to(qs_ptr.dtype.element_ty)
            k_out = (kf * kr[:, None]).to(ks_ptr.dtype.element_ty)
            b_out = tl.sigmoid(b_in.to(tl.float32)).to(bs_ptr.dtype.element_ty)
        else:
            q_out = q_in
            k_out = k_in
            b_out = b_in
        tl.store(qs_ptr + (t_off[:, None] * HS + h) * K + k_off[None, :], q_out, mask=valid_t[:, None] & valid_k[None, :])
        tl.store(ks_ptr + (t_off[:, None] * HS + h) * K + k_off[None, :], k_out, mask=valid_t[:, None] & valid_k[None, :])
        tl.store(vs_ptr + (t_off[:, None] * HS + h) * V + v_off[None, :], v_in, mask=valid_t[:, None] & valid_v[None, :])
        tl.store(as_ptr + t_off * HS + h, a_in, mask=valid_t)
        tl.store(bs_ptr + t_off * HS + h, b_out, mask=valid_t)
    else:
        hr = h - HS
        tl.store(qr_ptr + (t_off[:, None] * HR + hr) * K + k_off[None, :], q_in, mask=valid_t[:, None] & valid_k[None, :])
        tl.store(kr_ptr + (t_off[:, None] * HR + hr) * K + k_off[None, :], k_in, mask=valid_t[:, None] & valid_k[None, :])
        tl.store(vr_ptr + (t_off[:, None] * HR + hr) * V + v_off[None, :], v_in, mask=valid_t[:, None] & valid_v[None, :])
        tl.store(ar_ptr + t_off * HR + hr, a_in, mask=valid_t)
        tl.store(br_ptr + t_off * HR + hr, b_in, mask=valid_t)


@triton.jit
def _fused_split_qkvab_heads_bwd_kernel(
    dqs_ptr,
    dks_ptr,
    dvs_ptr,
    das_ptr,
    dbs_ptr,
    qs_out_ptr,
    ks_out_ptr,
    qs_rstd_ptr,
    ks_rstd_ptr,
    bs_out_ptr,
    dqr_ptr,
    dkr_ptr,
    dvr_ptr,
    dar_ptr,
    dbr_ptr,
    dqkv_ptr,
    da_ptr,
    db_ptr,
    total_tokens,
    H: tl.constexpr,
    HS: tl.constexpr,
    HR: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BLOCK_T: tl.constexpr,
    NORM_SHARED_QK_BETA: tl.constexpr,
):
    """Merge shared [HS] and routed [HR] head gradients back into packed dQKV + (da, db) in 1 kernel."""
    pid_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    t_off = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    valid_t = t_off < total_tokens
    k_off = tl.arange(0, BK)
    v_off = tl.arange(0, BV)
    valid_k = k_off < K
    valid_v = v_off < V

    if h < HS:
        dq = tl.load(dqs_ptr + (t_off[:, None] * HS + h) * K + k_off[None, :], mask=valid_t[:, None] & valid_k[None, :], other=0.0).to(tl.float32)
        dk = tl.load(dks_ptr + (t_off[:, None] * HS + h) * K + k_off[None, :], mask=valid_t[:, None] & valid_k[None, :], other=0.0).to(tl.float32)
        dv = tl.load(dvs_ptr + (t_off[:, None] * HS + h) * V + v_off[None, :], mask=valid_t[:, None] & valid_v[None, :], other=0.0)
        da = tl.load(das_ptr + t_off * HS + h, mask=valid_t, other=0.0)
        db = tl.load(dbs_ptr + t_off * HS + h, mask=valid_t, other=0.0).to(tl.float32)
        if NORM_SHARED_QK_BETA:
            qy = tl.load(qs_out_ptr + (t_off[:, None] * HS + h) * K + k_off[None, :], mask=valid_t[:, None] & valid_k[None, :], other=0.0).to(tl.float32)
            ky = tl.load(ks_out_ptr + (t_off[:, None] * HS + h) * K + k_off[None, :], mask=valid_t[:, None] & valid_k[None, :], other=0.0).to(tl.float32)
            qr = tl.load(qs_rstd_ptr + t_off * HS + h, mask=valid_t, other=0.0).to(tl.float32)
            kr = tl.load(ks_rstd_ptr + t_off * HS + h, mask=valid_t, other=0.0).to(tl.float32)
            bs = tl.load(bs_out_ptr + t_off * HS + h, mask=valid_t, other=0.0).to(tl.float32)
            dq = (dq - tl.sum(tl.where(valid_k[None, :], dq * qy, 0.0), axis=1)[:, None] * qy) * qr[:, None]
            dk = (dk - tl.sum(tl.where(valid_k[None, :], dk * ky, 0.0), axis=1)[:, None] * ky) * kr[:, None]
            db = db * bs * (1.0 - bs)
    else:
        hr = h - HS
        dq = tl.load(dqr_ptr + (t_off[:, None] * HR + hr) * K + k_off[None, :], mask=valid_t[:, None] & valid_k[None, :], other=0.0).to(tl.float32)
        dk = tl.load(dkr_ptr + (t_off[:, None] * HR + hr) * K + k_off[None, :], mask=valid_t[:, None] & valid_k[None, :], other=0.0).to(tl.float32)
        dv = tl.load(dvr_ptr + (t_off[:, None] * HR + hr) * V + v_off[None, :], mask=valid_t[:, None] & valid_v[None, :], other=0.0)
        da = tl.load(dar_ptr + t_off * HR + hr, mask=valid_t, other=0.0)
        db = tl.load(dbr_ptr + t_off * HR + hr, mask=valid_t, other=0.0).to(tl.float32)

    key_dim = H * K
    d_qkv = 2 * key_dim + H * V
    tl.store(
        dqkv_ptr + t_off[:, None] * d_qkv + h * K + k_off[None, :],
        dq.to(dqkv_ptr.dtype.element_ty),
        mask=valid_t[:, None] & valid_k[None, :],
    )
    tl.store(
        dqkv_ptr + t_off[:, None] * d_qkv + key_dim + h * K + k_off[None, :],
        dk.to(dqkv_ptr.dtype.element_ty),
        mask=valid_t[:, None] & valid_k[None, :],
    )
    tl.store(
        dqkv_ptr + t_off[:, None] * d_qkv + 2 * key_dim + h * V + v_off[None, :],
        dv.to(dqkv_ptr.dtype.element_ty),
        mask=valid_t[:, None] & valid_v[None, :],
    )
    tl.store(da_ptr + t_off * H + h, da.to(da_ptr.dtype.element_ty), mask=valid_t)
    tl.store(db_ptr + t_off * H + h, db.to(db_ptr.dtype.element_ty), mask=valid_t)


@triton.jit
def _fused_concat_heads_fwd_kernel(
    os_ptr,
    or_ptr,
    out_ptr,
    total_tokens,
    H: tl.constexpr,
    HS: tl.constexpr,
    HR: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Concatenate shared [B, T, HS, V] and routed [B, T, HR, V] outputs into [B, T, H, V]."""
    pid_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    t_off = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    valid_t = t_off < total_tokens
    v_off = tl.arange(0, BV)
    valid_v = v_off < V
    mask = valid_t[:, None] & valid_v[None, :]
    if h < HS:
        val = tl.load(os_ptr + (t_off[:, None] * HS + h) * V + v_off[None, :], mask=mask, other=0.0)
    else:
        hr = h - HS
        val = tl.load(or_ptr + (t_off[:, None] * HR + hr) * V + v_off[None, :], mask=mask, other=0.0)
    tl.store(out_ptr + (t_off[:, None] * H + h) * V + v_off[None, :], val.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fused_concat_heads_bwd_kernel(
    dout_ptr,
    dos_ptr,
    dor_ptr,
    total_tokens,
    H: tl.constexpr,
    HS: tl.constexpr,
    HR: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Split [B, T, H, V] output gradient into contiguous shared [B, T, HS, V] and routed [B, T, HR, V]."""
    pid_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    t_off = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    valid_t = t_off < total_tokens
    v_off = tl.arange(0, BV)
    valid_v = v_off < V
    mask = valid_t[:, None] & valid_v[None, :]
    val = tl.load(dout_ptr + (t_off[:, None] * H + h) * V + v_off[None, :], mask=mask, other=0.0)
    if h < HS:
        tl.store(dos_ptr + (t_off[:, None] * HS + h) * V + v_off[None, :], val.to(dos_ptr.dtype.element_ty), mask=mask)
    else:
        hr = h - HS
        tl.store(dor_ptr + (t_off[:, None] * HR + hr) * V + v_off[None, :], val.to(dor_ptr.dtype.element_ty), mask=mask)


_MODE_MAP = {"softmax_top1": 0, "selected_sigmoid": 1, "softmax_calibrated": 2, "neg_eig_top1": 3}


class _FusedRouterDecayBetaFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        raw_logits: torch.Tensor,
        a_raw: torch.Tensor | None,
        b_raw: torch.Tensor,
        A_log: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        router_bias: torch.Tensor,
        pending_counts: torch.Tensor,
        gate_mode_id: int,
        gate_scale: float,
        use_bias: bool,
        record_counts: bool,
    ):
        batch, length, num_experts = raw_logits.shape
        heads = b_raw.shape[-1]
        total = batch * length
        device = raw_logits.device
        compute_decay = a_raw is not None

        raw_c = raw_logits.contiguous()
        b_c = b_raw.contiguous()
        a_c = a_raw.contiguous() if compute_decay else b_c
        A_c = A_log.float().contiguous() if compute_decay else router_bias
        dt_c = dt_bias.float().contiguous() if compute_decay else router_bias

        write_idx = torch.empty((batch, length), device=device, dtype=torch.int32)
        write_gate = torch.empty((batch, length), device=device, dtype=torch.float32)
        log_decay = torch.empty((batch, length, heads), device=device, dtype=torch.float32) if compute_decay else torch.empty(0, device=device, dtype=torch.float32)
        beta_eff = torch.empty((batch, length, heads), device=device, dtype=torch.float32)

        be = max(16, triton.next_power_of_2(num_experts))
        bh = max(8, triton.next_power_of_2(heads))
        block_n = 64
        _fused_router_decay_beta_fwd_kernel[(triton.cdiv(total, block_n),)](
            raw_c,
            a_c,
            b_c,
            A_c,
            dt_c,
            router_bias,
            pending_counts,
            write_idx,
            write_gate,
            log_decay if compute_decay else beta_eff,
            beta_eff,
            total,
            E=num_experts,
            H=heads,
            BE=be,
            BH=bh,
            BLOCK_N=block_n,
            GATE_MODE=gate_mode_id,
            GATE_SCALE=gate_scale,
            USE_BIAS=use_bias,
            RECORD_COUNTS=record_counts,
            COMPUTE_DECAY=compute_decay,
            num_warps=4,
        )
        ctx.save_for_backward(raw_c, a_c, b_c, A_c, dt_c, write_idx, write_gate)
        ctx.gate_mode_id = gate_mode_id
        ctx.gate_scale = gate_scale
        ctx.compute_decay = compute_decay
        ctx.a_dtype = a_raw.dtype if compute_decay else b_raw.dtype
        ctx.A_dtype = A_log.dtype if compute_decay else torch.float32
        ctx.dt_dtype = dt_bias.dtype if compute_decay else torch.float32
        ctx.mark_non_differentiable(write_idx)
        return write_idx, write_gate, (log_decay if compute_decay else None), beta_eff

    @staticmethod
    def backward(ctx, grad_write_idx, grad_write_gate, grad_log_decay, grad_beta_eff):
        del grad_write_idx
        raw_c, a_c, b_c, A_c, dt_c, write_idx, write_gate = ctx.saved_tensors
        batch, length, num_experts = raw_c.shape
        heads = b_c.shape[-1]
        total = batch * length
        device = raw_c.device
        compute_decay = ctx.compute_decay
        has_ext_wg = grad_write_gate is not None

        d_raw = torch.empty_like(raw_c)
        d_b = torch.empty_like(b_c)
        if compute_decay:
            d_a = torch.empty((batch, length, heads), device=device, dtype=ctx.a_dtype)
            d_A = torch.zeros(heads, device=device, dtype=torch.float32)
            d_dt = torch.zeros(heads, device=device, dtype=torch.float32)
            dg_arg = grad_log_decay.contiguous() if grad_log_decay is not None else torch.zeros((batch, length, heads), device=device, dtype=torch.float32)
        else:
            d_a = d_b
            d_A = torch.empty(0, device=device, dtype=torch.float32)
            d_dt = torch.empty(0, device=device, dtype=torch.float32)
            dg_arg = b_c
        db_arg = grad_beta_eff.contiguous() if grad_beta_eff is not None else torch.zeros((batch, length, heads), device=device, dtype=torch.float32)
        dwg_arg = grad_write_gate.contiguous() if has_ext_wg else write_gate

        be = max(16, triton.next_power_of_2(num_experts))
        bh = max(8, triton.next_power_of_2(heads))
        block_n = 64
        _fused_router_decay_beta_bwd_kernel[(triton.cdiv(total, block_n),)](
            dg_arg,
            db_arg,
            dwg_arg,
            raw_c,
            a_c,
            b_c,
            A_c,
            dt_c,
            write_idx,
            write_gate,
            d_raw,
            d_a,
            d_b,
            d_A,
            d_dt,
            total,
            E=num_experts,
            H=heads,
            BE=be,
            BH=bh,
            BLOCK_N=block_n,
            GATE_MODE=ctx.gate_mode_id,
            GATE_SCALE=ctx.gate_scale,
            COMPUTE_DECAY=compute_decay,
            HAS_EXT_WG=has_ext_wg,
            num_warps=4,
        )
        return (
            d_raw,
            d_a if compute_decay else None,
            d_b,
            d_A.to(ctx.A_dtype) if compute_decay else None,
            d_dt.to(ctx.dt_dtype) if compute_decay else None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedTop2ReadFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        raw_logits: torch.Tensor,
        write_idx: torch.Tensor | None,
        router_bias: torch.Tensor,
        use_bias: bool,
        include_write: bool,
    ):
        batch, length, num_experts = raw_logits.shape
        total = batch * length
        device = raw_logits.device
        raw_c = raw_logits.contiguous()
        w_arg = write_idx.contiguous() if (include_write and write_idx is not None) else router_bias
        read_idx = torch.empty((batch, length, 2), device=device, dtype=torch.int32)
        read_weight = torch.empty((batch, length, 2), device=device, dtype=torch.float32)
        be = max(16, triton.next_power_of_2(num_experts))
        block_n = 64
        _fused_top2_read_fwd_kernel[(triton.cdiv(total, block_n),)](
            raw_c,
            w_arg,
            router_bias,
            read_idx,
            read_weight,
            total,
            E=num_experts,
            BE=be,
            BLOCK_N=block_n,
            USE_BIAS=use_bias,
            INCLUDE_WRITE=include_write and (write_idx is not None),
            num_warps=4,
        )
        ctx.save_for_backward(read_idx, read_weight)
        ctx.num_experts = num_experts
        ctx.raw_dtype = raw_c.dtype
        ctx.mark_non_differentiable(read_idx)
        return read_idx, read_weight

    @staticmethod
    def backward(ctx, grad_read_idx, grad_read_weight):
        del grad_read_idx
        read_idx, read_weight = ctx.saved_tensors
        batch, length, _ = read_idx.shape
        total = batch * length
        num_experts = ctx.num_experts
        d_raw = torch.empty((batch, length, num_experts), device=read_idx.device, dtype=ctx.raw_dtype)
        be = max(16, triton.next_power_of_2(num_experts))
        block_n = 64
        _fused_top2_read_bwd_kernel[(triton.cdiv(total, block_n),)](
            grad_read_weight.contiguous(),
            read_idx,
            read_weight,
            d_raw,
            total,
            E=num_experts,
            BE=be,
            BLOCK_N=block_n,
            num_warps=4,
        )
        return d_raw, None, None, None, None


class _FusedQKL2NormMeanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, eps: float, compute_mean: bool):
        batch, length, heads, key_dim = q.shape
        total = batch * length
        device = q.device
        if q.stride(3) == 1 and q.stride(2) == key_dim and (batch == 1 or q.stride(0) == length * q.stride(1)):
            q_c, sqt = q, int(q.stride(1))
        else:
            q_c, sqt = q.contiguous(), heads * key_dim
        if k.stride(3) == 1 and k.stride(2) == key_dim and (batch == 1 or k.stride(0) == length * k.stride(1)):
            k_c, skt = k, int(k.stride(1))
        else:
            k_c, skt = k.contiguous(), heads * key_dim
        q_n = torch.empty((batch, length, heads, key_dim), device=device, dtype=q.dtype)
        k_n = torch.empty((batch, length, heads, key_dim), device=device, dtype=k.dtype)
        q_rstd = torch.empty((batch, length, heads), device=device, dtype=torch.float32)
        k_rstd = torch.empty((batch, length, heads), device=device, dtype=torch.float32)
        if compute_mean:
            q_mean = torch.empty((batch, length, key_dim), device=device, dtype=torch.float32)
            k_mean = torch.empty((batch, length, key_dim), device=device, dtype=torch.float32)
        else:
            q_mean = torch.empty(0, device=device, dtype=torch.float32)
            k_mean = torch.empty(0, device=device, dtype=torch.float32)
        bh = max(2, triton.next_power_of_2(heads))
        bk = max(16, triton.next_power_of_2(key_dim))
        _fused_qk_l2norm_mean_fwd_kernel[(total,)](
            q_c,
            k_c,
            q_n,
            k_n,
            q_rstd,
            k_rstd,
            q_mean if compute_mean else q_rstd,
            k_mean if compute_mean else k_rstd,
            sqt,
            skt,
            float(eps),
            H=heads,
            K=key_dim,
            BH=bh,
            BK=bk,
            COMPUTE_MEAN=compute_mean,
            num_warps=4,
        )
        ctx.save_for_backward(q_n, q_rstd, k_n, k_rstd)
        ctx.q_dtype = q_c.dtype
        ctx.k_dtype = k_c.dtype
        return q_n, k_n, q_mean, k_mean

    @staticmethod
    def backward(ctx, dq_n, dk_n, dq_mean, dk_mean):
        q_n, q_rstd, k_n, k_rstd = ctx.saved_tensors
        batch, length, heads, key_dim = q_n.shape
        total = batch * length
        dx_q = torch.empty((batch, length, heads, key_dim), device=q_n.device, dtype=ctx.q_dtype)
        dx_k = torch.empty((batch, length, heads, key_dim), device=k_n.device, dtype=ctx.k_dtype)
        has_dq_n = dq_n is not None
        has_dk_n = dk_n is not None
        has_dq_m = dq_mean is not None and dq_mean.numel() > 0
        has_dk_m = dk_mean is not None and dk_mean.numel() > 0
        bh = max(2, triton.next_power_of_2(heads))
        bk = max(16, triton.next_power_of_2(key_dim))
        _fused_qk_l2norm_mean_bwd_kernel[(total,)](
            dq_n.contiguous() if has_dq_n else q_n,
            dk_n.contiguous() if has_dk_n else k_n,
            dq_mean.contiguous() if has_dq_m else q_rstd,
            dk_mean.contiguous() if has_dk_m else k_rstd,
            q_n,
            q_rstd,
            k_n,
            k_rstd,
            dx_q,
            dx_k,
            H=heads,
            K=key_dim,
            BH=bh,
            BK=bk,
            HAS_DQ_N=has_dq_n,
            HAS_DK_N=has_dk_n,
            HAS_DQ_MEAN=has_dq_m,
            HAS_DK_MEAN=has_dk_m,
            num_warps=4,
        )
        return dx_q, dx_k, None, None


class _FusedRowL2NormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float):
        rows, cols = x.shape
        x_c = x.contiguous()
        y = torch.empty((rows, cols), device=x.device, dtype=torch.float32)
        rstd = torch.empty((rows,), device=x.device, dtype=torch.float32)
        be = max(16, triton.next_power_of_2(rows))
        bk = max(16, triton.next_power_of_2(cols))
        _fused_row_l2norm_fwd_kernel[(1,)](
            x_c, y, rstd, float(eps), E=rows, K=cols, BE=be, BK=bk, num_warps=4
        )
        ctx.save_for_backward(y, rstd)
        ctx.x_dtype = x.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        y, rstd = ctx.saved_tensors
        rows, cols = y.shape
        dx = torch.empty((rows, cols), device=y.device, dtype=ctx.x_dtype)
        be = max(16, triton.next_power_of_2(rows))
        bk = max(16, triton.next_power_of_2(cols))
        _fused_row_l2norm_bwd_kernel[(1,)](
            dy.contiguous(), y, rstd, dx, E=rows, K=cols, BE=be, BK=bk, num_warps=4
        )
        return dx, None


class _FusedStaticRoutePrepFn(torch.autograd.Function):
    """Single autograd node for S/B/D: Q/K L2Norm + address norm + logits + router bias + decay + beta + optional Top-2."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        route_keys: torch.Tensor,
        read_route_keys: torch.Tensor | None,
        a_raw: torch.Tensor,
        b_raw: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        expert_dt_bias: torch.Tensor | None,
        router_bias: torch.Tensor,
        pending_counts: torch.Tensor,
        scale: float,
        eps: float,
        gate_mode_id: int,
        gate_scale: float,
        use_bias: bool,
        record_counts: bool,
        compute_read_top2: bool,
    ):
        batch, length, heads, key_dim = q.shape
        num_experts = route_keys.shape[0]
        total = batch * length
        device = q.device
        shared_addr = read_route_keys is None

        if q.stride(3) == 1 and q.stride(2) == key_dim and (batch == 1 or q.stride(0) == length * q.stride(1)):
            q_arg, sqt = q, int(q.stride(1))
        else:
            q_arg, sqt = q.contiguous(), heads * key_dim
        if k.stride(3) == 1 and k.stride(2) == key_dim and (batch == 1 or k.stride(0) == length * k.stride(1)):
            k_arg, skt = k, int(k.stride(1))
        else:
            k_arg, skt = k.contiguous(), heads * key_dim

        be = max(16, triton.next_power_of_2(num_experts))
        bh = max(2, triton.next_power_of_2(heads))
        bk = max(16, triton.next_power_of_2(key_dim))

        c_w = torch.empty((num_experts, key_dim), device=device, dtype=torch.float32)
        c_w_rstd = torch.empty((num_experts,), device=device, dtype=torch.float32)
        _fused_row_l2norm_fwd_kernel[(1,)](
            route_keys.contiguous(), c_w, c_w_rstd, 1e-12, E=num_experts, K=key_dim, BE=be, BK=bk, num_warps=4
        )
        if not shared_addr:
            c_r = torch.empty((num_experts, key_dim), device=device, dtype=torch.float32)
            c_r_rstd = torch.empty((num_experts,), device=device, dtype=torch.float32)
            _fused_row_l2norm_fwd_kernel[(1,)](
                read_route_keys.contiguous(), c_r, c_r_rstd, 1e-12, E=num_experts, K=key_dim, BE=be, BK=bk, num_warps=4
            )
        else:
            c_r = c_w
            c_r_rstd = c_w_rstd

        a_c = a_raw.contiguous()
        b_c = b_raw.contiguous()
        A_c = A_log.float().contiguous()
        dt_c = dt_bias.float().contiguous()
        has_expert_dt = expert_dt_bias is not None
        edt_c = expert_dt_bias.float().contiguous() if has_expert_dt else dt_c

        q_n = torch.empty((batch, length, heads, key_dim), device=device, dtype=q.dtype)
        k_n = torch.empty((batch, length, heads, key_dim), device=device, dtype=k.dtype)
        q_rstd = torch.empty((batch, length, heads), device=device, dtype=torch.float32)
        k_rstd = torch.empty((batch, length, heads), device=device, dtype=torch.float32)
        k_mean = torch.empty((batch, length, key_dim), device=device, dtype=torch.float32)
        q_mean = torch.empty((batch, length, key_dim), device=device, dtype=torch.float32) if compute_read_top2 else torch.empty(0, device=device, dtype=torch.float32)
        w_logits = torch.empty((batch, length, num_experts), device=device, dtype=torch.float32)
        write_idx = torch.empty((batch, length), device=device, dtype=torch.int32)
        write_gate = torch.empty((batch, length), device=device, dtype=torch.float32)
        log_decay = torch.empty((batch, length, heads), device=device, dtype=torch.float32)
        beta_eff = torch.empty((batch, length, heads), device=device, dtype=torch.float32)
        if compute_read_top2:
            read_idx = torch.empty((batch, length, 2), device=device, dtype=torch.int32)
            read_weight = torch.empty((batch, length, 2), device=device, dtype=torch.float32)
        else:
            read_idx = torch.empty(0, device=device, dtype=torch.int32)
            read_weight = torch.empty(0, device=device, dtype=torch.float32)

        block_t = 16
        _mega_static_route_prep_fwd_kernel[(triton.cdiv(total, block_t),)](
            q_arg,
            k_arg,
            c_w,
            c_r,
            a_c,
            b_c,
            A_c,
            dt_c,
            edt_c,
            router_bias,
            pending_counts,
            q_n,
            k_n,
            q_rstd,
            k_rstd,
            q_mean if compute_read_top2 else k_mean,
            k_mean,
            w_logits,
            write_idx,
            write_gate,
            log_decay,
            beta_eff,
            read_idx if compute_read_top2 else write_idx,
            read_weight if compute_read_top2 else write_gate,
            sqt,
            skt,
            total,
            float(scale),
            float(eps),
            E=num_experts,
            H=heads,
            K=key_dim,
            BE=be,
            BH=bh,
            BK=bk,
            BLOCK_T=block_t,
            GATE_MODE=gate_mode_id,
            GATE_SCALE=gate_scale,
            USE_BIAS=use_bias,
            RECORD_COUNTS=record_counts,
            COMPUTE_READ_TOP2=compute_read_top2,
            SHARED_ADDR=shared_addr,
            HAS_EXPERT_DT=has_expert_dt,
            num_warps=4,
        )
        ctx.save_for_backward(
            q_n, q_rstd, k_n, k_rstd, q_mean, k_mean,
            c_w, c_w_rstd, c_r, c_r_rstd,
            w_logits, a_c, b_c, A_c, dt_c, edt_c,
            write_idx, write_gate, read_idx, read_weight,
        )
        ctx.scale = float(scale)
        ctx.gate_mode_id = gate_mode_id
        ctx.gate_scale = gate_scale
        ctx.compute_read_top2 = compute_read_top2
        ctx.shared_addr = shared_addr
        ctx.has_expert_dt = has_expert_dt
        ctx.q_dtype = q.dtype
        ctx.k_dtype = k.dtype
        ctx.rk_dtype = route_keys.dtype
        ctx.rrk_dtype = route_keys.dtype if shared_addr else read_route_keys.dtype
        ctx.a_dtype = a_raw.dtype
        ctx.b_dtype = b_raw.dtype
        ctx.A_dtype = A_log.dtype
        ctx.dt_dtype = dt_bias.dtype
        ctx.edt_dtype = expert_dt_bias.dtype if has_expert_dt else torch.float32
        ctx.mark_non_differentiable(write_idx, read_idx)
        return q_n, k_n, c_w, write_idx, write_gate, log_decay, beta_eff, read_idx, read_weight

    @staticmethod
    def backward(ctx, dq_n, dk_n, dc_w_ext, _dwidx, d_wg_ext, d_lg, d_be, _dridx, d_rw):
        (
            q_n, q_rstd, k_n, k_rstd, q_mean, k_mean,
            c_w, c_w_rstd, c_r, c_r_rstd,
            w_logits, a_c, b_c, A_c, dt_c, edt_c,
            write_idx, write_gate, read_idx, read_weight,
        ) = ctx.saved_tensors
        batch, length, heads, key_dim = q_n.shape
        num_experts = c_w.shape[0]
        total = batch * length
        device = q_n.device
        be = max(16, triton.next_power_of_2(num_experts))
        bh = max(2, triton.next_power_of_2(heads))
        bk = max(16, triton.next_power_of_2(key_dim))

        has_dq_n = dq_n is not None
        has_dk_n = dk_n is not None
        has_dlg = d_lg is not None
        has_dbe = d_be is not None
        has_ext_wg = d_wg_ext is not None
        has_top2 = ctx.compute_read_top2 and d_rw is not None and d_rw.numel() > 0

        dx_q = torch.empty((batch, length, heads, key_dim), device=device, dtype=ctx.q_dtype)
        dx_k = torch.empty((batch, length, heads, key_dim), device=device, dtype=ctx.k_dtype)
        d_a = torch.empty((batch, length, heads), device=device, dtype=ctx.a_dtype)
        d_b = torch.empty((batch, length, heads), device=device, dtype=ctx.b_dtype)
        d_A = torch.zeros((heads,), device=device, dtype=torch.float32)
        d_dt = torch.zeros((heads,), device=device, dtype=torch.float32)
        d_edt = torch.zeros((heads, num_experts), device=device, dtype=torch.float32) if ctx.has_expert_dt else d_dt
        d_wl = torch.empty((batch, length, num_experts), device=device, dtype=torch.float32)
        d_rl = torch.empty((batch, length, num_experts), device=device, dtype=torch.float32) if has_top2 else d_wl

        block_t = 16
        _mega_static_route_prep_bwd_kernel[(triton.cdiv(total, block_t),)](
            dq_n.contiguous() if has_dq_n else q_n,
            dk_n.contiguous() if has_dk_n else k_n,
            d_lg.contiguous() if has_dlg else a_c,
            d_be.contiguous() if has_dbe else b_c,
            d_wg_ext.contiguous() if has_ext_wg else write_gate,
            d_rw.contiguous() if has_top2 else write_gate,
            q_n, q_rstd, k_n, k_rstd,
            c_w, c_r, w_logits, a_c, b_c, A_c, dt_c, edt_c,
            write_idx, write_gate,
            read_idx if has_top2 else write_idx,
            read_weight if has_top2 else write_gate,
            dx_q, dx_k, d_a, d_b, d_A, d_dt, d_edt, d_wl, d_rl,
            total,
            ctx.scale,
            E=num_experts, H=heads, K=key_dim, BE=be, BH=bh, BK=bk, BLOCK_T=block_t,
            GATE_MODE=ctx.gate_mode_id, GATE_SCALE=ctx.gate_scale,
            HAS_DQ_N=has_dq_n, HAS_DK_N=has_dk_n,
            HAS_DLG=has_dlg, HAS_DBE=has_dbe, HAS_EXT_WG=has_ext_wg,
            COMPUTE_READ_TOP2=has_top2, SHARED_ADDR=ctx.shared_addr,
            HAS_EXPERT_DT=ctx.has_expert_dt,
            num_warps=4,
        )
        d_c_w = torch.matmul(d_wl.reshape(-1, num_experts).t(), k_mean.reshape(-1, key_dim)) * ctx.scale
        if dc_w_ext is not None:
            d_c_w = d_c_w + dc_w_ext.float()
        d_read_rk = None
        if has_top2:
            d_c_r = torch.matmul(d_rl.reshape(-1, num_experts).t(), q_mean.reshape(-1, key_dim)) * ctx.scale
            if ctx.shared_addr:
                d_c_w = d_c_w + d_c_r
            else:
                d_read_rk = torch.empty((num_experts, key_dim), device=device, dtype=ctx.rrk_dtype)
                _fused_row_l2norm_bwd_kernel[(1,)](
                    d_c_r.contiguous(), c_r, c_r_rstd, d_read_rk, E=num_experts, K=key_dim, BE=be, BK=bk, num_warps=4
                )
        d_rk = torch.empty((num_experts, key_dim), device=device, dtype=ctx.rk_dtype)
        _fused_row_l2norm_bwd_kernel[(1,)](
            d_c_w.contiguous(), c_w, c_w_rstd, d_rk, E=num_experts, K=key_dim, BE=be, BK=bk, num_warps=4
        )
        return (
            dx_q, dx_k, d_rk, d_read_rk, d_a, d_b,
            d_A.to(ctx.A_dtype), d_dt.to(ctx.dt_dtype),
            d_edt.to(ctx.edt_dtype) if ctx.has_expert_dt else None,
            None, None, None, None, None, None, None, None, None,
        )


def fused_static_route_prep(
    q: torch.Tensor,
    k: torch.Tensor,
    route_keys: torch.Tensor,
    read_route_keys: torch.Tensor | None,
    a_raw: torch.Tensor,
    b_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    router_bias: torch.Tensor,
    pending_counts: torch.Tensor,
    *,
    scale: float,
    eps: float = 1e-6,
    write_gate_mode: str = "softmax_top1",
    write_gate_scale: float = 1.0,
    use_bias: bool = True,
    record_counts: bool = False,
    compute_read_top2: bool = True,
    expert_dt_bias: torch.Tensor | None = None,
):
    mode_id = _MODE_MAP[write_gate_mode]
    return _FusedStaticRoutePrepFn.apply(
        q, k, route_keys, read_route_keys,
        a_raw, b_raw, A_log, dt_bias, expert_dt_bias, router_bias, pending_counts,
        float(scale), float(eps), mode_id, float(write_gate_scale),
        bool(use_bias), bool(record_counts), bool(compute_read_top2),
    )


def fused_dyn_score_top2_fwd(
    base_mean: torch.Tensor,
    dynamic_raw: torch.Tensor,
    gamma: torch.Tensor,
    *,
    scale: float,
    rms_norm_dynamic: bool,
    compute_top2: bool = True,
    written_mask: torch.Tensor | None = None,
    read_topk: int = 2,
    adaptive_k: bool = False,
    adaptive_k_mode: str | None = None,
    adaptive_k_min: int = 2,
    adaptive_k_tau: float = 0.75,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused (base_mean, dynamic_raw, gamma) -> (dyn_inv_rms, dyn_mean, scores, read_idx, read_weight)."""
    batch, length, heads, num_experts = dynamic_raw.shape
    total = batch * length
    device = dynamic_raw.device
    gamma_is_3d = gamma.ndim == 3 and gamma.shape == (batch, length, heads)
    gamma_c = gamma.float().contiguous()
    inv_rms = torch.empty((batch, length, heads), device=device, dtype=torch.float32) if rms_norm_dynamic else torch.empty(0, device=device, dtype=torch.float32)
    dyn_mean = torch.empty((batch, length, num_experts), device=device, dtype=torch.float32)
    scores = torch.empty((batch, length, num_experts), device=device, dtype=torch.float32)
    kr = int(read_topk)
    read_idx = torch.empty((batch, length, kr), device=device, dtype=torch.int32) if compute_top2 else None
    read_weight = torch.empty((batch, length, kr), device=device, dtype=torch.float32) if compute_top2 else None
    bh = max(2, triton.next_power_of_2(heads))
    be = max(16, triton.next_power_of_2(num_experts))
    bkr = max(2, triton.next_power_of_2(kr))
    block_t = 32
    has_wm = written_mask is not None
    wm_arg = (
        (written_mask.contiguous().view(torch.int8) if written_mask.dtype == torch.bool else written_mask.to(torch.int8).contiguous())
        if has_wm
        else dyn_mean
    )
    if adaptive_k_mode is None:
        ak_mode_id = 1 if adaptive_k else 0
    elif adaptive_k_mode == "none":
        ak_mode_id = 0
    elif adaptive_k_mode == "nucleus":
        ak_mode_id = 1
    elif adaptive_k_mode == "sparsemax":
        ak_mode_id = 2
    elif adaptive_k_mode == "entmax15":
        ak_mode_id = 3
    elif adaptive_k_mode == "softmax_scaled":
        ak_mode_id = 4
    else:
        raise ValueError(f"Unsupported adaptive_k_mode: {adaptive_k_mode}")
    _fused_dyn_score_top2_fwd_kernel[(triton.cdiv(total, block_t),)](
        base_mean.float().contiguous(),
        dynamic_raw.float().contiguous(),
        gamma_c,
        wm_arg,
        inv_rms if rms_norm_dynamic else dyn_mean,
        dyn_mean,
        scores,
        read_idx if compute_top2 else dyn_mean,
        read_weight if compute_top2 else dyn_mean,
        float(scale),
        float(adaptive_k_tau),
        total,
        H=heads, E=num_experts, KR=kr, BH=bh, BE=be, BKR=bkr, BLOCK_T=block_t,
        RMS_NORM=rms_norm_dynamic,
        GAMMA_IS_3D=gamma_is_3d,
        COMPUTE_TOP2=compute_top2,
        HAS_WRITTEN_MASK=has_wm,
        ADAPTIVE_K_MODE=ak_mode_id,
        K_MIN=max(1, min(int(adaptive_k_min), kr)),
        num_warps=4,
    )
    return inv_rms, dyn_mean, scores, read_idx, read_weight


def fused_dyn_score_top2_bwd(
    d_rw: torch.Tensor | None,
    read_idx: torch.Tensor,
    read_weight: torch.Tensor,
    d_scores_ext: torch.Tensor | None,
    d_static_ext: torch.Tensor | None,
    d_dyn_mean_ext: torch.Tensor | None,
    dynamic_raw: torch.Tensor,
    dyn_inv_rms: torch.Tensor,
    gamma: torch.Tensor,
    *,
    scale: float,
    rms_norm_dynamic: bool,
    written_mask: torch.Tensor | None = None,
    adaptive_k_mode: str = "none",
    adaptive_k_tau: float = 0.75,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused backward for fused_dyn_score_top2_fwd -> (d_base_mean, d_dyn_raw, d_gamma)."""
    batch, length, heads, num_experts = dynamic_raw.shape
    total = batch * length
    device = dynamic_raw.device
    gamma_is_3d = gamma.ndim == 3 and gamma.shape == (batch, length, heads)
    gamma_c = gamma.float().contiguous()
    d_base_mean = torch.empty((batch, length, num_experts), device=device, dtype=torch.float32)
    d_dyn_raw = torch.empty((batch, length, heads, num_experts), device=device, dtype=torch.float32)
    d_gamma = torch.empty((batch, length, heads), device=device, dtype=torch.float32) if gamma_is_3d else torch.zeros((heads,), device=device, dtype=torch.float32)
    has_drw = d_rw is not None
    has_dscores = d_scores_ext is not None
    has_dstatic = d_static_ext is not None
    has_ddyn_m = d_dyn_mean_ext is not None
    kr = int(read_idx.shape[-1])
    bh = max(2, triton.next_power_of_2(heads))
    be = max(16, triton.next_power_of_2(num_experts))
    bkr = max(2, triton.next_power_of_2(kr))
    block_t = 32
    has_wm = written_mask is not None
    wm_arg = (
        (written_mask.contiguous().view(torch.int8) if written_mask.dtype == torch.bool else written_mask.to(torch.int8).contiguous())
        if has_wm
        else d_base_mean
    )
    if adaptive_k_mode == "none":
        ak_mode_id = 0
    elif adaptive_k_mode == "nucleus":
        ak_mode_id = 1
    elif adaptive_k_mode == "sparsemax":
        ak_mode_id = 2
    elif adaptive_k_mode == "entmax15":
        ak_mode_id = 3
    elif adaptive_k_mode == "softmax_scaled":
        ak_mode_id = 4
    else:
        raise ValueError(f"Unsupported adaptive_k_mode: {adaptive_k_mode}")
    _fused_dyn_score_top2_bwd_kernel[(triton.cdiv(total, block_t),)](
        d_rw.float().contiguous() if has_drw else read_weight,
        read_idx.contiguous(),
        read_weight.float().contiguous(),
        d_scores_ext.float().contiguous() if has_dscores else d_base_mean,
        d_static_ext.float().contiguous() if has_dstatic else d_base_mean,
        d_dyn_mean_ext.float().contiguous() if has_ddyn_m else d_base_mean,
        dynamic_raw.float().contiguous(),
        dyn_inv_rms.contiguous() if rms_norm_dynamic else gamma_c,
        gamma_c,
        wm_arg,
        d_base_mean,
        d_dyn_raw,
        d_gamma,
        float(scale),
        float(adaptive_k_tau),
        total,
        H=heads, E=num_experts, KR=kr, BH=bh, BE=be, BKR=bkr, BLOCK_T=block_t,
        RMS_NORM=rms_norm_dynamic,
        GAMMA_IS_3D=gamma_is_3d,
        HAS_DRW=has_drw,
        HAS_DSCORES=has_dscores,
        HAS_DSTATIC=has_dstatic,
        HAS_DDYN_MEAN=has_ddyn_m,
        HAS_WRITTEN_MASK=has_wm,
        ADAPTIVE_K_MODE=ak_mode_id,
        num_warps=4,
    )
    return d_base_mean, d_dyn_raw, d_gamma.to(gamma.dtype)


def fused_qk_l2norm_and_mean(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    eps: float = 1e-6,
    compute_mean: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _FusedQKL2NormMeanFn.apply(q, k, float(eps), bool(compute_mean))


def fused_row_l2norm(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return _FusedRowL2NormFn.apply(x, float(eps))


def fused_router_decay_beta(
    raw_logits: torch.Tensor,
    a_raw: torch.Tensor | None,
    b_raw: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    router_bias: torch.Tensor,
    pending_counts: torch.Tensor,
    *,
    write_gate_mode: str = "softmax_top1",
    write_gate_scale: float = 1.0,
    use_bias: bool = True,
    record_counts: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    mode_id = _MODE_MAP[write_gate_mode]
    return _FusedRouterDecayBetaFn.apply(
        raw_logits,
        a_raw,
        b_raw,
        A_log,
        dt_bias,
        router_bias,
        pending_counts,
        mode_id,
        float(write_gate_scale),
        bool(use_bias),
        bool(record_counts),
    )


def fused_top2_read_weight(
    raw_logits: torch.Tensor,
    write_idx: torch.Tensor | None,
    router_bias: torch.Tensor,
    *,
    use_bias: bool = False,
    include_write: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedTop2ReadFn.apply(raw_logits, write_idx, router_bias, bool(use_bias), bool(include_write))


class _FusedSplitQKVABHeadsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        a_raw: torch.Tensor,
        b_raw: torch.Tensor,
        num_shared_heads: int,
        num_heads: int,
        head_dim: int,
        head_v_dim: int,
        norm_shared_qk_beta: bool,
    ):
        qkv_c = qkv.contiguous()
        a_c = a_raw.contiguous()
        b_c = b_raw.contiguous()
        batch, length, _ = qkv_c.shape
        total = batch * length
        hs = num_shared_heads
        hr = num_heads - hs
        device = qkv_c.device
        q_s = torch.empty((batch, length, hs, head_dim), device=device, dtype=qkv_c.dtype)
        k_s = torch.empty((batch, length, hs, head_dim), device=device, dtype=qkv_c.dtype)
        v_s = torch.empty((batch, length, hs, head_v_dim), device=device, dtype=qkv_c.dtype)
        a_s = torch.empty((batch, length, hs), device=device, dtype=a_c.dtype)
        b_s = torch.empty((batch, length, hs), device=device, dtype=torch.float32 if norm_shared_qk_beta else b_c.dtype)
        qs_rstd = torch.empty((batch, length, hs), device=device, dtype=torch.float32) if norm_shared_qk_beta else torch.empty(0, device=device, dtype=torch.float32)
        ks_rstd = torch.empty((batch, length, hs), device=device, dtype=torch.float32) if norm_shared_qk_beta else torch.empty(0, device=device, dtype=torch.float32)
        q_r = torch.empty((batch, length, hr, head_dim), device=device, dtype=qkv_c.dtype)
        k_r = torch.empty((batch, length, hr, head_dim), device=device, dtype=qkv_c.dtype)
        v_r = torch.empty((batch, length, hr, head_v_dim), device=device, dtype=qkv_c.dtype)
        a_r = torch.empty((batch, length, hr), device=device, dtype=a_c.dtype)
        b_r = torch.empty((batch, length, hr), device=device, dtype=b_c.dtype)
        bk = max(16, triton.next_power_of_2(head_dim))
        bv = max(16, triton.next_power_of_2(head_v_dim))
        block_t = 16
        _fused_split_qkvab_heads_fwd_kernel[(triton.cdiv(total, block_t), num_heads)](
            qkv_c, a_c, b_c,
            q_s, k_s, v_s, a_s, b_s,
            qs_rstd if norm_shared_qk_beta else a_s,
            ks_rstd if norm_shared_qk_beta else a_s,
            q_r, k_r, v_r, a_r, b_r,
            total,
            H=num_heads, HS=hs, HR=hr, K=head_dim, V=head_v_dim, BK=bk, BV=bv, BLOCK_T=block_t,
            NORM_SHARED_QK_BETA=norm_shared_qk_beta,
            num_warps=4,
        )
        if norm_shared_qk_beta:
            ctx.save_for_backward(q_s, k_s, qs_rstd, ks_rstd, b_s)
        ctx.meta = (batch, length, num_shared_heads, num_heads, head_dim, head_v_dim, qkv_c.dtype, a_c.dtype, b_c.dtype, device, norm_shared_qk_beta)
        return q_s, k_s, v_s, a_s, b_s, q_r, k_r, v_r, a_r, b_r

    @staticmethod
    def backward(ctx, dqs, dks, dvs, das, dbs, dqr, dkr, dvr, dar, dbr):
        batch, length, hs, num_heads, head_dim, head_v_dim, qkv_dt, a_dt, b_dt, device, norm_shared_qk_beta = ctx.meta
        hr = num_heads - hs
        total = batch * length
        def _c(t, shape, dt):
            return torch.zeros(shape, device=device, dtype=dt) if t is None else t.contiguous()
        if norm_shared_qk_beta:
            q_s, k_s, qs_rstd, ks_rstd, b_s = ctx.saved_tensors
        else:
            q_s = k_s = qs_rstd = ks_rstd = b_s = _c(das, (batch, length, hs), a_dt)
        dqkv = torch.empty((batch, length, 2 * num_heads * head_dim + num_heads * head_v_dim), device=device, dtype=qkv_dt)
        da = torch.empty((batch, length, num_heads), device=device, dtype=a_dt)
        db = torch.empty((batch, length, num_heads), device=device, dtype=b_dt)
        bk = max(16, triton.next_power_of_2(head_dim))
        bv = max(16, triton.next_power_of_2(head_v_dim))
        block_t = 16
        _fused_split_qkvab_heads_bwd_kernel[(triton.cdiv(total, block_t), num_heads)](
            _c(dqs, (batch, length, hs, head_dim), qkv_dt),
            _c(dks, (batch, length, hs, head_dim), qkv_dt),
            _c(dvs, (batch, length, hs, head_v_dim), qkv_dt),
            _c(das, (batch, length, hs), a_dt),
            _c(dbs, (batch, length, hs), torch.float32 if norm_shared_qk_beta else b_dt),
            q_s, k_s, qs_rstd, ks_rstd, b_s,
            _c(dqr, (batch, length, hr, head_dim), qkv_dt),
            _c(dkr, (batch, length, hr, head_dim), qkv_dt),
            _c(dvr, (batch, length, hr, head_v_dim), qkv_dt),
            _c(dar, (batch, length, hr), a_dt),
            _c(dbr, (batch, length, hr), b_dt),
            dqkv, da, db,
            total,
            H=num_heads, HS=hs, HR=hr, K=head_dim, V=head_v_dim, BK=bk, BV=bv, BLOCK_T=block_t,
            NORM_SHARED_QK_BETA=norm_shared_qk_beta,
            num_warps=4,
        )
        return dqkv, da, db, None, None, None, None, None


class _FusedConcatHeadsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o_shared: torch.Tensor, o_routed: torch.Tensor):
        os_c = o_shared.contiguous()
        or_c = o_routed.contiguous()
        batch, length, hs, v_dim = os_c.shape
        hr = or_c.shape[2]
        num_heads = hs + hr
        total = batch * length
        out_dt = torch.promote_types(os_c.dtype, or_c.dtype)
        out = torch.empty((batch, length, num_heads, v_dim), device=os_c.device, dtype=out_dt)
        bv = max(16, triton.next_power_of_2(v_dim))
        block_t = 16
        _fused_concat_heads_fwd_kernel[(triton.cdiv(total, block_t), num_heads)](
            os_c, or_c, out,
            total,
            H=num_heads, HS=hs, HR=hr, V=v_dim, BV=bv, BLOCK_T=block_t,
            num_warps=4,
        )
        ctx.meta = (batch, length, hs, hr, v_dim, os_c.dtype, or_c.dtype)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        batch, length, hs, hr, v_dim, os_dt, or_dt = ctx.meta
        num_heads = hs + hr
        total = batch * length
        go_c = grad_out.contiguous()
        dos = torch.empty((batch, length, hs, v_dim), device=go_c.device, dtype=os_dt)
        dor = torch.empty((batch, length, hr, v_dim), device=go_c.device, dtype=or_dt)
        bv = max(16, triton.next_power_of_2(v_dim))
        block_t = 16
        _fused_concat_heads_bwd_kernel[(triton.cdiv(total, block_t), num_heads)](
            go_c, dos, dor,
            total,
            H=num_heads, HS=hs, HR=hr, V=v_dim, BV=bv, BLOCK_T=block_t,
            num_warps=4,
        )
        return dos, dor


def fused_split_qkvab_heads(
    qkv: torch.Tensor,
    a_raw: torch.Tensor,
    b_raw: torch.Tensor,
    *,
    num_shared_heads: int,
    num_heads: int,
    head_dim: int,
    head_v_dim: int,
    norm_shared_qk_beta: bool = True,
):
    """Split packed QKV + (a, b) into contiguous shared and routed head tensors in 1 Triton kernel."""
    return _FusedSplitQKVABHeadsFn.apply(
        qkv, a_raw, b_raw, num_shared_heads, num_heads, head_dim, head_v_dim, bool(norm_shared_qk_beta)
    )


def fused_concat_heads(o_shared: torch.Tensor, o_routed: torch.Tensor) -> torch.Tensor:
    """Concatenate shared and routed head outputs into [B, T, H, V] in 1 Triton kernel."""
    return _FusedConcatHeadsFn.apply(o_shared, o_routed)


if triton is not None:

    @triton.jit
    def _per_head_index_proj_fwd_kernel(
        q_ptr,
        p_ptr,
        m_ptr,
        N,
        H: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
        IS_BF16: tl.constexpr,
    ):
        i_t = tl.program_id(0).to(tl.int64)
        i_h = tl.program_id(1).to(tl.int64)
        o_t = i_t * BLOCK_T + tl.arange(0, BLOCK_T)
        m_t = o_t < N
        o_r = tl.arange(0, BR)
        m_r = o_r < R
        acc = tl.zeros([BLOCK_T, BR], dtype=tl.float32)
        for k0 in range(0, K, BK):
            o_k = k0 + tl.arange(0, BK)
            m_k = o_k < K
            q_blk = tl.load(q_ptr + (o_t[:, None] * H + i_h) * K + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
            p_blk = tl.load(p_ptr + i_h * (K * R) + o_k[:, None] * R + o_r[None, :], mask=m_k[:, None] & m_r[None, :], other=0.0)
            if IS_BF16:
                acc = tl.dot(q_blk.to(tl.bfloat16), p_blk.to(tl.bfloat16), acc=acc)
            else:
                acc = tl.dot(q_blk.to(tl.float32), p_blk.to(tl.float32), acc=acc, input_precision="ieee")
        tl.store(
            m_ptr + (o_t[:, None] * H + i_h) * R + o_r[None, :],
            acc.to(m_ptr.dtype.element_ty),
            mask=m_t[:, None] & m_r[None, :],
        )

    @triton.jit
    def _per_head_index_proj_bwd_dq_kernel(
        dm_ptr,
        p_ptr,
        dq_ptr,
        N,
        H: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
        IS_BF16: tl.constexpr,
    ):
        i_t = tl.program_id(0).to(tl.int64)
        i_h = tl.program_id(1).to(tl.int64)
        o_t = i_t * BLOCK_T + tl.arange(0, BLOCK_T)
        m_t = o_t < N
        o_r = tl.arange(0, BR)
        m_r = o_r < R
        dm_blk = tl.load(dm_ptr + (o_t[:, None] * H + i_h) * R + o_r[None, :], mask=m_t[:, None] & m_r[None, :], other=0.0)
        if IS_BF16:
            dm_blk = dm_blk.to(tl.bfloat16)
        else:
            dm_blk = dm_blk.to(tl.float32)
        for k0 in range(0, K, BK):
            o_k = k0 + tl.arange(0, BK)
            m_k = o_k < K
            p_t_blk = tl.load(p_ptr + i_h * (K * R) + o_k[None, :] * R + o_r[:, None], mask=m_r[:, None] & m_k[None, :], other=0.0)
            if IS_BF16:
                dq_blk = tl.dot(dm_blk, p_t_blk.to(tl.bfloat16))
            else:
                dq_blk = tl.dot(dm_blk, p_t_blk.to(tl.float32), input_precision="ieee")
            tl.store(
                dq_ptr + (o_t[:, None] * H + i_h) * K + o_k[None, :],
                dq_blk.to(dq_ptr.dtype.element_ty),
                mask=m_t[:, None] & m_k[None, :],
            )

    @triton.jit
    def _per_head_index_proj_bwd_dp_kernel(
        q_ptr,
        dm_ptr,
        dp_partial_ptr,
        N,
        t_per_split,
        H: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
        IS_BF16: tl.constexpr,
    ):
        i_s = tl.program_id(0).to(tl.int64)
        i_h = tl.program_id(1).to(tl.int64)
        i_k = tl.program_id(2).to(tl.int64)
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        o_r = tl.arange(0, BR)
        m_r = o_r < R
        t_start = i_s * t_per_split
        t_end = tl.minimum(N, t_start + t_per_split)
        acc = tl.zeros([BK, BR], dtype=tl.float32)
        t0 = t_start
        while t0 < t_end:
            o_t = t0 + tl.arange(0, BLOCK_T)
            m_t = o_t < t_end
            q_t_blk = tl.load(q_ptr + (o_t[None, :] * H + i_h) * K + o_k[:, None], mask=m_k[:, None] & m_t[None, :], other=0.0)
            dm_blk = tl.load(dm_ptr + (o_t[:, None] * H + i_h) * R + o_r[None, :], mask=m_t[:, None] & m_r[None, :], other=0.0)
            if IS_BF16:
                acc = tl.dot(q_t_blk.to(tl.bfloat16), dm_blk.to(tl.bfloat16), acc=acc)
            else:
                acc = tl.dot(q_t_blk.to(tl.float32), dm_blk.to(tl.float32), acc=acc, input_precision="ieee")
            t0 += BLOCK_T
        tl.store(
            dp_partial_ptr + ((i_s * H + i_h) * K + o_k[:, None]) * R + o_r[None, :],
            acc,
            mask=m_k[:, None] & m_r[None, :],
        )


def fused_per_head_index_proj_fwd(q: torch.Tensor, index_proj: torch.Tensor) -> torch.Tensor:
    """Zero-transpose per-head projection [B, T, H, K] x [H, K, R] -> [B, T, H, R]."""
    batch, length, heads, key_dim = q.shape
    index_dim = index_proj.shape[-1]
    if triton is None or (not q.is_cuda) or index_dim > 16:
        return torch.einsum("bthk,hkr->bthr", q, index_proj.to(q.dtype)).contiguous()
    q_c = q.contiguous()
    p_c = index_proj.to(q_c.dtype).contiguous()
    out = torch.empty((batch, length, heads, index_dim), device=q.device, dtype=q_c.dtype)
    total = batch * length
    block_t = 64
    bk = 64
    br = 16
    _per_head_index_proj_fwd_kernel[(triton.cdiv(total, block_t), heads)](
        q_c, p_c, out, total,
        H=heads, K=key_dim, R=index_dim, BLOCK_T=block_t, BK=bk, BR=br,
        IS_BF16=(q_c.dtype == torch.bfloat16),
        num_warps=4,
    )
    return out


def fused_per_head_index_proj_bwd(
    q: torch.Tensor,
    d_m: torch.Tensor,
    index_proj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-transpose backward for fused_per_head_index_proj_fwd -> (d_q_m [FP32], d_index_proj)."""
    batch, length, heads, key_dim = q.shape
    index_dim = index_proj.shape[-1]
    if triton is None or (not q.is_cuda) or index_dim > 16:
        d_p = torch.einsum("bthk,bthr->hkr", q, d_m.to(q.dtype)).to(index_proj.dtype)
        d_q = torch.einsum("bthr,hkr->bthk", d_m.to(q.dtype), index_proj.to(q.dtype)).float()
        return d_q, d_p
    q_c = q.contiguous()
    dm_c = d_m.to(q_c.dtype).contiguous()
    p_c = index_proj.to(q_c.dtype).contiguous()
    total = batch * length
    block_t = 64
    bk = 64
    br = 16
    is_bf16 = q_c.dtype == torch.bfloat16
    d_q = torch.empty((batch, length, heads, key_dim), device=q.device, dtype=q_c.dtype)
    _per_head_index_proj_bwd_dq_kernel[(triton.cdiv(total, block_t), heads)](
        dm_c, p_c, d_q, total,
        H=heads, K=key_dim, R=index_dim, BLOCK_T=block_t, BK=bk, BR=br,
        IS_BF16=is_bf16,
        num_warps=4,
    )
    num_splits = min(32, max(1, triton.cdiv(total, 256)))
    t_per_split = triton.cdiv(triton.cdiv(total, num_splits), block_t) * block_t
    dp_partial = torch.empty((num_splits, heads, key_dim, index_dim), device=q.device, dtype=torch.float32)
    _per_head_index_proj_bwd_dp_kernel[(num_splits, heads, triton.cdiv(key_dim, bk))](
        q_c, dm_c, dp_partial, total, t_per_split,
        H=heads, K=key_dim, R=index_dim, BLOCK_T=block_t, BK=bk, BR=br,
        IS_BF16=is_bf16,
        num_warps=4,
    )
    d_p = dp_partial.sum(dim=0).to(index_proj.dtype)
    return d_q.float(), d_p


if triton is not None:

    @triton.jit
    def _dual_stream_gate_add_fwd_kernel(
        o_dense_ptr,
        o_routed_ptr,
        ep_logits_ptr,
        ep_bias_ptr,
        out_ptr,
        N,
        H: tl.constexpr,
        V: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BV: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        i_t = tl.program_id(0).to(tl.int64)
        i_h = tl.program_id(1).to(tl.int64)
        o_t = i_t * BLOCK_T + tl.arange(0, BLOCK_T)
        m_t = o_t < N
        o_v = tl.arange(0, BV)
        m_v = o_v < V
        logit = tl.load(ep_logits_ptr + o_t * H + i_h, mask=m_t, other=0.0).to(tl.float32)
        if HAS_BIAS:
            bias_h = tl.load(ep_bias_ptr + i_h).to(tl.float32)
            logit = logit + bias_h
        gate = 2.0 * tl.sigmoid(logit)
        base = (o_t[:, None] * H + i_h) * V + o_v[None, :]
        mask = m_t[:, None] & m_v[None, :]
        od = tl.load(o_dense_ptr + base, mask=mask, other=0.0).to(tl.float32)
        or_ = tl.load(o_routed_ptr + base, mask=mask, other=0.0).to(tl.float32)
        out = od + gate[:, None] * or_
        tl.store(out_ptr + base, out, mask=mask)

    @triton.jit
    def _dual_stream_gate_add_bwd_kernel(
        d_out_ptr,
        o_routed_ptr,
        ep_logits_ptr,
        ep_bias_ptr,
        d_routed_ptr,
        d_logits_ptr,
        N,
        H: tl.constexpr,
        V: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BV: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        i_t = tl.program_id(0).to(tl.int64)
        i_h = tl.program_id(1).to(tl.int64)
        o_t = i_t * BLOCK_T + tl.arange(0, BLOCK_T)
        m_t = o_t < N
        o_v = tl.arange(0, BV)
        m_v = o_v < V
        logit = tl.load(ep_logits_ptr + o_t * H + i_h, mask=m_t, other=0.0).to(tl.float32)
        if HAS_BIAS:
            bias_h = tl.load(ep_bias_ptr + i_h).to(tl.float32)
            logit = logit + bias_h
        sig = tl.sigmoid(logit)
        gate = 2.0 * sig
        base = (o_t[:, None] * H + i_h) * V + o_v[None, :]
        mask = m_t[:, None] & m_v[None, :]
        do = tl.load(d_out_ptr + base, mask=mask, other=0.0).to(tl.float32)
        or_ = tl.load(o_routed_ptr + base, mask=mask, other=0.0).to(tl.float32)
        d_or = gate[:, None] * do
        tl.store(d_routed_ptr + base, d_or, mask=mask)
        dot_v = tl.sum(do * or_, axis=1)
        d_logit = dot_v * (2.0 * sig * (1.0 - sig))
        tl.store(d_logits_ptr + o_t * H + i_h, d_logit, mask=m_t)


class _FusedDualStreamGateAddFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        o_dense: torch.Tensor,
        o_routed: torch.Tensor,
        ep_logits: torch.Tensor,
        ep_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, length, heads, head_v = o_dense.shape
        od_c = o_dense.contiguous()
        or_c = o_routed.contiguous()
        el_c = ep_logits.contiguous()
        eb_c = None if ep_bias is None else ep_bias.contiguous()
        out = torch.empty_like(od_c)
        total = batch * length
        block_t = 32
        bv = triton.next_power_of_2(head_v)
        _dual_stream_gate_add_fwd_kernel[(triton.cdiv(total, block_t), heads)](
            od_c,
            or_c,
            el_c,
            eb_c if eb_c is not None else el_c,
            out,
            total,
            H=heads,
            V=head_v,
            BLOCK_T=block_t,
            BV=bv,
            HAS_BIAS=(eb_c is not None),
            num_warps=4,
        )
        ctx.save_for_backward(or_c, el_c, eb_c)
        ctx.has_bias = eb_c is not None
        ctx.logits_dtype = ep_logits.dtype
        ctx.bias_dtype = None if ep_bias is None else ep_bias.dtype
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        or_c, el_c, eb_c = ctx.saved_tensors
        batch, length, heads, head_v = or_c.shape
        do_c = d_out.contiguous()
        d_routed = torch.empty_like(or_c)
        d_logits_f = torch.empty((batch, length, heads), device=or_c.device, dtype=torch.float32)
        total = batch * length
        block_t = 32
        bv = triton.next_power_of_2(head_v)
        _dual_stream_gate_add_bwd_kernel[(triton.cdiv(total, block_t), heads)](
            do_c,
            or_c,
            el_c,
            eb_c if eb_c is not None else el_c,
            d_routed,
            d_logits_f,
            total,
            H=heads,
            V=head_v,
            BLOCK_T=block_t,
            BV=bv,
            HAS_BIAS=ctx.has_bias,
            num_warps=4,
        )
        d_logits = d_logits_f.to(ctx.logits_dtype)
        d_bias = d_logits_f.sum(dim=(0, 1)).to(ctx.bias_dtype) if ctx.has_bias else None
        # Zero-copy gradient for o_dense: d(o_dense + gate * o_routed)/d(o_dense) == d_out
        return do_c, d_routed, d_logits, d_bias


def fused_dual_stream_gate_add(
    o_dense: torch.Tensor,
    o_routed: torch.Tensor,
    ep_logits: torch.Tensor,
    ep_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Dual-Stream SSE-D residual gate: o_dense + 2*sigmoid(ep_logits + ep_bias) * o_routed."""
    if triton is None or (not o_dense.is_cuda) or o_dense.shape[-1] > 256:
        logits_f = ep_logits.float() if ep_bias is None else (ep_logits.float() + ep_bias.float())
        gate = (2.0 * torch.sigmoid(logits_f)).unsqueeze(-1)
        return (o_dense.float() + gate * o_routed.float()).to(o_dense.dtype)
    return _FusedDualStreamGateAddFn.apply(o_dense, o_routed, ep_logits, ep_bias)


__all__ = [
    "fused_router_decay_beta",
    "fused_top2_read_weight",
    "fused_qk_l2norm_and_mean",
    "fused_row_l2norm",
    "fused_static_route_prep",
    "fused_dyn_score_top2_fwd",
    "fused_dyn_score_top2_bwd",
    "fused_per_head_index_proj_fwd",
    "fused_per_head_index_proj_bwd",
    "fused_split_qkvab_heads",
    "fused_concat_heads",
    "fused_dual_stream_gate_add",
]
