# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Specialized Write-Only GDN Transition Backward & Fused Epilogue Unpack.

Eliminates all redundant zero-Q / zero-dO work from generic FLA GDN backward:
1. ``chunk_bwd_dhu_write_only`` propagates chunk-state adjoints ``dh`` and
   ``dv_new`` without loading or dotting ``q`` or ``do``, and optionally folds
   low-rank index cotangents ``(dv_r_ext, dht_chunks_r_ext)`` directly in
   registers without sliced HBM copy/add kernels.
2. ``chunk_bwd_wy_write_only_unpack`` computes exact WY/UT ``(dk, dv, dbeta, dg)``
   without ``q``, ``do``, ``dq``, or ``dS``, skips dummy zero-length varlen
   chunks immediately, fuses readout/boundary ``(d_ek, d_eg)`` cotangents,
   performs exact in-register reverse cumsum for ``dg``, optionally folds
   original-time ``(d_k_orig_ext, d_g_orig_ext)`` cotangents, and scatters
   directly to original token order via bijective ``sorted_token_ids``.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:  # pragma: no cover
    triton = None
    tl = None

from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2
from fla.utils import IS_TF32_SUPPORTED

DOT_PRECISION = tl.constexpr("tf32x3" if IS_TF32_SUPPORTED else "ieee") if tl is not None else None


if triton is not None:

    @triton.jit
    def _chunk_bwd_dhu_write_only_kernel(
        k,
        w,
        g,
        dht,
        dht_chunks,
        dh0,
        dv,
        dv2,
        dh,
        dv_r_ext,
        dht_chunks_r_ext,
        dv_r_orig_ext,
        sorted_token_ids,
        cu_seqlens,
        chunk_offsets,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        R: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        USE_G: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        USE_FINAL_STATE_GRADIENT: tl.constexpr,
        USE_CHUNK_STATE_GRADIENT: tl.constexpr,
        HAS_DV_R_EXT: tl.constexpr,
        HAS_DHT_R_EXT: tl.constexpr,
        HAS_DV_R_ORIG_EXT: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        NV = tl.cdiv(V, BV)
        i_v = pid % NV
        i_nh = pid // NV
        i_n = i_nh // HV
        i_h = i_nh % HV

        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)

        b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_dh2 = tl.zeros([64, BV], dtype=tl.float32)

        k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
        w += (bos * HV + i_h).to(tl.int64) * K
        dv += (bos * HV + i_h).to(tl.int64) * V
        dv2 += (bos * HV + i_h).to(tl.int64) * V
        dh += (boh * HV + i_h).to(tl.int64) * (K * V)
        if HAS_DV_R_EXT:
            dv_r_ext += (bos * HV + i_h).to(tl.int64) * R
        if USE_INITIAL_STATE:
            dh0 += i_nh * (K * V)
        if USE_FINAL_STATE_GRADIENT:
            dht += i_nh * (K * V)
        if USE_CHUNK_STATE_GRADIENT:
            dht_chunks += (boh * HV + i_h).to(tl.int64) * (K * V)
        if HAS_DHT_R_EXT:
            dht_chunks_r_ext += (boh * HV + i_h).to(tl.int64) * (K * R)

        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_k1 = tl.arange(0, 64)
        m_k1 = o_k1 < K
        o_k2 = 64 + o_k1
        m_k2 = o_k2 < K
        need_r = (i_v * BV) < R
        m_r = o_v < R

        if USE_FINAL_STATE_GRADIENT:
            b_dh1 += tl.load(dht + o_k1[:, None] * V + o_v[None, :], mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
            if K > 64:
                b_dh2 += tl.load(dht + o_k2[:, None] * V + o_v[None, :], mask=m_k2[:, None] & m_v[None, :], other=0.0).to(tl.float32)

        for i_t in range(NT - 1, -1, -1):
            i_t64 = i_t.to(tl.int64)
            o_t = i_t64 * BT + tl.arange(0, BT)
            m_t = o_t < T

            p_dh1 = dh + i_t64 * (HV * K * V) + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
            if K > 64:
                p_dh2 = dh + i_t64 * (HV * K * V) + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])

            last_idx = tl.minimum((i_t64 + 1) * BT, T) - 1
            if USE_G:
                bg_last = tl.load(g + (bos + last_idx) * HV + i_h).to(tl.float32)
                b_g = tl.load(g + (bos + o_t) * HV + i_h, mask=m_t, other=0.0).to(tl.float32)
                bg_last_exp = exp2(bg_last)

            b_k1 = tl.load(k + o_t[:, None] * (H * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0.0)
            b_dv = tl.dot(b_k1, b_dh1.to(b_k1.dtype))
            if K > 64:
                b_k2 = tl.load(k + o_t[:, None] * (H * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :], other=0.0)
                b_dv = tl.dot(b_k2, b_dh2.to(b_k2.dtype), b_dv)

            if USE_G:
                b_dv *= tl.where(m_t, exp2(bg_last - b_g), 0.0)[:, None]
            b_dv += tl.load(dv + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0).to(tl.float32)
            if HAS_DV_R_EXT:
                if need_r:
                    b_dv += tl.load(
                        dv_r_ext + o_t[:, None] * (HV * R) + o_v[None, :],
                        mask=m_t[:, None] & m_r[None, :],
                        other=0.0,
                    ).to(tl.float32)
            if HAS_DV_R_ORIG_EXT:
                if need_r:
                    tid = tl.load(sorted_token_ids + bos + o_t, mask=m_t, other=0).to(tl.int64)
                    b_dv += tl.load(
                        dv_r_orig_ext + (tid[:, None] * HV + i_h) * R + o_v[None, :],
                        mask=m_t[:, None] & m_r[None, :],
                        other=0.0,
                    ).to(tl.float32)

            p_dv2 = dv2 + o_t[:, None] * (HV * V) + o_v[None, :]
            tl.store(p_dv2, b_dv.to(p_dv2.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

            b_dv_neg = (-b_dv).to(w.dtype.element_ty)
            b_w1 = tl.load(w + o_k1[:, None] + o_t[None, :] * (HV * K), mask=m_k1[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh1 *= bg_last_exp
            b_dh1 = tl.dot(b_w1, b_dv_neg, b_dh1)
            if K > 64:
                b_w2 = tl.load(w + o_k2[:, None] + o_t[None, :] * (HV * K), mask=m_k2[:, None] & m_t[None, :], other=0.0)
                if USE_G:
                    b_dh2 *= bg_last_exp
                b_dh2 = tl.dot(b_w2, b_dv_neg, b_dh2)

            if USE_CHUNK_STATE_GRADIENT:
                b_dh1 += tl.load(
                    dht_chunks + i_t64 * (HV * K * V) + o_k1[:, None] * V + o_v[None, :],
                    mask=m_k1[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                if K > 64:
                    b_dh2 += tl.load(
                        dht_chunks + i_t64 * (HV * K * V) + o_k2[:, None] * V + o_v[None, :],
                        mask=m_k2[:, None] & m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)
            if HAS_DHT_R_EXT:
                if need_r:
                    b_dh1 += tl.load(
                        dht_chunks_r_ext + i_t64 * (HV * K * R) + o_k1[:, None] * R + o_v[None, :],
                        mask=m_k1[:, None] & m_r[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    if K > 64:
                        b_dh2 += tl.load(
                            dht_chunks_r_ext + i_t64 * (HV * K * R) + o_k2[:, None] * R + o_v[None, :],
                            mask=m_k2[:, None] & m_r[None, :],
                            other=0.0,
                        ).to(tl.float32)

        if USE_INITIAL_STATE:
            p_dh0 = dh0 + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
            if K > 64:
                p_dh02 = dh0 + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_dh02, b_dh2.to(p_dh02.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])

    @triton.jit
    def _chunk_bwd_wy_write_only_unpack_kernel(
        k,
        v,
        v_new,
        g,
        beta,
        A,
        h,
        dh,
        dv,
        dek_ext,
        dek_bdy,
        deg_ext,
        deg_bdy,
        dk_orig_ext,
        dg_orig_ext,
        sorted_token_ids,
        dk_out,
        dv_out,
        db_out,
        dg_out,
        cu_seqlens,
        chunk_indices,
        rcp_ln2,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        USE_G: tl.constexpr,
        HAS_DEK_EXT: tl.constexpr,
        HAS_DEK_BDY: tl.constexpr,
        HAS_DEG_EXT: tl.constexpr,
        HAS_DEG_BDY: tl.constexpr,
        HAS_DK_ORIG_EXT: tl.constexpr,
        HAS_DG_ORIG_EXT: tl.constexpr,
        UNPACK_TO_ORIG: tl.constexpr,
        V_PREGATED: tl.constexpr,
    ):
        i_tg = tl.program_id(0).to(tl.int64)
        i_bh = tl.program_id(1).to(tl.int64)
        i_hv = i_bh % HV
        i_h = i_hv // (HV // H)

        i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        if T <= 0:
            return

        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        m_last = o_t == (tl.minimum(T, i_t * BT + BT) - 1)

        if UNPACK_TO_ORIG:
            tid = tl.load(sorted_token_ids + bos + o_t, mask=m_t, other=0).to(tl.int64)
        else:
            tid = bos + o_t

        k += (bos * H + i_h) * K
        v += (bos * HV + i_hv) * V
        v_new += (bos * HV + i_hv) * V
        beta += bos * HV + i_hv
        A += (bos * HV + i_hv) * BT
        h += (i_tg * HV + i_hv) * (K * V)
        dh += (i_tg * HV + i_hv) * (K * V)
        dv += (bos * HV + i_hv) * V
        if USE_G:
            g += bos * HV + i_hv
        if HAS_DEK_EXT:
            dek_ext += (bos * HV + i_hv) * K
        if HAS_DEK_BDY:
            dek_bdy += (bos * HV + i_hv) * K
        if HAS_DEG_EXT:
            deg_ext += bos * HV + i_hv
        if HAS_DEG_BDY:
            deg_bdy += bos * HV + i_hv

        b_beta = tl.load(beta + o_t * HV, mask=m_t, other=0.0).to(tl.float32)

        o_A = tl.arange(0, BT)
        m_A = m_t[:, None] & (o_A[None, :] < BT)
        m_s = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
        m_dA = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
        b_A = tl.load(A + o_t[:, None] * (HV * BT) + o_A[None, :], mask=m_A, other=0.0)
        b_A = tl.where(m_s, b_A, 0.0)
        b_A = tl.trans(b_A).to(dv.dtype.element_ty)

        if V <= BV:
            o_v = tl.arange(0, BV)
            m_v = o_v < V
            m_tv = m_t[:, None] & m_v[None, :]
            b_dv = tl.load(dv + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
            b_dvb = tl.dot(b_A, b_dv)
            if V_PREGATED:
                b_dv2 = b_dvb
                b_db = tl.zeros([BT], dtype=tl.float32)
            else:
                b_v = tl.load(v + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
                b_dv2 = b_dvb * b_beta[:, None]
                b_db = tl.sum(b_dvb * b_v, axis=1)
            p_dv_out = dv_out + (tid[:, None] * HV + i_hv) * V + o_v[None, :]
            tl.store(p_dv_out, b_dv2.to(p_dv_out.dtype.element_ty), mask=m_tv)
            b_v_new = tl.load(v_new + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
            b_dvb = b_dvb.to(b_v_new.dtype)
            b_dA = tl.dot(b_dvb, tl.trans(b_v_new))
        else:
            b_dA = tl.zeros([BT, BT], dtype=tl.float32)
            b_db = tl.zeros([BT], dtype=tl.float32)
            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = o_v < V
                m_tv = m_t[:, None] & m_v[None, :]
                p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
                b_dv = tl.load(p_dv, mask=m_tv, other=0.0)
                b_dvb = tl.dot(b_A, b_dv)
                if V_PREGATED:
                    b_dv2 = b_dvb
                else:
                    b_v = tl.load(v + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
                    b_dv2 = b_dvb * b_beta[:, None]
                    b_db += tl.sum(b_dvb * b_v, axis=1)
                p_dv_out = dv_out + (tid[:, None] * HV + i_hv) * V + o_v[None, :]
                tl.store(p_dv_out, b_dv2.to(p_dv_out.dtype.element_ty), mask=m_tv)
                b_v_new = tl.load(v_new + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
                b_dvb = b_dvb.to(b_v_new.dtype)
                b_dA = tl.dot(b_dvb, tl.trans(b_v_new), b_dA)
                tl.store(p_dv, b_dvb.to(p_dv.dtype.element_ty), mask=m_tv)
            tl.debug_barrier()

        if USE_G:
            b_g = tl.load(g + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
            b_gn = tl.load(g + (tl.minimum(T, i_t * BT + BT) - 1).to(tl.int64) * HV).to(tl.float32)
            b_g_exp = tl.where(m_t, exp2(b_g), 0.0)
            b_gn_exp = exp2(b_gn)
            b_g_diff = exp2(tl.where(m_s, b_g[:, None] - b_g[None, :], 0.0))
            b_dA = tl.where(m_dA, -b_dA * b_g_diff, 0.0).to(k.dtype.element_ty)
            b_dg = tl.zeros([BT], dtype=tl.float32)
            b_dg_last = tl.zeros([1], dtype=tl.float32)
        else:
            b_dA = tl.where(m_dA, -b_dA, 0.0).to(k.dtype.element_ty)

        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_tk = m_t[:, None] & m_k[None, :]

            if V <= BV:
                m_h = m_k[:, None] & m_v[None, :]
                b_h = tl.load(h + o_k[:, None] * V + o_v[None, :], mask=m_h, other=0.0)
                b_dh = tl.load(dh + o_k[:, None] * V + o_v[None, :], mask=m_h, other=0.0)
                b_ht = tl.trans(b_h)
                b_dht = tl.trans(b_dh)
                b_dkgb = tl.dot(b_dvb, b_ht.to(b_v_new.dtype))
                b_dk = tl.dot(b_v_new, b_dht.to(b_v_new.dtype))
                if USE_G:
                    b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32)) * b_gn_exp
            else:
                b_dk = tl.zeros([BT, BK], dtype=tl.float32)
                b_dkgb = tl.zeros([BT, BK], dtype=tl.float32)
                for i_v in range(tl.cdiv(V, BV)):
                    o_v = i_v * BV + tl.arange(0, BV)
                    m_v = o_v < V
                    m_tv = m_t[:, None] & m_v[None, :]
                    b_v_new = tl.load(v_new + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
                    b_dvb = tl.load(dv + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
                    m_h = m_k[:, None] & m_v[None, :]
                    b_h = tl.load(h + o_k[:, None] * V + o_v[None, :], mask=m_h, other=0.0)
                    b_dh = tl.load(dh + o_k[:, None] * V + o_v[None, :], mask=m_h, other=0.0)
                    b_ht = tl.trans(b_h)
                    b_dht = tl.trans(b_dh)
                    b_dkgb = tl.dot(b_dvb.to(b_v_new.dtype), b_ht.to(b_v_new.dtype), b_dkgb)
                    b_dk = tl.dot(b_v_new, b_dht.to(b_v_new.dtype), b_dk)
                    if USE_G:
                        b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32)) * b_gn_exp

            b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
            if USE_G:
                b_dk = b_dk * tl.where(m_t, exp2(b_gn - b_g), 0.0)[:, None]
                b_dg_last += tl.sum(b_dk * b_k)

            b_dkb = tl.dot(b_dA, b_k, input_precision=DOT_PRECISION)
            b_kb = (b_k * b_beta[:, None]).to(b_dA.dtype)
            b_dk = tl.dot(tl.trans(b_dA), b_kb, b_dk, input_precision=DOT_PRECISION)

            if USE_G:
                b_dkb -= b_dkgb * b_g_exp[:, None]
            else:
                b_dkb -= b_dkgb
            b_dbk = tl.sum(b_dkb * b_k, axis=1)
            b_db += b_dbk
            if USE_G:
                b_dg += b_dbk * b_beta - tl.sum(b_dk * b_k, axis=1)
            b_dk += b_dkb * b_beta[:, None]

            if HAS_DEK_EXT:
                b_dk += tl.load(dek_ext + o_t[:, None] * (HV * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
            if HAS_DEK_BDY:
                b_dk += tl.load(dek_bdy + o_t[:, None] * (HV * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
            if HAS_DK_ORIG_EXT:
                b_dk += tl.load(dk_orig_ext + (tid[:, None] * HV + i_hv) * K + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)

            p_dk_out = dk_out + (tid[:, None] * HV + i_hv) * K + o_k[None, :]
            tl.store(p_dk_out, b_dk.to(p_dk_out.dtype.element_ty), mask=m_tk)

        p_db_out = db_out + tid * HV + i_hv
        tl.store(p_db_out, b_db.to(p_db_out.dtype.element_ty), mask=m_t)

        if USE_G:
            b_dg = tl.where(m_last, b_dg + b_dg_last, b_dg)
            if HAS_DEG_EXT:
                b_dg += tl.load(deg_ext + o_t * HV, mask=m_t, other=0.0).to(tl.float32) * rcp_ln2
            if HAS_DEG_BDY:
                b_dg += tl.load(deg_bdy + o_t * HV, mask=m_t, other=0.0).to(tl.float32) * rcp_ln2
            b_dg = tl.where(m_t, b_dg, 0.0)
            b_dg_raw = tl.cumsum(b_dg, axis=0, reverse=True)
            if HAS_DG_ORIG_EXT:
                b_dg_raw += tl.load(dg_orig_ext + tid * HV + i_hv, mask=m_t, other=0.0).to(tl.float32)
            p_dg_out = dg_out + tid * HV + i_hv
            tl.store(p_dg_out, b_dg_raw.to(p_dg_out.dtype.element_ty), mask=m_t)


def chunk_bwd_dhu_write_only(
    k: torch.Tensor,
    w: torch.Tensor,
    g: torch.Tensor | None,
    dv: torch.Tensor,
    *,
    h0: torch.Tensor | None = None,
    dht: torch.Tensor | None = None,
    dht_chunks: torch.Tensor | None = None,
    dv_r_ext: torch.Tensor | None = None,
    dht_chunks_r_ext: torch.Tensor | None = None,
    dv_r_orig_ext: torch.Tensor | None = None,
    sorted_token_ids: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor,
    chunk_offsets: torch.LongTensor,
    chunk_indices: torch.LongTensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Write-only reverse chunk-state adjoint propagation (zero Q / zero dO)."""
    B, T, H, K = k.shape
    dv_4d = dv.unsqueeze(0) if dv.ndim == 3 else dv
    HV, V = dv_4d.shape[2], dv_4d.shape[3]
    N = len(cu_seqlens) - 1
    NT = len(chunk_indices)

    dh = k.new_empty(NT, HV, K, V, dtype=k.dtype)
    dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
    dv2 = torch.empty((1, T, HV, V), device=k.device, dtype=k.dtype)

    dht_chunks_c = None
    if dht_chunks is not None:
        dht_chunks_c = (dht_chunks[0] if dht_chunks.ndim == 5 else dht_chunks).contiguous()

    BV = min(64, max(16, triton.next_power_of_2(V)))
    NV = triton.cdiv(V, BV)
    has_dv_r = dv_r_ext is not None
    has_dht_r = dht_chunks_r_ext is not None
    has_dv_r_orig = dv_r_orig_ext is not None and sorted_token_ids is not None
    if has_dv_r:
        R = int(dv_r_ext.shape[-1])
    elif has_dht_r:
        R = int(dht_chunks_r_ext.shape[-1])
    elif has_dv_r_orig:
        R = int(dv_r_orig_ext.shape[-1])
    else:
        R = 1

    _chunk_bwd_dhu_write_only_kernel[(NV * N * HV,)](
        k=k,
        w=w,
        g=g if g is not None else k,
        dht=dht if dht is not None else k,
        dht_chunks=dht_chunks_c if dht_chunks_c is not None else k,
        dh0=dh0 if dh0 is not None else k,
        dv=dv_4d.contiguous(),
        dv2=dv2,
        dh=dh,
        dv_r_ext=dv_r_ext.contiguous() if has_dv_r else k,
        dht_chunks_r_ext=dht_chunks_r_ext.contiguous() if has_dht_r else k,
        dv_r_orig_ext=dv_r_orig_ext.contiguous() if has_dv_r_orig else k,
        sorted_token_ids=sorted_token_ids.contiguous() if has_dv_r_orig else cu_seqlens,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        H=H,
        HV=HV,
        K=K,
        V=V,
        R=R,
        BT=chunk_size,
        BV=BV,
        USE_G=g is not None,
        USE_INITIAL_STATE=h0 is not None,
        USE_FINAL_STATE_GRADIENT=dht is not None,
        USE_CHUNK_STATE_GRADIENT=dht_chunks is not None,
        HAS_DV_R_EXT=has_dv_r,
        HAS_DHT_R_EXT=has_dht_r,
        HAS_DV_R_ORIG_EXT=has_dv_r_orig,
        num_warps=4,
        num_stages=2,
    )
    return dh, dh0, dv2


def chunk_bwd_wy_write_only_unpack(
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    *,
    sorted_token_ids: torch.Tensor,
    batch: int,
    length: int,
    cu_seqlens: torch.LongTensor,
    chunk_indices: torch.LongTensor,
    chunk_size: int = 64,
    dek_ext: torch.Tensor | None = None,
    dek_bdy: torch.Tensor | None = None,
    deg_ext: torch.Tensor | None = None,
    deg_bdy: torch.Tensor | None = None,
    dk_orig_ext: torch.Tensor | None = None,
    dg_orig_ext: torch.Tensor | None = None,
    k_out_dtype: torch.dtype | None = None,
    v_out_dtype: torch.dtype | None = None,
    g_out_dtype: torch.dtype = torch.float32,
    beta_out_dtype: torch.dtype = torch.float32,
    bv: int | None = None,
    num_warps: int = 4,
    v_pregated: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write-only WY/UT backward + fused readout/boundary epilogue + reverse cumsum + direct unpack."""
    B_c, T_c, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    NT = len(chunk_indices)
    device = k.device

    dk_out = torch.empty((batch, length, HV, K), device=device, dtype=k_out_dtype or k.dtype)
    dv_out = torch.empty((batch, length, HV, V), device=device, dtype=v_out_dtype or v.dtype)
    db_out = torch.empty((batch, length, HV), device=device, dtype=beta_out_dtype)
    dg_out = torch.empty((batch, length, HV), device=device, dtype=g_out_dtype)

    BK = min(64, max(16, triton.next_power_of_2(K)))
    BV = min(128, max(16, triton.next_power_of_2(V))) if bv is None else int(bv)
    num_stages = 2 if (BK <= 64 and BV <= 128) else 1

    _chunk_bwd_wy_write_only_unpack_kernel[(NT, B_c * HV)](
        k=k,
        v=v,
        v_new=v_new,
        g=g if g is not None else k,
        beta=beta,
        A=A,
        h=h,
        dh=dh,
        dv=dv,
        dek_ext=dek_ext.contiguous() if dek_ext is not None else k,
        dek_bdy=dek_bdy.contiguous() if dek_bdy is not None else k,
        deg_ext=deg_ext.contiguous() if deg_ext is not None else k,
        deg_bdy=deg_bdy.contiguous() if deg_bdy is not None else k,
        dk_orig_ext=dk_orig_ext.contiguous() if dk_orig_ext is not None else k,
        dg_orig_ext=dg_orig_ext.contiguous() if dg_orig_ext is not None else k,
        sorted_token_ids=sorted_token_ids.contiguous(),
        dk_out=dk_out,
        dv_out=dv_out,
        db_out=db_out,
        dg_out=dg_out,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        rcp_ln2=float(RCP_LN2),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=chunk_size,
        BK=BK,
        BV=BV,
        USE_G=g is not None,
        HAS_DEK_EXT=dek_ext is not None,
        HAS_DEK_BDY=dek_bdy is not None,
        HAS_DEG_EXT=deg_ext is not None,
        HAS_DEG_BDY=deg_bdy is not None,
        HAS_DK_ORIG_EXT=dk_orig_ext is not None,
        HAS_DG_ORIG_EXT=dg_orig_ext is not None,
        UNPACK_TO_ORIG=True,
        V_PREGATED=bool(v_pregated),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return dk_out, dv_out, dg_out, db_out


__all__ = ["chunk_bwd_dhu_write_only", "chunk_bwd_wy_write_only_unpack"]
