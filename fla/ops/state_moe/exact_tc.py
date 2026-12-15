# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Dual-Chunk BF16 Tensor Core kernels for Exact Projected State Routing (D).

Algebraic identity (exact across all write-chunk boundaries):
For every original-time routing tile ``[t0, t0 + CT)`` and every expert ``e``,
the exact post-write projected state index ``Z_t[h, e] = S_t[h, e, :, :R]`` is

    Z_t[h, e] = exp(G_tile[t, h, e]) * Z_pre[tile, h, e]
              + sum_{t0 <= i <= t, w_i == e}
                    exp(G_tile[t, h, e] - G_tile[i, h, e]) * k_i * u_i[:R]^T

where ``u_i = event_v_new[inv(i)]`` is the exact FLA WY/UT write update vector
and ``G_tile[t, h, e] = sum_{t0 <= i <= t, w_i == e} g_i`` is the local
per-expert cumulative natural-log decay inside the tile.

Consequently, the exact per-head dynamic score ``sum_r (q_t @ Z_t[e,:,r]) * m_t[r]``
decomposes without ever materializing ``[B, T, H, E, K, R]`` into:
1. Boundary term: one batched cuBLAS GEMM ``Q_win @ Z_pre`` decayed by ``exp(G_tile)``.
2. Intra-tile term: one shared ``A = Q @ K^T`` (``[CT, CT]``) and one shared
   ``B = M @ U_r^T`` (``[CT, CT]``) across ALL experts, elementwise fused with
   exact causal expert decay and contracted by ``E_onehot`` into ``[CT, E]``.
3. Backward: exact analytic ``[CT, CT]`` GEMM VJP for intra-tile scores,
   direct zero-atomic ``dZ_pre`` VJP (reused from ``boundary_tc``), merged with
   the sparse content readout VJP into ONE shared FLA WY/UT transition backward.
"""

from __future__ import annotations

from math import ceil

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:  # pragma: no cover
    triton = None
    tl = None

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
from fla.ops.state_moe.boundary_tc import (
    _window_gemm_proj_state,
    _window_gemm_proj_state_bwd,
    build_read_plan_from_write_components,
    build_write_plan_components,
    extract_boundary_index_bwd,
    extract_boundary_index_fwd,
    window_proj_dyn_bwd,
    window_proj_dyn_fwd,
)
from fla.ops.state_moe.fused_router_gate import (
    fused_dyn_score_top2_bwd,
    fused_dyn_score_top2_fwd,
    fused_per_head_index_proj_bwd,
    fused_per_head_index_proj_fwd,
)
from fla.ops.state_moe.exact_sparse_cand_tc import (
    build_exact_safe_candidates,
)
from fla.ops.state_moe.recurrent_decode import compute_causal_written_mask
if triton is not None:
    from fla.ops.state_moe.exact_sparse_cand_tc import (
        _cand_sparse_dual_chunk_bwd_kernel,
        _cand_sparse_dual_chunk_fwd_kernel,
    )
from fla.ops.state_moe.sparse_readout_tc import (
    build_compact_owner_queue,
    compact_owner_readout_fwd_tc,
    compact_owner_readout_vjp_tc,
    gather_compact_kvgb,
    unpack_compact_dkvgb,
)
from fla.ops.state_moe.write_only_bwd import (
    chunk_bwd_dhu_write_only,
    chunk_bwd_wy_write_only_unpack,
)
from fla.ops.state_moe.write_only_ew import chunk_ew_fwd_intra
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.utils import IS_TF32_SUPPORTED

DOT_PRECISION = tl.constexpr("tf32x3" if IS_TF32_SUPPORTED else "ieee") if tl is not None else None
DOT_ONEHOT_PRECISION = tl.constexpr("tf32" if IS_TF32_SUPPORTED else "ieee") if tl is not None else None
_EXACT_BWD_NUM_WARPS: int = 4
_EXACT_BWD_NUM_STAGES: int = 3


if triton is not None:

    @triton.jit
    def _unpack_event_ur_kernel(
        event_u_ptr,
        inverse_pos_ptr,
        out_ur_ptr,
        total_tokens,
        H: tl.constexpr,
        V: tl.constexpr,
        R: tl.constexpr,
        BR: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Unpack first R channels of compact event_v_new into original [B*T, H, R]."""
        pid = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        n_off = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_off < total_tokens
        src = tl.load(inverse_pos_ptr + n_off, mask=n_mask, other=0).to(tl.int64)
        r_off = tl.arange(0, BR)
        r_mask = n_mask[:, None] & (r_off[None, :] < R)
        src_addr = (src[:, None] * H + head) * V + r_off[None, :]
        dst_addr = (n_off[:, None] * H + head) * R + r_off[None, :]
        vals = tl.load(event_u_ptr + src_addr, mask=r_mask, other=0.0)
        tl.store(out_ur_ptr + dst_addr, vals.to(out_ur_ptr.dtype.element_ty), mask=r_mask)

    @triton.jit
    def _exact_dual_chunk_score_fwd_kernel(
        q_ptr,
        k_ptr,
        m_ptr,
        ur_ptr,
        g_ptr,
        write_idx_ptr,
        base_raw_dyn_ptr,
        out_dyn_ptr,
        out_gtile_ptr,
        length,
        num_tiles,
        num_experts,
        H: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        CT: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
        BE: tl.constexpr,
    ):
        """Exact per-head dynamic score forward over original-time tile CT."""
        pid0 = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        b = pid0 // num_tiles
        tile = pid0 - b * num_tiles

        t_off = tl.arange(0, CT)
        t_idx = tile * CT + t_off
        valid_t = t_idx < length
        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        e_off = tl.arange(0, BE)
        valid_k = k_off < K
        valid_r = r_off < R
        valid_e = e_off < num_experts

        tok_base = b * length + t_idx
        w_t = tl.load(write_idx_ptr + tok_base, mask=valid_t, other=-1).to(tl.int32)
        g_t = tl.load(g_ptr + tok_base * H + head, mask=valid_t, other=0.0).to(tl.float32)

        e_oh = (w_t[:, None] == e_off[None, :]) & valid_t[:, None] & valid_e[None, :]
        e_oh_f = e_oh.to(tl.float32)
        g_tile = tl.cumsum(tl.where(e_oh, g_t[:, None], 0.0), axis=0)  # [CT, BE]

        # Base decayed contribution from pre-tile boundary index Z_pre
        te_addr = (tok_base[:, None] * H + head) * num_experts + e_off[None, :]
        te_mask = valid_t[:, None] & valid_e[None, :]
        base_raw = tl.load(base_raw_dyn_ptr + te_addr, mask=te_mask, other=0.0).to(tl.float32)
        base_decayed = tl.exp(g_tile) * base_raw

        # Shared Q@K^T and M@U_r^T across all experts
        q_addr = (tok_base[:, None] * H + head) * K + k_off[None, :]
        tk_mask = valid_t[:, None] & valid_k[None, :]
        q_t = tl.load(q_ptr + q_addr, mask=tk_mask, other=0.0)
        k_t = tl.load(k_ptr + q_addr, mask=tk_mask, other=0.0)
        a_mat = tl.dot(q_t, tl.trans(k_t))  # [CT, CT] FP32

        r_addr = (tok_base[:, None] * H + head) * R + r_off[None, :]
        tr_mask = valid_t[:, None] & valid_r[None, :]
        m_t = tl.load(m_ptr + r_addr, mask=tr_mask, other=0.0)
        u_t = tl.load(ur_ptr + r_addr, mask=tr_mask, other=0.0)
        b_mat = tl.dot(m_t, tl.trans(u_t))  # [CT, CT] FP32
        f_mat = a_mat * b_mat

        # Exact causal per-expert decay matrix W_decay[t, i] = 1(i <= t) * exp(g_tile[t, w_i] - g_tile[i, w_i])
        g_t_at_wi = tl.dot(g_tile, tl.trans(e_oh_f), input_precision="ieee")
        g_i_at_wi = tl.sum(tl.where(e_oh, g_tile, 0.0), axis=1)
        causal = (t_off[:, None] >= t_off[None, :]) & valid_t[:, None] & valid_t[None, :]
        diff_g = tl.minimum(tl.where(causal, g_t_at_wi - g_i_at_wi[None, :], 0.0), 0.0)
        w_decay = tl.where(causal, tl.exp(diff_g), 0.0)
        h_mat = f_mat * w_decay
        local_dyn = tl.dot(h_mat, e_oh_f, input_precision="ieee")  # [CT, BE]

        tl.store(out_dyn_ptr + te_addr, base_decayed + local_dyn, mask=te_mask)
        tl.store(out_gtile_ptr + te_addr, g_tile, mask=te_mask)

    @triton.jit
    def _exact_dual_chunk_score_bwd_kernel(
        d_dyn_ptr,
        q_ptr,
        k_ptr,
        m_ptr,
        ur_ptr,
        write_idx_ptr,
        base_raw_dyn_ptr,
        gtile_ptr,
        d_base_raw_ptr,
        d_q_ptr,
        d_k_ptr,
        d_m_ptr,
        d_ur_ptr,
        d_g_ptr,
        length,
        num_tiles,
        num_experts,
        H: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        CT: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
        BE: tl.constexpr,
    ):
        """Exact zero-atomic analytic VJP of the Dual-Chunk dynamic score kernel."""
        pid0 = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        b = pid0 // num_tiles
        tile = pid0 - b * num_tiles

        t_off = tl.arange(0, CT)
        t_idx = tile * CT + t_off
        valid_t = t_idx < length
        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        e_off = tl.arange(0, BE)
        valid_k = k_off < K
        valid_r = r_off < R
        valid_e = e_off < num_experts

        tok_base = b * length + t_idx
        w_t = tl.load(write_idx_ptr + tok_base, mask=valid_t, other=-1).to(tl.int32)
        e_oh = (w_t[:, None] == e_off[None, :]) & valid_t[:, None] & valid_e[None, :]
        e_oh_f = e_oh.to(tl.float32)

        te_addr = (tok_base[:, None] * H + head) * num_experts + e_off[None, :]
        te_mask = valid_t[:, None] & valid_e[None, :]
        d_dyn = tl.load(d_dyn_ptr + te_addr, mask=te_mask, other=0.0).to(tl.float32)
        base_raw = tl.load(base_raw_dyn_ptr + te_addr, mask=te_mask, other=0.0).to(tl.float32)
        g_tile = tl.load(gtile_ptr + te_addr, mask=te_mask, other=0.0).to(tl.float32)

        # 1. Base term backward
        exp_gt = tl.exp(g_tile)
        d_base_raw = d_dyn * exp_gt
        tl.store(d_base_raw_ptr + te_addr, d_base_raw, mask=te_mask)
        d_g_tile = d_base_raw * base_raw

        # 2. Recompute shared A, B, F, W_decay in registers
        q_addr = (tok_base[:, None] * H + head) * K + k_off[None, :]
        tk_mask = valid_t[:, None] & valid_k[None, :]
        q_t = tl.load(q_ptr + q_addr, mask=tk_mask, other=0.0)
        k_t = tl.load(k_ptr + q_addr, mask=tk_mask, other=0.0)
        a_mat = tl.dot(q_t, tl.trans(k_t))

        r_addr = (tok_base[:, None] * H + head) * R + r_off[None, :]
        tr_mask = valid_t[:, None] & valid_r[None, :]
        m_t = tl.load(m_ptr + r_addr, mask=tr_mask, other=0.0)
        u_t = tl.load(ur_ptr + r_addr, mask=tr_mask, other=0.0)
        b_mat = tl.dot(m_t, tl.trans(u_t))
        f_mat = a_mat * b_mat

        g_t_at_wi = tl.dot(g_tile, tl.trans(e_oh_f), input_precision="ieee")
        g_i_at_wi = tl.sum(tl.where(e_oh, g_tile, 0.0), axis=1)
        causal = (t_off[:, None] >= t_off[None, :]) & valid_t[:, None] & valid_t[None, :]
        diff_g = tl.minimum(tl.where(causal, g_t_at_wi - g_i_at_wi[None, :], 0.0), 0.0)
        w_decay = tl.where(causal, tl.exp(diff_g), 0.0)

        # 3. Local intra-tile VJP
        d_dyn_at_wi = tl.dot(d_dyn, tl.trans(e_oh_f), input_precision="ieee")
        d_h = tl.where(causal, d_dyn_at_wi, 0.0)
        d_f = d_h * w_decay
        d_a = d_f * b_mat
        d_b = d_f * a_mat

        dq_loc = tl.dot(d_a, k_t.to(tl.float32))
        dk_loc = tl.dot(tl.trans(d_a), q_t.to(tl.float32))
        dm_loc = tl.dot(d_b, u_t.to(tl.float32))
        du_loc = tl.dot(tl.trans(d_b), m_t.to(tl.float32))

        tl.store(d_q_ptr + q_addr, dq_loc, mask=tk_mask)
        tl.store(d_k_ptr + q_addr, dk_loc, mask=tk_mask)
        tl.store(d_m_ptr + r_addr, dm_loc, mask=tr_mask)
        tl.store(d_ur_ptr + r_addr, du_loc, mask=tr_mask)

        # 4. Exact decay gradient through g_tile -> raw g_t
        d_diff_g = d_f * f_mat
        d_g_tile += tl.dot(d_diff_g, e_oh_f, input_precision="ieee")
        neg_i = tl.sum(d_diff_g, axis=0)
        d_g_tile -= tl.where(e_oh, neg_i[:, None], 0.0)
        # Reverse suffix sum along axis=0: sum_{t >= i} d_g_tile[t, e]
        total_col = tl.sum(d_g_tile, axis=0)[None, :]
        prefix_incl = tl.cumsum(d_g_tile, axis=0)
        rev_d_g_tile = total_col - prefix_incl + d_g_tile
        d_g_raw = tl.sum(tl.where(e_oh, rev_d_g_tile, 0.0), axis=1)
        tl.store(d_g_ptr + tok_base * H + head, d_g_raw, mask=valid_t)

    @triton.jit
    def _exact_dual_chunk_fused_fwd_kernel(
        q_ptr,
        k_ptr,
        m_ptr,
        ur_ptr,
        g_ptr,
        write_idx_ptr,
        z_ptr,
        cand_idx_ptr,
        out_dyn_ptr,
        out_gtile_ptr,
        length,
        num_tiles,
        num_experts,
        H: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        CT: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
        BR_Z: tl.constexpr,
        BE: tl.constexpr,
        BER: tl.constexpr,
        HAS_CAND: tl.constexpr,
        KC: tl.constexpr,
        IO_DOT_PREC: tl.constexpr,
        OH_DOT_PREC: tl.constexpr,
    ):
        """Fused boundary Z projection + intra-tile exact dual-chunk dynamic score forward."""
        pid0 = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        b = pid0 // num_tiles
        tile = pid0 - b * num_tiles

        t_off = tl.arange(0, CT)
        t_idx = tile * CT + t_off
        valid_t = t_idx < length
        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        rz_off = tl.arange(0, BR_Z)
        e_off = tl.arange(0, BE)
        valid_k = k_off < K
        valid_r = r_off < R
        valid_rz = rz_off < R
        valid_e = e_off < num_experts

        tok_base = b * length + t_idx
        w_t = tl.load(write_idx_ptr + tok_base, mask=valid_t, other=-1).to(tl.int32)
        g_t = tl.load(g_ptr + tok_base * H + head, mask=valid_t, other=0.0).to(tl.float32)

        e_oh = (w_t[:, None] == e_off[None, :]) & valid_t[:, None] & valid_e[None, :]
        e_oh_f = e_oh.to(tl.float32)
        g_tile = tl.cumsum(tl.where(e_oh, g_t[:, None], 0.0), axis=0)

        q_addr = (tok_base[:, None] * H + head) * K + k_off[None, :]
        tk_mask = valid_t[:, None] & valid_k[None, :]
        q_t = tl.load(q_ptr + q_addr, mask=tk_mask, other=0.0)
        k_t = tl.load(k_ptr + q_addr, mask=tk_mask, other=0.0)

        er_off = tl.arange(0, BER)
        e_z = er_off // BR_Z
        r_z = er_off - e_z * BR_Z
        valid_er = (e_z < num_experts) & (r_z < R)
        z_base = ((b * num_tiles + tile) * H + head) * K * num_experts * R
        z_addr = z_base + k_off[:, None] * (num_experts * R) + e_z[None, :] * R + r_z[None, :]
        z_blk = tl.load(z_ptr + z_addr, mask=valid_k[:, None] & valid_er[None, :], other=0.0).to(q_t.dtype)

        mz_addr = (tok_base[:, None] * H + head) * R + rz_off[None, :]
        m_z = tl.load(m_ptr + mz_addr, mask=valid_t[:, None] & valid_rz[None, :], other=0.0).to(tl.float32)
        proj_er = tl.dot(q_t, z_blk, out_dtype=tl.float32, input_precision=IO_DOT_PREC)
        proj_3d = tl.reshape(proj_er, (CT, BE, BR_Z))
        base_raw = tl.sum(proj_3d * m_z[:, None, :], axis=2)
        base_decayed = tl.exp(g_tile) * base_raw

        a_mat = tl.dot(q_t, tl.trans(k_t), out_dtype=tl.float32, input_precision=IO_DOT_PREC)
        r_addr = (tok_base[:, None] * H + head) * R + r_off[None, :]
        tr_mask = valid_t[:, None] & valid_r[None, :]
        m_t = tl.load(m_ptr + r_addr, mask=tr_mask, other=0.0)
        u_t = tl.load(ur_ptr + r_addr, mask=tr_mask, other=0.0)
        b_mat = tl.dot(m_t, tl.trans(u_t), out_dtype=tl.float32, input_precision=IO_DOT_PREC)
        f_mat = a_mat * b_mat

        g_t_at_wi = tl.dot(g_tile, tl.trans(e_oh_f), input_precision=OH_DOT_PREC)
        g_i_at_wi = tl.sum(tl.where(e_oh, g_tile, 0.0), axis=1)
        causal = (t_off[:, None] >= t_off[None, :]) & valid_t[:, None] & valid_t[None, :]
        diff_g = tl.minimum(tl.where(causal, g_t_at_wi - g_i_at_wi[None, :], 0.0), 0.0)
        w_decay = tl.where(causal, tl.exp(diff_g), 0.0)
        h_mat = f_mat * w_decay
        local_dyn = tl.dot(h_mat, e_oh_f, input_precision=OH_DOT_PREC)

        te_addr = (tok_base[:, None] * H + head) * num_experts + e_off[None, :]
        te_mask = valid_t[:, None] & valid_e[None, :]
        tot_dyn = base_decayed + local_dyn
        if HAS_CAND:
            for ci in tl.static_range(KC):
                c_e = tl.load(cand_idx_ptr + tok_base * KC + ci, mask=valid_t, other=-1).to(tl.int32)
                val_c = tl.sum(tl.where(e_off[None, :] == c_e[:, None], tot_dyn, 0.0), axis=1)
                tl.store(out_dyn_ptr + (tok_base * H + head) * KC + ci, val_c, mask=valid_t)
        else:
            tl.store(out_dyn_ptr + te_addr, tot_dyn, mask=te_mask)
        tl.store(out_gtile_ptr + te_addr, g_tile, mask=te_mask)

    @triton.jit
    def _exact_dual_chunk_fused_bwd_kernel(
        d_dyn_ptr,
        q_ptr,
        k_ptr,
        m_ptr,
        ur_ptr,
        write_idx_ptr,
        z_ptr,
        gtile_ptr,
        cand_idx_ptr,
        d_q_ptr,
        d_k_ptr,
        d_m_ptr,
        d_ur_ptr,
        d_g_ptr,
        d_z_ptr,
        length,
        num_tiles,
        num_experts,
        H: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        CT: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
        BR_Z: tl.constexpr,
        BE: tl.constexpr,
        BER: tl.constexpr,
        HAS_CAND: tl.constexpr,
        KC: tl.constexpr,
        IO_DOT_PREC: tl.constexpr,
        OH_DOT_PREC: tl.constexpr,
    ):
        """Fused analytic VJP of boundary Z projection + intra-tile exact dual-chunk score."""
        pid0 = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        b = pid0 // num_tiles
        tile = pid0 - b * num_tiles

        t_off = tl.arange(0, CT)
        t_idx = tile * CT + t_off
        valid_t = t_idx < length
        k_off = tl.arange(0, BK)
        r_off = tl.arange(0, BR)
        rz_off = tl.arange(0, BR_Z)
        e_off = tl.arange(0, BE)
        valid_k = k_off < K
        valid_r = r_off < R
        valid_rz = rz_off < R
        valid_e = e_off < num_experts

        tok_base = b * length + t_idx
        w_t = tl.load(write_idx_ptr + tok_base, mask=valid_t, other=-1).to(tl.int32)
        e_oh = (w_t[:, None] == e_off[None, :]) & valid_t[:, None] & valid_e[None, :]
        e_oh_f = e_oh.to(tl.float32)

        te_addr = (tok_base[:, None] * H + head) * num_experts + e_off[None, :]
        te_mask = valid_t[:, None] & valid_e[None, :]
        if HAS_CAND:
            d_dyn = tl.zeros((CT, BE), dtype=tl.float32)
            for ci in tl.static_range(KC):
                c_e = tl.load(cand_idx_ptr + tok_base * KC + ci, mask=valid_t, other=-1).to(tl.int32)
                dd_c = tl.load(d_dyn_ptr + (tok_base * H + head) * KC + ci, mask=valid_t, other=0.0).to(tl.float32)
                d_dyn = d_dyn + tl.where(e_off[None, :] == c_e[:, None], dd_c[:, None], 0.0)
            d_dyn = tl.where(te_mask, d_dyn, 0.0)
        else:
            d_dyn = tl.load(d_dyn_ptr + te_addr, mask=te_mask, other=0.0).to(tl.float32)
        g_tile = tl.load(gtile_ptr + te_addr, mask=te_mask, other=0.0).to(tl.float32)

        q_addr = (tok_base[:, None] * H + head) * K + k_off[None, :]
        tk_mask = valid_t[:, None] & valid_k[None, :]
        q_t = tl.load(q_ptr + q_addr, mask=tk_mask, other=0.0)
        k_t = tl.load(k_ptr + q_addr, mask=tk_mask, other=0.0)
        io_dtype = q_t.dtype

        er_off = tl.arange(0, BER)
        e_z = er_off // BR_Z
        r_z = er_off - e_z * BR_Z
        valid_er = (e_z < num_experts) & (r_z < R)
        z_base = ((b * num_tiles + tile) * H + head) * K * num_experts * R
        z_addr = z_base + k_off[:, None] * (num_experts * R) + e_z[None, :] * R + r_z[None, :]
        z_mask = valid_k[:, None] & valid_er[None, :]
        z_blk = tl.load(z_ptr + z_addr, mask=z_mask, other=0.0).to(io_dtype)

        mz_addr = (tok_base[:, None] * H + head) * R + rz_off[None, :]
        m_z = tl.load(m_ptr + mz_addr, mask=valid_t[:, None] & valid_rz[None, :], other=0.0).to(tl.float32)
        proj_er = tl.dot(q_t, z_blk, out_dtype=tl.float32, input_precision=IO_DOT_PREC)
        proj_3d = tl.reshape(proj_er, (CT, BE, BR_Z))
        base_raw = tl.sum(proj_3d * m_z[:, None, :], axis=2)

        exp_g = tl.exp(g_tile)
        d_base = tl.where(te_mask, d_dyn * exp_g, 0.0)
        d_g_tile = d_base * base_raw

        dm_win = tl.sum(d_base[:, :, None] * proj_3d, axis=1)
        dp_er = tl.reshape(d_base[:, :, None] * m_z[:, None, :], (CT, BER))
        dp_er_c = dp_er.to(io_dtype)
        dq_win = tl.dot(dp_er_c, tl.trans(z_blk), out_dtype=tl.float32, input_precision=IO_DOT_PREC)
        dz_pre = tl.dot(tl.trans(q_t), dp_er_c, out_dtype=tl.float32, input_precision=IO_DOT_PREC)
        tl.store(d_z_ptr + z_addr, dz_pre, mask=z_mask)

        a_mat = tl.dot(q_t, tl.trans(k_t), out_dtype=tl.float32, input_precision=IO_DOT_PREC)
        r_addr = (tok_base[:, None] * H + head) * R + r_off[None, :]
        tr_mask = valid_t[:, None] & valid_r[None, :]
        m_t = tl.load(m_ptr + r_addr, mask=tr_mask, other=0.0)
        u_t = tl.load(ur_ptr + r_addr, mask=tr_mask, other=0.0)
        b_mat = tl.dot(m_t, tl.trans(u_t), out_dtype=tl.float32, input_precision=IO_DOT_PREC)

        g_t_at_wi = tl.dot(g_tile, tl.trans(e_oh_f), input_precision=OH_DOT_PREC)
        g_i_at_wi = tl.sum(tl.where(e_oh, g_tile, 0.0), axis=1)
        causal = (t_off[:, None] >= t_off[None, :]) & valid_t[:, None] & valid_t[None, :]
        diff_g = tl.minimum(tl.where(causal, g_t_at_wi - g_i_at_wi[None, :], 0.0), 0.0)
        w_decay = tl.where(causal, tl.exp(diff_g), 0.0)

        d_dyn_at_wi = tl.dot(d_dyn, tl.trans(e_oh_f), input_precision=OH_DOT_PREC)
        d_h = tl.where(causal, d_dyn_at_wi, 0.0)
        d_f = d_h * w_decay
        d_a_f = d_f * b_mat
        d_a_c = d_a_f.to(io_dtype)
        d_b_c = (d_f * a_mat).to(io_dtype)

        dq_tot = tl.dot(d_a_c, k_t, acc=dq_win, input_precision=IO_DOT_PREC)
        dk_loc = tl.dot(tl.trans(d_a_c), q_t, out_dtype=tl.float32, input_precision=IO_DOT_PREC)
        dm_loc = tl.dot(d_b_c, u_t, out_dtype=tl.float32, input_precision=IO_DOT_PREC)
        du_loc = tl.dot(tl.trans(d_b_c), m_t, out_dtype=tl.float32, input_precision=IO_DOT_PREC)

        if BR == BR_Z:
            dm_tot_z = dm_loc + dm_win
        else:
            ratio: tl.constexpr = BR // BR_Z
            dm_loc_z = tl.sum(
                tl.where(
                    tl.arange(0, ratio)[None, :, None] == 0,
                    tl.reshape(dm_loc, (CT, ratio, BR_Z)),
                    0.0,
                ),
                axis=1,
            )
            dm_tot_z = dm_loc_z + dm_win

        tl.store(d_q_ptr + q_addr, dq_tot, mask=tk_mask)
        tl.store(d_k_ptr + q_addr, dk_loc, mask=tk_mask)
        tl.store(
            d_m_ptr + mz_addr,
            dm_tot_z.to(d_m_ptr.dtype.element_ty),
            mask=valid_t[:, None] & valid_rz[None, :],
        )
        tl.store(d_ur_ptr + r_addr, du_loc, mask=tr_mask)

        d_diff_g = d_a_f * a_mat
        d_g_tile += tl.dot(d_diff_g, e_oh_f, input_precision=OH_DOT_PREC)
        neg_i = tl.sum(d_diff_g, axis=0)
        d_g_tile -= tl.where(e_oh, neg_i[:, None], 0.0)
        rev_d_g_tile = tl.cumsum(d_g_tile, axis=0, reverse=True)
        d_g_raw = tl.sum(tl.where(e_oh, rev_d_g_tile, 0.0), axis=1)
        tl.store(d_g_ptr + tok_base * H + head, d_g_raw, mask=valid_t)


def _unpack_event_ur(
    event_v_new: torch.Tensor,
    inverse_write_pos: torch.Tensor,
    batch: int,
    length: int,
    index_dim: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    eu = event_v_new[0].contiguous() if event_v_new.ndim == 4 else event_v_new.contiguous()
    total_tokens, heads, value_dim = eu.shape
    out = torch.empty((total_tokens, heads, index_dim), device=eu.device, dtype=out_dtype)
    br = max(4, triton.next_power_of_2(index_dim))
    block_n = 128
    _unpack_event_ur_kernel[(triton.cdiv(total_tokens, block_n), heads)](
        eu,
        inverse_write_pos.contiguous(),
        out,
        total_tokens,
        H=heads,
        V=value_dim,
        R=index_dim,
        BR=br,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out.reshape(batch, length, heads, index_dim)


def _broadcast_gamma_exact(gamma: torch.Tensor, batch: int, length: int, heads: int) -> torch.Tensor:
    gf = gamma.float()
    if gf.ndim == 0 or gf.numel() == 1:
        return gf.reshape(1, 1, 1).expand(batch, length, heads)
    if gf.shape == (heads,):
        return gf.view(1, 1, heads).expand(batch, length, heads)
    if gf.shape == (batch, length, heads):
        return gf
    raise ValueError("gamma must be scalar, [H], or [B, T, H].")


def _reduce_gamma_grad(d_gamma_bth: torch.Tensor, orig_shape: torch.Size, orig_dtype: torch.dtype) -> torch.Tensor:
    if len(orig_shape) == 0:
        return d_gamma_bth.sum().to(orig_dtype)
    if orig_shape == (1,):
        return d_gamma_bth.sum().reshape(1).to(orig_dtype)
    if len(orig_shape) == 1:
        return d_gamma_bth.sum(dim=(0, 1)).to(orig_dtype)
    return d_gamma_bth.to(orig_dtype)


class _FastExactProjectedRoutingFn(torch.autograd.Function):
    """Single-pass Dual-Chunk BF16 TC Exact Projected State Routing autograd op."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta_eff: torch.Tensor,
        address: torch.Tensor,
        index_proj: torch.Tensor,
        gamma: torch.Tensor,
        initial_state: torch.Tensor | None,
        write_idx: torch.Tensor,
        forced_read_idx: torch.Tensor | None,
        forced_read_weight: torch.Tensor | None,
        read_topk: int,
        routing_chunk_size: int,
        write_chunk_size: int,
        scale: float,
        route_scale: float,
        tie_break_epsilon: float,
        output_final_state: bool,
        deterministic_tape: bool,
        rms_norm_dynamic: bool,
        rerank_topk: int | None,
        rerank_mode: str = "mask",
        dyn_norm_mode: str | None = None,
        dyn_bound: float = 2.0,
        dyn_tau: float = 0.05,
        vjp_bv: int = 128,
        vjp_num_warps: int = 4,
        mask_unwritten_reads: bool = False,
        adaptive_k_mode: str = "none",
        adaptive_k_min: int = 2,
        adaptive_k_tau: float = 0.75,
        pending_active_edges: torch.Tensor | None = None,
        v_pregated: bool = False,
        boundary_only_index: bool = False,
    ):
        batch, length, heads, key_dim = q.shape
        value_dim = v.shape[-1]
        num_experts = address.shape[-2]
        index_dim = index_proj.shape[-1]
        has_init = initial_state is not None
        io_dtype = q.dtype
        eff_dyn_mode = dyn_norm_mode if dyn_norm_mode is not None else ("rms" if rms_norm_dynamic else "none")
        if eff_dyn_mode not in ("none", "rms", "tanh_cal"):
            raise ValueError(f"Unsupported dyn_norm_mode: {eff_dyn_mode}")
        if rerank_mode not in ("mask", "cand_sparse", "exact_margin_prune"):
            raise ValueError(f"Unsupported rerank_mode: {rerank_mode}")
        if adaptive_k_mode not in ("none", "nucleus", "sparsemax", "entmax15", "softmax_scaled"):
            raise ValueError(f"Unsupported adaptive_k_mode: {adaptive_k_mode}")
        use_adaptive_k = (adaptive_k_mode != "none") and (forced_read_idx is None) and (read_topk > 1)

        # 1. Shared write-only WY/UT transition (exact, zero-sort)
        wcomp = build_write_plan_components(write_idx, num_experts, chunk_size=write_chunk_size)
        event_k, event_v, event_g, event_beta = gather_compact_kvgb(k, v, g, beta_eff, wcomp["sorted_token_ids"])
        cu_seqlens = wcomp["cu_seqlens"]
        cu_seqlens_pad = wcomp["cu_seqlens_pad"]
        chunk_indices = wcomp["chunk_indices"]
        chunk_offsets_h = wcomp["chunk_prefix"].to(torch.long)
        event_g_cumsum = chunk_local_cumsum(
            g=event_g,
            chunk_size=write_chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens_pad,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
            use_gate=False,
        )
        if v_pregated:
            w_wy, u_wy, A_wy = chunk_ew_fwd_intra(
                k=event_k,
                v_pre=event_v,
                g=event_g_cumsum,
                beta=event_beta,
                cu_seqlens=cu_seqlens_pad,
                chunk_indices=chunk_indices,
                chunk_size=write_chunk_size,
            )
        else:
            w_wy, u_wy, A_wy = chunk_gated_delta_rule_fwd_intra(
                k=event_k,
                v=event_v,
                g=event_g_cumsum,
                beta=event_beta,
                cu_seqlens=cu_seqlens_pad,
                chunk_indices=chunk_indices,
                chunk_size=write_chunk_size,
            )
        compact_initial = None
        if has_init:
            compact_initial = (
                initial_state.permute(0, 2, 1, 3, 4)
                .reshape(batch * num_experts, heads, key_dim, value_dim)
                .contiguous()
            )
        chunk_states, event_v_new, compact_final = chunk_gated_delta_rule_fwd_h(
            k=event_k,
            w=w_wy,
            u=u_wy,
            g=event_g_cumsum,
            initial_state=compact_initial,
            output_final_state=output_final_state,
            chunk_size=write_chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets_h,
        )

        # 2. Extract pre-tile boundary index Z_pre [B, N_tiles, H, K, E, R]
        boundary_z = extract_boundary_index_fwd(
            chunk_states=chunk_states,
            event_k=event_k,
            event_v_new=event_v_new,
            event_g_cumsum=event_g_cumsum,
            initial_state=initial_state,
            rank_table=wcomp["rank_table"],
            chunk_prefix=wcomp["chunk_prefix"],
            chunk_offsets=wcomp["chunk_offsets"],
            refresh_interval=routing_chunk_size,
            num_experts=num_experts,
            index_dim=index_dim,
            chunk_size=write_chunk_size,
            out_dtype=io_dtype,
            chunk_indices=wcomp["chunk_indices"],
            chunk_lengths=wcomp["chunk_lengths"],
        )

        # 3. Dual-Chunk exact projected dynamic score
        if address.ndim == 3:
            addr_flat = address.permute(1, 0, 2).reshape(num_experts, heads * key_dim).to(io_dtype)
            static_mean = (
                F.linear(q.contiguous().reshape(batch * length, heads * key_dim), addr_flat)
                .float()
                .reshape(batch, length, num_experts)
                * (route_scale / float(heads))
            )
        else:
            q_mean_f = q.mean(dim=2, dtype=torch.float32)
            static_mean = F.linear(q_mean_f, address.float()) * route_scale  # [B, T, E]
        if index_proj.ndim == 3:
            m_io = fused_per_head_index_proj_fwd(q, index_proj.to(io_dtype))
        else:
            m_io = torch.matmul(q, index_proj.to(io_dtype)).contiguous()  # [B, T, H, R]
        written_mask = (
            compute_causal_written_mask(write_idx, num_experts, has_initial_state=has_init)
            if mask_unwritten_reads
            else None
        )
        static_for_cand = (
            torch.where(written_mask, static_mean, torch.full_like(static_mean, -1.0e4))
            if written_mask is not None
            else static_mean
        )

        cand_valid = None
        if rerank_mode == "exact_margin_prune" and forced_read_idx is None:
            if eff_dyn_mode != "tanh_cal":
                raise ValueError("rerank_mode='exact_margin_prune' requires dyn_norm_mode='tanh_cal'")
            k_cap = int(rerank_topk) if rerank_topk is not None else min(6, num_experts)
            if read_topk <= k_cap < num_experts:
                cand_idx_safe, cand_valid_safe, prune_stats = build_exact_safe_candidates(
                    static_for_cand,
                    gamma,
                    read_topk=read_topk,
                    scale=scale,
                    dyn_bound=dyn_bound,
                    tie_break_epsilon=tie_break_epsilon,
                    max_cand=k_cap,
                )
                if prune_stats["exact_safe_fraction"] >= 1.0:
                    use_rerank = True
                    cand_idx = cand_idx_safe
                    cand_valid = cand_valid_safe
                    static_score_in = static_mean.gather(-1, cand_idx.long()).contiguous()
                    score_e = k_cap
                else:
                    use_rerank = False
                    cand_idx = torch.empty(0, device=q.device, dtype=torch.int32)
                    static_score_in = static_mean
                    score_e = num_experts
            else:
                use_rerank = False
                cand_idx = torch.empty(0, device=q.device, dtype=torch.int32)
                static_score_in = static_mean
                score_e = num_experts
        elif (
            rerank_topk is not None
            and forced_read_idx is None
            and read_topk <= rerank_topk < num_experts
        ):
            use_rerank = True
            e_arange = torch.arange(num_experts, device=q.device, dtype=static_mean.dtype)
            cand_idx = torch.topk(
                static_for_cand - tie_break_epsilon * e_arange, k=rerank_topk, dim=-1, sorted=True
            ).indices.to(torch.int32).contiguous()
            static_score_in = static_mean.gather(-1, cand_idx.long()).contiguous()
            score_e = rerank_topk
        else:
            use_rerank = False
            cand_idx = torch.empty(0, device=q.device, dtype=torch.int32)
            static_score_in = static_mean
            score_e = num_experts

        ur_orig = _unpack_event_ur(event_v_new, wcomp["inverse_write_pos"], batch, length, index_dim, io_dtype)
        num_tiles = ceil(length / routing_chunk_size)
        dynamic_raw = torch.empty((batch, length, heads, score_e), device=q.device, dtype=torch.float32)
        bk = max(16, triton.next_power_of_2(key_dim))
        use_cand_sparse = (
            use_rerank
            and rerank_mode in ("cand_sparse", "exact_margin_prune")
            and q.is_cuda
            and triton is not None
        )
        if boundary_only_index:
            # Strict single-mechanism Exact-to-Boundary intervention: freeze index refresh to
            # tile boundaries while keeping write-only EW, NegEig, Decay, RMS, and Entmax15 intact.
            g_orig = torch.empty(0, device=q.device, dtype=torch.float32)
            cand_valid_i8 = torch.empty(0, device=q.device, dtype=torch.int8)
            g_tile = torch.zeros((batch, length, heads, num_experts), device=q.device, dtype=torch.float32)
            dyn_all = window_proj_dyn_fwd(q, m_io, boundary_z, routing_chunk_size).float()
            if use_rerank:
                dynamic_raw = dyn_all.gather(-1, cand_idx.long().unsqueeze(2).expand(batch, length, heads, score_e)).contiguous()
            else:
                dynamic_raw = dyn_all.contiguous()
        elif use_cand_sparse:
            g_orig = g.float().contiguous()
            g_tile = torch.empty((batch, length, heads, score_e), device=q.device, dtype=torch.float32)
            has_valid_mask = cand_valid is not None
            cand_valid_i8 = (
                cand_valid.to(torch.int8).contiguous()
                if has_valid_mask
                else torch.empty(0, device=q.device, dtype=torch.int8)
            )
            br_m = max(4, triton.next_power_of_2(index_dim))
            _cand_sparse_dual_chunk_fwd_kernel[(batch * num_tiles, heads)](
                q.contiguous(),
                k.contiguous(),
                m_io,
                ur_orig.contiguous(),
                g_orig,
                write_idx.contiguous(),
                boundary_z.contiguous(),
                cand_idx,
                cand_valid_i8 if has_valid_mask else cand_idx,
                dynamic_raw,
                g_tile,
                length,
                num_tiles,
                num_experts,
                H=heads,
                K=key_dim,
                R=index_dim,
                CT=routing_chunk_size,
                BK=bk,
                BR_M=br_m,
                KC=score_e,
                HAS_VALID_MASK=has_valid_mask,
                num_warps=4,
            )
        else:
            g_orig = torch.empty(0, device=q.device, dtype=torch.float32)
            cand_valid_i8 = torch.empty(0, device=q.device, dtype=torch.int8)
            g_tile = torch.empty((batch, length, heads, num_experts), device=q.device, dtype=torch.float32)
            br = max(16, triton.next_power_of_2(index_dim))
            br_z = max(4, triton.next_power_of_2(index_dim))
            be = max(16, triton.next_power_of_2(num_experts))
            _exact_dual_chunk_fused_fwd_kernel[(batch * num_tiles, heads)](
                q.contiguous(),
                k.contiguous(),
                m_io,
                ur_orig.contiguous(),
                g.float().contiguous(),
                write_idx.contiguous(),
                boundary_z.contiguous(),
                cand_idx if use_rerank else write_idx.contiguous(),
                dynamic_raw,
                g_tile,
                length,
                num_tiles,
                num_experts,
                H=heads,
                K=key_dim,
                R=index_dim,
                CT=routing_chunk_size,
                BK=bk,
                BR=br,
                BR_Z=br_z,
                BE=be,
                BER=be * br_z,
                HAS_CAND=use_rerank,
                KC=score_e if use_rerank else 1,
                IO_DOT_PREC="ieee" if q.dtype == torch.float32 else "tf32",
                OH_DOT_PREC="ieee" if (q.dtype == torch.float32 or not IS_TF32_SUPPORTED) else "tf32",
                num_warps=4,
            )

        wm_in = (
            (written_mask.gather(-1, cand_idx.long()) if use_rerank else written_mask)
            if written_mask is not None
            else None
        )
        use_fused_score = (
            q.is_cuda
            and triton is not None
            and 2 <= read_topk <= 8
            and forced_read_idx is None
            and forced_read_weight is None
            and eff_dyn_mode in ("none", "rms")
            and cand_valid is None
            and (
                (gamma.ndim == 1 and gamma.numel() == heads)
                or (gamma.ndim == 3 and gamma.shape == (batch, length, heads))
            )
        )
        if use_fused_score:
            dyn_inv_rms, dyn_mean_in, shared_in, rel_read_idx, read_weight = fused_dyn_score_top2_fwd(
                static_score_in,
                dynamic_raw,
                gamma,
                scale=scale,
                rms_norm_dynamic=(eff_dyn_mode == "rms"),
                compute_top2=True,
                written_mask=wm_in,
                read_topk=read_topk,
                adaptive_k=use_adaptive_k,
                adaptive_k_mode=adaptive_k_mode if use_adaptive_k else "none",
                adaptive_k_min=adaptive_k_min,
                adaptive_k_tau=adaptive_k_tau,
            )
        else:
            if eff_dyn_mode == "rms":
                dyn_inv_rms = torch.rsqrt(dynamic_raw.square().mean(dim=-1, keepdim=True) + 1e-6)
                dynamic_eff = (dynamic_raw * dyn_inv_rms) * scale
            elif eff_dyn_mode == "tanh_cal":
                dyn_inv_rms = torch.tanh(dynamic_raw / max(float(dyn_tau), 1e-6))
                dynamic_eff = (float(scale) * float(dyn_bound)) * dyn_inv_rms
            else:
                dyn_inv_rms = torch.empty(0, device=q.device)
                dynamic_eff = dynamic_raw
            gamma_bth = _broadcast_gamma_exact(gamma, batch, length, heads)
            dyn_mean_in = (gamma_bth.unsqueeze(-1) * dynamic_eff).mean(dim=2)
            shared_in = static_score_in + dyn_mean_in
            if wm_in is not None:
                shared_in = torch.where(wm_in, shared_in, torch.full_like(shared_in, -1.0e4))
            if forced_read_idx is None:
                if use_rerank and cand_valid is not None:
                    sel_scores = torch.where(
                        cand_valid,
                        shared_in - tie_break_epsilon * cand_idx.float(),
                        torch.full_like(shared_in, -1.0e9),
                    )
                elif use_rerank:
                    sel_scores = shared_in - tie_break_epsilon * cand_idx.float()
                else:
                    e_arange = torch.arange(score_e, device=q.device, dtype=shared_in.dtype)
                    sel_scores = shared_in - tie_break_epsilon * e_arange
                rel_read_idx = torch.topk(sel_scores, k=read_topk, dim=-1, sorted=True).indices.to(torch.int32)
            else:
                rel_read_idx = forced_read_idx.to(device=q.device, dtype=torch.int32).contiguous()
            sel_vals = shared_in.gather(-1, rel_read_idx.long().clamp_min(0))
            if forced_read_weight is not None:
                read_weight = forced_read_weight.to(device=q.device, dtype=torch.float32).contiguous()
            elif use_adaptive_k:
                if adaptive_k_mode == "sparsemax":
                    z = sel_vals * float(adaptive_k_tau)
                    csum = torch.cumsum(z, dim=-1)
                    k_1 = torch.arange(1, read_topk + 1, device=q.device, dtype=z.dtype)
                    cond = (1.0 + k_1 * z) > csum
                    k_star = cond.sum(dim=-1, keepdim=True).clamp_min(1)
                    sum_star = csum.gather(-1, (k_star - 1).long())
                    theta = (sum_star - 1.0) / k_star.to(z.dtype)
                    k_pos = torch.arange(read_topk, device=q.device)
                    act_mask = k_pos < k_star
                    read_weight = torch.where(act_mask, (z - theta).clamp_min(0.0), torch.zeros_like(z))
                    rel_read_idx = torch.where(act_mask, rel_read_idx, torch.full_like(rel_read_idx, -1))
                elif adaptive_k_mode == "entmax15":
                    u = (sel_vals - sel_vals[..., :1]) * (0.5 * float(adaptive_k_tau))
                    k_1 = torch.arange(1, read_topk + 1, device=q.device, dtype=u.dtype)
                    csum = torch.cumsum(u, dim=-1)
                    csum2 = torch.cumsum(u * u, dim=-1)
                    mean_m = csum / k_1
                    ss_m = (csum2 - k_1 * mean_m * mean_m).clamp_min(0.0)
                    f_at_um = ss_m + k_1 * (mean_m - u).square()
                    cond = f_at_um < 1.0
                    k_star = cond.sum(dim=-1, keepdim=True).clamp_min(1)
                    mean_star = mean_m.gather(-1, (k_star - 1).long())
                    ss_star = ss_m.gather(-1, (k_star - 1).long())
                    theta = mean_star - torch.sqrt((1.0 - ss_star).clamp_min(0.0) / k_star.to(u.dtype))
                    k_pos = torch.arange(read_topk, device=q.device)
                    act_mask = k_pos < k_star
                    read_weight = torch.where(act_mask, (u - theta).clamp_min(0.0).square(), torch.zeros_like(u))
                    rel_read_idx = torch.where(act_mask, rel_read_idx, torch.full_like(rel_read_idx, -1))
                elif adaptive_k_mode == "softmax_scaled":
                    read_weight = torch.softmax(sel_vals * float(adaptive_k_tau), dim=-1)
                else:
                    p_top = torch.softmax(sel_vals, dim=-1)
                    cum_before = torch.cumsum(p_top, dim=-1) - p_top
                    k_pos = torch.arange(read_topk, device=q.device)
                    k_min_eff = max(1, min(int(adaptive_k_min), int(read_topk)))
                    act_mask = (k_pos < k_min_eff) | (cum_before < float(adaptive_k_tau))
                    sel_masked = torch.where(act_mask, sel_vals, torch.full_like(sel_vals, -1.0e9))
                    read_weight = torch.softmax(sel_masked, dim=-1)
                    read_weight = torch.where(act_mask, read_weight, torch.zeros_like(read_weight))
                    rel_read_idx = torch.where(act_mask, rel_read_idx, torch.full_like(rel_read_idx, -1))
            else:
                if (rel_read_idx < 0).any():
                    act_mask = rel_read_idx >= 0
                    sel_masked = torch.where(act_mask, sel_vals, torch.full_like(sel_vals, -1.0e9))
                    read_weight = torch.where(act_mask, torch.softmax(sel_masked, dim=-1), torch.zeros_like(sel_vals))
                else:
                    read_weight = torch.softmax(sel_vals, dim=-1)

        if use_rerank:
            if use_adaptive_k:
                gathered_ridx = cand_idx.gather(-1, rel_read_idx.long().clamp_min(0)).to(torch.int32)
                read_idx = torch.where(rel_read_idx >= 0, gathered_ridx, torch.full_like(gathered_ridx, -1)).contiguous()
            else:
                read_idx = cand_idx.gather(-1, rel_read_idx.long()).to(torch.int32).contiguous()
            dyn_mean = torch.zeros_like(static_mean, dtype=dyn_mean_in.dtype)
            dyn_mean.scatter_(-1, cand_idx.long(), dyn_mean_in)
            shared_scores = torch.full_like(static_mean, -1.0e4, dtype=shared_in.dtype)
            shared_scores.scatter_(-1, cand_idx.long(), shared_in)
        else:
            read_idx = rel_read_idx
            dyn_mean = dyn_mean_in
            shared_scores = shared_in

        if pending_active_edges is not None:
            with torch.no_grad():
                pending_active_edges[0].add_((read_idx >= 0).sum().to(pending_active_edges.dtype))
                pending_active_edges[1].add_(float(batch * length))

        # 4. Sparse content readout reusing the exact same write transition
        plans = build_read_plan_from_write_components(
            wcomp, read_idx, num_experts, chunk_size=write_chunk_size, has_initial_state=has_init
        )
        num_streams = batch * num_experts
        owner_queue = build_compact_owner_queue(
            plans.owner_offsets, plans.num_chunks, plans.num_edges, offset_base=1, rows_per_task=256
        )
        init_queue = (
            build_compact_owner_queue(
                plans.init_offsets, num_streams, plans.num_edges, offset_base=0, rows_per_task=256
            )
            if has_init
            else None
        )
        output = compact_owner_readout_fwd_tc(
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
            chunk_size=write_chunk_size,
            scale=scale,
            init_offsets=plans.init_offsets,
            num_streams=num_streams,
            query_tile=32,
            rows_per_task=256,
            bv=128,
            owner_queue=owner_queue,
            init_queue=init_queue,
            read_idx=read_idx if use_adaptive_k else None,
        )

        final_state = None
        if output_final_state and compact_final is not None:
            final_state = (
                compact_final.reshape(batch, num_experts, heads, key_dim, value_dim)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
            )

        saved_init = initial_state if has_init else torch.empty(0, device=q.device, dtype=io_dtype)
        saved_cinit = compact_initial if has_init else torch.empty(0, device=q.device, dtype=io_dtype)
        saved_wm = wm_in.to(torch.int8).contiguous() if wm_in is not None else torch.empty(0, device=q.device, dtype=torch.int8)
        ctx.save_for_backward(
            q,
            k,
            g_orig,
            event_k,
            event_v,
            event_g,
            event_beta,
            address,
            index_proj,
            gamma,
            w_wy,
            A_wy,
            event_v_new,
            event_g_cumsum,
            chunk_states,
            boundary_z,
            m_io,
            ur_orig,
            g_tile,
            dynamic_raw,
            dyn_inv_rms,
            write_idx,
            read_idx,
            rel_read_idx,
            cand_idx,
            cand_valid_i8,
            read_weight,
            saved_init,
            saved_cinit,
            saved_wm,
        )
        ctx.wcomp = wcomp
        ctx.plans = plans
        ctx.owner_queue = owner_queue
        ctx.init_queue = init_queue
        ctx.has_init = has_init
        ctx.num_experts = num_experts
        ctx.routing_chunk_size = routing_chunk_size
        ctx.write_chunk_size = write_chunk_size
        ctx.scale = scale
        ctx.route_scale = route_scale
        ctx.deterministic_tape = deterministic_tape
        ctx.rms_norm_dynamic = rms_norm_dynamic
        ctx.eff_dyn_mode = eff_dyn_mode
        ctx.dyn_bound = float(dyn_bound)
        ctx.dyn_tau = max(float(dyn_tau), 1e-6)
        ctx.use_fused_score = use_fused_score
        ctx.has_wm = wm_in is not None
        ctx.use_rerank = use_rerank
        ctx.use_cand_sparse = use_cand_sparse
        ctx.has_cand_valid = cand_valid is not None
        ctx.rerank_topk = score_e if use_rerank else 1
        ctx.vjp_bv = int(vjp_bv)
        ctx.vjp_num_warps = int(vjp_num_warps)
        ctx.use_adaptive_k = bool(use_adaptive_k)
        ctx.adaptive_k_mode = str(adaptive_k_mode) if use_adaptive_k else "none"
        ctx.adaptive_k_tau = float(adaptive_k_tau)
        ctx.v_pregated = bool(v_pregated)
        ctx.boundary_only_index = bool(boundary_only_index)
        ctx.mark_non_differentiable(read_idx)
        return output, final_state, read_idx, read_weight, shared_scores, static_mean, dyn_mean

    @staticmethod
    def backward(
        ctx,
        grad_output: torch.Tensor | None,
        grad_final_state: torch.Tensor | None,
        grad_read_idx: torch.Tensor | None,
        grad_read_weight: torch.Tensor | None,
        grad_shared_scores: torch.Tensor | None,
        grad_static_mean: torch.Tensor | None,
        grad_dyn_mean: torch.Tensor | None,
    ):
        del grad_read_idx
        (
            q,
            k,
            g_orig,
            event_k,
            event_v,
            event_g,
            event_beta,
            address,
            index_proj,
            gamma,
            w_wy,
            A_wy,
            event_v_new,
            event_g_cumsum,
            chunk_states,
            boundary_z,
            m_io,
            ur_orig,
            g_tile,
            dynamic_raw,
            dyn_inv_rms,
            write_idx,
            read_idx,
            rel_read_idx,
            cand_idx,
            cand_valid_i8,
            read_weight,
            saved_init,
            saved_cinit,
            saved_wm,
        ) = ctx.saved_tensors
        wcomp = ctx.wcomp
        plans = ctx.plans
        has_init = ctx.has_init
        num_experts = ctx.num_experts
        routing_chunk_size = ctx.routing_chunk_size
        write_chunk_size = ctx.write_chunk_size
        scale = ctx.scale
        route_scale = ctx.route_scale
        batch, length, heads, key_dim = q.shape
        value_dim = event_v.shape[-1]
        index_dim = index_proj.shape[-1]
        num_streams = batch * num_experts
        num_chunks = int(wcomp["num_chunks"])
        num_events = int(wcomp["num_events"])
        initial_state = saved_init if has_init else None
        compact_initial = saved_cinit if has_init else None

        # 1. Content sparse readout VJP
        if grad_output is not None:
            d_q_read, d_ek, d_eu, d_eg, d_h, d_init_read, d_rw_content = compact_owner_readout_vjp_tc(
                grad_output=grad_output,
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
                chunk_size=write_chunk_size,
                scale=scale,
                init_offsets=plans.init_offsets,
                num_streams=num_streams,
                query_tile=64,
                rows_per_task=256,
                bv=ctx.vjp_bv,
                deterministic_tape=ctx.deterministic_tape,
                owner_queue=ctx.owner_queue,
                init_queue=ctx.init_queue,
                keep_fp32_grads=True,
                vjp_num_warps=ctx.vjp_num_warps,
                read_idx=read_idx if ctx.use_adaptive_k else None,
            )
        else:
            d_q_read = torch.zeros_like(q, dtype=torch.float32)
            d_ek = torch.zeros((num_events, heads, key_dim), device=q.device, dtype=torch.float32)
            d_eu = torch.zeros((num_events, heads, value_dim), device=q.device, dtype=torch.float32)
            d_eg = torch.zeros((num_events, heads), device=q.device, dtype=torch.float32)
            d_h = torch.zeros((num_chunks, heads, key_dim, value_dim), device=q.device, dtype=torch.float32)
            d_init_read = None
            d_rw_content = torch.zeros_like(read_weight, dtype=torch.float32)

        # 2. Routing softmax & static/dynamic score VJP
        d_rw_total = d_rw_content.float()
        if grad_read_weight is not None:
            d_rw_total = d_rw_total + grad_read_weight.float()
        use_rerank = ctx.use_rerank
        if use_rerank:
            g_shared_in = grad_shared_scores.gather(-1, cand_idx.long()) if grad_shared_scores is not None else None
            g_static_in = grad_static_mean.gather(-1, cand_idx.long()) if grad_static_mean is not None else None
            g_dyn_in = grad_dyn_mean.gather(-1, cand_idx.long()) if grad_dyn_mean is not None else None
            score_e = ctx.rerank_topk
        else:
            g_shared_in = grad_shared_scores
            g_static_in = grad_static_mean
            g_dyn_in = grad_dyn_mean
            score_e = num_experts
        if ctx.use_fused_score:
            d_static_in, d_dyn, d_gamma = fused_dyn_score_top2_bwd(
                d_rw_total,
                rel_read_idx,
                read_weight,
                g_shared_in,
                g_static_in,
                g_dyn_in,
                dynamic_raw,
                dyn_inv_rms,
                gamma,
                scale=scale,
                rms_norm_dynamic=(ctx.eff_dyn_mode == "rms"),
                written_mask=saved_wm if ctx.has_wm else None,
                adaptive_k_mode=ctx.adaptive_k_mode,
                adaptive_k_tau=ctx.adaptive_k_tau,
            )
        else:
            if ctx.adaptive_k_mode == "sparsemax":
                act_m = rel_read_idx >= 0
                n_act = act_m.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                mean_dw = torch.where(act_m, d_rw_total, torch.zeros_like(d_rw_total)).sum(dim=-1, keepdim=True) / n_act
                d_sel = torch.where(act_m, float(ctx.adaptive_k_tau) * (d_rw_total - mean_dw), torch.zeros_like(d_rw_total))
            elif ctx.adaptive_k_mode == "entmax15":
                act_m = rel_read_idx >= 0
                sq_w = torch.where(act_m, read_weight.clamp_min(0.0).sqrt(), torch.zeros_like(read_weight))
                sum_sq = sq_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                mean_dw = (sq_w * d_rw_total).sum(dim=-1, keepdim=True) / sum_sq
                d_sel = torch.where(act_m, float(ctx.adaptive_k_tau) * sq_w * (d_rw_total - mean_dw), torch.zeros_like(d_rw_total))
            elif ctx.adaptive_k_mode == "softmax_scaled":
                dot_rw = (read_weight * d_rw_total).sum(dim=-1, keepdim=True)
                d_sel = float(ctx.adaptive_k_tau) * read_weight * (d_rw_total - dot_rw)
            else:
                dot_rw = (read_weight * d_rw_total).sum(dim=-1, keepdim=True)
                d_sel = read_weight * (d_rw_total - dot_rw)
            d_shared = torch.zeros((batch, length, score_e), device=q.device, dtype=torch.float32)
            if ctx.use_adaptive_k:
                d_sel = torch.where(rel_read_idx >= 0, d_sel, torch.zeros_like(d_sel))
                d_shared.scatter_add_(-1, rel_read_idx.long().clamp_min(0), d_sel)
            else:
                d_shared.scatter_add_(-1, rel_read_idx.long(), d_sel)
            if g_shared_in is not None:
                d_shared = d_shared + g_shared_in.float()
            d_static_in = d_shared + (0.0 if g_static_in is None else g_static_in.float())
            d_dyn_mean = d_shared + (0.0 if g_dyn_in is None else g_dyn_in.float())
            d_dyn_ph_scaled = (d_dyn_mean / float(heads)).unsqueeze(2).expand(batch, length, heads, score_e)
            gamma_bth = _broadcast_gamma_exact(gamma, batch, length, heads)
            if ctx.eff_dyn_mode == "rms":
                u_norm = dynamic_raw * dyn_inv_rms
                dynamic_eff = u_norm * scale
            elif ctx.eff_dyn_mode == "tanh_cal":
                u_norm = dyn_inv_rms
                dynamic_eff = (scale * ctx.dyn_bound) * u_norm
            else:
                u_norm = dynamic_raw
                dynamic_eff = dynamic_raw
            d_gamma_bth = (d_dyn_ph_scaled * dynamic_eff).sum(dim=-1)
            d_gamma = _reduce_gamma_grad(d_gamma_bth, gamma.shape, gamma.dtype)
            d_dyn_eff = d_dyn_ph_scaled * gamma_bth.unsqueeze(-1)
            if ctx.eff_dyn_mode == "rms":
                d_u = d_dyn_eff * scale
                c_rms = (d_u * u_norm).mean(dim=-1, keepdim=True)
                d_dyn = (dyn_inv_rms * (d_u - u_norm * c_rms)).contiguous()
            elif ctx.eff_dyn_mode == "tanh_cal":
                d_dyn = (
                    d_dyn_eff * ((scale * ctx.dyn_bound / ctx.dyn_tau) * (1.0 - u_norm * u_norm))
                ).contiguous()
            else:
                d_dyn = d_dyn_eff.contiguous()
        if use_rerank:
            d_static_mean = torch.zeros((batch, length, num_experts), device=q.device, dtype=torch.float32)
            d_static_mean.scatter_add_(-1, cand_idx.long(), d_static_in)
            if grad_static_mean is not None:
                # Preserve any direct gradient on non-candidate static_mean entries
                mask_c = torch.zeros_like(d_static_mean, dtype=torch.bool)
                mask_c.scatter_(-1, cand_idx.long(), True)
                d_static_mean = d_static_mean + torch.where(mask_c, 0.0, grad_static_mean.float())
        else:
            d_static_mean = d_static_in

        d_static_s = d_static_mean * (route_scale / float(heads))  # [B, T, E]
        if address.ndim == 3:
            ds_flat_q = d_static_s.reshape(-1, num_experts).to(q.dtype)
            q_flat_q = q.contiguous().reshape(-1, heads * key_dim)
            d_address = (
                torch.matmul(ds_flat_q.t(), q_flat_q)
                .reshape(num_experts, heads, key_dim)
                .permute(1, 0, 2)
                .contiguous()
                .to(address.dtype)
            )
            addr_flat_q = address.permute(1, 0, 2).reshape(num_experts, heads * key_dim).to(q.dtype)
            d_q_static = torch.matmul(ds_flat_q, addr_flat_q).reshape(batch, length, heads, key_dim).float()
        else:
            q_sum_h = q.sum(dim=2, dtype=torch.float32)  # [B, T, K]
            d_address = torch.matmul(
                d_static_s.reshape(-1, num_experts).t(),
                q_sum_h.reshape(-1, key_dim),
            ).to(address.dtype)
            d_q_static = torch.matmul(d_static_s, address.float()).unsqueeze(2)  # [B, T, 1, K]

        # 3. Dual-Chunk analytic Triton VJP
        num_tiles = ceil(length / routing_chunk_size)
        bk = max(16, triton.next_power_of_2(key_dim))
        if ctx.boundary_only_index:
            if use_rerank:
                d_dyn_full = torch.zeros((batch, length, heads, num_experts), device=q.device, dtype=torch.float32)
                d_dyn_full.scatter_add_(
                    -1,
                    cand_idx.long().unsqueeze(2).expand(batch, length, heads, ctx.rerank_topk),
                    d_dyn.float(),
                )
            else:
                d_dyn_full = d_dyn.float()
            d_q_dyn, d_m_f32, d_boundary_z = window_proj_dyn_bwd(
                d_dyn_full, q, m_io, boundary_z, routing_chunk_size
            )
            d_m_io = d_m_f32.to(q.dtype)
            d_k_local = torch.zeros((batch, length, heads, key_dim), device=q.device, dtype=torch.float32)
            d_ur_local = torch.zeros((batch, length, heads, index_dim), device=q.device, dtype=torch.float32)
            d_g_local = torch.zeros((batch, length, heads), device=q.device, dtype=torch.float32)
        elif ctx.use_cand_sparse:
            d_q_dyn = torch.empty((batch, length, heads, key_dim), device=q.device, dtype=torch.float32)
            d_k_local = torch.empty((batch, length, heads, key_dim), device=q.device, dtype=torch.float32)
            d_m_io = torch.empty((batch, length, heads, index_dim), device=q.device, dtype=q.dtype)
            d_ur_local = torch.empty((batch, length, heads, index_dim), device=q.device, dtype=torch.float32)
            d_g_local = torch.empty((batch, length, heads), device=q.device, dtype=torch.float32)
            d_boundary_z = torch.zeros(
                (batch, num_tiles, heads, key_dim, num_experts, index_dim),
                device=q.device,
                dtype=torch.float32,
            )
            br_m = max(4, triton.next_power_of_2(index_dim))
            _cand_sparse_dual_chunk_bwd_kernel[(batch * num_tiles, heads)](
                d_dyn,
                q.contiguous(),
                k.contiguous(),
                m_io,
                ur_orig,
                g_orig,
                write_idx.contiguous(),
                boundary_z.contiguous(),
                cand_idx,
                cand_valid_i8 if ctx.has_cand_valid else cand_idx,
                g_tile,
                d_q_dyn,
                d_k_local,
                d_m_io,
                d_ur_local,
                d_g_local,
                d_boundary_z,
                length,
                num_tiles,
                num_experts,
                H=heads,
                K=key_dim,
                R=index_dim,
                CT=routing_chunk_size,
                BK=bk,
                BR_M=br_m,
                KC=ctx.rerank_topk,
                HAS_VALID_MASK=ctx.has_cand_valid,
                num_warps=4,
            )
        else:
            d_q_dyn = torch.empty((batch, length, heads, key_dim), device=q.device, dtype=torch.float32)
            d_k_local = torch.empty((batch, length, heads, key_dim), device=q.device, dtype=torch.float32)
            d_m_io = torch.empty((batch, length, heads, index_dim), device=q.device, dtype=q.dtype)
            d_ur_local = torch.empty((batch, length, heads, index_dim), device=q.device, dtype=torch.float32)
            d_g_local = torch.empty((batch, length, heads), device=q.device, dtype=torch.float32)
            d_boundary_z = torch.empty(
                (batch, num_tiles, heads, key_dim, num_experts, index_dim),
                device=q.device,
                dtype=torch.float32,
            )
            br = max(16, triton.next_power_of_2(index_dim))
            br_z = max(4, triton.next_power_of_2(index_dim))
            be = max(16, triton.next_power_of_2(num_experts))
            _exact_dual_chunk_fused_bwd_kernel[(batch * num_tiles, heads)](
                d_dyn,
                q.contiguous(),
                k.contiguous(),
                m_io,
                ur_orig,
                write_idx.contiguous(),
                boundary_z.contiguous(),
                g_tile,
                cand_idx if use_rerank else write_idx.contiguous(),
                d_q_dyn,
                d_k_local,
                d_m_io,
                d_ur_local,
                d_g_local,
                d_boundary_z,
                length,
                num_tiles,
                num_experts,
                H=heads,
                K=key_dim,
                R=index_dim,
                CT=routing_chunk_size,
                BK=bk,
                BR=br,
                BR_Z=br_z,
                BE=be,
                BER=be * br_z,
                HAS_CAND=use_rerank,
                KC=ctx.rerank_topk if use_rerank else 1,
                IO_DOT_PREC="ieee" if q.dtype == torch.float32 else "tf32",
                OH_DOT_PREC="ieee" if (q.dtype == torch.float32 or not IS_TF32_SUPPORTED) else "tf32",
                num_warps=int(_EXACT_BWD_NUM_WARPS),
                # Hopper sm90 Triton 3.5.0 rejects TF32 wgmma / num_stages>=2 for FP32 BR=16 tiles
                num_stages=1 if q.dtype == torch.float32 else int(_EXACT_BWD_NUM_STAGES),
            )

        # 4. Projection gradients for index_proj and merged d_q
        if index_proj.ndim == 3:
            d_q_m, d_index_proj = fused_per_head_index_proj_bwd(q, d_m_io, index_proj)
        else:
            d_index_proj = torch.matmul(
                q.reshape(-1, key_dim).t(),
                d_m_io.reshape(-1, index_dim),
            ).to(index_proj.dtype)
            d_q_m = torch.matmul(d_m_io, index_proj.to(q.dtype).t()).float()
        d_q = (d_q_read.float() + d_q_static + d_q_m + d_q_dyn).to(q.dtype)

        # 5. Owner-parallel rank-coalesced dZ_pre VJP
        d_h_r, d_ek_idx, d_eu_r_idx, d_eg_idx, d_init_r = extract_boundary_index_bwd(
            grad_z=d_boundary_z,
            chunk_states=chunk_states,
            event_k=event_k,
            event_v_new=event_v_new,
            event_g_cumsum=event_g_cumsum,
            rank_table=wcomp["rank_table"],
            chunk_prefix=wcomp["chunk_prefix"],
            chunk_offsets=wcomp["chunk_offsets"],
            chunk_lengths=wcomp["chunk_lengths"],
            refresh_interval=routing_chunk_size,
            num_experts=num_experts,
            index_dim=index_dim,
            num_chunks=num_chunks,
            num_events=num_events,
            has_init=has_init,
            chunk_size=write_chunk_size,
            chunk_indices=wcomp["chunk_indices"],
            boundary_z=boundary_z,
        )

        # 6. ONE specialized write-only transition backward with full epilogue & orig-time fusion
        cu_seqlens = wcomp["cu_seqlens"]
        cu_seqlens_pad = wcomp["cu_seqlens_pad"]
        chunk_indices = wcomp["chunk_indices"]
        chunk_offsets_h = wcomp["chunk_prefix"].to(torch.long)
        d_final_b = None
        if grad_final_state is not None:
            d_final_b = (
                grad_final_state.permute(0, 2, 1, 3, 4)
                .reshape(num_streams, heads, key_dim, value_dim)
                .contiguous()
            )
        dh, d_init_fla, dv_new = chunk_bwd_dhu_write_only(
            k=event_k,
            w=w_wy,
            g=event_g_cumsum,
            dv=d_eu,
            h0=compact_initial,
            dht=d_final_b,
            dht_chunks=d_h,
            dv_r_ext=d_eu_r_idx,
            dht_chunks_r_ext=d_h_r,
            dv_r_orig_ext=d_ur_local,
            sorted_token_ids=wcomp["sorted_token_ids"],
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets_h,
            chunk_indices=chunk_indices,
            chunk_size=write_chunk_size,
        )
        d_k, d_v, d_g, d_beta = chunk_bwd_wy_write_only_unpack(
            k=event_k,
            v=event_v,
            v_new=event_v_new,
            g=event_g_cumsum,
            beta=event_beta,
            A=A_wy,
            h=chunk_states,
            dh=dh,
            dv=dv_new,
            sorted_token_ids=wcomp["sorted_token_ids"],
            batch=batch,
            length=length,
            cu_seqlens=cu_seqlens_pad,
            chunk_indices=chunk_indices,
            chunk_size=write_chunk_size,
            dek_ext=d_ek,
            dek_bdy=d_ek_idx,
            deg_ext=d_eg,
            deg_bdy=d_eg_idx,
            dk_orig_ext=d_k_local,
            dg_orig_ext=d_g_local,
            k_out_dtype=k.dtype,
            v_out_dtype=event_v.dtype,
            g_out_dtype=event_g.dtype,
            beta_out_dtype=event_beta.dtype,
            v_pregated=ctx.v_pregated,
        )
        d_initial = None
        if has_init:
            d_init_total = d_init_fla.reshape(batch, num_experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4).float()
            if d_init_read is not None:
                d_init_total = d_init_total + d_init_read.float()
            if d_init_r is not None:
                d_init_total[..., :index_dim] = d_init_total[..., :index_dim] + d_init_r
            d_initial = d_init_total.to(initial_state.dtype).contiguous()
        return (
            d_q,
            d_k,
            d_v,
            d_g,
            d_beta,
            d_address,
            d_index_proj,
            d_gamma,
            d_initial,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fast_exact_projected_state_routing(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    address: torch.Tensor,
    index_proj: torch.Tensor,
    gamma: torch.Tensor,
    *,
    read_topk: int = 2,
    index_dim: int | None = None,
    routing_chunk_size: int = 64,
    write_chunk_size: int = 64,
    scale: float | None = None,
    route_scale: float | None = None,
    normalize_qk: bool = True,
    normalize_address: bool = True,
    norm_eps: float = 1e-6,
    tie_break_epsilon: float = 1e-7,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    write_idx: torch.Tensor | None = None,
    write_gate: torch.Tensor | None = None,
    forced_read_idx: torch.Tensor | None = None,
    forced_read_weight: torch.Tensor | None = None,
    deterministic_tape: bool = False,
    rms_norm_dynamic: bool = False,
    beta_is_effective: bool = False,
    return_metadata: bool = False,
    rerank_topk: int | None = None,
    rerank_mode: str = "mask",
    dyn_norm_mode: str | None = None,
    dyn_bound: float = 2.0,
    dyn_tau: float = 0.05,
    vjp_bv: int = 128,
    vjp_num_warps: int = 4,
    mask_unwritten_reads: bool = False,
    adaptive_k_mode: str = "none",
    adaptive_k_min: int = 2,
    adaptive_k_tau: float = 0.75,
    pending_active_edges: torch.Tensor | None = None,
    v_pregated: bool = False,
    boundary_only_index: bool = False,
):
    """Dual-Chunk BF16 Tensor Core Exact Projected State Routing (D)."""
    if index_dim is None:
        index_dim = index_proj.shape[-1]
    index_proj_use = index_proj[..., :index_dim]
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if route_scale is None:
        route_scale = scale
    io_dtype = q.dtype

    if normalize_qk:
        q_n = F.normalize(q.float(), p=2, dim=-1, eps=norm_eps).to(io_dtype)
        k_n = F.normalize(k.float(), p=2, dim=-1, eps=norm_eps).to(io_dtype)
    else:
        q_n = q
        k_n = k
    if normalize_address:
        addr_n = F.normalize(address.float(), p=2, dim=-1, eps=norm_eps)
    else:
        addr_n = address.float()

    if write_idx is None or (not beta_is_effective and write_gate is None):
        if addr_n.ndim == 3:
            write_scores = torch.einsum("bthk,hek->bte", k_n.float(), addr_n) * (route_scale / float(q.shape[2]))
        else:
            write_scores = F.linear(k_n.float().mean(dim=2), addr_n) * route_scale
        if write_idx is None:
            e_arange = torch.arange(addr_n.shape[-2], device=q.device, dtype=write_scores.dtype)
            write_idx = (write_scores - tie_break_epsilon * e_arange).argmax(dim=-1)
        if not beta_is_effective and write_gate is None:
            write_gate = torch.sigmoid(write_scores.gather(-1, write_idx.unsqueeze(-1)).squeeze(-1))
    write_idx_i32 = write_idx.to(torch.int32).contiguous()
    beta_eff = beta.float() if beta_is_effective else (beta.float() * write_gate.float().unsqueeze(-1))

    output, final_state, read_idx, read_weight, shared_scores, static_mean, dyn_mean = (
        _FastExactProjectedRoutingFn.apply(
            q_n,
            k_n,
            v,
            log_decay.float(),
            beta_eff,
            addr_n,
            index_proj_use,
            gamma,
            initial_state,
            write_idx_i32,
            forced_read_idx,
            forced_read_weight,
            int(read_topk),
            int(routing_chunk_size),
            int(write_chunk_size),
            float(scale),
            float(route_scale),
            float(tie_break_epsilon),
            bool(output_final_state),
            bool(deterministic_tape),
            bool(rms_norm_dynamic),
            None if rerank_topk is None else int(rerank_topk),
            str(rerank_mode),
            dyn_norm_mode,
            float(dyn_bound),
            float(dyn_tau),
            int(vjp_bv),
            int(vjp_num_warps),
            bool(mask_unwritten_reads),
            str(adaptive_k_mode),
            int(adaptive_k_min),
            float(adaptive_k_tau),
            pending_active_edges,
            bool(v_pregated),
            bool(boundary_only_index),
        )
    )
    if not return_metadata:
        return output, final_state
    meta = {
        "write_idx": write_idx_i32,
        "write_gate": write_gate,
        "read_idx": read_idx,
        "read_weight": read_weight,
        "read_scores": shared_scores,
        "static_scores": static_mean,
        "dynamic_scores": dyn_mean,
    }
    return output, final_state, meta


__all__ = ["fast_exact_projected_state_routing"]
