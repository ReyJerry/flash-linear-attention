# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""True Candidate-Major Sparse Dynamic Routing & Exact Safe Margin Pruning.

Addresses two core limitations of the earlier mask-at-store D-Rerank prototype:
1. True candidate-major compute: forward and backward evaluate ONLY the KC
   candidate experts per token (no full-E ``Q @ Z_all`` projection, no
   ``[CT, E]`` one-hot ``g_tile`` matmuls, no TF32x3 expert projections).
2. Exact Safe Static-Margin Pruning for bounded dynamic scoring
   (``dyn_norm_mode="tanh_cal"``): since
   ``|s_dyn_mean[t, e]| <= M = mean_h(|gamma_h|) * scale * dyn_bound``,
   any expert with ``static[t, e] < s_(2)[t] - 2*M`` can never enter exact
   Top-2. Evaluating dynamic scores only on the provably active safe set
   produces bit-exact Top-2 indices, softmax weights, and gradients identical
   to full all-E evaluation.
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

from fla.ops.state_moe.recurrent_decode import compute_dynamic_score_eff


def build_exact_safe_candidates(
    static_scores: torch.Tensor,
    gamma: torch.Tensor,
    *,
    read_topk: int = 2,
    scale: float,
    dyn_bound: float = 2.0,
    tie_break_epsilon: float = 1e-7,
    max_cand: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute provably exact active candidate sets for bounded dynamic scoring.

    For every token ``t``, let ``s_(k)`` be the ``k``-th largest static score
    (with deterministic tie-break). Under ``|s_dyn[t, e]| <= M``, an expert
    ``e`` can enter exact Top-``read_topk`` only if

        static_scores[t, e] >= s_(read_topk)[t] - 2 * M - eps_guard.

    Returns:
        cand_idx: ``[B, T, K_eff]`` int32 sorted candidate expert indices.
        cand_valid: ``[B, T, K_eff]`` bool mask indicating active candidates
            within the safe bound (entries beyond the per-token active count
            are False and masked out of Top-K).
        stats: dictionary reporting ``exact_safe_fraction``, ``top2_only_fraction``,
            ``mean_active_experts``, and ``bound_m``.
    """
    batch, length, num_experts = static_scores.shape
    k_cap = num_experts if max_cand is None else min(int(max_cand), num_experts)
    gamma_f = gamma.detach().float()
    if gamma_f.ndim == 0 or gamma_f.numel() == 1:
        m_bt = gamma_f.abs().reshape(1, 1).expand(batch, length) * (float(scale) * float(dyn_bound))
    elif gamma_f.ndim == 1:
        m_bt = gamma_f.abs().mean().reshape(1, 1).expand(batch, length) * (float(scale) * float(dyn_bound))
    else:
        m_bt = gamma_f.abs().mean(dim=-1) * (float(scale) * float(dyn_bound))

    st_f = static_scores.detach().float()
    e_arange = torch.arange(num_experts, device=st_f.device, dtype=st_f.dtype)
    st_tb = st_f - float(tie_break_epsilon) * e_arange
    sorted_vals, sorted_idx = torch.sort(st_tb, dim=-1, descending=True)

    # Threshold relative to the K-th static score with safety margin for FP rounding
    eps_guard = 1e-5 + float(tie_break_epsilon) * float(num_experts)
    thresh = sorted_vals[..., read_topk - 1 : read_topk] - 2.0 * m_bt.unsqueeze(-1) - eps_guard
    active_all = sorted_vals >= thresh  # [B, T, E]
    active_all[..., :read_topk] = True
    active_cnt = active_all.sum(dim=-1)  # [B, T]

    exact_safe_tok = active_cnt <= k_cap
    top2_only_tok = active_cnt <= read_topk
    cand_idx = sorted_idx[..., :k_cap].to(torch.int32).contiguous()
    cand_valid = active_all[..., :k_cap].contiguous()
    stats = {
        "bound_m": float(m_bt.mean().item()),
        "mean_active_experts": float(active_cnt.float().mean().item()),
        "top2_only_fraction": float(top2_only_tok.float().mean().item()),
        "exact_safe_fraction": float(exact_safe_tok.float().mean().item()),
        "k_cap": float(k_cap),
    }
    return cand_idx, cand_valid, stats


if triton is not None:

    @triton.jit
    def _cand_sparse_dual_chunk_fwd_kernel(
        q_ptr,
        k_ptr,
        m_ptr,
        ur_ptr,
        g_ptr,
        write_idx_ptr,
        z_ptr,
        cand_idx_ptr,
        cand_valid_ptr,
        out_dyn_ptr,
        out_g_cand_ptr,
        length,
        num_tiles,
        num_experts,
        H: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        CT: tl.constexpr,
        BK: tl.constexpr,
        BR_M: tl.constexpr,
        KC: tl.constexpr,
        HAS_VALID_MASK: tl.constexpr,
    ):
        """True candidate-major O(KC) Dual-Chunk dynamic score forward (R<=4 register path).

        Never materializes ``[CT, E]`` g_tile or ``Q @ Z_all_E``. Loops strictly over
        the ``KC`` candidates per token using direct R-channel FMAs and candidate-only
        causal masked sums, skipping HBM Z_pre loads on masked-out candidate slots.
        """
        pid0 = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        b = pid0 // num_tiles
        tile = pid0 - b * num_tiles

        t_off = tl.arange(0, CT)
        t_idx = tile * CT + t_off
        valid_t = t_idx < length
        k_off = tl.arange(0, BK)
        valid_k = k_off < K

        tok_base = b * length + t_idx
        w_t = tl.load(write_idx_ptr + tok_base, mask=valid_t, other=-1).to(tl.int32)
        g_t = tl.load(g_ptr + tok_base * H + head, mask=valid_t, other=0.0).to(tl.float32)

        q_addr = (tok_base[:, None] * H + head) * K + k_off[None, :]
        tk_mask = valid_t[:, None] & valid_k[None, :]
        q_t = tl.load(q_ptr + q_addr, mask=tk_mask, other=0.0)
        k_t = tl.load(k_ptr + q_addr, mask=tk_mask, other=0.0)
        q_f32 = q_t.to(tl.float32)

        # Shared intra-tile A = Q @ K^T once across all candidates
        a_mat = tl.dot(q_t, tl.trans(k_t), out_dtype=tl.float32)

        # Direct R-channel B = M @ U_r^T without BR=16 padding; cache M in registers
        r_off = tl.arange(0, BR_M)
        r_base = (tok_base * H + head) * R
        m_all = tl.load(
            m_ptr + r_base[:, None] + r_off[None, :],
            mask=valid_t[:, None] & (r_off[None, :] < R),
            other=0.0,
        ).to(tl.float32)  # [CT, 4]
        b_mat = tl.zeros((CT, CT), dtype=tl.float32)
        for r_i in tl.static_range(R):
            m_r = tl.sum(tl.where(r_off[None, :] == r_i, m_all, 0.0), axis=1)
            u_r = tl.load(ur_ptr + r_base + r_i, mask=valid_t, other=0.0).to(tl.float32)
            b_mat += m_r[:, None] * u_r[None, :]
        f_mat = a_mat * b_mat

        # Precompute per-write cumulative log decay g_i at each write token i in [0, CT)
        causal = (t_off[:, None] >= t_off[None, :]) & valid_t[:, None] & valid_t[None, :]
        same_w = (w_t[:, None] == w_t[None, :]) & causal
        g_i_self = tl.sum(tl.where(same_w, g_t[None, :], 0.0), axis=1)

        z_tile_base = ((b * num_tiles + tile) * H + head) * K * num_experts * R
        for ci in tl.static_range(KC):
            c_e = tl.load(cand_idx_ptr + tok_base * KC + ci, mask=valid_t, other=0).to(tl.int32)
            c_e64 = c_e.to(tl.int64)
            if HAS_VALID_MASK:
                v_c = tl.load(cand_valid_ptr + tok_base * KC + ci, mask=valid_t, other=0).to(tl.int1)
                active_t = valid_t & v_c
            else:
                active_t = valid_t
            tk_active = active_t[:, None] & valid_k[None, :]
            # Candidate-only cumulative log decay G_tile[t, c_e[t]]
            match_c = (w_t[None, :] == c_e[:, None]) & causal
            g_t_c = tl.sum(tl.where(match_c, g_t[None, :], 0.0), axis=1)

            # Boundary score sum_r m[t,r] * sum_k q[t,k] * Z_pre[tile,h,k,c_e[t],r]
            base_raw = tl.zeros((CT,), dtype=tl.float32)
            for r_i in tl.static_range(R):
                m_r = tl.sum(tl.where(r_off[None, :] == r_i, m_all, 0.0), axis=1)
                z_addr = z_tile_base + k_off[None, :] * (num_experts * R) + c_e64[:, None] * R + r_i
                z_kr = tl.load(z_ptr + z_addr, mask=tk_active, other=0.0).to(tl.float32)
                dot_k = tl.sum(q_f32 * z_kr, axis=1)
                base_raw += m_r * dot_k

            base_decayed = tl.exp(g_t_c) * base_raw
            diff_g = tl.minimum(tl.where(match_c, g_t_c[:, None] - g_i_self[None, :], 0.0), 0.0)
            local_c = tl.sum(tl.where(match_c, f_mat * tl.exp(diff_g), 0.0), axis=1)
            out_off = (tok_base * H + head) * KC + ci
            tl.store(out_dyn_ptr + out_off, tl.where(active_t, base_decayed + local_c, 0.0), mask=valid_t)
            tl.store(out_g_cand_ptr + out_off, tl.where(active_t, g_t_c, 0.0), mask=valid_t)

    @triton.jit
    def _cand_sparse_dual_chunk_bwd_kernel(
        d_dyn_ptr,
        q_ptr,
        k_ptr,
        m_ptr,
        ur_ptr,
        g_ptr,
        write_idx_ptr,
        z_ptr,
        cand_idx_ptr,
        cand_valid_ptr,
        g_cand_ptr,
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
        BR_M: tl.constexpr,
        KC: tl.constexpr,
        HAS_VALID_MASK: tl.constexpr,
    ):
        """True candidate-major O(KC) analytic VJP for _cand_sparse_dual_chunk_fwd_kernel."""
        pid0 = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        b = pid0 // num_tiles
        tile = pid0 - b * num_tiles

        t_off = tl.arange(0, CT)
        t_idx = tile * CT + t_off
        valid_t = t_idx < length
        k_off = tl.arange(0, BK)
        valid_k = k_off < K

        tok_base = b * length + t_idx
        w_t = tl.load(write_idx_ptr + tok_base, mask=valid_t, other=-1).to(tl.int32)
        g_t = tl.load(g_ptr + tok_base * H + head, mask=valid_t, other=0.0).to(tl.float32)

        q_addr = (tok_base[:, None] * H + head) * K + k_off[None, :]
        tk_mask = valid_t[:, None] & valid_k[None, :]
        q_t = tl.load(q_ptr + q_addr, mask=tk_mask, other=0.0)
        k_t = tl.load(k_ptr + q_addr, mask=tk_mask, other=0.0)
        q_f32 = q_t.to(tl.float32)
        io_dtype = q_t.dtype

        a_mat = tl.dot(q_t, tl.trans(k_t), out_dtype=tl.float32)
        r_base = (tok_base * H + head) * R
        r_off = tl.arange(0, BR_M)
        m_all = tl.load(
            m_ptr + r_base[:, None] + r_off[None, :],
            mask=valid_t[:, None] & (r_off[None, :] < R),
            other=0.0,
        ).to(tl.float32)
        b_mat = tl.zeros((CT, CT), dtype=tl.float32)
        for r_i in tl.static_range(R):
            m_r = tl.sum(tl.where(r_off[None, :] == r_i, m_all, 0.0), axis=1)
            u_r = tl.load(ur_ptr + r_base + r_i, mask=valid_t, other=0.0).to(tl.float32)
            b_mat += m_r[:, None] * u_r[None, :]
        f_mat = a_mat * b_mat

        causal = (t_off[:, None] >= t_off[None, :]) & valid_t[:, None] & valid_t[None, :]
        same_w = (w_t[:, None] == w_t[None, :]) & causal
        g_i_self = tl.sum(tl.where(same_w, g_t[None, :], 0.0), axis=1)

        dq_acc = tl.zeros((CT, BK), dtype=tl.float32)
        d_f_tot = tl.zeros((CT, CT), dtype=tl.float32)
        d_g_raw = tl.zeros((CT,), dtype=tl.float32)
        # Track per-r boundary dM accumulators via output stores
        z_tile_base = ((b * num_tiles + tile) * H + head) * K * num_experts * R

        # Accumulate boundary dQ, boundary dZ, intra-tile dF, and direct dG over KC candidates
        for ci in tl.static_range(KC):
            c_e = tl.load(cand_idx_ptr + tok_base * KC + ci, mask=valid_t, other=0).to(tl.int32)
            c_e64 = c_e.to(tl.int64)
            if HAS_VALID_MASK:
                v_c = tl.load(cand_valid_ptr + tok_base * KC + ci, mask=valid_t, other=0).to(tl.int1)
                active_t = valid_t & v_c
            else:
                active_t = valid_t
            tk_active = active_t[:, None] & valid_k[None, :]
            in_off = (tok_base * H + head) * KC + ci
            dd_c = tl.load(d_dyn_ptr + in_off, mask=active_t, other=0.0).to(tl.float32)
            g_t_c = tl.load(g_cand_ptr + in_off, mask=active_t, other=0.0).to(tl.float32)
            exp_gtc = tl.exp(g_t_c)
            d_base_c = dd_c * exp_gtc

            # Boundary dQ, dZ, and base_raw for d_g_t_c
            base_raw = tl.zeros((CT,), dtype=tl.float32)
            for r_i in tl.static_range(R):
                m_r = tl.sum(tl.where(r_off[None, :] == r_i, m_all, 0.0), axis=1)
                z_addr = z_tile_base + k_off[None, :] * (num_experts * R) + c_e64[:, None] * R + r_i
                z_kr = tl.load(z_ptr + z_addr, mask=tk_active, other=0.0).to(tl.float32)
                dot_k = tl.sum(q_f32 * z_kr, axis=1)
                base_raw += m_r * dot_k
                dq_acc += (d_base_c * m_r)[:, None] * z_kr
                # Atomic accumulate into dZ_pre only for touched candidate experts
                dz_contrib = (d_base_c * m_r)[:, None] * q_f32
                tl.atomic_add(d_z_ptr + z_addr, dz_contrib, mask=tk_active)

            match_c = (w_t[None, :] == c_e[:, None]) & causal
            diff_g = tl.minimum(tl.where(match_c, g_t_c[:, None] - g_i_self[None, :], 0.0), 0.0)
            w_dec = tl.where(match_c, tl.exp(diff_g), 0.0)
            d_f_c = dd_c[:, None] * w_dec
            d_f_tot += d_f_c

            # Decay gradient dL/dg_j for every write j in the tile matching candidate c_e[t]
            # Through g_t_c: every write j <= t with w_j == c_e[t] gets d_gt_c[t]
            # Through -g_i_self: for pair (t, i) with i <= t, w_i == c_e[t], every write j <= i with w_j == w_i gets -d_diff[t, i]
            # Net coefficient for write j from pair (t, i) is +d_diff[t, i] when i < j <= t (since j <= i cancels!)
            d_diff = d_f_c * f_mat  # [CT, CT] nonzero only on match_c
            d_gt_total = d_base_c * base_raw + tl.sum(d_diff, axis=1)  # [CT]
            # Add d_gt_total[t] to every write j <= t with w_j == c_e[t]
            d_g_raw += tl.sum(tl.where(match_c, d_gt_total[:, None], 0.0), axis=0)
            # Subtract sum_t d_diff[t, i] from every write j <= i with w_j == w_i
            neg_i = tl.sum(d_diff, axis=0)  # [CT]
            # same_w[i, j] is True iff j <= i and w_j == w_i
            d_g_raw -= tl.sum(tl.where(same_w, neg_i[:, None], 0.0), axis=0)

        # Intra-tile GEMM VJP for dQ, dK
        d_a_c = (d_f_tot * b_mat).to(io_dtype)
        dq_acc = tl.dot(d_a_c, k_t, acc=dq_acc)
        dk_loc = tl.dot(tl.trans(d_a_c), q_t, out_dtype=tl.float32)
        tl.store(d_q_ptr + q_addr, dq_acc, mask=tk_mask)
        tl.store(d_k_ptr + q_addr, dk_loc, mask=tk_mask)
        tl.store(d_g_ptr + tok_base * H + head, d_g_raw, mask=valid_t)

        # Direct R-channel dM and dU_r (combining boundary + local dM)
        d_b = d_f_tot * a_mat  # [CT, CT]
        for r_i in tl.static_range(R):
            m_r = tl.sum(tl.where(r_off[None, :] == r_i, m_all, 0.0), axis=1)
            u_r = tl.load(ur_ptr + r_base + r_i, mask=valid_t, other=0.0).to(tl.float32)
            dm_r = tl.sum(d_b * u_r[None, :], axis=1)
            du_r = tl.sum(d_b * m_r[:, None], axis=0)
            for ci in tl.static_range(KC):
                c_e64 = tl.load(cand_idx_ptr + tok_base * KC + ci, mask=valid_t, other=0).to(tl.int64)
                if HAS_VALID_MASK:
                    v_c = tl.load(cand_valid_ptr + tok_base * KC + ci, mask=valid_t, other=0).to(tl.int1)
                    active_t = valid_t & v_c
                else:
                    active_t = valid_t
                tk_active = active_t[:, None] & valid_k[None, :]
                in_off = (tok_base * H + head) * KC + ci
                dd_c = tl.load(d_dyn_ptr + in_off, mask=active_t, other=0.0).to(tl.float32)
                g_t_c = tl.load(g_cand_ptr + in_off, mask=active_t, other=0.0).to(tl.float32)
                z_addr = z_tile_base + k_off[None, :] * (num_experts * R) + c_e64[:, None] * R + r_i
                z_kr = tl.load(z_ptr + z_addr, mask=tk_active, other=0.0).to(tl.float32)
                dm_r += dd_c * tl.exp(g_t_c) * tl.sum(q_f32 * z_kr, axis=1)
            tl.store(d_m_ptr + r_base + r_i, dm_r.to(d_m_ptr.dtype.element_ty), mask=valid_t)
            tl.store(d_ur_ptr + r_base + r_i, du_r, mask=valid_t)


def cand_sparse_dual_chunk_score_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    m_vec: torch.Tensor,
    ur_orig: torch.Tensor,
    g: torch.Tensor,
    write_idx: torch.Tensor,
    boundary_z: torch.Tensor,
    cand_idx: torch.Tensor,
    *,
    routing_chunk_size: int = 64,
) -> torch.Tensor:
    """Pure-PyTorch differentiable reference for candidate-major Dual-Chunk dynamic score.

    Runs on both CPU and CUDA for exact forward/backward parity testing.
    """
    batch, length, heads, _ = q.shape
    num_tiles = ceil(length / routing_chunk_size)
    kc = cand_idx.shape[-1]
    out = []
    for tile in range(num_tiles):
        t0 = tile * routing_chunk_size
        t1 = min(length, t0 + routing_chunk_size)
        cl = t1 - t0
        qt = q[:, t0:t1].float()  # [B, cl, H, K]
        kt = k[:, t0:t1].float()
        mt = m_vec[:, t0:t1].float()  # [B, cl, H, R]
        ut = ur_orig[:, t0:t1].float()
        gt = g[:, t0:t1].float()  # [B, cl, H]
        wt = write_idx[:, t0:t1].long()  # [B, cl]
        ct = cand_idx[:, t0:t1].long()  # [B, cl, KC]
        zt = boundary_z[:, tile].float()  # [B, H, K, E, R]

        a_mat = torch.einsum("bthk,bihk->bhti", qt, kt)
        b_mat = torch.einsum("bthr,bihr->bhti", mt, ut)
        f_mat = a_mat * b_mat
        tril = torch.tril(torch.ones((cl, cl), device=q.device, dtype=torch.bool))
        same_w = (wt[:, :, None] == wt[:, None, :]) & tril[None, :, :]  # [B, cl, cl]
        g_self = (gt[:, None, :, :].permute(0, 3, 1, 2) * same_w[:, None, :, :]).sum(dim=-1)  # [B, H, cl]

        tile_scores = []
        for ci in range(kc):
            ce = ct[:, :, ci]  # [B, cl]
            match_c = (wt[:, None, :] == ce[:, :, None]) & tril[None, :, :]  # [B, cl, cl]
            g_tc = (gt[:, None, :, :].permute(0, 3, 1, 2) * match_c[:, None, :, :]).sum(dim=-1)  # [B, H, cl]
            # Gather Z_pre for ce: zt is [B, H, K, E, R]
            b_idx = torch.arange(batch, device=q.device)[:, None]
            z_c = zt[b_idx, :, :, ce, :]  # [B, cl, H, K, R]
            base_raw = torch.einsum("bthk,bthkr,bthr->bht", qt, z_c, mt)  # [B, H, cl]
            base_dec = torch.exp(g_tc) * base_raw
            diff_g = torch.where(match_c[:, None, :, :], g_tc[:, :, :, None] - g_self[:, :, None, :], torch.zeros_like(f_mat)).clamp_max(0.0)
            local_c = torch.where(match_c[:, None, :, :], f_mat * torch.exp(diff_g), torch.zeros_like(f_mat)).sum(dim=-1)
            tile_scores.append((base_dec + local_c).permute(0, 2, 1))  # [B, cl, H]
        out.append(torch.stack(tile_scores, dim=-1))  # [B, cl, H, KC]
    return torch.cat(out, dim=1)


def exact_margin_prune_routing_ref(
    static_scores: torch.Tensor,
    raw_dyn_all: torch.Tensor,
    gamma: torch.Tensor,
    *,
    read_topk: int = 2,
    scale: float,
    dyn_bound: float = 2.0,
    dyn_tau: float = 0.05,
    tie_break_epsilon: float = 1e-7,
    max_cand: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Provably exact margin-pruned Top-K routing under ``tanh_cal``.

    Evaluates ``tanh_cal`` ONLY on the safe candidate set for tokens whose active
    set fits in ``max_cand``, and falls back to exact all-E for the rare tokens
    exceeding ``max_cand``. Output Top-K indices and softmax weights are
    mathematically identical to brute-force all-E scoring.
    """
    batch, length, heads, num_experts = raw_dyn_all.shape
    cand_idx, cand_valid, stats = build_exact_safe_candidates(
        static_scores,
        gamma,
        read_topk=read_topk,
        scale=scale,
        dyn_bound=dyn_bound,
        tie_break_epsilon=tie_break_epsilon,
        max_cand=max_cand,
    )
    # Gather ONLY candidate dynamic scores
    idx_exp = cand_idx.long().unsqueeze(2).expand(batch, length, heads, cand_idx.shape[-1])
    raw_cand = raw_dyn_all.gather(-1, idx_exp)
    dyn_eff_cand = compute_dynamic_score_eff(
        raw_cand, scale=scale, dyn_norm_mode="tanh_cal", dyn_bound=dyn_bound, dyn_tau=dyn_tau
    )
    gamma_f = gamma.float()
    if gamma_f.ndim == 0 or gamma_f.numel() == 1:
        g_bth = gamma_f.reshape(1, 1, 1).expand(batch, length, heads)
    elif gamma_f.ndim == 1:
        g_bth = gamma_f.view(1, 1, heads).expand(batch, length, heads)
    else:
        g_bth = gamma_f
    dyn_mean_c = (g_bth.unsqueeze(-1) * dyn_eff_cand).mean(dim=2)  # [B, T, KC]
    st_c = static_scores.float().gather(-1, cand_idx.long())
    sc_c = st_c + dyn_mean_c
    sc_sel = torch.where(cand_valid, sc_c - tie_break_epsilon * cand_idx.float(), torch.full_like(sc_c, -1e9))
    rel_idx = torch.topk(sc_sel, k=read_topk, dim=-1, sorted=True).indices
    read_idx = cand_idx.gather(-1, rel_idx).to(torch.int32)
    read_weight = torch.softmax(sc_c.gather(-1, rel_idx), dim=-1)

    # Exact safety fallback only for rare tokens where active count > max_cand
    if stats["exact_safe_fraction"] < 1.0:
        st_f = static_scores.detach().float()
        e_arange = torch.arange(num_experts, device=st_f.device, dtype=st_f.dtype)
        sorted_vals, _ = torch.sort(st_f - tie_break_epsilon * e_arange, dim=-1, descending=True)
        m_bt = g_bth.detach().abs().mean(dim=-1) * (float(scale) * float(dyn_bound))
        eps_guard = 1e-5 + float(tie_break_epsilon) * float(num_experts)
        thresh = sorted_vals[..., read_topk - 1 : read_topk] - 2.0 * m_bt.unsqueeze(-1) - eps_guard
        need_full = (sorted_vals >= thresh).sum(dim=-1) > cand_idx.shape[-1]
        if need_full.any():
            dyn_all = compute_dynamic_score_eff(
                raw_dyn_all, scale=scale, dyn_norm_mode="tanh_cal", dyn_bound=dyn_bound, dyn_tau=dyn_tau
            )
            sc_all = static_scores.float() + (g_bth.unsqueeze(-1) * dyn_all).mean(dim=2)
            full_idx = torch.topk(sc_all - tie_break_epsilon * e_arange, k=read_topk, dim=-1, sorted=True).indices.to(torch.int32)
            full_wt = torch.softmax(sc_all.gather(-1, full_idx.long()), dim=-1)
            read_idx = torch.where(need_full.unsqueeze(-1), full_idx, read_idx)
            read_weight = torch.where(need_full.unsqueeze(-1), full_wt, read_weight)
    return read_idx, read_weight, stats


__all__ = [
    "build_exact_safe_candidates",
    "cand_sparse_dual_chunk_score_ref",
    "exact_margin_prune_routing_ref",
]
