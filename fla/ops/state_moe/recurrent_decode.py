# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Exact O(1) single-step recurrent decode and State Cache primitives for State MoE.

Supports M1, M2, S, B (including exact M-step boundary index refresh across
arbitrary prefill/decode splits), and D (scanning only the compact r-channel
projected index ``S[..., :R]`` and reading only the selected ``Kr`` full
matrices). Pure PyTorch tensor operations run identically on CUDA and CPU for
independent prefill-vs-decode parity verification and decode latency/HBM audits.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from fla.ops.state_moe.fused_router_gate import fused_dyn_score_top2_fwd
from fla.ops.state_moe.recurrent_decode_tc import (
    triton_gdn_single_step_inplace,
    triton_state_moe_decode_static_and_index,
    triton_state_moe_index_score,
    triton_state_moe_inplace_write_update,
    triton_state_moe_sparse_read,
)


def _apply_adaptive_k_weights(
    sel_scores: torch.Tensor,
    sel_idx: torch.Tensor,
    *,
    adaptive_k_mode: str,
    adaptive_k_min: int,
    adaptive_k_tau: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Adaptive Read Top-K weight projection (nucleus or continuous sparsemax) and -1 sentinel marking."""
    kr = sel_idx.shape[-1]
    if adaptive_k_mode == "none" or kr <= 1:
        return sel_idx, torch.softmax(sel_scores, dim=-1)
    if adaptive_k_mode == "sparsemax":
        z = sel_scores * float(adaptive_k_tau)
        csum = torch.cumsum(z, dim=-1)
        k_1 = torch.arange(1, kr + 1, device=sel_idx.device, dtype=z.dtype)
        cond = (1.0 + k_1 * z) > csum
        k_star = cond.sum(dim=-1, keepdim=True).clamp_min(1)
        sum_star = csum.gather(-1, (k_star - 1).long())
        theta = (sum_star - 1.0) / k_star.to(z.dtype)
        k_pos = torch.arange(kr, device=sel_idx.device)
        act_mask = k_pos < k_star
        r_wt = torch.where(act_mask, (z - theta).clamp_min(0.0), torch.zeros_like(z))
        r_idx = torch.where(act_mask, sel_idx, torch.full_like(sel_idx, -1))
        return r_idx, r_wt
    if adaptive_k_mode == "entmax15":
        u = (sel_scores - sel_scores[..., :1]) * (0.5 * float(adaptive_k_tau))
        k_1 = torch.arange(1, kr + 1, device=sel_idx.device, dtype=u.dtype)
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
        k_pos = torch.arange(kr, device=sel_idx.device)
        act_mask = k_pos < k_star
        r_wt = torch.where(act_mask, (u - theta).clamp_min(0.0).square(), torch.zeros_like(u))
        r_idx = torch.where(act_mask, sel_idx, torch.full_like(sel_idx, -1))
        return r_idx, r_wt
    if adaptive_k_mode != "nucleus":
        raise ValueError(f"Unsupported adaptive_k_mode: {adaptive_k_mode}")
    p_top = torch.softmax(sel_scores, dim=-1)
    cum_before = torch.cumsum(p_top, dim=-1) - p_top
    k_pos = torch.arange(kr, device=sel_idx.device)
    k_min_eff = max(1, min(int(adaptive_k_min), int(kr)))
    act_mask = (k_pos < k_min_eff) | (cum_before < float(adaptive_k_tau))
    sel_masked = torch.where(act_mask, sel_scores, torch.full_like(sel_scores, -1.0e9))
    r_wt = torch.where(act_mask, torch.softmax(sel_masked, dim=-1), torch.zeros_like(sel_scores))
    r_idx = torch.where(act_mask, sel_idx, torch.full_like(sel_idx, -1))
    return r_idx, r_wt


@dataclass
class StateMoERecurrentState:
    """Fixed-size per-layer recurrent cache stored inside FLA Cache."""

    routed_state: torch.Tensor  # [B, H_routed, E, K, V]
    shared_state: torch.Tensor | None = None  # [B, H_shared, K, V]
    boundary_z: torch.Tensor | None = None  # [B, H_routed, E, K, R] for arch_mode == "b"
    index_state: torch.Tensor | None = None  # [B, H_routed, E, K, R] contiguous compact index for fast D decode
    written_mask: torch.Tensor | None = None  # [B, E] bool tracking whether each expert has been written
    step_pos: int = 0

    @property
    def device(self) -> torch.device:
        return self.routed_state.device


def compute_causal_written_mask(
    write_idx: torch.Tensor,
    num_experts: int,
    *,
    has_initial_state: bool = False,
) -> torch.Tensor:
    """Compute exact strictly causal post-write availability mask ``[B, T, E]``.

    ``written[b, t, e]`` is True iff ``has_initial_state`` or there exists
    ``0 <= i <= t`` with ``write_idx[b, i] == e``. Uses the O(B*E) first-write
    position identity ``t >= first_write_pos[b, e]`` (strictly causal).
    """
    batch, length = write_idx.shape
    if has_initial_state:
        return torch.ones((batch, length, num_experts), device=write_idx.device, dtype=torch.bool)
    t_idx = torch.arange(length, device=write_idx.device, dtype=torch.int64)
    first_pos = torch.full((batch, num_experts), length, device=write_idx.device, dtype=torch.int64)
    first_pos.scatter_reduce_(
        1,
        write_idx.long(),
        t_idx.unsqueeze(0).expand(batch, length),
        reduce="amin",
        include_self=True,
    )
    return t_idx.view(1, length, 1) >= first_pos.unsqueeze(1)


def compute_dynamic_score_eff(
    raw_dyn: torch.Tensor,
    *,
    scale: float,
    rms_norm_dynamic: bool = False,
    dyn_norm_mode: str | None = None,
    dyn_bound: float = 2.0,
    dyn_tau: float = 0.05,
) -> torch.Tensor:
    """Map per-head raw dynamic inner products to calibrated per-head scores.

    Explicitly distinguishes:
    - ``none``: unnormalized raw dynamic inner product.
    - ``rms``: RMS normalization over the last dimension scaled by ``scale``.
    - ``tanh_cal``: per-expert independent bounded score
      ``scale * dyn_bound * tanh(raw / dyn_tau)`` enabling provably exact
      static-margin pruning without cross-expert denominator coupling.
    """
    mode = dyn_norm_mode
    if mode is None:
        mode = "rms" if rms_norm_dynamic else "none"
    raw_f = raw_dyn.float()
    if mode == "none":
        return raw_f
    if mode == "rms":
        inv_rms = torch.rsqrt(raw_f.square().mean(dim=-1, keepdim=True) + 1e-6)
        return (raw_f * inv_rms) * float(scale)
    if mode == "tanh_cal":
        return float(scale) * float(dyn_bound) * torch.tanh(raw_f / max(float(dyn_tau), 1e-6))
    raise ValueError(f"Unsupported dyn_norm_mode: {mode}")


def gdn_single_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None,
    *,
    scale: float | None = None,
    use_triton_decode: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact single-step Gated DeltaNet recurrence on [B, 1, H, K/V]."""
    batch, length, heads, key_dim = q.shape
    if length != 1:
        raise ValueError(f"gdn_single_step expects length==1, got {length}")
    if use_triton_decode and q.is_cuda and (not torch.is_grad_enabled()):
        return triton_gdn_single_step_inplace(q, k, v, g, beta, state, scale=scale)
    value_dim = v.shape[-1]
    if scale is None:
        scale = key_dim**-0.5
    if state is None:
        s_f = torch.zeros((batch, heads, key_dim, value_dim), device=q.device, dtype=torch.float32)
    else:
        s_f = state.float()
    q_f = q[:, 0].float()  # [B, H, K]
    k_f = k[:, 0].float()  # [B, H, K]
    v_f = v[:, 0].float()  # [B, H, V]
    decay = torch.exp(g[:, 0].float()).unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
    beta_f = beta[:, 0].float().unsqueeze(-1)  # [B, H, 1]

    p = s_f * decay
    kv_mem = torch.einsum("bhkv,bhk->bhv", p, k_f)
    u = beta_f * (v_f - kv_mem)
    s_new = p + k_f.unsqueeze(-1) * u.unsqueeze(-2)
    out = torch.einsum("bhkv,bhk->bhv", s_new, q_f) * float(scale)
    return out.unsqueeze(1).to(v.dtype), s_new


def state_moe_single_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta_eff: torch.Tensor,
    write_idx: torch.Tensor,
    state_cache: StateMoERecurrentState | None,
    *,
    arch_mode: str,
    num_experts: int,
    read_topk: int = 2,
    scale: float | None = None,
    route_scale: float | None = None,
    read_idx: torch.Tensor | None = None,
    read_weight: torch.Tensor | None = None,
    address: torch.Tensor | None = None,
    index_proj: torch.Tensor | None = None,
    gamma: torch.Tensor | None = None,
    refresh_interval: int = 64,
    rms_norm_dynamic: bool = False,
    dyn_norm_mode: str | None = None,
    dyn_bound: float = 2.0,
    dyn_tau: float = 0.05,
    rerank_topk: int | None = None,
    mask_unwritten_reads: bool = False,
    tie_break_epsilon: float = 1e-7,
    return_metadata: bool = False,
    adaptive_k_mode: str = "none",
    adaptive_k_min: int = 2,
    adaptive_k_tau: float = 0.75,
    use_triton_decode: bool = True,
    v_pregated: bool = False,
) -> tuple[torch.Tensor, StateMoERecurrentState] | tuple[torch.Tensor, StateMoERecurrentState, dict[str, torch.Tensor]]:
    """Exact O(1) single-step decode for M1, M2, S, B, and D.

    - Updates ONLY the 1 selected write expert per sequence (the other E-1
      experts stay strictly frozen with zero decay and zero HBM writes).
    - For B/D dynamic routing, scans ONLY the compact r-channel projected
      index ``[B, H, E, K, R]`` (never reads all E full ``[K, V]`` matrices).
    - Reads ONLY the selected ``Kr`` full ``[K, V]`` expert matrices.
    """
    batch, length, heads, key_dim = q.shape
    if length != 1:
        raise ValueError(f"state_moe_single_step expects length==1, got {length}")
    value_dim = v.shape[-1]
    if scale is None:
        scale = key_dim**-0.5
    if route_scale is None:
        route_scale = scale

    use_fast_triton = bool(use_triton_decode and q.is_cuda and (not torch.is_grad_enabled()))
    index_dim = index_proj.shape[-1] if index_proj is not None else 0

    if state_cache is None:
        routed_state = torch.zeros(
            (batch, heads, num_experts, key_dim, value_dim),
            device=q.device,
            dtype=torch.float32,
        )
        boundary_z = None
        index_state = (
            torch.zeros((batch, heads, num_experts, key_dim, index_dim), device=q.device, dtype=torch.float32)
            if (use_fast_triton and arch_mode == "d" and index_dim > 0)
            else None
        )
        written_mask = torch.zeros((batch, num_experts), device=q.device, dtype=torch.bool)
        step_pos = 0
        shared_state = None
    else:
        routed_state = (
            state_cache.routed_state
            if (state_cache.routed_state.dtype == torch.float32 and state_cache.routed_state.is_contiguous())
            else state_cache.routed_state.float().contiguous()
        )
        boundary_z = state_cache.boundary_z.float() if state_cache.boundary_z is not None else None
        index_state = state_cache.index_state
        if use_fast_triton and arch_mode == "d" and index_dim > 0:
            if index_state is None or index_state.shape[-1] != index_dim:
                index_state = routed_state[..., :index_dim].contiguous()
        if state_cache.written_mask is not None:
            written_mask = state_cache.written_mask if use_fast_triton else state_cache.written_mask.bool().clone()
        else:
            written_mask = torch.ones((batch, num_experts), device=q.device, dtype=torch.bool)
        step_pos = int(state_cache.step_pos)
        shared_state = state_cache.shared_state

    # 1. Refresh pre-write boundary index Z_b for B at exact multiples of refresh_interval
    if arch_mode == "b":
        if index_proj is None:
            raise ValueError("index_proj is required for arch_mode=='b'.")
        if boundary_z is None or (step_pos % refresh_interval == 0):
            boundary_z = routed_state[..., :index_dim].clone()

    # 2. Sparse write update on ONLY the selected write expert per sequence
    q_f = q[:, 0] if use_fast_triton else q[:, 0].float()  # [B, H, K]
    k_f = k[:, 0] if use_fast_triton else k[:, 0].float()  # [B, H, K]
    v_f = v[:, 0] if use_fast_triton else v[:, 0].float()  # [B, H, V]
    g_f = g[:, 0] if use_fast_triton else g[:, 0].float()  # [B, H]
    beta_f = beta_eff[:, 0] if use_fast_triton else beta_eff[:, 0].float()  # [B, H]

    if use_fast_triton:
        triton_state_moe_inplace_write_update(
            k_f,
            v_f,
            g_f,
            beta_f,
            write_idx[:, 0],
            routed_state,
            index_state if arch_mode == "d" else None,
            written_mask,
            v_pregated=v_pregated,
        )
    else:
        w_idx = write_idx[:, 0].long()  # [B]
        b_arange = torch.arange(batch, device=q.device)
        decay = torch.exp(g_f)  # [B, H]
        s_write = routed_state[b_arange, :, w_idx]  # [B, H, K, V]
        p = s_write * decay.unsqueeze(-1).unsqueeze(-1)
        kv_mem = torch.einsum("bhkv,bhk->bhv", p, k_f)
        if v_pregated:
            u = v_f - beta_f.unsqueeze(-1) * kv_mem
        else:
            u = beta_f.unsqueeze(-1) * (v_f - kv_mem)
        s_write_new = p + k_f.unsqueeze(-1) * u.unsqueeze(-2)
        routed_state = routed_state.clone()
        routed_state[b_arange, :, w_idx] = s_write_new
        written_mask = written_mask.clone()
        written_mask[b_arange, w_idx] = True

    # 3. Read routing (static for M1/M2/S, compact r-channel index scan for B/D)
    static_scores = None
    dyn_scores = None
    shared_scores = None
    if arch_mode == "m1":
        r_idx = write_idx[:, 0].long().unsqueeze(-1)  # [B, 1]
        r_wt = torch.ones((batch, 1), device=q.device, dtype=torch.float32)
    elif arch_mode in ("m2", "s"):
        if read_idx is None or read_weight is None:
            raise ValueError(f"read_idx and read_weight are required for arch_mode=='{arch_mode}'.")
        r_idx = read_idx[:, 0].long()  # [B, Kr]
        r_wt = read_weight[:, 0].float()  # [B, Kr]
    elif arch_mode in ("b", "d"):
        if address is None or index_proj is None or gamma is None:
            raise ValueError(f"address, index_proj, and gamma are required for arch_mode=='{arch_mode}'.")
        index_dim = index_proj.shape[-1]
        eff_dyn_mode = dyn_norm_mode if dyn_norm_mode is not None else ("rms" if rms_norm_dynamic else "none")
        use_rerank = rerank_topk is not None and read_topk <= rerank_topk < num_experts
        z_fast = index_state if (arch_mode == "d" and index_state is not None) else (boundary_z if arch_mode == "b" else None)
        can_fused_route = (
            use_fast_triton
            and (not use_rerank)
            and (z_fast is not None)
            and (2 <= read_topk <= 8)
            and (eff_dyn_mode in ("none", "rms"))
            and ((gamma.ndim == 1 and gamma.numel() == heads) or (gamma.ndim == 3 and gamma.shape == (batch, 1, heads)))
        )
        if can_fused_route:
            st_b1e, dyn_b1he = triton_state_moe_decode_static_and_index(
                q_f, address, index_proj, z_fast.contiguous(), route_scale=float(route_scale),
            )
            _, dyn_b1e, sc_b1e, r_idx_b1k, r_wt_b1k = fused_dyn_score_top2_fwd(
                st_b1e,
                dyn_b1he,
                gamma,
                scale=float(scale),
                rms_norm_dynamic=(eff_dyn_mode == "rms"),
                compute_top2=True,
                written_mask=written_mask.unsqueeze(1) if mask_unwritten_reads else None,
                read_topk=int(read_topk),
                adaptive_k=(adaptive_k_mode != "none"),
                adaptive_k_mode=adaptive_k_mode,
                adaptive_k_min=int(adaptive_k_min),
                adaptive_k_tau=float(adaptive_k_tau),
            )
            r_idx = r_idx_b1k[:, 0]
            r_wt = r_wt_b1k[:, 0]
            if return_metadata:
                static_scores = st_b1e[:, 0]
                dyn_scores = dyn_b1e[:, 0]
                shared_scores = sc_b1e[:, 0]
        else:
            q_f32 = q_f.float()
            b_arange = torch.arange(batch, device=q.device)
            z_scan = boundary_z if arch_mode == "b" else routed_state[..., :index_dim]  # [B, H, E, K, R]
            if address.ndim == 3:
                static_scores = torch.einsum("bhk,hek->be", q_f32, address.float()) * (float(route_scale) / float(heads))
            else:
                q_mean = q_f32.mean(dim=1)  # [B, K]
                static_scores = F.linear(q_mean, address.float()) * float(route_scale)  # [B, E]
            if index_proj.ndim == 3:
                m_vec = torch.einsum("bhk,hkr->bhr", q_f32, index_proj.float())  # [B, H, R]
            else:
                m_vec = torch.matmul(q_f32, index_proj.float())  # [B, H, R]
            gamma_f = gamma.float()
            if gamma_f.ndim == 0 or gamma_f.numel() == 1:
                gamma_bh = gamma_f.reshape(1, 1).expand(batch, heads)
            elif gamma_f.ndim == 1:
                gamma_bh = gamma_f.unsqueeze(0).expand(batch, heads)
            elif gamma_f.ndim == 3:
                gamma_bh = gamma_f[:, 0, :]
            else:
                gamma_bh = gamma_f

            if use_rerank:
                e_arange = torch.arange(num_experts, device=q.device, dtype=static_scores.dtype)
                st_sel = (
                    torch.where(written_mask, static_scores, torch.full_like(static_scores, -1.0e4))
                    if mask_unwritten_reads
                    else static_scores
                )
                cand_idx = torch.topk(
                    st_sel - tie_break_epsilon * e_arange, k=int(rerank_topk), dim=-1, sorted=True
                ).indices  # [B, KC]
                z_cand = z_scan[b_arange.unsqueeze(-1), :, cand_idx]  # [B, KC, H, K, R]
                raw_dyn = torch.einsum("bhk,bchkr,bhr->bhc", q_f32, z_cand, m_vec)  # [B, H, KC]
                dyn_eff = compute_dynamic_score_eff(
                    raw_dyn,
                    scale=scale,
                    rms_norm_dynamic=rms_norm_dynamic,
                    dyn_norm_mode=dyn_norm_mode,
                    dyn_bound=dyn_bound,
                    dyn_tau=dyn_tau,
                )
                dyn_c = (gamma_bh.unsqueeze(-1) * dyn_eff).mean(dim=1)  # [B, KC]
                st_c = static_scores.gather(-1, cand_idx)
                sc_c = st_c + dyn_c
                if mask_unwritten_reads:
                    wm_c = written_mask.gather(-1, cand_idx)
                    sc_c = torch.where(wm_c, sc_c, torch.full_like(sc_c, -1.0e4))
                c_arange = torch.arange(int(rerank_topk), device=q.device, dtype=sc_c.dtype)
                rel_idx = torch.topk(sc_c - tie_break_epsilon * c_arange, k=read_topk, dim=-1, sorted=True).indices
                r_idx = cand_idx.gather(-1, rel_idx)
                r_idx, r_wt = _apply_adaptive_k_weights(
                    sc_c.gather(-1, rel_idx),
                    r_idx,
                    adaptive_k_mode=adaptive_k_mode,
                    adaptive_k_min=adaptive_k_min,
                    adaptive_k_tau=adaptive_k_tau,
                )
                dyn_scores = torch.zeros_like(static_scores).scatter_(-1, cand_idx, dyn_c)
                shared_scores = torch.full_like(static_scores, -1.0e4).scatter_(-1, cand_idx, sc_c)
            else:
                if use_fast_triton and arch_mode == "d" and index_state is not None:
                    raw_dyn = triton_state_moe_index_score(q_f32, m_vec, index_state)[:, 0]  # [B, H, E]
                elif use_fast_triton and arch_mode == "b" and boundary_z is not None:
                    raw_dyn = triton_state_moe_index_score(q_f32, m_vec, boundary_z.contiguous())[:, 0]  # [B, H, E]
                else:
                    raw_dyn = torch.einsum("bhk,bhekr,bhr->bhe", q_f32, z_scan, m_vec)  # [B, H, E]
                dyn_eff = compute_dynamic_score_eff(
                    raw_dyn,
                    scale=scale,
                    rms_norm_dynamic=rms_norm_dynamic,
                    dyn_norm_mode=dyn_norm_mode,
                    dyn_bound=dyn_bound,
                    dyn_tau=dyn_tau,
                )
                dyn_scores = (gamma_bh.unsqueeze(-1) * dyn_eff).mean(dim=1)  # [B, E]
                shared_scores = static_scores + dyn_scores
                if mask_unwritten_reads:
                    shared_scores = torch.where(written_mask, shared_scores, torch.full_like(shared_scores, -1.0e4))
                e_arange = torch.arange(num_experts, device=q.device, dtype=shared_scores.dtype)
                r_idx = torch.topk(
                    shared_scores - tie_break_epsilon * e_arange, k=read_topk, dim=-1, sorted=True
                ).indices  # [B, Kr]
                r_idx, r_wt = _apply_adaptive_k_weights(
                    shared_scores.gather(-1, r_idx),
                    r_idx,
                    adaptive_k_mode=adaptive_k_mode,
                    adaptive_k_min=adaptive_k_min,
                    adaptive_k_tau=adaptive_k_tau,
                )
    else:
        raise ValueError(f"Unsupported arch_mode: {arch_mode}")

    # 4. Sparse full-state readout on ONLY the selected Kr experts
    if use_fast_triton:
        out_t = triton_state_moe_sparse_read(
            q_f,
            routed_state,
            r_idx,
            r_wt,
            scale=float(scale),
            out_dtype=v.dtype,
        )
    else:
        b_arange = torch.arange(batch, device=q.device)
        r_idx_safe = r_idx.clamp_min(0)
        s_read = routed_state[b_arange.unsqueeze(-1), :, r_idx_safe]  # [B, Kr, H, K, V]
        read_vals = torch.einsum("brhkv,bhk->brhv", s_read, q_f.float()) * float(scale)
        r_wt_eff = torch.where(r_idx >= 0, r_wt, torch.zeros_like(r_wt))
        out = (read_vals * r_wt_eff.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)  # [B, H, V]
        out_t = out.unsqueeze(1).to(v.dtype)

    new_cache = StateMoERecurrentState(
        routed_state=routed_state,
        shared_state=shared_state,
        boundary_z=boundary_z,
        index_state=index_state,
        written_mask=written_mask,
        step_pos=step_pos + 1,
    )
    if not return_metadata:
        return out_t, new_cache
    meta: dict[str, torch.Tensor] = {
        "write_idx": write_idx.detach(),
        "read_idx": r_idx.unsqueeze(1).to(torch.int32).detach(),
        "read_weight": r_wt.unsqueeze(1).detach(),
    }
    if static_scores is not None:
        meta["static_scores"] = static_scores.unsqueeze(1).detach()
    if dyn_scores is not None:
        meta["dynamic_scores"] = dyn_scores.unsqueeze(1).detach()
    if shared_scores is not None:
        meta["read_scores"] = shared_scores.unsqueeze(1).detach()
    return out_t, new_cache, meta


def state_moe_recurrent_sequence_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta_eff: torch.Tensor,
    write_idx: torch.Tensor,
    *,
    arch_mode: str,
    num_experts: int,
    read_topk: int = 2,
    scale: float | None = None,
    route_scale: float | None = None,
    read_idx: torch.Tensor | None = None,
    read_weight: torch.Tensor | None = None,
    address: torch.Tensor | None = None,
    index_proj: torch.Tensor | None = None,
    gamma: torch.Tensor | None = None,
    refresh_interval: int = 64,
    rms_norm_dynamic: bool = False,
    dyn_norm_mode: str | None = None,
    dyn_bound: float = 2.0,
    dyn_tau: float = 0.05,
    rerank_topk: int | None = None,
    mask_unwritten_reads: bool = False,
    initial_cache: StateMoERecurrentState | None = None,
    tie_break_epsilon: float = 1e-7,
    adaptive_k_mode: str = "none",
    adaptive_k_min: int = 2,
    adaptive_k_tau: float = 0.75,
    use_triton_decode: bool = False,
    v_pregated: bool = False,
) -> tuple[torch.Tensor, StateMoERecurrentState, dict[str, torch.Tensor]]:
    """Exact step-by-step reference recurrence over an arbitrary-length sequence."""
    length = q.shape[1]
    cache = initial_cache
    outs = []
    r_ids = []
    r_wts = []
    st_list = []
    dyn_list = []
    sc_list = []
    for t in range(length):
        gam_t = gamma[:, t : t + 1] if (gamma is not None and gamma.ndim == 3) else gamma
        o_t, cache, m_t = state_moe_single_step(
            q[:, t : t + 1],
            k[:, t : t + 1],
            v[:, t : t + 1],
            g[:, t : t + 1],
            beta_eff[:, t : t + 1],
            write_idx[:, t : t + 1],
            cache,
            arch_mode=arch_mode,
            num_experts=num_experts,
            read_topk=read_topk,
            scale=scale,
            route_scale=route_scale,
            read_idx=None if read_idx is None else read_idx[:, t : t + 1],
            read_weight=None if read_weight is None else read_weight[:, t : t + 1],
            address=address,
            index_proj=index_proj,
            gamma=gam_t,
            refresh_interval=refresh_interval,
            rms_norm_dynamic=rms_norm_dynamic,
            dyn_norm_mode=dyn_norm_mode,
            dyn_bound=dyn_bound,
            dyn_tau=dyn_tau,
            rerank_topk=rerank_topk,
            mask_unwritten_reads=mask_unwritten_reads,
            tie_break_epsilon=tie_break_epsilon,
            return_metadata=True,
            adaptive_k_mode=adaptive_k_mode,
            adaptive_k_min=adaptive_k_min,
            adaptive_k_tau=adaptive_k_tau,
            use_triton_decode=use_triton_decode,
            v_pregated=v_pregated,
        )
        outs.append(o_t)
        r_ids.append(m_t["read_idx"])
        r_wts.append(m_t["read_weight"])
        if "static_scores" in m_t:
            st_list.append(m_t["static_scores"])
        if "dynamic_scores" in m_t:
            dyn_list.append(m_t["dynamic_scores"])
        if "read_scores" in m_t:
            sc_list.append(m_t["read_scores"])
    meta: dict[str, torch.Tensor] = {
        "write_idx": write_idx.detach(),
        "read_idx": torch.cat(r_ids, dim=1),
        "read_weight": torch.cat(r_wts, dim=1),
    }
    if st_list:
        meta["static_scores"] = torch.cat(st_list, dim=1)
    if dyn_list:
        meta["dynamic_scores"] = torch.cat(dyn_list, dim=1)
    if sc_list:
        meta["read_scores"] = torch.cat(sc_list, dim=1)
    return torch.cat(outs, dim=1), cache, meta


__all__ = [
    "StateMoERecurrentState",
    "compute_causal_written_mask",
    "compute_dynamic_score_eff",
    "gdn_single_step",
    "state_moe_single_step",
    "state_moe_recurrent_sequence_ref",
]
