# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unified GDN-aligned State MoE layers (M1, M2, S, B, D & versioned variants).

Every candidate shares the exact ``GatedDeltaNetForCausalLM`` backbone
(``fuse_norm=True``, ``fuse_swiglu=True``, ``fuse_cross_entropy=True``,
identical embeddings, MLP, norms, Q/K/V/g/o projections, depthwise short
convolutions, GDN-native ``A_log`` + ``dt_bias`` decay, ``sigmoid(b_proj)``
beta, and Triton ``l2norm``), eliminating all backbone and initialization
confounders when comparing G64/G128 vs M1/M2/S/B/D.

Routing load balance uses Selection-Only Optimizer-Boundary EMA Router Bias:
- ``router_bias`` stays strictly FP32 across ``.to(bfloat16)`` calls.
- ``router_bias`` enters ONLY discrete ``argmax`` selection, NEVER
  ``write_gate`` or ``read_weight``.
- Pending counts accumulate locally during microbatches and synchronize via
  ONE packed ``[L, E]`` ``all_reduce`` inside ``step_router_bias(model)`` at
  the optimizer step boundary.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetForCausalLM
from fla.layers.utils import get_layer_cache, repad_hidden_states, unpad_hidden_states, update_layer_cache
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.modules.causal_conv1d import causal_conv1d
from fla.modules.norm.l2norm import l2norm
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from fla.ops.state_moe.boundary_tc import fast_boundary_state_moe
from fla.ops.state_moe.exact_tc import fast_exact_projected_state_routing
from fla.ops.state_moe.fused_router_gate import (
    fused_concat_heads,
    fused_dual_stream_gate_add,
    fused_qk_l2norm_and_mean,
    fused_router_decay_beta,
    fused_row_l2norm,
    fused_split_qkvab_heads,
    fused_static_route_prep,
    fused_top2_read_weight,
)
from fla.ops.state_moe.write_only_ew import fused_ew_pregate
from fla.ops.state_moe.mom_m1 import chunk_state_moe_m1
from fla.ops.state_moe.recurrent_decode import (
    StateMoERecurrentState,
    compute_causal_written_mask,
    gdn_single_step,
    state_moe_recurrent_sequence_ref,
    state_moe_single_step,
)
from fla.ops.state_moe.sparse_readout_tc import (
    fast_accum_expert_counts,
    fast_write_only_sparse_readout,
)


@torch.no_grad()
def _init_simplex_centroids(param: torch.Tensor) -> None:
    """Initialize [E, K] or [H, E, K] centroids as an exact simplex orthogonal to the SiLU positive diagonal."""
    orig_dtype = param.dtype
    device = param.device
    if param.ndim == 3:
        for h in range(param.shape[0]):
            _init_simplex_centroids(param[h])
        return
    e_cnt, k_dim = int(param.shape[0]), int(param.shape[1])
    if e_cnt <= k_dim - 1:
        v_pos = torch.full((k_dim, 1), 1.0 / math.sqrt(k_dim), dtype=torch.float64, device=device)
        rand_cols = torch.randn((k_dim, k_dim - 1), dtype=torch.float64, device=device)
        q_mat, _ = torch.linalg.qr(torch.cat((v_pos, rand_cols), dim=1))
        u_mat = q_mat[:, 1 : e_cnt + 1].T
        u_mat = u_mat - u_mat.mean(dim=0, keepdim=True)
        u_mat = F.normalize(u_mat, dim=-1)
    elif e_cnt == k_dim:
        q_mat, _ = torch.linalg.qr(torch.randn((k_dim, k_dim), dtype=torch.float64, device=device))
        u_mat = q_mat.T
    else:
        blocks = []
        rem = e_cnt
        while rem > 0:
            q_mat, _ = torch.linalg.qr(torch.randn((k_dim, k_dim), dtype=torch.float64, device=device))
            take = min(rem, k_dim)
            blocks.append(q_mat[:, :take].T)
            rem -= take
        u_mat = F.normalize(torch.cat(blocks, dim=0), dim=-1)
    param.copy_(u_mat.to(dtype=orig_dtype))


def _apply_read_normalization_exact(
    scores: torch.Tensor,
    read_topk: int,
    adaptive_k_mode: str = "none",
    adaptive_k_min: int = 2,
    adaptive_k_tau: float = 0.75,
    tie_break_epsilon: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact read Top-K & normalization matching fused_dyn_score_top2_fwd / exact_tc."""
    e_cnt = scores.shape[-1]
    e_arange = torch.arange(e_cnt, device=scores.device, dtype=scores.dtype)
    sel_scores = scores - tie_break_epsilon * e_arange
    read_idx = torch.topk(sel_scores, k=read_topk, dim=-1, sorted=True).indices.to(torch.int32)
    sel_vals = scores.gather(-1, read_idx.long())
    if adaptive_k_mode == "entmax15" and read_topk > 1:
        u = (sel_vals - sel_vals[..., :1]) * (0.5 * float(adaptive_k_tau))
        k_1 = torch.arange(1, read_topk + 1, device=scores.device, dtype=u.dtype)
        csum = torch.cumsum(u, dim=-1)
        csum2 = torch.cumsum(u * u, dim=-1)
        mean_m = csum / k_1
        ss_m = (csum2 - k_1 * mean_m * mean_m).clamp_min(0.0)
        f_at_um = ss_m + k_1 * (mean_m - u).square()
        k_star = (f_at_um < 1.0).sum(dim=-1, keepdim=True).clamp_min(1)
        mean_star = mean_m.gather(-1, (k_star - 1).long())
        ss_star = ss_m.gather(-1, (k_star - 1).long())
        theta = mean_star - torch.sqrt((1.0 - ss_star).clamp_min(0.0) / k_star.to(u.dtype))
        k_pos = torch.arange(read_topk, device=scores.device)
        act_mask = k_pos < k_star
        read_weight = torch.where(act_mask, (u - theta).clamp_min(0.0).square(), torch.zeros_like(u))
        read_idx = torch.where(act_mask, read_idx, torch.full_like(read_idx, -1))
    elif adaptive_k_mode == "sparsemax" and read_topk > 1:
        z = sel_vals * float(adaptive_k_tau)
        csum = torch.cumsum(z, dim=-1)
        k_1 = torch.arange(1, read_topk + 1, device=scores.device, dtype=z.dtype)
        k_star = ((1.0 + k_1 * z) > csum).sum(dim=-1, keepdim=True).clamp_min(1)
        sum_star = csum.gather(-1, (k_star - 1).long())
        theta = (sum_star - 1.0) / k_star.to(z.dtype)
        k_pos = torch.arange(read_topk, device=scores.device)
        act_mask = k_pos < k_star
        read_weight = torch.where(act_mask, (z - theta).clamp_min(0.0), torch.zeros_like(z))
        read_idx = torch.where(act_mask, read_idx, torch.full_like(read_idx, -1))
    elif adaptive_k_mode == "nucleus" and read_topk > 1:
        p_top = torch.softmax(sel_vals, dim=-1)
        cum_before = torch.cumsum(p_top, dim=-1) - p_top
        k_pos = torch.arange(read_topk, device=scores.device)
        k_min_eff = max(1, min(int(adaptive_k_min), int(read_topk)))
        act_mask = (k_pos < k_min_eff) | (cum_before < float(adaptive_k_tau))
        sel_masked = torch.where(act_mask, sel_vals, torch.full_like(sel_vals, -1.0e9))
        read_weight = torch.where(act_mask, torch.softmax(sel_masked, dim=-1), torch.zeros_like(sel_vals))
        read_idx = torch.where(act_mask, read_idx, torch.full_like(read_idx, -1))
    elif adaptive_k_mode == "softmax_scaled" and read_topk > 1:
        read_weight = torch.softmax(sel_vals * float(adaptive_k_tau), dim=-1)
    else:
        read_weight = torch.softmax(sel_vals, dim=-1)
    return read_idx.contiguous(), read_weight.contiguous()


def _derange_expert_indices(
    read_idx: torch.Tensor,
    num_experts: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Apply a per-(batch, t) random cyclic non-zero shift (guaranteed derangement pi(e) != e) to active read_idx."""
    shift = torch.randint(1, max(2, num_experts), read_idx.shape[:-1] + (1,), device=read_idx.device, generator=gen, dtype=torch.int32)
    shifted = (read_idx + shift) % int(num_experts)
    return torch.where(read_idx >= 0, shifted, read_idx).contiguous()


def _compute_write_gate(
    raw_logits: torch.Tensor,
    write_idx: torch.Tensor,
    *,
    mode: str,
    num_experts: int,
    scale: float = 1.0,
) -> torch.Tensor:
    """Compute differentiable write gate strictly from UNBIASED raw_logits."""
    if mode == "none":
        return torch.ones(write_idx.shape, device=raw_logits.device, dtype=torch.float32)
    if mode == "selected_sigmoid":
        sel = raw_logits.gather(-1, write_idx.unsqueeze(-1)).squeeze(-1)
        gate = torch.sigmoid(sel)
    elif mode == "softmax_top1":
        probs = torch.softmax(raw_logits, dim=-1)
        p_sel = probs.gather(-1, write_idx.unsqueeze(-1)).squeeze(-1)
        sp = p_sel * float(num_experts)
        gate = sp / (1.0 + sp)
    elif mode == "softmax_calibrated":
        # Mean ~ 1.0 at uniform routing (p = 1/E -> gate = 1.0), bounded in (0, 2)
        probs = torch.softmax(raw_logits, dim=-1)
        p_sel = probs.gather(-1, write_idx.unsqueeze(-1)).squeeze(-1)
        sp = p_sel * float(num_experts)
        gate = (2.0 * sp) / (1.0 + sp)
    elif mode == "neg_eig_top1":
        # Contractive negative-eigenvalue write gate in (1, 2): beta_eff = sigmoid(b) * gate in (0, 2)
        probs = torch.softmax(raw_logits, dim=-1)
        p_sel = probs.gather(-1, write_idx.unsqueeze(-1)).squeeze(-1)
        sp = p_sel * float(num_experts)
        gate = 1.0 + sp / (1.0 + sp)
    else:
        raise ValueError(f"Unsupported write_gate_mode: {mode}")
    if scale != 1.0:
        gate = gate * scale
    return gate


class MomAttentionWrapper(nn.Module):
    """3-tuple adapter around official fla.layers.mom.MomAttention for GatedDeltaNetBlock."""

    def __init__(self, **kwargs) -> None:
        super().__init__()
        from fla.layers.mom import MomAttention

        self.inner = MomAttention(**kwargs)
        self.layer_idx = kwargs.get("layer_idx")
        self.last_router_logits: torch.Tensor | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = False,
        output_attentions: bool = False,
        **kwargs,
    ):
        o, attn, past_kv, router_logits = self.inner(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            **kwargs,
        )
        self.last_router_logits = router_logits
        return o, attn, past_kv


class G64OptimizedLayer(nn.Module):
    """Engineering-matched GDN control (G64-Optimized) with identical parameter names.

    Preserves official ``fla/layers/gated_deltanet.py`` unmodified while applying
    the exact same projection fusions used in ``UnifiedStateMoELayer`` (single
    fused QKV GEMM + fused QKV short conv, plus optional fused ``a/b/g`` GEMM).
    Checkpoints saved from official ``G64`` load directly with ``strict=True``.
    """

    def __init__(
        self,
        *,
        hidden_size: int = 1024,
        expand_v: float = 2.0,
        head_dim: int = 64,
        num_heads: int = 8,
        num_v_heads: int | None = None,
        mode: str = "chunk",
        use_gate: bool = True,
        use_short_conv: bool = True,
        allow_neg_eigval: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        layer_idx: int | None = None,
        norm_eps: float = 1e-5,
        fuse_abg_proj: bool = False,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.allow_neg_eigval = allow_neg_eigval
        self.hidden_size = hidden_size
        self.expand_v = expand_v
        self.use_gate = use_gate
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads if num_v_heads is not None else num_heads
        self.head_k_dim = head_dim
        self.head_v_dim = int(self.head_dim * self.expand_v)
        self.key_dim = int(self.num_heads * self.head_k_dim)
        self.value_dim = int(self.num_v_heads * self.head_v_dim)
        self.layer_idx = layer_idx
        self.fuse_abg_proj = bool(fuse_abg_proj)

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)
        self.b_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)

        A = torch.empty(self.num_v_heads, dtype=torch.float32).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        dt = torch.exp(torch.rand(self.num_v_heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        if use_short_conv:
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.value_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )
        if use_gate:
            self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
            self.o_norm = FusedRMSNormGated(self.head_v_dim, eps=norm_eps)
        else:
            self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps, dtype=torch.float32)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        self.A_log.data = self.A_log.data.float()
        self.dt_bias.data = self.dt_bias.data.float()
        return self

    def copy_backbone_from_gdn(self, gdn_layer: nn.Module) -> None:
        with torch.no_grad():
            self.load_state_dict(gdn_layer.state_dict(), strict=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = False,
        output_attentions: bool = False,
        **kwargs,
    ):
        del output_attentions
        batch_size, q_len, _ = hidden_states.shape
        if torch.is_grad_enabled():
            mode = "chunk"
        elif q_len <= 64 and not self.training:
            mode = "fused_recurrent"
        else:
            mode = self.mode
        last_state = get_layer_cache(module=self, past_key_values=past_key_values)
        cu_seqlens = kwargs.get("cu_seqlens")
        hidden_states, indices, cu_seqlens = unpad_hidden_states(
            hidden_states=hidden_states,
            cu_seqlens=cu_seqlens,
            attention_mask=attention_mask,
            q_len=q_len,
        )

        qkv_proj_w = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0)
        qkv_raw = F.linear(hidden_states, qkv_proj_w)
        conv_state_q, conv_state_k, conv_state_v = None, None, None
        if self.use_short_conv and (not use_cache) and last_state is None and cu_seqlens is None and not self.conv_bias:
            qkv_weight = torch.cat(
                (
                    self.q_conv1d.weight.squeeze(1),
                    self.k_conv1d.weight.squeeze(1),
                    self.v_conv1d.weight.squeeze(1),
                ),
                dim=0,
            )
            qkv, _ = causal_conv1d(
                x=qkv_raw,
                weight=qkv_weight,
                bias=None,
                activation=self.q_conv1d.activation,
                backend=self.q_conv1d.backend,
            )
            q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        elif self.use_short_conv:
            q_in, k_in, v_in = torch.split(qkv_raw, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state["conv_state"]
            q, conv_state_q = self.q_conv1d(
                x=q_in.contiguous(),
                cache=conv_state_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            k, conv_state_k = self.k_conv1d(
                x=k_in.contiguous(),
                cache=conv_state_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            v, conv_state_v = self.v_conv1d(
                x=v_in.contiguous(),
                cache=conv_state_v,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
        else:
            q_in, k_in, v_in = torch.split(F.silu(qkv_raw), [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q, k, v = q_in, k_in, v_in

        q = q.reshape(q.shape[0], q.shape[1], self.num_heads, self.head_k_dim)
        k = k.reshape(k.shape[0], k.shape[1], self.num_heads, self.head_k_dim)
        v = v.reshape(v.shape[0], v.shape[1], self.num_v_heads, self.head_v_dim)

        if self.fuse_abg_proj and self.use_gate:
            abg_w = torch.cat((self.a_proj.weight, self.b_proj.weight, self.g_proj.weight), dim=0)
            abg = F.linear(hidden_states, abg_w)
            a_raw, b_raw, g_raw = torch.split(abg, [self.num_v_heads, self.num_v_heads, self.value_dim], dim=-1)
        else:
            a_raw = self.a_proj(hidden_states)
            b_raw = self.b_proj(hidden_states)
            g_raw = None

        recurrent_state = last_state["recurrent_state"] if last_state is not None else None
        if mode == "chunk":
            o, recurrent_state = chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=a_raw,
                beta=b_raw,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                allow_neg_eigval=self.allow_neg_eigval,
                state_v_first=True,
                cu_seqlens=cu_seqlens,
                use_gate_in_kernel=True,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
            )
        else:
            o, recurrent_state = fused_recurrent_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=a_raw,
                beta=b_raw,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                use_beta_sigmoid_in_kernel=True,
                allow_neg_eigval=self.allow_neg_eigval,
                state_v_first=True,
                cu_seqlens=cu_seqlens,
            )

        update_layer_cache(
            module=self,
            past_key_values=past_key_values,
            recurrent_state=recurrent_state,
            conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
            offset=q_len,
        )
        if self.use_gate:
            g_out = (self.g_proj(hidden_states) if g_raw is None else g_raw).reshape(
                o.shape[0], o.shape[1], self.num_v_heads, self.head_v_dim
            )
            o = self.o_norm(o, g_out)
        else:
            o = self.o_norm(o)
        o = self.o_proj(o.reshape(o.shape[0], o.shape[1], -1))
        o = repad_hidden_states(hidden_states=o, indices=indices, batch_size=batch_size, q_len=q_len)
        return o, None, past_key_values


class UnifiedStateMoELayer(nn.Module):
    """Drop-in GDN-aligned State MoE sequence mixer for GatedDeltaNetBlock."""

    SUPPORTED_MODES = ("m1", "m2", "s", "b", "d")

    def __init__(
        self,
        *,
        arch_mode: str,
        hidden_size: int = 1024,
        head_dim: int = 64,
        num_heads: int = 8,
        expand_v: float = 2.0,
        num_experts: int = 16,
        read_topk: int = 2,
        index_dim: int = 4,
        chunk_size: int = 64,
        refresh_interval: int = 64,
        use_gate: bool = True,
        use_short_conv: bool = True,
        conv_size: int = 4,
        norm_eps: float = 1e-6,
        write_gate_mode: str = "softmax_top1",
        write_gate_scale: float = 1.0,
        include_write_in_read: bool = True,
        shared_address: bool = True,
        per_head_address: bool = False,
        per_head_index_proj: bool = False,
        rms_norm_dynamic: bool = False,
        num_shared_heads: int = 0,
        router_bias_enabled: bool = True,
        router_bias_mode: str = "ema_legacy",
        router_bias_step: float = 0.05,
        router_bias_momentum: float = 0.9,
        router_bias_max: float = 2.0,
        router_logit_scale: float | None = None,
        b_scalar_gamma: bool = False,
        init_gamma: float | None = None,
        rerank_topk: int | None = None,
        rerank_mode: str = "mask",
        dyn_norm_mode: str | None = None,
        dyn_bound: float = 2.0,
        dyn_tau: float = 0.05,
        fuse_abg_proj: bool = False,
        vjp_bv: int = 128,
        vjp_num_warps: int = 4,
        mask_unwritten_reads: bool = False,
        routed_dt_scale: float = 1.0,
        shared_dt_scale: float = 1.0,
        route_keys_init: str = "normal",
        parallel_gdn_stream: bool = False,
        episodic_dt_scale: float = 1.0,
        ep_gate_init: float = 0.5,
        dense_decay_floor: float = 0.0,
        deterministic_tape: bool = False,
        adaptive_k_mode: str = "none",
        adaptive_k_min: int = 2,
        adaptive_k_tau: float = 0.75,
        adaptive_k_target: float | None = None,
        adaptive_k_tau_step: float = 0.01,
        expert_dt_bias_mode: str = "none",
        allow_neg_eigval: bool = False,
        shared_allow_neg_eigval: bool | None = None,
        routed_allow_neg_eigval: bool | None = None,
        decoupled_write_gate: bool = False,
        ew_gate_granularity: str = "channel",
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        if arch_mode not in self.SUPPORTED_MODES:
            raise ValueError(f"arch_mode must be one of {self.SUPPORTED_MODES}, got {arch_mode}")
        if not 0 <= num_shared_heads < num_heads:
            raise ValueError(f"num_shared_heads must be in [0, {num_heads}), got {num_shared_heads}")
        if router_bias_mode not in ("ema_legacy", "integral", "sign_integral", "deadzone"):
            raise ValueError(f"Unsupported router_bias_mode: {router_bias_mode}")
        if route_keys_init not in ("normal", "simplex"):
            raise ValueError(f"Unsupported route_keys_init: {route_keys_init}")
        if parallel_gdn_stream and (num_shared_heads != 0 or arch_mode in ("m1", "m2")):
            raise ValueError("parallel_gdn_stream requires num_shared_heads=0 and arch_mode in ('s', 'b', 'd')")
        if not (0.0 < float(ep_gate_init) < 2.0):
            raise ValueError(f"ep_gate_init must be in (0, 2), got {ep_gate_init}")
        if float(dense_decay_floor) < 0.0:
            raise ValueError(f"dense_decay_floor must be >= 0, got {dense_decay_floor}")
        if adaptive_k_mode not in ("none", "nucleus", "sparsemax", "entmax15", "softmax_scaled"):
            raise ValueError(f"Unsupported adaptive_k_mode: {adaptive_k_mode}")
        if expert_dt_bias_mode not in ("none", "zeros", "multiscale", "archival"):
            raise ValueError(f"Unsupported expert_dt_bias_mode: {expert_dt_bias_mode}")

        self.allow_neg_eigval = bool(allow_neg_eigval)
        self.shared_allow_neg_eigval = (
            self.allow_neg_eigval if shared_allow_neg_eigval is None else bool(shared_allow_neg_eigval)
        )
        self.routed_allow_neg_eigval = (
            self.allow_neg_eigval if routed_allow_neg_eigval is None else bool(routed_allow_neg_eigval)
        )
        if self.routed_allow_neg_eigval and write_gate_mode in ("softmax_top1", "softmax_calibrated"):
            write_gate_mode = "neg_eig_top1"

        self.arch_mode = arch_mode
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.head_v_dim = int(head_dim * expand_v)
        self.key_dim = num_heads * head_dim
        self.value_dim = num_heads * self.head_v_dim
        self.num_experts = num_experts
        self.read_topk = 1 if arch_mode == "m1" else read_topk
        self.index_dim = index_dim
        self.chunk_size = chunk_size
        self.refresh_interval = refresh_interval
        self.use_gate = use_gate
        self.use_short_conv = use_short_conv
        self.write_gate_mode = write_gate_mode
        self.write_gate_scale = float(write_gate_scale)
        self.include_write_in_read = bool(include_write_in_read)
        self.shared_address = bool(shared_address)
        self.per_head_address = bool(per_head_address)
        self.per_head_index_proj = bool(per_head_index_proj)
        self.rms_norm_dynamic = bool(rms_norm_dynamic)
        self.num_shared_heads = int(num_shared_heads)
        self.num_routed_heads = num_heads - self.num_shared_heads
        self.router_bias_enabled = bool(router_bias_enabled)
        self.router_bias_mode = str(router_bias_mode)
        self.router_bias_step = float(router_bias_step)
        self.router_bias_momentum = float(router_bias_momentum)
        self.router_bias_max = float(router_bias_max)
        self.router_logit_scale = None if router_logit_scale is None else float(router_logit_scale)
        self.b_scalar_gamma = bool(b_scalar_gamma)
        self.rerank_topk = None if rerank_topk is None else int(rerank_topk)
        self.rerank_mode = str(rerank_mode)
        self.dyn_norm_mode = dyn_norm_mode if dyn_norm_mode is not None else ("rms" if rms_norm_dynamic else "none")
        self.dyn_bound = float(dyn_bound)
        self.dyn_tau = float(dyn_tau)
        self.fuse_abg_proj = bool(fuse_abg_proj)
        self.vjp_bv = int(vjp_bv)
        self.vjp_num_warps = int(vjp_num_warps)
        self.mask_unwritten_reads = bool(mask_unwritten_reads)
        self.routed_dt_scale = float(routed_dt_scale)
        self.shared_dt_scale = float(shared_dt_scale)
        self.route_keys_init = str(route_keys_init)
        self.parallel_gdn_stream = bool(parallel_gdn_stream)
        self.episodic_dt_scale = float(episodic_dt_scale)
        self.ep_gate_init = float(ep_gate_init)
        self.dense_decay_floor = float(dense_decay_floor)
        self.deterministic_tape = bool(deterministic_tape)
        self.adaptive_k_mode = str(adaptive_k_mode)
        self.adaptive_k_min = int(max(1, min(adaptive_k_min, self.read_topk)))
        self._adaptive_k_tau_val = float(adaptive_k_tau)
        self.adaptive_k_target = None if adaptive_k_target is None else float(adaptive_k_target)
        self.adaptive_k_tau_step = float(adaptive_k_tau_step)
        self.expert_dt_bias_mode = str(expert_dt_bias_mode)
        self.decoupled_write_gate = bool(decoupled_write_gate)
        if ew_gate_granularity not in ("channel", "head"):
            raise ValueError(f"Unsupported ew_gate_granularity: {ew_gate_granularity}")
        self.ew_gate_granularity = str(ew_gate_granularity)
        self.layer_idx = int(layer_idx)
        self._capture_diagnostics = False
        self.last_diagnostics: dict[str, Any] | None = None
        # Eval-only causal intervention hooks (None in normal training/benchmarking)
        self._override_arch_mode: str | None = None
        self._override_refresh_interval: int | None = None
        self._exact_to_boundary_interval: int | None = None
        self._override_mask_unwritten_reads: bool | None = None
        self._override_ep_gate_zero: bool = False
        self._override_zero_shared: bool = False
        self._override_zero_routed: bool = False
        self._dynamic_intervention: str | None = None
        self._oracle_read_expert: torch.Tensor | None = None
        self._intervention_seed: int = 1337

        # Exact GatedDeltaNet projections
        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)
        if self.decoupled_write_gate:
            if self.ew_gate_granularity == "head":
                # Zero-FFN-shrinkage per-head decoupled write gate (H_routed * D params only!)
                self.w_proj = nn.Linear(hidden_size, self.num_routed_heads, bias=True)
                nn.init.zeros_(self.w_proj.bias)
            else:
                # GDN2-inspired low-rank per-value-channel write gate (decouples value writing from key erasure)
                self.w_proj = nn.Sequential(
                    nn.Linear(hidden_size, self.head_v_dim, bias=False),
                    nn.Linear(self.head_v_dim, self.num_routed_heads * self.head_v_dim, bias=True),
                )
                nn.init.zeros_(self.w_proj[1].bias)
        else:
            self.w_proj = None

        A = torch.empty(num_heads, dtype=torch.float32).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        dt = torch.exp(
            torch.rand(num_heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        if self.expert_dt_bias_mode != "none":
            edt = torch.zeros((self.num_routed_heads, self.num_experts), dtype=torch.float32)
            if self.expert_dt_bias_mode == "multiscale":
                offsets = torch.linspace(1.5, -2.5, self.num_experts, dtype=torch.float32)
                edt.copy_(offsets.unsqueeze(0).expand(self.num_routed_heads, -1))
            elif self.expert_dt_bias_mode == "archival":
                offsets = torch.linspace(0.5, -3.5, self.num_experts, dtype=torch.float32)
                edt.copy_(offsets.unsqueeze(0).expand(self.num_routed_heads, -1))
            self.expert_dt_bias = nn.Parameter(edt)
            self.expert_dt_bias._no_weight_decay = True
        else:
            self.register_parameter("expert_dt_bias", None)

        if self.parallel_gdn_stream:
            self.episodic_A_log = nn.Parameter(self.A_log.detach().clone())
            self.episodic_A_log._no_weight_decay = True
            ep_dt = (F.softplus(self.dt_bias.detach().float()) * self.episodic_dt_scale).clamp(min=1e-5)
            ep_inv_dt = ep_dt + torch.log(-torch.expm1(-ep_dt))
            self.episodic_dt_bias = nn.Parameter(ep_inv_dt)
            self.episodic_dt_bias._no_weight_decay = True
            self.ep_gate_proj = nn.Linear(hidden_size, num_heads, bias=True)
            nn.init.zeros_(self.ep_gate_proj.weight)
            p_init = self.ep_gate_init / 2.0
            nn.init.constant_(self.ep_gate_proj.bias, math.log(p_init / (1.0 - p_init)))
        else:
            self.register_parameter("episodic_A_log", None)
            self.register_parameter("episodic_dt_bias", None)

        if use_short_conv:
            self.q_conv1d = ShortConvolution(self.key_dim, conv_size, bias=False, activation="silu")
            self.k_conv1d = ShortConvolution(self.key_dim, conv_size, bias=False, activation="silu")
            self.v_conv1d = ShortConvolution(self.value_dim, conv_size, bias=False, activation="silu")
        if use_gate:
            self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
            self.o_norm = FusedRMSNormGated(self.head_v_dim, eps=norm_eps, activation="swish")
        else:
            self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps, dtype=torch.float32)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

        # Candidate-specific routing parameters
        if arch_mode in ("m1", "m2"):
            self.router = nn.Linear(hidden_size, num_experts, bias=False)
            nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        else:
            rk_shape = (self.num_routed_heads, num_experts, head_dim) if self.per_head_address else (num_experts, head_dim)
            self.route_keys = nn.Parameter(torch.empty(*rk_shape))
            if self.route_keys_init == "simplex":
                _init_simplex_centroids(self.route_keys)
            else:
                nn.init.normal_(self.route_keys, mean=0.0, std=head_dim**-0.5)
            if arch_mode == "s" and not shared_address:
                self.read_route_keys = nn.Parameter(torch.empty(*rk_shape))
                if self.route_keys_init == "simplex":
                    _init_simplex_centroids(self.read_route_keys)
                else:
                    nn.init.normal_(self.read_route_keys, mean=0.0, std=head_dim**-0.5)
            if arch_mode in ("b", "d"):
                ip_shape = (self.num_routed_heads, head_dim, index_dim) if self.per_head_index_proj else (head_dim, index_dim)
                self.index_proj = nn.Parameter(torch.empty(*ip_shape))
                if self.route_keys_init == "simplex":
                    if self.index_proj.ndim == 3:
                        for h in range(self.index_proj.shape[0]):
                            nn.init.orthogonal_(self.index_proj[h])
                    else:
                        nn.init.orthogonal_(self.index_proj)
                else:
                    nn.init.normal_(self.index_proj, mean=0.0, std=head_dim**-0.5)
                gamma_0 = float(init_gamma) if init_gamma is not None else (0.5 if rms_norm_dynamic else 0.25)
                if arch_mode == "b" and not self.b_scalar_gamma:
                    self.gamma_proj = nn.Linear(hidden_size, self.num_routed_heads, bias=True)
                    nn.init.zeros_(self.gamma_proj.weight)
                    nn.init.constant_(self.gamma_proj.bias, math.log(math.expm1(max(gamma_0, 1e-4))))
                else:
                    self.gamma = nn.Parameter(torch.full((self.num_routed_heads,), gamma_0))

        # Selection-only FP32 router bias buffers (preserved across .to(bfloat16))
        self.register_buffer("router_bias", torch.zeros(num_experts, dtype=torch.float32), persistent=True)
        self.register_buffer("router_bias_pending_counts", torch.zeros(num_experts, dtype=torch.float32), persistent=False)
        if self.adaptive_k_mode != "none":
            self.register_buffer(
                "adaptive_k_tau_buf",
                torch.tensor([self._adaptive_k_tau_val], dtype=torch.float32),
                persistent=True,
            )
            self.register_buffer(
                "adaptive_k_pending_edges",
                torch.zeros(2, dtype=torch.float32),
                persistent=False,
            )
        else:
            self.adaptive_k_tau_buf = None
            self.adaptive_k_pending_edges = None

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if self.adaptive_k_tau_buf is not None:
            self._adaptive_k_tau_val = float(self.adaptive_k_tau_buf.item())

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        # Keep router bias and gate scalars in FP32 regardless of model.to(bfloat16)
        self.router_bias.data = self.router_bias.data.float()
        self.router_bias_pending_counts.data = self.router_bias_pending_counts.data.float()
        self.A_log.data = self.A_log.data.float()
        self.dt_bias.data = self.dt_bias.data.float()
        if self.expert_dt_bias is not None:
            self.expert_dt_bias.data = self.expert_dt_bias.data.float()
        if self.adaptive_k_tau_buf is not None:
            self.adaptive_k_tau_buf.data = self.adaptive_k_tau_buf.data.float()
            self.adaptive_k_pending_edges.data = self.adaptive_k_pending_edges.data.float()
        if self.parallel_gdn_stream:
            self.episodic_A_log.data = self.episodic_A_log.data.float()
            self.episodic_dt_bias.data = self.episodic_dt_bias.data.float()
        return self

    def copy_backbone_from_gdn(self, gdn_layer: nn.Module) -> None:
        """Copy exact initialized GDN weights for bit-aligned step-0 comparison."""
        with torch.no_grad():
            for name in (
                "q_proj", "k_proj", "v_proj", "a_proj", "b_proj", "g_proj", "o_proj",
                "q_conv1d", "k_conv1d", "v_conv1d", "o_norm",
            ):
                if hasattr(self, name) and hasattr(gdn_layer, name):
                    getattr(self, name).load_state_dict(getattr(gdn_layer, name).state_dict())
            self.A_log.copy_(gdn_layer.A_log.float())
            self.dt_bias.copy_(gdn_layer.dt_bias.float())
            if self.routed_dt_scale != 1.0 or (self.num_shared_heads > 0 and self.shared_dt_scale != 1.0):
                dt_cur = F.softplus(self.dt_bias.float())
                scales = torch.full_like(dt_cur, self.routed_dt_scale)
                if self.num_shared_heads > 0:
                    scales[: self.num_shared_heads] = self.shared_dt_scale
                dt_new = (dt_cur * scales).clamp(min=1e-5)
                inv_dt = dt_new + torch.log(-torch.expm1(-dt_new))
                self.dt_bias.copy_(inv_dt)
            if self.parallel_gdn_stream:
                self.episodic_A_log.copy_(gdn_layer.A_log.float())
                ep_dt_cur = F.softplus(gdn_layer.dt_bias.float())
                ep_dt_new = (ep_dt_cur * self.episodic_dt_scale).clamp(min=1e-5)
                ep_inv_dt = ep_dt_new + torch.log(-torch.expm1(-ep_dt_new))
                self.episodic_dt_bias.copy_(ep_inv_dt)

    def _record_write_counts(self, write_idx: torch.Tensor) -> None:
        if self.router_bias_enabled and self.training:
            with torch.no_grad():
                fast_accum_expert_counts(write_idx.detach(), self.router_bias_pending_counts)

    def _biased_selection_logits(self, raw_logits: torch.Tensor) -> torch.Tensor:
        """Scale-invariant selection-only biased logits (never leaks into write_gate/read_weight)."""
        raw_det = raw_logits.detach()
        if not self.router_bias_enabled:
            return raw_det
        mean_l = raw_det.mean(dim=-1, keepdim=True)
        scale_std = (raw_det - mean_l).square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
        return ((raw_det - mean_l) / scale_std) + self.router_bias

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = False,
        output_attentions: bool = False,
        **kwargs,
    ):
        del attention_mask, output_attentions, kwargs
        is_cached_mode = bool(use_cache or past_key_values is not None)
        last_state = get_layer_cache(module=self, past_key_values=past_key_values) if is_cached_mode else None
        prev_rec: StateMoERecurrentState | None = (
            last_state["recurrent_state"] if last_state is not None else None
        )
        conv_state_q, conv_state_k, conv_state_v = None, None, None

        if self.use_short_conv and (not is_cached_mode):
            qkv_proj_w = torch.cat(
                (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight),
                dim=0,
            )
            qkv = F.linear(hidden_states, qkv_proj_w)
            qkv_weight = torch.cat(
                (
                    self.q_conv1d.weight.squeeze(1),
                    self.k_conv1d.weight.squeeze(1),
                    self.v_conv1d.weight.squeeze(1),
                ),
                dim=0,
            )
            qkv, _ = causal_conv1d(
                x=qkv,
                weight=qkv_weight,
                bias=None,
                activation=self.q_conv1d.activation,
                backend=self.q_conv1d.backend,
            )
        elif self.use_short_conv:
            qkv = None
            qkv_proj_w = torch.cat(
                (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight),
                dim=0,
            )
            q_in, k_in, v_in = torch.split(
                F.linear(hidden_states, qkv_proj_w),
                [self.key_dim, self.key_dim, self.value_dim],
                dim=-1,
            )
            if last_state is not None and last_state.get("conv_state") is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state["conv_state"]
            q, conv_state_q = self.q_conv1d(x=q_in.contiguous(), cache=conv_state_q, output_final_state=use_cache)
            k, conv_state_k = self.k_conv1d(x=k_in.contiguous(), cache=conv_state_k, output_final_state=use_cache)
            v, conv_state_v = self.v_conv1d(x=v_in.contiguous(), cache=conv_state_v, output_final_state=use_cache)
        else:
            qkv = None
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))

        batch, length, _ = hidden_states.shape
        if self.fuse_abg_proj and self.use_gate:
            if self.parallel_gdn_stream:
                abge_w = torch.cat(
                    (self.a_proj.weight, self.b_proj.weight, self.g_proj.weight, self.ep_gate_proj.weight),
                    dim=0,
                )
                abge = F.linear(hidden_states, abge_w)
                a_raw, b_raw, g_raw_cached, ep_raw_cached = torch.split(
                    abge, [self.num_heads, self.num_heads, self.value_dim, self.num_heads], dim=-1
                )
            else:
                abg_w = torch.cat((self.a_proj.weight, self.b_proj.weight, self.g_proj.weight), dim=0)
                abg = F.linear(hidden_states, abg_w)
                a_raw, b_raw, g_raw_cached = torch.split(
                    abg, [self.num_heads, self.num_heads, self.value_dim], dim=-1
                )
                ep_raw_cached = None
        else:
            a_raw = self.a_proj(hidden_states)
            b_raw = self.b_proj(hidden_states)
            g_raw_cached = None
            ep_raw_cached = None

        eff_arch_mode = self._override_arch_mode or self.arch_mode
        eff_refresh_interval = int(self._override_refresh_interval or self.refresh_interval)
        eff_mask_unwritten = (
            self.mask_unwritten_reads
            if self._override_mask_unwritten_reads is None
            else bool(self._override_mask_unwritten_reads)
        )
        scale = self.head_dim**-0.5
        route_scale = scale if self.router_logit_scale is None else self.router_logit_scale

        # Real O(1) single-step recurrent decode (or mid-window B continuation) under use_cache
        if is_cached_mode and (not self.training) and (
            length == 1
            or (
                eff_arch_mode == "b"
                and prev_rec is not None
                and (prev_rec.step_pos % eff_refresh_interval) != 0
            )
        ):
            if qkv is not None:
                q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = q.reshape(batch, length, self.num_heads, self.head_dim)
            k = k.reshape(batch, length, self.num_heads, self.head_dim)
            v = v.reshape(batch, length, self.num_heads, self.head_v_dim)
            o_dense = None
            if self.num_shared_heads > 0:
                hs = self.num_shared_heads
                q_s, k_s, v_s, a_s, b_s = q[:, :, :hs], k[:, :, :hs], v[:, :, :hs], a_raw[:, :, :hs], b_raw[:, :, :hs]
                q_r, k_r, v_r, a_r, b_r = q[:, :, hs:], k[:, :, hs:], v[:, :, hs:], a_raw[:, :, hs:], b_raw[:, :, hs:]
                A_s, dt_s = self.A_log[:hs], self.dt_bias[:hs]
                A_r, dt_r = self.A_log[hs:], self.dt_bias[hs:]
                g_s = -A_s.float().exp() * F.softplus(a_s.float() + dt_s.float())
                beta_s = torch.sigmoid(b_s.float())
                if self.shared_allow_neg_eigval:
                    beta_s = beta_s * 2.0
                q_sn = F.normalize(q_s.float(), p=2, dim=-1, eps=1e-6)
                k_sn = F.normalize(k_s.float(), p=2, dim=-1, eps=1e-6)
                sh_state = None if prev_rec is None else prev_rec.shared_state
                sh_outs = []
                for t_i in range(length):
                    o_st, sh_state = gdn_single_step(
                        q_sn[:, t_i : t_i + 1],
                        k_sn[:, t_i : t_i + 1],
                        v_s[:, t_i : t_i + 1],
                        g_s[:, t_i : t_i + 1],
                        beta_s[:, t_i : t_i + 1],
                        sh_state,
                        scale=scale,
                    )
                    sh_outs.append(o_st)
                o_shared = torch.cat(sh_outs, dim=1).to(v.dtype)
            elif self.parallel_gdn_stream:
                g_d = -self.A_log.float().exp() * F.softplus(a_raw.float() + self.dt_bias.float())
                if self.dense_decay_floor > 0.0:
                    g_d = g_d - self.dense_decay_floor
                beta_d = torch.sigmoid(b_raw.float())
                if self.allow_neg_eigval:
                    beta_d = beta_d * 2.0
                q_dn = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
                k_dn = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
                sh_state = None if prev_rec is None else prev_rec.shared_state
                d_outs = []
                for t_i in range(length):
                    o_dt, sh_state = gdn_single_step(
                        q_dn[:, t_i : t_i + 1],
                        k_dn[:, t_i : t_i + 1],
                        v[:, t_i : t_i + 1],
                        g_d[:, t_i : t_i + 1],
                        beta_d[:, t_i : t_i + 1],
                        sh_state,
                        scale=scale,
                    )
                    d_outs.append(o_dt)
                o_dense = torch.cat(d_outs, dim=1).to(v.dtype)
                o_shared = None
                q_r, k_r, v_r, a_r, b_r, A_r, dt_r = q, k, v, a_raw, b_raw, self.episodic_A_log, self.episodic_dt_bias
            else:
                o_shared = None
                sh_state = None
                q_r, k_r, v_r, a_r, b_r, A_r, dt_r = q, k, v, a_raw, b_raw, self.A_log, self.dt_bias

            use_fast_dec_prep = (
                length == 1
                and q_r.is_cuda
                and (not torch.is_grad_enabled())
                and eff_arch_mode in ("b", "d")
                and (not self.per_head_address)
                and self.write_gate_mode in ("selected_sigmoid", "softmax_top1", "softmax_calibrated", "neg_eig_top1")
            )
            if use_fast_dec_prep:
                q_rn, k_rn, addr_use, write_idx, write_gate, g_r, beta_eff_r, _, _ = fused_static_route_prep(
                    q_r,
                    k_r,
                    self.route_keys,
                    None,
                    a_r,
                    b_r,
                    A_r,
                    dt_r,
                    self.router_bias,
                    self.router_bias_pending_counts,
                    scale=route_scale,
                    write_gate_mode=self.write_gate_mode,
                    write_gate_scale=self.write_gate_scale,
                    use_bias=self.router_bias_enabled,
                    record_counts=False,
                    compute_read_top2=False,
                    expert_dt_bias=self.expert_dt_bias,
                )
                read_idx = None
                read_weight = None
                idx_proj_use = self.index_proj
                if eff_arch_mode == "b" and not self.b_scalar_gamma and hasattr(self, "gamma_proj"):
                    gamma_use = F.softplus(self.gamma_proj(hidden_states).float())
                else:
                    gamma_use = self.gamma
            else:
                beta_pre_r = torch.sigmoid(b_r.float())
                # Match prefill q_n/k_n quantization contract (fused_static_route_prep casts L2-normalized q/k to q.dtype)
                q_rn = F.normalize(q_r.float(), p=2, dim=-1, eps=1e-6).to(q_r.dtype)
                k_rn = F.normalize(k_r.float(), p=2, dim=-1, eps=1e-6).to(k_r.dtype)

                if eff_arch_mode in ("m1", "m2"):
                    raw_logits = self.router(hidden_states).float()
                    if self.router_logit_scale is not None:
                        raw_logits = raw_logits * self.router_logit_scale
                    sel_logits = self._biased_selection_logits(raw_logits)
                    write_idx = sel_logits.argmax(dim=-1).to(torch.int32)
                    write_gate = _compute_write_gate(
                        raw_logits, write_idx.long(),
                        mode=self.write_gate_mode, num_experts=self.num_experts, scale=self.write_gate_scale,
                    )
                    beta_eff_r = beta_pre_r * write_gate.unsqueeze(-1)
                    if eff_arch_mode == "m2":
                        read_idx = torch.topk(sel_logits, self.read_topk, dim=-1, sorted=True).indices.to(torch.int32)
                        if self.include_write_in_read:
                            has_w = (read_idx == write_idx.unsqueeze(-1)).any(dim=-1)
                            read_idx = read_idx.clone()
                            read_idx[..., -1] = torch.where(has_w, read_idx[..., -1], write_idx)
                        read_weight = torch.softmax(raw_logits.gather(-1, read_idx.long()), dim=-1)
                    else:
                        read_idx = None
                        read_weight = None
                    addr_use = None
                    idx_proj_use = None
                    gamma_use = None
                else:
                    c_w = F.normalize(self.route_keys.float(), p=2, dim=-1)
                    if self.per_head_address:
                        write_logits = torch.einsum("bthk,hek->bte", k_rn.float(), c_w) * (route_scale / float(self.num_routed_heads))
                    else:
                        write_logits = F.linear(k_rn.mean(dim=2), c_w) * route_scale
                    sel_w = self._biased_selection_logits(write_logits)
                    write_idx = sel_w.argmax(dim=-1).to(torch.int32)
                    write_gate = _compute_write_gate(
                        write_logits, write_idx.long(),
                        mode=self.write_gate_mode, num_experts=self.num_experts, scale=self.write_gate_scale,
                    )
                    beta_eff_r = beta_pre_r * write_gate.unsqueeze(-1)
                    if eff_arch_mode == "s":
                        c_r = c_w if self.shared_address else F.normalize(self.read_route_keys.float(), p=2, dim=-1)
                        if self.per_head_address:
                            r_logits = torch.einsum("bthk,hek->bte", q_rn.float(), c_r) * (route_scale / float(self.num_routed_heads))
                        else:
                            r_logits = F.linear(q_rn.mean(dim=2), c_r) * route_scale
                        if eff_mask_unwritten:
                            wm_cur = (
                                prev_rec.written_mask.bool().clone()
                                if (prev_rec is not None and prev_rec.written_mask is not None)
                                else (
                                    torch.ones((batch, self.num_experts), device=q.device, dtype=torch.bool)
                                    if prev_rec is not None
                                    else torch.zeros((batch, self.num_experts), device=q.device, dtype=torch.bool)
                                )
                            )
                            if length == 1:
                                wm_cur[torch.arange(batch, device=q.device), write_idx[:, 0].long()] = True
                                r_logits = torch.where(wm_cur.unsqueeze(1), r_logits, torch.full_like(r_logits, -1.0e4))
                            else:
                                wm_seq = compute_causal_written_mask(
                                    write_idx, self.num_experts, has_initial_state=(prev_rec is not None and prev_rec.written_mask is None)
                                ) | wm_cur.unsqueeze(1)
                                r_logits = torch.where(wm_seq, r_logits, torch.full_like(r_logits, -1.0e4))
                        read_idx = torch.topk(r_logits, self.read_topk, dim=-1, sorted=True).indices.to(torch.int32)
                        read_weight = torch.softmax(r_logits.gather(-1, read_idx.long()), dim=-1)
                        addr_use = None
                        idx_proj_use = None
                        gamma_use = None
                    else:
                        read_idx = None
                        read_weight = None
                        addr_use = c_w
                        idx_proj_use = self.index_proj
                        if eff_arch_mode == "b" and not self.b_scalar_gamma and hasattr(self, "gamma_proj"):
                            gamma_use = F.softplus(self.gamma_proj(hidden_states).float())
                        else:
                            gamma_use = self.gamma

                if self.expert_dt_bias is not None:
                    eff_dt_r = dt_r.float() + self.expert_dt_bias.float().T[write_idx.long()]
                else:
                    eff_dt_r = dt_r.float()
                g_r = -A_r.float().exp() * F.softplus(a_r.float() + eff_dt_r)

            if self.decoupled_write_gate and self.w_proj is not None and eff_arch_mode == "d":
                if self.ew_gate_granularity == "head":
                    w_scale = (0.5 * write_gate) if self.write_gate_mode == "neg_eig_top1" else write_gate
                    w_h_gate = torch.sigmoid(self.w_proj(hidden_states).float()) * w_scale.unsqueeze(-1)
                    v_r_step = (v_r.float() * w_h_gate.unsqueeze(-1)).to(v_r.dtype)
                else:
                    w_logits = self.w_proj(hidden_states).reshape(batch, length, self.num_routed_heads, self.head_v_dim)
                    v_r_step = fused_ew_pregate(
                        v_r, w_logits, write_gate, half_scale=(self.write_gate_mode == "neg_eig_top1")
                    )
                use_v_pregated = True
            else:
                v_r_step = v_r
                use_v_pregated = False

            if length == 1:
                o_routed, new_rec = state_moe_single_step(
                    q_rn, k_rn, v_r_step, g_r, beta_eff_r, write_idx, prev_rec,
                    arch_mode=eff_arch_mode,
                    num_experts=self.num_experts,
                    read_topk=self.read_topk,
                    scale=scale,
                    route_scale=route_scale,
                    read_idx=read_idx,
                    read_weight=read_weight,
                    address=addr_use,
                    index_proj=idx_proj_use,
                    gamma=gamma_use,
                    refresh_interval=eff_refresh_interval,
                    rms_norm_dynamic=self.rms_norm_dynamic,
                    dyn_norm_mode=self.dyn_norm_mode,
                    dyn_bound=self.dyn_bound,
                    dyn_tau=self.dyn_tau,
                    rerank_topk=self.rerank_topk,
                    mask_unwritten_reads=eff_mask_unwritten,
                    adaptive_k_mode=self.adaptive_k_mode,
                    adaptive_k_min=self.adaptive_k_min,
                    adaptive_k_tau=self._adaptive_k_tau_val,
                    return_metadata=False,
                    v_pregated=use_v_pregated,
                )
            else:
                o_routed, new_rec, _ = state_moe_recurrent_sequence_ref(
                    q_rn, k_rn, v_r_step, g_r, beta_eff_r, write_idx,
                    arch_mode=eff_arch_mode,
                    num_experts=self.num_experts,
                    read_topk=self.read_topk,
                    scale=scale,
                    route_scale=route_scale,
                    read_idx=read_idx,
                    read_weight=read_weight,
                    address=addr_use,
                    index_proj=idx_proj_use,
                    gamma=gamma_use,
                    refresh_interval=eff_refresh_interval,
                    rms_norm_dynamic=self.rms_norm_dynamic,
                    dyn_norm_mode=self.dyn_norm_mode,
                    dyn_bound=self.dyn_bound,
                    dyn_tau=self.dyn_tau,
                    rerank_topk=self.rerank_topk,
                    mask_unwritten_reads=eff_mask_unwritten,
                    adaptive_k_mode=self.adaptive_k_mode,
                    adaptive_k_min=self.adaptive_k_min,
                    adaptive_k_tau=self._adaptive_k_tau_val,
                    initial_cache=prev_rec,
                    v_pregated=use_v_pregated,
                )
            new_rec.shared_state = sh_state
            update_layer_cache(
                module=self,
                past_key_values=past_key_values,
                recurrent_state=new_rec,
                conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
                offset=length,
            )
            if o_dense is not None:
                if self._override_ep_gate_zero:
                    output = o_dense
                elif ep_raw_cached is not None:
                    output = fused_dual_stream_gate_add(o_dense, o_routed, ep_raw_cached, self.ep_gate_proj.bias)
                else:
                    output = fused_dual_stream_gate_add(o_dense, o_routed, self.ep_gate_proj(hidden_states), None)
            elif o_shared is not None:
                output = torch.cat((o_shared, o_routed), dim=2)
            else:
                output = o_routed
            if self.use_gate:
                g_out = (self.g_proj(hidden_states) if g_raw_cached is None else g_raw_cached).reshape(
                    batch, length, self.num_heads, self.head_v_dim
                )
                output = self.o_norm(output, g_out)
            else:
                output = self.o_norm(output)
            output = self.o_proj(output.reshape(batch, length, -1))
            return output, None, past_key_values

        init_routed_state = None
        init_shared_state = None
        if prev_rec is not None:
            init_routed_state = prev_rec.routed_state.to(hidden_states.dtype)
            init_shared_state = (
                None if prev_rec.shared_state is None else prev_rec.shared_state.to(hidden_states.dtype)
            )

        o_dense: torch.Tensor | None = None
        # Optional Hybrid Shared+Routed head split (default num_shared_heads=0 for strict M/S/B/D)
        if self.num_shared_heads > 0:
            hs = self.num_shared_heads
            use_fused_split = qkv is not None and hidden_states.is_cuda and (not is_cached_mode)
            if use_fused_split:
                q_s, k_s, v_s, a_s, b_s, q_r, k_r, v_r, a_r, b_r = fused_split_qkvab_heads(
                    qkv,
                    a_raw,
                    b_raw,
                    num_shared_heads=hs,
                    num_heads=self.num_heads,
                    head_dim=self.head_dim,
                    head_v_dim=self.head_v_dim,
                    norm_shared_qk_beta=True,
                )
                if self.shared_allow_neg_eigval:
                    b_s = b_s * 2.0
            else:
                if qkv is not None:
                    q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
                q = q.reshape(batch, length, self.num_heads, self.head_dim)
                k = k.reshape(batch, length, self.num_heads, self.head_dim)
                v = v.reshape(batch, length, self.num_heads, self.head_v_dim)
                q_s, k_s, v_s = q[:, :, :hs], k[:, :, :hs], v[:, :, :hs]
                a_s, b_s = a_raw[:, :, :hs], b_raw[:, :, :hs]
                q_r = q[:, :, hs:].contiguous()
                k_r = k[:, :, hs:].contiguous()
                v_r = v[:, :, hs:].contiguous()
                a_r = a_raw[:, :, hs:].contiguous()
                b_r = b_raw[:, :, hs:].contiguous()
            o_shared, shared_final_state = chunk_gated_delta_rule(
                q=q_s,
                k=k_s,
                v=v_s,
                g=a_s,
                beta=b_s,
                initial_state=init_shared_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=not use_fused_split,
                use_gate_in_kernel=True,
                A_log=self.A_log[:hs],
                dt_bias=self.dt_bias[:hs],
                use_beta_sigmoid_in_kernel=not use_fused_split,
                allow_neg_eigval=(self.shared_allow_neg_eigval and not use_fused_split),
                state_v_first=not is_cached_mode,
                chunk_size=self.chunk_size,
            )
            A_r = self.A_log[hs:]
            dt_r = self.dt_bias[hs:]
        else:
            if qkv is not None:
                q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = q.reshape(batch, length, self.num_heads, self.head_dim)
            k = k.reshape(batch, length, self.num_heads, self.head_dim)
            v = v.reshape(batch, length, self.num_heads, self.head_v_dim)
            o_shared = None
            shared_final_state = None
            if self.parallel_gdn_stream:
                q_r, k_r, v_r, a_r, b_r, A_r, dt_r = q, k, v, a_raw, b_raw, self.episodic_A_log, self.episodic_dt_bias
            else:
                q_r, k_r, v_r, a_r, b_r, A_r, dt_r = q, k, v, a_raw, b_raw, self.A_log, self.dt_bias

        use_fused = hidden_states.is_cuda and self.write_gate_mode in (
            "softmax_top1",
            "selected_sigmoid",
            "softmax_calibrated",
            "neg_eig_top1",
        )
        rec_counts = bool(self.router_bias_enabled and self.training and torch.is_grad_enabled())
        diag_meta: dict[str, torch.Tensor] | None = None
        routed_final_state: torch.Tensor | None = None
        last_boundary_z: torch.Tensor | None = None

        if eff_arch_mode in ("m1", "m2"):
            raw_logits = self.router(hidden_states)
            if self.router_logit_scale is not None:
                raw_logits = raw_logits * self.router_logit_scale
            if use_fused:
                write_idx, write_gate, g_r, beta_eff_r = fused_router_decay_beta(
                    raw_logits,
                    None if eff_arch_mode == "m1" else a_r,
                    b_r,
                    None if eff_arch_mode == "m1" else A_r,
                    None if eff_arch_mode == "m1" else dt_r,
                    self.router_bias,
                    self.router_bias_pending_counts,
                    write_gate_mode=self.write_gate_mode,
                    write_gate_scale=self.write_gate_scale,
                    use_bias=self.router_bias_enabled,
                    record_counts=rec_counts,
                )
            else:
                raw_f = raw_logits.float()
                g_r = -A_r.float().exp() * F.softplus(a_r.float() + dt_r.float())
                beta_pre_r = torch.sigmoid(b_r.float())
                sel_logits = self._biased_selection_logits(raw_f)
                write_idx = sel_logits.argmax(dim=-1).to(torch.int32)
                self._record_write_counts(write_idx)
                write_gate = _compute_write_gate(
                    raw_f, write_idx.long(),
                    mode=self.write_gate_mode, num_experts=self.num_experts, scale=self.write_gate_scale,
                )
                beta_eff_r = beta_pre_r * write_gate.unsqueeze(-1)
            if eff_arch_mode == "m1":
                o_routed, routed_final_state = chunk_state_moe_m1(
                    q=q_r,
                    k=k_r,
                    v=v_r,
                    g=a_r if use_fused else g_r,
                    beta=beta_eff_r,
                    write_idx=write_idx, read_idx=None, read_weight=None,
                    initial_state=init_routed_state,
                    output_final_state=use_cache,
                    num_experts=self.num_experts, chunk_size=self.chunk_size,
                    validate_routes=False, state_v_first=True,
                    use_gate_in_kernel=use_fused,
                    A_log=A_r if use_fused else None,
                    dt_bias=dt_r if use_fused else None,
                )
                if self._capture_diagnostics:
                    with torch.no_grad():
                        bp_diag = torch.sigmoid(b_r.float())
                        g_diag = -A_r.float().exp() * F.softplus(a_r.float() + dt_r.float())
                    diag_meta = {
                        "write_idx": write_idx.detach(),
                        "read_idx": write_idx.unsqueeze(-1).detach(),
                        "read_weight": torch.ones((*write_idx.shape, 1), device=q.device),
                        "write_gate": write_gate.detach(),
                        "beta_pre": bp_diag.detach(),
                        "beta_eff": beta_eff_r.detach(),
                        "log_decay": g_diag.detach(),
                    }
            else:
                # True write-only + Top-2 sparse readout M2 (T writes + 2T sparse reads)
                if use_fused:
                    q_n, k_n, _, _ = fused_qk_l2norm_and_mean(q_r, k_r, compute_mean=False)
                elif q_r.is_cuda:
                    q_n = l2norm(q_r)
                    k_n = l2norm(k_r)
                else:
                    q_n = F.normalize(q_r.float(), p=2, dim=-1, eps=1e-6).to(q_r.dtype)
                    k_n = F.normalize(k_r.float(), p=2, dim=-1, eps=1e-6).to(k_r.dtype)
                if use_fused and self.read_topk == 2:
                    read_idx, read_weight = fused_top2_read_weight(
                        raw_logits,
                        write_idx,
                        self.router_bias,
                        use_bias=self.router_bias_enabled,
                        include_write=self.include_write_in_read,
                    )
                else:
                    raw_f = raw_logits.float()
                    sel_logits = self._biased_selection_logits(raw_f)
                    read_idx = torch.topk(sel_logits, self.read_topk, dim=-1, sorted=True).indices.to(torch.int32)
                    if self.include_write_in_read:
                        has_w = (read_idx == write_idx.unsqueeze(-1)).any(dim=-1)
                        read_idx = read_idx.clone()
                        read_idx[..., -1] = torch.where(has_w, read_idx[..., -1], write_idx)
                    read_weight = torch.softmax(raw_f.gather(-1, read_idx.long()), dim=-1)
                o_routed, routed_final_state = fast_write_only_sparse_readout(
                    q_n, k_n, v_r, g_r, beta_eff_r,
                    write_idx, read_idx, read_weight,
                    num_experts=self.num_experts, chunk_size=self.chunk_size, scale=scale,
                    initial_state=init_routed_state,
                    output_final_state=use_cache,
                    deterministic_tape=self.deterministic_tape,
                    vjp_bv=self.vjp_bv,
                    vjp_num_warps=self.vjp_num_warps,
                )
                if self._capture_diagnostics:
                    with torch.no_grad():
                        bp_diag = torch.sigmoid(b_r.float())
                    diag_meta = {
                        "write_idx": write_idx.detach(),
                        "read_idx": read_idx.detach(),
                        "read_weight": read_weight.detach(),
                        "write_gate": write_gate.detach(),
                        "beta_pre": bp_diag.detach(),
                        "beta_eff": beta_eff_r.detach(),
                        "log_decay": g_r.detach(),
                    }
        else:
            # S, B, D share fused Triton L2-normalized Q/K and shared address matrix C
            if use_fused and (not self.per_head_address) and (eff_arch_mode != "s" or (self.read_topk == 2 and not eff_mask_unwritten)):
                q_n, k_n, c_w, write_idx, write_gate, g_r, beta_eff_r, read_idx, read_weight = fused_static_route_prep(
                    q_r,
                    k_r,
                    self.route_keys,
                    None if (eff_arch_mode != "s" or self.shared_address) else self.read_route_keys,
                    a_r,
                    b_r,
                    A_r,
                    dt_r,
                    self.router_bias,
                    self.router_bias_pending_counts,
                    scale=route_scale,
                    write_gate_mode=self.write_gate_mode,
                    write_gate_scale=self.write_gate_scale,
                    use_bias=self.router_bias_enabled,
                    record_counts=rec_counts,
                    compute_read_top2=(eff_arch_mode == "s"),
                    expert_dt_bias=self.expert_dt_bias,
                )
            else:
                if q_r.is_cuda:
                    q_n, k_n, _, _ = fused_qk_l2norm_and_mean(q_r, k_r, compute_mean=False)
                else:
                    q_n = F.normalize(q_r.float(), p=2, dim=-1, eps=1e-6).to(q_r.dtype)
                    k_n = F.normalize(k_r.float(), p=2, dim=-1, eps=1e-6).to(k_r.dtype)
                c_w = F.normalize(self.route_keys.float(), p=2, dim=-1)
                if self.per_head_address:
                    cw_flat = c_w.permute(1, 0, 2).reshape(self.num_experts, self.num_routed_heads * self.head_dim).to(k_n.dtype)
                    write_logits = (
                        F.linear(k_n.contiguous().reshape(batch * length, self.num_routed_heads * self.head_dim), cw_flat)
                        .float()
                        .reshape(batch, length, self.num_experts)
                        * (route_scale / float(self.num_routed_heads))
                    )
                else:
                    k_mean = k_n.float().mean(dim=2)
                    write_logits = F.linear(k_mean, c_w) * route_scale
                if use_fused and (self.expert_dt_bias is None):
                    write_idx, write_gate, g_r, beta_eff_r = fused_router_decay_beta(
                        write_logits,
                        a_r,
                        b_r,
                        A_r,
                        dt_r,
                        self.router_bias,
                        self.router_bias_pending_counts,
                        write_gate_mode=self.write_gate_mode,
                        write_gate_scale=self.write_gate_scale,
                        use_bias=self.router_bias_enabled,
                        record_counts=rec_counts,
                    )
                else:
                    beta_pre_r = torch.sigmoid(b_r.float())
                    w_sel = self._biased_selection_logits(write_logits)
                    write_idx = w_sel.argmax(dim=-1).to(torch.int32)
                    if rec_counts:
                        self._record_write_counts(write_idx)
                    write_gate = _compute_write_gate(
                        write_logits, write_idx.long(),
                        mode=self.write_gate_mode, num_experts=self.num_experts, scale=self.write_gate_scale,
                    )
                    beta_eff_r = beta_pre_r * write_gate.unsqueeze(-1)
                    eff_dt_r = (
                        dt_r.float() + self.expert_dt_bias.float().T[write_idx.long()]
                        if self.expert_dt_bias is not None
                        else dt_r.float()
                    )
                    g_r = -A_r.float().exp() * F.softplus(a_r.float() + eff_dt_r)
                read_idx = None
                read_weight = None

            if self.parallel_gdn_stream:
                if hidden_states.is_cuda:
                    if self.dense_decay_floor > 0.0:
                        g_d = (
                            -self.A_log.float().exp() * F.softplus(a_raw.float() + self.dt_bias.float())
                            - self.dense_decay_floor
                        )
                        o_dense, shared_final_state = chunk_gated_delta_rule(
                            q=q_n,
                            k=k_n,
                            v=v_r,
                            g=g_d,
                            beta=b_raw,
                            initial_state=init_shared_state,
                            output_final_state=use_cache,
                            use_qk_l2norm_in_kernel=False,
                            use_gate_in_kernel=False,
                            use_beta_sigmoid_in_kernel=True,
                            allow_neg_eigval=self.allow_neg_eigval,
                            state_v_first=not is_cached_mode,
                            chunk_size=self.chunk_size,
                        )
                    else:
                        o_dense, shared_final_state = chunk_gated_delta_rule(
                            q=q_n,
                            k=k_n,
                            v=v_r,
                            g=a_raw,
                            beta=b_raw,
                            initial_state=init_shared_state,
                            output_final_state=use_cache,
                            use_qk_l2norm_in_kernel=False,
                            use_gate_in_kernel=True,
                            A_log=self.A_log,
                            dt_bias=self.dt_bias,
                            use_beta_sigmoid_in_kernel=True,
                            allow_neg_eigval=self.allow_neg_eigval,
                            state_v_first=not is_cached_mode,
                            chunk_size=self.chunk_size,
                        )
                else:
                    g_d = -self.A_log.float().exp() * F.softplus(a_raw.float() + self.dt_bias.float())
                    if self.dense_decay_floor > 0.0:
                        g_d = g_d - self.dense_decay_floor
                    beta_d = torch.sigmoid(b_raw.float())
                    if self.allow_neg_eigval:
                        beta_d = beta_d * 2.0
                    sh_st = init_shared_state
                    d_outs = []
                    for t_i in range(length):
                        o_dt, sh_st = gdn_single_step(
                            q_n[:, t_i : t_i + 1], k_n[:, t_i : t_i + 1], v_r[:, t_i : t_i + 1],
                            g_d[:, t_i : t_i + 1], beta_d[:, t_i : t_i + 1], sh_st, scale=scale,
                        )
                        d_outs.append(o_dt)
                    o_dense = torch.cat(d_outs, dim=1).to(v_r.dtype)
                    shared_final_state = sh_st if use_cache else None

            if eff_arch_mode == "s":
                if read_idx is None:
                    c_r = c_w if self.shared_address else F.normalize(self.read_route_keys.float(), p=2, dim=-1)
                    if self.per_head_address:
                        read_logits = torch.einsum("bthk,hek->bte", q_n.float(), c_r) * (route_scale / float(self.num_routed_heads))
                    else:
                        read_logits = F.linear(q_n.float().mean(dim=2), c_r) * route_scale
                    if eff_mask_unwritten:
                        wm_s = compute_causal_written_mask(
                            write_idx, self.num_experts, has_initial_state=(init_routed_state is not None)
                        )
                        read_logits = torch.where(wm_s, read_logits, torch.full_like(read_logits, -1.0e4))
                    read_idx = torch.topk(read_logits.detach(), self.read_topk, dim=-1, sorted=True).indices.to(torch.int32)
                    read_weight = torch.softmax(read_logits.gather(-1, read_idx.long()), dim=-1)
                o_routed, routed_final_state = fast_write_only_sparse_readout(
                    q_n, k_n, v_r, g_r, beta_eff_r,
                    write_idx, read_idx, read_weight,
                    num_experts=self.num_experts, chunk_size=self.chunk_size, scale=scale,
                    initial_state=init_routed_state,
                    output_final_state=use_cache,
                    deterministic_tape=self.deterministic_tape,
                    vjp_bv=self.vjp_bv,
                    vjp_num_warps=self.vjp_num_warps,
                )
                if self._capture_diagnostics:
                    with torch.no_grad():
                        bp_diag = torch.sigmoid(b_r.float())
                    diag_meta = {
                        "write_idx": write_idx.detach(),
                        "read_idx": read_idx.detach(),
                        "read_weight": read_weight.detach(),
                        "write_gate": write_gate.detach(),
                        "beta_pre": bp_diag.detach(),
                        "beta_eff": beta_eff_r.detach(),
                        "log_decay": g_r.detach(),
                    }
            elif eff_arch_mode == "b":
                gamma = self.gamma if (self.b_scalar_gamma or not hasattr(self, "gamma_proj")) else F.softplus(self.gamma_proj(hidden_states).float())
                need_b_meta = bool(self._capture_diagnostics or use_cache or self._dynamic_intervention is not None)
                ret = fast_boundary_state_moe(
                    q_n, k_n, v_r, g_r, beta_eff_r, c_w,
                    index_proj=self.index_proj, gamma=gamma, write_idx=write_idx,
                    refresh_interval=eff_refresh_interval, read_topk=self.read_topk,
                    chunk_size=self.chunk_size, scale=scale, route_scale=route_scale,
                    initial_state=init_routed_state,
                    output_final_state=use_cache,
                    deterministic_tape=self.deterministic_tape,
                    rms_norm_dynamic=self.rms_norm_dynamic,
                    return_metadata=need_b_meta,
                    dyn_norm_mode=self.dyn_norm_mode,
                    dyn_bound=self.dyn_bound,
                    dyn_tau=self.dyn_tau,
                    mask_unwritten_reads=eff_mask_unwritten,
                    vjp_bv=self.vjp_bv,
                    vjp_num_warps=self.vjp_num_warps,
                )
                if need_b_meta:
                    o_routed, routed_final_state, bmeta = ret
                    last_boundary_z = bmeta.get("last_boundary_z")
                    if self._dynamic_intervention in ("shuffle_expert", "shuffle_time"):
                        with torch.no_grad():
                            if self.per_head_address:
                                static_s = torch.einsum("bthk,hek->bte", q_n.float(), c_w) * (route_scale / float(self.num_routed_heads))
                            else:
                                static_s = F.linear(q_n.float().mean(dim=2), c_w) * route_scale
                            dyn_s = bmeta["read_logits"].float() - static_s
                            gen = torch.Generator(device=dyn_s.device)
                            gen.manual_seed(self._intervention_seed + int(self.layer_idx or 0))
                            if self._dynamic_intervention == "shuffle_expert":
                                perm = torch.rand(dyn_s.shape, device=dyn_s.device, generator=gen).argsort(dim=-1)
                                dyn_perm = dyn_s.gather(-1, perm)
                            else:
                                t_perm = torch.randperm(length, device=dyn_s.device, generator=gen)
                                dyn_perm = dyn_s[:, t_perm, :]
                            shuf_scores = static_s + dyn_perm
                            shuf_idx = torch.topk(shuf_scores, self.read_topk, dim=-1, sorted=True).indices.to(torch.int32)
                            shuf_wt = torch.softmax(shuf_scores.gather(-1, shuf_idx.long()), dim=-1)
                            o_routed, routed_final_state = fast_write_only_sparse_readout(
                                q_n, k_n, v_r, g_r, beta_eff_r,
                                write_idx, shuf_idx, shuf_wt,
                                num_experts=self.num_experts, chunk_size=self.chunk_size, scale=scale,
                                initial_state=init_routed_state, output_final_state=use_cache,
                                deterministic_tape=self.deterministic_tape,
                            )
                    if self._capture_diagnostics:
                        with torch.no_grad():
                            bp_diag = torch.sigmoid(b_r.float())
                            if self.per_head_address:
                                static_s = torch.einsum("bthk,hek->bte", q_n.float(), c_w) * (route_scale / float(self.num_routed_heads))
                            else:
                                static_s = F.linear(q_n.float().mean(dim=2), c_w) * route_scale
                            dyn_s = bmeta["read_logits"] - static_s
                        diag_meta = {
                            "write_idx": write_idx.detach(),
                            "read_idx": bmeta["read_idx"].detach(),
                            "read_weight": bmeta["read_weight"].detach(),
                            "write_gate": write_gate.detach(),
                            "beta_pre": bp_diag.detach(),
                            "beta_eff": beta_eff_r.detach(),
                            "log_decay": g_r.detach(),
                            "static_scores": static_s.detach(),
                            "dynamic_scores": dyn_s.detach(),
                            "read_scores": bmeta["read_logits"].detach(),
                            "gamma": gamma.detach(),
                        }
                else:
                    o_routed, routed_final_state = ret
            else:  # eff_arch_mode == "d"
                need_d_meta = bool(
                    self._capture_diagnostics
                    or self._dynamic_intervention is not None
                    or self._oracle_read_expert is not None
                )
                if self.decoupled_write_gate and self.w_proj is not None:
                    if self.ew_gate_granularity == "head":
                        w_scale = (0.5 * write_gate) if self.write_gate_mode == "neg_eig_top1" else write_gate
                        w_h_gate = torch.sigmoid(self.w_proj(hidden_states).float()) * w_scale.unsqueeze(-1)
                        v_d_in = (v_r.float() * w_h_gate.unsqueeze(-1)).to(v_r.dtype)
                    else:
                        w_logits = self.w_proj(hidden_states).reshape(
                            batch, length, self.num_routed_heads, self.head_v_dim
                        )
                        v_d_in = fused_ew_pregate(
                            v_r, w_logits, write_gate, half_scale=(self.write_gate_mode == "neg_eig_top1")
                        )
                    use_v_pregated = True
                else:
                    v_d_in = v_r
                    use_v_pregated = False
                eff_gamma = (
                    torch.zeros_like(self.gamma)
                    if self._dynamic_intervention == "gamma_zero"
                    else self.gamma
                )
                eff_b_only = self._exact_to_boundary_interval is not None
                eff_rc = int(self._exact_to_boundary_interval) if eff_b_only else self.chunk_size
                ret = fast_exact_projected_state_routing(
                    q_n, k_n, v_d_in, g_r, beta_eff_r, c_w, self.index_proj, eff_gamma,
                    read_topk=self.read_topk, index_dim=self.index_dim,
                    routing_chunk_size=eff_rc, write_chunk_size=self.chunk_size,
                    scale=scale, route_scale=route_scale, normalize_qk=False, normalize_address=False,
                    initial_state=init_routed_state,
                    output_final_state=use_cache,
                    write_idx=write_idx, write_gate=None,
                    beta_is_effective=True,
                    deterministic_tape=self.deterministic_tape,
                    rms_norm_dynamic=self.rms_norm_dynamic,
                    rerank_topk=self.rerank_topk,
                    rerank_mode=self.rerank_mode,
                    dyn_norm_mode=self.dyn_norm_mode,
                    dyn_bound=self.dyn_bound,
                    dyn_tau=self.dyn_tau,
                    vjp_bv=self.vjp_bv,
                    vjp_num_warps=self.vjp_num_warps,
                    mask_unwritten_reads=eff_mask_unwritten,
                    adaptive_k_mode=self.adaptive_k_mode,
                    adaptive_k_min=self.adaptive_k_min,
                    adaptive_k_tau=self._adaptive_k_tau_val,
                    pending_active_edges=(
                        self.adaptive_k_pending_edges
                        if (self.adaptive_k_pending_edges is not None and self.training and torch.is_grad_enabled())
                        else None
                    ),
                    v_pregated=use_v_pregated,
                    boundary_only_index=eff_b_only,
                    return_metadata=need_d_meta,
                )
                if need_d_meta:
                    o_routed, routed_final_state, dmeta = ret
                    if self._oracle_read_expert is not None:
                        with torch.no_grad():
                            oe = self._oracle_read_expert.to(device=q_n.device, dtype=torch.int32)
                            if oe.ndim == 1:
                                oe = oe.unsqueeze(1).expand(batch, length)
                            if (oe < 0).any():
                                ora_idx = dmeta["read_idx"].clone()
                                ora_wt = dmeta["read_weight"].float().clone()
                                omask = oe >= 0
                                ora_idx = torch.where(omask.unsqueeze(-1), torch.full_like(ora_idx, -1), ora_idx)
                                ora_idx[..., 0] = torch.where(omask, oe, ora_idx[..., 0])
                                ora_wt = torch.where(omask.unsqueeze(-1), torch.zeros_like(ora_wt), ora_wt)
                                ora_wt[..., 0] = torch.where(omask, torch.ones_like(ora_wt[..., 0]), ora_wt[..., 0])
                            else:
                                ora_idx = torch.full((batch, length, self.read_topk), -1, device=q_n.device, dtype=torch.int32)
                                ora_idx[..., 0] = oe
                                ora_wt = torch.zeros((batch, length, self.read_topk), device=q_n.device, dtype=torch.float32)
                                ora_wt[..., 0] = 1.0
                            o_routed, routed_final_state = fast_write_only_sparse_readout(
                                q_n, k_n, v_d_in, g_r, beta_eff_r,
                                write_idx, ora_idx, ora_wt,
                                num_experts=self.num_experts, chunk_size=self.chunk_size, scale=scale,
                                initial_state=init_routed_state, output_final_state=use_cache,
                                deterministic_tape=self.deterministic_tape,
                                v_pregated=use_v_pregated,
                            )
                    elif self._dynamic_intervention == "state_content_shuffle":
                        with torch.no_grad():
                            gen = torch.Generator(device=q_n.device)
                            gen.manual_seed(self._intervention_seed + int(self.layer_idx or 0))
                            shuf_idx = _derange_expert_indices(dmeta["read_idx"], self.num_experts, gen)
                            o_routed, routed_final_state = fast_write_only_sparse_readout(
                                q_n, k_n, v_d_in, g_r, beta_eff_r,
                                write_idx, shuf_idx, dmeta["read_weight"].float().contiguous(),
                                num_experts=self.num_experts, chunk_size=self.chunk_size, scale=scale,
                                initial_state=init_routed_state, output_final_state=use_cache,
                                deterministic_tape=self.deterministic_tape,
                                v_pregated=use_v_pregated,
                            )
                    elif self._dynamic_intervention in ("dyn_score_shuffle", "shuffle_expert", "shuffle_time"):
                        with torch.no_grad():
                            static_s = dmeta["static_scores"].float()
                            dyn_s = dmeta["dynamic_scores"].float()
                            gen = torch.Generator(device=dyn_s.device)
                            gen.manual_seed(self._intervention_seed + int(self.layer_idx or 0))
                            if self._dynamic_intervention in ("dyn_score_shuffle", "shuffle_expert"):
                                perm = torch.rand(dyn_s.shape, device=dyn_s.device, generator=gen).argsort(dim=-1)
                                dyn_perm = dyn_s.gather(-1, perm)
                            else:
                                t_perm = torch.randperm(length, device=dyn_s.device, generator=gen)
                                dyn_perm = dyn_s[:, t_perm, :]
                            shuf_scores = static_s + dyn_perm
                            shuf_idx, shuf_wt = _apply_read_normalization_exact(
                                shuf_scores,
                                self.read_topk,
                                adaptive_k_mode=self.adaptive_k_mode,
                                adaptive_k_min=self.adaptive_k_min,
                                adaptive_k_tau=self._adaptive_k_tau_val,
                            )
                            o_routed, routed_final_state = fast_write_only_sparse_readout(
                                q_n, k_n, v_d_in, g_r, beta_eff_r,
                                write_idx, shuf_idx, shuf_wt,
                                num_experts=self.num_experts, chunk_size=self.chunk_size, scale=scale,
                                initial_state=init_routed_state, output_final_state=use_cache,
                                deterministic_tape=self.deterministic_tape,
                                v_pregated=use_v_pregated,
                            )
                    if self._capture_diagnostics:
                        with torch.no_grad():
                            bp_diag = torch.sigmoid(b_r.float())
                        diag_meta = {
                            "write_idx": write_idx.detach(),
                            "read_idx": dmeta["read_idx"].detach(),
                            "read_weight": dmeta["read_weight"].detach(),
                            "write_gate": write_gate.detach(),
                            "beta_pre": bp_diag.detach(),
                            "beta_eff": beta_eff_r.detach(),
                            "log_decay": g_r.detach(),
                            "static_scores": dmeta["static_scores"].detach(),
                            "dynamic_scores": dmeta["dynamic_scores"].detach(),
                            "read_scores": dmeta["read_scores"].detach(),
                            "gamma": self.gamma.detach(),
                        }
                else:
                    o_routed, routed_final_state = ret

        if use_cache and past_key_values is not None and routed_final_state is not None:
            prev_pos = 0 if prev_rec is None else prev_rec.step_pos
            wm_chunk = compute_causal_written_mask(
                write_idx, self.num_experts, has_initial_state=(prev_rec is not None and prev_rec.written_mask is None)
            )[:, -1, :]
            if prev_rec is not None and prev_rec.written_mask is not None:
                wm_chunk = wm_chunk | prev_rec.written_mask.bool()
            idx_state_out = (
                routed_final_state[..., : self.index_dim].float().contiguous()
                if eff_arch_mode == "d"
                else None
            )
            new_rec = StateMoERecurrentState(
                routed_state=routed_final_state.float(),
                shared_state=None if shared_final_state is None else shared_final_state.float(),
                boundary_z=last_boundary_z if eff_arch_mode == "b" else None,
                index_state=idx_state_out,
                written_mask=wm_chunk,
                step_pos=prev_pos + length,
            )
            update_layer_cache(
                module=self,
                past_key_values=past_key_values,
                recurrent_state=new_rec,
                conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
                offset=length,
            )

        if self._capture_diagnostics and diag_meta is not None:
            self.last_diagnostics = diag_meta

        if o_dense is not None:
            if self._override_ep_gate_zero:
                output = o_dense
            elif ep_raw_cached is not None:
                output = fused_dual_stream_gate_add(o_dense, o_routed, ep_raw_cached, self.ep_gate_proj.bias)
            else:
                output = fused_dual_stream_gate_add(o_dense, o_routed, self.ep_gate_proj(hidden_states), None)
        elif o_shared is not None:
            o_s_eff = torch.zeros_like(o_shared) if self._override_zero_shared else o_shared
            o_r_eff = torch.zeros_like(o_routed) if self._override_zero_routed else o_routed
            output = fused_concat_heads(o_s_eff, o_r_eff) if hidden_states.is_cuda else torch.cat((o_s_eff, o_r_eff), dim=2)
        else:
            output = torch.zeros_like(o_routed) if self._override_zero_routed else o_routed
        if self.use_gate:
            g_out = (self.g_proj(hidden_states) if g_raw_cached is None else g_raw_cached).reshape(
                batch, length, self.num_heads, self.head_v_dim
            )
            output = self.o_norm(output, g_out)
        else:
            output = self.o_norm(output)
        output = self.o_proj(output.reshape(batch, length, -1))
        return output, None, past_key_values


def _parse_layer_schedule(layer_schedule: str, num_layers: int) -> set[int]:
    if layer_schedule == "all":
        return set(range(num_layers))
    if layer_schedule == "every_2":
        return set(range(1, num_layers, 2))
    if layer_schedule == "every_3":
        return set(range(2, num_layers, 3))
    if layer_schedule == "every_4":
        return set(range(3, num_layers, 4))
    if layer_schedule == "mid_8":
        return set(range(8, 16))
    if layer_schedule == "late_8":
        return set(range(num_layers - 8, num_layers))
    if layer_schedule == "early_8":
        return set(range(0, 8))
    if layer_schedule.startswith("custom:"):
        return {int(x.strip()) for x in layer_schedule[len("custom:") :].split(",") if x.strip()}
    raise ValueError(f"Unsupported layer_schedule: {layer_schedule}")


def _parse_layer_modes(default_arch_mode: str, layer_schedule: str, num_layers: int) -> dict[int, str]:
    """Resolve per-layer State MoE mode map ``{layer_idx: arch_mode}``.

    Supports all legacy uniform schedules plus explicit heterogeneous specs:
    - ``hetero:1=s,3=s,13=d,17=d`` (entries with ``=gdn`` stay dense GDN)
    - ``preset:d_every2_no23``: odd layers ``1..21`` as ``d``, layer ``23`` as ``gdn``
    - ``preset:gsd_mid6``: ``{1,3,5,19,21}=s``, ``{7,9,11,13,15,17}=d``, ``23=gdn``
    - ``preset:gbd_core4``: ``{1,3,5,7,9,19,21}=b``, ``{11,13,15,17}=d``, ``23=gdn``
    - ``preset:gsbd_tiered``: ``{1,3,5}=s``, ``{7,9,19,21}=b``, ``{11,13,15,17}=d``, ``23=gdn``
    """
    if layer_schedule.startswith("preset:"):
        preset = layer_schedule[len("preset:") :].strip()
        if preset == "d_every2_no23":
            return {i: "d" for i in range(1, num_layers - 1, 2)}
        if preset == "gsd_mid6":
            raw = {1: "s", 3: "s", 5: "s", 7: "d", 9: "d", 11: "d", 13: "d", 15: "d", 17: "d", 19: "s", 21: "s"}
            return {i: m for i, m in raw.items() if 0 <= i < num_layers}
        if preset == "gbd_core4":
            raw = {1: "b", 3: "b", 5: "b", 7: "b", 9: "b", 11: "d", 13: "d", 15: "d", 17: "d", 19: "b", 21: "b"}
            return {i: m for i, m in raw.items() if 0 <= i < num_layers}
        if preset == "gsbd_tiered":
            raw = {1: "s", 3: "s", 5: "s", 7: "b", 9: "b", 11: "d", 13: "d", 15: "d", 17: "d", 19: "b", 21: "b"}
            return {i: m for i, m in raw.items() if 0 <= i < num_layers}
        if preset == "d_mid10_no1_no23":
            return {i: "d" for i in range(3, num_layers - 1, 2)}
        if preset == "d_core6":
            raw = {7: "d", 9: "d", 11: "d", 13: "d", 15: "d", 17: "d"}
            return {i: m for i, m in raw.items() if 0 <= i < num_layers}
        if preset == "gbd_mid10":
            raw = {3: "b", 5: "b", 7: "b", 9: "b", 11: "d", 13: "d", 15: "d", 17: "d", 19: "b", 21: "b"}
            return {i: m for i, m in raw.items() if 0 <= i < num_layers}
        if preset == "d_late7":
            raw = {9: "d", 11: "d", 13: "d", 15: "d", 17: "d", 19: "d", 21: "d"}
            return {i: m for i, m in raw.items() if 0 <= i < num_layers}
        if preset == "d_late5":
            raw = {13: "d", 15: "d", 17: "d", 19: "d", 21: "d"}
            return {i: m for i, m in raw.items() if 0 <= i < num_layers}
        if preset == "d_late6":
            raw = {11: "d", 13: "d", 15: "d", 17: "d", 19: "d", 21: "d"}
            return {i: m for i, m in raw.items() if 0 <= i < num_layers}
        if preset == "gbd_late7":
            raw = {9: "b", 11: "b", 13: "d", 15: "d", 17: "d", 19: "b", 21: "b"}
            return {i: m for i, m in raw.items() if 0 <= i < num_layers}
        if preset == "g_dhub4_slong2":
            raw = {11: "d", 13: "d", 15: "d", 17: "d", 19: "s", 21: "s"}
            return {i: m for i, m in raw.items() if 0 <= i < num_layers}
        if preset == "g_dhub3_slong2":
            raw = {13: "d", 15: "d", 17: "d", 19: "s", 21: "s"}
            return {i: m for i, m in raw.items() if 0 <= i < num_layers}
        raise ValueError(f"Unsupported layer preset: {preset}")
    if layer_schedule.startswith("hetero:"):
        mode_map: dict[int, str] = {}
        spec = layer_schedule[len("hetero:") :].strip()
        for token in spec.split(","):
            token = token.strip()
            if not token:
                continue
            if "=" not in token:
                raise ValueError(f"Invalid hetero entry '{token}', expected '<idx>=<mode>'")
            lhs, rhs = token.split("=", 1)
            mode = rhs.strip().lower()
            if mode not in ("gdn", "m1", "m2", "s", "b", "d"):
                raise ValueError(f"Unsupported hetero layer mode: {mode}")
            idx_val = int(lhs.strip())
            if not (0 <= idx_val < num_layers):
                raise ValueError(f"Layer index {idx_val} out of range [0, {num_layers})")
            if mode == "gdn":
                mode_map.pop(idx_val, None)
            else:
                mode_map[idx_val] = mode
        return mode_map
    active_layers = _parse_layer_schedule(layer_schedule, num_layers)
    return {i: default_arch_mode for i in sorted(active_layers)}


def _init_replaced_attn_weights(module: nn.Module, *, std: float = 0.02) -> None:
    """Apply standard FLA N(0, std) weight init to replaced Linear/Conv1d submodules without touching special params."""
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                if m.weight.device.type != "meta":
                    nn.init.normal_(m.weight, mean=0.0, std=std)
                    if m.bias is not None and not getattr(m.bias, "_is_hf_initialized", False):
                        nn.init.zeros_(m.bias)


def build_unified_model(
    candidate: str,
    *,
    num_experts: int = 16,
    read_topk: int = 2,
    index_dim: int = 4,
    chunk_size: int = 64,
    refresh_interval: int = 64,
    write_gate_mode: str = "softmax_top1",
    write_gate_scale: float = 1.0,
    router_bias_enabled: bool = True,
    router_bias_mode: str = "ema_legacy",
    router_bias_step: float = 0.05,
    router_bias_momentum: float = 0.9,
    router_bias_max: float = 2.0,
    router_logit_scale: float | None = None,
    b_scalar_gamma: bool = False,
    init_gamma: float | None = None,
    rerank_topk: int | None = None,
    rerank_mode: str = "mask",
    rms_norm_dynamic: bool = False,
    dyn_norm_mode: str | None = None,
    dyn_bound: float = 2.0,
    dyn_tau: float = 0.05,
    num_shared_heads: int = 0,
    shared_address: bool = True,
    per_head_address: bool = False,
    per_head_index_proj: bool = False,
    fuse_abg_proj: bool = False,
    opt_gdn_layers: bool = False,
    vjp_bv: int = 128,
    vjp_num_warps: int = 4,
    mask_unwritten_reads: bool = False,
    routed_dt_scale: float = 1.0,
    shared_dt_scale: float = 1.0,
    route_keys_init: str = "normal",
    parallel_gdn_stream: bool = False,
    episodic_dt_scale: float = 1.0,
    ep_gate_init: float = 0.5,
    dense_decay_floor: float = 0.0,
    deterministic_tape: bool = False,
    layer_schedule: str = "all",
    read_topk_map: str | None = None,
    adaptive_k_mode: str = "none",
    adaptive_k_min: int = 2,
    adaptive_k_tau: float = 0.75,
    adaptive_k_target: float | None = None,
    adaptive_k_tau_step: float = 0.01,
    expert_dt_bias_mode: str = "none",
    allow_neg_eigval: bool = False,
    shared_allow_neg_eigval: bool | None = None,
    routed_allow_neg_eigval: bool | None = None,
    gdn_layer_allow_neg_eigval: bool | None = None,
    shared_backend: str = "gdn",
    routed_backend: str = "gdn_ew",
    out_gate_mode: str = "gdn",
    shared_heads_map: str | None = None,
    decoupled_write_gate: bool = False,
    ew_gate_granularity: str = "channel",
    hybrid_swa: bool = False,
    hybrid_swa_parity: str = "odd",
    swa_window_size: int = 2048,
    swa_num_heads: int | None = None,
    swa_num_kv_heads: int | None = None,
    swa_qk_norm: bool = True,
    swa_rope_theta: float = 10000.0,
    gradient_checkpointing: bool = False,
    hidden_size: int = 1024,
    num_hidden_layers: int = 24,
    num_heads: int | None = None,
    head_dim: int | None = None,
    expand_v: float = 2.0,
    intermediate_size: int | None = None,
    norm_eps: float = 1e-6,
    max_position_embeddings: int = 4096,
) -> GatedDeltaNetForCausalLM:
    """Build the GatedDeltaNetForCausalLM backbone (default 374M 24L) for any candidate."""
    is_g128 = candidate == "g128"
    eff_head_dim = (128 if is_g128 else 64) if head_dim is None else int(head_dim)
    eff_num_heads = (4 if is_g128 else 8) if num_heads is None else int(num_heads)
    if hybrid_swa_parity not in ("odd", "even"):
        raise ValueError(f"Unsupported hybrid_swa_parity: {hybrid_swa_parity}")
    eff_gdn_neg_eig = bool(allow_neg_eigval) if gdn_layer_allow_neg_eigval is None else bool(gdn_layer_allow_neg_eigval)
    config = GatedDeltaNetConfig(
        attn_mode="chunk",
        hidden_size=int(hidden_size),
        expand_v=float(expand_v),
        use_gate=True,
        use_short_conv=True,
        allow_neg_eigval=eff_gdn_neg_eig,
        conv_size=4,
        head_dim=eff_head_dim,
        num_heads=eff_num_heads,
        num_v_heads=eff_num_heads,
        max_position_embeddings=int(max_position_embeddings),
        hidden_ratio=4,
        intermediate_size=intermediate_size,
        hidden_act="swish",
        num_hidden_layers=int(num_hidden_layers),
        norm_eps=float(norm_eps),
        use_cache=False,
        fuse_norm=True,
        fuse_swiglu=True,
        fuse_cross_entropy=True,
        fuse_linear_cross_entropy=False,
        vocab_size=32000,
        tie_word_embeddings=False,
    )
    model = GatedDeltaNetForCausalLM(config)
    # GDN2 standard 1:1 Hybrid convention: 0-based EVEN layers = Linear Memory, ODD layers = SWA (W=2048)
    swa_start = 1 if hybrid_swa_parity == "odd" else 0
    swa_layers: set[int] = set(range(swa_start, len(model.model.layers), 2)) if hybrid_swa else set()
    if swa_layers:
        from fla.layers.attn import Attention

        eff_swa_heads = int(swa_num_heads) if swa_num_heads is not None else max(1, config.hidden_size // 128)
        eff_swa_kv_heads = int(swa_num_kv_heads) if swa_num_kv_heads is not None else eff_swa_heads
        for idx in sorted(swa_layers):
            swa_attn = Attention(
                hidden_size=config.hidden_size,
                num_heads=eff_swa_heads,
                num_kv_heads=eff_swa_kv_heads,
                qk_norm=bool(swa_qk_norm),
                window_size=int(swa_window_size),
                rope_theta=float(swa_rope_theta),
                max_position_embeddings=int(config.max_position_embeddings),
                layer_idx=idx,
            )
            _init_replaced_attn_weights(swa_attn, std=config.initializer_range)
            model.model.layers[idx].attn = swa_attn

    if candidate in ("g64", "g128"):
        if gradient_checkpointing:
            model.gradient_checkpointing_enable()
        return model
    if candidate == "g64_opt":
        for idx, block in enumerate(model.model.layers):
            if idx in swa_layers:
                continue
            orig_attn = block.attn
            with torch.random.fork_rng(devices=[]):
                opt_attn = G64OptimizedLayer(
                    hidden_size=config.hidden_size,
                    expand_v=config.expand_v,
                    head_dim=config.head_dim,
                    num_heads=config.num_heads,
                    num_v_heads=config.num_v_heads,
                    mode=config.attn_mode,
                    use_gate=config.use_gate,
                    use_short_conv=config.use_short_conv,
                    allow_neg_eigval=bool(allow_neg_eigval),
                    conv_size=config.conv_size,
                    conv_bias=False,
                    layer_idx=idx,
                    norm_eps=config.norm_eps,
                    fuse_abg_proj=fuse_abg_proj,
                )
            opt_attn.copy_backbone_from_gdn(orig_attn)
            block.attn = opt_attn
        if gradient_checkpointing:
            model.gradient_checkpointing_enable()
        return model
    if candidate == "gdn2":
        from fla.layers.gdn2 import GatedDeltaNet2

        for idx, block in enumerate(model.model.layers):
            if idx in swa_layers:
                continue
            gdn2_attn = GatedDeltaNet2(
                hidden_size=config.hidden_size,
                expand_v=config.expand_v,
                head_dim=config.head_dim,
                num_heads=config.num_heads,
                num_v_heads=config.num_v_heads,
                mode=config.attn_mode,
                use_short_conv=config.use_short_conv,
                allow_neg_eigval=bool(allow_neg_eigval),
                conv_size=config.conv_size,
                conv_bias=False,
                layer_idx=idx,
                norm_eps=config.norm_eps,
            )
            _init_replaced_attn_weights(gdn2_attn, std=config.initializer_range)
            block.attn = gdn2_attn
        if gradient_checkpointing:
            model.gradient_checkpointing_enable()
        return model
    if candidate == "kda":
        from fla.layers.kda import KimiDeltaAttention

        for idx, block in enumerate(model.model.layers):
            if idx in swa_layers:
                continue
            kda_attn = KimiDeltaAttention(
                hidden_size=config.hidden_size,
                expand_v=config.expand_v,
                head_dim=config.head_dim,
                num_heads=config.num_heads,
                num_v_heads=config.num_v_heads,
                mode=config.attn_mode,
                use_short_conv=config.use_short_conv,
                allow_neg_eigval=bool(allow_neg_eigval),
                conv_size=config.conv_size,
                conv_bias=False,
                layer_idx=idx,
                norm_eps=config.norm_eps,
            )
            _init_replaced_attn_weights(kda_attn, std=config.initializer_range)
            block.attn = kda_attn
        if gradient_checkpointing:
            model.gradient_checkpointing_enable()
        return model
    if candidate == "mom":
        for idx, block in enumerate(model.model.layers):
            if idx in swa_layers:
                continue
            block.attn = MomAttentionWrapper(
                hidden_size=config.hidden_size,
                head_dim=config.head_dim,
                num_heads=config.num_heads,
                expand_v=config.expand_v,
                mode=config.attn_mode,
                use_output_gate=config.use_gate,
                use_short_conv=config.use_short_conv,
                conv_size=config.conv_size,
                conv_bias=False,
                layer_idx=idx,
                norm_eps=config.norm_eps,
                num_memories=int(num_experts),
                topk=int(read_topk),
                shared_mem=True,
            )
        if gradient_checkpointing:
            model.gradient_checkpointing_enable()
        return model

    # Parse cleanly versioned architectural variants if requested
    arch_mode = candidate
    if arch_mode.endswith("_cal"):
        arch_mode = arch_mode[: -len("_cal")]
        write_gate_mode = "softmax_calibrated"
    if arch_mode.endswith("_rms"):
        arch_mode = arch_mode[: -len("_rms")]
        rms_norm_dynamic = True
    if arch_mode.endswith("_hybrid_h2"):
        arch_mode = arch_mode[: -len("_hybrid_h2")]
        num_shared_heads = 2

    if hybrid_swa:
        # In 1:1 SWA Hybrid, schedules select among the Linear Memory layers directly (not Pure Linear absolute indices)
        linear_indices = [i for i in range(len(model.model.layers)) if i not in swa_layers]
        if layer_schedule in ("all", "every_2", "hybrid_all"):
            layer_modes = {i: arch_mode for i in linear_indices}
        elif layer_schedule in ("hybrid_late5", "preset:d_late5"):
            layer_modes = {i: arch_mode for i in linear_indices[-5:]}
        elif layer_schedule in ("hybrid_late7", "preset:d_late7"):
            layer_modes = {i: arch_mode for i in linear_indices[-7:]}
        elif layer_schedule.startswith("hybrid_late"):
            n_late = int(layer_schedule[len("hybrid_late") :])
            layer_modes = {i: arch_mode for i in linear_indices[-n_late:]} if n_late > 0 else {}
        else:
            layer_modes = _parse_layer_modes(arch_mode, layer_schedule, len(model.model.layers))
    else:
        layer_modes = _parse_layer_modes(arch_mode, layer_schedule, len(model.model.layers))
    per_layer_topk: dict[int, int] = {}
    if read_topk_map:
        for item in read_topk_map.split(","):
            item = item.strip()
            if not item:
                continue
            lhs, rhs = item.split("=", 1)
            per_layer_topk[int(lhs.strip())] = int(rhs.strip())
    per_layer_shared_heads: dict[int, int] = {}
    if shared_heads_map:
        for item in shared_heads_map.split(","):
            item = item.strip()
            if not item:
                continue
            sep = ":" if ":" in item else "="
            lhs, rhs = item.split(sep, 1)
            val = int(rhs.strip())
            if "-" in lhs:
                lo_s, hi_s = lhs.split("-", 1)
                for li in range(int(lo_s.strip()), int(hi_s.strip()) + 1):
                    per_layer_shared_heads[li] = val
            else:
                per_layer_shared_heads[int(lhs.strip())] = val

    is_ds_pluggable = candidate in ("ds_state_moe", "ds_gdn", "ds_kda", "ds_gdn2")
    if is_ds_pluggable:
        from fla.layers.ds_state_moe import DSStateMoELayer

        eff_sh_be = shared_backend
        eff_rt_be = routed_backend
        if candidate == "ds_gdn":
            eff_sh_be, eff_rt_be = "gdn", "gdn_ew"
        elif candidate == "ds_kda":
            eff_sh_be, eff_rt_be = "kda", "kda_ew"
        elif candidate == "ds_gdn2":
            eff_sh_be, eff_rt_be = "gdn2", "gdn2"
        if hybrid_swa:
            linear_indices = [i for i in range(len(model.model.layers)) if i not in swa_layers]
            if layer_schedule in ("all", "every_2", "hybrid_all"):
                layer_modes = {i: "d" for i in linear_indices}
            elif layer_schedule.startswith("hybrid_late"):
                n_late = int(layer_schedule[len("hybrid_late") :])
                layer_modes = {i: "d" for i in linear_indices[-n_late:]} if n_late > 0 else {}
            else:
                layer_modes = _parse_layer_modes("d", layer_schedule, len(model.model.layers))
        else:
            layer_modes = _parse_layer_modes("d", layer_schedule, len(model.model.layers))
        for idx, block in enumerate(model.model.layers):
            if idx in swa_layers:
                continue
            if idx not in layer_modes:
                if opt_gdn_layers and eff_sh_be == "gdn":
                    orig_attn = block.attn
                    with torch.random.fork_rng(devices=[]):
                        opt_attn = G64OptimizedLayer(
                            hidden_size=config.hidden_size,
                            expand_v=config.expand_v,
                            head_dim=config.head_dim,
                            num_heads=config.num_heads,
                            num_v_heads=config.num_v_heads,
                            mode=config.attn_mode,
                            use_gate=config.use_gate,
                            use_short_conv=config.use_short_conv,
                            allow_neg_eigval=eff_gdn_neg_eig,
                            conv_size=config.conv_size,
                            conv_bias=False,
                            layer_idx=idx,
                            norm_eps=config.norm_eps,
                            fuse_abg_proj=fuse_abg_proj,
                        )
                    opt_attn.copy_backbone_from_gdn(orig_attn)
                    block.attn = opt_attn
                continue
            ds_attn = DSStateMoELayer(
                shared_backend=eff_sh_be,
                routed_backend=eff_rt_be,
                hidden_size=config.hidden_size,
                head_dim=config.head_dim,
                num_heads=config.num_heads,
                expand_v=config.expand_v,
                num_shared_heads=per_layer_shared_heads.get(idx, num_shared_heads),
                num_experts=num_experts,
                read_topk=per_layer_topk.get(idx, read_topk),
                index_dim=index_dim,
                chunk_size=chunk_size,
                refresh_interval=refresh_interval,
                use_gate=config.use_gate,
                out_gate_mode=out_gate_mode,
                use_short_conv=config.use_short_conv,
                conv_size=config.conv_size,
                norm_eps=config.norm_eps,
                write_gate_mode=write_gate_mode,
                write_gate_scale=write_gate_scale,
                per_head_address=per_head_address,
                per_head_index_proj=per_head_index_proj,
                rms_norm_dynamic=rms_norm_dynamic,
                dyn_norm_mode=dyn_norm_mode,
                dyn_bound=dyn_bound,
                dyn_tau=dyn_tau,
                init_gamma=init_gamma,
                router_bias_enabled=router_bias_enabled,
                router_bias_mode=router_bias_mode,
                router_bias_step=router_bias_step,
                router_bias_momentum=router_bias_momentum,
                router_bias_max=router_bias_max,
                router_logit_scale=router_logit_scale,
                route_keys_init=route_keys_init,
                adaptive_k_mode=adaptive_k_mode,
                adaptive_k_min=adaptive_k_min,
                adaptive_k_tau=adaptive_k_tau,
                adaptive_k_target=adaptive_k_target,
                adaptive_k_tau_step=adaptive_k_tau_step,
                expert_dt_bias_mode=expert_dt_bias_mode,
                routed_dt_scale=routed_dt_scale,
                shared_dt_scale=shared_dt_scale,
                allow_neg_eigval=allow_neg_eigval,
                shared_allow_neg_eigval=shared_allow_neg_eigval,
                routed_allow_neg_eigval=routed_allow_neg_eigval,
                mask_unwritten_reads=mask_unwritten_reads,
                vjp_bv=vjp_bv,
                vjp_num_warps=vjp_num_warps,
                layer_idx=idx,
            )
            _init_replaced_attn_weights(ds_attn, std=config.initializer_range)
            block.attn = ds_attn
        if gradient_checkpointing:
            model.gradient_checkpointing_enable()
        return model

    for idx, block in enumerate(model.model.layers):
        if idx in swa_layers:
            continue
        if idx not in layer_modes:
            if opt_gdn_layers:
                orig_attn = block.attn
                with torch.random.fork_rng(devices=[]):
                    opt_attn = G64OptimizedLayer(
                        hidden_size=config.hidden_size,
                        expand_v=config.expand_v,
                        head_dim=config.head_dim,
                        num_heads=config.num_heads,
                        num_v_heads=config.num_v_heads,
                        mode=config.attn_mode,
                        use_gate=config.use_gate,
                        use_short_conv=config.use_short_conv,
                        allow_neg_eigval=eff_gdn_neg_eig,
                        conv_size=config.conv_size,
                        conv_bias=False,
                        layer_idx=idx,
                        norm_eps=config.norm_eps,
                        fuse_abg_proj=fuse_abg_proj,
                    )
                opt_attn.copy_backbone_from_gdn(orig_attn)
                block.attn = opt_attn
            continue
        orig_attn = block.attn
        new_attn = UnifiedStateMoELayer(
            arch_mode=layer_modes[idx],
            hidden_size=config.hidden_size,
            head_dim=config.head_dim,
            num_heads=config.num_heads,
            expand_v=config.expand_v,
            num_experts=num_experts,
            read_topk=per_layer_topk.get(idx, read_topk),
            index_dim=index_dim,
            chunk_size=chunk_size,
            refresh_interval=refresh_interval,
            use_gate=config.use_gate,
            use_short_conv=config.use_short_conv,
            conv_size=config.conv_size,
            norm_eps=config.norm_eps,
            write_gate_mode=write_gate_mode,
            write_gate_scale=write_gate_scale,
            shared_address=shared_address,
            per_head_address=per_head_address,
            per_head_index_proj=per_head_index_proj,
            rms_norm_dynamic=rms_norm_dynamic,
            dyn_norm_mode=dyn_norm_mode,
            dyn_bound=dyn_bound,
            dyn_tau=dyn_tau,
            num_shared_heads=per_layer_shared_heads.get(idx, num_shared_heads),
            router_bias_enabled=router_bias_enabled,
            router_bias_mode=router_bias_mode,
            router_bias_step=router_bias_step,
            router_bias_momentum=router_bias_momentum,
            router_bias_max=router_bias_max,
            router_logit_scale=router_logit_scale,
            b_scalar_gamma=b_scalar_gamma,
            init_gamma=init_gamma,
            rerank_topk=rerank_topk,
            rerank_mode=rerank_mode,
            fuse_abg_proj=fuse_abg_proj,
            vjp_bv=vjp_bv,
            vjp_num_warps=vjp_num_warps,
            mask_unwritten_reads=mask_unwritten_reads,
            routed_dt_scale=routed_dt_scale,
            shared_dt_scale=shared_dt_scale,
            route_keys_init=route_keys_init,
            parallel_gdn_stream=parallel_gdn_stream,
            episodic_dt_scale=episodic_dt_scale,
            ep_gate_init=ep_gate_init,
            dense_decay_floor=dense_decay_floor,
            deterministic_tape=deterministic_tape,
            adaptive_k_mode=adaptive_k_mode,
            adaptive_k_min=adaptive_k_min,
            adaptive_k_tau=adaptive_k_tau,
            adaptive_k_target=adaptive_k_target,
            adaptive_k_tau_step=adaptive_k_tau_step,
            expert_dt_bias_mode=expert_dt_bias_mode,
            allow_neg_eigval=allow_neg_eigval,
            shared_allow_neg_eigval=shared_allow_neg_eigval,
            routed_allow_neg_eigval=routed_allow_neg_eigval,
            decoupled_write_gate=decoupled_write_gate,
            ew_gate_granularity=ew_gate_granularity,
            layer_idx=idx,
        )
        new_attn.copy_backbone_from_gdn(orig_attn)
        block.attn = new_attn
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    return model


def _is_state_moe_layer(m: nn.Module) -> bool:
    if isinstance(m, UnifiedStateMoELayer):
        return True
    return type(m).__name__ == "DSStateMoELayer" and getattr(m, "num_routed_heads", 0) > 0


@torch.no_grad()
def step_router_bias(model: nn.Module, distributed: bool = False) -> None:
    """Vectorized zero-sync optimizer-boundary router bias update with ONE packed all_reduce."""
    raw_model = model.module if hasattr(model, "module") else model
    layers = [
        m for m in raw_model.modules()
        if _is_state_moe_layer(m) and m.router_bias_enabled
    ]
    if not layers:
        return
    pending_list = [m.router_bias_pending_counts for m in layers]
    bias_list = [m.router_bias for m in layers]
    packed = torch.stack(pending_list, dim=0)  # [L, E] FP32
    if distributed and dist.is_available() and dist.is_initialized():
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)

    totals = packed.sum(dim=-1, keepdim=True)  # [L, 1]
    active = totals > 0.0
    targets = packed.mean(dim=-1, keepdim=True).clamp_min(1.0)  # [L, 1]
    biases = torch.stack(bias_list, dim=0)  # [L, E] FP32
    mode0 = layers[0].router_bias_mode
    step0 = layers[0].router_bias_step
    mom0 = layers[0].router_bias_momentum
    max0 = layers[0].router_bias_max
    uniform_cfg = all(
        m.router_bias_mode == mode0
        and m.router_bias_step == step0
        and m.router_bias_momentum == mom0
        and m.router_bias_max == max0
        for m in layers
    )
    if uniform_cfg:
        if mode0 == "ema_legacy":
            correction = (targets - packed) / targets
            cand = (biases * mom0 + step0 * correction).clamp(-max0, max0)
        elif mode0 == "integral":
            correction = ((targets - packed) / targets).clamp(-1.0, 1.0)
            cand = biases + step0 * correction
            cand = (cand - cand.mean(dim=-1, keepdim=True)).clamp(-max0, max0)
        elif mode0 == "deadzone":
            ratio = packed / targets
            under = ((0.4 - ratio).clamp_min(0.0) / 0.4).clamp_max(1.0)
            over = ((ratio - 2.5).clamp_min(0.0) / 2.5).clamp_max(1.0)
            in_zone = (ratio >= 0.4) & (ratio <= 2.5)
            cand = torch.where(in_zone, biases * 0.99, biases + step0 * (under - over))
            cand = (cand - cand.mean(dim=-1, keepdim=True)).clamp(-max0, max0)
        else:  # sign_integral
            correction = torch.sign(targets - packed)
            cand = biases + step0 * correction
            cand = (cand - cand.mean(dim=-1, keepdim=True)).clamp(-max0, max0)
        updated = torch.where(active, cand, biases)
        torch._foreach_copy_(bias_list, list(updated.unbind(0)))
    else:
        for idx, layer in enumerate(layers):
            c = packed[idx]
            t = targets[idx]
            b = layer.router_bias
            if layer.router_bias_mode == "ema_legacy":
                cand = (b * layer.router_bias_momentum + layer.router_bias_step * ((t - c) / t)).clamp(
                    -layer.router_bias_max, layer.router_bias_max
                )
            elif layer.router_bias_mode == "integral":
                cand = b + layer.router_bias_step * ((t - c) / t).clamp(-1.0, 1.0)
                cand = (cand - cand.mean()).clamp(-layer.router_bias_max, layer.router_bias_max)
            elif layer.router_bias_mode == "deadzone":
                ratio = c / t
                under = ((0.4 - ratio).clamp_min(0.0) / 0.4).clamp_max(1.0)
                over = ((ratio - 2.5).clamp_min(0.0) / 2.5).clamp_max(1.0)
                in_zone = (ratio >= 0.4) & (ratio <= 2.5)
                cand = torch.where(in_zone, b * 0.99, b + layer.router_bias_step * (under - over))
                cand = (cand - cand.mean()).clamp(-layer.router_bias_max, layer.router_bias_max)
            else:
                cand = b + layer.router_bias_step * torch.sign(t - c)
                cand = (cand - cand.mean()).clamp(-layer.router_bias_max, layer.router_bias_max)
            b.copy_(torch.where(active[idx], cand, b))
    torch._foreach_zero_(pending_list)

    # Dual controller for Adaptive-K target average active edges (optimizer-step boundary only)
    ak_layers = [
        m for m in raw_model.modules()
        if _is_state_moe_layer(m)
        and m.adaptive_k_mode != "none"
        and m.adaptive_k_target is not None
        and m.adaptive_k_pending_edges is not None
    ]
    if ak_layers:
        ak_pending = [m.adaptive_k_pending_edges for m in ak_layers]
        ak_packed = torch.stack(ak_pending, dim=0)  # [L_ak, 2] -> [sum_edges, sum_tokens]
        if distributed and dist.is_available() and dist.is_initialized():
            dist.all_reduce(ak_packed, op=dist.ReduceOp.SUM)
        ak_cpu = ak_packed.cpu().tolist()
        for m, (edge_sum, tok_sum) in zip(ak_layers, ak_cpu):
            if tok_sum > 0.0:
                obs_k = edge_sum / tok_sum
                if m.adaptive_k_mode in ("sparsemax", "entmax15"):
                    # For sparsemax / entmax15, adaptive_k_tau is inverse temperature alpha: higher alpha -> sharper -> lower obs_k.
                    # Multiplicative update handles arbitrary per-layer logit scale (init vs trained).
                    err = obs_k - float(m.adaptive_k_target)
                    delta_log = max(-0.25, min(0.25, float(m.adaptive_k_tau_step) * err))
                    new_tau = min(32.0, max(0.25, m._adaptive_k_tau_val * math.exp(delta_log)))
                else:
                    # For nucleus, higher tau -> more experts kept -> higher obs_k
                    err = float(m.adaptive_k_target) - obs_k
                    new_tau = min(0.995, max(0.05, m._adaptive_k_tau_val + m.adaptive_k_tau_step * err))
                m._adaptive_k_tau_val = new_tau
                m.adaptive_k_tau_buf.fill_(new_tau)
        torch._foreach_zero_(ak_pending)


def compute_centroid_sep_loss(model: nn.Module, *, margin: float = 0.0) -> torch.Tensor:
    """One-sided repulsive Gram hinge on route_keys centroids (zero penalty on orthogonal/simplex geometry)."""
    raw_model = model.module if hasattr(model, "module") else model
    losses: list[torch.Tensor] = []
    for m in raw_model.modules():
        if _is_state_moe_layer(m) and hasattr(m, "route_keys"):
            c = F.normalize(m.route_keys.float(), dim=-1)
            gram = torch.matmul(c, c.transpose(-1, -2))
            e_cnt = gram.shape[-1]
            if e_cnt <= 1:
                continue
            eye = torch.eye(e_cnt, device=gram.device, dtype=torch.bool)
            off_vals = F.relu(gram - float(margin)).masked_fill(eye, 0.0)
            denom = float(e_cnt * (e_cnt - 1)) * (float(gram.shape[0]) if gram.ndim == 3 else 1.0)
            losses.append(off_vals.square().sum() / denom)
    if not losses:
        try:
            dev = next(raw_model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
        return torch.zeros((), device=dev, dtype=torch.float32)
    return torch.stack(losses).mean()


@torch.no_grad()
def collect_route_diagnostics(model: nn.Module, batch_input_ids: list[torch.Tensor]) -> dict[str, Any]:
    """Compute full per-layer and cross-layer State MoE route-health diagnostics on held-out sequences."""
    raw_model = model.module if hasattr(model, "module") else model
    layers = [m for m in raw_model.modules() if _is_state_moe_layer(m)]
    if not layers:
        return {"enabled": False}

    was_training = raw_model.training
    raw_model.eval()
    num_layers = len(layers)
    E = layers[0].num_experts
    write_counts = [torch.zeros(E, dtype=torch.float64) for _ in range(num_layers)]
    read_counts = [torch.zeros(E, dtype=torch.float64) for _ in range(num_layers)]
    seq_e_effs: list[list[float]] = [[] for _ in range(num_layers)]
    rw_overlap_sum = [0.0] * num_layers
    sentinel_sum = [0.0] * num_layers
    beta_eff_samples: list[list[float]] = [[] for _ in range(num_layers)]
    beta_gt1_samples: list[list[float]] = [[] for _ in range(num_layers)]
    beta_pre_samples: list[list[float]] = [[] for _ in range(num_layers)]
    decay_samples: list[list[float]] = [[] for _ in range(num_layers)]
    dyn_ratio_sum = [0.0] * num_layers
    gamma0_flip_sum = [0.0] * num_layers
    active_k_sum = [0.0] * num_layers
    rw_eff_k_ent_sum = [0.0] * num_layers
    rw_eff_k_simp_sum = [0.0] * num_layers
    rw_max_sum = [0.0] * num_layers
    n_batches = 0

    for m in layers:
        m._capture_diagnostics = True
        m.last_diagnostics = None

    for inp in batch_input_ids:
        if inp.is_cuda:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = raw_model(input_ids=inp, use_cache=False)
        else:
            _ = raw_model(input_ids=inp, use_cache=False)
        n_batches += 1
        for li, m in enumerate(layers):
            d = m.last_diagnostics
            if d is None:
                continue
            w = d["write_idx"]  # [B, T]
            r = d["read_idx"]   # [B, T, Kr]
            B, T = w.shape
            r_valid = r >= 0
            wc = torch.bincount(w.reshape(-1), minlength=E).double().cpu()
            r_flat_valid = r[r_valid]
            rc = torch.bincount(r_flat_valid, minlength=E).double().cpu()
            write_counts[li] += wc
            read_counts[li] += rc
            active_k_sum[li] += float(r_valid.float().sum(dim=-1).mean().item())
            for b in range(B):
                p_seq = torch.bincount(w[b], minlength=E).double()
                p_seq = p_seq / p_seq.sum().clamp_min(1.0)
                nz = p_seq[p_seq > 0]
                ent = float(-(nz * nz.log()).sum().item())
                seq_e_effs[li].append(math.exp(ent))
            overlap = (r_valid & (r == w.unsqueeze(-1))).any(dim=-1).float().mean().item()
            rw_overlap_sum[li] += overlap
            # No-history sentinel ratio: read expert e has not been written yet at <= t
            # Fast exact cumulative first-write check via cumsum
            oh = F.one_hot(w.long(), num_classes=E).cumsum(dim=1)  # [B, T, E]
            r_safe = r.clamp_min(0).long()
            r_seen = oh.gather(-1, r_safe) > 0
            unseen_valid = (~r_seen) & r_valid
            sentinel_sum[li] += float(unseen_valid.float().sum().item() / max(float(r_valid.float().sum().item()), 1.0))
            beta_f = d["beta_eff"].float()
            beta_eff_samples[li].append(float(beta_f.mean().item()))
            beta_gt1_samples[li].append(float((beta_f > 1.0).float().mean().item()))
            beta_pre_samples[li].append(float(d["beta_pre"].float().mean().item()))
            decay_samples[li].append(float(d["log_decay"].float().exp().mean().item()))
            if "read_weight" in d and d["read_weight"] is not None:
                rw_f = d["read_weight"].float().clamp_min(0.0)
                rw_eff_k_ent_sum[li] += float((-(rw_f * rw_f.clamp_min(1e-12).log()).sum(dim=-1)).exp().mean().item())
                rw_eff_k_simp_sum[li] += float((1.0 / rw_f.square().sum(dim=-1).clamp_min(1e-12)).mean().item())
                rw_max_sum[li] += float(rw_f.max(dim=-1).values.mean().item())
            if "static_scores" in d and "dynamic_scores" in d:
                s_std = float(d["static_scores"].float().std().item())
                d_std = float(d["dynamic_scores"].float().std().item())
                dyn_ratio_sum[li] += d_std / max(s_std, 1e-8)
                k_r = r.shape[-1]
                top_static = torch.topk(d["static_scores"], k_r, dim=-1).indices
                top_full = r.long()
                # Active-set membership against top-Kr static experts
                in_static = (top_full.unsqueeze(-1) == top_static.unsqueeze(-2)).any(dim=-1)
                same = (in_static | (~r_valid)).all(dim=-1)
                gamma0_flip_sum[li] += float((~same).float().mean().item())

    for m in layers:
        m._capture_diagnostics = False
        m.last_diagnostics = None
    if was_training:
        raw_model.train()

    per_layer = []
    e_eff_entropies = []
    p_max_list = []
    seq_med_list = []
    seq_p10_list = []
    for li in range(num_layers):
        p = write_counts[li] / write_counts[li].sum().clamp_min(1.0)
        nz = p[p > 0]
        e_eff_ent = math.exp(float(-(nz * nz.log()).sum().item()))
        e_eff_simp = float(1.0 / (p.square().sum().clamp_min(1e-12).item()))
        p_max = float(p.max().item())
        pr = read_counts[li] / read_counts[li].sum().clamp_min(1.0)
        nzr = pr[pr > 0]
        read_e_eff = math.exp(float(-(nzr * nzr.log()).sum().item()))
        s_sorted = sorted(seq_e_effs[li])
        seq_med = s_sorted[len(s_sorted) // 2] if s_sorted else 0.0
        seq_p10 = s_sorted[max(0, int(0.1 * (len(s_sorted) - 1)))] if s_sorted else 0.0
        e_eff_entropies.append(e_eff_ent)
        p_max_list.append(p_max)
        seq_med_list.append(seq_med)
        seq_p10_list.append(seq_p10)
        layer_rec: dict[str, Any] = {
            "layer": layers[li].layer_idx,
            "write_e_eff_entropy": round(e_eff_ent, 3),
            "write_e_eff_simpson": round(e_eff_simp, 3),
            "write_p_max": round(p_max, 4),
            "read_e_eff_entropy": round(read_e_eff, 3),
            "seq_e_eff_median": round(seq_med, 3),
            "seq_e_eff_p10": round(seq_p10, 3),
            "rw_overlap": round(rw_overlap_sum[li] / max(n_batches, 1), 4),
            "sentinel_ratio": round(sentinel_sum[li] / max(n_batches, 1), 4),
            "beta_pre_mean": round(sum(beta_pre_samples[li]) / max(len(beta_pre_samples[li]), 1), 4),
            "beta_eff_mean": round(sum(beta_eff_samples[li]) / max(len(beta_eff_samples[li]), 1), 4),
            "beta_erase_gt1_frac": round(sum(beta_gt1_samples[li]) / max(len(beta_gt1_samples[li]), 1), 4),
            "decay_exp_mean": round(sum(decay_samples[li]) / max(len(decay_samples[li]), 1), 4),
            "dyn_to_static_std": round(dyn_ratio_sum[li] / max(n_batches, 1), 4),
            "gamma0_topk_flip_rate": round(gamma0_flip_sum[li] / max(n_batches, 1), 4),
            "avg_active_k": round(active_k_sum[li] / max(n_batches, 1), 3),
            "read_weight_eff_k_ent": round(rw_eff_k_ent_sum[li] / max(n_batches, 1), 3),
            "read_weight_eff_k_simp": round(rw_eff_k_simp_sum[li] / max(n_batches, 1), 3),
            "read_weight_max_mean": round(rw_max_sum[li] / max(n_batches, 1), 4),
        }
        if layers[li].adaptive_k_mode != "none":
            layer_rec["adaptive_k_tau"] = round(float(layers[li]._adaptive_k_tau_val), 4)
        if hasattr(layers[li], "route_keys"):
            cn = F.normalize(layers[li].route_keys.detach().float(), dim=-1)
            gram = torch.matmul(cn, cn.transpose(-1, -2))
            e_n = gram.shape[-1]
            off_mask = ~torch.eye(e_n, device=gram.device, dtype=torch.bool)
            off_vals = gram[..., off_mask]
            layer_rec["centroid_cos_off_mean"] = round(float(off_vals.mean().item()), 4)
            layer_rec["centroid_cos_off_max"] = round(float(off_vals.max().item()), 4)
        per_layer.append(layer_rec)

    e_sorted = sorted(e_eff_entropies)
    return {
        "enabled": True,
        "num_layers": num_layers,
        "num_experts": E,
        "write_e_eff_min": round(min(e_eff_entropies), 3),
        "write_e_eff_median": round(e_sorted[num_layers // 2], 3),
        "write_e_eff_max": round(max(e_eff_entropies), 3),
        "write_p_max_max": round(max(p_max_list), 4),
        "seq_e_eff_median_across_layers": round(sorted(seq_med_list)[num_layers // 2], 3),
        "seq_e_eff_p10_min": round(min(seq_p10_list), 3),
        "rw_overlap_mean": round(sum(x["rw_overlap"] for x in per_layer) / num_layers, 4),
        "sentinel_ratio_mean": round(sum(x["sentinel_ratio"] for x in per_layer) / num_layers, 4),
        "beta_eff_mean": round(sum(x["beta_eff_mean"] for x in per_layer) / num_layers, 4),
        "beta_erase_gt1_frac_mean": round(sum(x["beta_erase_gt1_frac"] for x in per_layer) / num_layers, 4),
        "decay_exp_mean": round(sum(x["decay_exp_mean"] for x in per_layer) / num_layers, 4),
        "dyn_to_static_std_mean": round(sum(x["dyn_to_static_std"] for x in per_layer) / num_layers, 4),
        "gamma0_topk_flip_rate_mean": round(sum(x["gamma0_topk_flip_rate"] for x in per_layer) / num_layers, 4),
        "avg_active_k_mean": round(sum(x["avg_active_k"] for x in per_layer) / num_layers, 3),
        "read_weight_eff_k_ent_mean": round(sum(x["read_weight_eff_k_ent"] for x in per_layer) / num_layers, 3),
        "read_weight_eff_k_simp_mean": round(sum(x["read_weight_eff_k_simp"] for x in per_layer) / num_layers, 3),
        "read_weight_max_mean": round(sum(x["read_weight_max_mean"] for x in per_layer) / num_layers, 4),
        "collapsed_layers_lt2": sum(1 for x in e_eff_entropies if x < 2.0),
        "dominant_layers_pmax_ge90": sum(1 for x in p_max_list if x >= 0.90),
        "per_layer": per_layer,
    }


__all__ = [
    "G64OptimizedLayer",
    "MomAttentionWrapper",
    "UnifiedStateMoELayer",
    "build_unified_model",
    "step_router_bias",
    "compute_centroid_sep_loss",
    "collect_route_diagnostics",
]
