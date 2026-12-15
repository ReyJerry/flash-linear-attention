# Copyright (c) 2026, State MoE Round 3 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unified Pluggable Dual-System State MoE Layer (DSStateMoELayer).

Supports all 3 Round 3 mechanism families and every controlled 2x2 backend
decomposition through a single pluggable module while dispatching to specialized
high-performance Triton kernels:

  - ``shared_backend in ("gdn", "kda", "gdn2")``
  - ``routed_backend in ("gdn_ew", "kda_ew", "gdn2")``
  - Arbitrary head split ``num_shared_heads in 0..num_heads`` (including ``0+H``
    pure routed and ``H+0`` pure dense control with identical projections)
  - Decoupled ``shared_allow_neg_eigval`` and ``routed_allow_neg_eigval``
  - Full strict single-mechanism causal intervention hooks (``gamma_zero``,
    ``exact_to_boundary``, ``dyn_score_shuffle``, ``state_content_shuffle``,
    ``oracle_read_expert``, ``zero_shared``, ``zero_routed``)
  - Full O(1) in-place Triton recurrent decode for all 3 families.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from fla.layers.state_moe_unified import (
    _apply_read_normalization_exact,
    _compute_write_gate,
    _derange_expert_indices,
    _init_simplex_centroids,
)
from fla.layers.utils import get_layer_cache, update_layer_cache
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.modules.causal_conv1d import causal_conv1d
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gdn2 import chunk_gdn2
from fla.ops.kda import chunk_kda
from fla.ops.state_moe.exact_gk_tc import fast_exact_gk_state_moe
from fla.ops.state_moe.exact_tc import fast_exact_projected_state_routing
from fla.ops.state_moe.fused_router_gate import (
    fused_dyn_score_top2_fwd,
    fused_qk_l2norm_and_mean,
)
from fla.ops.state_moe.recurrent_decode import (
    StateMoERecurrentState,
    compute_causal_written_mask,
    gdn_single_step,
)
from fla.ops.state_moe.recurrent_decode_gk_tc import (
    triton_ds_decode_write_route,
    triton_ds_routed_write_fused_inplace,
    triton_ds_shared_step_fused_inplace,
    triton_gdn2_single_step_inplace,
    triton_kda_single_step_inplace,
    triton_state_moe_gk_inplace_write_update,
)
from fla.ops.state_moe.recurrent_decode_tc import (
    triton_gdn_single_step_inplace,
    triton_state_moe_decode_static_and_index,
    triton_state_moe_inplace_write_update,
    triton_state_moe_sparse_read,
)
from fla.ops.state_moe.sparse_readout_tc import fast_accum_expert_counts
from fla.ops.state_moe.write_only_gk import (
    fused_routed_gk_decay_prep,
    fused_sigmoid_mul_gate,
)


def _init_inv_dt(numel: int) -> torch.Tensor:
    dt = torch.exp(
        torch.rand(numel, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
    ).clamp(min=1e-4)
    return dt + torch.log(-torch.expm1(-dt))


class DSStateMoELayer(nn.Module):
    """Pluggable Dual-System State MoE layer supporting GDN, KDA, and GDN2 backends."""

    def __init__(
        self,
        *,
        shared_backend: str = "gdn",
        routed_backend: str = "gdn_ew",
        hidden_size: int = 1024,
        head_dim: int = 64,
        num_heads: int = 8,
        expand_v: float = 2.0,
        num_shared_heads: int = 4,
        num_experts: int = 16,
        read_topk: int = 6,
        index_dim: int = 4,
        chunk_size: int = 64,
        refresh_interval: int = 64,
        use_gate: bool = True,
        out_gate_mode: str = "gdn",
        use_short_conv: bool = True,
        conv_size: int = 4,
        norm_eps: float = 1e-5,
        write_gate_mode: str = "softmax_calibrated",
        write_gate_scale: float = 1.0,
        per_head_address: bool = False,
        per_head_index_proj: bool = False,
        rms_norm_dynamic: bool = True,
        dyn_norm_mode: str | None = "rms",
        dyn_bound: float = 2.0,
        dyn_tau: float = 0.05,
        init_gamma: float | None = 1.0,
        router_bias_enabled: bool = True,
        router_bias_mode: str = "deadzone",
        router_bias_step: float = 0.002,
        router_bias_momentum: float = 0.99,
        router_bias_max: float = 2.0,
        router_logit_scale: float | None = None,
        route_keys_init: str = "simplex",
        adaptive_k_mode: str = "entmax15",
        adaptive_k_min: int = 2,
        adaptive_k_tau: float = 0.75,
        adaptive_k_target: float | None = None,
        adaptive_k_tau_step: float = 0.02,
        expert_dt_bias_mode: str = "zeros",
        routed_dt_scale: float = 1.0,
        shared_dt_scale: float = 1.0,
        allow_neg_eigval: bool = True,
        shared_allow_neg_eigval: bool | None = None,
        routed_allow_neg_eigval: bool | None = None,
        mask_unwritten_reads: bool = False,
        vjp_bv: int = 64,
        vjp_num_warps: int = 4,
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        if shared_backend not in ("gdn", "kda", "gdn2"):
            raise ValueError(f"Unsupported shared_backend: {shared_backend}")
        if routed_backend not in ("gdn_ew", "kda_ew", "gdn2"):
            raise ValueError(f"Unsupported routed_backend: {routed_backend}")
        if out_gate_mode not in ("gdn", "lowrank_sigmoid"):
            raise ValueError(f"Unsupported out_gate_mode: {out_gate_mode}")
        if not (0 <= num_shared_heads <= num_heads):
            raise ValueError(f"num_shared_heads must be in [0, {num_heads}], got {num_shared_heads}")

        self.arch_mode = "d"
        self.shared_backend = str(shared_backend)
        self.routed_backend = str(routed_backend)
        self.hidden_size = int(hidden_size)
        self.head_dim = int(head_dim)
        self.num_heads = int(num_heads)
        self.expand_v = float(expand_v)
        self.head_k_dim = int(head_dim)
        self.head_v_dim = int(round(head_dim * expand_v))
        self.key_dim = self.num_heads * self.head_k_dim
        self.value_dim = self.num_heads * self.head_v_dim
        self.num_shared_heads = int(num_shared_heads)
        self.num_routed_heads = self.num_heads - self.num_shared_heads
        self.num_experts = int(num_experts)
        self.read_topk = int(min(read_topk, num_experts))
        self.index_dim = int(min(index_dim, self.head_v_dim))
        self.chunk_size = int(chunk_size)
        self.refresh_interval = int(refresh_interval)
        self.use_gate = bool(use_gate)
        self.out_gate_mode = str(out_gate_mode)
        self.use_short_conv = bool(use_short_conv)
        self.conv_size = int(conv_size)
        self.write_gate_mode = str(write_gate_mode)
        self.write_gate_scale = float(write_gate_scale)
        self.per_head_address = bool(per_head_address)
        self.per_head_index_proj = bool(per_head_index_proj)
        self.rms_norm_dynamic = bool(rms_norm_dynamic)
        self.dyn_norm_mode = dyn_norm_mode if dyn_norm_mode is not None else ("rms" if rms_norm_dynamic else "none")
        self.dyn_bound = float(dyn_bound)
        self.dyn_tau = float(dyn_tau)
        self.router_bias_enabled = bool(router_bias_enabled and self.num_routed_heads > 0)
        self.router_bias_mode = str(router_bias_mode)
        self.router_bias_step = float(router_bias_step)
        self.router_bias_momentum = float(router_bias_momentum)
        self.router_bias_max = float(router_bias_max)
        self.router_logit_scale = None if router_logit_scale is None else float(router_logit_scale)
        self.route_keys_init = str(route_keys_init)
        self.adaptive_k_mode = str(adaptive_k_mode)
        self.adaptive_k_min = int(max(1, min(adaptive_k_min, self.read_topk)))
        self._adaptive_k_tau_val = float(adaptive_k_tau)
        self.adaptive_k_target = None if adaptive_k_target is None else float(adaptive_k_target)
        self.adaptive_k_tau_step = float(adaptive_k_tau_step)
        self.expert_dt_bias_mode = str(expert_dt_bias_mode)
        self.routed_dt_scale = float(routed_dt_scale)
        self.shared_dt_scale = float(shared_dt_scale)
        self.allow_neg_eigval = bool(allow_neg_eigval)
        self.shared_allow_neg_eigval = (
            bool(allow_neg_eigval) if shared_allow_neg_eigval is None else bool(shared_allow_neg_eigval)
        )
        self.routed_allow_neg_eigval = (
            bool(allow_neg_eigval) if routed_allow_neg_eigval is None else bool(routed_allow_neg_eigval)
        )
        self.mask_unwritten_reads = bool(mask_unwritten_reads)
        self.vjp_bv = int(vjp_bv)
        self.vjp_num_warps = int(vjp_num_warps)
        self.layer_idx = int(layer_idx)

        # Diagnostics & eval-only strict single-mechanism causal intervention hooks
        self._capture_diagnostics = False
        self.last_diagnostics: dict[str, Any] | None = None
        self._exact_to_boundary_interval: int | None = None
        self._override_mask_unwritten_reads: bool | None = None
        self._override_zero_shared: bool = False
        self._override_zero_routed: bool = False
        self._dynamic_intervention: str | None = None
        self._oracle_read_expert: torch.Tensor | None = None
        self._intervention_seed: int = 1337

        # 1. Shared Q / K / V projections and short convolutions
        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        if self.use_short_conv:
            self.q_conv1d = ShortConvolution(self.key_dim, conv_size, bias=False, activation="silu")
            self.k_conv1d = ShortConvolution(self.key_dim, conv_size, bias=False, activation="silu")
            self.v_conv1d = ShortConvolution(self.value_dim, conv_size, bias=False, activation="silu")

        # 2. Decay projections (unified single bottleneck when both branches share decay granularity)
        self._shared_vec_decay = self.shared_backend in ("kda", "gdn2")
        self._routed_vec_decay = self.routed_backend in ("kda_ew", "gdn2")
        hs = self.num_shared_heads
        hr = self.num_routed_heads
        self._unified_decay_scalar = (hs == 0 or not self._shared_vec_decay) and (hr == 0 or not self._routed_vec_decay)
        self._unified_decay_vec = (hs == 0 or self._shared_vec_decay) and (hr == 0 or self._routed_vec_decay)

        self.A_log = nn.Parameter(torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1.0, 16.0)))
        self.A_log._no_weight_decay = True

        if self._unified_decay_scalar:
            self.a_proj = nn.Linear(hidden_size, self.num_heads, bias=False)
            self.f_proj = None
            self.dt_bias = nn.Parameter(_init_inv_dt(self.num_heads))
            self.dt_bias._no_weight_decay = True
            self.a_shared_proj = None
            self.f_shared_proj = None
            self.a_routed_proj = None
            self.f_routed_proj = None
            self.register_parameter("dt_bias_shared", None)
            self.register_parameter("dt_bias_routed", None)
        elif self._unified_decay_vec:
            self.a_proj = None
            self.f_proj = nn.Sequential(
                nn.Linear(hidden_size, self.head_v_dim, bias=False),
                nn.Linear(self.head_v_dim, self.key_dim, bias=False),
            )
            self.dt_bias = nn.Parameter(_init_inv_dt(self.key_dim))
            self.dt_bias._no_weight_decay = True
            self.a_shared_proj = None
            self.f_shared_proj = None
            self.a_routed_proj = None
            self.f_routed_proj = None
            self.register_parameter("dt_bias_shared", None)
            self.register_parameter("dt_bias_routed", None)
        else:
            self.a_proj = None
            self.f_proj = None
            self.register_parameter("dt_bias", None)
            if self._shared_vec_decay:
                self.f_shared_proj = nn.Sequential(
                    nn.Linear(hidden_size, self.head_v_dim, bias=False),
                    nn.Linear(self.head_v_dim, hs * self.head_k_dim, bias=False),
                )
                self.a_shared_proj = None
                self.dt_bias_shared = nn.Parameter(_init_inv_dt(hs * self.head_k_dim))
            else:
                self.a_shared_proj = nn.Linear(hidden_size, hs, bias=False)
                self.f_shared_proj = None
                self.dt_bias_shared = nn.Parameter(_init_inv_dt(hs))
            self.dt_bias_shared._no_weight_decay = True
            if self._routed_vec_decay:
                self.f_routed_proj = nn.Sequential(
                    nn.Linear(hidden_size, self.head_v_dim, bias=False),
                    nn.Linear(self.head_v_dim, hr * self.head_k_dim, bias=False),
                )
                self.a_routed_proj = None
                self.dt_bias_routed = nn.Parameter(_init_inv_dt(hr * self.head_k_dim))
            else:
                self.a_routed_proj = nn.Linear(hidden_size, hr, bias=False)
                self.f_routed_proj = None
                self.dt_bias_routed = nn.Parameter(_init_inv_dt(hr))
            self.dt_bias_routed._no_weight_decay = True

        # 3. Erase & Write gate projections (unified when both branches share granularity)
        self._shared_vec_erase = self.shared_backend == "gdn2"
        self._routed_vec_erase = self.routed_backend == "gdn2"
        self._unified_b_scalar = (hs == 0 or not self._shared_vec_erase) and (hr == 0 or not self._routed_vec_erase)
        self._unified_b_vec = (hs == 0 or self._shared_vec_erase) and (hr == 0 or self._routed_vec_erase)

        if self._unified_b_scalar:
            self.b_proj = nn.Linear(hidden_size, self.num_heads, bias=False)
            self.b_shared_proj = None
            self.b_routed_proj = None
        elif self._unified_b_vec:
            self.b_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
            self.b_shared_proj = None
            self.b_routed_proj = None
        else:
            self.b_proj = None
            self.b_shared_proj = nn.Linear(hidden_size, hs * self.head_k_dim if self._shared_vec_erase else hs, bias=False)
            self.b_routed_proj = nn.Linear(hidden_size, hr * self.head_k_dim if self._routed_vec_erase else hr, bias=False)

        # Value write gate w_proj
        self._shared_has_w = self.shared_backend == "gdn2" and hs > 0
        self._routed_vec_w = self.routed_backend == "gdn2" and hr > 0
        if self._shared_has_w and self._routed_vec_w:
            self.w_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
            self.w_shared_proj = None
            self.w_routed_proj = None
        else:
            self.w_proj = None
            self.w_shared_proj = nn.Linear(hidden_size, hs * self.head_v_dim, bias=False) if self._shared_has_w else None
            if hr > 0:
                if self._routed_vec_w:
                    self.w_routed_proj = nn.Linear(hidden_size, hr * self.head_v_dim, bias=False)
                else:
                    self.w_routed_proj = nn.Linear(hidden_size, hr, bias=True)
                    nn.init.zeros_(self.w_routed_proj.bias)
            else:
                self.w_routed_proj = None

        # 4. Output norm & projection
        if self.use_gate:
            if self.out_gate_mode == "lowrank_sigmoid":
                self.g_proj = nn.Sequential(
                    nn.Linear(hidden_size, self.head_v_dim, bias=False),
                    nn.Linear(self.head_v_dim, self.value_dim, bias=True),
                )
                self.o_norm = FusedRMSNormGated(self.head_v_dim, eps=norm_eps, activation="sigmoid")
            else:
                self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
                self.o_norm = FusedRMSNormGated(self.head_v_dim, eps=norm_eps, activation="swish")
        else:
            self.g_proj = None
            self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps, dtype=torch.float32)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

        # 5. State MoE routing parameters (when num_routed_heads > 0)
        if hr > 0:
            if self.expert_dt_bias_mode != "none":
                edt = torch.zeros((hr, self.num_experts), dtype=torch.float32)
                if self.expert_dt_bias_mode == "multiscale":
                    edt.copy_(torch.linspace(1.5, -2.5, self.num_experts).unsqueeze(0).expand(hr, -1))
                elif self.expert_dt_bias_mode == "archival":
                    edt.copy_(torch.linspace(0.5, -3.5, self.num_experts).unsqueeze(0).expand(hr, -1))
                self.expert_dt_bias = nn.Parameter(edt)
                self.expert_dt_bias._no_weight_decay = True
            else:
                self.register_parameter("expert_dt_bias", None)

            rk_shape = (hr, self.num_experts, self.head_dim) if self.per_head_address else (self.num_experts, self.head_dim)
            self.route_keys = nn.Parameter(torch.empty(*rk_shape))
            if self.route_keys_init == "simplex":
                _init_simplex_centroids(self.route_keys)
            else:
                nn.init.normal_(self.route_keys, mean=0.0, std=self.head_dim**-0.5)

            ip_shape = (hr, self.head_dim, self.index_dim) if self.per_head_index_proj else (self.head_dim, self.index_dim)
            self.index_proj = nn.Parameter(torch.empty(*ip_shape))
            if self.route_keys_init == "simplex":
                if self.index_proj.ndim == 3:
                    for h in range(hr):
                        nn.init.orthogonal_(self.index_proj[h])
                else:
                    nn.init.orthogonal_(self.index_proj)
            else:
                nn.init.normal_(self.index_proj, mean=0.0, std=self.head_dim**-0.5)

            gamma_0 = float(init_gamma) if init_gamma is not None else 1.0
            self.gamma = nn.Parameter(torch.full((hr,), gamma_0))
        else:
            self.register_parameter("expert_dt_bias", None)
            self.register_parameter("gamma", None)

        self.register_buffer("router_bias", torch.zeros(self.num_experts, dtype=torch.float32), persistent=True)
        self.register_buffer("router_bias_pending_counts", torch.zeros(self.num_experts, dtype=torch.float32), persistent=False)
        if hr > 0 and self.adaptive_k_mode != "none":
            self.register_buffer("adaptive_k_tau_buf", torch.tensor([self._adaptive_k_tau_val], dtype=torch.float32), persistent=True)
            self.register_buffer("adaptive_k_pending_edges", torch.zeros(2, dtype=torch.float32), persistent=False)
        else:
            self.adaptive_k_tau_buf = None
            self.adaptive_k_pending_edges = None

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        if self.adaptive_k_tau_buf is not None:
            self._adaptive_k_tau_val = float(self.adaptive_k_tau_buf.item())

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        self.router_bias.data = self.router_bias.data.float()
        self.router_bias_pending_counts.data = self.router_bias_pending_counts.data.float()
        self.A_log.data = self.A_log.data.float()
        for attr in ("dt_bias", "dt_bias_shared", "dt_bias_routed", "expert_dt_bias", "adaptive_k_tau_buf", "adaptive_k_pending_edges"):
            buf = getattr(self, attr, None)
            if buf is not None:
                buf.data = buf.data.float()
        return self

    def _record_write_counts(self, write_idx: torch.Tensor) -> None:
        if self.router_bias_enabled and self.training:
            with torch.no_grad():
                fast_accum_expert_counts(write_idx.detach(), self.router_bias_pending_counts)

    def _biased_selection_logits(self, raw_logits: torch.Tensor) -> torch.Tensor:
        raw_det = raw_logits.detach()
        if not self.router_bias_enabled:
            return raw_det
        mean_l = raw_det.mean(dim=-1, keepdim=True)
        scale_std = (raw_det - mean_l).square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
        return ((raw_det - mean_l) / scale_std) + self.router_bias

    def _compute_decays(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute raw pre-softplus decay logits (shared, routed) + split dt_bias/A_log application."""
        batch, length, _ = hidden_states.shape
        hs, hr, K = self.num_shared_heads, self.num_routed_heads, self.head_k_dim
        if self._unified_decay_scalar:
            a_all = self.a_proj(hidden_states).float() + self.dt_bias.float()
            a_s = a_all[:, :, :hs] if hs > 0 else None
            a_r = a_all[:, :, hs:] if hr > 0 else None
            return a_s, a_r
        if self._unified_decay_vec:
            f_all = (self.f_proj(hidden_states).float() + self.dt_bias.float()).reshape(batch, length, self.num_heads, K)
            f_s = f_all[:, :, :hs] if hs > 0 else None
            f_r = f_all[:, :, hs:] if hr > 0 else None
            return f_s, f_r
        # Mixed decay granularities
        if hs > 0:
            if self._shared_vec_decay:
                d_s = (self.f_shared_proj(hidden_states).float() + self.dt_bias_shared.float()).reshape(batch, length, hs, K)
            else:
                d_s = self.a_shared_proj(hidden_states).float() + self.dt_bias_shared.float()
        else:
            d_s = None
        if hr > 0:
            if self._routed_vec_decay:
                d_r = (self.f_routed_proj(hidden_states).float() + self.dt_bias_routed.float()).reshape(batch, length, hr, K)
            else:
                d_r = self.a_routed_proj(hidden_states).float() + self.dt_bias_routed.float()
        else:
            d_r = None
        return d_s, d_r

    def _compute_decays_raw_and_bias(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Return raw linear decay outputs and matching dt_bias slices without FP32 cast/add launches."""
        batch, length, _ = hidden_states.shape
        hs, hr, K = self.num_shared_heads, self.num_routed_heads, self.head_k_dim
        if self._unified_decay_scalar:
            a_all = self.a_proj(hidden_states)
            dt_all = self.dt_bias
            return (
                a_all[:, :, :hs] if hs > 0 else None,
                dt_all[:hs] if hs > 0 else None,
                a_all[:, :, hs:] if hr > 0 else None,
                dt_all[hs:] if hr > 0 else None,
            )
        if self._unified_decay_vec:
            f_all = self.f_proj(hidden_states).reshape(batch, length, self.num_heads, K)
            dt_all = self.dt_bias.view(self.num_heads, K)
            return (
                f_all[:, :, :hs] if hs > 0 else None,
                dt_all[:hs] if hs > 0 else None,
                f_all[:, :, hs:] if hr > 0 else None,
                dt_all[hs:] if hr > 0 else None,
            )
        if hs > 0:
            if self._shared_vec_decay:
                d_s = self.f_shared_proj(hidden_states).reshape(batch, length, hs, K)
                dt_s = self.dt_bias_shared.view(hs, K)
            else:
                d_s = self.a_shared_proj(hidden_states)
                dt_s = self.dt_bias_shared
        else:
            d_s, dt_s = None, None
        if hr > 0:
            if self._routed_vec_decay:
                d_r = self.f_routed_proj(hidden_states).reshape(batch, length, hr, K)
                dt_r = self.dt_bias_routed.view(hr, K)
            else:
                d_r = self.a_routed_proj(hidden_states)
                dt_r = self.dt_bias_routed
        else:
            d_r, dt_r = None, None
        return d_s, dt_s, d_r, dt_r

    def _compute_erase_write_raw(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Return raw pre-sigmoid (b_s, w_s, b_r, w_r)."""
        batch, length, _ = hidden_states.shape
        hs, hr, K, V = self.num_shared_heads, self.num_routed_heads, self.head_k_dim, self.head_v_dim
        if self._unified_b_scalar:
            b_all = self.b_proj(hidden_states)
            b_s = b_all[:, :, :hs] if hs > 0 else None
            b_r = b_all[:, :, hs:] if hr > 0 else None
        elif self._unified_b_vec:
            b_all = self.b_proj(hidden_states).reshape(batch, length, self.num_heads, K)
            b_s = b_all[:, :, :hs] if hs > 0 else None
            b_r = b_all[:, :, hs:] if hr > 0 else None
        else:
            if hs > 0:
                b_s = self.b_shared_proj(hidden_states)
                if self._shared_vec_erase:
                    b_s = b_s.reshape(batch, length, hs, K)
            else:
                b_s = None
            if hr > 0:
                b_r = self.b_routed_proj(hidden_states)
                if self._routed_vec_erase:
                    b_r = b_r.reshape(batch, length, hr, K)
            else:
                b_r = None

        if self.w_proj is not None:
            w_all = self.w_proj(hidden_states).reshape(batch, length, self.num_heads, V)
            w_s = w_all[:, :, :hs] if hs > 0 else None
            w_r = w_all[:, :, hs:] if hr > 0 else None
        else:
            w_s = self.w_shared_proj(hidden_states).reshape(batch, length, hs, V) if self.w_shared_proj is not None else None
            if self.w_routed_proj is not None:
                w_r = self.w_routed_proj(hidden_states)
                if self._routed_vec_w:
                    w_r = w_r.reshape(batch, length, hr, V)
            else:
                w_r = None
        return b_s, w_s, b_r, w_r

    def _run_shared_chunk(
        self,
        q_s: torch.Tensor,
        k_s: torch.Tensor,
        v_s: torch.Tensor,
        d_s_lin: torch.Tensor,
        dt_s: torch.Tensor,
        b_s_raw: torch.Tensor,
        w_s_raw: torch.Tensor | None,
        sh_state: torch.Tensor | None,
        *,
        use_cache: bool,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hs = self.num_shared_heads
        use_fused_gate = bool(q_s.is_cuda and self.shared_dt_scale == 1.0)
        if use_fused_gate:
            if self.shared_backend == "gdn":
                o_s, new_sh = chunk_gated_delta_rule(
                    q=q_s,
                    k=k_s,
                    v=v_s,
                    g=d_s_lin.contiguous(),
                    beta=b_s_raw.contiguous(),
                    scale=scale,
                    initial_state=sh_state,
                    output_final_state=use_cache,
                    use_qk_l2norm_in_kernel=False,
                    use_gate_in_kernel=True,
                    A_log=self.A_log[:hs],
                    dt_bias=dt_s.contiguous(),
                    use_beta_sigmoid_in_kernel=True,
                    allow_neg_eigval=self.shared_allow_neg_eigval,
                    state_v_first=(not use_cache and sh_state is None),
                )
                return o_s, new_sh
            if self.shared_backend == "kda":
                o_s, new_sh = chunk_kda(
                    q=q_s,
                    k=k_s,
                    v=v_s,
                    g=d_s_lin.contiguous(),
                    beta=b_s_raw.contiguous(),
                    A_log=self.A_log[:hs],
                    dt_bias=dt_s.reshape(-1).contiguous(),
                    scale=scale,
                    initial_state=sh_state,
                    output_final_state=use_cache,
                    use_qk_l2norm_in_kernel=False,
                    use_gate_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True,
                    allow_neg_eigval=self.shared_allow_neg_eigval,
                    state_v_first=(not use_cache and sh_state is None),
                )
                return o_s, new_sh
            # shared_backend == "gdn2"
            b_s = fused_sigmoid_mul_gate(
                b_s_raw,
                None,
                scale=2.0 if self.shared_allow_neg_eigval else 1.0,
                out_dtype=q_s.dtype,
            )
            w_s = fused_sigmoid_mul_gate(w_s_raw, None, scale=1.0, out_dtype=v_s.dtype)
            o_s, new_sh = chunk_gdn2(
                q=q_s,
                k=k_s,
                v=v_s,
                g=d_s_lin.contiguous(),
                b=b_s,
                w=w_s,
                A_log=self.A_log[:hs],
                dt_bias=dt_s.reshape(-1).contiguous(),
                scale=scale,
                initial_state=sh_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=False,
                use_gate_in_kernel=True,
                state_v_first=(not use_cache and sh_state is None),
            )
            return o_s, new_sh

        d_s_raw = d_s_lin.float() + dt_s.float()
        A_s = self.A_log[:hs].float().exp()
        if self.shared_dt_scale != 1.0:
            A_s = A_s * self.shared_dt_scale
        if self.shared_backend == "gdn":
            g_s = -A_s * F.softplus(d_s_raw)
            beta_s = torch.sigmoid(b_s_raw.float())
            if self.shared_allow_neg_eigval:
                beta_s = beta_s * 2.0
            o_s, new_sh = chunk_gated_delta_rule(
                q=q_s,
                k=k_s,
                v=v_s,
                g=g_s,
                beta=beta_s,
                scale=scale,
                initial_state=sh_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=False,
                state_v_first=(not use_cache and sh_state is None),
            )
            return o_s, new_sh
        if self.shared_backend == "kda":
            g_s = -A_s.unsqueeze(-1) * F.softplus(d_s_raw)
            beta_s = torch.sigmoid(b_s_raw.float())
            if self.shared_allow_neg_eigval:
                beta_s = beta_s * 2.0
            o_s, new_sh = chunk_kda(
                q=q_s,
                k=k_s,
                v=v_s,
                g=g_s,
                beta=beta_s,
                scale=scale,
                initial_state=sh_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=False,
                use_gate_in_kernel=False,
                use_beta_sigmoid_in_kernel=False,
                state_v_first=(not use_cache and sh_state is None),
            )
            return o_s, new_sh
        # shared_backend == "gdn2"
        g_s = -A_s.unsqueeze(-1) * F.softplus(d_s_raw)
        b_s = torch.sigmoid(b_s_raw.float())
        if self.shared_allow_neg_eigval:
            b_s = b_s * 2.0
        w_s = torch.sigmoid(w_s_raw.float())
        o_s, new_sh = chunk_gdn2(
            q=q_s,
            k=k_s,
            v=v_s,
            g=g_s,
            b=b_s.to(q_s.dtype),
            w=w_s.to(v_s.dtype),
            scale=scale,
            initial_state=sh_state,
            output_final_state=use_cache,
            use_qk_l2norm_in_kernel=False,
            use_gate_in_kernel=False,
            state_v_first=(not use_cache and sh_state is None),
        )
        return o_s, new_sh

    def _run_shared_decode_step(
        self,
        q_s: torch.Tensor,
        k_s: torch.Tensor,
        v_s: torch.Tensor,
        d_s_raw: torch.Tensor,
        b_s_raw: torch.Tensor,
        w_s_raw: torch.Tensor | None,
        sh_state: torch.Tensor | None,
        *,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        A_s = self.A_log[: self.num_shared_heads].float().exp()
        if self.shared_dt_scale != 1.0:
            A_s = A_s * self.shared_dt_scale
        if self.shared_backend == "gdn":
            g_s = -A_s * F.softplus(d_s_raw)
            beta_s = torch.sigmoid(b_s_raw.float())
            if self.shared_allow_neg_eigval:
                beta_s = beta_s * 2.0
            if q_s.is_cuda:
                return triton_gdn_single_step_inplace(q_s, k_s, v_s, g_s, beta_s, sh_state, scale=scale)
            return gdn_single_step(q_s, k_s, v_s, g_s, beta_s, sh_state, scale=scale)
        if self.shared_backend == "kda":
            g_s = -A_s.unsqueeze(-1) * F.softplus(d_s_raw)
            beta_s = torch.sigmoid(b_s_raw.float())
            if self.shared_allow_neg_eigval:
                beta_s = beta_s * 2.0
            return triton_kda_single_step_inplace(q_s, k_s, v_s, g_s, beta_s, sh_state, scale=scale)
        # gdn2
        g_s = -A_s.unsqueeze(-1) * F.softplus(d_s_raw)
        b_s = torch.sigmoid(b_s_raw.float())
        if self.shared_allow_neg_eigval:
            b_s = b_s * 2.0
        w_s = torch.sigmoid(w_s_raw.float())
        return triton_gdn2_single_step_inplace(q_s, k_s, v_s, g_s, b_s, w_s, sh_state, scale=scale)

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
        batch, length, _ = hidden_states.shape
        is_cached_mode = bool(use_cache or past_key_values is not None)
        last_state = get_layer_cache(module=self, past_key_values=past_key_values) if is_cached_mode else None
        prev_rec: StateMoERecurrentState | None = last_state["recurrent_state"] if last_state is not None else None
        conv_state_q, conv_state_k, conv_state_v = None, None, None

        # 1. QKV projection + short conv (skip 32MB weight cat on T==1 decode!)
        if length == 1 and is_cached_mode:
            q_in = self.q_proj(hidden_states)
            k_in = self.k_proj(hidden_states)
            v_in = self.v_proj(hidden_states)
            if self.use_short_conv:
                if last_state is not None and last_state.get("conv_state") is not None:
                    conv_state_q, conv_state_k, conv_state_v = last_state["conv_state"]
                q, conv_state_q = self.q_conv1d(x=q_in, cache=conv_state_q, output_final_state=use_cache)
                k, conv_state_k = self.k_conv1d(x=k_in, cache=conv_state_k, output_final_state=use_cache)
                v, conv_state_v = self.v_conv1d(x=v_in, cache=conv_state_v, output_final_state=use_cache)
            else:
                q, k, v = F.silu(q_in), F.silu(k_in), F.silu(v_in)
        else:
            qkv_proj_w = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0)
            qkv_lin = F.linear(hidden_states, qkv_proj_w)
            if self.use_short_conv and (not is_cached_mode):
                qkv_w = torch.cat(
                    (self.q_conv1d.weight.squeeze(1), self.k_conv1d.weight.squeeze(1), self.v_conv1d.weight.squeeze(1)),
                    dim=0,
                )
                qkv_out, _ = causal_conv1d(
                    x=qkv_lin,
                    weight=qkv_w,
                    bias=None,
                    activation=self.q_conv1d.activation,
                    backend=self.q_conv1d.backend,
                )
                q, k, v = torch.split(qkv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            elif self.use_short_conv:
                q_in, k_in, v_in = torch.split(qkv_lin, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
                if last_state is not None and last_state.get("conv_state") is not None:
                    conv_state_q, conv_state_k, conv_state_v = last_state["conv_state"]
                q, conv_state_q = self.q_conv1d(x=q_in.contiguous(), cache=conv_state_q, output_final_state=use_cache)
                k, conv_state_k = self.k_conv1d(x=k_in.contiguous(), cache=conv_state_k, output_final_state=use_cache)
                v, conv_state_v = self.v_conv1d(x=v_in.contiguous(), cache=conv_state_v, output_final_state=use_cache)
            else:
                q, k, v = torch.split(F.silu(qkv_lin), [self.key_dim, self.key_dim, self.value_dim], dim=-1)

        q = q.reshape(batch, length, self.num_heads, self.head_k_dim).contiguous()
        k = k.reshape(batch, length, self.num_heads, self.head_k_dim).contiguous()
        v = v.reshape(batch, length, self.num_heads, self.head_v_dim).contiguous()
        io_dtype = q.dtype
        if q.is_cuda:
            q_n, k_n, _, _ = fused_qk_l2norm_and_mean(q, k, eps=1e-6, compute_mean=False)
        else:
            q_n = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(io_dtype)
            k_n = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(io_dtype)

        scale = self.head_dim**-0.5
        route_scale = scale if self.router_logit_scale is None else self.router_logit_scale
        hs = self.num_shared_heads
        hr = self.num_routed_heads
        eff_mask_unwritten = (
            self.mask_unwritten_reads if self._override_mask_unwritten_reads is None else bool(self._override_mask_unwritten_reads)
        )

        # ------------------------------------------------------------------
        # Path A: O(1) Single-Step Recurrent Decode (use_cache, length == 1)
        # ------------------------------------------------------------------
        if is_cached_mode and (not self.training) and length == 1:
            use_fused_cuda_decode = bool(q.is_cuda and (not self.per_head_address) and self.num_experts <= 64)
            if use_fused_cuda_decode:
                d_s_lin, dt_s, d_r_lin, dt_r = self._compute_decays_raw_and_bias(hidden_states)
                b_s_raw, w_s_raw, b_r_raw, w_r_raw = self._compute_erase_write_raw(hidden_states)
                o = torch.empty((batch, 1, self.num_heads, self.head_v_dim), device=q.device, dtype=io_dtype)
                sh_state = None if prev_rec is None else prev_rec.shared_state
                if hs > 0:
                    sh_state = triton_ds_shared_step_fused_inplace(
                        q_n[:, 0, :hs],
                        k_n[:, 0, :hs],
                        v[:, 0, :hs],
                        d_s_lin[:, 0],
                        dt_s,
                        self.A_log[:hs],
                        b_s_raw[:, 0],
                        None if w_s_raw is None else w_s_raw[:, 0],
                        sh_state,
                        o[:, 0, :hs],
                        scale=scale,
                        dt_scale=self.shared_dt_scale,
                        allow_neg_eigval=self.shared_allow_neg_eigval,
                    )
                    if self._override_zero_shared:
                        o[:, :, :hs].zero_()

                if hr > 0:
                    eff_wg_mode = "neg_eig_top1" if self.routed_allow_neg_eigval else self.write_gate_mode
                    addr_n, write_idx, write_gate, w_scale = triton_ds_decode_write_route(
                        k_n[:, 0, hs:],
                        self.route_keys,
                        self.router_bias,
                        route_scale=route_scale,
                        use_bias=self.router_bias_enabled,
                        write_gate_mode=eff_wg_mode,
                        write_gate_scale=self.write_gate_scale,
                        routed_allow_neg_eigval=self.routed_allow_neg_eigval,
                    )
                    routed_state = None if prev_rec is None else prev_rec.routed_state
                    if routed_state is None:
                        routed_state = torch.zeros(
                            (batch, hr, self.num_experts, self.head_k_dim, self.head_v_dim),
                            device=q.device,
                            dtype=torch.float32,
                        )
                    elif routed_state.dtype != torch.float32 or not routed_state.is_contiguous():
                        routed_state = routed_state.float().contiguous()
                    index_state = None if prev_rec is None else prev_rec.index_state
                    if index_state is None:
                        index_state = routed_state[..., : self.index_dim].contiguous()
                    elif index_state.dtype != torch.float32 or not index_state.is_contiguous():
                        index_state = index_state.float().contiguous()
                    written_mask = None if prev_rec is None else prev_rec.written_mask
                    if eff_mask_unwritten and written_mask is None:
                        written_mask = torch.zeros((batch, self.num_experts), device=q.device, dtype=torch.bool)

                    triton_ds_routed_write_fused_inplace(
                        k_n[:, 0, hs:],
                        v[:, 0, hs:],
                        d_r_lin[:, 0],
                        dt_r,
                        self.A_log[hs:],
                        self.expert_dt_bias,
                        b_r_raw[:, 0],
                        w_r_raw[:, 0],
                        write_idx,
                        write_gate,
                        w_scale,
                        routed_state,
                        index_state=index_state,
                        written_mask=written_mask,
                        dt_scale=self.routed_dt_scale,
                    )
                    static_score, dyn_raw = triton_state_moe_decode_static_and_index(
                        q_n[:, 0, hs:], addr_n, self.index_proj, index_state, route_scale=route_scale
                    )
                    gamma_use = torch.zeros_like(self.gamma) if self._dynamic_intervention == "gamma_zero" else self.gamma
                    use_ak = self.adaptive_k_mode != "none"
                    _, _, _, read_idx, read_weight = fused_dyn_score_top2_fwd(
                        static_score,
                        dyn_raw,
                        gamma_use,
                        scale=scale,
                        rms_norm_dynamic=(self.dyn_norm_mode == "rms"),
                        compute_top2=True,
                        written_mask=written_mask.unsqueeze(1) if written_mask is not None else None,
                        read_topk=self.read_topk,
                        adaptive_k=use_ak,
                        adaptive_k_mode=self.adaptive_k_mode if use_ak else "none",
                        adaptive_k_min=self.adaptive_k_min,
                        adaptive_k_tau=self._adaptive_k_tau_val,
                    )
                    triton_state_moe_sparse_read(
                        q_n[:, 0, hs:],
                        routed_state,
                        read_idx[:, 0],
                        read_weight[:, 0],
                        scale=scale,
                        out_dtype=io_dtype,
                        out=o[:, 0, hs:],
                    )
                    if self._override_zero_routed:
                        o[:, :, hs:].zero_()
                else:
                    routed_state = None
                    index_state = None
                    written_mask = None

                new_rec = StateMoERecurrentState(
                    routed_state=routed_state,
                    shared_state=sh_state,
                    written_mask=written_mask,
                    index_state=index_state,
                    step_pos=(0 if prev_rec is None else prev_rec.step_pos) + 1,
                )
                update_layer_cache(
                    self,
                    past_key_values,
                    recurrent_state=new_rec,
                    conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
                    offset=1,
                )
                if self.use_gate:
                    g_out = self.g_proj(hidden_states).reshape(batch, 1, self.num_heads, self.head_v_dim)
                    o = self.o_norm(o, g_out)
                else:
                    o = self.o_norm(o)
                return self.o_proj(o.reshape(batch, 1, self.value_dim)), None, past_key_values

            d_s_raw, d_r_raw = self._compute_decays(hidden_states)
            b_s_raw, w_s_raw, b_r_raw, w_r_raw = self._compute_erase_write_raw(hidden_states)
            sh_state = None if prev_rec is None else prev_rec.shared_state
            if hs > 0:
                o_s, sh_state = self._run_shared_decode_step(
                    q_n[:, :, :hs],
                    k_n[:, :, :hs],
                    v[:, :, :hs],
                    d_s_raw,
                    b_s_raw,
                    w_s_raw,
                    sh_state,
                    scale=scale,
                )
            else:
                o_s = None

            if hr > 0:
                q_r = q_n[:, :, hs:]
                k_r = k_n[:, :, hs:]
                v_r = v[:, :, hs:]
                addr_n = F.normalize(self.route_keys.float(), p=2, dim=-1, eps=1e-6)
                if addr_n.ndim == 3:
                    raw_w_logits = torch.einsum("bthk,hek->bte", k_r.float(), addr_n) * (route_scale / float(hr))
                else:
                    raw_w_logits = F.linear(k_r.float().mean(dim=2), addr_n) * route_scale
                sel_w_logits = self._biased_selection_logits(raw_w_logits)
                e_ar = torch.arange(self.num_experts, device=q.device, dtype=sel_w_logits.dtype)
                write_idx = (sel_w_logits - 1e-7 * e_ar).argmax(dim=-1).to(torch.int32)
                eff_wg_mode = "neg_eig_top1" if self.routed_allow_neg_eigval else self.write_gate_mode
                write_gate = _compute_write_gate(
                    raw_w_logits, write_idx.long(), mode=eff_wg_mode, num_experts=self.num_experts, scale=self.write_gate_scale
                )
                w_scale = (0.5 * write_gate) if self.routed_allow_neg_eigval else write_gate

                A_r = self.A_log[hs:].float().exp()
                if self.routed_dt_scale != 1.0:
                    A_r = A_r * self.routed_dt_scale
                d_r_eff = d_r_raw
                if self.expert_dt_bias is not None:
                    edt_sel = self.expert_dt_bias.float().t().index_select(0, write_idx.reshape(-1).long()).view(batch, 1, hr)
                    d_r_eff = d_r_eff + (edt_sel.unsqueeze(-1) if self._routed_vec_decay else edt_sel)

                routed_state = None if prev_rec is None else prev_rec.routed_state
                if routed_state is None:
                    routed_state = torch.zeros((batch, hr, self.num_experts, self.head_k_dim, self.head_v_dim), device=q.device, dtype=torch.float32)
                elif routed_state.dtype != torch.float32 or not routed_state.is_contiguous():
                    routed_state = routed_state.float().contiguous()
                index_state = None if prev_rec is None else prev_rec.index_state
                if index_state is None:
                    index_state = routed_state[..., : self.index_dim].contiguous()
                elif index_state.dtype != torch.float32 or not index_state.is_contiguous():
                    index_state = index_state.float().contiguous()
                written_mask = None if prev_rec is None else prev_rec.written_mask
                if eff_mask_unwritten and written_mask is None:
                    written_mask = torch.zeros((batch, self.num_experts), device=q.device, dtype=torch.bool)

                if self.routed_backend == "gdn_ew":
                    g_r = -A_r * F.softplus(d_r_eff)
                    b_r = torch.sigmoid(b_r_raw.float()) * write_gate.unsqueeze(-1)
                    w_r = torch.sigmoid(w_r_raw.float()) * w_scale.unsqueeze(-1)
                    v_pre = (v_r.float() * w_r.unsqueeze(-1)).to(io_dtype)
                    triton_state_moe_inplace_write_update(
                        k_r[:, 0],
                        v_pre[:, 0],
                        g_r[:, 0],
                        b_r[:, 0],
                        write_idx[:, 0],
                        routed_state,
                        index_state=index_state,
                        written_mask=written_mask,
                        v_pregated=True,
                    )
                elif self.routed_backend == "kda_ew":
                    g_r = -A_r.unsqueeze(-1) * F.softplus(d_r_eff)
                    b_r = torch.sigmoid(b_r_raw.float()) * write_gate.unsqueeze(-1)
                    w_r = torch.sigmoid(w_r_raw.float()) * w_scale.unsqueeze(-1)
                    triton_state_moe_gk_inplace_write_update(
                        k_r[:, 0],
                        v_r[:, 0],
                        g_r[:, 0],
                        b_r[:, 0],
                        w_r[:, 0],
                        write_idx[:, 0],
                        routed_state,
                        index_state=index_state,
                        written_mask=written_mask,
                    )
                else:  # routed_backend == "gdn2"
                    g_r = -A_r.unsqueeze(-1) * F.softplus(d_r_eff)
                    b_r = torch.sigmoid(b_r_raw.float()) * write_gate.unsqueeze(-1).unsqueeze(-1)
                    w_r = torch.sigmoid(w_r_raw.float()) * w_scale.unsqueeze(-1).unsqueeze(-1)
                    triton_state_moe_gk_inplace_write_update(
                        k_r[:, 0],
                        v_r[:, 0],
                        g_r[:, 0],
                        b_r[:, 0],
                        w_r[:, 0],
                        write_idx[:, 0],
                        routed_state,
                        index_state=index_state,
                        written_mask=written_mask,
                    )

                static_score, dyn_raw = triton_state_moe_decode_static_and_index(
                    q_r[:, 0], addr_n, self.index_proj, index_state, route_scale=route_scale
                )
                gamma_use = torch.zeros_like(self.gamma) if self._dynamic_intervention == "gamma_zero" else self.gamma
                use_ak = self.adaptive_k_mode != "none"
                _, _, _, read_idx, read_weight = fused_dyn_score_top2_fwd(
                    static_score,
                    dyn_raw,
                    gamma_use,
                    scale=scale,
                    rms_norm_dynamic=(self.dyn_norm_mode == "rms"),
                    compute_top2=True,
                    written_mask=written_mask.unsqueeze(1) if written_mask is not None else None,
                    read_topk=self.read_topk,
                    adaptive_k=use_ak,
                    adaptive_k_mode=self.adaptive_k_mode if use_ak else "none",
                    adaptive_k_min=self.adaptive_k_min,
                    adaptive_k_tau=self._adaptive_k_tau_val,
                )
                o_r = triton_state_moe_sparse_read(
                    q_r[:, 0],
                    routed_state,
                    read_idx[:, 0],
                    read_weight[:, 0],
                    scale=scale,
                    out_dtype=io_dtype,
                )
            else:
                o_r = None
                routed_state = None
                index_state = None
                written_mask = None

            if o_s is not None and o_r is not None:
                if self._override_zero_shared:
                    o_s = torch.zeros_like(o_s)
                if self._override_zero_routed:
                    o_r = torch.zeros_like(o_r)
                o = torch.cat((o_s.to(io_dtype), o_r.to(io_dtype)), dim=2)
            elif o_s is not None:
                o = o_s.to(io_dtype)
            else:
                o = o_r.to(io_dtype)

            new_rec = StateMoERecurrentState(
                routed_state=routed_state,
                shared_state=sh_state,
                written_mask=written_mask,
                index_state=index_state,
                step_pos=(0 if prev_rec is None else prev_rec.step_pos) + 1,
            )
            update_layer_cache(
                self,
                past_key_values,
                recurrent_state=new_rec,
                conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
                offset=1,
            )
            if self.use_gate:
                g_out = rearrange(self.g_proj(hidden_states), "b t (h d) -> b t h d", d=self.head_v_dim)
                o = self.o_norm(o, g_out)
            else:
                o = self.o_norm(o)
            return self.o_proj(rearrange(o, "b t h d -> b t (h d)")), None, past_key_values

        # ------------------------------------------------------------------
        # Path B: Chunkwise Training / Prefill
        # ------------------------------------------------------------------
        d_s_lin, dt_s, d_r_lin, dt_r = self._compute_decays_raw_and_bias(hidden_states)
        b_s_raw, w_s_raw, b_r_raw, w_r_raw = self._compute_erase_write_raw(hidden_states)
        sh_init = None if prev_rec is None else prev_rec.shared_state
        if hs > 0:
            o_s, new_sh = self._run_shared_chunk(
                q_n[:, :, :hs].contiguous(),
                k_n[:, :, :hs].contiguous(),
                v[:, :, :hs].contiguous(),
                d_s_lin,
                dt_s,
                b_s_raw,
                w_s_raw,
                sh_init,
                use_cache=use_cache,
                scale=scale,
            )
        else:
            o_s, new_sh = None, None

        if hr > 0:
            q_r = q_n[:, :, hs:].contiguous()
            k_r = k_n[:, :, hs:].contiguous()
            v_r = v[:, :, hs:].contiguous()
            addr_n = F.normalize(self.route_keys.float(), p=2, dim=-1, eps=1e-6)
            if addr_n.ndim == 3:
                raw_w_logits = torch.einsum("bthk,hek->bte", k_r.float(), addr_n) * (route_scale / float(hr))
            else:
                raw_w_logits = F.linear(k_r.float().mean(dim=2), addr_n) * route_scale
            sel_w_logits = self._biased_selection_logits(raw_w_logits)
            e_ar = torch.arange(self.num_experts, device=q.device, dtype=sel_w_logits.dtype)
            write_idx = (sel_w_logits - 1e-7 * e_ar).argmax(dim=-1).to(torch.int32)
            self._record_write_counts(write_idx)

            eff_wg_mode = "neg_eig_top1" if self.routed_allow_neg_eigval else self.write_gate_mode
            write_gate = _compute_write_gate(
                raw_w_logits, write_idx.long(), mode=eff_wg_mode, num_experts=self.num_experts, scale=self.write_gate_scale
            )
            w_scale = (0.5 * write_gate) if self.routed_allow_neg_eigval else write_gate

            if self.routed_backend == "gdn_ew":
                A_r = self.A_log[hs:].float().exp()
                if self.routed_dt_scale != 1.0:
                    A_r = A_r * self.routed_dt_scale
                d_r_eff = d_r_lin.float() + dt_r.float()
                if self.expert_dt_bias is not None:
                    edt_sel = self.expert_dt_bias.float().t().index_select(0, write_idx.reshape(-1).long()).view(batch, length, hr)
                    d_r_eff = d_r_eff + edt_sel
                g_r = -A_r * F.softplus(d_r_eff)
                b_pre = torch.sigmoid(b_r_raw.float())
                b_erase = b_pre * write_gate.unsqueeze(-1)
                w_write = torch.sigmoid(w_r_raw.float()) * w_scale.unsqueeze(-1)
            elif self.routed_backend == "kda_ew":
                g_r = fused_routed_gk_decay_prep(
                    d_r_lin, dt_r, self.A_log[hs:], self.expert_dt_bias, write_idx, dt_scale=self.routed_dt_scale
                )
                b_pre = torch.sigmoid(b_r_raw.float())
                b_erase = b_pre * write_gate.unsqueeze(-1)
                w_write = torch.sigmoid(w_r_raw.float()) * w_scale.unsqueeze(-1)
            else:  # gdn2
                g_r = fused_routed_gk_decay_prep(
                    d_r_lin, dt_r, self.A_log[hs:], self.expert_dt_bias, write_idx, dt_scale=self.routed_dt_scale
                )
                b_erase = fused_sigmoid_mul_gate(b_r_raw, write_gate, scale=1.0, out_dtype=torch.float32)
                w_write = fused_sigmoid_mul_gate(w_r_raw, w_scale, scale=1.0, out_dtype=torch.float32)
                b_pre = torch.sigmoid(b_r_raw.detach().float()) if self._capture_diagnostics else None

            gamma_use = torch.zeros_like(self.gamma) if self._dynamic_intervention == "gamma_zero" else self.gamma
            bdy_only = self._exact_to_boundary_interval is not None
            eff_rchunk = int(self._exact_to_boundary_interval) if bdy_only else self.refresh_interval
            need_meta = bool(
                self._capture_diagnostics
                or self._dynamic_intervention in ("dyn_score_shuffle", "state_content_shuffle")
                or self._oracle_read_expert is not None
            )
            r_init = None if prev_rec is None else prev_rec.routed_state

            def _call_routed_backend(forced_ridx=None, forced_rw=None, return_meta=False):
                if self.routed_backend == "gdn_ew":
                    v_pre = (v_r.float() * w_write.unsqueeze(-1)).to(io_dtype)
                    return fast_exact_projected_state_routing(
                        q=q_r,
                        k=k_r,
                        v=v_pre,
                        log_decay=g_r,
                        beta=b_erase,
                        address=addr_n,
                        index_proj=self.index_proj,
                        gamma=gamma_use,
                        read_topk=self.read_topk,
                        index_dim=self.index_dim,
                        routing_chunk_size=eff_rchunk,
                        write_chunk_size=self.chunk_size,
                        scale=scale,
                        route_scale=route_scale,
                        normalize_qk=False,
                        normalize_address=False,
                        initial_state=r_init,
                        output_final_state=use_cache,
                        write_idx=write_idx,
                        forced_read_idx=forced_ridx,
                        forced_read_weight=forced_rw,
                        rms_norm_dynamic=self.rms_norm_dynamic,
                        beta_is_effective=True,
                        return_metadata=return_meta,
                        dyn_norm_mode=self.dyn_norm_mode,
                        dyn_bound=self.dyn_bound,
                        dyn_tau=self.dyn_tau,
                        vjp_bv=self.vjp_bv,
                        vjp_num_warps=self.vjp_num_warps,
                        mask_unwritten_reads=eff_mask_unwritten,
                        adaptive_k_mode=self.adaptive_k_mode,
                        adaptive_k_min=self.adaptive_k_min,
                        adaptive_k_tau=self._adaptive_k_tau_val,
                        pending_active_edges=self.adaptive_k_pending_edges if self.training else None,
                        v_pregated=True,
                        boundary_only_index=bdy_only,
                    )
                return fast_exact_gk_state_moe(
                    q=q_r,
                    k=k_r,
                    v=v_r,
                    log_decay_k=g_r,
                    b_erase=b_erase,
                    w_write=w_write,
                    address=addr_n,
                    index_proj=self.index_proj,
                    gamma=gamma_use,
                    mode=self.routed_backend,
                    read_topk=self.read_topk,
                    index_dim=self.index_dim,
                    routing_chunk_size=eff_rchunk,
                    write_chunk_size=self.chunk_size,
                    scale=scale,
                    route_scale=route_scale,
                    normalize_qk=False,
                    normalize_address=False,
                    initial_state=r_init,
                    output_final_state=use_cache,
                    write_idx=write_idx,
                    forced_read_idx=forced_ridx,
                    forced_read_weight=forced_rw,
                    rms_norm_dynamic=self.rms_norm_dynamic,
                    return_metadata=return_meta,
                    dyn_norm_mode=self.dyn_norm_mode,
                    dyn_bound=self.dyn_bound,
                    dyn_tau=self.dyn_tau,
                    vjp_bv=self.vjp_bv,
                    mask_unwritten_reads=eff_mask_unwritten,
                    adaptive_k_mode=self.adaptive_k_mode,
                    adaptive_k_min=self.adaptive_k_min,
                    adaptive_k_tau=self._adaptive_k_tau_val,
                    pending_active_edges=self.adaptive_k_pending_edges if self.training else None,
                    boundary_only_index=bdy_only,
                )

            if self._oracle_read_expert is not None:
                oe = self._oracle_read_expert.to(device=q.device, dtype=torch.int32)
                if oe.ndim == 1:
                    oe = oe.unsqueeze(1).expand(batch, length)
                if (oe < 0).any():
                    # Selective query-only oracle read: preserve exact normal routing everywhere oe < 0
                    _, _, base_meta = _call_routed_backend(forced_ridx=None, forced_rw=None, return_meta=True)
                    or_idx = base_meta["read_idx"].clone()
                    or_rw = base_meta["read_weight"].float().clone()
                    omask = oe >= 0
                    or_idx = torch.where(omask.unsqueeze(-1), torch.full_like(or_idx, -1), or_idx)
                    or_idx[..., 0] = torch.where(omask, oe, or_idx[..., 0])
                    or_rw = torch.where(omask.unsqueeze(-1), torch.zeros_like(or_rw), or_rw)
                    or_rw[..., 0] = torch.where(omask, torch.ones_like(or_rw[..., 0]), or_rw[..., 0])
                else:
                    or_idx = torch.full((batch, length, self.read_topk), -1, device=q.device, dtype=torch.int32)
                    or_idx[..., 0] = oe
                    or_rw = torch.zeros((batch, length, self.read_topk), device=q.device, dtype=torch.float32)
                    or_rw[..., 0] = 1.0
                res = _call_routed_backend(forced_ridx=or_idx, forced_rw=or_rw, return_meta=need_meta)
            else:
                res = _call_routed_backend(forced_ridx=None, forced_rw=None, return_meta=need_meta)

            if need_meta:
                o_r, new_routed, meta = res
                # Eval-only strict single-mechanism shuffle interventions (preserving exact Entmax/EW/Decay!)
                if (not self.training) and self._dynamic_intervention in ("dyn_score_shuffle", "state_content_shuffle"):
                    gen = torch.Generator(device=q.device)
                    gen.manual_seed(int(self._intervention_seed) + 1009 * self.layer_idx)
                    if self._dynamic_intervention == "dyn_score_shuffle":
                        perm = torch.randperm(self.num_experts, device=q.device, generator=gen)
                        shuf_scores = meta["static_scores"] + meta["dynamic_scores"][..., perm]
                        shuf_ridx, shuf_rw = _apply_read_normalization_exact(
                            shuf_scores,
                            self.read_topk,
                            adaptive_k_mode=self.adaptive_k_mode,
                            adaptive_k_min=self.adaptive_k_min,
                            adaptive_k_tau=self._adaptive_k_tau_val,
                        )
                        o_r, new_routed, meta = _call_routed_backend(forced_ridx=shuf_ridx, forced_rw=shuf_rw, return_meta=True)
                    else:
                        # True State-Content Shuffle: derangement pi(e) != e keeping EXACT read_weight
                        shuf_ridx = _derange_expert_indices(meta["read_idx"], self.num_experts, gen)
                        o_r, new_routed, meta = _call_routed_backend(
                            forced_ridx=shuf_ridx, forced_rw=meta["read_weight"], return_meta=True
                        )
                if self._capture_diagnostics:
                    rw_f = meta["read_weight"].detach().float().clamp_min(0.0)
                    rw_ent = -(rw_f * rw_f.clamp_min(1e-12).log()).sum(dim=-1).exp().mean()
                    rw_simp = (1.0 / rw_f.square().sum(dim=-1).clamp_min(1e-12)).mean()
                    be_f = b_erase.detach().float()
                    self.last_diagnostics = {
                        "write_idx": write_idx.detach(),
                        "read_idx": meta["read_idx"].detach(),
                        "read_weight": rw_f,
                        "beta_pre": b_pre.detach().float(),
                        "beta_eff": be_f,
                        "beta_erase_gt1_frac": float((be_f > 1.0).float().mean().item()),
                        "w_write_mean": float(w_write.detach().float().mean().item()),
                        "read_weight_eff_k_ent": float(rw_ent.item()),
                        "read_weight_eff_k_simp": float(rw_simp.item()),
                        "read_weight_max_mean": float(rw_f.max(dim=-1).values.mean().item()),
                        "log_decay": g_r.detach().float(),
                        "static_scores": meta["static_scores"].detach(),
                        "dynamic_scores": meta["dynamic_scores"].detach(),
                    }
            else:
                o_r, new_routed = res
        else:
            o_r, new_routed = None, None
            write_idx = None

        if o_s is not None and o_r is not None:
            if self._override_zero_shared:
                o_s = torch.zeros_like(o_s)
            if self._override_zero_routed:
                o_r = torch.zeros_like(o_r)
            o = torch.cat((o_s.to(io_dtype), o_r.to(io_dtype)), dim=2)
        elif o_s is not None:
            o = o_s.to(io_dtype)
        else:
            o = o_r.to(io_dtype)

        if use_cache:
            wm = None
            if eff_mask_unwritten and hr > 0 and write_idx is not None:
                wm_prev = None if prev_rec is None else prev_rec.written_mask
                wm_all = compute_causal_written_mask(write_idx, self.num_experts, has_initial_state=False)[:, -1]
                wm = wm_all if wm_prev is None else (wm_prev | wm_all)
            idx_state = new_routed[..., : self.index_dim].float().contiguous() if new_routed is not None else None
            new_rec = StateMoERecurrentState(
                routed_state=new_routed.float().contiguous() if new_routed is not None else None,
                shared_state=new_sh.float().contiguous() if new_sh is not None else None,
                written_mask=wm,
                index_state=idx_state,
                step_pos=(0 if prev_rec is None else prev_rec.step_pos) + length,
            )
            update_layer_cache(
                self,
                past_key_values,
                recurrent_state=new_rec,
                conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
                offset=length,
            )

        if self.use_gate:
            g_out = rearrange(self.g_proj(hidden_states), "b t (h d) -> b t h d", d=self.head_v_dim)
            o = self.o_norm(o, g_out)
        else:
            o = self.o_norm(o)
        return self.o_proj(rearrange(o, "b t h d -> b t (h d)")), None, past_key_values


__all__ = ["DSStateMoELayer"]
