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
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.modules.causal_conv1d import causal_conv1d
from fla.modules.norm.l2norm import l2norm
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.state_moe.boundary_tc import fast_boundary_state_moe
from fla.ops.state_moe.exact_tc import fast_exact_projected_state_routing
from fla.ops.state_moe.fused_router_gate import (
    fused_concat_heads,
    fused_qk_l2norm_and_mean,
    fused_router_decay_beta,
    fused_row_l2norm,
    fused_split_qkvab_heads,
    fused_static_route_prep,
    fused_top2_read_weight,
)
from fla.ops.state_moe.mom_m1 import chunk_state_moe_m1
from fla.ops.state_moe.sparse_readout_tc import (
    fast_accum_expert_counts,
    fast_write_only_sparse_readout,
)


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
    else:
        raise ValueError(f"Unsupported write_gate_mode: {mode}")
    if scale != 1.0:
        gate = gate * scale
    return gate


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
        deterministic_tape: bool = False,
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        if arch_mode not in self.SUPPORTED_MODES:
            raise ValueError(f"arch_mode must be one of {self.SUPPORTED_MODES}, got {arch_mode}")
        if not 0 <= num_shared_heads < num_heads:
            raise ValueError(f"num_shared_heads must be in [0, {num_heads}), got {num_shared_heads}")
        if router_bias_mode not in ("ema_legacy", "integral", "sign_integral", "deadzone"):
            raise ValueError(f"Unsupported router_bias_mode: {router_bias_mode}")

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
        self.deterministic_tape = bool(deterministic_tape)
        self.layer_idx = int(layer_idx)
        self._capture_diagnostics = False
        self.last_diagnostics: dict[str, Any] | None = None

        # Exact GatedDeltaNet projections
        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)

        A = torch.empty(num_heads, dtype=torch.float32).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        dt = torch.exp(
            torch.rand(num_heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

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
            self.route_keys = nn.Parameter(torch.empty(num_experts, head_dim))
            nn.init.normal_(self.route_keys, mean=0.0, std=head_dim**-0.5)
            if arch_mode == "s" and not shared_address:
                self.read_route_keys = nn.Parameter(torch.empty(num_experts, head_dim))
                nn.init.normal_(self.read_route_keys, mean=0.0, std=head_dim**-0.5)
            if arch_mode in ("b", "d"):
                self.index_proj = nn.Parameter(torch.empty(head_dim, index_dim))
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

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        # Keep router bias and gate scalars in FP32 regardless of model.to(bfloat16)
        self.router_bias.data = self.router_bias.data.float()
        self.router_bias_pending_counts.data = self.router_bias_pending_counts.data.float()
        self.A_log.data = self.A_log.data.float()
        self.dt_bias.data = self.dt_bias.data.float()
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
        if use_cache or past_key_values is not None:
            raise NotImplementedError("UnifiedStateMoELayer supports full-sequence training/eval only.")

        if self.use_short_conv:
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
            ).to(qkv.dtype)
            qkv, _ = causal_conv1d(
                x=qkv,
                weight=qkv_weight,
                bias=None,
                activation=self.q_conv1d.activation,
                backend=self.q_conv1d.backend,
            )
        else:
            qkv = None
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))

        batch, length, _ = hidden_states.shape
        a_raw = self.a_proj(hidden_states)
        b_raw = self.b_proj(hidden_states)

        # Optional Hybrid Shared+Routed head split (default num_shared_heads=0 for strict M/S/B/D)
        if self.num_shared_heads > 0:
            hs = self.num_shared_heads
            use_fused_split = qkv is not None and hidden_states.is_cuda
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
            o_shared, _ = chunk_gated_delta_rule(
                q=q_s,
                k=k_s,
                v=v_s,
                g=a_s,
                beta=b_s,
                use_qk_l2norm_in_kernel=not use_fused_split,
                use_gate_in_kernel=True,
                A_log=self.A_log[:hs],
                dt_bias=self.dt_bias[:hs],
                use_beta_sigmoid_in_kernel=not use_fused_split,
                state_v_first=True,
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
            q_r, k_r, v_r, a_r, b_r, A_r, dt_r = q, k, v, a_raw, b_raw, self.A_log, self.dt_bias

        scale = self.head_dim**-0.5
        route_scale = scale if self.router_logit_scale is None else self.router_logit_scale
        use_fused = hidden_states.is_cuda and self.write_gate_mode in (
            "softmax_top1",
            "selected_sigmoid",
            "softmax_calibrated",
        )
        rec_counts = bool(self.router_bias_enabled and self.training)
        diag_meta: dict[str, torch.Tensor] | None = None

        if self.arch_mode in ("m1", "m2"):
            raw_logits = self.router(hidden_states)
            if self.router_logit_scale is not None:
                raw_logits = raw_logits * self.router_logit_scale
            if use_fused:
                write_idx, write_gate, g_r, beta_eff_r = fused_router_decay_beta(
                    raw_logits,
                    None if self.arch_mode == "m1" else a_r,
                    b_r,
                    None if self.arch_mode == "m1" else A_r,
                    None if self.arch_mode == "m1" else dt_r,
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
            if self.arch_mode == "m1":
                o_routed, _ = chunk_state_moe_m1(
                    q=q_r,
                    k=k_r,
                    v=v_r,
                    g=a_r if use_fused else g_r,
                    beta=beta_eff_r,
                    write_idx=write_idx, read_idx=None, read_weight=None,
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
                else:
                    q_n = l2norm(q_r)
                    k_n = l2norm(k_r)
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
                o_routed, _ = fast_write_only_sparse_readout(
                    q_n, k_n, v_r, g_r, beta_eff_r,
                    write_idx, read_idx, read_weight,
                    num_experts=self.num_experts, chunk_size=self.chunk_size, scale=scale,
                    deterministic_tape=self.deterministic_tape,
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
            if use_fused and (self.arch_mode != "s" or self.read_topk == 2):
                q_n, k_n, c_w, write_idx, write_gate, g_r, beta_eff_r, read_idx, read_weight = fused_static_route_prep(
                    q_r,
                    k_r,
                    self.route_keys,
                    None if (self.arch_mode != "s" or self.shared_address) else self.read_route_keys,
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
                    compute_read_top2=(self.arch_mode == "s"),
                )
            else:
                q_n = l2norm(q_r)
                k_n = l2norm(k_r)
                q_mean = q_n.float().mean(dim=2)
                k_mean = k_n.float().mean(dim=2)
                c_w = F.normalize(self.route_keys.float(), p=2, dim=-1)
                write_logits = F.linear(k_mean, c_w) * route_scale
                g_r = -A_r.float().exp() * F.softplus(a_r.float() + dt_r.float())
                beta_pre_r = torch.sigmoid(b_r.float())
                w_sel = self._biased_selection_logits(write_logits)
                write_idx = w_sel.argmax(dim=-1).to(torch.int32)
                self._record_write_counts(write_idx)
                write_gate = _compute_write_gate(
                    write_logits, write_idx.long(),
                    mode=self.write_gate_mode, num_experts=self.num_experts, scale=self.write_gate_scale,
                )
                beta_eff_r = beta_pre_r * write_gate.unsqueeze(-1)
                read_idx = None
                read_weight = None

            if self.arch_mode == "s":
                if read_idx is None:
                    c_r = c_w if self.shared_address else F.normalize(self.read_route_keys.float(), p=2, dim=-1)
                    read_logits = F.linear(q_mean, c_r) * route_scale
                    read_idx = torch.topk(read_logits.detach(), self.read_topk, dim=-1, sorted=True).indices.to(torch.int32)
                    read_weight = torch.softmax(read_logits.gather(-1, read_idx.long()), dim=-1)
                o_routed, _ = fast_write_only_sparse_readout(
                    q_n, k_n, v_r, g_r, beta_eff_r,
                    write_idx, read_idx, read_weight,
                    num_experts=self.num_experts, chunk_size=self.chunk_size, scale=scale,
                    deterministic_tape=self.deterministic_tape,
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
            elif self.arch_mode == "b":
                gamma = self.gamma if self.b_scalar_gamma else F.softplus(self.gamma_proj(hidden_states).float())
                ret = fast_boundary_state_moe(
                    q_n, k_n, v_r, g_r, beta_eff_r, c_w,
                    index_proj=self.index_proj, gamma=gamma, write_idx=write_idx,
                    refresh_interval=self.refresh_interval, read_topk=self.read_topk,
                    chunk_size=self.chunk_size, scale=scale, route_scale=route_scale,
                    deterministic_tape=self.deterministic_tape,
                    rms_norm_dynamic=self.rms_norm_dynamic,
                    return_metadata=self._capture_diagnostics,
                )
                if self._capture_diagnostics:
                    o_routed, _, bmeta = ret
                    with torch.no_grad():
                        bp_diag = torch.sigmoid(b_r.float())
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
                    o_routed, _ = ret
            else:  # arch_mode == "d"
                ret = fast_exact_projected_state_routing(
                    q_n, k_n, v_r, g_r, beta_eff_r, c_w, self.index_proj, self.gamma,
                    read_topk=self.read_topk, index_dim=self.index_dim,
                    routing_chunk_size=self.chunk_size, write_chunk_size=self.chunk_size,
                    scale=scale, route_scale=route_scale, normalize_qk=False, normalize_address=False,
                    write_idx=write_idx, write_gate=None,
                    beta_is_effective=True,
                    deterministic_tape=self.deterministic_tape,
                    rms_norm_dynamic=self.rms_norm_dynamic,
                    rerank_topk=self.rerank_topk,
                    return_metadata=self._capture_diagnostics,
                )
                if self._capture_diagnostics:
                    o_routed, _, dmeta = ret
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
                    o_routed, _ = ret

        if self._capture_diagnostics and diag_meta is not None:
            self.last_diagnostics = diag_meta

        if o_shared is not None:
            output = fused_concat_heads(o_shared, o_routed) if hidden_states.is_cuda else torch.cat((o_shared, o_routed), dim=2)
        else:
            output = o_routed
        if self.use_gate:
            g_out = self.g_proj(hidden_states).reshape(batch, length, self.num_heads, self.head_v_dim)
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
    rms_norm_dynamic: bool = False,
    num_shared_heads: int = 0,
    shared_address: bool = True,
    deterministic_tape: bool = False,
    layer_schedule: str = "all",
) -> GatedDeltaNetForCausalLM:
    """Build the exact 374M 24-layer GatedDeltaNetForCausalLM for any candidate."""
    is_g128 = candidate == "g128"
    config = GatedDeltaNetConfig(
        attn_mode="chunk",
        hidden_size=1024,
        expand_v=2.0,
        use_gate=True,
        use_short_conv=True,
        conv_size=4,
        head_dim=128 if is_g128 else 64,
        num_heads=4 if is_g128 else 8,
        num_v_heads=4 if is_g128 else 8,
        max_position_embeddings=4096,
        hidden_ratio=4,
        hidden_act="swish",
        num_hidden_layers=24,
        norm_eps=1e-6,
        use_cache=False,
        fuse_norm=True,
        fuse_swiglu=True,
        fuse_cross_entropy=True,
        fuse_linear_cross_entropy=False,
        vocab_size=32000,
        tie_word_embeddings=False,
    )
    model = GatedDeltaNetForCausalLM(config)
    if candidate in ("g64", "g128"):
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

    active_layers = _parse_layer_schedule(layer_schedule, len(model.model.layers))
    for idx, block in enumerate(model.model.layers):
        if idx not in active_layers:
            continue
        orig_attn = block.attn
        new_attn = UnifiedStateMoELayer(
            arch_mode=arch_mode,
            hidden_size=config.hidden_size,
            head_dim=config.head_dim,
            num_heads=config.num_heads,
            expand_v=config.expand_v,
            num_experts=num_experts,
            read_topk=read_topk,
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
            rms_norm_dynamic=rms_norm_dynamic,
            num_shared_heads=num_shared_heads,
            router_bias_enabled=router_bias_enabled,
            router_bias_mode=router_bias_mode,
            router_bias_step=router_bias_step,
            router_bias_momentum=router_bias_momentum,
            router_bias_max=router_bias_max,
            router_logit_scale=router_logit_scale,
            b_scalar_gamma=b_scalar_gamma,
            init_gamma=init_gamma,
            rerank_topk=rerank_topk,
            deterministic_tape=deterministic_tape,
            layer_idx=idx,
        )
        new_attn.copy_backbone_from_gdn(orig_attn)
        block.attn = new_attn
    return model


@torch.no_grad()
def step_router_bias(model: nn.Module, distributed: bool = False) -> None:
    """Vectorized zero-sync optimizer-boundary router bias update with ONE packed all_reduce."""
    raw_model = model.module if hasattr(model, "module") else model
    layers = [
        m for m in raw_model.modules()
        if isinstance(m, UnifiedStateMoELayer) and m.router_bias_enabled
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


@torch.no_grad()
def collect_route_diagnostics(model: nn.Module, batch_input_ids: list[torch.Tensor]) -> dict[str, Any]:
    """Compute full per-layer and cross-layer State MoE route-health diagnostics on held-out sequences."""
    raw_model = model.module if hasattr(model, "module") else model
    layers = [m for m in raw_model.modules() if isinstance(m, UnifiedStateMoELayer)]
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
    beta_pre_samples: list[list[float]] = [[] for _ in range(num_layers)]
    decay_samples: list[list[float]] = [[] for _ in range(num_layers)]
    dyn_ratio_sum = [0.0] * num_layers
    gamma0_flip_sum = [0.0] * num_layers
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
            wc = torch.bincount(w.reshape(-1), minlength=E).double().cpu()
            rc = torch.bincount(r.reshape(-1), minlength=E).double().cpu()
            write_counts[li] += wc
            read_counts[li] += rc
            for b in range(B):
                p_seq = torch.bincount(w[b], minlength=E).double()
                p_seq = p_seq / p_seq.sum().clamp_min(1.0)
                nz = p_seq[p_seq > 0]
                ent = float(-(nz * nz.log()).sum().item())
                seq_e_effs[li].append(math.exp(ent))
            overlap = (r == w.unsqueeze(-1)).any(dim=-1).float().mean().item()
            rw_overlap_sum[li] += overlap
            # No-history sentinel ratio: read expert e has not been written yet at <= t
            seen = torch.zeros((B, E), device=w.device, dtype=torch.bool)
            # Fast exact cumulative first-write check via cumsum
            oh = F.one_hot(w.long(), num_classes=E).cumsum(dim=1)  # [B, T, E]
            r_seen = oh.gather(-1, r.long()) > 0
            sentinel_sum[li] += float((~r_seen).float().mean().item())
            beta_eff_samples[li].append(float(d["beta_eff"].float().mean().item()))
            beta_pre_samples[li].append(float(d["beta_pre"].float().mean().item()))
            decay_samples[li].append(float(d["log_decay"].float().exp().mean().item()))
            if "static_scores" in d and "dynamic_scores" in d:
                s_std = float(d["static_scores"].float().std().item())
                d_std = float(d["dynamic_scores"].float().std().item())
                dyn_ratio_sum[li] += d_std / max(s_std, 1e-8)
                k_r = r.shape[-1]
                top_static = torch.topk(d["static_scores"], k_r, dim=-1).indices
                top_full = r.long()
                # Top-K set difference rate
                same = (top_full.unsqueeze(-1) == top_static.unsqueeze(-2)).any(dim=-1).all(dim=-1)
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
        per_layer.append({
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
            "decay_exp_mean": round(sum(decay_samples[li]) / max(len(decay_samples[li]), 1), 4),
            "dyn_to_static_std": round(dyn_ratio_sum[li] / max(n_batches, 1), 4),
            "gamma0_topk_flip_rate": round(gamma0_flip_sum[li] / max(n_batches, 1), 4),
        })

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
        "decay_exp_mean": round(sum(x["decay_exp_mean"] for x in per_layer) / num_layers, 4),
        "dyn_to_static_std_mean": round(sum(x["dyn_to_static_std"] for x in per_layer) / num_layers, 4),
        "gamma0_topk_flip_rate_mean": round(sum(x["gamma0_topk_flip_rate"] for x in per_layer) / num_layers, 4),
        "collapsed_layers_lt2": sum(1 for x in e_eff_entropies if x < 2.0),
        "dominant_layers_pmax_ge90": sum(1 for x in p_max_list if x >= 0.90),
        "per_layer": per_layer,
    }


__all__ = [
    "UnifiedStateMoELayer",
    "build_unified_model",
    "step_router_bias",
    "collect_route_diagnostics",
]
