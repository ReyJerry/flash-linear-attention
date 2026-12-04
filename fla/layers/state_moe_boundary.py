# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared-projection Boundary-index State MoE layer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.ops.state_moe.boundary import state_moe_boundary


class StateMoEBoundary(nn.Module):
    """State MoE using boundary-index token-level dynamic read routing.

    ``refresh_interval`` controls when the low-dimensional state index is
    refreshed.  ``kernel_tile_size`` is an independent traversal parameter
    and is passed separately to the operator.
    """

    def __init__(
        self,
        hidden_size: int,
        head_dim: int = 64,
        num_heads: int = 8,
        num_experts: int = 16,
        read_topk: int = 2,
        index_dim: int = 4,
        refresh_interval: int = 64,
        kernel_tile_size: int = 64,
        use_gate: bool = True,
        use_short_conv: bool = True,
        conv_size: int = 4,
        norm_eps: float = 1e-5,
        residual_scale: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs:
            raise TypeError(f"Unexpected StateMoEBoundary arguments: {sorted(kwargs)}")
        if not 1 <= read_topk <= num_experts:
            raise ValueError("read_topk must be between 1 and num_experts.")
        if not 1 <= index_dim <= head_dim:
            raise ValueError("index_dim must be between 1 and head_dim.")
        if refresh_interval < 1 or kernel_tile_size < 1:
            raise ValueError("refresh_interval and kernel_tile_size must be positive.")

        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.read_topk = read_topk
        self.index_dim = index_dim
        self.refresh_interval = refresh_interval
        self.kernel_tile_size = kernel_tile_size
        self.residual_scale = residual_scale
        self.key_dim = num_heads * head_dim
        self.head_v_dim = head_dim * 2
        self.value_dim = num_heads * self.head_v_dim
        self.use_gate = use_gate
        self.use_short_conv = use_short_conv

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.route_keys = nn.Parameter(torch.randn(num_experts, head_dim) * head_dim**-0.5)
        self.index_proj = nn.Parameter(torch.randn(head_dim, index_dim) * head_dim**-0.5)
        self.gamma_proj = nn.Linear(hidden_size, num_heads, bias=True)
        nn.init.zeros_(self.gamma_proj.weight)
        nn.init.constant_(self.gamma_proj.bias, math.log(math.expm1(0.25)))

        if use_short_conv:
            self.q_conv1d = ShortConvolution(hidden_size=self.key_dim, kernel_size=conv_size, bias=False, activation="silu")
            self.k_conv1d = ShortConvolution(hidden_size=self.key_dim, kernel_size=conv_size, bias=False, activation="silu")
            self.v_conv1d = ShortConvolution(hidden_size=self.value_dim, kernel_size=conv_size, bias=False, activation="silu")
        if use_gate:
            self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
            self.o_norm = FusedRMSNormGated(hidden_size=self.head_v_dim, eps=norm_eps, activation="swish")
        else:
            self.o_norm = RMSNorm(hidden_size=self.head_v_dim, eps=norm_eps, dtype=torch.float32)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, use_cache: bool = False, **kwargs):
        if use_cache or kwargs.get("past_key_values") is not None:
            raise NotImplementedError("StateMoEBoundary currently supports full-sequence training only.")
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [B, T, hidden_size].")

        if self.use_short_conv:
            q, _ = self.q_conv1d(self.q_proj(hidden_states))
            k, _ = self.k_conv1d(self.k_proj(hidden_states))
            v, _ = self.v_conv1d(self.v_proj(hidden_states))
        else:
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))
        q = F.normalize(rearrange(q, "b t (h d) -> b t h d", h=self.num_heads), p=2, dim=-1)
        k = F.normalize(rearrange(k, "b t (h d) -> b t h d", h=self.num_heads), p=2, dim=-1)
        v = rearrange(v, "b t (h d) -> b t h d", h=self.num_heads)
        route_keys = F.normalize(self.route_keys, p=2, dim=-1)
        gamma = F.softplus(self.gamma_proj(hidden_states))
        log_decay = -F.softplus(self.a_proj(hidden_states) - 4.0)
        beta = (self.b_proj(hidden_states) - 4.0).sigmoid()

        o, _ = state_moe_boundary(
            q,
            k,
            v,
            log_decay,
            beta,
            route_keys,
            index_proj=self.index_proj,
            gamma=gamma,
            refresh_interval=self.refresh_interval,
            kernel_tile_size=self.kernel_tile_size,
            read_topk=self.read_topk,
            scale=self.head_dim**-0.5,
        )
        if self.use_gate:
            output_gate = rearrange(self.g_proj(hidden_states), "... (h d) -> ... h d", h=self.num_heads, d=self.head_v_dim)
            o = self.o_norm(o, output_gate)
        else:
            o = self.o_norm(o)
        output = self.o_proj(rearrange(o, "b t h d -> b t (h d)")) * self.residual_scale
        return output, None, kwargs.get("past_key_values")


__all__ = ["StateMoEBoundary"]
