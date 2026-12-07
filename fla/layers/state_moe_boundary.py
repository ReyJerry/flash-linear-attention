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

from fla.layers.state_moe_backbone import StateMoEBackbone
from fla.ops.state_moe.boundary import state_moe_boundary


class StateMoEBoundary(StateMoEBackbone):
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
        write_gate_mode: str = 'selected_sigmoid',
        index_only_scan: bool = False,
        use_checkpoint: bool = True,
        **kwargs,
    ) -> None:
        if kwargs:
            raise TypeError(f"Unexpected StateMoEBoundary arguments: {sorted(kwargs)}")
        if not 1 <= read_topk <= num_experts:
            raise ValueError("read_topk must be between 1 and num_experts.")
        if not 1 <= index_dim <= head_dim:
            raise ValueError("index_dim must be between 1 and head_dim.")
        if refresh_interval < 1 or kernel_tile_size < 1:
            raise ValueError("refresh_interval and kernel_tile_size must be positive.")
        write_gate_mode = StateMoEBackbone.validate_write_gate_mode(write_gate_mode)

        super().__init__(
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_heads=num_heads,
            value_dim=head_dim * 2,
            use_gate=use_gate,
            use_short_conv=use_short_conv,
            conv_size=conv_size,
            norm_eps=norm_eps,
            residual_scale=residual_scale,
        )
        self.num_experts = num_experts
        self.read_topk = read_topk
        self.index_dim = index_dim
        self.refresh_interval = refresh_interval
        self.kernel_tile_size = kernel_tile_size
        self.write_gate_mode = write_gate_mode
        self.index_only_scan = bool(index_only_scan)
        self.use_checkpoint = bool(use_checkpoint)
        self.route_keys = nn.Parameter(torch.empty(num_experts, head_dim))
        self.index_proj = nn.Parameter(torch.empty(head_dim, index_dim))
        self.gamma_proj = nn.Linear(hidden_size, num_heads, bias=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.reset_backbone_parameters()
        nn.init.normal_(self.route_keys, mean=0.0, std=self.head_dim**-0.5)
        nn.init.normal_(self.index_proj, mean=0.0, std=self.head_dim**-0.5)
        nn.init.zeros_(self.gamma_proj.weight)
        nn.init.constant_(self.gamma_proj.bias, math.log(math.expm1(0.25)))

    def forward(self, hidden_states: torch.Tensor, use_cache: bool = False, **kwargs):
        if use_cache or kwargs.get("past_key_values") is not None:
            raise NotImplementedError("StateMoEBoundary currently supports full-sequence training only.")
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [B, T, hidden_size].")

        q, k, v = self.project_qkv(hidden_states)
        route_keys = F.normalize(self.route_keys.float(), p=2, dim=-1)
        write_logits = torch.einsum('bthk,ek->bthe', k.float(), route_keys).mean(dim=2)
        write_idx = write_logits.argmax(dim=-1)
        write_gate = self.compute_write_gate(
            write_logits,
            write_idx,
            mode=self.write_gate_mode,
        )
        log_decay, beta = self.compute_decay_beta(hidden_states, write_gate=write_gate)
        gamma = F.softplus(self.gamma_proj(hidden_states).float())

        o, _ = state_moe_boundary(
            q,
            k,
            v,
            log_decay,
            beta,
            route_keys,
            index_proj=self.index_proj,
            gamma=gamma,
            write_idx=write_idx,
            refresh_interval=self.refresh_interval,
            kernel_tile_size=self.kernel_tile_size,
            read_topk=self.read_topk,
            scale=self.head_dim**-0.5,
            index_only_scan=self.index_only_scan,
            use_checkpoint=self.use_checkpoint,
        )
        return self.apply_output(o, hidden_states), None, kwargs.get("past_key_values")


__all__ = ["StateMoEBoundary"]
