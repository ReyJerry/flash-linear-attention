# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Independent static-routing State MoE layer.

The write and read address tables are separate learned parameters.  Routing
is based on normalized projected keys and queries, respectively, and never
depends on the recurrent state.  The sequence mixer uses the independent
chunk-checkpointed operator in :mod:`fla.ops.state_moe.static_chunk`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fla.layers.state_moe_backbone import StateMoEBackbone
from fla.ops.state_moe.mom import chunk_state_moe_mom
from fla.ops.state_moe.static_chunk import static_state_moe_chunk, static_state_moe_write_only


class StateMoEStatic(StateMoEBackbone):
    """Shared-projection State MoE with independent static write/read routes."""

    def __init__(
        self,
        hidden_size: int,
        head_dim: int = 64,
        num_heads: int = 8,
        num_experts: int = 16,
        read_topk: int = 2,
        value_dim: int | None = None,
        use_gate: bool = True,
        use_short_conv: bool = True,
        conv_size: int = 4,
        norm_eps: float = 1e-5,
        residual_scale: float = 1.0,
        chunk_size: int = 64,
        checkpoint_chunks: bool = True,
        write_gate_mode: str = 'selected_sigmoid',
        write_only_readout: bool = False,
        write_only_query_tile: int | None = None,
        router_bias_enabled: bool = False,
        router_bias_step: float = 0.05,
        router_bias_momentum: float = 0.9,
        router_bias_max: float = 2.0,
        router_bias_update_interval: int = 8,
        **kwargs,
    ) -> None:
        if kwargs:
            raise TypeError(f'Unexpected StateMoEStatic arguments: {sorted(kwargs)}')
        if hidden_size < 1 or head_dim < 1 or num_heads < 1:
            raise ValueError('hidden_size, head_dim, and num_heads must be positive.')
        if not 1 <= read_topk <= num_experts:
            raise ValueError('read_topk must be between 1 and num_experts.')
        if chunk_size < 1:
            raise ValueError('chunk_size must be positive.')
        write_gate_mode = StateMoEBackbone.validate_write_gate_mode(write_gate_mode)
        if router_bias_step < 0 or not 0 <= router_bias_momentum < 1 or router_bias_max <= 0 or router_bias_update_interval < 1:
            raise ValueError('invalid router bias settings')

        super().__init__(
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_heads=num_heads,
            value_dim=value_dim or head_dim * 2,
            use_gate=use_gate,
            use_short_conv=use_short_conv,
            conv_size=conv_size,
            norm_eps=norm_eps,
            residual_scale=residual_scale,
        )
        self.num_experts = num_experts
        self.read_topk = read_topk
        self.chunk_size = chunk_size
        self.checkpoint_chunks = checkpoint_chunks
        self.write_gate_mode = write_gate_mode
        self.write_only_readout = write_only_readout
        self.write_only_query_tile = write_only_query_tile
        self.router_bias_enabled = bool(router_bias_enabled)
        self.router_bias_step = float(router_bias_step)
        self.router_bias_momentum = float(router_bias_momentum)
        self.router_bias_max = float(router_bias_max)
        self.router_bias_update_interval = int(router_bias_update_interval)
        self.register_buffer('router_bias_pending_counts', torch.zeros(num_experts), persistent=False)
        self._router_bias_forward_count = 0
        self.register_buffer('router_bias', torch.zeros(num_experts), persistent=True)

        # These tables are deliberately independent.  A gradient reaches the
        # write table through the selected continuous write gate, and reaches
        # the read table through the selected softmax weights.
        route_scale = head_dim ** -0.5
        self.write_route_keys = nn.Parameter(torch.randn(num_experts, head_dim) * route_scale)
        self.read_route_keys = nn.Parameter(torch.randn(num_experts, head_dim) * route_scale)

    def reset_parameters(self) -> None:
        self.reset_backbone_parameters()
        nn.init.normal_(self.write_route_keys, mean=0.0, std=self.head_dim ** -0.5)
        nn.init.normal_(self.read_route_keys, mean=0.0, std=self.head_dim ** -0.5)

    def _route(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        query_address = F.normalize(q.float().mean(dim=2), p=2, dim=-1)
        key_address = F.normalize(k.float().mean(dim=2), p=2, dim=-1)
        write_keys = F.normalize(self.write_route_keys.float(), p=2, dim=-1)
        read_keys = F.normalize(self.read_route_keys.float(), p=2, dim=-1)
        write_logits = torch.einsum('btk,ek->bte', key_address, write_keys)
        if self.router_bias_enabled:
            write_logits = write_logits + self.router_bias.to(device=write_logits.device)
        read_logits = torch.einsum('btk,ek->bte', query_address, read_keys)

        # Route IDs are shared across heads and only need int32 on the GPU.
        # Keeping them compact reduces the metadata bandwidth passed to the
        # dispatch kernel without changing the hard Top-1/Top-2 contract.
        write_idx = write_logits.argmax(dim=-1)
        write_idx = write_idx.to(dtype=torch.int32)
        if self.router_bias_enabled and self.training and torch.is_grad_enabled():
            with torch.no_grad():
                counts = torch.bincount(write_idx.detach().reshape(-1), minlength=self.num_experts).float()
                self.router_bias_pending_counts.add_(counts)
                self._router_bias_forward_count += 1
                if self._router_bias_forward_count % self.router_bias_update_interval == 0:
                    aggregate_counts = self.router_bias_pending_counts.clone()
                    if torch.distributed.is_available() and torch.distributed.is_initialized():
                        torch.distributed.all_reduce(aggregate_counts, op=torch.distributed.ReduceOp.SUM)
                    target = aggregate_counts.mean()
                    correction = (target - aggregate_counts) / target.clamp_min(1.0)
                    self.router_bias.mul_(self.router_bias_momentum).add_(self.router_bias_step * correction)
                    self.router_bias.clamp_(-self.router_bias_max, self.router_bias_max)
                    self.router_bias_pending_counts.zero_()
        write_gate = self.compute_write_gate(
            write_logits,
            write_idx,
            mode=self.write_gate_mode,
        )
        read_logits, read_idx = read_logits.topk(self.read_topk, dim=-1)
        read_idx = read_idx.to(dtype=torch.int32)
        read_weight = read_logits.softmax(dim=-1)
        return write_idx, read_idx, write_gate, read_weight

    def forward(self, hidden_states: torch.Tensor, use_cache: bool = False, **kwargs):
        if use_cache or kwargs.get('past_key_values') is not None:
            raise NotImplementedError('StateMoEStatic currently supports full-sequence training only.')
        if hidden_states.ndim != 3:
            raise ValueError('hidden_states must have shape [B, T, hidden_size].')

        q, k, v = self.project_qkv(hidden_states)
        write_idx, read_idx, write_gate, read_weight = self._route(q, k)
        decay, beta = self.compute_decay_beta(hidden_states, write_gate=write_gate)
        if self.write_only_readout:
            output, _ = static_state_moe_write_only(
                q=q,
                k=k,
                v=v,
                g=decay,
                beta=beta,
                write_idx=write_idx,
                read_idx=read_idx,
                read_weight=read_weight,
                num_experts=self.num_experts,
                chunk_size=self.chunk_size,
                query_tile=self.write_only_query_tile,
            )
        elif self.chunk_size in (16, 32, 64):
            # Use the official GDN chunkwise transition for the formal S path.
            output, _ = chunk_state_moe_mom(
                q=q,
                k=k,
                v=v,
                g=decay,
                beta=beta,
                write_idx=write_idx,
                read_idx=read_idx,
                read_weight=read_weight,
                num_experts=self.num_experts,
                chunk_size=self.chunk_size,
            )
        else:
            # Keep the reference API available for debugging chunks outside
            # the official GDN kernel's supported tile sizes.
            output, _ = static_state_moe_chunk(
                q=q,
                k=k,
                v=v,
                g=decay,
                beta=beta,
                write_idx=write_idx,
                read_idx=read_idx,
                read_weight=read_weight,
                num_experts=self.num_experts,
                chunk_size=self.chunk_size,
                checkpoint_chunks=self.checkpoint_chunks,
            )

        return self.apply_output(output, hidden_states), None, kwargs.get('past_key_values')


__all__ = ['StateMoEStatic']
