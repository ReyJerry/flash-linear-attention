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

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.ops.state_moe.mom import chunk_state_moe_mom
from fla.ops.state_moe.static_chunk import static_state_moe_chunk


class StateMoEStatic(nn.Module):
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
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs:
            raise TypeError(f'Unexpected StateMoEStatic arguments: {sorted(kwargs)}')
        if hidden_size < 1 or head_dim < 1 or num_heads < 1:
            raise ValueError('hidden_size, head_dim, and num_heads must be positive.')
        if not 1 <= read_topk <= num_experts:
            raise ValueError('read_topk must be between 1 and num_experts.')
        if chunk_size < 1:
            raise ValueError('chunk_size must be positive.')

        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.read_topk = read_topk
        self.value_dim = value_dim or head_dim * 2
        self.key_dim = num_heads * head_dim
        self.projected_value_dim = num_heads * self.value_dim
        self.residual_scale = residual_scale
        self.use_gate = use_gate
        self.use_short_conv = use_short_conv
        self.chunk_size = chunk_size
        self.checkpoint_chunks = checkpoint_chunks

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.projected_value_dim, bias=False)
        self.a_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)

        # These tables are deliberately independent.  A gradient reaches the
        # write table through the selected continuous write gate, and reaches
        # the read table through the selected softmax weights.
        route_scale = head_dim ** -0.5
        self.write_route_keys = nn.Parameter(torch.randn(num_experts, head_dim) * route_scale)
        self.read_route_keys = nn.Parameter(torch.randn(num_experts, head_dim) * route_scale)

        if use_short_conv:
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=False,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=False,
                activation='silu',
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.projected_value_dim,
                kernel_size=conv_size,
                bias=False,
                activation='silu',
            )

        if use_gate:
            self.g_proj = nn.Linear(hidden_size, self.projected_value_dim, bias=False)
            self.o_norm = FusedRMSNormGated(hidden_size=self.value_dim, eps=norm_eps, activation='swish')
        else:
            self.o_norm = RMSNorm(hidden_size=self.value_dim, eps=norm_eps, dtype=torch.float32)
        self.o_proj = nn.Linear(self.projected_value_dim, hidden_size, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in (self.q_proj, self.k_proj, self.v_proj, self.a_proj, self.b_proj, self.o_proj):
            nn.init.xavier_uniform_(module.weight, gain=2 ** -2.5)
        nn.init.normal_(self.write_route_keys, mean=0.0, std=self.head_dim ** -0.5)
        nn.init.normal_(self.read_route_keys, mean=0.0, std=self.head_dim ** -0.5)

    def _project_qkv(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        if self.use_short_conv:
            q, _ = self.q_conv1d(q)
            k, _ = self.k_conv1d(k)
            v, _ = self.v_conv1d(v)
        else:
            q, k, v = F.silu(q), F.silu(k), F.silu(v)
        q = rearrange(q, 'b t (h d) -> b t h d', h=self.num_heads)
        k = rearrange(k, 'b t (h d) -> b t h d', h=self.num_heads)
        v = rearrange(v, 'b t (h d) -> b t h d', h=self.num_heads)
        # FSDP autocast can leave value projection output in a different
        # activation dtype from q/k. Formal State MoE paths use one BF16
        # activation dtype and FP32 transition accumulation.
        v = v.to(dtype=q.dtype)
        q = F.normalize(q.float(), p=2, dim=-1).to(dtype=hidden_states.dtype)
        k = F.normalize(k.float(), p=2, dim=-1).to(dtype=hidden_states.dtype)
        # FSDP can autocast the projections while the residual stream stays
        # in the model dtype. Align the value after q/k reach that final dtype.
        v = v.to(dtype=hidden_states.dtype)
        return q, k, v

    def _route(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        query_address = F.normalize(q.float().mean(dim=2), p=2, dim=-1)
        key_address = F.normalize(k.float().mean(dim=2), p=2, dim=-1)
        write_keys = F.normalize(self.write_route_keys.float(), p=2, dim=-1)
        read_keys = F.normalize(self.read_route_keys.float(), p=2, dim=-1)
        write_logits = torch.einsum('btk,ek->bte', key_address, write_keys)
        read_logits = torch.einsum('btk,ek->bte', query_address, read_keys)

        # Route IDs are shared across heads and only need int32 on the GPU.
        # Keeping them compact reduces the metadata bandwidth passed to the
        # dispatch kernel without changing the hard Top-1/Top-2 contract.
        write_idx = write_logits.argmax(dim=-1)
        write_selected = write_logits.gather(-1, write_idx.unsqueeze(-1)).squeeze(-1)
        write_idx = write_idx.to(dtype=torch.int32)
        write_gate = torch.sigmoid(write_selected)
        read_logits, read_idx = read_logits.topk(self.read_topk, dim=-1)
        read_idx = read_idx.to(dtype=torch.int32)
        read_weight = read_logits.softmax(dim=-1)
        return write_idx, read_idx, write_gate, read_weight

    def forward(self, hidden_states: torch.Tensor, use_cache: bool = False, **kwargs):
        if use_cache or kwargs.get('past_key_values') is not None:
            raise NotImplementedError('StateMoEStatic currently supports full-sequence training only.')
        if hidden_states.ndim != 3:
            raise ValueError('hidden_states must have shape [B, T, hidden_size].')

        q, k, v = self._project_qkv(hidden_states)
        write_idx, read_idx, write_gate, read_weight = self._route(q, k)
        decay = -F.softplus(self.a_proj(hidden_states).float() - 4.0)
        beta = torch.sigmoid(self.b_proj(hidden_states).float()) * write_gate.unsqueeze(-1)
        if self.chunk_size in (16, 32, 64):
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

        if self.use_gate:
            output_gate = rearrange(
                self.g_proj(hidden_states),
                'b t (h d) -> b t h d',
                h=self.num_heads,
                d=self.value_dim,
            )
            output = self.o_norm(output, output_gate)
        else:
            output = self.o_norm(output)
        output = self.o_proj(rearrange(output, 'b t h d -> b t (h d)'))
        return output * self.residual_scale, None, kwargs.get('past_key_values')


__all__ = ['StateMoEStatic']
