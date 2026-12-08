# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared-projection MoM-style State MoE layer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.ops.state_moe.mom import chunk_state_moe_mom
from fla.ops.state_moe.mom_m1 import chunk_state_moe_m1


class StateMoEMoM(nn.Module):
    """Shared-projection State MoE with coupled write and read routing.

    The refinement M2 variant includes the hard write expert in the read set
    and uses the selected router probability as a continuous write gate.  The
    older uncoupled behavior remains available for historical ablations.
    """

    def __init__(
        self,
        hidden_size: int,
        head_dim: int = 64,
        num_heads: int = 8,
        num_experts: int = 16,
        read_topk: int = 2,
        use_gate: bool = True,
        use_short_conv: bool = True,
        conv_size: int = 4,
        norm_eps: float = 1e-5,
        residual_scale: float = 1.0,
        chunk_size: int = 64,
        include_write_in_read: bool = True,
        use_selected_write_gate: bool = True,
        write_gate_mode: str = 'selected_sigmoid',
        router_noise_std: float = 0.0,
        router_bias_enabled: bool = False,
        router_bias_step: float = 0.05,
        router_bias_momentum: float = 0.9,
        router_bias_max: float = 2.0,
        router_bias_update_interval: int = 1,
        route_mode: str = 'm2',
    ) -> None:
        super().__init__()
        if not 1 <= read_topk <= num_experts:
            raise ValueError('read_topk must be between 1 and num_experts.')
        if chunk_size not in (16, 32, 64):
            raise ValueError('chunk_size must be 16, 32, or 64.')
        if route_mode not in ('m1_strict', 'm2'):
            raise ValueError("route_mode must be 'm1_strict' or 'm2'.")
        if route_mode == 'm1_strict' and read_topk != 1:
            raise ValueError('m1_strict requires read_topk=1.')
        if write_gate_mode not in ('selected_sigmoid', 'softmax_top1'):
            raise ValueError("write_gate_mode must be 'selected_sigmoid' or 'softmax_top1'.")
        if router_noise_std < 0:
            raise ValueError('router_noise_std must be non-negative.')
        if router_bias_step < 0 or not 0 <= router_bias_momentum < 1 or router_bias_max <= 0 or router_bias_update_interval < 1:
            raise ValueError('router bias parameters must be non-negative with momentum in [0, 1).')
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.read_topk = read_topk
        self.key_dim = num_heads * head_dim
        self.head_v_dim = 2 * head_dim
        self.value_dim = num_heads * self.head_v_dim
        self.use_gate = use_gate
        self.use_short_conv = use_short_conv
        self.residual_scale = residual_scale
        self.chunk_size = chunk_size
        self.include_write_in_read = include_write_in_read
        self.use_selected_write_gate = use_selected_write_gate
        self.write_gate_mode = write_gate_mode
        self.router_noise_std = float(router_noise_std)
        self.router_bias_enabled = bool(router_bias_enabled)
        self.router_bias_step = float(router_bias_step)
        self.router_bias_momentum = float(router_bias_momentum)
        self.router_bias_max = float(router_bias_max)
        self.router_bias_update_interval = int(router_bias_update_interval)
        self.register_buffer('router_bias_pending_counts', torch.zeros(num_experts), persistent=False)
        self._router_bias_forward_count = 0
        self.route_mode = route_mode

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.register_buffer('router_bias', torch.zeros(num_experts), persistent=True)
        self.a_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)

        A = torch.empty(num_heads, dtype=torch.float32).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        dt_min, dt_max, dt_init_floor = 0.001, 0.1, 1e-4
        dt = torch.exp(torch.rand(num_heads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = torch.clamp(dt, min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        if use_short_conv:
            self.q_conv1d = ShortConvolution(self.key_dim, conv_size, bias=False, activation='silu')
            self.k_conv1d = ShortConvolution(self.key_dim, conv_size, bias=False, activation='silu')
            self.v_conv1d = ShortConvolution(self.value_dim, conv_size, bias=False, activation='silu')
        if use_gate:
            self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
            self.o_norm = FusedRMSNormGated(self.head_v_dim, eps=norm_eps, activation='swish')
        else:
            self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps, dtype=torch.float32)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = False,
        output_attentions: bool = False,
        return_route_metadata: bool = False,
        **kwargs,
    ):
        if hidden_states.ndim != 3:
            raise ValueError('hidden_states must have shape [B, T, hidden_size].')
        if attention_mask is not None:
            raise NotImplementedError('StateMoEMoM currently supports unmasked full-sequence training only.')
        if use_cache or past_key_values is not None:
            raise NotImplementedError('StateMoEMoM currently supports full-sequence training only.')
        if kwargs:
            unexpected = sorted(kwargs)
            raise TypeError(f'Unexpected StateMoEMoM arguments: {unexpected}')

        if self.use_short_conv:
            q, _ = self.q_conv1d(self.q_proj(hidden_states))
            k, _ = self.k_conv1d(self.k_proj(hidden_states))
            v, _ = self.v_conv1d(self.v_proj(hidden_states))
        else:
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))
        q = rearrange(q, 'b t (h d) -> b t h d', h=self.num_heads)
        k = rearrange(k, 'b t (h d) -> b t h d', h=self.num_heads)
        v = rearrange(v, 'b t (h d) -> b t h d', h=self.num_heads)

        route = self._route_metadata(hidden_states)
        write_idx = route['write_idx']
        read_idx = route['read_idx']
        read_weight = route['read_weight']
        g = route['log_decay']
        beta = route['beta']
        operator = chunk_state_moe_m1 if self.route_mode == 'm1_strict' else chunk_state_moe_mom
        if self.route_mode == 'm1_strict':
            output, _ = chunk_state_moe_m1(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                write_idx=write_idx,
                read_idx=None,
                read_weight=None,
                num_experts=self.num_experts,
                chunk_size=self.chunk_size,
                validate_routes=False,
            )
        else:
            output, _ = operator(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                write_idx=write_idx,
                read_idx=read_idx,
                read_weight=read_weight,
                num_experts=self.num_experts,
                chunk_size=self.chunk_size,
                deduplicate_write_reads=self.include_write_in_read,
            )

        if self.use_gate:
            output_gate = rearrange(self.g_proj(hidden_states), '... (h d) -> ... h d', h=self.num_heads, d=self.head_v_dim)
            output = self.o_norm(output, output_gate)
        else:
            output = self.o_norm(output)
        output = self.o_proj(rearrange(output, 'b t h d -> b t (h d)')) * self.residual_scale
        if return_route_metadata:
            return output, None, past_key_values, route
        return output, None, past_key_values

    def _route_metadata(self, hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
        """Build the exact M2 route and state-update metadata for a sequence."""
        router_logits = self.router(hidden_states).float()
        if self.router_bias_enabled:
            router_logits = router_logits + self.router_bias.to(device=router_logits.device)
        if self.training and self.router_noise_std > 0:
            router_logits = router_logits + torch.randn_like(router_logits) * self.router_noise_std
        write_idx = router_logits.argmax(dim=-1)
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
        write_score = router_logits.gather(-1, write_idx.unsqueeze(-1)).squeeze(-1)
        if self.write_gate_mode == 'selected_sigmoid':
            write_gate = torch.sigmoid(write_score)
        else:
            probabilities = torch.softmax(router_logits, dim=-1)
            selected_probability = probabilities.gather(-1, write_idx.unsqueeze(-1)).squeeze(-1)
            scaled_probability = selected_probability * self.num_experts
            write_gate = scaled_probability / (1.0 + scaled_probability)
        if self.route_mode == 'm1_strict':
            read_idx = write_idx.unsqueeze(-1)
            read_weight = torch.ones(
                *write_idx.shape,
                1,
                device=hidden_states.device,
                dtype=router_logits.dtype,
            )
        else:
            read_logits, read_idx = torch.topk(router_logits, self.read_topk, dim=-1)
            if self.include_write_in_read:
                write_is_read = (read_idx == write_idx.unsqueeze(-1)).any(dim=-1)
                read_idx = read_idx.clone()
                read_idx[..., -1] = torch.where(write_is_read, read_idx[..., -1], write_idx)
                read_logits = router_logits.gather(-1, read_idx)
            read_weight = torch.softmax(read_logits, dim=-1)
        log_decay = -self.A_log.float().exp() * F.softplus(
            self.a_proj(hidden_states).float() + self.dt_bias
        )
        beta_pre_gate = self.b_proj(hidden_states).float().sigmoid()
        beta = beta_pre_gate
        if self.use_selected_write_gate:
            beta = beta * write_gate.unsqueeze(-1)
        return {
            'router_logits': router_logits,
            'write_idx': write_idx,
            'read_idx': read_idx,
            'read_weight': read_weight,
            'write_gate': write_gate,
            'beta_pre_gate': beta_pre_gate,
            'beta': beta,
            'log_decay': log_decay,
        }

    def route_health_metadata(
        self,
        hidden_states: torch.Tensor,
        *,
        detach: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Expose sequence-level M2 route tensors without running the state op.

        This entry point is intended for route diagnostics.  The forward path
        uses the same private builder, so route indices, weights, write gate,
        effective beta, and decay have one source of truth.
        """
        metadata = self._route_metadata(hidden_states)
        if detach:
            return {name: value.detach() for name, value in metadata.items()}
        return metadata


__all__ = ['StateMoEMoM']
