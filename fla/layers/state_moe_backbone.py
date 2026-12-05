# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared backbone contract for the Round 1 State MoE GDN candidates.

Routing remains owned by each candidate layer.  This mixin owns the pieces
that must be identical when candidate losses are compared: projection widths,
causal ShortConvolution, FP32 decay and beta parameterization, output
normalization and gating, initialization, and residual scaling.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution


class FP32Projection(nn.Linear):
    """Linear projection whose parameter and arithmetic dtype stays FP32."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=False, dtype=torch.float32)

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        self.weight.data = self.weight.data.float()
        return self

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input.float(), self.weight, self.bias)


class StateMoEBackbone(nn.Module):
    """Common GDN backbone used by S and B and by D's aligned mode.

    The public contract is deliberately small.  Candidate layers call
    :meth:`project_qkv`, :meth:`compute_decay_beta`, and
    :meth:`apply_output`, while keeping their own routing metadata and
    operator invocation.
    """

    WRITE_GATE_MODES = ('selected_sigmoid', 'softmax_top1')

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_heads: int,
        value_dim: int,
        *,
        use_gate: bool = True,
        use_short_conv: bool = True,
        conv_size: int = 4,
        norm_eps: float = 1e-5,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if min(hidden_size, head_dim, num_heads, value_dim) < 1:
            raise ValueError('backbone dimensions must be positive.')
        if conv_size < 1:
            raise ValueError('conv_size must be positive.')

        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.value_dim = value_dim
        self.key_dim = num_heads * head_dim
        self.projected_value_dim = num_heads * value_dim
        self.head_v_dim = value_dim
        self.use_gate = use_gate
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.residual_scale = float(residual_scale)

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.projected_value_dim, bias=False)
        self.decay_proj = FP32Projection(hidden_size, num_heads)
        self.beta_proj = FP32Projection(hidden_size, num_heads)

        self.q_conv1d = None
        self.k_conv1d = None
        self.v_conv1d = None
        if use_short_conv:
            self.q_conv1d = ShortConvolution(self.key_dim, conv_size, bias=False, activation='silu')
            self.k_conv1d = ShortConvolution(self.key_dim, conv_size, bias=False, activation='silu')
            self.v_conv1d = ShortConvolution(self.projected_value_dim, conv_size, bias=False, activation='silu')

        self.g_proj = nn.Linear(hidden_size, self.projected_value_dim, bias=False) if use_gate else None
        self.o_norm = (
            FusedRMSNormGated(hidden_size=value_dim, eps=norm_eps, activation='swish')
            if use_gate
            else RMSNorm(hidden_size=value_dim, eps=norm_eps, dtype=torch.float32)
        )
        self.o_proj = nn.Linear(self.projected_value_dim, hidden_size, bias=False)
        self.reset_backbone_parameters()

    @classmethod
    def validate_write_gate_mode(cls, mode: str) -> str:
        """Validate and canonicalize the continuous Top-1 write-gate mode."""
        if not isinstance(mode, str):
            raise TypeError(f'write_gate_mode must be a string, got {type(mode).__name__}.')
        if mode not in cls.WRITE_GATE_MODES:
            choices = ', '.join(cls.WRITE_GATE_MODES)
            raise ValueError(f'Unsupported write_gate_mode={mode!r}. Expected one of: {choices}.')
        return mode

    def compute_write_gate(
        self,
        router_logits: torch.Tensor,
        selected_idx: torch.Tensor | None = None,
        *,
        mode: str = 'selected_sigmoid',
    ) -> torch.Tensor:
        """Compute a continuous gate while retaining hard Top-1 routing.

        ``selected_sigmoid`` is the historical gate.  ``softmax_top1`` first
        computes a numerically stable FP32 softmax over all experts, selects
        the probability at the hard Top-1 index, and applies the smooth
        bounded transform ``x / (1 + x)`` to ``x = E * p_selected``.  The
        hard index is never changed by this calculation, while every router
        logit receives a gradient through the full softmax.
        """
        mode = self.validate_write_gate_mode(mode)
        if router_logits.ndim < 2 or router_logits.shape[-1] < 1:
            raise ValueError('router_logits must have at least two dimensions and a non-empty expert dimension.')
        if selected_idx is None:
            selected_idx = router_logits.argmax(dim=-1)
        if selected_idx.shape != router_logits.shape[:-1]:
            raise ValueError(
                'selected_idx must match router_logits without the expert dimension, '
                f'got {tuple(selected_idx.shape)} for {tuple(router_logits.shape)}.'
            )

        logits = router_logits.float()
        selected_logits = logits.gather(-1, selected_idx.long().unsqueeze(-1)).squeeze(-1)
        if mode == 'selected_sigmoid':
            return torch.sigmoid(selected_logits)

        probabilities = torch.softmax(logits, dim=-1)
        selected_probability = probabilities.gather(
            -1, selected_idx.long().unsqueeze(-1)
        ).squeeze(-1)
        scaled_probability = selected_probability * logits.shape[-1]
        return scaled_probability / (1.0 + scaled_probability)

    def reset_backbone_parameters(self) -> None:
        """Apply one initialization rule to every shared projection."""
        gain = 2 ** -2.5
        for module in (self.q_proj, self.k_proj, self.v_proj, self.decay_proj, self.beta_proj, self.g_proj, self.o_proj):
            if module is not None:
                nn.init.xavier_uniform_(module.weight, gain=gain)

    def project_qkv(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project and causally convolve q/k/v into ``[B, T, H, D]`` tensors."""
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
        activation_dtype = q.dtype
        q = F.normalize(q.float(), p=2, dim=-1).to(dtype=activation_dtype)
        k = F.normalize(k.float(), p=2, dim=-1).to(dtype=activation_dtype)
        return q, k, v.to(dtype=activation_dtype)

    def compute_decay_beta(
        self,
        hidden_states: torch.Tensor,
        write_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FP32 ``log_decay`` and base beta with an optional write gate.

        The shared initialization point is ``-softplus(logit - 4)`` for decay
        and ``sigmoid(logit - 4)`` for beta.  A candidate may supply a
        differentiable scalar write gate.  The returned tensors are always
        FP32, while the recurrent operator is free to downcast its outputs.
        """
        decay = -F.softplus(self.decay_proj(hidden_states) - 4.0)
        beta = torch.sigmoid(self.beta_proj(hidden_states) - 4.0)
        if write_gate is not None:
            if write_gate.ndim == 2:
                write_gate = write_gate.unsqueeze(-1)
            if write_gate.ndim != 3 or write_gate.shape[:2] != beta.shape[:2] or write_gate.shape[-1] not in (1, beta.shape[-1]):
                raise ValueError(
                    f'write_gate must have shape [B, T], [B, T, 1], or [B, T, H], got {tuple(write_gate.shape)}'
                )
            beta = beta * write_gate.float()
        return decay.float(), beta.float()

    def apply_output(self, output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the shared gated RMSNorm, output projection, and scale."""
        if output.ndim != 4 or output.shape[-2:] != (self.num_heads, self.value_dim):
            raise ValueError('output must have shape [B, T, num_heads, value_dim].')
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
        return output * self.residual_scale


__all__ = ['FP32Projection', 'StateMoEBackbone']
