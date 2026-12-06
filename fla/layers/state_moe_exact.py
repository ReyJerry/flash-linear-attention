# Copyright (c) 2026, State MoE GDN Round 1 contributors
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Layer wrapper for the Exact Projected State Routing candidate."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fla.layers.state_moe_backbone import StateMoEBackbone
from fla.ops.state_moe.exact import ExactRouteMetadata, exact_projected_state_routing


class _CausalDepthwiseConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        if kernel_size < 1:
            raise ValueError(f'kernel_size must be positive, got {kernel_size}')
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(channels, channels, kernel_size, groups=channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = F.pad(x, (self.kernel_size - 1, 0))
        return self.conv(x).transpose(1, 2)


class ExactProjectedStateRouting(StateMoEBackbone):
    """Shared-projection layer for exact current-state routing.

    The aligned mode uses the shared S/B projection and output contract.  The
    previous combined-qk/LayerNorm/no-convolution implementation remains
    available only as ``ablation_mode='legacy_exact'`` so old measurements
    stay reproducible without entering the aligned comparison.

    Args:
        hidden_size (int, Optional):
            Input and output hidden size. Default: `2048`.
        num_heads (int, Optional):
            Number of state heads. Default: `8`.
        head_dim (int, Optional):
            Query/key dimension per head. Default: `64`.
        value_dim (int, Optional):
            State value dimension per head. Default: `128`.
        num_experts (int, Optional):
            Number of state experts. Default: `16`.
        read_topk (int, Optional):
            Number of state experts read per token. Default: `2`.
        index_dim (int, Optional):
            Projected state channels used by the dynamic score. Default: `4`.
        chunk_size (int, Optional):
            Checkpoint/recompute chunk size. Default: `64`.
        use_short_conv (bool, Optional):
            Apply causal depthwise q/k/v convolutions. Default: `False`.
        conv_size (int, Optional):
            Causal convolution width. Default: `4`.
        use_triton_transition (bool, Optional):
            Use the current production Triton transition backward when the
            exact shape is admitted. Default: `False`.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        num_heads: int = 8,
        head_dim: int = 64,
        value_dim: int = 128,
        num_experts: int = 16,
        read_topk: int = 2,
        index_dim: int = 4,
        chunk_size: int = 64,
        use_short_conv: bool = True,
        conv_size: int = 4,
        norm_eps: float = 1e-5,
        use_output_gate: bool = True,
        residual_scale: float = 1.0,
        ablation_mode: str = 'aligned',
        use_triton_transition: bool = False,
    ) -> None:
        if ablation_mode not in ('aligned', 'legacy_exact'):
            raise ValueError("ablation_mode must be 'aligned' or 'legacy_exact'.")
        if hidden_size <= 0 or num_heads <= 0 or head_dim <= 0 or value_dim <= 0:
            raise ValueError('hidden_size, num_heads, head_dim, and value_dim must be positive')
        if read_topk < 1 or read_topk > num_experts:
            raise ValueError(f'read_topk must be in [1, num_experts={num_experts}]')
        if index_dim < 1 or index_dim > value_dim:
            raise ValueError(f'index_dim must be in [1, value_dim={value_dim}]')
        self.ablation_mode = ablation_mode
        self.num_experts = num_experts
        self.read_topk = read_topk
        self.index_dim = index_dim
        self.chunk_size = chunk_size
        self.use_output_gate = use_output_gate
        self.use_triton_transition = use_triton_transition
        if ablation_mode == 'legacy_exact':
            self._init_legacy(
                hidden_size,
                num_heads,
                head_dim,
                value_dim,
                index_dim,
                norm_eps,
                use_output_gate,
                use_short_conv,
                conv_size,
            )
            self.residual_scale = float(residual_scale)
            return

        super().__init__(
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_heads=num_heads,
            value_dim=value_dim,
            use_gate=use_output_gate,
            use_short_conv=use_short_conv,
            conv_size=conv_size,
            norm_eps=norm_eps,
            residual_scale=residual_scale,
        )
        self.index_proj = nn.Parameter(torch.empty(head_dim, index_dim))
        self.address = nn.Parameter(torch.empty(num_experts, head_dim))
        self.gamma = nn.Parameter(torch.full((num_heads,), 0.1))
        self.reset_parameters()

    def _init_legacy(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        value_dim: int,
        index_dim: int,
        norm_eps: float,
        use_output_gate: bool,
        use_short_conv: bool,
        conv_size: int,
    ) -> None:
        """Build the pre-contract D path for explicit ablation runs."""
        nn.Module.__init__(self)
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.value_dim = value_dim
        self.key_dim = num_heads * head_dim
        self.projected_value_dim = num_heads * value_dim
        self.use_short_conv = use_short_conv
        self.use_gate = use_output_gate
        self.conv_size = conv_size
        self.index_proj = nn.Parameter(torch.empty(head_dim, index_dim))
        self.address = nn.Parameter(torch.empty(self.num_experts, head_dim))
        self.gamma = nn.Parameter(torch.full((num_heads,), 0.1))
        self.qk_proj = nn.Linear(hidden_size, 2 * self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.projected_value_dim, bias=False)
        self.beta_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.decay_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.o_norm = nn.LayerNorm(value_dim, eps=norm_eps)
        self.o_proj = nn.Linear(self.projected_value_dim, hidden_size, bias=False)
        self.g_proj = nn.Linear(hidden_size, self.projected_value_dim, bias=False) if use_output_gate else None
        self.q_conv = _CausalDepthwiseConv1d(self.key_dim, conv_size) if use_short_conv else None
        self.k_conv = _CausalDepthwiseConv1d(self.key_dim, conv_size) if use_short_conv else None
        self.v_conv = _CausalDepthwiseConv1d(self.projected_value_dim, conv_size) if use_short_conv else None
        self._reset_legacy_parameters()

    def reset_parameters(self) -> None:
        if self.ablation_mode == 'legacy_exact':
            self._reset_legacy_parameters()
            return
        self.reset_backbone_parameters()
        nn.init.normal_(self.index_proj, std=self.head_dim**-0.5)
        nn.init.normal_(self.address, std=self.head_dim**-0.5)

    def _reset_legacy_parameters(self) -> None:
        nn.init.normal_(self.index_proj, std=self.head_dim**-0.5)
        nn.init.normal_(self.address, std=self.head_dim**-0.5)
        for module in (self.qk_proj, self.v_proj, self.beta_proj, self.decay_proj, self.o_proj, self.g_proj):
            if module is not None:
                nn.init.xavier_uniform_(module.weight)

    def _project_legacy(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k = self.qk_proj(hidden_states).chunk(2, dim=-1)
        v = self.v_proj(hidden_states)
        if self.q_conv is not None:
            q = self.q_conv(q)
            k = self.k_conv(k)
            v = self.v_conv(v)
        q = q.reshape(*q.shape[:2], self.num_heads, self.head_dim)
        k = k.reshape(*k.shape[:2], self.num_heads, self.head_dim)
        v = v.reshape(*v.shape[:2], self.num_heads, self.value_dim)
        return q, k, v

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        initial_state: torch.Tensor | None = None,
        return_state: bool = False,
        return_metadata: bool = False,
        use_checkpoint: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, ExactRouteMetadata]:
        """Apply shared projections, exact state routing, normalization and output projection."""

        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(f'hidden_states must have shape [B, T, {self.hidden_size}]')
        if self.ablation_mode == 'legacy_exact':
            q, k, v = self._project_legacy(hidden_states)
            beta = torch.sigmoid(self.beta_proj(hidden_states))
            log_decay = -F.softplus(self.decay_proj(hidden_states))
        else:
            q, k, v = self.project_qkv(hidden_states)
            log_decay, beta = self.compute_decay_beta(hidden_states)
        output, final_state, metadata = exact_projected_state_routing(
            q,
            k,
            v,
            log_decay,
            beta,
            self.address,
            self.index_proj,
            self.gamma,
            read_topk=self.read_topk,
            index_dim=self.index_dim,
            chunk_size=self.chunk_size,
            normalize_qk=True,
            initial_state=initial_state,
            use_checkpoint=use_checkpoint,
            return_final_state=return_state or return_metadata,
            return_metadata=return_metadata,
            _use_triton_transition=self.use_triton_transition,
        )

        if self.ablation_mode == 'legacy_exact':
            output = self.o_norm(output.reshape(-1, self.value_dim)).reshape_as(output)
            if self.g_proj is not None:
                gate = self.g_proj(hidden_states).reshape_as(output)
                output = output * F.silu(gate)
            output = self.o_proj(output.reshape(hidden_states.shape[0], hidden_states.shape[1], -1))
        else:
            output = self.apply_output(output, hidden_states)
        output = output * self.residual_scale if self.ablation_mode == 'legacy_exact' else output
        if return_metadata:
            return output, final_state, metadata
        if return_state:
            return output, final_state
        return output


__all__ = ['ExactProjectedStateRouting']
