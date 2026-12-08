# Copyright (c) 2026, State MoE GDN Round 1 contributors

"""Strict M1 Write-1=Read-1 varlen fastpath."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.state_moe.mom import _validate_inputs
from fla.ops.state_moe.sparse_readout_tc import (
    build_fast_write_permutation,
    prepare_chunk_indices_zero_sync,
)


if triton is not None:

    @triton.jit
    def _m1_write_keys_kernel(
        sort_keys,
        write_idx,
        total_tokens,
        sequence_length,
        num_experts,
        BLOCK_SIZE: tl.constexpr,
    ):
        token_id = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = token_id < total_tokens
        batch_id = token_id // sequence_length
        local_token = token_id - batch_id * sequence_length
        expert = tl.load(write_idx + token_id, mask=valid, other=0).to(tl.int64)
        stream = batch_id * num_experts + expert
        tl.store(sort_keys + token_id, stream * sequence_length + local_token, mask=valid)

    @triton.jit
    def _m1_permute_qkvgb_kernel(
        q_in_ptr,
        k_in_ptr,
        v_in_ptr,
        g_in_ptr,
        b_in_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        g_out_ptr,
        b_out_ptr,
        perm_ptr,
        num_tokens,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_off < num_tokens
        src = tl.load(perm_ptr + n_off, mask=n_mask, other=0).to(tl.int64)

        k_off = tl.arange(0, BK)
        v_off = tl.arange(0, BV)
        k_mask = n_mask[:, None] & (k_off[None, :] < K)
        v_mask = n_mask[:, None] & (v_off[None, :] < V)

        src_k = (src[:, None] * H + head) * K + k_off[None, :]
        dst_k = (n_off[:, None] * H + head) * K + k_off[None, :]
        tl.store(q_out_ptr + dst_k, tl.load(q_in_ptr + src_k, mask=k_mask, other=0), mask=k_mask)
        tl.store(k_out_ptr + dst_k, tl.load(k_in_ptr + src_k, mask=k_mask, other=0), mask=k_mask)

        src_v = (src[:, None] * H + head) * V + v_off[None, :]
        dst_v = (n_off[:, None] * H + head) * V + v_off[None, :]
        tl.store(v_out_ptr + dst_v, tl.load(v_in_ptr + src_v, mask=v_mask, other=0), mask=v_mask)

        src_g = src * H + head
        dst_g = n_off * H + head
        tl.store(g_out_ptr + dst_g, tl.load(g_in_ptr + src_g, mask=n_mask, other=0), mask=n_mask)
        tl.store(b_out_ptr + dst_g, tl.load(b_in_ptr + src_g, mask=n_mask, other=0), mask=n_mask)

    @triton.jit
    def _m1_pack_qkvgb_l2norm_fwd_kernel(
        q_in_ptr,
        k_in_ptr,
        v_in_ptr,
        g_in_ptr,
        b_in_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        g_out_ptr,
        b_out_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        perm_ptr,
        num_tokens,
        stride_qt,
        stride_kt,
        stride_vt,
        eps,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-copy strided QKVGB gather + fused Q/K L2Norm for M1."""
        pid_n = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_off < num_tokens
        src = tl.load(perm_ptr + n_off, mask=n_mask, other=0).to(tl.int64)

        k_off = tl.arange(0, BK)
        v_off = tl.arange(0, BV)
        k_mask = n_mask[:, None] & (k_off[None, :] < K)
        v_mask = n_mask[:, None] & (v_off[None, :] < V)

        dst_k = (n_off[:, None] * H + head) * K + k_off[None, :]
        dst_g = n_off * H + head

        q_val = tl.load(q_in_ptr + src[:, None] * stride_qt + head * K + k_off[None, :], mask=k_mask, other=0.0).to(tl.float32)
        q_rstd = tl.rsqrt(tl.sum(q_val * q_val, axis=1) + eps)
        tl.store(q_out_ptr + dst_k, (q_val * q_rstd[:, None]).to(q_out_ptr.dtype.element_ty), mask=k_mask)
        tl.store(q_rstd_ptr + dst_g, q_rstd, mask=n_mask)

        k_val = tl.load(k_in_ptr + src[:, None] * stride_kt + head * K + k_off[None, :], mask=k_mask, other=0.0).to(tl.float32)
        k_rstd = tl.rsqrt(tl.sum(k_val * k_val, axis=1) + eps)
        tl.store(k_out_ptr + dst_k, (k_val * k_rstd[:, None]).to(k_out_ptr.dtype.element_ty), mask=k_mask)
        tl.store(k_rstd_ptr + dst_g, k_rstd, mask=n_mask)

        v_val = tl.load(v_in_ptr + src[:, None] * stride_vt + head * V + v_off[None, :], mask=v_mask, other=0)
        tl.store(v_out_ptr + (n_off[:, None] * H + head) * V + v_off[None, :], v_val, mask=v_mask)

        src_g = src * H + head
        tl.store(g_out_ptr + dst_g, tl.load(g_in_ptr + src_g, mask=n_mask, other=0), mask=n_mask)
        tl.store(b_out_ptr + dst_g, tl.load(b_in_ptr + src_g, mask=n_mask, other=0), mask=n_mask)

    @triton.jit
    def _m1_unpack_dqkvgb_l2norm_bwd_kernel(
        dq_in_ptr,
        dk_in_ptr,
        dv_in_ptr,
        dg_in_ptr,
        db_in_ptr,
        eq_n_ptr,
        ek_n_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        dq_out_ptr,
        dk_out_ptr,
        dv_out_ptr,
        dg_out_ptr,
        db_out_ptr,
        inv_ptr,
        num_tokens,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused Q/K L2Norm backward + conflict-free inverse scatter of (dQ, dK, dV, dg, db)."""
        pid_n = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_off < num_tokens
        src = tl.load(inv_ptr + n_off, mask=n_mask, other=0).to(tl.int64)

        k_off = tl.arange(0, BK)
        v_off = tl.arange(0, BV)
        k_mask = n_mask[:, None] & (k_off[None, :] < K)
        v_mask = n_mask[:, None] & (v_off[None, :] < V)

        src_k = (src[:, None] * H + head) * K + k_off[None, :]
        dst_k = (n_off[:, None] * H + head) * K + k_off[None, :]
        src_g = src * H + head
        dst_g = n_off * H + head

        dq_n = tl.load(dq_in_ptr + src_k, mask=k_mask, other=0.0).to(tl.float32)
        qn = tl.load(eq_n_ptr + src_k, mask=k_mask, other=0.0).to(tl.float32)
        qr = tl.load(q_rstd_ptr + src_g, mask=n_mask, other=0.0).to(tl.float32)
        dq = (dq_n - tl.sum(tl.where(k_mask, dq_n * qn, 0.0), axis=1)[:, None] * qn) * qr[:, None]
        tl.store(dq_out_ptr + dst_k, dq.to(dq_out_ptr.dtype.element_ty), mask=k_mask)

        dk_n = tl.load(dk_in_ptr + src_k, mask=k_mask, other=0.0).to(tl.float32)
        kn = tl.load(ek_n_ptr + src_k, mask=k_mask, other=0.0).to(tl.float32)
        kr = tl.load(k_rstd_ptr + src_g, mask=n_mask, other=0.0).to(tl.float32)
        dk = (dk_n - tl.sum(tl.where(k_mask, dk_n * kn, 0.0), axis=1)[:, None] * kn) * kr[:, None]
        tl.store(dk_out_ptr + dst_k, dk.to(dk_out_ptr.dtype.element_ty), mask=k_mask)

        src_v = (src[:, None] * H + head) * V + v_off[None, :]
        dst_v = (n_off[:, None] * H + head) * V + v_off[None, :]
        tl.store(dv_out_ptr + dst_v, tl.load(dv_in_ptr + src_v, mask=v_mask, other=0), mask=v_mask)

        tl.store(dg_out_ptr + dst_g, tl.load(dg_in_ptr + src_g, mask=n_mask, other=0).to(dg_out_ptr.dtype.element_ty), mask=n_mask)
        tl.store(db_out_ptr + dst_g, tl.load(db_in_ptr + src_g, mask=n_mask, other=0).to(db_out_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _m1_permute_v_kernel(
        v_in_ptr,
        v_out_ptr,
        perm_ptr,
        num_tokens,
        H: tl.constexpr,
        V: tl.constexpr,
        BV: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_off < num_tokens
        src = tl.load(perm_ptr + n_off, mask=n_mask, other=0).to(tl.int64)
        v_off = tl.arange(0, BV)
        v_mask = n_mask[:, None] & (v_off[None, :] < V)
        src_v = (src[:, None] * H + head) * V + v_off[None, :]
        dst_v = (n_off[:, None] * H + head) * V + v_off[None, :]
        tl.store(v_out_ptr + dst_v, tl.load(v_in_ptr + src_v, mask=v_mask, other=0), mask=v_mask)


def _launch_m1_permute_qkvgb(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    perm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    g_c, b_c = g.contiguous(), beta.contiguous()
    perm_c = perm.contiguous()
    out_q = torch.empty_like(q_c)
    out_k = torch.empty_like(k_c)
    out_v = torch.empty_like(v_c)
    out_g = torch.empty_like(g_c)
    out_b = torch.empty_like(b_c)
    if q.is_cuda and triton is not None and num_tokens > 0:
        bk = max(16, triton.next_power_of_2(key_dim))
        bv = max(16, triton.next_power_of_2(value_dim))
        block_n = 16
        _m1_permute_qkvgb_kernel[(triton.cdiv(num_tokens, block_n), heads)](
            q_c, k_c, v_c, g_c, b_c,
            out_q, out_k, out_v, out_g, out_b,
            perm_c,
            num_tokens,
            H=heads,
            K=key_dim,
            V=value_dim,
            BK=bk,
            BV=bv,
            BLOCK_N=block_n,
            num_warps=4,
        )
        return out_q, out_k, out_v, out_g, out_b
    perm_l = perm_c.long()
    return (
        q_c.index_select(0, perm_l),
        k_c.index_select(0, perm_l),
        v_c.index_select(0, perm_l),
        g_c.index_select(0, perm_l),
        b_c.index_select(0, perm_l),
    )


def _launch_m1_permute_v(v: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    num_tokens, heads, value_dim = v.shape
    v_c = v.contiguous()
    perm_c = perm.contiguous()
    out_v = torch.empty_like(v_c)
    if v.is_cuda and triton is not None and num_tokens > 0:
        bv = max(16, triton.next_power_of_2(value_dim))
        block_n = 16
        _m1_permute_v_kernel[(triton.cdiv(num_tokens, block_n), heads)](
            v_c,
            out_v,
            perm_c,
            num_tokens,
            H=heads,
            V=value_dim,
            BV=bv,
            BLOCK_N=block_n,
            num_warps=4,
        )
        return out_v
    return v_c.index_select(0, perm_c.long())


class _M1PackQKVGBFn(torch.autograd.Function):
    """Bijective forward gather / backward scatter for strict M1 without atomics."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, sorted_token_ids, inverse):
        ctx.save_for_backward(inverse)
        eq, ek, ev, eg, eb = _launch_m1_permute_qkvgb(q, k, v, g, beta, sorted_token_ids)
        return eq.unsqueeze(0), ek.unsqueeze(0), ev.unsqueeze(0), eg.unsqueeze(0), eb.unsqueeze(0)

    @staticmethod
    def backward(ctx, d_eq, d_ek, d_ev, d_eg, d_eb):
        (inverse,) = ctx.saved_tensors
        if (
            d_eq is not None
            and d_ek is not None
            and d_ev is not None
            and d_eg is not None
            and d_eb is not None
        ):
            dq, dk, dv, dg, db = _launch_m1_permute_qkvgb(
                d_eq.squeeze(0),
                d_ek.squeeze(0),
                d_ev.squeeze(0),
                d_eg.squeeze(0),
                d_eb.squeeze(0),
                inverse,
            )
            return dq, dk, dv, dg, db, None, None
        inv_l = inverse.long()
        return (
            None if d_eq is None else d_eq.squeeze(0).index_select(0, inv_l),
            None if d_ek is None else d_ek.squeeze(0).index_select(0, inv_l),
            None if d_ev is None else d_ev.squeeze(0).index_select(0, inv_l),
            None if d_eg is None else d_eg.squeeze(0).index_select(0, inv_l),
            None if d_eb is None else d_eb.squeeze(0).index_select(0, inv_l),
            None,
            None,
        )


class _M1UnpackOFn(torch.autograd.Function):
    """Bijective forward unpack / backward pack for strict M1 output without atomics."""

    @staticmethod
    def forward(ctx, compact_o, sorted_token_ids, inverse):
        ctx.save_for_backward(sorted_token_ids)
        return _launch_m1_permute_v(compact_o.squeeze(0), inverse)

    @staticmethod
    def backward(ctx, grad_o):
        (sorted_token_ids,) = ctx.saved_tensors
        if grad_o is None:
            return None, None, None
        return _launch_m1_permute_v(grad_o, sorted_token_ids).unsqueeze(0), None, None


class _FastM1ChunkFn(torch.autograd.Function):
    """Single-autograd-node strict M1: strided pack + L2Norm + GDN varlen (precomputed chunk_offsets) + unpack."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        A_log: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        sorted_token_ids: torch.Tensor,
        inverse: torch.Tensor,
        cu_seqlens_pad: torch.Tensor,
        chunk_indices: torch.Tensor,
        chunk_offsets_h: torch.Tensor,
        scale: float,
        chunk_size: int,
        output_final_state: bool,
        state_v_first: bool,
        use_gate_in_kernel: bool,
        num_experts: int,
    ):
        from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd

        batch, length, heads, key_dim = q.shape
        value_dim = v.shape[-1]
        total_tokens = batch * length
        device = q.device

        def _strided_view(t: torch.Tensor, last_dim: int):
            if (
                t.stride(3) == 1
                and t.stride(2) == last_dim
                and (batch == 1 or t.stride(0) == length * t.stride(1))
            ):
                return t, int(t.stride(1))
            tc = t.contiguous()
            return tc, heads * last_dim

        q_arg, sqt = _strided_view(q, key_dim)
        k_arg, skt = _strided_view(k, key_dim)
        v_arg, svt = _strided_view(v, value_dim)
        g_c = g.contiguous()
        b_c = beta.contiguous()
        perm_c = sorted_token_ids.contiguous()

        eq = torch.empty((1, total_tokens, heads, key_dim), device=device, dtype=q.dtype)
        ek = torch.empty((1, total_tokens, heads, key_dim), device=device, dtype=k.dtype)
        ev = torch.empty((1, total_tokens, heads, value_dim), device=device, dtype=v.dtype)
        eg = torch.empty((1, total_tokens, heads), device=device, dtype=g_c.dtype)
        eb = torch.empty((1, total_tokens, heads), device=device, dtype=b_c.dtype)
        q_rstd = torch.empty((total_tokens, heads), device=device, dtype=torch.float32)
        k_rstd = torch.empty((total_tokens, heads), device=device, dtype=torch.float32)

        bk = max(16, triton.next_power_of_2(key_dim))
        bv = max(16, triton.next_power_of_2(value_dim))
        block_n = 16
        _m1_pack_qkvgb_l2norm_fwd_kernel[(triton.cdiv(total_tokens, block_n), heads)](
            q_arg, k_arg, v_arg, g_c, b_c,
            eq, ek, ev, eg, eb,
            q_rstd, k_rstd,
            perm_c,
            total_tokens,
            sqt, skt, svt,
            1e-6,
            H=heads, K=key_dim, V=value_dim, BK=bk, BV=bv, BLOCK_N=block_n,
            num_warps=4,
        )

        compact_initial = None
        if initial_state is not None:
            if state_v_first:
                compact_initial = initial_state.permute(0, 2, 1, 4, 3).reshape(
                    batch * num_experts, heads, value_dim, key_dim,
                ).contiguous()
            else:
                compact_initial = initial_state.permute(0, 2, 1, 3, 4).reshape(
                    batch * num_experts, heads, key_dim, value_dim,
                ).contiguous()
            compact_initial = torch.cat(
                (compact_initial, compact_initial.new_zeros((1, *compact_initial.shape[1:]))), dim=0
            )

        g_cs, compact_o, A, compact_final, init_saved, g_input, _, _, _ = chunk_gated_delta_rule_fwd(
            q=eq,
            k=ek,
            v=ev,
            g=eg,
            beta=eb,
            scale=scale,
            initial_state=compact_initial,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens_pad,
            cp_context=None,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets_h,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
            return_intermediate_states=False,
            disable_recompute=False,
            use_graph=False,
        )
        out = _launch_m1_permute_v(compact_o.squeeze(0), inverse).reshape(batch, length, heads, value_dim).to(q.dtype)
        final_state = None
        if output_final_state and compact_final is not None:
            cf = compact_final[: batch * num_experts]
            if state_v_first:
                final_state = cf.reshape(batch, num_experts, heads, value_dim, key_dim).permute(0, 2, 1, 4, 3).contiguous()
            else:
                final_state = cf.reshape(batch, num_experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4).contiguous()

        has_init = init_saved is not None
        ctx.save_for_backward(
            eq, ek, ev, g_cs, eb, A, q_rstd, k_rstd,
            sorted_token_ids, inverse, cu_seqlens_pad, chunk_indices, chunk_offsets_h,
            init_saved if has_init else q.new_empty(0),
            g_input if g_input is not None else q.new_empty(0),
            A_log if A_log is not None else q.new_empty(0),
            dt_bias if dt_bias is not None else q.new_empty(0),
        )
        ctx.batch = batch
        ctx.length = length
        ctx.num_experts = num_experts
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        ctx.state_v_first = state_v_first
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.has_init = has_init
        ctx.has_A = A_log is not None
        ctx.has_dt = dt_bias is not None
        ctx.g_dtype = g.dtype
        ctx.b_dtype = beta.dtype
        return out, final_state

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None, grad_final: torch.Tensor | None):
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
        from fla.ops.common.chunk_o import chunk_bwd_dv_local
        from fla.ops.common.gate import chunk_gate_cumsum_bwd
        from fla.ops.gated_delta_rule.chunk_bwd_wy import chunk_gated_delta_rule_bwd_wy_dqkg
        from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy

        (
            eq, ek, ev, g_cs, eb, A, q_rstd, k_rstd,
            sorted_token_ids, inverse, cu_seqlens_pad, chunk_indices, chunk_offsets_h,
            saved_init, saved_g_in, saved_A, saved_dt,
        ) = ctx.saved_tensors
        batch = ctx.batch
        length = ctx.length
        num_experts = ctx.num_experts
        total_tokens = batch * length
        heads, key_dim = eq.shape[2], eq.shape[3]
        value_dim = ev.shape[3]
        initial_state = saved_init if ctx.has_init else None
        g_input = saved_g_in if ctx.use_gate_in_kernel else None
        A_log = saved_A if ctx.has_A else None
        dt_bias = saved_dt if ctx.has_dt else None

        if grad_out is not None:
            do_compact = _launch_m1_permute_v(
                grad_out.reshape(total_tokens, heads, value_dim), sorted_token_ids
            ).unsqueeze(0)
        else:
            do_compact = torch.zeros_like(ev)

        dht = None
        if grad_final is not None:
            if ctx.state_v_first:
                dht_real = grad_final.permute(0, 2, 1, 4, 3).reshape(
                    batch * num_experts, heads, value_dim, key_dim
                ).contiguous()
            else:
                dht_real = grad_final.permute(0, 2, 1, 3, 4).reshape(
                    batch * num_experts, heads, key_dim, value_dim
                ).contiguous()
            dht = torch.cat((dht_real, dht_real.new_zeros((1, *dht_real.shape[1:]))), dim=0)

        w, u = chunk_gated_delta_rule_fwd_wy(
            k=ek, v=ev, beta=eb, A=A, g=g_cs,
            cu_seqlens=cu_seqlens_pad, chunk_indices=chunk_indices,
        )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=ek, w=w, u=u, g=g_cs, initial_state=initial_state,
            output_final_state=False, chunk_size=ctx.chunk_size,
            state_v_first=ctx.state_v_first, cu_seqlens=cu_seqlens_pad,
            chunk_indices=chunk_indices, chunk_offsets=chunk_offsets_h,
        )
        dv = chunk_bwd_dv_local(
            q=eq, k=ek, do=do_compact, g=g_cs, scale=ctx.scale,
            cu_seqlens=cu_seqlens_pad, chunk_size=ctx.chunk_size,
            chunk_indices=chunk_indices,
        )
        dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
            q=eq, k=ek, w=w, do=do_compact, dv=dv, g=g_cs,
            h0=initial_state, dht=dht, scale=ctx.scale,
            state_v_first=ctx.state_v_first, cu_seqlens=cu_seqlens_pad,
            chunk_size=ctx.chunk_size, chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets_h,
        )
        d_eq, d_ek, d_ev, d_eb, d_eg = chunk_gated_delta_rule_bwd_wy_dqkg(
            q=eq, k=ek, v=ev, v_new=v_new, g=g_cs, beta=eb, A=A, h=h,
            do=do_compact, dh=dh, dv=dv, scale=ctx.scale,
            state_v_first=ctx.state_v_first, cu_seqlens=cu_seqlens_pad,
            chunk_size=ctx.chunk_size, chunk_indices=chunk_indices,
        )
        d_eg, dA_log, ddt_bias = chunk_gate_cumsum_bwd(
            dg=d_eg, g=g_input, A_log=A_log, dt_bias=dt_bias,
            chunk_size=ctx.chunk_size, cu_seqlens=cu_seqlens_pad,
            chunk_indices=chunk_indices, use_gate=ctx.use_gate_in_kernel,
        )

        dq = torch.empty((batch, length, heads, key_dim), device=eq.device, dtype=eq.dtype)
        dk = torch.empty((batch, length, heads, key_dim), device=ek.device, dtype=ek.dtype)
        dv_out = torch.empty((batch, length, heads, value_dim), device=ev.device, dtype=ev.dtype)
        dg = torch.empty((batch, length, heads), device=eq.device, dtype=ctx.g_dtype)
        db = torch.empty((batch, length, heads), device=eq.device, dtype=ctx.b_dtype)
        bk = max(16, triton.next_power_of_2(key_dim))
        bv = max(16, triton.next_power_of_2(value_dim))
        block_n = 16
        _m1_unpack_dqkvgb_l2norm_bwd_kernel[(triton.cdiv(total_tokens, block_n), heads)](
            d_eq.contiguous(), d_ek.contiguous(), d_ev.contiguous(),
            d_eg.contiguous(), d_eb.contiguous(),
            eq, ek, q_rstd, k_rstd,
            dq, dk, dv_out, dg, db,
            inverse.contiguous(),
            total_tokens,
            H=heads, K=key_dim, V=value_dim, BK=bk, BV=bv, BLOCK_N=block_n,
            num_warps=4,
        )
        d_init = None
        if ctx.has_init and dh0 is not None:
            dh0_real = dh0[: batch * num_experts]
            if ctx.state_v_first:
                d_init = dh0_real.reshape(batch, num_experts, heads, value_dim, key_dim).permute(0, 2, 1, 4, 3).contiguous()
            else:
                d_init = dh0_real.reshape(batch, num_experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4).contiguous()
        return (
            dq, dk, dv_out, dg, db,
            d_init,
            dA_log if ctx.use_gate_in_kernel else None,
            ddt_bias if (ctx.use_gate_in_kernel and ctx.has_dt) else None,
            None, None, None, None, None, None, None, None, None, None, None,
        )


def build_m1_write_plan(
    write_idx: torch.Tensor,
    num_experts: int,
    *,
    include_diagnostics: bool = True,
) -> dict[str, torch.Tensor | int]:
    """Build stable expert-major metadata with exactly one row per token."""
    if write_idx.ndim != 2 or write_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError("write_idx must have shape [B, T] and an integer dtype.")
    batch, length = write_idx.shape
    device = write_idx.device
    total_tokens = batch * length
    if write_idx.is_cuda and triton is not None:
        sorted_token_ids, inverse, stream_counts, cu_seqlens, _ = build_fast_write_permutation(
            write_idx, num_experts
        )
        result: dict[str, torch.Tensor | int] = {
            "sorted_token_ids": sorted_token_ids,
            "inverse": inverse,
            "stream_counts": stream_counts,
            "cu_seqlens": cu_seqlens,
            "write_rows": total_tokens,
            "metadata_backend": "triton_rank_table_zero_sort",
        }
        if include_diagnostics:
            stream_ids = (
                (torch.arange(batch, device=device, dtype=torch.int32)[:, None] * num_experts)
                + write_idx.to(torch.int32)
            ).reshape(-1)
            result["sorted_stream_ids"] = stream_ids.index_select(0, sorted_token_ids.long())
            result["nonempty_streams"] = int((stream_counts > 0).sum().item())
        return result

    token_ids = torch.arange(total_tokens, device=device, dtype=torch.long)
    batch_ids = token_ids // length
    stream_ids = batch_ids * num_experts + write_idx.reshape(-1).long()
    local_tokens = token_ids.remainder(length)
    sort_keys = stream_ids * length + local_tokens
    metadata_backend = "torch_stable_sort"
    sorted_keys, sorted_token_ids = torch.sort(sort_keys, stable=True)
    sorted_stream_ids = sorted_keys.div(length, rounding_mode="floor")
    stream_counts = torch.bincount(sorted_stream_ids, minlength=batch * num_experts).to(torch.int32)
    cu_seqlens = torch.cat((stream_counts.new_zeros(1), stream_counts.cumsum(0, dtype=torch.int32)))
    inverse = torch.empty(total_tokens, device=device, dtype=torch.int32)
    inverse.scatter_(0, sorted_token_ids, torch.arange(total_tokens, device=device, dtype=torch.int32))
    result = {
        "sorted_token_ids": sorted_token_ids,
        "inverse": inverse,
        "sorted_stream_ids": sorted_stream_ids.to(torch.int32),
        "stream_counts": stream_counts,
        "cu_seqlens": cu_seqlens,
        "write_rows": total_tokens,
        "metadata_backend": metadata_backend,
    }
    if include_diagnostics:
        result["nonempty_streams"] = int((stream_counts > 0).sum().item())
    return result


def chunk_state_moe_m1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    write_idx: torch.Tensor,
    read_idx: torch.Tensor | None = None,
    read_weight: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    num_experts: int | None = None,
    chunk_size: int = 64,
    return_metadata: bool = False,
    validate_routes: bool | None = None,
    state_v_first: bool = True,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
):
    """Run strict M1 through one official GDN varlen forward/backward."""
    if num_experts is None:
        num_experts = int(write_idx.max().item()) + 1
    if validate_routes is None:
        validate_routes = read_idx is not None
    if read_idx is not None:
        if read_idx.shape != (*write_idx.shape, 1):
            raise ValueError("M1 requires read_idx with shape [B, T, 1].")
        if validate_routes and not torch.equal(read_idx[..., 0], write_idx):
            raise ValueError("M1 requires read_idx[..., 0] == write_idx for every token.")
    if read_weight is not None and read_weight.shape != (*write_idx.shape, 1):
        raise ValueError("M1 read_weight must have shape [B, T, 1].")
    if validate_routes:
        _read_idx = write_idx.unsqueeze(-1) if read_idx is None else read_idx
        _read_weight = (
            torch.ones((*write_idx.shape, 1), device=q.device, dtype=torch.float32)
            if read_weight is None
            else read_weight
        )
        _validate_inputs(q, k, v, g, beta, write_idx, _read_idx, _read_weight, initial_state, num_experts)
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    plan = build_m1_write_plan(write_idx, num_experts, include_diagnostics=return_metadata)
    sorted_token_ids = plan["sorted_token_ids"]
    inverse = plan["inverse"]
    cu_seqlens = plan["cu_seqlens"]
    _, chunk_prefix, _, cu_seqlens_pad, chunk_indices, _ = prepare_chunk_indices_zero_sync(
        cu_seqlens, batch * length, chunk_size
    )
    if scale is None:
        scale = key_dim ** -0.5

    if q.is_cuda and triton is not None:
        chunk_offsets_h = chunk_prefix.to(torch.long)
        output, final_state = _FastM1ChunkFn.apply(
            q, k, v, g, beta,
            initial_state, A_log, dt_bias,
            sorted_token_ids, inverse, cu_seqlens_pad, chunk_indices, chunk_offsets_h,
            float(scale), int(chunk_size), bool(output_final_state),
            bool(state_v_first), bool(use_gate_in_kernel), int(num_experts),
        )
    else:
        q_flat = q.reshape(batch * length, heads, key_dim)
        k_flat = k.reshape(batch * length, heads, key_dim)
        v_flat = v.reshape(batch * length, heads, value_dim)
        g_flat = g.reshape(batch * length, heads)
        beta_flat = beta.reshape(batch * length, heads)
        event_q, event_k, event_v, event_g, event_beta = _M1PackQKVGBFn.apply(
            q_flat, k_flat, v_flat, g_flat, beta_flat, sorted_token_ids, inverse
        )
        compact_initial = None
        if initial_state is not None:
            if state_v_first:
                compact_initial = initial_state.permute(0, 2, 1, 4, 3).reshape(
                    batch * num_experts, heads, value_dim, key_dim,
                ).contiguous()
            else:
                compact_initial = initial_state.permute(0, 2, 1, 3, 4).reshape(
                    batch * num_experts, heads, key_dim, value_dim,
                ).contiguous()
            compact_initial = torch.cat(
                (compact_initial, compact_initial.new_zeros((1, *compact_initial.shape[1:]))), dim=0
            )
        compact_output, compact_final = chunk_gated_delta_rule(
            q=event_q, k=event_k, v=event_v, g=event_g, beta=event_beta,
            scale=scale, initial_state=compact_initial, output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log, dt_bias=dt_bias, state_v_first=state_v_first,
            cu_seqlens=cu_seqlens_pad, chunk_indices=chunk_indices,
            use_graph=False, chunk_size=chunk_size,
        )
        read_values = _M1UnpackOFn.apply(compact_output, sorted_token_ids, inverse)
        output = read_values.reshape(batch, length, heads, value_dim)
        final_state = None
        if output_final_state:
            compact_final = compact_final[: batch * num_experts]
            if state_v_first:
                final_state = compact_final.reshape(batch, num_experts, heads, value_dim, key_dim).permute(0, 2, 1, 4, 3).contiguous()
            else:
                final_state = compact_final.reshape(batch, num_experts, heads, key_dim, value_dim).permute(0, 2, 1, 3, 4).contiguous()

    if read_weight is not None:
        output = (output.float() * read_weight.float().unsqueeze(-1)).to(v.dtype)
    if not return_metadata:
        return output, final_state
    metadata = {
        **plan,
        "read_edges": batch * length,
        "candidate_rows": batch * length,
        "event_rows": batch * length,
        "metadata_bytes": sum(
            value.numel() * value.element_size()
            for value in plan.values()
            if isinstance(value, torch.Tensor)
        ),
    }
    return output, final_state, metadata


__all__ = ["build_m1_write_plan", "chunk_state_moe_m1"]
