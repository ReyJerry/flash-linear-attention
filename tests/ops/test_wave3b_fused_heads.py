import pytest
import torch
import torch.nn.functional as F

from fla.layers.state_moe_unified import UnifiedStateMoELayer
from fla.ops.state_moe.fused_router_gate import (
    fused_concat_heads,
    fused_dyn_score_top2_bwd,
    fused_dyn_score_top2_fwd,
    fused_split_qkvab_heads,
)


def _ref_split_qkvab_heads(
    qkv: torch.Tensor,
    a_raw: torch.Tensor,
    b_raw: torch.Tensor,
    *,
    num_shared_heads: int,
    num_heads: int,
    head_dim: int,
    head_v_dim: int,
    norm_shared_qk_beta: bool,
):
    batch, length, _ = qkv.shape
    key_dim = num_heads * head_dim
    value_dim = num_heads * head_v_dim
    q, k, v = torch.split(qkv, [key_dim, key_dim, value_dim], dim=-1)
    q = q.reshape(batch, length, num_heads, head_dim)
    k = k.reshape(batch, length, num_heads, head_dim)
    v = v.reshape(batch, length, num_heads, head_v_dim)
    hs = num_shared_heads
    q_s, k_s, v_s = q[:, :, :hs], k[:, :, :hs], v[:, :, :hs]
    a_s, b_s = a_raw[:, :, :hs], b_raw[:, :, :hs]
    if norm_shared_qk_beta:
        qf = q_s.float()
        kf = k_s.float()
        q_s = (qf * torch.rsqrt(qf.square().sum(dim=-1, keepdim=True) + 1e-6)).to(qkv.dtype)
        k_s = (kf * torch.rsqrt(kf.square().sum(dim=-1, keepdim=True) + 1e-6)).to(qkv.dtype)
        b_s = torch.sigmoid(b_s.float())
    q_r = q[:, :, hs:].contiguous()
    k_r = k[:, :, hs:].contiguous()
    v_r = v[:, :, hs:].contiguous()
    a_r = a_raw[:, :, hs:].contiguous()
    b_r = b_raw[:, :, hs:].contiguous()
    return q_s, k_s, v_s, a_s, b_s, q_r, k_r, v_r, a_r, b_r


@pytest.mark.parametrize("hs", [2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_split_qkvab_heads_parity(hs: int, dtype: torch.dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(42)
    B, T, H, K, V = 2, 129, 8, 64, 128
    qkv = torch.randn(B, T, 2 * H * K + H * V, device="cuda", dtype=dtype, requires_grad=True)
    a_raw = torch.randn(B, T, H, device="cuda", dtype=dtype, requires_grad=True)
    b_raw = torch.randn(B, T, H, device="cuda", dtype=dtype, requires_grad=True)

    qkv_r = qkv.detach().clone().requires_grad_(True)
    a_r = a_raw.detach().clone().requires_grad_(True)
    b_r = b_raw.detach().clone().requires_grad_(True)

    outs = fused_split_qkvab_heads(
        qkv, a_raw, b_raw,
        num_shared_heads=hs, num_heads=H, head_dim=K, head_v_dim=V,
        norm_shared_qk_beta=True,
    )
    refs = _ref_split_qkvab_heads(
        qkv_r, a_r, b_r,
        num_shared_heads=hs, num_heads=H, head_dim=K, head_v_dim=V,
        norm_shared_qk_beta=True,
    )

    atol = 2e-5 if dtype == torch.float32 else 2e-2
    for i, (o, r) in enumerate(zip(outs, refs)):
        assert o.dtype == r.dtype, f"output {i} dtype mismatch: {o.dtype} vs {r.dtype}"
        assert o.is_contiguous()
        diff = (o.float() - r.float()).abs().max().item()
        assert diff <= atol, f"output {i} max diff {diff} > {atol}"

    grads = [torch.randn_like(o) for o in outs]
    sum((o * g).sum() for o, g in zip(outs, grads)).backward()
    sum((r * g).sum() for r, g in zip(refs, grads)).backward()

    for name, g1, g2 in (("dqkv", qkv.grad, qkv_r.grad), ("da", a_raw.grad, a_r.grad), ("db", b_raw.grad, b_r.grad)):
        rel = (g1.float() - g2.float()).norm().item() / max(g2.float().norm().item(), 1e-8)
        assert rel <= (1e-4 if dtype == torch.float32 else 1e-2), f"{name} rel err {rel}"


@pytest.mark.parametrize("hs", [2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_concat_heads_parity(hs: int, dtype: torch.dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(7)
    B, T, H, V = 2, 131, 8, 128
    os_t = torch.randn(B, T, hs, V, device="cuda", dtype=dtype, requires_grad=True)
    or_t = torch.randn(B, T, H - hs, V, device="cuda", dtype=dtype, requires_grad=True)
    os_r = os_t.detach().clone().requires_grad_(True)
    or_r = or_t.detach().clone().requires_grad_(True)

    out = fused_concat_heads(os_t, or_t)
    ref = torch.cat((os_r, or_r), dim=2)
    assert torch.equal(out, ref)

    go = torch.randn_like(out)
    (out * go).sum().backward()
    (ref * go).sum().backward()
    assert torch.equal(os_t.grad, os_r.grad)
    assert torch.equal(or_t.grad, or_r.grad)


@pytest.mark.parametrize("arch_mode", ["s", "b", "d"])
@pytest.mark.parametrize("hs", [0, 2, 4])
def test_unified_layer_wave3b_bf16_fwd_bwd(arch_mode: str, hs: int):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(123)
    B, T, D = 2, 256, 1024
    layer = UnifiedStateMoELayer(
        hidden_size=D,
        num_heads=8,
        head_dim=64,
        expand_v=2.0,
        arch_mode=arch_mode,
        num_experts=16,
        read_topk=2,
        index_dim=4,
        chunk_size=64,
        refresh_interval=64,
        num_shared_heads=hs,
        rms_norm_dynamic=(arch_mode in ("b", "d")),
        write_gate_mode="softmax_calibrated",
        router_bias_mode="deadzone",
        router_logit_scale=4.0,
        layer_idx=0,
    ).cuda()
    x = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y, _, _ = layer(x)
    assert torch.isfinite(y).all()
    y.float().square().mean().backward()
    assert torch.isfinite(x.grad).all()
    for name, p in layer.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {arch_mode}/hs={hs}/{name}"
