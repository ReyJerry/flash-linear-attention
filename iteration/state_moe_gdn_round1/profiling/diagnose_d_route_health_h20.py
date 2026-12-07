#!/usr/bin/env python3
"""Collect a one-step BF16 H20 route-health snapshot for the D candidate."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F


REPO = Path(__file__).resolve().parents[3]
PROFILE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(PROFILE_DIR))

from benchmark_d_aligned_full_model_h20 import DBackbone  # noqa: E402
from benchmark_m1_kernel_convergence_h20 import load_fineweb_batches  # noqa: E402
from fla.ops.state_moe.exact import _exact_triton_route_metadata  # noqa: E402


def _entropy_effective(counts: torch.Tensor) -> float:
    probabilities = counts.float()
    probabilities = probabilities / probabilities.sum().clamp_min(1.0)
    active = probabilities > 0
    return float((-(probabilities[active] * probabilities[active].log()).sum()).exp().item())


@torch.no_grad()
def route_snapshot(model: DBackbone, input_ids: torch.Tensor) -> dict[str, object]:
    hidden_states = model.embed_tokens(input_ids)
    layers: list[dict[str, float | int]] = []
    for layer_index, block in enumerate(model.layers):
        normalized = block.attn_norm(hidden_states)
        q, k, v = block.attn.project_qkv(normalized)
        log_decay, beta = block.attn.compute_decay_beta(normalized)
        metadata = _exact_triton_route_metadata(
            q,
            k,
            v,
            log_decay,
            beta,
            block.attn.address,
            block.attn.index_proj,
            block.attn.gamma,
            read_topk=2,
            index_dim=4,
            chunk_size=64,
            scale=None,
            normalize_qk=True,
            normalize_address=True,
            norm_eps=1e-6,
            tie_break_epsilon=1e-7,
            initial_state=None,
            differentiable_scores=False,
        )
        write_idx = metadata.write_expert.reshape(-1).long()
        write_counts = torch.bincount(write_idx, minlength=16)
        read_idx = metadata.read_expert.reshape(-1, 2).long()
        read_weights = metadata.read_weight.reshape(-1, 2).float()
        read_counts = torch.bincount(read_idx.reshape(-1), minlength=16)
        write_share = write_counts.float() / write_counts.sum().clamp_min(1)
        overlap = (read_idx == write_idx[:, None]).any(dim=-1).float().mean()
        read_entropy = -(read_weights.clamp_min(1e-8) * read_weights.clamp_min(1e-8).log()).sum(dim=-1).mean()
        static_abs = metadata.static_read_scores.float().abs().mean()
        dynamic_abs = metadata.dynamic_read_scores.float().abs().mean()
        layers.append({
            "layer": layer_index,
            "active_write_experts": int((write_counts > 0).sum().item()),
            "effective_write_experts": _entropy_effective(write_counts),
            "max_write_share": float(write_share.max().item()),
            "effective_read_experts": _entropy_effective(read_counts),
            "read_write_overlap": float(overlap.item()),
            "read_weight_entropy_nats": float(read_entropy.item()),
            "dynamic_to_static_abs_ratio": float((dynamic_abs / static_abs.clamp_min(1e-8)).item()),
            "write_gate_mean": float(metadata.write_gate.float().mean().item()),
            "effective_beta_mean": float(beta.float().mean().item()),
            "log_decay_mean": float(log_decay.float().mean().item()),
        })
        output = block.attn(normalized, use_checkpoint=True)
        hidden_states = hidden_states + output
        hidden_states = hidden_states + block.mlp(block.mlp_norm(hidden_states))
    effective_write = [float(layer["effective_write_experts"]) for layer in layers]
    max_share = [float(layer["max_write_share"]) for layer in layers]
    return {
        "scope": "one local optimizer-step D smoke followed by no-grad production route snapshot",
        "layers": layers,
        "summary": {
            "effective_write_experts_min": min(effective_write),
            "effective_write_experts_median": sorted(effective_write)[len(effective_write) // 2],
            "effective_write_experts_max": max(effective_write),
            "max_write_share_max": max(max_share),
            "layers_with_effective_write_experts_below_2": sum(value < 2.0 for value in effective_write),
            "mean_read_write_overlap": sum(float(layer["read_write_overlap"]) for layer in layers) / len(layers),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--data-root", default="/mnt/cephfs/akseli/fineweb-edu/sample/100BT")
    parser.add_argument("--tokenizer-root", default="/mnt/cephfs/akseli/tokenizer/TinyLlama_v1.1")
    parser.add_argument("--parquet", default="000_00000.parquet")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("D route-health smoke requires CUDA")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    torch.manual_seed(3407)
    torch.cuda.manual_seed_all(3407)
    batches, data_meta = load_fineweb_batches(
        parquet_path=Path(args.data_root) / args.parquet,
        tokenizer_root=Path(args.tokenizer_root),
        row_start=0,
        sequence_count=4,
        seq_len=4096,
        batch_size=1,
        device=device,
    )
    model = DBackbone().to(device=device, dtype=torch.bfloat16).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    optimizer.zero_grad(set_to_none=True)
    start = time.perf_counter()
    for batch in batches:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(batch)
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1)) / len(batches)
        loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    step_seconds = time.perf_counter() - start
    result = {
        "run_id": f"refine_d_route_health_h20_{args.source_sha[:8]}",
        "status": "passed_d_route_health_smoke",
        "formal_training": False,
        "source_sha": args.source_sha,
        "device": torch.cuda.get_device_name(0),
        "precision": "BF16 activations and I/O with FP32 gate/decay/state accumulation",
        "shape": {"hidden_size": 1024, "layers": 24, "sequence_length": 4096, "heads": 8, "key_dim": 64, "value_dim": 128, "experts": 16, "read_topk": 2, "index_dim": 4, "chunk_size": 64},
        "data": data_meta,
        "optimizer_step_seconds": step_seconds,
        "loss_last": float(loss.detach().item() * len(batches)),
        "route_health": route_snapshot(model, batches[0]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"run_id": result["run_id"], "status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
