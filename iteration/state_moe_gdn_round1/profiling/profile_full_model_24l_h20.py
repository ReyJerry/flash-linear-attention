#!/usr/bin/env python3
"""Profile 1 full 24-layer step (4 microbatches x T4096) for g64, m1, s, b, d on 1 H20."""

from __future__ import annotations

import time
import torch
from fla.layers.state_moe_unified import build_unified_model, step_router_bias
from iteration.state_moe_gdn_round1.profiling.unified_train_eval import build_optimizer


def profile_candidate(cand: str):
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    model = build_unified_model(cand).to(device=device, dtype=torch.bfloat16)
    opt = build_optimizer(model, lr=3e-4, weight_decay=0.1)
    inp = torch.randint(0, 32000, (1, 4096), device=device)

    def one_step():
        opt.zero_grad(set_to_none=True)
        for _ in range(4):
            out = model(input_ids=inp, labels=inp, use_cache=False)
            (out.loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step_router_bias(model, distributed=False)

    for _ in range(3):
        one_step()
    torch.cuda.synchronize()

    # Time 5 steps cleanly
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        one_step()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    med_ms = sorted(ts)[2]

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    ) as prof:
        one_step()
        torch.cuda.synchronize()

    avgs = prof.key_averages()
    total_cuda = sum(e.self_device_time_total for e in avgs) / 1000.0
    total_cpu = sum(e.self_cpu_time_total for e in avgs) / 1000.0
    print(f"\n================ {cand} | wall_med={med_ms:.1f}ms | sum_cuda={total_cuda:.1f}ms | sum_cpu={total_cpu:.1f}ms ================", flush=True)
    print("--- TOP 12 BY SELF CPU TIME ---", flush=True)
    for e in sorted(avgs, key=lambda x: x.self_cpu_time_total, reverse=True)[:12]:
        print(f"  cpu={e.self_cpu_time_total/1000:6.2f}ms  cuda={e.self_device_time_total/1000:6.2f}ms  x{e.count:5d}  {e.key[:80]}", flush=True)
    print("--- TOP 12 BY SELF CUDA TIME ---", flush=True)
    for e in sorted(avgs, key=lambda x: x.self_device_time_total, reverse=True)[:12]:
        print(f"  cuda={e.self_device_time_total/1000:6.2f}ms  cpu={e.self_cpu_time_total/1000:6.2f}ms  x{e.count:5d}  {e.key[:80]}", flush=True)
    del model, opt
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for c in ("g64", "m1", "s", "b", "d"):
        profile_candidate(c)
