# Phase 0 report

Phase 0 is not complete. The compact event-stream operator and its reverse backward are implemented and numerically checked on the NiceData H20 environment.

## Environment

- NiceData model `2102819`, organization `0`
- Allocation verified from `/etc/mpi/hostfile` as four Pods with eight H20 GPUs each
- PyTorch `2.9.0+cu128`, CUDA `12.8`, Triton `3.5.0`
- FineWeb-Edu root is represented in public configurations by `FINEWEB_EDU_ROOT`
- Upstream FLA baseline commit `de713d5bfddf1d7835258d259e63f75c19059f89`

## Implementation

The operator stores one compact write update per original token and processes expert-major write/read events in a merged causal stream. It does not materialize a dense time-by-expert State history. The reverse kernel starts from one final State bank, scans the same compact event stream in reverse, stores partial q/k/router gradients in fixed buffers, and reduces those buffers after the kernel.

The current layer wrapper is the static shared-address variant. It uses shared Q/K/V projections, head-shared normalized route addresses, hard Write Top-1, Read Top-2, independent delta updates, and weak initial decay/beta gates. Its public default remains `residual_scale=1.0`. The temporary 340M harness uses a separately recorded residual-scale value.

## Numerical gates

| Check | Result |
|---|---|
| FP32 forward against reference | max abs `1.91e-6` |
| FP32 final State against reference | max abs `5.72e-6` |
| q/k/v/g/beta/read-weight backward | max abs below `5e-7` |
| non-divisible shape and E=16 BF16 forward | passed with recorded BF16 tolerance |
| single-layer BF16 `T=4096` finite gradients | passed |
| deep 340M State MoE mixed-precision gradient | passed after FP64 reverse adjoints and explicit residual scales |

## H20 benchmarks

The forward benchmark includes compact metadata construction, event dispatch, sparse readout, output aggregation, and final-State retention. The fwd+bwd benchmark includes the custom autograd path and partial-buffer reductions. It excludes transformer projections, MLP, optimizer, data loading, and DDP communication.

| Variant | T | Median seconds | Tokens/s | Peak allocated GiB |
|---|---:|---:|---:|---:|
| State MoE compact forward | 1024 | 0.000993 | 1,030,845 | 0.0313 |
| State MoE compact forward | 2048 | 0.001523 | 1,344,524 | 0.0587 |
| State MoE compact forward | 4096 | 0.002657 | 1,541,435 | 0.1136 |
| State MoE compact fwd+bwd | 512 | 0.002079 | 246,252 | 0.0384 |
| State MoE compact fwd+bwd | 1024 | 0.003332 | 307,288 | 0.0728 |
| State MoE compact fwd+bwd | 2048 | 0.006175 | 331,682 | 0.1418 |

The ordinary FLA GDN chunk reference measured approximately 1.27–1.30M tokens/s for fwd+bwd at `T=2048` in the same legacy image environment. The FP64 reverse StateMoE measurement was `0.329M tokens/s` at the same shape, with `0.142 GiB` peak allocated memory. This comparison is a kernel-level reference and does not include transformer projections or DDP. State MoE backward is currently about four times slower at the tested shape, so the 90% end-to-end target is not met.

## Parallel candidate bring-up

- G `9b6a6c2a` plus manifest `0215da7b` provides BF16 official GDN chunk benchmark cases for `dk=64` and `dk=128`, with a 340M training manifest.
- M `95110a68` provides a shared-MoM compact correctness path that delegates transitions and backward to official GDN chunkwise code. NiceData BF16 bring-up reported output max error `0.00195`, State max error `0.00719`, and gradient max error `0.0064`.
- S `ffafaeda` provides independent static routing with chunk checkpoint/recompute and BF16 FP32 accumulation. NiceData reported six correctness tests passed. Triton fusion and full benchmark remain pending.
- B `aad36d94` provides boundary checkpoints and token-level dynamic routing with separate refresh interval and kernel tile size. Direct H20 BF16 correctness passed for a non-divisible sequence. Its current path is PyTorch checkpoint/recompute and is not formal training-ready.
- D `9f57c104` provides exact projected-state routing with compact metadata, checkpoint/recompute, scalar projected-state score, and BF16 finite gradients. Direct H20 BF16 correctness passed for a non-divisible sequence. Triton fusion and full benchmark remain pending.
- T `542a2513` independently verified causal forward behavior and found the shared `dread_weight` race. Main commit `f3d4bb23` fixes it with head/value-tile partial reduction.

## Training bring-up

The public branch contains the operator and layer smoke tests. The temporary GSA2 harness instantiated the 374M model and completed a random-token forward/backward smoke. The StateMoE 340M run completed a 10-step FineWeb smoke with train CE moving from `10.3753` to `9.8122`. The stable harness used StateMoE residual scale `0.1`, block residual scale `0.1`, weak initial decay/beta gates, and FP64 reverse adjoints. The FP64 path is retained as a diagnostic stability record only; the current public recurrent prototype and all formal candidate work use BF16 with FP32 accumulation. The ordinary GDN control completed the same data and optimizer smoke. Its 32-GPU control completed 20 steps at global batch 131,072 tokens, CE `10.3746 → 7.7288`, 2.62M tokens total, peak 9.60 GiB/GPU, and 139.8 seconds wall time. These are smoke observations, not architecture rankings.

No architecture ranking or loss-based selection is made from these results.

