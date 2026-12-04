# Agent T audit of State MoE recurrent path

Date: 2026-12-04

Scope: `fla/ops/state_moe/recurrent.py`, `fla/layers/state_moe.py`, and the current compact benchmark. This audit is isolated to Agent T files. No shared State MoE source file or shared report was edited.

The guidance snapshot hashes in the current worktree match the local guidance files.

```text
TRAINING_AND_DECISION.md  a8a3d5cb96e4f4b6daedbe266c5d664889177137b76d025f29439ee84192f61d
ARCHITECTURE_AND_TRITON.md 1250d6712cdcf7628c17aff72962113830da70aa7eb31d7371dba9d10629112d
GOAL.md eb0d4d453940ef3f46ce2c38a9d7b84fe5697a8c9362d7f483cbac8d1857fa8e
```

## Read-weight gradient race

The race is real and deterministic at the address-analysis level.

- `recurrent.py:773` allocates `dread_weight` as `[B,T,Kr]`.
- `_state_moe_compact_bwd_kernel` derives `tile_v` from `pid` at `recurrent.py:431` and `head` at `recurrent.py:435`.
- The write at `recurrent.py:516-518` addresses only batch, token, and read slot. It omits both head and value-tile coordinates.
- The launch grid at `recurrent.py:779` contains `B*H*E*ceil(V/16)` programs. For each matching read event, one expert program per `(head,value_tile)` reaches the write. The current layer shares `read_weight` across heads at `state_moe.py:71-74`, so these contributions must be reduced into one gradient per `(B,T,Kr)`.
- The write is `tl.store`, with no `tl.atomic_add`. Therefore writers overwrite one another. The correct gradient is the sum of all head and value-tile partials.

For `H=2`, `V=128`, and `BV=16`, the independent audit probe reports 16 writers for one destination. A single destination cannot retain the required sum. The H20 reproduction script is `agent_t/verify_dread_weight.py`. It compares the current autograd result against `state_moe_recurrent_ref` with a nonzero initial state in the read experts and a distinct upstream tensor.

The same comparison was executed in NiceData model `2102819` on Pod `mpi-1917639778-launcher` with 8 NVIDIA H20 GPUs. The remote operator file has SHA-256 `96917ea82ede1a3d5330abafb78907229a7dabf3c8c774d9cef6e9ee58874213`. With `B=1,T=5,H=2,K=64,V=128,E=4,Kr=2`, the run returned exit code 0 but `allclose=false` and maximum absolute `read_weight.grad` error `25.318275451660156`. The actual and reference gradients were respectively `[[[0.723566,-2.049819],[4.497487,2.000152],[-0.297923,-3.398906],[10.032721,0.655233],[-2.631131,0.092320]]]` and `[[[7.538346,10.590444],[-0.608614,11.081425],[-20.521252,-0.396838],[-15.285555,7.150692],[-20.938313,7.499018]]]`. This is direct H20 evidence of the missing head/value-tile reduction.

The preferred patch plan is to allocate a float32 partial buffer with shape `[B,T,H,Kr,NV]`, add head and value-tile strides to the backward kernel, write one unique partial per program, and reduce `sum(dim=(2,4))` after the kernel. This keeps the reduction explicit and avoids a heavily contended, order-dependent atomic update. A direct atomic reduction is a fallback for a measured short-lived path, with determinism and performance recorded separately.

## Other findings

- `recurrent.py:449-453` loads the final state and initializes the reverse adjoint in FP64. `recurrent.py:539` reconstructs the prior state by dividing by `alpha`. This is the unstable reverse-state reconstruction described in the guidance and is outside the BF16 formal-training contract. The forward state is accumulated in FP32, but the formal backward still takes the prohibited FP64 path.
- `state_moe.py:70` applies hard `argmax` to Write Top-1. The write router receives no continuous gradient through the selected expert index. The read router has a continuous path through the selected read weights at `state_moe.py:71-74`, but that does not repair the write-router path.
- `state_moe.py:43-44` constructs q/k depthwise convolutions with `hidden_size` channels. The preceding projections at `state_moe.py:36-37` emit `key_dim` channels. The dimensions only agree when `hidden_size == num_heads * head_dim`. The default constructor has `hidden_size` unconstrained, so the normal short-convolution path can fail for a valid model shape. The ordinary GDN layer sizes these convolutions from `self.key_dim` at `gated_deltanet.py:170-181`.
- The layer leaves q/k normalization, decay gate, beta gate, and read softmax in the incoming dtype at `state_moe.py:64-74`. The formal BF16 contract permits FP32 accumulation and gate calculations, so an explicit BF16 mixed-precision path needs separate verification. The current operator converts recurrent state and arithmetic to FP32 in forward, then converts `read_values` and the final output back to the value dtype at `recurrent.py:684` and `recurrent.py:737`.
- Initialization and stability settings are not yet a fair GDN comparison. `state_moe.py:24`, `state_moe.py:32`, and `state_moe.py:81` expose a default residual scale of `1.0`, while the recorded stable harness used residual scales of `0.1` and the FP64 backward path according to `STATUS.md:54-55`. StateMoE has no explicit initialization pass for `route_keys`, q/k/v projections, or the a/b gate projections. Its gate offsets are fixed at `-4.0` in `state_moe.py:73`, whereas ordinary GDN initializes `A_log` and `dt_bias` from documented decay ranges at `gated_deltanet.py:154-166` and passes them through the chunk operator at `gated_deltanet.py:302-317`. These choices require a matched initialization and residual-scale protocol before loss comparisons.
- The state layout itself is internally consistent for the current head-shared API. The public initial state contract is `[B,H,E,K,V]` at `recurrent.py:585-586`, and the Triton address uses batch, head, expert, key, and value strides at `recurrent.py:236-241`. The current API does not support head-specific route metadata because `write_idx` is `[B,T]` and `read_idx` is `[B,T,Kr]` at `recurrent.py:577-582`. That matches the head-shared router in the current layer and should remain explicit in later kernels.

The forward causal contract is currently observable in a small H20 check saved as `agent_t/verify_forward_semantics.py`. For `B=1,T=16,H=2,K=64,V=128,E=4,Kr=2`, splitting the sequence at token 8 and carrying `final_state` into the second call produced maximum output error `2.384185791015625e-06` and final-state error `3.814697265625e-06`. Adding large perturbations to q/k/v at tokens 8 through 15 changed the first eight outputs by `0.0`. This supports the current write-then-read ordering and state carry behavior. It does not validate a chunkwise Triton training implementation because the current operator remains an expert-major recurrent loop and has no chunk-size parameter or chunkwise backward.

The current tests do not cover this multi-head, multi-value-tile case. `tests/ops/test_state_moe.py:74-94` uses `H=1` and `V=5`, which gives one value tile at `BV=16`. That shape cannot expose the head/value-tile write collision.

## Benchmark realism

`benchmarks/ops/benchmark_state_moe.py:43-83` measures compact forward only and records `backward_path=reference_bringup`. It excludes the custom backward that dominates the formal training path. The benchmark uses unnormalized random q/k at `benchmark_state_moe.py:25-27`, while the layer normalizes q/k at `state_moe.py:64-65`. It uses float32 read weights at `benchmark_state_moe.py:34`, while the layer's softmax inherits the input dtype at `state_moe.py:74`. It uses a fixed balanced route pattern at `benchmark_state_moe.py:30-33` and does not cover skewed or empty experts. The sampled decay `g ~ -0.1` and beta distribution also differ from the layer's `-softplus(a-4)` and `sigmoid(b-4)` at `state_moe.py:73`.

The current forward benchmark is valid as an operator-only compact-forward measurement when labeled with those conditions. It is insufficient as a formal BF16 training comparison until it includes real q/k normalization, route distributions, complete forward plus backward, and the baseline projections or an explicitly matched operator-only baseline.

## Evidence commands

```bash
python3 iteration/state_moe_gdn_round1/agent_t/audit_state_moe.py --strict
python3 iteration/state_moe_gdn_round1/agent_t/verify_dread_weight.py
python3 iteration/state_moe_gdn_round1/agent_t/verify_forward_semantics.py
```

On the current local machine the second command reports a CUDA skip because no GPU is installed. It is intended for the NiceData H20 Pod. The first command is independent of CUDA and reports the exact static collision evidence.

## Status

No shared source fix was applied in this worktree. The disjoint tests and scripts make the race and the related formal-training blockers reproducible. The next implementation should apply the partial-buffer reduction, then rerun the H20 gradient comparison with `H>=2` and `V>=128` before any performance or training claim.
