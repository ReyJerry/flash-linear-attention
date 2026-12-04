# GDN chunk backward TileLang layout audit

## Scope

This audit starts from commit `47ec3e2985c259c37b315fa4d92f803dcb0da5f1` in an isolated worktree. The target shape is the StateMoE S 340M smoke shape `B=1, T=4096, H=8, K=64, V=128`, with BF16 activations and FP32 gate and transition accumulation.

No StateMoE S/B/D mathematics was changed, and no 1B-token job was started.

## Current call chain

The current commit dispatches the public GDN backward through

```text
chunk_gated_delta_rule
  -> ChunkGatedDeltaRuleFunction.backward
  -> chunk_gated_delta_rule_bwd
  -> chunk_gated_delta_rule_bwd_wy_dqkg
  -> chunk_gated_delta_rule_bwd_kernel_wy_dqkg
```

`chunk_gated_delta_rule_bwd_wy_dqkg` has no TileLang registration in this commit. On H20 its registry was empty in the synchronized run, so the public GDN backward does not compile `chunk_bwd_dqkwg_tilelang`.

The legacy TileLang entry point remains separately registered for `common.chunk_o.chunk_bwd_dqkwg`. It was exercised directly to distinguish a compiler problem in that kernel from the current GDN dispatcher.

## NiceData evidence

Environment was NiceData model `2102819`, organization `0`, H20 `sm90`, PyTorch `2.9.0+cu128`, Triton `3.5.0`, and TileLang `0.1.8`.

The relevant source files were synchronized from the audit worktree. Their local SHA-256 values were

```text
fla/ops/gated_delta_rule/chunk.py       ee3729738b44f651b39bba26e5684fce800c195811d82cef6d4af0fd4baa5bc1
fla/ops/gated_delta_rule/chunk_bwd.py   ac0d3dc0dd6c9cbd42dfcb4edc22fa4ead4aed8a106f7798ee8ed0d151b2a0ba
fla/ops/gated_delta_rule/chunk_bwd_wy.py 52993d0f387d12a909b49650ecdc69057c6828ebac09bfc525563292fb455fdd
fla/ops/common/backends/tilelang.py     dd87b178718f8bdc0f2327ef72fca87868e4fba29ac90b7f401a3cb3cc0ce55a
fla/ops/common/chunk_o.py               153539f98bc839204795c234a772860b2774853c6159c143242735c15c90e03b
```

### Public GDN comparison

Job `gdn-layout-repro-47ec3e29-r3` ran both flags at the target shape.

| `use_graph` | Forward | Backward | Result |
| --- | --- | --- | --- |
| `false` | finite BF16 output `[1,4096,8,128]` | passed, all tested gradients finite | current training path passed |
| `true` | finite BF16 output `[1,4096,8,128]` | `NotImplementedError: GDN graph mode supports the forward pass only.` | expected API limitation |

The reported cold forward times were 32.027 s and 26.764 s. They include first-use compilation and are not benchmark measurements.

### Direct TileLang comparison

Job `tilelang-bdq-repro-47ec3e29-r2` directly invoked `chunk_bwd_dqkwg_tilelang` with the same BF16 and shape parameters. It passed in 1.509 s, returned the expected gradient shapes, and all outputs were finite.

## Why the earlier smoke result is not a current-commit reproduction

The prior S smoke summary records code SHA `6c91ea33` and the NiceData workspace used for that job had an older `fla/ops/gated_delta_rule/chunk.py` and a package directory at `fla/ops/common/backends/tilelang/`. The synchronized `47ec3e29` source uses the refactored `chunk_bwd_wy_dqkg` path and a single `fla/ops/common/backends/tilelang.py` module. The stale package directory was removed before the direct TileLang check because Python would otherwise select it over the current module.

This environment mismatch explains why the historical smoke can report a TileLang backend compile failure while the exact target commit passes its public GDN backward. It does not prove that the historical legacy kernel was correct under every TileLang version.

## Decision

No source-level `b_dq` layout patch is applied. A patch based only on the historical error would be unsafe because the error does not reproduce on `47ec3e29`, the current public GDN backward does not select TileLang, and the direct current TileLang kernel passes the target shape.

The research can continue. The next S smoke must use an exact synchronized `47ec3e29` source tree and must verify that no legacy `fla/ops/common/backends/tilelang/` directory shadows the current module. `use_graph=False` is the viable training mode on this commit. `use_graph=True` remains forward-only and is not a backward workaround.

## Job records

```text
gdn-layout-repro-47ec3e29      failed before import because the remote package was incomplete
gdn-layout-repro-47ec3e29-r2   failed before import because the stale TileLang package shadowed the module
gdn-layout-repro-47ec3e29-r3   succeeded, public GDN comparison
tilelang-bdq-repro-47ec3e29    failed before kernel import because the stale package shadowed the module
tilelang-bdq-repro-47ec3e29-r2 succeeded, direct TileLang comparison
```
