# Phase 1 report

Phase 1 is partially complete. Formal aligned 250M-token points are available for ordinary GDN and Shared MoM. S now has a clean full-model BF16 smoke, while B and D remain outside the formal training matrix until their transition paths and unified backbone checks pass.

## Aligned formal point

| Variant | Code SHA | GPU setup | Actual batch tokens | Tokens | Train CE | Tok/s/GPU | Peak GiB/GPU | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| G ordinary GDN | `f45015b7` harness package | 2x8 H20 | 131,072 | 249,954,304 | 3.1290 | 19,230 | 17.50 | completed |
| M shared MoM | `fcf47213` | 2x8 H20 | 131,072 | 249,954,304 | 3.2052 | 22,330 | 19.68 | completed |
| S aligned static | `0bd8c414` | 1x8 H20 | 131,072 | 249,954,304 | 3.1952 | 7,810 | 12.06 | early observation; Validation CE 3.5462 |

Both runs used BF16 mixed precision with the GSA2 training harness, FineWeb-Edu streaming data, seed 3407, context 4096, and the same global batch token count. The raw sampled metrics and remote log paths are recorded under the corresponding `runs/` directories and in `EXPERIMENTS.csv` and `GPU_JOBS.csv`.

M is faster by approximately 16% at this point and uses approximately 12% more allocated memory. Its train CE is higher by 0.0762. This is an early screening point without validation CE, so it does not select a winner.

## S clean-source full-model smoke

The clean-source S run `s-static-clean-340M-bf16-20261204-r3` used code SHA `f70da819`, the synchronized FLA source manifest, the GatedDeltaNet-2-main pretrain entry, ShortConv enabled, BF16 mixed precision, 8 H20, and global batch `131,072` tokens. It completed 50 optimizer steps and `6,553,600` effective tokens with training CE `10.3748 -> 6.5753`. Peak allocation was `12.06 GiB/GPU` after converting the logged `12.94 GB`, and the final cumulative training throughput was `2,760 tok/s/GPU`. The raw `metrics.csv`, `config.yaml`, `summary.json`, and `source_manifest.json` are under `runs/s_static_clean_340M_bf16_shortconv_r3/`. Validation CE was not collected.

The first clean-source attempt is retained as an import-environment failure, and the second as a rendezvous cancellation. The successful run explicitly cleared NiceData's pre-set rendezvous variables and used `127.0.0.1`.

## Shared S/B/D backbone contract gate

Commit `37777cee` adds `StateMoEBackbone` and migrates S, B, and D aligned mode to the same q/k/v projection widths, causal ShortConv default, FP32 decay/beta parameterization, gated RMSNorm output path, residual scale field, and Xavier initialization entry. The clean-source H20 gate used `B=2,T=64,H=2,head_dim=16,value_dim=32` with ShortConv enabled. All three candidates produced BF16 q/k/v/output, FP32 decay/beta, and finite gradients. D retains `legacy_exact` as an explicit ablation mode. Route operator correctness and formal training remain separate gates. Raw evidence is under `runs/backbone_contract_h20_20261205/`, and the reproducible source audit is under `agent_audit/FAIRNESS_AUDIT.md`.

## Aligned S/B/D full-layer gate

After the shared `StateMoEBackbone` refactor and a head-shared write-gate broadcast fix, the clean-source H20 layer gate `state-moe-aligned-layer-h20-20261205-r2` passed S, B, and D aligned mode with ShortConv enabled. Each produced BF16 output and finite gradients. Peak allocation was `0.313 GiB` for S, `0.066 GiB` for B, and `0.068 GiB` for D at `B=1,T=64,H=2,head_dim=16,value_dim=32,E=4`. This validates the common layer contract. Candidate route operator correctness, long-sequence gate, and formal training remain separate. Raw evidence is under `runs/aligned_layer_gate_h20_20261205/`.

## Aligned S full-model smoke

The aligned S run `s-static-aligned-340M-bf16-20261205-r1` used the shared backbone contract, clean FLA source hashes, ShortConv, BF16 mixed precision, 8 H20, global batch `131,072` tokens, and 50 optimizer steps. It instantiated `374,509,568` parameters and completed `6,553,600` tokens with train CE `10.3739 -> 6.6259`. Peak allocation was `12.05 GiB/GPU`, and final cumulative throughput was `2,750 tok/s/GPU`. This confirms the aligned backbone reaches a full-model smoke. Validation CE was not collected. Raw metrics and source manifest are under `runs/s_static_aligned_340M_bf16_r1/`.

## Aligned S 250M early observation

The aligned S run `s-static-aligned-340M-bf16-20261205-r1` completed `249,954,304` effective tokens on 8 H20 with global batch `131,072`, 50M warmup, and the shared backbone contract. Final sampled train CE was `3.1952`, cumulative throughput was `7,810 tok/s/GPU`, peak allocation was `12.06 GiB/GPU`, and resource use was `8.995 GPU-hours`. The independent held-out validation at 4096 context measured CE `3.546224` over `32,768` valid tokens. This is the first aligned S early observation point and remains a single-seed result. Raw metrics and validation evidence are under `runs/s_static_aligned_340M_250M_8gpu_r1/`.

## Aligned B full-model smoke

The aligned B Boundary model completed 50 BF16 optimizer steps on 8 H20 with global batch `131,072` tokens. Train CE decreased from `10.3741` to `6.6378`, cumulative throughput was `1,060 tok/s/GPU`, peak allocation was `20.05 GiB/GPU`, and the model instantiated `374,687,936` parameters. Independent held-out Validation CE at context 4096 was `6.673019` over `32,768` valid tokens. This is a smoke point. The aligned B 250M extension remains conditional on dynamic route memory and diagnostics. Raw records are under `runs/b_boundary_aligned_340M_bf16_r1/`.

## Aligned B held-out validation

The aligned B Boundary smoke checkpoint was evaluated independently at context 4096 on the same held-out FineWeb-Edu `val_sampled` split. Eight batches contributed `32,768` valid tokens under BF16 forward. Token-weighted Validation CE was `6.673019` with PPL `790.78`. The smoke and validation evidence are under `runs/b_boundary_aligned_340M_bf16_r1/`.

## Aligned B route diagnostics

The aligned B 340M checkpoint was profiled on eight held-out validation batches. Read-weight entropy was `0.6931`, close to the uniform Top-2 maximum, while write routing was highly concentrated in several layers. The minimum active write-expert count was `1` among the 24 layers. This collapse is a model-quality blocker independent of B's operator throughput and must be diagnosed before a B 250M extension. Raw records are under `runs/b_boundary_aligned_route_diagnostics_20261205/`.

## G/M held-out validation

Historical G/M 250M checkpoints were independently evaluated on the fixed FineWeb-Edu `val_sampled` split at context `4096`. Both used eight batches and `32,768` valid tokens. G Validation CE was `3.398217` with PPL `29.91`, and M Validation CE was `3.479339` with PPL `32.44`. The validation source is the current clean FLA tree, while training SHAs remain `f45015b7` and `fcf47213`, so these values support provenance-aware comparison and retain a source-version caveat. Raw records are under `runs/gm_validation_ce_20261205/`.

## Aligned S held-out validation

The aligned S final checkpoint was evaluated independently on the fixed FineWeb-Edu `val_sampled` Parquet split at context `4096`. Eight batches contributed `32,768` valid tokens under BF16 forward. Token-weighted Validation CE was `6.66405` with PPL `783.72`. The validation job used the clean FLA import path and is recorded in `runs/s_static_aligned_340M_bf16_r1/validation_ce.json`.

## S route diagnostics

The aligned S 250M checkpoint was profiled on eight held-out validation batches. All 24 layers produced write/read distributions and finite gate statistics. Mean write gate was `0.5898`, mean read-weight entropy was `0.6376`, and every layer activated at least 8 of 16 write experts in the sampled tokens. The per-layer raw counts are under `runs/s_static_aligned_route_diagnostics_20261205/`.

## Current-code H20 candidate gate

The measurements below use NiceData `fla4`, one H20, `B=1,T=512,H=8,K=64,V=128,E=16,read_topk=2`, BF16 inputs and FP32 accumulation. S has both an operator-level GPU-native metadata benchmark and a layer-level measurement. B and D measurements are reported separately because their current paths have different transition organizations.

| Variant | Public code SHA | Path | Median seconds | Tokens/s | Peak allocated GiB | Gate status |
|---|---|---|---:|---:|---:|---|
| S independent static | `2cf2de8e` | GPU-native metadata plus official GDN chunkwise transition | 0.003656 | 140,049 | 0.041 | 12 tests passed; operator gate |
| B boundary dynamic | `99c19b63` | GPU-native metadata plus official FLA GDN WY/UT transition | 0.035761 | 14,317 | 0.065 | 12 tests passed; refresh/sort fusion pending |
| D exact projected | `74b21622` | transition-first PyTorch reference with compact metadata | 0.472192 | 1,084 | 1.383 | 9 tests passed; full transition Triton gate pending |

The measurements are operator or layer microbenchmarks and are not end-to-end 340M training throughput. The earlier 448 tok/s number was the stale PyTorch token-reference path. The current chunkwise results, raw benchmark CSV, test log, job IDs, and configuration are under `runs/b_boundary_chunkwise_h20/`.

S current GPU-native operator gate

| Variant | Code SHA | Metadata ms | Fwd+bwd ms | Tokens/s | Peak allocated GiB | Tests |
|---|---|---:|---:|---:|---:|---:|
| S independent static | `249b57d3` | 0.481 | 3.904 | 131,164 | 0.041 | 12 passed |

This S result includes the Triton route-key kernel, device sort/prefix inverse, sparse read gather, and official GDN chunkwise transition. It is an operator-level result and excludes 340M projections, output module, optimizer, and DDP. The raw record is under `runs/s_static_gpu_native_h20_bf16_t512/raw_results.json`.

The integrated main-branch recheck passed the debug layer test and measured `140,049 tok/s` fwd+bwd, `0.444 ms` metadata, and `0.041 GiB` peak allocated memory. The difference from the earlier 131,164 tok/s run is within this operator benchmark's run-to-run timing variation. The historical 340M FSDP smoke reached model construction, FineWeb streaming, NCCL registration, and the first backward launch before reporting a TileLang `b_dq` layout error. The independent audit at exact commit `47ec3e29` found that source path shadowing caused that result. On the exact source, public GDN `use_graph=False` backward and the direct TileLang kernel both passed. The clean-source full-model smoke now passes. The raw attempt summary is under `runs/s_static_340m_smoke_current/summary.json`, and the successful raw metrics are under `runs/s_static_clean_340M_bf16_shortconv_r3/`.

B fixed-route full-sequence dispatch

B now has a fixed-route optimization that batches explicit write/read metadata into one full-sequence expert-stream GDN dispatch. CPU semantic equivalence passed with output and final-state error `0`, reducing 12 window transition calls to 3 compact expert streams. The BF16 H20 correctness run at `B=1,T=129,H=8,K=64,V=128` had output error `4.88e-4`, final-state error `7.81e-3`, and gradient error `5.96e-8`. At `T=512`, fixed-route fwd+bwd reached `169,259 tok/s` with `0.048 GiB`, compared with `13,656 tok/s` and `0.065 GiB` for the windowed path. This is a fixed-metadata optimization. Dynamic boundary `read_idx/read_weight` generation still runs per refresh window, so B remains outside formal training readiness. Raw records are under `runs/b_boundary_full_sequence_h20/`.

D current transition-first gate

D passed 9 H20 tests, including GPU/reference compact write metadata equivalence, with BF16 output, FP32 state, and finite gradients. The integrated transition-first PyTorch reference measured `1,084 tok/s` at T=512 with `1.383 GiB` allocated memory. The result is recorded under `runs/d_exact_transition_first_h20/raw_results.json`. The full transition Triton formal gate remains pending.

D streamed projected State history

D commit `43d8c199` replaces the full `[batch, expert, rank, head, key, value]` event-State materialization with projected index-channel snapshots and a second compact transition pass that gathers only selected Top-k full states. The direct BF16 H20 correctness run passed finite output, State, gradients, and metadata, with FP32 reference forward/state error `0` and backward max error `1.16e-10`. At `B=1,T=512,H=8,K=64,V=128,E=16,index_dim=4,read_topk=2`, transition-first fwd+bwd measured `502.96 tok/s`, `1.324 GiB`, and `6.4x` State-history reduction. The formal Triton gate remains false because the transition and backward are still PyTorch. Raw evidence is under `runs/d_exact_streaming_state_history_20261205/`.

B3 dynamic boundary route repair

B3 repaired the batch/expert compact stream ordering and checkpoint backward path exposed by B2. The clean-source CPU gate passed 15 tests with exact output, final state, read weights, and causal boundary metadata. On H20 BF16 at `B=1,T=2048,H=8,K=64,V=128,E=16,refresh=64`, the full sparse read path reached `40,534.75 tok/s` fwd+bwd versus `10,699.40 tok/s` for refresh-window execution, a `3.79x` speedup. Full-sequence boundary checkpoint allocation was `8.71 GiB`, so the dynamic fused-scan formal gate remains pending. Raw records are under `runs/b3_dynamic_boundary_route_h20_t2048/`.

B3 index-only boundary checkpoint optimization

B3 now retains only the projected index channels in the batched boundary metadata used for dynamic routing. The clean-source CPU semantics remained exact across 15 tests. At T=2048 on H20 BF16, full sparse read reached `47,291 tok/s` with `0.721 GiB` allocated and `0.943 GiB` reserved. The prior full-sequence checkpoint allocation was `8.71 GiB`. This materially reduces B's memory blocker, while the dynamic fused-scan formal gate and longer-sequence validation remain pending. Raw records are under `runs/b3_index_checkpoint_h20_20261205/`.

B3 T4096 long-sequence checkpoint gate

The B3 index-only checkpoint path was extended to `T=4096` on H20 BF16. Full sparse read fwd+bwd reached `50,020.78 tok/s`, with `1.376 GiB` allocated and `1.867 GiB` reserved. This validates the projected-index checkpoint memory organization at the target training context. The dynamic fused-scan formal gate remains pending. Raw records are under `runs/b3_index_checkpoint_h20_t4096_20261205/`.

B3 T8192 long-sequence checkpoint gate

The index-only dynamic Boundary checkpoint path passes T8192 H20 BF16. Full sparse read fwd+bwd reached `51,403.81 tok/s`, with `2.686 GiB` allocated and `3.674 GiB` reserved. The projected checkpoint memory scales predictably from T4096. The dynamic fused-scan formal gate remains pending. Raw records are under `runs/b3_index_checkpoint_h20_t8192_20261205/`.

D2 Triton transition-forward gate

D2 adds a Triton compact expert-major transition scan with FP32 state accumulation and selected-state readout. The authoritative two-chunk H20 run `d2-triton-transition-gate-20261205-r8` passed BF16 output, state, metadata, and gradient finiteness. Against the FP32 accumulation reference, the loss difference was `2.16e-7`, with maximum gradient differences below `7.45e-9`. At `T=512`, the Triton-forward/reference-backward path reached `685.04 tok/s` at `1.335 GiB`, compared with `520.98 tok/s` for the PyTorch transition-first path. The Triton transition-forward gate is true. The fused Triton backward gate remains false, so D is not formal-training ready. Raw records are under `runs/d2_triton_transition_h20_20261205/`.

B2 dynamic route attempt

The B2 clean-source test run passed 13 tests and failed two semantic checks. The compact write stream produced a different batch/expert `cu_seqlens` ordering than the reference, and checkpoint backward gradients differed by up to `0.0233`. The uncommitted B2 changes were reverted and the fixed-route B evidence remains authoritative. Raw failure records are under `runs/b2_dynamic_route_tests_20261205/`.

S also passed a corrected BF16 autocast layer gate at `T=4096` with short convolution disabled. Output and gradients remained finite, output dtype was BF16, peak allocated memory was `0.441 GiB`, and write/read route gradient norms were `2.10e-5` and `4.65e-6`. The earlier full FSDP smoke used a shadowed backend source tree. The exact-source audit passed the public GDN backward, and the subsequent clean-source 8-GPU smoke passed.

## Candidate readiness

- G has a formal BF16 baseline and a completed aligned 250M point.
- M has a formal BF16 chunkwise bring-up and a completed aligned 250M point. Its implementation delegates transitions and backward to official GDN chunkwise code.
- S has a GPU-native route-key and compact metadata path with an integrated operator-level fwd+bwd measurement of 140,049 tok/s at T=512. Its clean-source 8-GPU smoke now passes 50 BF16 optimizer steps with ShortConv enabled. Device sort remains in the path, and formal screening still requires unified backbone/provenance review and held-out Validation CE.
- B has an official FLA GDN chunkwise transition and backward path with GPU-native compact write/read metadata. B3 passes long-sequence memory gates through T8192, and aligned B full-model smoke/Validation CE also pass. The 250M extension remains pending route diagnostics and cost review.
- The integrated GPU-native B recheck passed 12/12 H20 tests. The fixed-route full-sequence recheck is recorded separately from the original windowed benchmark, and the formal gate remains pending for dynamic boundary route generation.
- D has a streamed projected-State candidate plus a D2 Triton transition-forward path. The T512 forward/reference-backward benchmark is 685 tok/s, while fused Triton backward remains unimplemented and D has not entered the 340M training matrix.

## Decision status

No final architecture decision is made. S has cleared the full-model smoke gate. The next formal gates are B dynamic checkpoint-memory validation, D fused-backward validation, unified S/B/D backbone comparison, aligned held-out Validation CE, and a decision whether any candidate merits extension. No 1B or 3B run is started in this partial report.
