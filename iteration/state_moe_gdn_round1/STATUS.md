# State MoE GDN Round 1 status

## Current state

- Phase: Round 1 architecture decision checkpoint
- Research branch: `research/state_moe_gdn_round1`
- Upstream baseline: `de713d5bfddf1d7835258d259e63f75c19059f89`
- Repository: `ReyJerry/flash-linear-attention`
- Target model resource: NiceData model `2102819`, organization `0`
- Guidance snapshot: `docs/GUIDANCE_SHA256SUMS.txt`
- Results: compact State MoE forward/backward passed small-shape numerical checks and H20 benchmarks are recorded below; S also passed a clean 8-GPU BF16 full-model smoke

## Completed

- Created the branch from the fetched official FLA `main` commit.
- Recorded the three local guidance document SHA-256 values.
- Added a shared S/B/D backbone contract and passed a clean-source BF16 H20 gate for q/k/v, ShortConv, FP32 decay/beta, output gate/norm, residual scale, and finite gradients. Route operators remain separate gates.
- The aligned S/B/D full-layer H20 gate passed after fixing head-shared write-gate broadcasting. S/B/D output and gradients were BF16/finite with ShortConv enabled. Raw evidence is under `runs/aligned_layer_gate_h20_20261205/`.
- Created the public experiment-recording layout without copying training data, weights, or private logs.
- Implemented compact expert-major write/read event dispatch without a dense State history.
- Implemented a reverse compact-event Triton backward with partial-buffer reductions instead of cross-value-tile atomics.
- Added a shared-projection static State MoE layer wrapper and a 374,288,384-parameter GSA2 harness configuration.

## In progress

- Validate D2 Triton-forward/reference-backward integration and continue toward a fused backward gate.
- Reduce B3 full-sequence boundary checkpoint memory and validate the dynamic fused-scan gate.
- Align S/B/D backbone, initialization, ShortConv, route budget, and provenance before formal screening.
- Preserve the selected S implementation and evidence for the next scaling round.
- Keep B/D out of long training until their remaining routing/backward gates are resolved.
- Keep the 1B-token phase paused in this Round 1 task.

## Gates before long training

1. FP32 reference and gradient checks for each implemented State MoE path.
2. BF16 numerical checks and causal/sequence-boundary checks.
3. Warmed H20 forward/backward benchmark with explicit peak-memory and launch accounting.
4. Smoke training with a decreasing standard next-token CE.

## Evidence policy

Every run must have a unique run ID, code commit SHA, configuration, seed, effective token count, raw metrics, resource record, and an explicit terminal status. Missing measurements remain blank and are not inferred.

## Verified evidence

- Earlier BF16 H20 reference gates at `B=1,T=512,H=8,K=64,V=128,E=16,Kr=2` measured 55,744 tok/s for the S layer, 448 tok/s for the B token-reference path, and 258 tok/s for the D checkpoint reference. These historical microbenchmarks are retained for comparison and are not end-to-end 340M training throughput.
- S also passed a BF16 `T=4096` layer gate with short convolution enabled. The result was finite at `102.8 tok/s`, `0.520 GiB` peak allocated memory, with finite nonzero route-key gradients.
- S's GPU-native metadata path passed 12 BF16 H20 tests and the integrated main-branch recheck measured `140,049 tok/s` for operator fwd+bwd at T=512 with `0.041 GiB` peak allocated memory. The benchmark remains operator-level and device sort is still the main metadata cost.
- The historical 340M S smoke instantiated 374,312,960 parameters, read 140 FineWeb shards, registered 8 NCCL processes, and reached the official GDN backward launch. Its TileLang `b_dq` error came from an older shadowed backend source tree. The exact-source audit at commit `47ec3e29` passed public GDN `use_graph=False` backward and a direct TileLang kernel. A clean full FSDP smoke now passes 50 optimizer steps with ShortConv enabled. The attempt history is under `runs/s_static_340m_smoke_current/summary.json`, and raw metrics are under `runs/s_static_clean_340M_bf16_shortconv_r3/`.
- D's integrated transition-first path passed 9 BF16 H20 tests, including GPU/reference compact write metadata equivalence, and measured `1,084 tok/s` at T=512 with `1.383 GiB` peak allocated memory. The full transition remains outside the Triton formal gate.
- D's streaming transition-first commit `43d8c199` removes full event State history, keeps projected index-channel snapshots, and gathers only selected Top-k full states in a second compact pass. Direct BF16 H20 correctness passed with finite output/state/grads; T=512 fwd+bwd measured `502.96 tok/s` at `1.324 GiB`, with a `6.4x` reduction from the full event-state buffer. The full transition remains PyTorch and `triton_formal_gate=false`. Raw evidence is under `runs/d_exact_streaming_state_history_20261205/`.
- The first S retry is retained as a failed record because its remote launch used the pre-fix q/k/v dtype path. It is excluded from current-code evidence.
- B chunkwise increment `c5ce5f90` uses GPU-resident expert-stream metadata and official FLA GDN WY/UT transition/backward inside each refresh window. The BF16 H20 test job passed 11 tests. Current warmed forward/backward measurements are `9,872 tok/s` at `T=512` with `0.129 GiB` allocated and `10,254 tok/s` at `T=2048` with `0.239 GiB` allocated. The final fused Boundary formal gate remains pending because compact dispatch and refresh control are still PyTorch. Raw records are under `runs/b_boundary_chunkwise_h20/`.
- B's integrated GPU-native metadata recheck passed 12/12 BF16 H20 tests and measured `14,317 tok/s` fwd+bwd at T=512 with `0.065 GiB` allocated. Refresh-loop and sort fusion remain pending. Raw records are under `runs/b_boundary_gpu_native_h20/`.
- B fixed-route full-sequence dispatch passed CPU semantic equivalence and BF16 H20 correctness. At T=512 it measured `169,259 tok/s` fwd+bwd and `0.048 GiB` allocated, compared with `13,656 tok/s` for the refresh-window path. The raw records are under `runs/b_boundary_full_sequence_h20/`. Dynamic boundary routing remains on the windowed path and is excluded from formal readiness.
- B2 dynamic routing was tested against the clean source tree. Thirteen tests passed and two failed. The failed cases were batch/expert `cu_seqlens` ordering and checkpoint backward gradient mismatch with max absolute difference `0.0233`. The uncommitted B2 code was reverted. Raw failure evidence is under `runs/b2_dynamic_route_tests_20261205/`.
- B3 repaired the dynamic boundary stream ordering and checkpoint backward path. Clean-source CPU semantics passed 15 tests with exact output, final state, and read weights. At T=2048 on H20 BF16, full sparse read reached `40,534.75 tok/s` versus `10,699.40 tok/s` for refresh-window execution. The formal fused-scan gate remains pending because full-sequence boundary checkpoint memory reached `8.71 GiB`. Raw evidence is under `runs/b3_dynamic_boundary_route_h20_t2048/`.
- B3 index-only boundary checkpoints preserve the 15-test CPU semantics while reducing T2048 full-sequence peak allocation from `8.71 GiB` to `0.721 GiB`. H20 BF16 full sparse read reaches `47,291 tok/s`. The dynamic fused-scan gate remains pending for longer-sequence validation. Raw evidence is under `runs/b3_index_checkpoint_h20_20261205/`.
- B3 index-only checkpoints also pass T4096 H20 BF16. Full sparse read reaches `50,020.78 tok/s` with `1.376 GiB` allocated and `1.867 GiB` reserved. The dynamic fused-scan gate remains pending, while the memory path is now within the H20 budget. Raw evidence is under `runs/b3_index_checkpoint_h20_t4096_20261205/`.
- B3 index-only checkpoints also pass T8192 H20 BF16. Full sparse read reaches `51,403.81 tok/s` with `2.686 GiB` allocated and `3.674 GiB` reserved. Memory scales predictably with sequence length, while the dynamic fused-scan formal gate remains pending. Raw evidence is under `runs/b3_index_checkpoint_h20_t8192_20261205/`.
- The shared backbone contract gate `backbone_contract_h20_20261205` passed for S/B/D on clean-source H20. All three produced BF16 q/k/v/output, FP32 decay/beta, and finite gradients with ShortConv enabled. Raw evidence is under `runs/backbone_contract_h20_20261205/`.
- D2 adds a Triton compact expert-major transition forward and selected-state readout. The authoritative two-chunk BF16 H20 gate passed with finite output/state/grads and reference gradient max error `7.45e-9`. At T=512, Triton-forward/reference-backward reached `685.04 tok/s` and `1.335 GiB`, versus `520.98 tok/s` for the PyTorch transition-first path. Fused Triton backward remains false. Raw evidence is under `runs/d2_triton_transition_h20_20261205/`.

- H20 compact forward, BF16, `B=1,H=8,K=64,V=128,E=16,Kr=2` reached 1.54M tokens/s at `T=4096` including metadata construction and final-state retention. Peak allocated memory was 0.114 GiB for the operator-only benchmark.
- The same operator's fwd+bwd reached 0.332M tokens/s at `T=2048`, with 0.142 GiB peak allocated memory.
- FP32 small-shape forward error was at most `1.91e-6` and final-state error at most `5.72e-6` against the reference recurrence.
- Small-shape gradients for q, k, v, g, beta, and read weights matched the reference with maximum absolute error below `5e-7`.
- A single State MoE layer at `T=4096` in BF16 had finite output and finite gradients.
- The 340M harness model instantiated with 374,288,384 parameters and completed a 64-token forward/backward smoke.
- FineWeb-Edu streaming reached the first optimizer step with CE `10.3737` before the subsequent non-finite-loss gate stopped the run.
- A same-backbone ordinary GDN depth audit at 12 and 24 layers had finite gradients under the same mixed-precision setup.
- The ordinary GDN 340M FineWeb control completed 10 optimizer steps with train CE decreasing from `10.3748` to `9.0913`.

## Latest S full-model smoke

- NiceData job `s-static-clean-340m-bf16-20261204-r3` used clean FLA source hashes, the GatedDeltaNet-2-main pretrain entry, `use_graph=False`, ShortConv, BF16 mixed precision, 8 H20, global batch 131,072 tokens, and 50 optimizer steps.
- Training CE decreased from `10.3748` to `6.5753` over `6,553,600` effective tokens. The final cumulative training throughput was `2,760 tok/s/GPU`, peak allocation was `12.94 GB` (`12.06 GiB`) per GPU, and no non-finite loss occurred.
- Raw metrics, configuration, and source manifest are under `runs/s_static_clean_340M_bf16_shortconv_r3/`. Validation CE was not run in this smoke and remains blank.
- The aligned backbone S smoke `s-static-aligned-340m-bf16-20261205-r1` completed 50 BF16 optimizer steps and `6,553,600` tokens with CE `10.3739 -> 6.6259`, `2,750 tok/s/GPU` cumulative throughput, `12.05 GiB/GPU`, and `374,509,568` total parameters. Independent held-out Validation CE is `6.66405` over `32,768` valid tokens. Raw records are under `runs/s_static_aligned_340M_bf16_r1/`.

## Blockers

- The 340M State MoE stack is finite through 24 layers after FP64 reverse adjoints and explicit harness residual scales of `0.1` for the StateMoE output and block residual branches.
- The stable single-GPU FineWeb smoke completed 10 optimizer steps with CE decreasing from `10.3753` to `9.8122`. An 8-GPU DDP launch and data split worked. With learning rate `1e-4`, CE reached `9.7643` at step 22 before a non-finite optimizer update. The FP64 reverse path measured `0.329M tok/s` at operator-only `T=2048`, versus approximately `1.27–1.30M tok/s` for ordinary GDN chunk, and needs a performance decision before long training.

