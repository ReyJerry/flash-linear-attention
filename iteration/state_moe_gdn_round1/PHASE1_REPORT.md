# Phase 1 report

Phase 1 is partially complete. Formal aligned 250M-token points are available for ordinary GDN and Shared MoM. S, B, and D now have current-code BF16 H20 measurements, while B and D remain reference paths and all three remain outside the formal training matrix until the full candidate gates pass.

## Aligned formal point

| Variant | Code SHA | GPU setup | Actual batch tokens | Tokens | Train CE | Tok/s/GPU | Peak GiB/GPU | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| G ordinary GDN | `f45015b7` harness package | 2x8 H20 | 131,072 | 249,954,304 | 3.1290 | 19,230 | 17.50 | completed |
| M shared MoM | `fcf47213` | 2x8 H20 | 131,072 | 249,954,304 | 3.2052 | 22,330 | 19.68 | completed |

Both runs used BF16 mixed precision with the GSA2 training harness, FineWeb-Edu streaming data, seed 3407, context 4096, and the same global batch token count. The raw sampled metrics and remote log paths are recorded under the corresponding `runs/` directories and in `EXPERIMENTS.csv` and `GPU_JOBS.csv`.

M is faster by approximately 16% at this point and uses approximately 12% more allocated memory. Its train CE is higher by 0.0762. This is an early screening point without validation CE, so it does not select a winner.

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

The integrated main-branch recheck passed the debug layer test and measured `140,049 tok/s` fwd+bwd, `0.444 ms` metadata, and `0.041 GiB` peak allocated memory. The difference from the earlier 131,164 tok/s run is within this operator benchmark's run-to-run timing variation. The historical 340M FSDP smoke reached model construction, FineWeb streaming, NCCL registration, and the first backward launch before reporting a TileLang `b_dq` layout error. The independent audit at exact commit `47ec3e29` found that source path shadowing caused that result. On the exact source, public GDN `use_graph=False` backward and the direct TileLang kernel both passed. A fresh full FSDP smoke with exact source synchronization remains pending. The raw attempt summary is under `runs/s_static_340m_smoke_current/summary.json`.

D current transition-first gate

D passed 9 H20 tests, including GPU/reference compact write metadata equivalence, with BF16 output, FP32 state, and finite gradients. The integrated transition-first PyTorch reference measured `1,084 tok/s` at T=512 with `1.383 GiB` allocated memory. The result is recorded under `runs/d_exact_transition_first_h20/raw_results.json`. The full transition Triton formal gate remains pending.

S also passed a corrected BF16 autocast layer gate at `T=4096` with short convolution disabled. Output and gradients remained finite, output dtype was BF16, peak allocated memory was `0.441 GiB`, and write/read route gradient norms were `2.10e-5` and `4.65e-6`. The earlier full FSDP smoke used a shadowed backend source tree. The exact-source audit passed the public GDN backward, and a fresh full smoke with clean source synchronization remains pending.

## Candidate readiness

- G has a formal BF16 baseline and a completed aligned 250M point.
- M has a formal BF16 chunkwise bring-up and a completed aligned 250M point. Its implementation delegates transitions and backward to official GDN chunkwise code.
- S has a GPU-native route-key and compact metadata path with an integrated operator-level fwd+bwd measurement of 140,049 tok/s at T=512. Device sort remains in the path, and the result does not establish end-to-end 340M training readiness. The exact-source GDN backend audit passed, while the full FSDP smoke remains to be rerun without stale backend shadowing.
- B has an official FLA GDN chunkwise transition and backward path with GPU-native compact write/read metadata. Twelve BF16 H20 tests pass, while refresh-loop and global sort fusion remain pending, so B has not entered the 340M training matrix.
- The integrated GPU-native B recheck passed 12/12 H20 tests. At T=512 it measured `0.434 ms` metadata, `14,317 tok/s` fwd+bwd, and `0.065 GiB` peak allocated memory. The refresh loop and global sort are still outside a fused kernel, so the formal gate remains pending.
- D has an integrated transition-first reference measurement of 1,084 tok/s at T=512 and a fixed-capacity GPU metadata candidate. The full transition still has no fused Triton implementation.

## Decision status

No final architecture decision is made. The next formal gate is a true BF16 chunkwise/Triton performance path for S, B, or D, followed by aligned validation CE and a decision whether M merits extension. No 1B or 3B run is started in this partial report.
