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

The measurements below use NiceData `fla4`, one H20, `B=1,T=512,H=8,K=64,V=128,E=16,read_topk=2`, BF16 inputs and FP32 accumulation. They measure forward plus backward after one warmup. S measures the integrated `StateMoEStatic` layer through the official GDN chunkwise transition with short convolution disabled. B and D measure their current PyTorch checkpoint/recompute reference operators.

| Variant | Public code SHA | Path | Median seconds | Tokens/s | Peak allocated GiB | Gate status |
|---|---|---|---:|---:|---:|---|
| S independent static | `60f92f03` | `StateMoEStatic -> chunk_state_moe_mom` | 0.009185 | 55,744 | 0.119 | BF16 H20 pass |
| B boundary dynamic | `60f92f03` | boundary checkpoint reference | 1.142192 | 448 | 0.418 | BF16 H20 pass |
| D exact projected | `60f92f03` | exact projected checkpoint reference | 1.983997 | 258 | 0.434 | BF16 H20 pass |

The measurements are operator or layer microbenchmarks and are not end-to-end 340M training throughput. The raw JSONL, job IDs, and the earlier stale-code failure are under `runs/sbd_current_h20_bf16_t512/`.

S also passed a separate long-sequence layer gate at `T=4096` with short convolution enabled. The BF16 forward/backward remained finite, measured `102.8 tok/s`, used `0.520 GiB` peak allocated memory, and produced nonzero finite write-route and read-route gradient norms of `5.60e-6` and `4.83e-7`.

## Candidate readiness

- G has a formal BF16 baseline and a completed aligned 250M point.
- M has a formal BF16 chunkwise bring-up and a completed aligned 250M point. Its implementation delegates transitions and backward to official GDN chunkwise code.
- S has a current integrated chunkwise layer measurement at 55,744 tok/s at T=512. Its route metadata and sparse dispatch remain PyTorch code, so this is not a fused State MoE Triton result.
- B has a current boundary reference measurement at 448 tok/s at T=512. It has no fused Triton candidate.
- D has a current exact projected reference measurement at 258 tok/s at T=512. It has no fused Triton candidate.

## Decision status

No final architecture decision is made. The next formal gate is a true BF16 chunkwise/Triton performance path for S, B, or D, followed by aligned validation CE and a decision whether M merits extension. No 1B or 3B run is started in this partial report.
