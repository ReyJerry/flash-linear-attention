# Phase 1 report

Phase 1 is partially complete. Formal aligned 250M-token points are available for ordinary GDN and Shared MoM. S, B, and D have BF16 correctness/prototype H20 evidence and remain outside the formal training matrix until their chunkwise Triton paths pass the performance gate.

## Aligned formal point

| Variant | Code SHA | GPU setup | Actual batch tokens | Tokens | Train CE | Tok/s/GPU | Peak GiB/GPU | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| G ordinary GDN | `f45015b7` harness package | 2x8 H20 | 131,072 | 249,954,304 | 3.1290 | 19,230 | 17.50 | completed |
| M shared MoM | `fcf47213` | 2x8 H20 | 131,072 | 249,954,304 | 3.2052 | 22,330 | 19.68 | completed |

Both runs used BF16 mixed precision with the GSA2 training harness, FineWeb-Edu streaming data, seed 3407, context 4096, and the same global batch token count. The raw sampled metrics and remote log paths are recorded under the corresponding `runs/` directories and in `EXPERIMENTS.csv` and `GPU_JOBS.csv`.

M is faster by approximately 16% at this point and uses approximately 12% more allocated memory. Its train CE is higher by 0.0762. This is an early screening point without validation CE, so it does not select a winner.

## Candidate readiness

- G has a formal BF16 baseline and a completed aligned 250M point.
- M has a formal BF16 chunkwise bring-up and a completed aligned 250M point. Its implementation delegates transitions and backward to official GDN chunkwise code.
- S has a chunk-checkpoint/recompute correctness path and a prototype H20 fwd+bwd measurement of approximately 922 tok/s at T=512. It has no fused Triton candidate yet.
- B has a boundary checkpoint/recompute correctness path and a prototype H20 fwd+bwd measurement of approximately 605 tok/s at T=512. It has no fused Triton candidate yet.
- D has an exact projected-state checkpoint/recompute correctness path and a prototype H20 fwd+bwd measurement of approximately 520 tok/s at T=512. It has no fused Triton candidate yet.

## Decision status

No final architecture decision is made. The next formal gate is a true BF16 chunkwise/Triton performance path for S, B, or D, followed by aligned validation CE and a decision whether M merits extension. No 1B or 3B run is started in this partial report.
