# State MoE GDN Round 1 status

## Current state

- Phase: Round 1 Refinement, active
- Branch: `research/state_moe_gdn_round1`
- Repository: `ReyJerry/flash-linear-attention`
- NiceData model: `2102819` (`fla4`), organization `0`
- Scope: 340M-class, 4K context, BF16 mixed precision, aligned 250M-token comparison only
- Scaling runs: 1B, 3B, 5B and larger model expansion are paused
- Historical `ROUND1_REPORT.md`: retained as prior-round evidence
- Current acceptance: `iteration/state_moe_gdn_round1/REFINEMENT_ACCEPTANCE.csv`
- Current report: `iteration/state_moe_gdn_round1/REFINEMENT_REPORT.md`

## Guidance and code state

The five required guidance files were read in full and their SHA-256 values are recorded in `docs/REFINEMENT_GUIDANCE_SHA256SUMS.txt`. The branch was clean at `60b4f7d6` at the start of this refinement review. New M, B, and D changes are recorded as separate refinement evidence and have not been used to relabel historical checkpoints.

## Candidate status

- G: historical 250M control plus a new 8-GPU FineWeb G64 smoke at global batch 131072. Warm throughput is about 251k tok/s/GPU-aggregate, while aligned 250M and required 1,048,576-token validation remain pending.
- M: historical checkpoint is M2, with Write Top-1 / Read Top-2 and no selected write gate. Coupled M2 now has real FineWeb 8-GPU smoke evidence at about 0.63 G64 warm throughput. Sequence-level route diagnostics, efficiency optimization, and aligned 250M validation remain pending.
- S: historical aligned 250M evidence exists, but 12/24 layers have `E_eff < 2` and 9/24 have `p_max >= .90`. Softmax_top1 FineWeb smoke is about 0.53 G64 warm throughput. S is reopened and not selected.
- B: B3 index-only checkpoints pass operator memory/throughput stress through T8192. The H20 P0 audit found missing public-path cross-window gradients because the caller forced `use_checkpoint=False`. The caller and no-grad reference branch are fixed. The opt-in index-only full-model attempt is currently disabled after a CUDA illegal-memory failure before step 1. The isolated CUDA-only H20 comparison now passes exactly. The normalized T4096 operator is finite but only about 0.000665 of the same-shape G64 operator rate, so the current B path is performance-blocked before training. Full pytest still has environment-related failures, while route concentration and the true low-dimensional scan remain unresolved.
- D: D2 transition-forward H20 evidence exists. The selected-state rank=-1 causal regression now passes on H20 after the mask patch. The custom backward now fixes saved selected IDs and the actual fused/compact backward gate remains pending.

## Latest refinements

- Added `analysis/aggregate_route_diagnostics.py` and `REFINEMENT_ROUTE_SUMMARY.csv`.
- Added `REFINEMENT_ACCEPTANCE.csv` with blank fields where strict evidence is absent.
- Added M2 coupled write/read routing and selected write gate with historical behavior flags.
- Added D selected-state `rank=-1` mask, saved selected IDs, and actual Triton-path regression tests.
- Added a reversible S/B `softmax_top1` write-gate calibration. H20 core, route-only, and S real-shape full-mixer probes passed, while trained route-health validation is pending.
- Added raw evidence directories for G control provenance, M route audit, D causal patch, and current H20 regressions.

## Next gates

1. B full-layer/e2e profile and true low-dimensional scan after the real-shape operator pass.
2. Aligned M2 sequence-level route diagnostics and warmed profile.
3. D fused compact backward and T4096 production profile.
4. Route calibration training probe, followed by S/B/M route rechecks.
5. Strict same-topology G64 and candidate end-to-end profiles.
6. New aligned 250M runs only after all applicable gates pass.

Missing measurements stay blank. No historical result is silently converted into a strict Refinement PASS.
