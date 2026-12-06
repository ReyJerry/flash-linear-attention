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
- Kernel convergence report: `iteration/state_moe_gdn_round1/KERNEL_CONVERGENCE_REPORT.md`
- Reference port map: `iteration/state_moe_gdn_round1/REFERENCE_PORT_MAP.md`

## Guidance and code state

The current Goal and seven technical guidance files were read in full and their SHA-256 values are recorded in `docs/REFINEMENT_GUIDANCE_SHA256SUMS.txt`. The branch was clean at `60b4f7d6` at the start of this refinement review. New M1, M2, B, D, G, and shared-kernel changes are recorded as separate convergence evidence and have not been used to relabel historical checkpoints.

## Candidate status

- G: the reproducible warmed G64 full-model FineWeb entry now has a fixed 8-H20 topology, global batch 131072, cold/JIT separated from steady state, P50 0.506457s, P90 0.511819s, 258,801.68 global tok/s, and 8.0576 GiB max-rank allocated memory. Aligned 250M and required 1,048,576-token validation remain pending.
- M: historical checkpoint is M2, with Write Top-1 / Read Top-2 and no selected write gate. Coupled M2 now has real FineWeb 8-GPU smoke evidence at about 0.63 G64 warm throughput. Sequence-level route diagnostics, efficiency optimization, and aligned 250M validation remain pending.
- S: historical aligned 250M evidence exists, but 12/24 layers have `E_eff < 2` and 9/24 have `p_max >= .90`. Softmax_top1 FineWeb smoke is about 0.53 G64 warm throughput. S is reopened and not selected.
- B: the optimized index-only scan now guards empty expert streams, removes the event-by-boundary nested loop, and bounds work by the longest compact stream. Normalized H20 correctness is max abs `1.27e-7`, warm operator P50 improved `16.74x`, and an 8-GPU 24-layer T4096 BF16 stack completed five DDP steps without illegal memory at `6.67s/step` and `6.926 GiB`. This closes the known stack-safety failure. The full 340M FineWeb harness, fused backward, route health, and common G64 e2e ratio remain open.
- D: D2 transition-forward H20 evidence exists. The selected-state rank=-1 causal regression now passes on H20 after the mask patch. The custom backward now fixes saved selected IDs and the actual fused/compact backward gate remains pending.
- Kernel convergence: source-backed SSE, SDM, PHBA, and FLA reading is recorded in `REFERENCE_PORT_MAP.md`. M1 has a strict varlen operator/layer profile. S has a shared-plan/readout bridge under integration, and B has a write-first boundary-index prototype under integration. Both remain partial until H20 correctness, raw profiling, and production backward evidence are integrated.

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
