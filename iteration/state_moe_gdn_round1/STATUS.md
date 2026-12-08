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

The current Goal and seven technical guidance files were read in full and their SHA-256 values are recorded in `REFERENCE_PORT_MAP.md`. The current branch remains on the pushed research line. New M1, M2, B, D, G, and shared-kernel changes are recorded as separate convergence evidence and have not been used to relabel historical checkpoints.

## Candidate status

- G: the reproducible warmed G64 full-model FineWeb entry now has a fixed 8-H20 topology, global batch 131072, cold/JIT separated from steady state, P50 0.506457s, P90 0.511819s, 258,801.68 global tok/s, and 8.0576 GiB max-rank allocated memory. Aligned 250M and required 1,048,576-token validation remain pending.
- M: historical checkpoint is M2, with Write Top-1 / Read Top-2 and no selected write gate. Current M1 base profile is 0.746 G64 at P50 0.679083s, while the loss-free EMA bias profile is 0.672 G64 at P50 0.754013s. The bias probe passes the 25M route guardrail but has a higher final loss and measurable update overhead. M2 remains about 0.653 G64. M1 quality/efficiency selection, M2 route diagnostics, and aligned 250M validation remain pending.
- S: historical aligned 250M evidence exists, but 12/24 layers have `E_eff < 2` and 9/24 have `p_max >= .90`. Softmax_top1 FineWeb smoke is about 0.53 G64 warm throughput. S is reopened and not selected.
- B: the latest current-source dynamic DDP/no-checkpoint profile is P50 2.327s, 56,318 tok/s, 25.074 GiB, and 0.218 G64. The optimized index scan and metadata reuse have correctness evidence, while direct low-dimensional index adjoint, production backward, route-health evolution, and common G64 e2e ratio remain open.
- D: buffered aligned full-model BF16 smoke passes with reentrant layer checkpointing at P50 128.557s, 1,019.6 tok/s, 8.726 GiB, and 0.00394 G64. The fused selected-state readout passes H20 parity, D2 BF16 parity, and causal tests, lowering memory to 6.748 GiB in the full model while slowing P50 to 132.883s. One-step route health has write E_eff min 14.28 and dynamic/static score ratio about 0.0006. Full production backward, route evolution, and competitive efficiency remain open.
- Kernel convergence: source-backed SSE, SDM, PHBA, and FLA reading is recorded in `REFERENCE_PORT_MAP.md`. Current H20 raw records and rejected tuning attempts are included in the ledgers. M1, S, B, and D remain partial until their production backward, route-health, aligned quality, and efficiency gates are complete.
- S owner-major update: commit `9f509980` fixes sentinel-first `ReadPlan` bucket ordering. Normalized BF16 H20 T512/T2048/T4096 owner-tile forward parity passes with edge relative RMS below `8.7e-8`. Fused BV64 owner-major VJP parity passes all seven gradient outputs. The stable warmup-3/measure-7 exact candidate reaches P50 `7.730s`, P90 `13.441s`, and `16,956.2` global tok/s, improving median throughput while retaining unresolved step-tail variance and remaining below the G64 efficiency target.

## Latest refinements

- Added `analysis/aggregate_route_diagnostics.py` and `REFINEMENT_ROUTE_SUMMARY.csv`.
- Added `REFINEMENT_ACCEPTANCE.csv` with blank fields where strict evidence is absent.
- Added M2 coupled write/read routing and selected write gate with historical behavior flags.
- Added D selected-state `rank=-1` mask, saved selected IDs, and actual Triton-path regression tests.
- Added a reversible S/B `softmax_top1` write-gate calibration. H20 core, route-only, and S real-shape full-mixer probes passed, while trained route-health validation is pending.
- Added raw evidence directories for G control provenance, M route audit, D causal patch, and current H20 regressions.
- Added current D full-model, D route-health, fused-readout parity, fused-readout full-model, M1 metadata optimization, and rejected launch-tuning raw records with source SHA and GPU job identity.

## Next gates

1. B direct low-dimensional index adjoint and production backward.
2. Aligned M2 sequence-level route diagnostics and warmed profile.
3. D compact full backward and algorithmic readout/route optimization.
4. Route calibration training probes followed by S/B/M route rechecks.
5. Strict same-topology G64 and candidate end-to-end profiles with stable measurement windows.
6. New aligned 250M runs only after all applicable gates pass.

Missing measurements stay blank. No historical result is silently converted into a strict Refinement PASS.
