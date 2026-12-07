# Round 1 Refinement requirement audit

Date: 2026-12-05 Asia/Shanghai  
Branch: `research/state_moe_gdn_round1`

This audit records the current evidence against the active Refinement Goal. It does not promote any candidate to PASS.

| Requirement | Current evidence | Status | Remaining proof |
|---|---|---|---|
| Read five guidance files and record SHA-256 | `docs/REFINEMENT_GUIDANCE_SHA256SUMS.txt` | PASS | None for document provenance |
| Preserve branch and historical report | branch is `research/state_moe_gdn_round1`, historical `ROUND1_REPORT.md` retained | PASS | None |
| BF16 formal precision with FP32 accumulation | G/M/S/B/D source and H20 records | PARTIAL | Formal candidate training paths still incomplete for B/D |
| G control | Historical 250M control, current G64 T4096 operator control, and `runs/refine_g64_fineweb_warm_entry_20261206/raw_results.json` | PARTIAL_CURRENT_WARM_CONTROL | The 8x H20 warmed denominator is now recorded with cold/JIT, P50/P90, max-rank memory, FineWeb file metadata, and source provenance. The >=1,048,576-token validation and aligned refinement run remain open |
| M2 definition and continuous write gate | Coupled M2 source, small and real-shape H20 layer smokes, write-in-read 1.0, 12-seed CPU dispatch parity, and 8 targeted H20 tests | PARTIAL | Sequence-level route diagnostics, strict profile, aligned 250M training |
| S route calibration | `softmax_top1` source, route-only and real-shape layer smokes | PARTIAL | Trained route-health evidence, collapse repair, e2e profile and aligned training |
| B checkpoint gradients | Public caller and no-grad branch fixed, isolated H20 equivalence passed | PASS_ISOLATED | Full production path and low-dimensional scan backward |
| B index-only scan | CPU exact, normalized H20 correctness max abs 1.27e-7, optimized warm scan 16.74x, and 24-layer T4096 DDP stack safety | PASS_OPERATOR_AND_STACK_SAFETY | Fused/production backward, full 340M harness, route health and e2e remain open |
| B performance | Latest route-batched score-reuse probe-compressed full-model P50 2.482s, P90 2.938s, 52,799.17 tok/s, 0.2039 G64 | FAIL_E2E_0.2039_G64 | B remains below the >=0.90 target. Continue algorithmic efficiency and route/readout quality work |
| D rank=-1 causality | H20 Triton causal audit passed with zero fallback calls | PASS | None for this gate |
| D forward/backward route consistency | Selected IDs are saved and fixed in reference recompute. H20 pytest passed | PASS_REFERENCE_RECOMPUTE | Fused compact backward |
| D formal backward | D2 forward plus saved-route reference recompute and a one-test official final-state adjoint partial | BLOCKED/PARTIAL | Sparse readout adjoint, full fused Triton backward, and T4096 production profile |
| Route health guardrail | S/B historical collapse records, M proxy, and real FineWeb smoke records preserved | FAIL/PARTIAL | Trained route diagnostics at init/smoke/25M/50M/100M/250M |
| H20 performance target | G64 operator control plus current 8x H20 warmed full-model FineWeb denominator and B full-model ratio | PARTIAL_CANDIDATE_MATRIX | B has a measured 0.0219 G64 ratio. S/M/D production ratios and >=0.90 gates remain open |
| 340M aligned 250M training | Historical G/M/S records exist, new G/M/S/B real FineWeb smokes are 2.62M-token observations, D none | MISSING_CURRENT_MATRIX | New aligned runs after all applicable gates pass |
| Held-out validation | Historical 32,768-token values preserved | MISSING_REQUIRED_SIZE | Fixed common validation set with >=1,048,576 scored tokens |
| Final acceptance artifacts | `REFINEMENT_ACCEPTANCE.csv`, `REFINEMENT_REPORT.md`, raw run directories, ledger files | PARTIAL_DELIVERED | Values remain PARTIAL/BLOCKED until missing gates are run |
| Scaling scope | No new 1B/3B/5B runs started | PASS_SCOPE_CONTROL | None |

## Current decision

The Refinement Goal is still active. The evidence supports continued operator and algorithm work. It does not support selecting S as a winner or declaring any State MoE candidate formally accepted.

The main technical blocker is the gap between the B index-only prototype's fast path and a production backward. The first common FineWeb smoke matrix now shows G64 as the control, M2 at about 0.63x, S at about 0.53x, and B at about 0.0165x warm throughput. These early points are diagnostic and do not replace 250M acceptance. D has the same gap at the exact projected-state level. The next aligned training decision remains deferred until these gates and the common G64 e2e denominator are available.

## Current evidence refresh

This refresh supersedes stale candidate wording above while preserving the
historical audit table.

| Candidate | Current evidence | Current status |
|---|---|---|
| M1 | Base aligned 8xH20 P50 `0.679083s`, `0.746 G64`. A 25M probe collapsed to E_eff min `1.055`. `softmax_top1` and noise probes also collapsed. EMA bias restored 25M E_eff min `3.536`, but interval-1 full-model P50 was `0.754013s`; interval-4 batching improved it to `0.731866s`, `0.692 G64`. | Route guardrail candidate, quality and throughput tradeoff open |
| M2 | Current aligned full-model P50 `0.775296s`, `0.653 G64`. The 25M route probe reached E_eff min `1.011`, six layers below E_eff 2, max write share `0.999`. | BLOCKED/PARTIAL on route collapse and efficiency |
| S | Production backward and aligned full-model smoke exist, but full-model P50 is `8.987s`, `0.0564 G64`, with historical route collapse evidence. | BLOCKED/PARTIAL |
| B | Current dynamic no-checkpoint profile P50 `2.327s`, `0.218 G64`; direct low-dimensional adjoint and production backward remain open. | BLOCKED/PARTIAL |
| D | Buffered full-model smoke P50 `128.557s`, `0.00394 G64`; fused readout passes H20 parity and lowers memory but P50 is `132.883s`, `0.00381 G64`. | BLOCKED/PARTIAL on full backward and algorithmic efficiency |

The current branch head is `3c76a3d1`. All rows above have corresponding raw
records in `REFINEMENT_ACCEPTANCE.csv`, `GPU_JOBS.csv`, and `EXPERIMENTS.csv`.
