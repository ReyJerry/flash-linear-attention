# Round 1 Refinement requirement audit

Date: 2026-12-05 Asia/Shanghai  
Branch: `research/state_moe_gdn_round1`

This audit records the current evidence against the active Refinement Goal. It does not promote any candidate to PASS.

| Requirement | Current evidence | Status | Remaining proof |
|---|---|---|---|
| Read five guidance files and record SHA-256 | `docs/REFINEMENT_GUIDANCE_SHA256SUMS.txt` | PASS | None for document provenance |
| Preserve branch and historical report | branch is `research/state_moe_gdn_round1`, historical `ROUND1_REPORT.md` retained | PASS | None |
| BF16 formal precision with FP32 accumulation | G/M/S/B/D source and H20 records | PARTIAL | Formal candidate training paths still incomplete for B/D |
| G control | Historical 250M control plus current G64 T4096 operator control | PARTIAL | Current same-topology 340M e2e G64 denominator and >=1,048,576-token validation |
| M2 definition and continuous write gate | Coupled M2 source, small and real-shape H20 layer smokes, write-in-read 1.0 | PARTIAL | Sequence-level route diagnostics, strict profile, aligned 250M training |
| S route calibration | `softmax_top1` source, route-only and real-shape layer smokes | PARTIAL | Trained route-health evidence, collapse repair, e2e profile and aligned training |
| B checkpoint gradients | Public caller and no-grad branch fixed, isolated H20 equivalence passed | PASS_ISOLATED | Full production path and low-dimensional scan backward |
| B index-only scan | CPU exact, H20 real-shape finite prototype, integrated opt-in layer smoke | PARTIAL | Fused/production backward, speed target, route health and e2e |
| B performance | Segmented route and full layer profiles exist | FAIL_OPERATOR_ONLY | Current operator-only rate is about 0.000712 of G64. True low-dimensional transition must replace the slow path |
| D rank=-1 causality | H20 Triton causal audit passed with zero fallback calls | PASS | None for this gate |
| D forward/backward route consistency | Selected IDs are saved and fixed in reference recompute. H20 pytest passed | PASS_REFERENCE_RECOMPUTE | Fused compact backward |
| D formal backward | D2 forward plus reference recompute only | BLOCKED/PARTIAL | Actual Triton backward and T4096 production profile |
| Route health guardrail | S/B historical collapse records, M proxy, and real FineWeb smoke records preserved | FAIL/PARTIAL | Trained route diagnostics at init/smoke/25M/50M/100M/250M |
| H20 performance target | G64 operator/full-model warm controls plus real FineWeb G/M/S/B smoke records | MISSING_FOR_E2E | Same-topology full-model warmed e2e ratios >=0.90 after formal paths are safe |
| 340M aligned 250M training | Historical G/M/S records exist, new G/M/S/B real FineWeb smokes are 2.62M-token observations, D none | MISSING_CURRENT_MATRIX | New aligned runs after all applicable gates pass |
| Held-out validation | Historical 32,768-token values preserved | MISSING_REQUIRED_SIZE | Fixed common validation set with >=1,048,576 scored tokens |
| Final acceptance artifacts | `REFINEMENT_ACCEPTANCE.csv`, `REFINEMENT_REPORT.md`, raw run directories, ledger files | PARTIAL_DELIVERED | Values remain PARTIAL/BLOCKED until missing gates are run |
| Scaling scope | No new 1B/3B/5B runs started | PASS_SCOPE_CONTROL | None |

## Current decision

The Refinement Goal is still active. The evidence supports continued operator and algorithm work. It does not support selecting S as a winner or declaring any State MoE candidate formally accepted.

The main technical blocker is the gap between the B index-only prototype's fast path and a production backward. The first common FineWeb smoke matrix now shows G64 as the control, M2 at about 0.63x, S at about 0.53x, and B at about 0.0165x warm throughput. These early points are diagnostic and do not replace 250M acceptance. D has the same gap at the exact projected-state level. The next aligned training decision remains deferred until these gates and the common G64 e2e denominator are available.
