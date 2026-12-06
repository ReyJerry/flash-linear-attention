# Round 1 Refinement model status

The table tracks the new refinement contract. Historical Round 1 results remain available in the old run directories and are not strict current acceptance by themselves.

| Model | Math/code | BF16 forward | BF16 backward | Causal/gradient gate | Production path | Route health | H20 profile | 250M aligned refinement | Status | Owner / next gate |
|---|---|---|---|---|---|---|---|---|---|---|
| G ordinary GDN | Official FLA GDN historical control | Historical pass | Historical pass | Historical pass | Historical pass | N/A | 8x H20 FineWeb warmed full model: P50 0.506457s, P90 0.511819s, 258,801.68 global tok/s, 8.0576 GiB max-rank allocated; G64 operator T4096 2.083M tok/s | Historical 250M only, 32,768-token validation | PARTIAL | G / >=1,048,576-token validation and aligned refinement record |
| M shared MoM | Historical M2 plus committed coupled M2 flags and compact dispatch dedup; new strict M1 Write1=Read1 varlen path | M2 small H20 layer smoke and M1 BF16 operator pass | M2 small H20 backward and M1 singleton parity/gradient pass; aligned full gate pending | Partial | M2 historical merged-event path remains separate; M1 official-varlen adapter has operator/layer/single-GPU profile only | M2 sequence route healthy at init; trained route evolution missing | M2 route-health 24-layer T4096 raw; M1 B1 operator P50 6.285ms, B2 7.636ms, layer 11.60ms, single-GPU full-model 0.1989s without optimizer | Historical 250M only, Delta CE +0.0811 on 32,768 tokens | PARTIAL | M / aligned 8-GPU M1/M2 profile, common loss/route validation, shared sparse readout integration |
| S independent static | Aligned shared backbone, shared WritePlan/ReadPlan owner-major sparse-readout bridge, write-only WY/UT prototype | H20 BF16 historical no-grad pass; new shared-core CPU/H20 gate blocked by stale Pod runtime | Fixed-route sparse-readout VJP is implemented but its CPU collection gate is blocked by mixed FLA imports; upstream WY/UT transition backward remains a named bridge and H20 parity is unverified | Partial bridge only | Shared write-only training path incomplete | Collapse suspected | Historical T4096 no-grad P50 68.43ms; shared-core H20 raw has no accepted timing due stale runtime/network blocker | Historical 250M only, Delta CE +0.1480 on 32,768 tokens | PARTIAL | S / repair Pod source sync, rerun CPU/H20 shared-core gate, upstream transition adjoint, route calibration, and training |
| B boundary dynamic | B3 index-only checkpoints plus optimized compact write scan; fixed-route write-only WY/UT and causal sparse-readout prototype | Real-shape BF16 operator pass; fixed-route H20 T512 parity pass | Isolated P0 gradient equivalence and T4096 finite gradients pass; dynamic route-batched chunkwise backward finite and reference-aligned; fixed-route write-only path remains inference-only | Partial | 374.7M full-model route-score-reuse profile completed 7 measured steps; static graph remains incompatible; fixed-route prototype excludes dynamic routing/backward | Collapse suspected | Full-model P50 2.482s, P90 2.938s, 52,799.17 tok/s, 23.913 GiB, ratio 0.2039 G64; fixed-route prototype T4096 P50 32.92ms, 0.128 GiB | No 250M aligned run | BLOCKED/PARTIAL | B / efficiency toward >=0.90 G64, dynamic production backward, route/readout quality, aligned quality |
| D exact projected | D2 transition-first Triton, causal mask, saved selected IDs, official final-state adjoint partial, compact transition adjoint bridge | D2 forward pass | Saved-ID reference backward and official final-state partial H20 pass; sparse readout VJP, owner bridge, CPU/FP32 raw transition adjoint, and compact current-source H20 VJP finite gate pass | Rank=-1 and saved-ID consistency passed H20 | Source-connected FLA WY/UT transition VJP with per-chunk state seeds; fixed-route readout composition gate passed; full D integration pending | No full-model route evidence | Compact H20 H8/K64/V128 T96 P50 1.226ms, 0.266 GiB; readout composition P50 9.031ms, 0.497 GiB; T4096 full-model route pending | No formal run | BLOCKED/PARTIAL | D / write-gate chain, D layer integration, full-model route and quality |

## Shared precision contract

Formal work uses BF16 inputs and outputs with FP32 accumulation, gate/decay arithmetic, and optimizer precision where required. FP64 recurrent state, FP64 reverse adjoint, and full-FP32 formal training are excluded.

## Acceptance files

- `REFINEMENT_ACCEPTANCE.csv`
- `REFINEMENT_REPORT.md`
- `REFINEMENT_ROUTE_SUMMARY.csv`
- `analysis/aggregate_route_diagnostics.py`

A candidate is not marked PASS until the applicable mathematical, causal, production-path, H20 performance, route, and aligned validation requirements are all evidenced.
