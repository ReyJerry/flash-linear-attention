# Round 1 Refinement model status

The table tracks the new refinement contract. Historical Round 1 results remain available in the old run directories and are not strict current acceptance by themselves.

| Model | Math/code | BF16 forward | BF16 backward | Causal/gradient gate | Production path | Route health | H20 profile | 250M aligned refinement | Status | Owner / next gate |
|---|---|---|---|---|---|---|---|---|---|---|
| G ordinary GDN | Official FLA GDN historical control | Historical pass | Historical pass | Historical pass | Historical pass | N/A | 8x H20 FineWeb warmed full model: P50 0.506457s, P90 0.511819s, 258,801.68 global tok/s, 8.0576 GiB max-rank allocated; G64 operator T4096 2.083M tok/s | Historical 250M only, 32,768-token validation | PARTIAL | G / >=1,048,576-token validation and aligned refinement record |
| M shared MoM | Historical M2 plus committed coupled M2 flags | Small H20 layer smoke pass | Small H20 layer backward pass; aligned full gate pending | Partial | Historical merged-event path, new M2 layer path pass | Proxy healthy, sequence histogram missing | Real-shape layer smoke 17.402s fwd, 29.607s bwd, 0.524 GiB; full e2e profile missing | Historical 250M only, Delta CE +0.0811 on 32,768 tokens | PARTIAL | M / aligned M2 route, profile, and training |
| S independent static | Aligned shared backbone, merged-event prototype | Pass | Official GDN transition backward | Partial full-contract scope | True write-only path incomplete | Collapse suspected | Real-shape softmax layer 6.046s fwd, 7.198s bwd, 0.553 GiB; historical full run 7,810 tok/s/GPU | Historical 250M only, Delta CE +0.1480 on 32,768 tokens | PARTIAL | S / route calibration and compact write-only profile |
| B boundary dynamic | B3 index-only checkpoints plus optimized compact write scan | Real-shape BF16 operator pass | Isolated P0 gradient equivalence and T4096 finite gradients pass; index-only stack backward finite; fused backward pending | Partial | 24-layer T4096 index-only DDP stack passed 5 steps with static graph; full 340M harness pending | Collapse suspected | Optimized index-only write scan warm P50 0.742ms vs 12.415ms old (16.74x); 24-layer T4096 stack 6.67s/step, 6.926 GiB | No 250M aligned run | BLOCKED/PARTIAL | B / fused index-only backward, full 340M e2e, and route repair |
| D exact projected | D2 transition-first Triton, causal mask, saved selected IDs | D2 forward pass | Saved-ID reference backward H20 pass; fused backward false | Rank=-1 and saved-ID consistency passed H20 | Transition-forward plus reference recompute | No full-model route evidence | T4096 saved-ID reference 0.967s fwd, 5.953s bwd, 1.647 GiB; fused pending | No formal run | BLOCKED/PARTIAL | D / fused compact backward and full production profile |

## Shared precision contract

Formal work uses BF16 inputs and outputs with FP32 accumulation, gate/decay arithmetic, and optimizer precision where required. FP64 recurrent state, FP64 reverse adjoint, and full-FP32 formal training are excluded.

## Acceptance files

- `REFINEMENT_ACCEPTANCE.csv`
- `REFINEMENT_REPORT.md`
- `REFINEMENT_ROUTE_SUMMARY.csv`
- `analysis/aggregate_route_diagnostics.py`

A candidate is not marked PASS until the applicable mathematical, causal, production-path, H20 performance, route, and aligned validation requirements are all evidenced.
