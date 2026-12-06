# Round 1 Kernel Convergence Report

Status: active and incomplete. This report tracks the algorithm-level convergence work required by the Kernel Reference Guide and Kernel Execution contract. It does not select a State MoE winner and does not authorize 1B, 3B, or larger-model training.

## Current contract

- Branch: `research/state_moe_gdn_round1`
- Current code checkpoint when this report was started: `540697b3ed7f32d6019a00ea0a56bc202ab921a5`
- Formal dtype: BF16 inputs and outputs with FP32 accumulation, gate, decay, reductions, and optimizer precision where required
- Main shape: 340M-class, 24 layers, hidden 1024, H8, dk64, dv128, E16, Write Top-1, Read Top-2, T4096, global batch 131072, FineWeb-Edu
- G64 denominator: warmed 8x H20 full-model P50 0.506457 s per step and 258,801.68 global tokens/s. Cold/JIT time is tracked separately.
- Acceptance remains all-candidate and evidence-based. A finite forward, a short smoke, an inference-only prototype, or a route proxy does not satisfy production backward or the final training gate.

## External reference acquisition

The SSE paper was read from arXiv v2, including Section 4.2 and Appendix B Algorithms 1 and 2. The official supplemental archive was fetched outside the repository and verified as a ZIP. Its SHA-256 is `bcb8de54fca9a0f710e0ce56147a4b239eb1993d4db7d2a8238bb24c63ecfad8`.

The SDM reference was checked out outside the repository at commit `deffa360e72092307f87d290fa806e9fa4f5be35`. Its LICENSE is CC BY-NC 4.0. The PHBA reference was checked out outside the repository at commit `3c30a97e1179b185c4fb39daa26821e9e4aad102`. Its LICENSE is MIT. External source files are not copied into this project.

Reference reading and migration decisions are recorded in [REFERENCE_PORT_MAP.md](REFERENCE_PORT_MAP.md).

## Shared computation convergence

The target ABI has five route-aware plans.

- `SequencePlan` owns packed document geometry, reset boundaries, original token positions, and valid-token counts.
- `WritePlan` owns exactly the input-dependent write events, stable `(document, expert, time)` order, inverse mapping, stream offsets, compact chunk owners, write ranks, and cumulative decay metadata.
- `ReadPlan` owns selected expert IDs, fixed forward read weights, causal write ranks, initial-state sentinels, owner CSR/task mappings, and inverse edge slots.
- `RoutePlan` owns B boundary mappings and D original-time tile segments, selected IDs, tie policy, and continuous score intermediates.
- `WorkspacePlan` owns bounded owner tiles, tail masks, dtype, scratch capacity, and lifetime. It must avoid E-by-T padded state or global `[B,T,H,E,dk,r]` materialization.

The production transition target is a shared write-only WY/UT path using the official FLA GDN factors and chunk recurrence. Read events must stay out of the triangular solve. Sparse readout should group query edges by `(document, expert, compact chunk)` and compute the causal response from chunk entry state, compact K/U, local decay, and the query owner. Backward must aggregate query-owner and write-owner contributions once per transition.

## Evidence at this checkpoint

| Candidate | Latest convergence evidence | Status |
|---|---|---|
| G | 8x H20 warmed G64 full-model denominator | Partial control. A strict 1,048,576-token validation record and new convergence manifest remain open. |
| M | M2 route-health diagnostic at T4096 with 24 layers, BF16, standard CE, finite router gradients, write E_eff median 15.53, read E_eff median 15.78, max write share 0.1216, and 10 targeted tests passing | Partial. M1 fixed-T varlen fast path and fair full-model convergence profile remain open. |
| S | Write-only no-grad T4096 H20 prototype and differentiable sparse-readout fragment | Partial. Upstream transition backward and GPU owner-major production readout remain open. |
| B | r10 full-model P50 2.482 s and 0.2039 G64, plus fixed-route write-only inference prototype at T4096 P50 32.92 ms | Partial. Probe backward and duplicated transition remain open. |
| D | Rank=-1 causal fix, saved-ID consistency, official final-state-only adjoint | Partial. Sparse output/readout/router adjoint and efficient scalar route remain open. |

## Next convergence gates

1. Finish the source-backed reference map and freeze the shared plan ABI.
2. Land S fixed-route owner-major sparse readout with independent VJP tests and a real BF16 H20 profile.
3. Add the M1 strict varlen path without changing M2 semantics.
4. Replace B probe backward with direct low-dimensional transition adjoints and remove global boundary-state expansion.
5. Replace D selected-State replay with shared-QK scalar routing and fixed-route sparse adjoints.
6. Re-run matched G64/G128 operator, layer, and full-model profiles after each algorithmic change. Only candidates with production BF16 forward/backward, route health, stable H20 efficiency, and a common validation manifest may enter the 250M aligned matrix.

## Non-negotiable exclusions

Formal paths must not use FP64 recurrence or adjoints, full State snapshots, E-times padded recurrence, inverse-decay history reconstruction, per-query or per-expert Python hot loops, silent reference fallback, or restricted CC BY-NC source copied into the MIT project.

