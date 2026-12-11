# Current Research Goal Charter — State MoE Round 2 (COMPLETED)

> **Execution Status**: **ROUND 2 GOAL COMPLETED (`2026-12-11`)** — All Round 2 deliverables, Pure Linear & Standard 1:1 SWA Hybrid suites up to `1.3B`, Quad-Innovation `DS-StateMoE-v2`, factorized ablations, causal proofs, Triton kernels, O(1) decode benchmarks, ledgers, and synthesis report (`ROUND2_SYNTHESIS_REPORT.md`) are complete and verified on H20.
> **Verbatim Goals Preserved Untouched**:
> - Round 2 Antigravity Goal: `<HANDOFF_DIR>/CURRENT_GOAL_ANTIGRAVITY_R2.local.md`
> - Historical Codex Goal: `<HANDOFF_DIR>/CURRENT_GOAL.original.local.md` (SHA-256: `578a5ef18e9b5e803fa3acbb920aa996a75da0f2df3d6d5cef51a34d14d92a59`)

---

## 1. Round 2 Hard Constraints Compliance Audit

| Constraint | Compliance Status |
|---|---|
| Two systems ONLY: Pure Linear & Standard 1:1 SWA Hybrid (`W=2048`, even=Linear, odd=SWA) | **100% COMPLIANT** (both built and evaluated at 374M & 1.3B; zero SDM-aligned hybrids) |
| Unified `seed = 42` for all new training runs | **100% COMPLIANT** (all 55 Round 2 runs use `seed=42`) |
| Max actual parameters `<= 1.3B` | **100% COMPLIANT** (`1.2951B–1.2972B` actual across all 12 1.3B models) |
| Max training context `T_train <= 8192` | **100% COMPLIANT** (`T=4096` + native `T=8192`; eval extrapolated up to `65,536`) |
| Official `fla/layers/gated_deltanet.py` untouched; `G64` vs `G64_opt` never conflated | **100% COMPLIANT** (`SHA-256: 6c0270ca...` verified empty `git diff`) |
| Zero subagents invoked | **100% COMPLIANT** |
| Honest reporting of negatives, equal-wall-time gaps, and single-seed CI bounds | **100% COMPLIANT** (see `ROUND2_SYNTHESIS_REPORT.md` §7) |

---

## 2. Goal §10 Completion Criteria Verification

1. **Competitive Pure Linear & Full-Layer Pure State MoE**: `DS-Every2-v2-1.3B` (`2.67782 CE`, Pareto #1 over BOTH GDN & GDN2, equal-wall-time #1) + **100% Uniform `DS-All18-v2-1.3B`** (`2.67974 CE`, #1 WT2 `18.41`, #1 RULER `6.99%` = `6.9×`/`10.9×`, #1 MQAR/d512/Overwrite, `1.00` decode parity).
2. **Competitive Standard 1:1 SWA Hybrid & Full-Linear-Layer State MoE Hybrid**: **100% Uniform `DS-All9-H-v2-1.3B`** (`2.63856 CE`, `-0.00509` vs `GDN-H`, #1 WT2 `17.10`, #1 MCQA `45.40%`, `1.95×` Beyond-SWA RULER, `1.00` parity) + **`DS-Late4-H-v2-1.3B`** (`2.64046 CE`, **`8.16%` Beyond-SWA RULER = `2.47×` both baselines**, `22.87 ms < GDN2-H`).
3. **Allocation / Retention / Retrieval Mathematical Innovation & Causal Proof**: Quad-Innovation `DS-StateMoE-v2` factorized step-by-step (`-0.06014` Dual-System, `-0.01166` `head-EW`, `-0.00385` `NegEig`, `-0.01671` `E=16 1.5-Entmax` vs `E=16 Softmax-K6`) + full `--gamma0` / `--d-to-b 64` / `--shuffle-expert` causal proofs across 374M & 1.3B (`+0.05287 CE` on `All18-v2`, `+0.01372 CE` on `All9-H-v2`).
4. **Production BF16 Triton Kernels & O(1) Decode**: Wave 10B + Wave 11C kernels (`89/89` + `40/40` H20 pytest green, `-14.7%` Split VJP K4, `fused_ew_pregate`, fused `1.5-Entmax` fwd/bwd, selected-only Triton O(1) decode).
5. **Paper-Grade 1.3B & Long-Context Evidence + Honest Negative Audit**: Complete in `ROUND2_SYNTHESIS_REPORT.md`, `EXPERIMENTS.csv`, and `GPU_JOBS.csv`.
