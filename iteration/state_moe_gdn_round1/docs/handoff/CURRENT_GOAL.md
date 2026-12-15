# Current Research Goal Charter — State MoE Round 3 (COMPLETED)

> **Execution Status**: **ROUND 3 GOAL COMPLETED (`2026-12-15`)** — All Round 3 deliverables (`§§1–13`), Round 2 audit fixes (`§2A–§2E`), Universal Pluggable `DSStateMoELayer` across GDN / KDA / GDN2 (`§3–§5`), 6-point Head-Ratio & 2×2 Shared×Routed science (`§6`), Pass #5B Adaptive-Window Sorted-Rank Anchoring + CUDA-Graph Decode (`§8`), complete `15`-model `1.3B × 5.0B` + `4`-way `1.3B × 10.0B` Native `8K` Pure & Standard 1:1 SWA Hybrid matrices (`§9, §11`), mechanistic `L05` hub & 4-stage memory attribution (`§7, §10`), ledgers, and `ROUND3_SYNTHESIS_REPORT.md` are complete and verified on H20.
> **Verbatim Goals Preserved Untouched**:
> - Round 3 Antigravity Goal: `<LOCAL_HANDOFF>/CURRENT_GOAL_ANTIGRAVITY_R3.local.md`
> - Round 2 Antigravity Goal: `<LOCAL_HANDOFF>/CURRENT_GOAL_ANTIGRAVITY_R2.local.md`
> - Historical Codex Goal: `<LOCAL_HANDOFF>/CURRENT_GOAL.original.local.md` (SHA-256: `578a5ef18e9b5e803fa3acbb920aa996a75da0f2df3d6d5cef51a34d14d92a59`)

---

## 1. Round 3 Hard Constraints Compliance Audit

| Constraint | Compliance Status |
|---|---|
| Two systems ONLY: Pure Linear & Standard 1:1 SWA Hybrid (`W=2048`, even=Linear, odd=SWA) | **100% COMPLIANT** (both systems built across all 3 families at `374M` & `1.3B`; zero SDM-aligned hybrids) |
| Unified `seed = 42` for all new training & eval sampling | **100% COMPLIANT** (all 70 Round 3 training runs & all eval suites use `seed=42`) |
| Max actual parameters `<= 1.3B` | **100% COMPLIANT** (`1,287.2M–1,296.5M` across all 19 `1.3B` runs) |
| Max training context `T_train <= 8192` | **100% COMPLIANT** (`T=4096` + native `T=8192`; eval extrapolated up to `65,536`) |
| Official `fla/layers/gated_deltanet.py` untouched | **100% COMPLIANT** (`SHA-256: 6c0270ca...` verified empty `git diff`) |
| Zero subagents invoked | **100% COMPLIANT** |
| Honest reporting of Equal-Wall-Time, negatives, and caveats | **100% COMPLIANT** (independent `374M 2.0B/8K` EWT triad + `ROUND3_SYNTHESIS_REPORT.md` §8) |

---

## 2. Goal §13 Completion Criteria Verification

1. **Unified Pluggable `DSStateMoELayer` Framework (`GDN / KDA / GDN2`)**: Implemented in `fla/layers/ds_state_moe.py` with compile-time-specialized Triton backends (`exact_gk_tc.py`, `write_only_gk.py`, `recurrent_decode_gk_tc.py`), `18/18` operator pytest + extreme-decay FP64 gradchecks green.
2. **All Round 2 Audit Items Closed (`§2A–§2E`)**: Single-variable `Entmax15` vs Softmax/Softmax-Scaled (`-0.01618` vs K6 Softmax), strict single-mechanism causal re-validation, 4-way NegEig scope, deep `512p+64d` FP32 `100.0%` & BF16 `99.2–99.8%` parity, `SWA=256` truncation, and independent cosine-completed Equal-Wall-Time triad.
3. **Pure Linear & Standard 1:1 SWA Hybrid Paper-Grade Evidence (`1.3B × 5.0B` & `10.0B` Native `8K`)**: `Pure DS-KDA 16S+2R 10B` (`P8K 2.21208 [-9.9σ]`, #1 WT2 `10.02`, #1 LAM `38.8%`, #1 MCQA `50.97%`, beats `1:1` SWA Hybrid `4B–9B` at `3.1×` smaller cache, ONLY model >0 at `d=3072` `9.4%`); `Hyb DS-KDA-H 16S+2R 10B` (`4.32×` 4K RULER, `9.7×` 4K NIAH, #1 FDA `23.4%` / SWDE `82.0%` / `d1536 10.2%`, `99.8%` BF16 parity).
4. **Extreme Triton Training & Inference Optimization**: Pass #4A–4E + **Pass #5B Adaptive-Window Sorted-Rank Anchoring** (`2.22×` fwd, `1.93×` VJP, `+6.9%` end-to-end 1.3B Pure speed `89.7K tok/s`, `87.8–93.3%` Dense prefill at `32K`) + Zero-Sync CUDA-Graph Decode (`2.381 ms/tok`, `12.1×` vs eager).
5. **Deep Allocation / Retention / Retrieval Proof**: Emergent `L05` retrieval hub (`60.2%` of layer causal value, `12.1×`/head density, `96.9–100%` router recall), `5B -> 10B` causal intensification, `Hub6` cross-depth scaffolding test, and 4-stage memory attribution across `d=256..4096`.
