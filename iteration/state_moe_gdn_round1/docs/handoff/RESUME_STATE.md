# Live Resume State Snapshot (`RESUME_STATE.md`)

> **Snapshot Timestamp**: `2026-12-15 21:38 CST` (**Round 3 Formal `/goal` COMPLETED** — Waves R3-17 through R3-23 all finished, audited, verified on H20, all 32×H20 GPUs cleanly released!)
> **Synthesis Report**: `iteration/state_moe_gdn_round1/ROUND3_SYNTHESIS_REPORT.md`
> **Active Goals Archived**: `<LOCAL_HANDOFF>/CURRENT_GOAL_ANTIGRAVITY_R3.local.md`, `CURRENT_GOAL_ANTIGRAVITY_R2.local.md`, and `CURRENT_GOAL.original.local.md` (all preserved untouched).

---

## 1. Local Git & Cluster State (Verified `2026-12-15 21:38 CST`)

- **Local Repo**: `<REPO_ROOT>` (branch `research/state_moe_gdn_round1`).
- **Official Baseline Integrity**: `fla/layers/gated_deltanet.py` is **100% UNTOUCHED** (`SHA-256: 6c0270ca32170687c547b599afedc64e56202a95a2b262f32b201b36acc5ca71`).
- **NiceData Cluster (`model_id=2084508`, `org_id=0`, `fla3_0730`)**: All **4 pods × 8 H20 = 32×H20 GPUs** verified **100% IDLE (`0 %, 0 MiB`)**.
- **Checkpoints on Ceph**: Full Round 3 checkpoints preserved under `<CEPH_STORAGE>/state_moe_ckpts/r3/` (`wave19a`, `wave19b`, `wave19c`, `wave20`, `wave21_1p3b_5b_t8192` [15 × 1.3B 5B], `wave23_1p3b_10b_t8192` [4 × 1.3B 10B], `wave23_374m_2b_ewt` [3 × 374M 2B/8K]), alongside Round 2 (`r2/`) and Round 1 checkpoints.
- **Ledgers Updated**: `EXPERIMENTS.csv` (`401` total rows, `+70` Round 3 `seed=42` training runs) & `GPU_JOBS.csv` (`494` total rows, `+112` Round 3 NiceData jobs = `3,052.4` H20 GPU-hours).

---

## 2. Headline Round 3 Outcomes (`DS-StateMoE` Universal GDN / KDA / GDN2 + Pass #5B)

1. **`1.3B × 10.0B` Native `8K` Pure Linear Champion — `Pure DS-KDA 16S+2R` (`1,292.96M`, ZERO Softmax, `55.1 MiB` cache = `3.1×` smaller than 1:1 SWA Hybrid)**:
   - **#1 Overall Primary 8K CE = `2.21208`** (beats `Pure Dense KDA 2.21920` by **`-0.00712 ± 0.00141, -9.9σ`**, beats `Confirmatory 8K` by **`-0.00651 ± 0.00156, -8.2σ`**, and leads `Hyb Dense KDA-H` on all 6 checkpoints `4.0B–9.0B`: `2.2196` vs `2.2205`!).
   - **#1 Overall Across All Four `10.0B` Models** on **WikiText-2 (`10.02`)**, **LAMBADA (`38.8%`)**, and **7× MCQA (`50.97%`)**, plus **Based FDA `21.1%`** (beating `Hyb Dense KDA-H 20.3%`), **SWDE `60.9%`**, **AR `d512 = 14.8%` (`2.39×`)**, **`d1536 = 5.5%` (`6.88×`)**, **`L64K = 2.2036`**, and the **ONLY `10.0B` model above zero at `d=3072` (`9.4%` vs `0.0%` for Dense & BOTH SWA Hybrids)**!
   - **Deep Parity (`512p+64d × 8 = 512` steps)**: **`100.00%` FP32 (`512/512`)**, **`99.22%` BF16 (`508/512`, 100% Top-5, all 4 diffs `margin=0.0`)**.
2. **`1.3B × 10.0B` Native `8K` Standard 1:1 SWA Hybrid Champion — `Hyb DS-KDA-H 16S+2R` (`1,289.58M`, `W=2048`)**:
   - Beats `Hyb Dense KDA-H` on **WT2 (`10.27` vs `10.32`)**, **LAMBADA (`35.7%` vs `35.2%`)**, **Based FDA (`23.4%` vs `20.3%`, #1 overall)**, **Based SWDE (`82.0%` vs `80.5%`, #1 overall)**, **AR `d1536` (`10.2%` vs `7.8%`, #1 overall)**, and **every RULER length `1K–16K` (`15.6/9.9/8.2/2.2/1.6%` vs `12.3/5.5/1.9/1.2/1.2%`, `4.32×` at `4K`; NIAH `4K = 30.2% vs 3.1% = 9.7×`)**, with **`99.805%` (`511/512`)** BF16 parity and **`-76%` `8K` NIAH drop** under `--zero-routed` / `--gamma0`.
3. **Mechanistic & Systems Breakthroughs**:
   - **Emergent `L05` Content-Addressed Retrieval Hub**: 2 routed heads in `L05` carry **`60.2%`** of Layer 5's causal LM value at `10.0B` (`12.1×` per-head density over 16 shared heads; `96.9–100%` router recall); `zero_routed (+0.1212)`, `state_shuffle (+0.0840)`, `gamma0 (+0.0323)`, and `dtob64 (+0.00123)` all intensified `+20%..+46%` from `5B -> 10B`. `Hub6 (L04–L09)` (`102.1K tok/s = 94.3%` Dense, `31.9 MiB`, `#1 5B MCQA 48.51%`) re-emerges `L05` (`20.8%`) but captures only `15%` of `All18`'s CE gain, proving cross-depth scaffolding is essential.
   - **Pass #5B Adaptive-Window Sorted-Rank Anchoring (`fla/ops/state_moe/exact_gk_tc.py`)**: Fixes the `99.4%` real-training fast-decay `has_huge` slowdown (`2.22×` `ro_fwd`, `1.93×` `ro_vjp`, `1.49×` routed op, **`+6.9%` end-to-end `1.3B Pure` speed `83.97K -> 89.75K tok/s`**, `87.8–93.3%` Dense prefill at `32K`, 100% FP64 parity). Zero-sync CUDA-Graph `B=1` decode hits **`2.381 ms/tok` (`420 tok/s`, `12.1×` vs Eager)**.
   - **Complete 3-Family Matrix (`GDN / KDA / GDN2`) & §2A–§2E Audits**: All 15 `1.3B 5.0B` models + 4 `1.3B 10.0B` models + 6-point Head-Ratio curves + 2×2 Shared×Routed decomposition + `KDA-128` matched-state-bytes + independent `374M 2.0B/8K` Equal-Token & Equal-Wall-Time triad completed.

---

## 3. Recommended Next Phase (Paper Writing / Round 4)

1. **Paper Writing & Figure Generation**: All primary tables, scaling trajectories (`1B–10B`), per-layer causal profiles (`L05` `60.2%` hub), 4-stage memory attribution (`d=256..4096`), Pass #5B kernel breakdown, and CUDA-Graph decode benchmarks are ready in `ROUND3_SYNTHESIS_REPORT.md` and `runs/r3_wave{17..23}*/`.
2. **Targeted Round 4 Exploration (Optional)**:
   - Prevent single-layer late concentration over `>10B` tokens (`router_bias_max` gentle ramp `2.0 -> 3.0`) to recover synthetic 1K–8K RULER NIAH on `Pure DS-KDA 10B+` while preserving its `#1` LM/FDA/AR/d3072 lead.
   - Surprise-gated / selective write filtering to cut intra-expert write interference (`154+` writes at `d=1024`) identified by 4-stage attribution as the sole remaining barrier to high 4-token AR exact match beyond `d=2048`.
3. **GitHub Sync**: Clean local Round 3 commit preserved unpushed per policy — push to `origin/research/state_moe_gdn_round1` only upon explicit user request.
