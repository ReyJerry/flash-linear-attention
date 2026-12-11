# Live Resume State Snapshot (`RESUME_STATE.md`)

> **Snapshot Timestamp**: `2026-12-11 16:25 CST` (**Round 2 Formal `/goal` COMPLETED** — Waves 10B–16 all finished, audited, verified on H20, all 32×H20 GPUs cleanly released!)
> **Synthesis Report**: `<REPO_ROOT>/iteration/state_moe_gdn_round1/ROUND2_SYNTHESIS_REPORT.md`
> **Active Goal Archived**: `<HANDOFF_DIR>/CURRENT_GOAL_ANTIGRAVITY_R2.local.md` (and original Codex Goal preserved untouched at `CURRENT_GOAL.original.local.md`).

---

## 1. Local Git & Cluster State (Verified `2026-12-11 16:25 CST`)

- **Local Repo**: `<REPO_ROOT>` (branch `research/state_moe_gdn_round1`).
- **Official Baseline Integrity**: `fla/layers/gated_deltanet.py` is **100% UNTOUCHED** (`SHA-256: 6c0270ca32170687c547b599afedc64e56202a95a2b262f32b201b36acc5ca71`).
- **NiceData Cluster (`model_id=2084508`, `org_id=0`, `fla3_0730`)**: All **4 pods × 8 H20 = 32×H20 GPUs** verified **100% IDLE (`0` active processes)**.
- **Checkpoints on Ceph**: **55** Round 2 checkpoints (`354 GiB`, full optimizer/scheduler/RNG states) preserved in `/mnt/cephfs/akseli/state_moe_ckpts/r2/`, alongside 59 historical Round 1 checkpoints (`247 GiB`) in `/mnt/cephfs/akseli/state_moe_ckpts/`.
- **Ledgers Updated**: `EXPERIMENTS.csv` (`+55` Round 2 `seed=42` training runs) & `GPU_JOBS.csv` (`+143` Round 2 NiceData job records).

---

## 2. Headline Round 2 Outcomes (`DS-StateMoE-v2`)

**Quad-Innovation `DS-StateMoE-v2`** = `Dual-System (H_shared + H_routed)` + `Per-Head Decoupled Erase/Write (head-EW)` + `Householder Negative Eigenvalues (neg_eig_top1)` + `E=16 C¹-Smooth Quadratic 1.5-Entmax(τ=0.75) K=6 Readout`.

### `1.3B` Pure Linear (`1.5B` FineWeb-Edu Tokens, `seed=42`, NVlabs GDN2 Recipe)
- **`DS-Every2-v2-1.3B`** (`1.2962B`): **CE = `2.67782`** (`-0.01580` vs Official `GDN-1.3B` `2.69362` [`87.5%` wins]; **`-0.00266 [-0.00535, -0.00009]` vs NVlabs `GDN2-1.3B` `2.68048`**), **`120.9k tok/s`** (`98.4%` GDN, `+4.8%` faster than GDN2), **`56.57 GiB`** (`-11.04 GiB < GDN2`), **Equal-Wall-Time #1** (`@206.4m`: `2.67972 < 2.69362 < 2.69447`), **RULER `5.97%`** (`5.9×` GDN / `9.3×` GDN2), `--d-to-b 64` **`+0.02124 CE`**.
- **`DS-All18-v2-1.3B`** (`1.2963B`, **100% Uniform All-18/18, ZERO GDN layers**): **CE = `2.67974`** (`-0.01388` vs GDN, edges out `GDN2 2.68048` in less wall time & `-8.53 GiB` HBM), **#1 Pure 1.3B** on **WT2 (`18.41`)**, **RULER (`6.99%` = `6.9×`/`10.9×`)**, **Beyond-SWA (`2.95%` = `17.4×`)**, **FDA (`7.0%`)**, **MQ1kF16 (`11.7%/2.3%`)**, **`d512` (`11.7%/3.9%`)**, **Key Overwrite (`4.7%/72.7%`)**, `1.00` decode parity, `--d-to-b 64` **`+0.05287 CE` (`-100%` MQAR/d512/OV1k)**.

### `1.3B` Standard 1:1 SWA Hybrid (`W=2048`, Even=Linear, Odd=SWA, `1.5B` Tokens, `seed=42`)
- **`DS-All9-H-v2-1.3B`** (`1.2952B`, **100% Uniform All-9/9, ZERO GDN layers**): **CE = `2.63856`** (`PPL 13.99`, **`-0.00509` vs Official `GDN-H` `2.64365`**, beats `DS-Late4-H-v2` `2.64046`), **#1 Hybrid 1.3B** on **WT2 (`17.10`)** and **MCQA (`45.40%`)**, **Beyond-SWA RULER `6.42%` (`1.95×` both baselines)**, faster & `-5.18 GiB` < `GDN2-H`, `1.00` parity, `--d-to-b 64` **`+0.01372 CE`**.
- **`DS-Late4-H-v2-1.3B`** (`1.2952B`): **CE = `2.64046`** (`-0.00319` vs `GDN-H`), **Beyond-SWA RULER `8.16%` (`2.47×` BOTH `GDN-H` & `GDN2-H` `3.30%`!)**, decode `22.87 ms < GDN2-H 23.24 ms`, `1.00` parity.

### Factorized `E=16` Readout Normalization Proof (`374M 500M s42`)
- `E=8 K=4 Softmax`: `3.08804` → `E=16 K=6 Softmax`: `3.08888` (`+0.00084`, zero gain!) → `E=16 K<=6 Entmax15(τ=6.5, tgt=3.0)`: `3.10099` (`ak=3.38`, over-pruned, only `+0.5%` speed) → **`E=16 K=6 1.5-Entmax(τ=0.75)`: `3.07217`** (**`-0.01671 CE` `[-0.01870, -0.01480]`, `86.7%` wins**, WT2 `28.91`, RULER `7.81%`, identical `17.43 GiB` HBM).

---

## 3. Recommended Next Phase (Round 3 / Paper Polish)

1. **Apply `head-EW + NegEig` to `H_shared` heads inside Dual-System** (`DS-StateMoE-v2.1`) to close the remaining `-0.00886 CE` Hybrid short-range gap vs `GDN2-H-1.3B` while preserving `2×–2.5×` Beyond-SWA memory dominance!
2. **Extend `1.3B` `DS-Every2-v2`, `DS-All18-v2`, `DS-All9-H-v2`, and baselines from `1.5B → 5B–15B` tokens** (resuming directly from `/mnt/cephfs/akseli/state_moe_ckpts/r2/`) to capture full RULER/long-context scaling curves and in-window + beyond-SWA emergence.
3. **BF16-matched decode score rounding** so `DS-Every2-v2` matches the `1.00` top-1 prefill-decode parity already achieved by `DS-All18-v2`, `DS-Late4-H-v2`, and `DS-All9-H-v2`.
4. **Push clean local commits to GitHub** only upon explicit user approval (currently local commits remain safely unpushed per policy).
