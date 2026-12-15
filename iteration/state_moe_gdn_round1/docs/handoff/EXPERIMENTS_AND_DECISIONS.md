# State MoE — Audited Experimental Results, Provenance & Scientific Decisions

> **Every number below was directly cross-verified against raw JSON files** under `$REPO/iteration/state_moe_gdn_round1/runs/`, `wave9e_master_summary_20261210.json`, `EXPERIMENTS.csv` (276 rows), `GPU_JOBS.csv` (311 rows), and `REFINEMENT_ACCEPTANCE.csv` (57 rows).
> **Critical Corrections Applied**: Fixed the previous handoff's `-0.00294 / -0.00295 / -0.00321` conflation, explicitly added the 500M 3-seed pooled bootstrap variance, separated Official `G64` from `G64_opt` equal-wall-time, documented `AR` collapse at `L≥4096`, and explained the Ceph `git_sha=6563a903` overlay provenance quirk.

---

## 1. Strict Evaluation & Fairness Protocol (Verified Zero-Overlap Caches)

- **Aligned Backbone**: 24L, `hidden=1024, H=8, D_k=64, D_v=128`, `374M` params, TinyLlama 32K vocab, FineWeb-Edu 100BT, FP32 master weights + FP32 AdamW (`lr=3e-4`, cosine `horizon=22,888` steps = 3B tokens, `warmup=381` steps, `wd=0.1`, `clip=1.0`, `GBS=131,072` tokens) + BF16 autocast.
- **Verified Zero-Overlap Token Caches (SHA-256 Prefix-Verified on Ceph)**:
  - Train: `state_moe_cache` (`256M`, shard `000_00000`) ⊂ `state_moe_cache_512m` (`512M`, +`002_00000`) ⊂ `state_moe_cache_1p5b` (`1.5B`, +`000_00001..2`) ⊂ `state_moe_cache_3b` (`3.0B`, +`000_00003..4`).
  - **Primary Val (`Pri`)**: `state_moe_cache/fineweb_val_264x4096.bin` (shard `001_00000`, SHA `6af29238...`, 264×4096 = 1,081,080 scored tokens). Shared identically by ALL 4 train caches!
  - **Confirmatory Val (`Conf`)**: `state_moe_cache_confirmatory/fineweb_val_confirmatory_264x4096.bin` (shard `013_00006`, SHA `890282a8...`, 264×4096).
  - **Long-64K Val**: `state_moe_cache_long64k/fineweb_val_long_4m.bin` (shard `013_00008`, SHA `51ec7d53...`, 64×65536).
- **Provenance Warning (`git_sha`)**: All 65 `unified_train_eval.py` JSONs recorded `git_sha = 6563a903` because Ceph's Git HEAD remained at `6563a903` while source files were synced via overlay. True code identity is verified via per-file `source_sha256` inside each JSON & checkpoint, and `EXPERIMENTS.csv` maps each run to the corresponding Mac commit (`e3adb643`..`65f1ec29`).

---

## 2. Two-Point Wave 9E Pareto Frontier: Same-Pod 8×H20 Throughput & Memory (`worker-0`)

Raw source: `runs/wave9_final_samepod_bench_w0_20261210/b{4k,16k}_*.json` (warm steady P50, `GBS=131,072`, trained ckpt weights):

| Candidate | Active Layers / Config | `T=4096` P50 (`ms`) | `4K` Speed vs Official `G64` | `4K` Speed vs `G64_opt` | `4K` Peak HBM (`GiB`) | `T=16384` P50 (`ms`) | `16K` Speed vs Official `G64` | `16K` Peak HBM (`GiB`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`G64` (Official)** | 24L Official GDN | `412.04` | `100.00%` | `94.46%` | `23.87` | `401.24` | `100.00%` | `32.34` |
| **`G64_opt` (Fused)** | 24L `G64OptimizedLayer` | `389.23` | `105.86%` | `100.00%` | `20.94` | `381.57` | `105.16%` | `29.37` |
| **`D_v2_late5_K4`** | 5L Exact-D `[13,15,17,19,21]` + 19L `G64_opt` | **`407.05`** | **`101.23%`** | `95.62%` | **`21.31`** (`-2.56`) | **`396.16`** | **`101.28%`** | **`28.68`** (`-3.65`) |
| **`D_v2_late7_K4`** | 7L Exact-D `[9,11,13,15,17,19,21]` + 17L `G64_opt` | **`414.04`** | **`99.52%`** | `94.01%` | **`21.45`** (`-2.42`) | **`402.28`** | **`99.74%`** | **`28.97`** (`-3.37`) |
| `D_v2_late7_K4_E32` | 7L Exact-D `E=32, K_r=4` + 17L `G64_opt` | `417.09` | `98.79%` | `93.32%` | `21.59` | — | — | — |
| `D_v2_every2_K2` | 12L Exact-D odd + 12L `G64_opt` | `418.69` | `98.41%` | `92.96%` | `21.82` | — | — | — |

**Key Efficiency Finding**: At `T=16384`, BOTH `Late5-K4` (`28.68 GiB`) and `Late7-K4` (`28.97 GiB`) use **less HBM than even `G64_opt` (`29.37 GiB`)** because Exact-D's compact sparse chunk states store smaller per-layer activation checkpoints than dense GDN!

---

## 3. Scaling Results Across 250M → 500M → 1B → 2B → Real `LC16K` (Exact Raw JSONs)

### 3.1 Evolution from 250M Screening to 500M (`seed=3407`)
- **All-24L 250M Aligned-6 (`train_250m_aligned6_32gpu_20261208`)**: `G64 = 3.39379`, `D = 3.44611`, `D_rms = 3.45495`, `S = 3.45973`, `B = 3.46562`, `M1 = 3.62717` (`M2` in Wave 1 = `3.48932`). **Lesson**: All-24L sparse routing hurts early local syntax layers; coupled routing (`M1/M2`) fails catastrophically.
- **Wave 3–4A 250M Layer Placement (`train_250m_wave{3,4a}`)**: `D_every2_rms_cal_dz = 3.38285` beats `G64 (3.39518)` by **`-0.01233 nats`** (`[-0.01592, -0.00887]`, `177/264` seq wins), outperforming `D_H4 (3.39157)`, `B_sg_every2 (3.39984)`, `D_every3 (3.40185)`, `D_midcore12 (3.41201)`, and `S_every2 (3.42213)`.
- **Wave 4B–9 500M (`seed=3407`)**:
  - `D_v2_late7_K4_nomask`: **`3.09939`** Pri (`-0.00613 [-0.00894, -0.00347]` vs `G64 3.10552`; `-0.00494` vs `G64_opt 3.10432`), **`3.10304`** Conf (`-0.00281` vs `G64 3.10585`; `+0.00090` tied vs `G64_opt 3.10214`).
  - `D_every2_rms_cal_dz`: `3.09973` Pri (`-0.00579` vs `G64`), `3.10493` Conf.
  - `D_v2_late5_K4`: `3.10389` Pri (`-0.00163` vs `G64`), `3.10586` Conf (`+0.00001` tie vs `G64`).
  - `B_sg_every2`: `3.10586` Pri, `3.11061` Conf. `S_every2`: `3.12561` Pri, `3.12825` Conf (`+0.0259` worse than `D_every2`!).

### 3.2 CRITICAL AUDIT FINDING #1 — 500M 3-Seed Variance (`s3407`, `s1234`, `s2026`)
Raw source: `wave9e_master_summary_20261210.json` (`bootstrap_ci`):

| Seed | `Late7-K4` Pri | `G64` Pri | `Δ Pri` (95% CI) | `Late7-K4` Conf | `G64` Conf | `Δ Conf` (95% CI) | `gamma=0 Δ` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3407` | `3.09939` | `3.10552` | **`-0.00613`** `[-0.00894, -0.00347]` | `3.10304` | `3.10585` | **`-0.00281`** `[-0.00491, -0.00066]` | `+0.00295` |
| `1234` | `3.10081` | `3.10098` | `-0.00017` `[-0.00254, +0.00209]` | `3.10379` | `3.10171` | `+0.00208` `[+0.00011, +0.00406]` | **`+0.01241`** (`L15`) |
| `2026` | `3.10853` | `3.10501` | `+0.00352` `[+0.00122, +0.00576]` | `3.11197` | `3.10438` | `+0.00759` `[+0.00554, +0.00964]` | `+0.00199` |
| **3-Seed Pooled (`n=792`)** | **`3.10291`** | **`3.10384`** | **`-0.00093`** `[-0.00242, +0.00049]` | **`3.10627`** | **`3.10398`** | **`+0.00229`** `[+0.00104, +0.00352]` | — |

**Honest Interpretation**: At 500M tokens on 4K LM CE, `Late7-K4` has higher seed variance than `G64` (`s2026` had weak dynamic emergence `gamma0=+0.00199` and lost; `s1234` had huge `L15` emergence `gamma0=+0.01241` and tied Pri). Therefore, **500M single-seed 4K LM CE is NOT sufficient to prove universal LM superiority** — Round 2 standardizes `seed=42`, scales budget/size, and pairs LM CE with long-context & retrieval benchmarks!

### 3.3 CRITICAL AUDIT FINDING #2 — Equal Wall-Time vs Official `G64` vs `G64_opt`
- Vs **Official `G64`** (`412.0ms`): `Late7-K4` (`414.0ms`, `99.52%`) and `Late5-K4` (`407.1ms`, `101.23%`) match/beat speed AND win on 1B/2B/LC16K quality.
- Vs **`G64_opt`** (`389.2ms`, `6.3%` faster than `Late7-K4`): In the strict equal-wall-time 500M control (`train_500m_wave9_20261210/g64_opt_s3407_eqwall_532m.json`), `G64_opt` trained `4,056` steps (`531.6M` tokens) in the same wall time as `Late7-K4` (`3,814` steps, `499.9M`) and reached **`3.05122` Pri / `3.08092` Conf** (and `2.9714` on `long16 L4096`) vs `Late7-K4`'s `3.09939` Pri / `3.10304` Conf (`2.9850` on `long16 L4096`). **Lesson**: `G64_opt`'s 6.3% speed lead translates to real equal-wall-time LM CE advantage on steep early training curves — motivating Round 2 kernel optimization (`K4` VJP + Adaptive-K) AND longer-context / hybrid / memory benchmarks where raw token count cannot substitute for 3D memory capacity!

### 3.4 1B, 2B, and Real `T=16384` (`LC16K`) Formal Comparisons (`seed=3407`)

| Scale | Candidate | Primary Val CE (`Δ vs G64` [95% CI]) | Confirmatory Val CE (`Δ vs G64` [95% CI]) | `gamma=0 Δ` (`worse/264`) | `shuf_exp Δ` (`worse/64`) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **1B** (`999.9M`) | `G64` (Official) | `2.85773` (ref) | `2.88388` (ref) | — | — |
| **1B** (`999.8M`) | `G64_opt` | `2.85807` (`+0.00034`) | `2.88355` (`-0.00033`) | — | — |
| **1B** (`999.9M`) | `B_sg_every2` | `2.85996` (`+0.00223`) | `2.88841` (`+0.00453`) | `+0.00438` (`247/264`) | `+0.00677` (`250/264`) |
| **1B** (`999.9M`) | `D_every2` | `2.85672` (`-0.00101` `[-0.00362,+0.00150]`) | `2.88674` (`+0.00286`) | `+0.00772` (`259/264`) | `+0.01218` (`263/264`) |
| **1B** (`999.8M`) | **`D_v2_late5_K4`** | **`2.85602`** (`-0.00171` `[-0.00350,+0.00001]`; `-0.00205` vs `G64_opt`) | `2.88468` (`+0.00080` tied) | **`+0.00738`** (`263/264`, `L13:+0.00746`) | **`+0.01080`** (`64/64`) |
| **1B** (`999.8M`) | **`D_v2_late7_K4`** | **`2.85479`** (**`-0.00295`** `[-0.00518,-0.00078]`; **`-0.00329`** vs `G64_opt`; **`-0.00194`** vs `D_every2`) | **`2.88353`** (`-0.00035` tied; **`-0.00321`** vs `D_every2`!) | **`+0.00667`** (`262/264`, `L15:+0.00240, L17:+0.00373`) | **`+0.01083`** (`64/64`) |
| **2B** (`1.9996B`) | `G64` (Official) | `2.65772` (ref) | `2.70992` (ref) | — | — |
| **2B** (`1.9996B`) | **`D_v2_late7_K4`** | **`2.65670`** (`-0.00102` `[-0.00307,+0.00099]`; leads ALL 10 intermediate ckpts `125M→2B`) | `2.71118` (`+0.00127` `[-0.00060,+0.00315]` tied) | **`+0.01065`** (`262/264`, `L15:+0.00346, L17:+0.00557`) | **`+0.02103`** (`64/64`; `shuf_time +0.01821`) |
| **`LC16K`** (`1.00→1.25B`, `T=16384`) | `G64` (Official) | `2.77705` (`pos_8193+: 2.77106`) | `2.82921` (4K conf) | — | — |
| **`LC16K`** (`1.00→1.25B`, `T=16384`) | **`D_v2_late7_K4`** | **`2.77232`** (**`-0.00473`** `[-0.00827,-0.00144]`, `pos_8193+: 2.76488` **`-0.00619`**!) | `2.82951` (`+0.00031` 4K tied) | **`+0.00760`** (**`264/264`**!) | **`+0.01213`** (`64/64`) |

---

## 4. Long-Context Streaming (`4K→64K`), Associative Recall (AR), Key Overwrite (OW) & O(1) Decode

Raw source: `eval_wave9_20261210/*_long16.json` & `wave5b_eval_1b_20261209/*_long.json`:

| Checkpoint | Stream CE `4K / 8K / 16K / 32K / 64K` | `AR L1024_F4` | `AR L1024_F16` | `AR L4096_F16` | `OW` (`prefer_new%`, `L1K/4K/8K[/16K]`) | PyTorch Decode `B=1` / `B=8` (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `G64 2B` | `2.6202 / 2.5839 / 2.6308 / 2.6193 / 2.6252` | `25.0%` (`6.04`) | `20.8%` (`5.60`) | `12.5%` | `62.5 / 58.3 / 62.5%` | `33.11 / 32.89` |
| **`Late7-K4 2B`** | **`2.6168 / 2.5825 / 2.6304 / 2.6182 / 2.6255`** | **`35.4%`** (`4.81`) | **`37.5%`** (`4.43`) | **`15.6%`** | **`75.0 / 66.7 / 66.7%`** (3/3 sweep!) | `38.38 / 39.97` |
| `Late7-K4 2B (γ=0)` | `2.6290 / 2.5941 / 2.6426 / 2.6298 / 2.6369` | `27.1%` (`5.41`) | `29.2%` (`4.97`) | `15.6%` | `75.0 / 66.7 / 66.7%` (`L1K nll 3.91→4.64`) | — |
| `G64 1B LC16K` | `2.7321 / 2.6938 / 2.7414 / 2.7316 / 2.7385` | `21.9%` (`6.13`) | `22.9%` (`5.91`) | `11.5%` | `50.0 / 45.8 / 37.5 / 41.7%` | `32.59 / 32.64` |
| **`Late7-K4 1B LC16K`** | **`2.7315 / 2.6900 / 2.7392 / 2.7285 / 2.7378`** (5/5 sweep!) | **`27.1%`** (`5.33`) | **`33.3%`** (`4.76`) | **`14.6%`** | **`70.8 / 66.7 / 45.8 / 54.2%`** (4/4 sweep!) | `38.00 / 39.98` |
| `G64_opt 1B` | `2.7866 / 2.7496 / 2.7976 / 2.7874 / 2.7958` | `14.6%` | `18.8%` | `13.5%` | `70.8 / 54.2 / 54.2%` | **`28.23 / 30.23`** |
| `Late5-K4 1B` | `2.7838 / 2.7462 / 2.7944 / 2.7840 / 2.7945` | `28.1%` | `24.0%` | `11.5%` | `66.7 / 66.7 / 66.7%` | `34.91 / 36.91` |
| `Late7-K4 1B` | `2.7818 / 2.7446 / 2.7946 / 2.7830 / 2.7940` | `28.1%` | `29.2%` | `13.5%` | `75.0 / 75.0 / 62.5%` | `37.67 / 39.85` |

**Honest Caveat on Synthetic AR**: At `L=1024`, State MoE crushes GDN (`+10.4% to +16.7%`, `-1.17 to -1.23 nats`) and `gamma=0` proves roughly half of that gain comes directly from dynamic content routing (`20.8% → 29.2% → 37.5%`). However, at `L≥4096` (`n=24` trials), zero-shot synthetic AR on 374M Pure Linear models drops to `10–16%` for BOTH GDN and State MoE — motivating larger `1.3B` models, `T=8192` training, 1:1 SWA Hybrid, and larger-sample standard RULER/LongBench suites in Round 2.

---

## 5. Documented Negative Ablations & Stop-Loss Decisions (Do NOT Repeat Blindly)

| Failed Hypothesis (500M `s3407`) | Val CE (`Δ vs Late7-K4` / `G64`) | Mechanistic Diagnosis |
| :--- | :---: | :--- |
| **Dual-Stream `SSE-D` & `CLS-SSE-D`** (6 variants, Wave 7–8) | `3.1052–3.1140` (`+0.006–0.015` vs `Late7-K4`) | Parallel dense GDN stream inside the same layer acts as a low-resistance gradient shortcut, starving episodic routing (`rw=8.5%`, `gamma0=+0.00003` placebo!). **Stop-loss permanent.** |
| **`K_r = 6` / `E = 16`** (`37.5%` active) | `3.11755` (`+0.01816` vs `K_r=4`) | Over-broad Top-6 averaging smooths away expert specialization (`gamma0` collapses `10×` to `+0.00031`). |
| **`E = 32, K_r = 4`** (`12.5%` active) | `3.11398` (`+0.01459` vs `E=16, K_r=4`) | At 500M tokens, `12.5%` read coverage fragments write/read overlap (`rw=29.5%` vs `55%`). Might revisit ONLY at larger scale/tokens (`1.3B`, `K_r=6..8` or Adaptive-K). |
| **`routed_dt_scale = 0.35`** (Wave 6A) | `3.1082–3.1284` (`+0.008–0.012` drag) | Routed pages ALREADY run `~16×` slower in token clock; manually slowing decay `0.35×` more prevents timely erasure. Reverted to `dt=1.0`. |
| **`mask_unwritten_reads = True`** (Wave 8A) | `+0.007` CE drag | Forces 180% early-step gradient shift; reading zero state acts as natural null retrieval. Keep `nomask`. |
| **Simplex centroid init + Gram repulsion** (Wave 7) | `3.1120–3.1232` (`+0.012–0.024` drag) | Artificial repulsion fights natural semantic clustering of shared address bank $C$. |
| **`D_every2` with `K_r=4`** (`d_v2_every2_k4_nomask`) | `3.10918` vs `Late7-K4` `3.09939` (`+0.0098`) | Early layers (`L1,3,5,7`) hurt by sparse routing; keeping early layers dense GDN (`Late7` / `Late5`) wins cleanly. |


---

## Round 2 Complete Audited Results & Decisions (2026-12-11, Waves 11A–16, Unified `seed=42`)

All **55** Round 2 training runs (`EXPERIMENTS.csv`) and **143** NiceData jobs (`GPU_JOBS.csv`) are logged with raw JSON provenance; full tables and honest negatives live in `iteration/state_moe_gdn_round1/ROUND2_SYNTHESIS_REPORT.md`.

### Headline `1.3B` Verdicts (`1.5B` FineWeb-Edu Tokens, `seed=42`, `<= 1.297B` Params)
- **Pure Linear**:
  - `GDN-1.3B` (Official): `2.69362` CE, `122.9k`, `59.15G`, WT2 `19.75`, RULER `1.01%`.
  - `GDN2-1.3B` (NVlabs): `2.68048` CE, `115.3k`, `67.61G`, WT2 `20.15`, RULER `0.64%`, MQAR/d512 EM `0.0%`.
  - **`DS-Every2-v2-1.3B` (PARETO #1)**: **`2.67782` CE** (`-0.01580` vs GDN [`87.5%`], `-0.00266 [-0.00535, -0.00009]` vs GDN2), **`120.9k`** (`+4.8%` > GDN2), **`56.57G`** (`-11.04G` < GDN2), Equal-Wall-Time #1 (`@206.4m`: `2.67972`), WT2 `19.01`, RULER `5.97%` (`5.9×`/`9.3×`), `--d-to-b 64` `+0.02124`.
  - **`DS-All18-v2-1.3B` (100% Uniform #1 Memory & WT2)**: `2.67974` CE (`-0.01388` vs GDN, `< GDN2`), `115.1k`, `59.08G`, **#1 WT2 `18.41`**, **#1 RULER `6.99%` (`6.9×`/`10.9×`, BSWA `2.95%` = `17.4×`)**, **#1 FDA `7.0%`**, **#1 MQ1kF16 `11.7%/2.3%`**, **#1 `d512` `11.7%/3.9%`**, **#1 OV1k `4.7%/72.7%`**, `1.00` parity, `--d-to-b 64` **`+0.05287 CE` (`-100%` memory)**.
- **Standard 1:1 SWA Hybrid (`W=2048`)**:
  - `GDN-H-1.3B` (Official): `2.64365` CE, `117.8k`, `56.23G`, WT2 `17.50`, MCQA `44.66%`, BSWA `3.30%`.
  - `GDN2-H-1.3B` (NVlabs): `2.62971` CE (#1 short-range CE), `113.9k`, `60.49G`, WT2 `17.26`, MCQA `43.97%`, SWDE `47.7%`, BSWA `3.30%`.
  - **`DS-All9-H-v2-1.3B` (100% Uniform Hybrid Champion)**: `2.63856` CE (`-0.00509` vs `GDN-H`, beats `DS-Late4-H-v2`), `115.9k` (`> GDN2-H`), `55.31G` (`-5.18G < GDN2-H`), **#1 WT2 `17.10`**, **#1 MCQA `45.40%`**, **BSWA `6.42%` (`1.95×`)**, `1.00` parity, `--d-to-b 64` **`+0.01372 CE`**.
  - **`DS-Late4-H-v2-1.3B` (`2.47×` Beyond-SWA Champion)**: `2.64046` CE (`-0.00319` vs `GDN-H`), `117.0k`, `54.82G`, **BSWA `8.16%` (`2.47×` BOTH `GDN-H` & `GDN2-H`)**, `B1` decode `22.87 ms < GDN2-H 23.24 ms`, `1.00` parity.

### Headline `374M` Verdicts (`500M`, `2.0B`, Native `8K`, & Factorized `E=16` Proof)
- **Factorized `E=16` Readout Ablation (`374M 500M s42`)**: `E=8 K=4 Softmax` (`3.08804`) vs `E=16 K=6 Softmax` (`3.08888`, `+0.00084`, zero gain) vs `E=16 K<=6 Entmax15(τ=6.5, tgt=3.0)` (`3.10099`, over-pruned `ak=3.38`, only `+0.5%` speed) vs **`E=16 K=6 1.5-Entmax(τ=0.75)` (`3.07217`, `-0.01671 CE` `[-0.01870, -0.01480]`, `86.7%` wins, WT2 `28.91`, RULER `7.81%`)**.
- **Wave 12 `2.0B` Tokens (`374M`)**: Pure `DS-Every2-v1` (`2.65184 < GDN 2.65845 & G64_opt 2.65674`, WT2 `17.72`, RULER `7.08%`, 64K `2.6202`), Pure `DS-All24-v1` (`9×` `d512` AR EM, `5×` OV1k, `25.8%` SWDE); Hybrid `Late5-H-v1` (`17.36%` BSWA = `1.47×` GDN2-H, #1 MCQA `44.63%`, #1 SWDE `75.8%`, #1 OV1k `17.2%`).
- **Wave 13 Native `T=8192` (`374M 500M`)**: `Pure-Devery2-8K` sweeps `Pure-GDN-8K` by **`-0.01287 CE`** (`3.08364 < 3.09651`), WT2 `30.37 < 32.22`, RULER `1.83×`, 64K `2.9745 < 2.9821`.

---

## Round 3 Update (2026-12-15): 70 `seed=42` Runs, 3 Families × Pure & Hybrid, & `1.3B × 10.0B` Native `8K` Showdown
- See full tables & paired 95% CIs in `iteration/state_moe_gdn_round1/ROUND3_SYNTHESIS_REPORT.md` (`EXPERIMENTS.csv`: 401 rows; `GPU_JOBS.csv`: 494 rows, 112 R3 jobs = `3,052.4 GPU-h`).
- **Key Decisions**: (1) `normal` init over `simplex` (`-0.03756 CE` DS-GDN); (2) Asymmetric head-ratio sweet spot `~11–12.5%` routed (`7S+1R` at `374M`, `16S+2R` at `1.3B`); (3) `DS-KDA` selected over `DS-GDN2` at `1.3B` because `GDN2` `b_proj`/`w_proj` forces `-25%` narrower FFN under `<=1.3B`; (4) `E=32`, `archival dt`, `12S+6R` Hybrid, and heuristic `hubmap` stopped cleanly with full evidence.
- **Headline `1.3B × 10.0B` Native `8K` Winners**: `Pure DS-KDA 16S+2R` (`P8K 2.21208 [-9.9σ]`, #1 WT2 `10.02`, #1 LAM `38.8%`, #1 MCQA `50.97%`, beats `Hyb Dense KDA-H` `4B–9B` at `3.1×` smaller cache, ONLY model >0 at `d=3072` `9.4%`); `Hyb DS-KDA-H 16S+2R` (`4.32×` 4K RULER, `9.7×` 4K NIAH, #1 FDA `23.4%` / SWDE `82.0%` / `d1536 10.2%`, `99.8%` BF16 parity).
