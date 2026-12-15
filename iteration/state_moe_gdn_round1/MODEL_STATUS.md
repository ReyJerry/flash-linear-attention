# State MoE Model Status (Round 1, Round 2 & Round 3)

## 2026-12-15 Round 3 Final `1.3B` Native `T=8192` Verdict Tables (`seed=42`, `8×H20`, Pass #5B)

### A. Wave R3-23 Headline `1.3B × 10.0B` Native `8K` Four-Way Champion Showdown (`n=132` paired 8K seqs)
| Model (`<=1.3B, 10.0B/8K, s42`) | Params | `tok/s` (`Wall`, HBM) | Cache `B1` | **P8K / C8K CE** | WT2 / LAM / MCQA | RULER `1/2/4/8/16K` | FDA / SWDE | `d512 / d1536 / d3072-FT` | `L64K` | `512p+64d` Parity | Verdict |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `Pure Dense KDA` | `1292.8M` | `108.3K` (`25.7h`, `45.0G`) | `20.2M` | `2.21920` / `2.29032` | `10.35` / `38.2%` / `49.49%` | `2.9/1.4/1.0/1.4/1.2%` | `13.3 / 55.5%` | `6.2 / 0.8 / 0.0%` | `2.2114` | — | **`PURE_STRONG_BASELINE`** |
| **`Pure DS-KDA 16S+2R`** | `1293.0M` | **`89.7K`** (`31.1h`, `47.2G`) | **`55.1M`** | **`2.21208`** / **`2.28381`** (`-9.9σ`) | **`10.02`** / **`38.8%`** / **`50.97%`** | `2.2/1.4/1.2/0.7/`**`2.0%`** | **`21.1`** `/ 60.9%` | **`14.8 / 5.5 / 9.4%`** | **`2.2036`** | **`100%` FP32 / `99.2%` BF16** | **`#1_OVERALL_PURE_CHAMPION`** |
| `Hyb Dense KDA-H` (`W=2048`) | `1289.5M` | `109.1K` (`25.5h`, `42.4G`) | `172.1M` | `2.21220` / `2.28347` | `10.32` / `35.2%` / `50.20%` | `12.3/5.5/1.9/1.2/1.2%` | `20.3 / 80.5%` | `20.3 / 7.8 / 0.0%` | `2.2025` | — | **`HYB_STRONG_BASELINE`** |
| **`Hyb DS-KDA-H 16S+2R`** | `1289.6M` | **`97.4K`** (`28.7h`, `43.5G`) | `189.6M` | `2.21456` / `2.28543` | **`10.27`** / **`35.7%`** / `49.43%` | **`15.6/9.9/8.2/2.2/1.6%`** | **`23.4 / 82.0%`** | `18.0 /` **`10.2`** `/ 0.0%` | `2.2047` | **`99.8%` BF16 (`511/512`)** | **`#1_RETRIEVAL_HYB_CHAMPION`** |

### B. Complete `1.3B × 5.0B` Native `8K` 3-Family Matrix (`15` Models: `GDN / KDA / GDN2` × Pure & Hybrid + `Hub6`)
| Model (`1.3B, 5.0B/8K, s42`) | Params | `tok/s` (`HBM`) | Cache `B1` | **P8K / C8K CE** | WT2 / LAM / MCQA | RULER `1/2/4/8/16K` | FDA / SWDE | `d512 / OW1K` | Causal `zero_rt / g0` | Verdict |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `Pure Dense G64-Opt` | `1296.2M` | `117.5K` (`42.4G`) | `20.2M` | `2.36793` / `2.43441` | `12.74` / `29.7%` / `46.54%` | `4.6/2.4/0.7/2.2/0.4%` | `10.2 / 20.3%` | `7.8 / 11.7%` | — | `PURE_GDN_CTRL` |
| `Pure Dense GDN2` | `1296.1M` | `101.1K` (`51.2G`) | `20.2M` | `2.35184` / `2.41640` | `12.19` / `31.4%` / `46.37%` | `5.8/6.5/5.3/1.7/1.6%` | `6.2 / 39.1%` | `6.2 / 5.5%` | — | `PURE_GDN2_CTRL` |
| `Pure Dense KDA` | `1292.8M` | `108.3K` (`45.0G`) | `20.2M` | `2.34117` / `2.40639` | `12.16` / `33.0%` / `46.49%` | `8.7/5.3/2.2/1.2/0.4%` | `10.9 / 28.9%` | `4.7 / 5.5%` | — | `PURE_KDA_CTRL` |
| `Pure DS-GDN 10S+8R` | `1296.5M` | `98.7K` (`47.0G`) | `159.8M` | `2.37199` / `2.43751` | `12.86` / `30.2%` / `46.49%` | **`17.3/13.0/8.9/4.8/1.2%`** | `7.8 / 43.0%` | `8.6 / 10.2%` | `+0.166 / +0.007` | `PURE_RULER_SPEC` |
| `Pure DS-GDN2 16S+2R` | `1296.1M` | `80.8K` (`49.1G`) | `55.1M` | `2.35655` / `2.42292` | `12.26` / `33.0%` / `46.83%` | `2.9/1.4/1.2/2.2/0.8%` | `10.9 / 30.5%` | `3.9 / 6.2%` | `+0.009 / +0.000` | `FFN_CONSTRAINED` |
| **`Pure DS-KDA 16S+2R`** | `1293.0M` | **`89.7K`** (`47.2G`) | **`55.1M`** | **`2.33450`** / **`2.40265`** | **`11.89`** / **`34.1%`** / `47.34%` | `5.0/3.1/1.0/0.5/0.8%` | `10.9 /` **`53.9%`** | `9.4 / 10.2%` | **`+0.088 / +0.027`** | **`PURE_5B_#1`** |
| `Pure DS-KDA 12S+6R` | `1293.1M` | `67.1K` (`50.2G`) | `124.9M` | `2.34007` / `2.40668` | `11.92` / `32.7%` / `47.40%` | `4.1/2.4/2.6/2.6/0.8%` | `7.0 / 45.3%` | `6.2 /` **`14.8%`** | **`+0.116 / +0.012`** | `PURE_6R_ABLATION` |
| `Pure DS-KDA Hub6 (L4-9)` | `1292.9M` | **`102.1K`** (`44.9G`) | **`31.9M`** | `2.34018` / `2.40683` | `11.99` / `33.1%` / **`48.51%`** | `1.7/1.0/1.0/1.0/1.2%` | **`11.7`** `/ 40.6%` | **`10.9`** `/ 12.5%` | `+0.016 / +0.004` | `SPARSE_HUB_TEST` |
| `Hyb Dense G64-Opt-H` | `1287.2M` | `112.5K` (`41.0G`) | `172.1M` | `2.33904` / `2.40731` | `11.89` / `30.7%` / `46.00%` | `14.9/5.8/2.6/2.4/0.8%` | `17.2 / 71.1%` | `18.8 / 16.4%` | — | `HYB_GDN_CTRL` |
| `Hyb Dense GDN2-H` | `1289.1M` | `104.5K` (`45.4G`) | `172.1M` | `2.33497` / `2.40351` | `11.89` / `32.8%` / `47.29%` | `7.2/9.9/6.2/5.3/2.0%` | `18.0 / 75.8%` | `17.2 / 8.6%` | — | `HYB_GDN2_CTRL` |
| `Hyb Dense KDA-H` | `1289.5M` | `107.8K` (`42.4G`) | `172.1M` | **`2.33108`** / **`2.39951`** | `11.89` / `31.9%` / `46.40%` | `3.4/2.6/1.0/2.2/1.6%` | `18.8 / 76.6%` | `17.2 / 11.7%` | — | `HYB_KDA_CTRL` |
| `Hyb DS-GDN-H 16S+2R` | `1287.3M` | **`107.4K`** (`42.3G`) | `189.6M` | `2.34558` / `2.41361` | `12.02` / `29.7%` / `47.83%` | `11.8/7.9/4.8/3.4/2.0%` | `17.2 / 75.0%` | `16.4 / 10.2%` | `+0.016 / +0.000` | `HYB_GDN_DS` |
| `Hyb DS-GDN2-H 16S+2R` | `1289.2M` | `93.0K` (`44.4G`) | `189.6M` | `2.33615` / `2.40366` | `11.94` / `28.9%` / `46.97%` | `12.3/13.9/`**`10.8`**`/5.3/0.8%` | `17.2 / 76.6%` | `15.6 / 10.2%` | `+0.009 / +0.000` | `HYB_GDN2_4K_#1` |
| **`Hyb DS-KDA-H 16S+2R`** | `1289.6M` | **`97.4K`** (`43.5G`) | `189.6M` | `2.33318` / `2.40195` | **`11.88`** / `31.4%` / `46.29%` | **`16.6/13.9`**`/7.0/4.6/1.6%` | **`21.1%`** `/ 74.2%` | **`21.9%`** `/ 11.7%` | `+0.009 / +0.000` | **`HYB_5B_CHAMP`** |
| `Hyb DS-KDA-H 12S+6R` | `1289.7M` | `82.0K` (`45.0G`) | `224.4M` | `2.33443` / `2.40177` | **`11.88`** / `31.3%` / `46.80%` | `12.3/9.9/4.3/4.1/1.6%` | `16.4 /` **`77.3%`** | `17.2 / 10.2%` | `+0.056 / +0.000` | `HYB_6R_INTERF` |

See complete Round 3 evidence (`§2A–§2E` audits, `374M` 6-point Head-Ratio & 2×2 decomposition, `KDA-128`, `374M 2.0B/8K` Equal-Wall-Time triad, Pass #5B, CUDA-Graph decode, and 4-stage attribution) in `iteration/state_moe_gdn_round1/ROUND3_SYNTHESIS_REPORT.md`.

---

## 2026-12-11 Round 2 Final `1.3B` Verdict Table (`1.5B` FineWeb-Edu Tokens, `seed=42`, `8×H20`, NVlabs GDN2 Recipe)

| Model (`<=1.3B`) | System & Layout | Params (Non-Emb) | Pri / Conf CE | Tok/s (`Wall`, HBM) | Eq-Wall CE (`@GDN/GDN-H`) | WT2 / LAM / MCQA | RULER (**BSWA**) | Decode `B1` (`Par`) | Causal `--d-to-b 64` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `GDN-1.3B` (Official) | Pure 18L FLA GDN | `1.2960B` (`1.1485B`) | `2.69362` / `2.74238` | `122.9k` (`206.4m`, `59.2G`) | `2.69362` | `19.75` / `17.1%` / `44.69%` | `1.01%` (`0.17%`) | `22.93ms` (`1.00`) | — | **`CONTROL`** |
| `GDN2-1.3B` (NVlabs) | Pure 18L GDN2 | `1.2972B` (`1.1497B`) | `2.68048` / `2.72729` | `115.3k` (`219.1m`, `67.6G`) | `2.69447` | `20.15` / `19.3%` / `45.46%` | `0.64%` (`0.17%`) | `26.38ms` (`1.00`) | — | **`STRONG_BASELINE`** |
| **`DS-Every2-v2-1.3B`** | Pure 9 GDN + 9 `DS-v2` | `1.2962B` (`1.1487B`) | **`2.67782`** / `2.72996` | **`120.9k`** (`208.2m`, **`56.6G`**) | **`2.67972`** | `19.01` / `18.1%` / `44.34%` | `5.97%` (`0.87%`) | `27.19ms` (`0.88`) | **`+0.02124`** | **`PARETO_#1_PURE_1.3B`** |
| **`DS-All18-v2-1.3B`** | Pure **18/18 Uniform** `DS-v2` | `1.2963B` (`1.1488B`) | `2.67974` / `2.73180` | `115.1k` (`218.4m`, `59.1G`) | `2.69212` | **`18.41`** / `18.7%` / `45.00%` | **`6.99%` (`2.95%`)** | `32.37ms` (`1.00`) | **`+0.05287`** | **`MEMORY_&_UNIFORM_#1`** |
| `GDN-H-1.3B` (Official) | 1:1 SWA + 9 GDN (`W=2048`) | `1.2951B` (`1.1476B`) | `2.64365` / `2.69767` | `117.8k` (`213.6m`, `56.2G`) | `2.64365` | `17.50` / `19.3%` / `44.66%` | `14.98%` (`3.30%`) | `21.54ms` (`1.00`) | — | **`HYBRID_CONTROL`** |
| `GDN2-H-1.3B` (NVlabs) | 1:1 SWA + 9 GDN2 (`W=2048`) | `1.2957B` (`1.1482B`) | **`2.62971`** / **`2.68415`** | `113.9k` (`221.2m`, `60.5G`) | **`2.63751`** | `17.26` / `21.5%` / `43.97%` | `11.77%` (`3.30%`) | `23.24ms` (`1.00`) | — | **`HYBRID_CE_BASELINE`** |
| **`DS-Late4-H-v2-1.3B`** | 1:1 SWA + 5 GDN + 4 `DS-v2` | `1.2952B` (`1.1477B`) | `2.64046` / `2.69581` | `117.0k` (`216.1m`, **`54.8G`**) | `2.64309` | `17.23` / `19.4%` / `44.29%` | `8.18%` (**`8.16%`**) | **`22.87ms`** (`1.00`) | `+0.00187` | **`BSWA_2.47x_HYBRID`** |
| **`DS-All9-H-v2-1.3B`** | 1:1 SWA + **9/9 Uniform** `DS-v2` | `1.2952B` (`1.1477B`) | `2.63856` / `2.69394` | `115.9k` (`218.3m`, `55.3G`) | `2.64340` | **`17.10`** / `20.5%` / **`45.40%`** | `9.47%` (`6.42%`) | `26.40ms` (`1.00`) | **`+0.01372`** | **`UNIFORM_HYBRID_CHAMPION`** |

See full tables (including `374M` `500M`, `2.0B`, native `8K`, `v1` controls, and `E=16` factorized ablations) in `iteration/state_moe_gdn_round1/ROUND2_SYNTHESIS_REPORT.md`.

---

## 2026-12-10 Final Wave 5A–9E Pareto Frontier & Scaling Verdict (`e31471de`, Same-Pod 8×H20 `worker-0`)

| Model | Architecture & Allocation | Same-Pod 4K / 16K Speed (`% Official G64`, Alloc HBM) | 500M Val CE (Pri / Conf) | 1B Val CE (Pri / Conf) | 2B or LC16K Val CE (`Delta vs G64`) | Memory Probes (`AR 1K_F16`, `OW`) | Route Health & Causal `gamma=0` (Conf) | Verdict |
|---|---|---|---|---|---|---|---|---|
| **`G64_official`** | 24L unmodified FLA GDN control | `100.00%` (`412.0 ms`, `23.87 G`) / `100.00%` (`401.2 ms`, `32.34 G`) | `3.10552` / `3.10585` | `2.85773` / `2.88388` | 2B `2.65772` / LC16K `2.77705` (ref) | 2B AR `20.8%`, OW `58.3%` / LC16K OW `37.5%–50.0%` | Dense (`1.0×` State) | **`CONTROL` (official FLA)** |
| **`G64_opt_abg`** | 24L `G64OptimizedLayer` (fused QKV+ABG, official chunk kernel) | `105.86%` (`389.2 ms`, `20.94 G`) / `105.16%` (`381.6 ms`, `29.37 G`) | `3.10432` / `3.10214` (eq-wall `532M` `3.05122`) | `2.85807` / `2.88355` | — | 1B AR `18.8%`, OW `54.2%–70.8%` | Dense (`1.0×` State) | **`EQUAL_INFRA_CONTROL`** |
| **`D_v2_late5_K4`** | 5L Exact-D (`L13,15,17,19,21`) + 19L `G64_opt`, `E=16, K_r=4` | **`101.23%`** (`407.1 ms`, `21.31 G`) / **`101.28%`** (`396.2 ms`, `28.68 G`) | **`3.10389`** / `3.10586` (`-0.00163` vs `G64`) | **`2.85602`** / `2.88468` (`-0.00171` vs `G64`, **`-0.00205`** vs `G64_opt`) | — | 1B AR `24.0%` (`1K_F4 28.1%`, `-6.2%` `g0`), OW `66.7%` | `E_eff 12.48` (`0/5` col), `gamma0` `+0.00292 -> +0.00738` (`64/64`) | **`PASS_FASTER_THAN_G64_PARETO`** |
| **`D_v2_late7_K4`** | 7L Exact-D (`L9,11,13,15,17,19,21`) + 17L `G64_opt`, `E=16, K_r=4` | **`99.52%`** (`414.0 ms`, `21.45 G`) / **`99.74%`** (`402.3 ms`, `28.97 G`) | **`3.09939`** / **`3.10304`** (`-0.00613` s3407, 3-seed pooled `-0.00093`) | **`2.85479`** / **`2.88353`** (`-0.00295` vs `G64`, **`-0.00329`** vs `G64_opt`) | 2B **`2.65670`** (`-0.00102`) / LC16K **`2.77232`** (**`-0.00473`** `[-0.00827,-0.00144]`) | 2B AR **`37.5%` (`+16.7%`)**, OW `3/3` / LC16K OW `4/4` **`+8.3%..+20.8%`** | `E_eff 12.05 -> 13.32 -> 13.64` (`0/7` col), `gamma0` **`+0.00295 -> +0.00667 -> +0.01065`**, LC16K `+0.00760` | **`PASS_OVERALL_CHAMPION`** |
| `D_every2_rms_cal_dz` | 12L Exact-D (`every_2`) + 12L GDN, `E=16, K_r=2` | `98.41%` (`418.7 ms` W9E `K2`) / — | `3.09973` / `3.10493` | `2.85672` / `2.88674` (Conf `+0.00286`) | Superseded by `D_v2_late7_K4` | 1B AR `31.3%` (`32`-trial protocol) | `E_eff 12.10`, `gamma0 +0.00868` | **`SUPERSEDED_BY_LATE7_K4`** |
| `D_v2_late7_K6` | Sparsity ablation (`E=16, K_r=6`, `37.5%` active) | `97.8%` (`421.5 ms` W8C) | `3.11755` / `3.11734` (`+0.01816` vs `K_r=4`) | Stopped (negative) | — | — | `rw=64.6%`, `gamma0` collapsed `10×` to `+0.00031` | **`STOP_LOSS_OVER_SMOOTHED`** |
| `D_v2_late7_K4_E32` | Capacity ablation (`E=32, K_r=4`, `12.5%` active) | `98.79%` (`417.1 ms`, `21.59 G`) | `3.11398` / `3.11649` (`+0.01459` vs `E=16`) | Stopped (negative) | — | 500M AR `14.6%` | `E_eff 23.28` (`0/7`), `rw=29.5%`, `gamma0 +0.00216` | **`STOP_LOSS_UNDER_COVERED`** |
| `CLS-SSE-D` / `SSE-D` (6 variants) | Dual-stream dense + episodic State MoE | `93.7%` (`439.9 ms`, `22.31 G`) | `3.10519–3.11238` (`CLS` `3.11153`) | Stopped (negative) | — | 500M AR `13.5%` | `rw=8.5%`, `sentinel=5.25%`, `gamma0 +0.00003` | **`STOP_LOSS_GRADIENT_BYPASS`** |

All 59 recoverable checkpoints (including `g64_2b.pt`, `d_v2_late7_k4_nomask_2b.pt`, `g64_1b_lc16k.pt`, `d_v2_late7_k4_nomask_1b_lc16k.pt`, `d_v2_late5_k4_s3407_1b.pt`, `g64_opt_s3407_1b.pt`, and all three 500M seed pairs) remain preserved on Ceph under `/mnt/cephfs/akseli/state_moe_ckpts/`.

---

## 2026-12-08/09 Sustained Exploration & 500M Confirmation Verdict Table (`d8371e23`, `b2_ga2` Clean Same-Pod 8×H20)

| Model | Architecture & Kernel Path | Clean 8×H20 Wave 3B (`% G64`, P50, VRAM) | 250M Val CE (`Delta vs G64`, 95% CI) | 500M Val CE (`Delta vs G64`, `2049..4096`) | Route Health (`E_eff min/med`, `col<2`) | Causal `gamma=0` (`250M / 500M`) | Final Verdict |
|---|---|---|---|---|---|---|---|
| **`G64`** | Official FLA GDN control (unmodified) | `100.00%` (`413.49 ms`, `18.10 GiB`) | `3.39518` (ref, PPL `29.82`) | `3.10552` (ref, PPL `22.32`) | Dense (`1.0×` State) | N/A | **`PASS` (control)** |
| **`D_every2_rms_cal_dz`** | 12L Exact `D` + 12L GDN, `rms_dyn`, `init_gamma=1.0`, deadzone bias `max=2.0` | **`93.99%`** (`439.93 ms`, `18.58 GiB`) | **`3.38285`** (**`-0.01233`** `[-0.01592, -0.00887]`) | **`3.09973`** (**`-0.00579`**, `b3 -0.00895`) | `9.81/12.04`, **`0/12`** (`6.5×` eff) | **`+0.00324` / `+0.00516`** | **`PASS_EXCEEDS_G64` (#1 Champion)** |
| **`B_sg_every2_rms_cal_dz`** | 12L Scalar-Gamma Boundary `B` (`M=64`) + 12L GDN, `rms_dyn`, deadzone bias | **`95.57%`** (`432.66 ms`, `18.54 GiB`) | **`3.39984`** (`+0.00466` `[+0.00188, +0.00730]`) | **`3.10586`** (**`+0.00034`**, `b3 -0.00267`) | `9.63/11.55`, **`0/12`** (`6.3×` eff) | **`+0.00261` / `+0.00350`** | **`PASS_STRETCH` (Matches G64 @ 95.6%)** |
| **`D_every3_rms_cal_dz`** | 8L Exact `D` + 16L GDN, `rms_dyn`, deadzone bias | **`95.68%`** (`432.18 ms`, `18.42 GiB`) | **`3.40185`** (`+0.00668` `[+0.00483, +0.00853]`) | Not extended (250M) | `10.33/11.91`, **`0/8`** | `+0.00079` / — | **`PASS_STRETCH` (`<=0.02` @ 95.7%)** |
| **`S_every2_cal_dz`** | 12L Exact Static `S` + 12L GDN, deadzone bias | **`98.42%`** (`420.13 ms`, `18.39 GiB`) | `3.42213` (`+0.02695` `[+0.02524, +0.02866]`) | `3.12561` (`+0.02009`, `b3 +0.01986`) | `8.93/11.26`, **`0/12`** | Static (`0`) | **`PASS_ALL_GATES` (Static Control @ 98.4%)** |
| **`D_H4_rms_cal_dz`** | 24L 50/50 head-split (`4 shared + 4 routed`), fused head kernels | **`88.09%`** (`469.38 ms`, `18.27 GiB`) | **`3.39157`** (**`-0.00361`** `[-0.00697, -0.00049]`) | Not extended (250M) | `9.46/11.90`, **`0/24`** | **`+0.00827`** / — | **`PASS_QUALITY_BEATS_G64`** (`-1.9%` vs 90% speed) |
| **`D_midcore12_rms_cal_dz`** | 12L contiguous `L10..21` Exact `D`, `rms_dyn`, deadzone bias | **`94.05%`** (`439.64 ms`, `18.57 GiB`) | `3.41201` (`+0.01683` `[+0.01383, +0.01970]`) | Not extended (250M) | `10.48/12.16`, **`0/12`** | `+0.00498` / — | **`PASS_STRETCH`** (dominated by interleaved `D_every2`) |
| **`S` (full 24L)** | 24L strict static `S` Wave 3B | **`97.12%`** (`425.74 ms`, `18.69 GiB`) | `3.45973` (`+0.0659` at `c3b60792`) | N/A | `1.31/10.56`, `3/24` (`max=2.0`) | Static (`0`) | **`PASS_SPEED_18X`** (`97.1%` G64) |
| **`D` (full 24L)** | 24L strict exact `D` Wave 3B | **`89.03%`** (`464.46 ms`, `19.08 GiB`) | `3.44479` (`+0.04961` Wave 1 `max=2.0`) | N/A | `1.03/7.10`, `6/24` (`max=2.0`) | `+0.00003` (placebo) | **`PASS_SPEED_277X`** (superseded by `D_every2_rms`) |
| **`D_H2_cal_dz`** | 24L `2 shared + 6 routed`, unnormalized dyn | `86.22%` (`479.59 ms`, `18.70 GiB`) | `3.40897` (`+0.01379`) | N/A | `10.39/11.34`, `0/24` | `-0.00003` (placebo) | **`PARTIAL`** (placebo dynamic, dominated by `D_every2`) |
| **`M2`** (24L) | 24L coupled `W1/R2` Wave 2 | `94.80%` (`436.58 ms` W2, `19.74 GiB`) | `3.48932` (`+0.09414`) | N/A | `11.53/14.43`, `0/24` | Static (`0`) | **`FAIL_QUALITY`** (`+0.094`) |
| **`D_RR4_rms_cal_dz`** | 24L Top-4 static prefilter + dynamic rerank | `84.75%` (`488.37 ms` W2, `19.75 GiB`) | `3.49552` (`+0.10034`) | N/A | `7.62/11.61`, `0/24` | `+0.00777` | **`REJECTED`** (Top-4 prefilter harms early learning) |

---

## 2026-12-08 Final Aligned 250M Status (`c3b60792`, `bfloat16-mixed` FP32-Master, `1,081,080` Val Tokens)

| Model | Math / Code | BF16 Fwd/Bwd & Causality | Production Path | 8×H20 100-Step Steady-State (`% G64`, VRAM) | 250M Val CE (`Delta vs G64`, 95% CI) | 250M 24L Route Health | Strict Verdict | Remaining Gap |
|---|---|---|---|---|---|---|---|---|
| **`G64`** | Official FLA GDN control | PASS (official) | PASS (`LOCAL`) | `527.4 ms` / P90 `532.5 ms`, `248,544 tok/s` (**`100.0%`**), `14.40 GiB` | **`3.3938`** (`0.0000` ref, PPL `29.78`) | N/A | **`PASS` (control)** | Reference control |
| **`M1`** | Strict M1 `W1=R1` + fused varlen + FP32 router bias | PASS (13/13 pytest + `t=97` causality) | PASS (`LOCAL`, same Pod as G64) | **`561.9 ms`** / P90 `564.9 ms`, `233,264 tok/s` (**`93.9%`**, `13.23 GiB`) | `3.6272` (`+0.2334 [+0.2245, +0.2427]`) | **PASS**: `E_eff 13.85/15.34`, `p_max 0.134`, `0/24 <2` | **`PARTIAL`** (speed+health PASS, quality FAIL) | Read Top-1 stream isolation causes `+0.233 nats` gap |
| **`S`** | Strict S `W1/R2` + BF16 TC owner readout/VJP + FP32 router bias | PASS (13/13 pytest + `t=97` causality) | PASS (`worker-2`, `12.5×` vs legacy) | **`617.7 ms`** / P90 `624.8 ms`, `212,204 tok/s` (**`85.4%`**, `13.68 GiB`) | `3.4597` (`+0.0659 [+0.0637, +0.0682]`) | `E_eff 1.31/10.56`, `p_max 0.958`, `3/24 <2` (`0/24` through 150M) | **`PARTIAL`** | `-4.6%` vs `90%` G64 speed; `+0.016` vs `0.05` CE; `router_bias_max=2.0 < sqrt(15)` |
| **`B`** | Strict B boundary `M=64, r=4` + zero-copy TC window + index adjoint | PASS (13/13 pytest + `t=97` causality) | PASS (`3.4×` speed / `1.8–3×` VRAM vs legacy) | `72.7%` 1GPU / `71.4%` `LOCAL` (`1,040.3 ms` on contended `worker-1`), `14.02 GiB` | `3.4656` (`+0.0718 [+0.0695, +0.0743]`) | `E_eff 1.39/6.91`, `p_max 0.946`, `2/24 <2`, `Dyn/Stat 4.87`, `Flip 28.8%` | **`PARTIAL`** | Dominated by `D` on both Val CE (`+0.0195`) and speed |
| **`D`** | Strict D exact projected `P_t` (`r=4, C_t=64`) + zero-copy TC window | PASS (13/13 pytest + `t=97` causality) | PASS (`worker-2`, **`177×`** vs legacy) | **`726.2 ms`** / P90 `733.1 ms`, `180,498 tok/s` (**`72.6%`**, `15.33 GiB`) | **`3.4461`** (**`+0.0523 [+0.0502, +0.0544]`**, `2049..4096: +0.0505`) | `E_eff 1.03/9.01`, `p_max 0.997`, `3/24 <2`, `Dyn/Stat 0.037`, `Flip 7.7%` | **`PARTIAL`** (best State MoE quality!) | `+0.0023` above `0.05` CE gate; `72.6%` vs `90%` G64 speed; `3/24` late concentration |
| **`D_RMS`** | Versioned `D_RMS`: `RMSNorm_E(q_dyn @ P_t) * scale` | PASS (13/13 pytest + `t=97` causality) | PASS (`73.5%` 1GPU, zero overhead vs D) | `73.5%` 1GPU (`1,062.4 ms` on contended `worker-0`), `13.92 GiB` | `3.4550` (`+0.0612 [+0.0584, +0.0639]`, beats S & B!) | `E_eff 1.09/8.97`, `p_max 0.989`, `3/24 <2`, `Dyn/Stat 2.23`, `Flip 63.2%`, `sentinel 1.04%` | **`PARTIAL`** | Beats `S` (`-0.0048`) & cuts empty reads `3.4×`, but step-0 noisy flips trail `D` (`+0.0088`) |

---

## Historical Prior-State Snapshot (Pre-Convergence)

The table tracks the new refinement contract. Historical Round 1 results remain available in the old run directories and are not strict current acceptance by themselves.

| Model | Math/code | BF16 forward | BF16 backward | Causal/gradient gate | Production path | Route health | H20 profile | 250M aligned refinement | Status | Owner / next gate |
|---|---|---|---|---|---|---|---|---|---|---|
| G ordinary GDN | Official FLA GDN historical control | Historical pass | Historical pass | Historical pass | Historical pass | N/A | 8x H20 FineWeb warmed full model: P50 0.506457s, P90 0.511819s, 258,801.68 global tok/s, 8.0576 GiB max-rank allocated; G64 operator T4096 2.083M tok/s | Historical 250M only, 32,768-token validation | PARTIAL | G / >=1,048,576-token validation and aligned refinement record |
| M shared MoM | Historical M2 plus committed coupled M2 flags and compact dispatch dedup; new strict M1 Write1=Read1 varlen path | M2 small H20 backward and M1 BF16 operator pass | M2 backward and M1 aligned 8-GPU DDP gates pass | Partial | M2 has a current aligned 8-GPU full-model entry; M1 has a current optimizer-inclusive aligned entry; formal training pending | M1 sigmoid, softmax_top1, and noise probes collapse after 25M. EMA bias interval-1 and interval-8 probes pass route guardrails. M2 no-bias probe collapses with E_eff min 1.011, while M2 interval-8 EMA bias reaches E_eff min 2.740, median 14.261, no layer below 2, max share 0.714. | M1 base P50 0.679083s, 0.746 G64; interval-4/8 bias P50 0.731866/0.730470s, about 0.692 G64; M2 base P50 0.775296s, 0.653 G64; M2 bias P50 0.789811s, 0.641 G64 | Historical 250M only, Delta CE +0.0811 on 32,768 tokens | BLOCKED/PARTIAL | M1/M2 bias quality and efficiency tradeoff; common loss validation; aligned 250M training |
| S independent static | Aligned shared backbone, sentinel-first owner-major WritePlan/ReadPlan, write-only WY/UT, explicit owner-query-tile forward and fused BV64 Triton VJP | T512/T2048/T4096 normalized BF16 owner-tile edge relative RMS below 8.7e-8 and finite; fused VJP component parity passes all seven gradient outputs | Owner-major VJP T512 finite, P50 13.573ms, output RMS 1.48e-5, final-State RMS 2.07e-4; all gradient relative RMS below 2.2e-5 | PASS_H20_OWNER_VJP | Current metadata-fixed per-edge baseline P50 8.929s stable; runtime-tile exact candidate P50 7.730s, P90 13.441s, 16,956.2 tok/s, 8.012 GiB | Collapse suspected | Isolated owner-tile forward 3.25x/5.20x/6.28x faster at T512/T2048/T4096; full-model candidate median 0.065 G64 with unresolved step-tail variance | Historical 250M only, Delta CE +0.1480 on 32,768 tokens | BLOCKED/PARTIAL | S / eliminate full-model tail variance and close efficiency gap toward >=0.90 G64, route training, aligned quality gates |
| B boundary dynamic | B3 index-only checkpoints plus optimized compact write scan, cached backward probe metadata, fixed-route write-only WY/UT and causal sparse-readout prototype | Real-shape BF16 operator pass; fixed-route H20 T512 parity pass | Isolated P0 gradient equivalence and T4096 finite gradients pass; dynamic route-batched chunkwise backward finite and reference-aligned; dynamic DDP full-model smoke now runs | Partial | Current dynamic DDP no-checkpoint path with probe-layout reuse is the fastest current source profile; static-graph path still fails reducer hooks; fixed-route prototype excludes dynamic routing/backward | Collapse suspected | Latest current-source P50 2.327s, 56,318 tok/s, 25.074 GiB, 0.218 G64; prior no-checkpoint profile P50 2.475s, 0.205 G64 | No 250M aligned run | BLOCKED/PARTIAL | B / algorithmic efficiency toward >=0.90 G64; static production graph; dynamic production backward; route quality |
| D exact projected | D2 transition-first Triton, causal mask, saved selected IDs, official final-state adjoint partial, compact transition adjoint bridge, bounded selected-state replay | D2 forward pass and aligned layer gate | Saved-ID reference backward and official final-state partial H20 pass; sparse readout VJP, owner bridge, CPU/FP32 raw transition adjoint, compact H20 VJP finite gate, mode-split/full parity, dWriteGate gate, fixed-route/dynamic exact autograd, vectorized selected-state VJP, original exact Triton autograd, aligned layer backward, and formal-geometry 5/5 H20 tests pass | Rank=-1 and saved-ID consistency passed H20 | Exact original Triton backward uses a saved selected-state checkpoint with shared compact VJP; selected replay now uses chunk entry state; aligned layer entry and the reentrant-checkpointed 24-layer smoke use the current Triton transition path without reference backward | One-step H20 route snapshot has E_eff write min 14.28/median 15.07, max write share 0.132, read/write overlap 0.134, and dynamic/static score ratio about 0.0006; this is diagnostic only | Bounded replay H8/K64/V128/T4096 P50 1.224299s, 3,346 tok/s, 4.658 GiB; aligned layer P50 1.234691s, 4.729 GiB; 24-layer H1024/T4096 8xH20 smoke P50 128.557s, 1,020 tok/s, 8.726 GiB, 0.00394 G64; formal H20 tests 5/5 | No formal run | BLOCKED/PARTIAL | E-padded projected-state routing, selected-state/readout efficiency, route evolution beyond one step, aligned 340M training |

## Shared precision contract

Formal work uses BF16 inputs and outputs with FP32 accumulation, gate/decay arithmetic, and optimizer precision where required. FP64 recurrent state, FP64 reverse adjoint, and full-FP32 formal training are excluded.

## Acceptance files

- `REFINEMENT_ACCEPTANCE.csv`
- `REFINEMENT_REPORT.md`
- `REFINEMENT_ROUTE_SUMMARY.csv`
- `analysis/aggregate_route_diagnostics.py`

A candidate is not marked PASS until the applicable mathematical, causal, production-path, H20 performance, route, and aligned validation requirements are all evidenced.
