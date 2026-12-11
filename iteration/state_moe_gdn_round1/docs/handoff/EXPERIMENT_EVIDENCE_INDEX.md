# State MoE — Experiment Provenance & Evidence Index (`EXPERIMENT_EVIDENCE_INDEX.md`)

> Traceable index linking every major historical experiment to its exact config, seed, token budget, Git/Ceph SHA, raw JSON path (under `$REPO/iteration/state_moe_gdn_round1/runs/`), Ceph checkpoint (`/mnt/cephfs/akseli/state_moe_ckpts/`), and audited findings.
> **Provenance Note**: `unified_train_eval.py` recorded Ceph `git_sha = 6563a903` on all 65 JSONs because Ceph Git HEAD remained pinned while source overlays were synced; per-file `source_sha256` inside each JSON & checkpoint is the authoritative code fingerprint, and `EXPERIMENTS.csv` maps each run to the corresponding local Mac commit SHA.

---

## 1. Master Ledgers & Aggregated Summary Files

| File (under `$REPO/iteration/state_moe_gdn_round1/`) | Scope / Rows | Key Notes |
| :--- | :--- | :--- |
| `EXPERIMENTS.csv` | 276 rows | Master run table (Phase 0 bring-up → Wave 9E 2B/LC16K); maps `run_id`, `code_sha`, `val_ce`, `tokens_per_s`, `raw_path`. |
| `GPU_JOBS.csv` | 311 rows | Cluster job ledger across legacy `2102819` (`fla4`, killed Dec 9) and active `2084508` (`fla3_0730`). |
| `REFINEMENT_ACCEPTANCE.csv` | 57 rows | Per-variant gate audit (correctness, throughput, route health, quality, terminal status). |
| `REFINEMENT_ROUTE_SUMMARY.csv` | 2 rows | Legacy Dec 5 naive S/B collapse baseline (`12/24` & `7/24` layers $E_{\text{eff}} < 2$). |
| `runs/wave9e_master_summary_20261210/wave9e_master_summary_20261210.json` | Master JSON | Canonical bootstrap CIs (Primary & Confirmatory), Wave 8C/9E same-pod benches, W2 operator profile, 60 intervention entries, 64 long-context entries. |
| *(Note: `CHECKPOINTS.md`)* | **Does NOT exist in repo** | Authoritative live inventory is `/mnt/cephfs/akseli/state_moe_ckpts/` (59 files, 247 GiB) + §4 below. |

---

## 2. Formal Training & Scaling Runs (Raw JSON Verified)

| Stage / Run ID | Candidate & Schedule | Seed | Budget (`T`, Steps, Tokens) | Raw JSON (under `runs/`) | Ceph Checkpoint (`state_moe_ckpts/`) | Audited Primary / Conf Val CE & Verdict |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **Phase 1 Bring-Up** | `G_ordinary_gdn` / `M_shared_mom` (pre-align) | 3407 | `T=4096`, `1907` (`250M`, 16 GPU) | `{gdn,mom}_340_250M_formal_16gpu/summary.json`, `gm_validation_ce_20261205/raw_results.json` | *(legacy Dec 5)* | `3.3982` vs `3.4793` (only 32K val tokens; **superseded** by aligned 6-way) |
| **250M Aligned-6** | `G64`, `M1`, `S`, `B`, `D`, `D_rms` (All-24L) | 3407 | `T=4096`, `1907` (`250.0M`) | `train_250m_aligned6_32gpu_20261208/{g64,m1,s,b,d,d_rms}.json`, `summary_analysis.json` | *(screening)* | `G64 3.3938` > `D 3.4461` > `D_rms 3.4550` > `S 3.4597` > `B 3.4656` > `M1 3.6272` (**Retire All-24L & M1**) |
| **Wave 1–2 250M** | `M2`, `D`, `D_int`, `D_e4`, `D_h2`, `G64` | 3407 | `T=4096`, `1907` (`250.0M`) | `train_250m_wave{1_3pods,2}_20261208/*.json` | `m2_250m.pt`, `d_250m.pt`, `d_e4_cal_dz_250m.pt`, `d_h2_cal_dz_250m.pt`, `g64_250m.pt` | `M2 3.4893` (**Retire M2**); `G64 3.3952`; `D_h2 3.4090` |
| **Wave 3–4A 250M** | `D_every2`, `D_h4`, `B_sg_every2`, `D_every3`, `D_midcore12`, `S_every2`, `D_rr4` | 3407 | `T=4096`, `1907` (`250.0M`) | `train_250m_wave{3,4a}_20261208/*.json`, `summary_250m_all14.json` | `d_every2_rms_cal_dz_250m.pt`, `b_sg_every2_rms_cal_dz_250m.pt`, `s_every2_cal_dz_250m.pt`, etc. | **`D_every2 3.38285`** (`-0.01233` vs `G64 3.39518`, `177/264` wins! First decisive beat!) |
| **Wave 4B 500M** | `G64`, `D_every2`, `B_sg_every2`, `S_every2` | 3407 | `T=4096`, `3814` (`499.9M`) | `train_500m_wave4b_20261208/*.json`, `summary_500m_all4.json` | `{g64,d_every2_rms_cal_dz,b_sg_every2_rms_cal_dz,s_every2_cal_dz}_500m.pt` | `D_every2 3.09973` (`-0.00579` vs `G64 3.10552`, `-0.02588` vs `S_every2 3.12561`) |
| **Wave 5B 1B** | `G64`, `D_every2`, `B_sg_every2` | 3407 | `T=4096`, `7629` (`999.9M`) | `train_1b_wave5b_20261209/{g64,d_every2_rms_cal_dz,b_sg_every2_rms_cal_dz}_1b.json` | `g64_1b.pt` ✓, `d_every2_rms_cal_dz_1b.pt` ✓, `b_sg_every2_rms_cal_dz_1b.pt` | `D_every2 2.85672 / 2.88674` beats `B_sg 2.85996 / 2.88841`; beats `G64 2.85773` on Pri (`-0.00101`), lags Conf (`+0.00286`) |
| **Wave 6A–6B 500M** | `Late7 ph/clean/mt`, `Mid10`, `E32`, `r8`, `H2` | 3407 | `T=4096`, `3814` (`499.9M`) | `train_500m_wave{6a,6b}_20261209/*.json` | `d_v2_late7_clean_dt1_500m.pt`, etc. (8 ckpts) | `Late7 clean dt1 = 3.10155` (`408.0ms`); **`dt=0.35` rejected** (`+0.008–0.012`) |
| **Wave 7 500M** | `Simplex + Gram sep` (2) & `SSE-D` dual-stream (6) | 3407 | `T=4096`, `3814` (`499.9M`) | `train_500m_wave7_20261209/*.json` | `d_v3_*_500m.pt`, `sse_d_*_500m.pt` (8 ckpts) | `3.1052–3.1232` (**All stop-loss rejected**: simplex hurts; dual-stream starves routing) |
| **Wave 8 500M** | `CLS-SSE-D`, `D_v2_every2 K2/K4`, **`D_v2_late7_K4_nomask`** | 3407 | `T=4096`, `3814` (`499.9M`) | `train_500m_wave8_20261210/*.json` | `d_v2_late7_k4_nomask_500m.pt`, `cls_sse_d_..._500m.pt`, etc. (5 ckpts) | **`Late7-K4 = 3.09939 / 3.10304`** (`-0.00613` Pri / `-0.00281` Conf vs G64); `CLS-SSE-D` `gamma0=+0.00003` (**Permanent stop-loss**) |
| **Wave 9 500M Multi-Seed & Ablats** | `Late7-K4` & `G64` (`s1234`, `s2026`), `Late5-K4`, `G64_opt`, **`G64_opt eqwall 532M`**, `K6`, `E32` | 3407, 1234, 2026 | `T=4096`, `3814` (`499.9M`) / `4056` (`531.6M`) | `train_500m_wave9_20261210/*.json` (9 files) | 9 ckpts (`d_v2_late5_k4_s3407_500m.pt`, `g64_opt_s3407_eqwall_532m.pt`, etc.) | **3-seed pooled**: `-0.00093` Pri / `+0.00229` Conf (`s2026` lost); **`G64_opt 532M eqwall`**: `3.0512 / 3.0809`; **`K6` (`3.1176`) & `E32` (`3.1140`) rejected** |
| **Wave 9 1B Frontier** | **`D_v2_late7_K4`**, **`D_v2_late5_K4`**, `G64_opt` | 3407 | `T=4096`, `7628` (`999.8M`) | `train_1b_wave9_20261210/*.json` | `d_v2_late7_k4_nomask_1b.pt` ✓, `d_v2_late5_k4_s3407_1b.pt` ✓, `g64_opt_s3407_1b.pt` ✓ | **`Late7-K4 = 2.85479 / 2.88353`** (`-0.00295` vs G64, `-0.00329` vs `G64_opt`, `-0.00194 / -0.00321` vs `D_every2`); **`Late5-K4 = 2.85602 / 2.88468`** (`101.23%` G64 speed) |
| **Wave 9 2B Scaling** | **`D_v2_late7_K4`** vs `G64` | 3407 | `T=4096`, `15256` (`1.9996B`) | `train_2b_wave9_20261210/{d_v2_late7_k4_nomask_2b,g64_2b}.json` | `d_v2_late7_k4_nomask_2b.pt` ✓, `g64_2b.pt` ✓ | **`2.65670` vs `2.65772`** (`-0.00102`, leads all 10 ckpts); Conf tied (`2.71118` vs `2.70992`); **`AR 37.5% vs 20.8%`**, **`OW 3/3`**, **`gamma0 +0.01065`**, **`shuf +0.02103`** |
| **Wave 9 Real `LC16K`** | **`D_v2_late7_K4`** vs `G64` (continued from 1B) | 3407 | `T=16384`, `+1907` steps (`1.00B→1.25B`) | `train_lc16k_wave9_20261210/{d_v2_late7_k4_nomask_1b_lc16k,g64_1b_lc16k}.json` | `d_v2_late7_k4_nomask_1b_lc16k.pt` ✓, `g64_1b_lc16k.pt` ✓ | **`2.77232` vs `2.77705`** (**`-0.00473 [-0.00827, -0.00144]`**, `pos_8193+ -0.00619`!), **5/5 streaming wins**, **4/4 OW sweep** |

*(✓ = Zip-header verified resumable on Ceph `2026-12-10` with full `model` + `optimizer` + `rng_cpu/cuda` + `source_sha256`.)*

---

## 3. Benchmarks, Profiling, Interventions & Long-Context Eval Records

| Category | Raw Directory (under `$REPO/iteration/state_moe_gdn_round1/runs/`) | Authoritative Contents |
| :--- | :--- | :--- |
| **Same-Pod 4K & 16K Bench (`w0`)** | `wave9_final_samepod_bench_w0_20261210/` (10 `b4k_*`/`b16k_*` JSONs) + `wave8c_samepod_bench_w0_20261210/` | Official `G64` (`412.04ms / 401.24ms`), `G64_opt` (`389.23ms / 381.57ms`), `Late5-K4` (`407.05ms / 396.16ms`, `101.23% / 101.28%`), `Late7-K4` (`414.04ms / 402.28ms`, `99.52% / 99.74%`). |
| **Single-Layer Op Profile (`w2`)** | `wave9_final_samepod_bench_w0_20261210/operator_layer_profile_w2.json` | 16 layer configs (`B2 T4096` & `B1 T16384`) + PyTorch CUDA profiler on `D_E16_K4 L17 2B` (`4.389ms`, split VJP = `0.733ms` / `16.7%`). |
| **Causal Interventions** | `wave5a_interventions_20261209/`, `wave5b_eval_1b_20261209/`, `eval_wave8b_20261210/`, `eval_wave9_20261210/*_conf_int.json` | Confirmatory Val CE + global/block/per-layer `gamma=0`, `content_shuffle` (expert & time), `D→B` (`M32/64/128`), `ep_gate=0`, `static_rerank_recall`, layer stats. |
| **Long-Context, AR, OW & Decode** | `wave5a_longctx_20261209/`, `wave5b_eval_1b_20261209/*_long.json`, `eval_wave8b_20261210/*_long16.json`, `eval_wave9_20261210/*_long16*.json` | Streaming `4K→64K` CE (`n=16`), AR (`L1K..16K, F4..32`, `n=24`), Key Overwrite (`L1K..16K`, `n=24`), PyTorch O(1) decode parity & latency (`B1/B8`). |
| **Wave 10A Raw Probe** | `<LOCAL_DOCS>/Moe State.md` L118,886–119,120 (job `r2_probe_baselines_and_2b_audit_20261210`) | 2B checkpoint per-layer `HL_tk/HL_ev/gamma/router_bias` audit + single-layer baseline speeds (`GDN`, `G64_opt`, `SWA_w2048`, `GDN2`, `KDA`). |

---

## 4. Resumable Ceph Checkpoint Directory Summary (`/mnt/cephfs/akseli/state_moe_ckpts/`, 59 files, 247 GiB)

- **Key 2B Checkpoints**: `g64_2b.pt`, `d_v2_late7_k4_nomask_2b.pt` (`step=15256`, `1.9996B` tok, `seed=3407`).
- **Key LC16K Checkpoints**: `g64_1b_lc16k.pt` (`step=9536`), `d_v2_late7_k4_nomask_1b_lc16k.pt` (`step=9535`).
- **Key 1B Checkpoints**: `g64_1b.pt`, `g64_opt_s3407_1b.pt`, `d_every2_rms_cal_dz_1b.pt`, `b_sg_every2_rms_cal_dz_1b.pt`, `d_v2_late5_k4_s3407_1b.pt`, `d_v2_late7_k4_nomask_1b.pt`.
- **500M Checkpoints (32 files)**: Includes 3-seed pairs (`s3407`, `s1234`, `s2026`), `g64_opt_s3407_eqwall_532m.pt`, `Late5-K4`, `K6`, `E32`, `SSE-D`/`CLS-SSE-D`, `simplex`, `Mid10`, `D_every2`, `B_sg_every2`, `S_every2`.
- **250M Checkpoints (17 files)**: Full Wave 1–4A screening suite.


---

## Round 2 Experiment Evidence Index (2026-12-11, Unified `seed=42`)

- **Master Synthesis Report**: `iteration/state_moe_gdn_round1/ROUND2_SYNTHESIS_REPORT.md`
- **Updated Ledgers**: `iteration/state_moe_gdn_round1/EXPERIMENTS.csv` (`+55` R2 rows) & `GPU_JOBS.csv` (`+143` R2 job records)
- **Checkpoints on Ceph**: **55** full checkpoints (`354 GiB`) in `/mnt/cephfs/akseli/state_moe_ckpts/r2/`
- **Raw JSON Directories** (all under `iteration/state_moe_gdn_round1/runs/`):
  - `wave10b_verify_20261210/`: `verify_and_bench.json` (89/89 pytest, Adaptive-K op microbench, 24L decode bench, prefill-decode parity).
  - `r2_wave11a_500m_s42/`: 8 train JSONs + 8 eval JSONs (374M 500M Pure & Hybrid baselines + vanilla Late7/All24/All12).
  - `r2_wave11b_500m_s42/`: 8 train JSONs + 37 eval JSONs (GDN2, KDA, Dual-System `h2shared_ew_e8`, `Late5-H`, `Entmax15 K6 tgt=2.4`).
  - `r2_wave11c_500m_s42/`: 7 train JSONs + 16 eval JSONs (`H4+H4 head-EW` factorized proof, `DS-Every2-v1`, `DS-All24-v1`, `Hyb-Late5-H4`, `Hyb-All12-H4`).
  - `r2_wave12_2b_s42/`: 8 train JSONs + 23 eval JSONs (`374M 2.0B` Pure Linear & 1:1 SWA Hybrid quartets + causal interventions).
  - `r2_wave13_8k_s42/`: 4 train JSONs + 6 eval JSONs (`374M` native `T=8192` `500M` Pure & Hybrid pairs).
  - `r2_wave14_1p3b_s42/`: 8 train JSONs + 30 eval JSONs (`1.3B 1.5B` Pure Linear & 1:1 SWA Hybrid `v1` quartets + `decode_bench_1p3b*.json` + causal).
  - `r2_wave15_negeig_s42/`: 8 train JSONs + 16 eval JSONs (`NegEig` ablations, `DS-StateMoE-v2` 374M discovery `3.07217`, AND exact `E=16 K=6 Softmax` `3.08888` + `E=16 Entmax15 tau=6.5 tgt=3.0` `3.10099` factorized ablations).
  - `r2_wave16_v2_1p3b_s42/`: 4 train JSONs + 24 eval/causal/decode JSONs (complete `1.3B 1.5B` `DS-StateMoE-v2` suite: `DS-Every2-v2`, `DS-All18-v2`, `DS-Late4-H-v2`, `DS-All9-H-v2`).
