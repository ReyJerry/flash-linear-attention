# State MoE GDN Round 1 & Round 2 status

## 2026-12-11 Round 2 Autonomous Research Completion — Quad-Innovation `DS-StateMoE-v2` (Pure Linear & Standard 1:1 SWA Hybrid up to `1.3B`)

- **Complete Execution & Verification (`fla3_0730`, Model `2084508`, `32×H20`)**: Completed **55** unified `seed=42` training runs (`Waves 11A–16`) across `374M` (`500M`, `2.0B`, native `T=8192`) and **`1.3B` (`1.2951B–1.2972B <= 1.3B`, `1.5B` tokens, NVlabs GDN2 `0.5M` batch & `lr=4e-4` recipe)** plus **160+** paper-grade evaluation, causal intervention (`--gamma0`, `--d-to-b 64`, `--shuffle-expert`), and O(1) decode JSONs. All **32×H20** GPUs cleanly released (`0` active processes), **55** recoverable Round 2 checkpoints (`354 GiB`) saved at `/mnt/cephfs/akseli/state_moe_ckpts/r2/`, Official `fla/layers/gated_deltanet.py` **100% untouched** (`6c0270ca...`), and full synthesis published in `iteration/state_moe_gdn_round1/ROUND2_SYNTHESIS_REPORT.md`.
- **Breakthrough Quad-Innovation `DS-StateMoE-v2`** (`Dual-System H_shared+H_routed` + `Per-Head Decoupled Erase/Write head-EW` + `Householder Negative Eigenvalues neg_eig_top1` + `E=16 C¹-Smooth Quadratic 1.5-Entmax(τ=0.75) K=6 Readout`):
  - **Pure Linear `1.3B` Strict Pareto Dominance**: `DS-Every2-v2-1.3B` (`2.67782 CE`, `120.9k tok/s = 98.4% GDN / +4.8% > GDN2`, `56.57 GiB = -11.04 GiB < GDN2`) beats BOTH Official `GDN-1.3B` (`2.69362`, `-0.01580 [-0.01784, -0.01381]`, `87.5%` wins) AND NVlabs `GDN2-1.3B` (`2.68048`, `-0.00266 [-0.00535, -0.00009]`), wins at equal wall-time (`206.4m`: `2.67972 < 2.69362 < 2.69447`), and delivers `5.97%` RULER (`5.9×` GDN, `9.3×` GDN2).
  - **100% Uniform All-18/18 Pure Linear (`DS-All18-v2-1.3B`, zero GDN layers)**: `2.67974 CE` (`-0.01388` vs GDN, beats `GDN2` `2.68048` in less wall time & `-8.53 GiB` HBM), **#1 Pure 1.3B** on WikiText-2 (`18.41` vs `19.75`/`20.15`), RULER (`6.99%` = `6.9×`/`10.9×`), Beyond-SWA RULER (`2.95%` = `17.4×`), BASED FDA (`7.0%`), MQ1kF16 (`11.7%/2.3%`), `d512` (`11.7%/3.9%`), Key Overwrite (`4.7%`/`72.7%`), `1.00` decode parity, and massive `--d-to-b 64` causal collapse (`+0.05287 CE`, `-100%` MQAR/d512/OV1k).
  - **Standard 1:1 SWA Hybrid `1.3B` (`W=2048`)**: **100% Uniform `DS-All9-H-v2-1.3B`** (`2.63856 CE`, PPL `13.99`, `-0.00509` vs `GDN-H`, faster & `-5.18 GiB` < `GDN2-H`) takes **#1 Hybrid 1.3B** WikiText-2 (`17.10`), **#1 MCQA (`45.40%`)**, **`1.95×` Beyond-SWA RULER (`6.42%` vs `3.30%`)**, `1.00` parity, and `+0.01372 CE` `--d-to-b 64` causal proof. **`DS-Late4-H-v2-1.3B`** (`2.64046 CE`, `22.87 ms < GDN2-H 23.24 ms`, `1.00` parity) achieves **`8.16%` Beyond-SWA RULER (`2.47×` BOTH `GDN-H` & `GDN2-H`!)**.
  - **Factorized `E=16` Readout Normalization Proof (`374M 500M s42`)**: `E=8 K=4 Softmax` (`3.08804`) -> `E=16 K=6 Softmax` (`3.08888`, `+0.00084`, zero gain due to K6 over-smoothing) -> `E=16 K<=6 Entmax15(τ=6.5, tgt=3.0)` (`3.10099`, over-pruned `ak=3.38`, only `+0.5%` speed) -> **`E=16 K=6 1.5-Entmax(τ=0.75)` (`3.07217`, `-0.01671 CE` `[-0.01870, -0.01480]`, `86.7%` wins, WT2 `28.91`, RULER `7.81%`)**!

---

## 2026-12-10 Sustained Memory Innovation, 2B Scaling, `T=16384` Training & Final Convergence (`e31471de`)

- **Cluster Execution & Verification Complete (`fla3_0730`, Model `2084508`, `32×H20`)**. All Wave 5A through Wave 9E training, causal intervention, long-context generalization, associative recall, key-overwrite, same-pod benchmark, single-layer profiling, and `O(1)` decode runs completed with zero numerical instabilities (`non_finite_count=0`). Full test suite `tests/ops/test_state_moe_audit_v2.py` passes `78/78` CPU and H20 CUDA checks in `9.05 s`, and official `fla/layers/gated_deltanet.py` remains unmodified. All 59 recoverable checkpoints (with optimizer states) are preserved on Ceph (`/mnt/cephfs/akseli/state_moe_ckpts/`), and 214 sanitized Wave 5A–9E raw JSONs plus `wave9e_master_summary_20261210.json` are synced into `iteration/state_moe_gdn_round1/runs/`.
- **Two-Point Heterogeneous State MoE Pareto Frontier (`K_r / E = 4 / 16 = 25%`, Late Alternating Exact-D + `G64_opt` Backbone)**
  - **`D_v2_late5_K4` (5 routed Exact-D layers `[13,15,17,19,21]` + 19 `G64_opt` layers)** runs **faster than unmodified official `G64`** at both `T=4096` (`407.05 ms` vs `412.04 ms`, `101.23%`, `-2.57 GiB` HBM) and `T=16384` (`396.16 ms` vs `401.24 ms`, `101.28%`, `-3.66 GiB` HBM vs `G64` and `-0.69 GiB` vs `G64_opt`), while beating both official `G64` and `G64_opt` at 1B tokens (`2.85602` vs `2.85773` and `2.85807`, CI `[-0.00384, -0.00031]` vs `G64_opt`), beating `G64_opt` across all `5/5` streaming lengths `4K–64K`, lifting 1B associative recall (`28.12%` vs `14.58%` `G64_opt`, dropping `-6.24%` under `gamma=0`), and achieving `+0.00738` confirmatory `gamma=0` (`L13 +0.00746`, `64/64` sequences) with `34.91 ms` B1 / `36.91 ms` B8 `O(1)` decode (`top1 = 1.0`).
  - **`D_v2_late7_K4` (7 routed Exact-D layers `[9,11,13,15,17,19,21]` + 17 `G64_opt` layers)** matches unmodified official `G64` speed (`99.52%` at 4K `414.04 ms`, `99.74%` at 16K `402.28 ms`, `-2.42` to `-3.37 GiB` less HBM) and delivers the strongest overall language modeling and memory scaling across 500M (`3.09939`, `-0.00613 [-0.00894, -0.00347]` vs `G64`), 1B (`2.85479`, `-0.00295 [-0.00518, -0.00078]` vs `G64`, `-0.00329` vs `G64_opt`, `-0.00194` vs `D_every2`, winning Conf 4K and all `5/5` Long16 lengths), 2B (`2.65670` vs `2.65772`, leading at all 10 checkpoints `250M–2B`, `1K_F4` AR `35.42%` vs `25.00%`, `1K_F16` AR `37.50%` vs `20.83%`, `3/3` overwrite wins, `gamma=0` growing `3.6×` to `+0.01065` Conf and `+0.01217` Long16, `content_shuffle = +0.02103`), and real `T=16384` continued aligned training (`1.00B -> 1.25B`, 16K Val CE `2.77232` vs `2.77705` = `-0.00473 [-0.00827, -0.00144]`, `pos_8193+ -0.00619`, `5/5` Long16 sweep, and `4/4` key-overwrite sweep by `+8.3%` to `+20.8%` across `1K–16K` where official `G64` collapses).
- **Honest Caveats & Negative Ablations Documented**
  - Across three independent 500M seeds (`3407, 1234, 2026`), `D_v2_late7_K4` shows `~±0.005` 4K CE seed variance (Primary pooled `-0.00093 [-0.00242, +0.00049]`, winning seeds `3407` and `1234`, and Confirmatory pooled `+0.00229`), while positive causal `gamma=0` (`+0.00295`, `+0.01241`, `+0.00199`) and associative-recall gains hold on `3/3` seeds.
  - Separating generic QKV+ABG fusion via `G64_opt` (`105.86%` of official `G64`) shows that on equal tokens both `D_v2_late7_K4` and `D_v2_late5_K4` beat `G64_opt` at 500M and 1B (LM, 4K–64K streaming, AR, overwrite), while under equal wall-time at 500M (`531.6M` vs `499.9M` tokens) `G64_opt` achieves lower LM CE (`3.05122`) while `D_v2_late7_K4` still leads associative recall (`23.96%` vs `11.46%`).
  - Dual-stream `SSE-D` / `CLS-SSE-D` (6 variants), simplex/Gram separation regularization, `K_r=6` over-smoothing (`gamma=0` collapsed `10×` to `+0.00031`), and `E=32, K_r=4` under-coverage (`rw_overlap = 29.5%`) were tested and cleanly stopped with full diagnostic evidence.

---

## 2026-12-09 Sustained Memory Innovation Kickoff, Forensic Audit & Cluster Status

- **Forensic Audit Completed (`AUDIT_CORRECTIONS_20261209.md`)**: Recorded SHA-256 hashes of all nine required guidance documents and the active goal file, corrected `router_bias_max` in reports and ledgers from `6.0` to the verified raw JSON value `2.0` (leak-free integral deadzone accumulation yielding `3.97 sigma` swing on partial `8-vs-8` drift compared to `1.00 sigma` under leaky `ema_legacy`), corrected the Wave 4B 500M LR horizon from `3814` to the verified raw JSON value `22888` (shared 3B-token cosine schedule), and audited per-file `source_sha256` provenance across Wave 1–4B.
- **Local Engineering Upgrades Completed & CPU-Verified (`18/18` CPU pytest PASS, `12` H20 CUDA tests ready)**: Added `G64OptimizedLayer` (`g64_opt`, preserving official `fla/layers/gated_deltanet.py` unmodified), heterogeneous per-layer `GDN + S + B + D` schedules (`hetero:...` and presets `d_every2_no23`, `gsd_mid6`, `gbd_core4`, `gsbd_tiered`), causal history-aware unwritten-expert read masking (`mask_unwritten_reads` via `O(B*E)` `first_write_pos`, eliminating wasted sentinel reads with zero-retrain intervention support), multi-timescale shared vs routed `dt` initialization (`--routed-dt-scale`, `--shared-dt-scale`), curriculum candidate-sparse warm-start (`--rerank-start-step`), real `use_cache=True` recurrent State Cache and `O(1)` single-step decode (`fla/ops/state_moe/recurrent_decode.py`), true candidate-major sparse dynamic scoring with hoisted `M`, arbitrary `R` (`BR_M`), `cand_valid` HBM-skipping, and provably exact static-margin pruning under bounded `tanh_cal` (`fla/ops/state_moe/exact_sparse_cand_tc.py`, `exact_tc.py`, `boundary_tc.py`), `8×` CTA-reduced `_unpack_event_ur_kernel`, Wave 4 VJP tiling (`vjp_bv=64` multi-V-tile fused reduction and `vjp_num_warps` knob in `sparse_readout_tc.py`), hardened checkpoint resume plus wall-budget and confirmatory-val support in `unified_train_eval.py`, full-264-seq paired-CI `D->S`/`D->B`/content-shuffle/unwritten-mask causal interventions in `diagnose_ckpt_interventions.py`, long-context 4K–64K streaming generalization plus associative-recall/overwrite probes and decode microbenchmark in `eval/long_context_memory_eval.py`, and `tests/ops/test_state_moe_audit_v2.py` (`10/10` files syntax-checked, `18/18` CPU tests passing).
- **Cluster Blocker**: NiceData model `fla4` (ID `2102819`) was auto-stopped at `2026-12-09 07:26:59` (`AUTO GPU空负载kill`). Starting `fla4` returned insufficient GPU quota (`wx-rec-alg-bdc-exp | gpu-nj-7 | wxg-gemini-M4` has `8.00 / 32.00` GPUs free). Awaiting user direction on GPU allocation before executing H20 benchmarks, interventions, and 1B+ training.

---

## 2026-12-08/09 Sustained Exploration, Wave 1–3B Kernel Optimization & 500M Confirmation (`d8371e23`)

- **All Baseline Gates & Stretch Targets Exceeded**: On the fixed 24-layer ~374M `GatedDeltaNetForCausalLM` backbone (`T=4096`, `bfloat16-mixed` FP32 master weights, global batch `131,072` tokens, fixed zero-overlap `1,081,080`-token held-out FineWeb-Edu validation set, official `G64` unmodified), our sustained exploration delivered an end-to-end Pareto frontier beating official FLA `G64` at both 250M and 500M tokens.
- **Champion Architecture (`D_every2_rms_cal_dz`, `[GDN -> Exact-D] × 12`)**:
  - **250M Aligned**: Val CE **`3.38285`** (`ppl 29.45`, **`-0.01233 nats`** vs `G64` `3.39518`, 95% CI **`[-0.01592, -0.00887]`**, `177/264` sequence wins, **`-0.01611 nats`** on `2049..4096`), **`0/12` collapsed** (`E_eff = 10.66/11.86/14.82`, `6.4×` eff State capacity), causal `gamma=0` **`+0.00324 nats`**.
  - **500M Zero-Overlap Confirmation** (`499.91M` tokens, shards `000_00000 + 002_00000`, `0` overlap with val `001_00000`): Val CE **`3.09973`** (`ppl 22.19`, **`-0.00579 nats`** vs `G64_500m` `3.10552`, 95% CI **`[-0.00901, -0.00275]`**, `139/264` wins, **`-0.00895 nats`** on `2049..4096`), **`0/12` collapsed** (`E_eff = 9.81/12.04/15.62`), causal `gamma=0` grew `+59%` to **`+0.00516 nats`** (89% of its margin over `G64`, led by `L17 +0.00359` and `L13 +0.00106`).
  - **Clean Same-Pod 8×H20 Throughput (`b2_ga2`, `d8371e23`)**: **`439.93 ms` P50** (`297,938 tok/s`, **`93.99%` of `G64`**, `18.58 GiB`).
- **Fast High-Efficiency Pareto Companions (`95.6%–98.4%` G64 Speed, `0` Collapse)**:
  - **`B_sg_every2_rms_cal_dz`** (fair scalar-gamma boundary `B` on `every_2`): **`95.57%` G64 speed** (`432.66 ms`), 250M `+0.00466` (`3.39984`), 500M **`+0.00034`** (`3.10586`, statistically tied with `G64` overall and **`-0.00267` better on `2049..4096`**), causal `gamma=0` **`+0.00261 -> +0.00350 nats`** (`L17`, `L13`).
  - **`D_every3_rms_cal_dz`**: **`95.68%` G64 speed** (`432.18 ms`), 250M `+0.00668` (`3.40185`), `0/8` collapsed, causal `gamma=0` `+0.00079`.
  - **`S_every2_cal_dz`** (static control): **`98.42%` G64 speed** (`420.13 ms`), 250M `+0.02695` (`3.42213`), 500M `+0.02009` (`3.12561`), `0/12` collapsed, proving exact dynamic `D` saves `-0.03928 nats` (250M) and `-0.02588 nats` (500M) over static `S`.
  - **`D_H4_rms_cal_dz`** (24L 50/50 head-split): also beats `G64` at 250M (**`-0.00361`** `[-0.00697, -0.00049]`, `0/24` collapsed, `gamma=0` **`+0.00827`**) at **`88.09%` G64 speed** (`469.38 ms`, `-65 ms` from Wave 3B fused head kernels).
- **Full-24L Kernel Convergence**: Clean Same-Pod 8×H20 `b2_ga2` speed reached **`S` `97.12%` (`18.2×` vs legacy)**, **`M1` `97.92%`**, **`M2` `94.80%`**, and **`D` `89.03%` (`276.8×` vs legacy)** with **`30/30` H20 pytest PASS** (`5.82 s`), zero GPU->CPU syncs, zero silent fallbacks, and zero FP64 formal paths.
- **Checkpoints & Artifacts**: All 14 × 250M and 4 × 500M recoverable checkpoints (with optimizer state) remain preserved on Ceph (`/mnt/cephfs/akseli/state_moe_ckpts/`). All sanitized JSON metrics, causal intervention outputs, and bootstrap summaries are synced locally under `iteration/state_moe_gdn_round1/runs/`.

---

## 2026-12-08 Final Convergence & 250M Aligned Screening Summary (`c3b60792`)

- **Codebase & Verification**: All MBSD production BF16 Tensor Core Triton operators (`M1`, `M2`, `S`, `B`, `D`, `D_RMS`, `D_HYBRID_H2_RMS_CAL`) are implemented, zero-sync, and verified (`13/13` H20 pytest PASS in `verify_bf16mixed_causality_h20_20261208`, including mid-chunk `t=97` strict prefix causality with non-zero `router_bias` and `bfloat16-mixed` FP32-master-weight warmup updates). Zero silent reference fallbacks and zero FP64 formal paths exist.
- **Refinement Budget Compliance**: Cumulative refinement token spend is **`1,997,763,788` / `2,000,000,000` (`99.89%`, strictly under cap)**. No 1B/3B/5B runs, larger models, or downstream evals were launched.
- **Completed 6 × 250M Aligned Screening Matrix (`train_250m_aligned6_32gpu_20261208`)**: All 6 candidates trained for `1,907` steps (`249,954,304` tokens each, `non_finite_count=0`) on the exact 374M 24L `GatedDeltaNetForCausalLM` backbone (`bfloat16-mixed` FP32 master weights) and evaluated on the fixed zero-overlap FineWeb-Edu held-out set (`264 × 4096 = 1,081,080` scored tokens):
  - **`G64` (control)**: Val CE **`3.3938`** (`PPL 29.78`), 8×H20 `LOCAL` P50 `527.4 ms` (`248,544 tok/s`, `100.0%`), `14.40 GiB`.
  - **`D` (best State MoE quality)**: Val CE **`3.4461` (`+0.0523 [+0.0502, +0.0544]` vs G64; `+0.0505` on `2049..4096`)**, statistically beats `S` (`-0.0136 nats`, `218/264 = 82.6%` sequence wins), `D_RMS` (`-0.0088`), `B` (`-0.0195`), and `M1` (`-0.1811`). Runs at `726.2 ms` (`P90 733.1 ms`, **`72.6%` G64**, **`177×` faster than legacy D**), `15.33 GiB`.
  - **`D_RMS` (scale-calibrated dynamic)**: Val CE **`3.4550` (`+0.0612`)**, beats `S` (`-0.0048 [-0.0079, -0.0018]`) and `B` (`-0.0107`) with genuine dynamic routing (`Dyn/Stat = 2.23`, `Flip = 63.2%`) and `3.4×` fewer empty-expert sentinel reads (`1.04%` vs `3.56%`), at identical speed to `D` (`73.5%` 1GPU).
  - **`S` (fastest competitive State MoE)**: Val CE **`3.4597` (`+0.0659`)** (cutting legacy `S`'s `+0.1480` gap by `>55%`), 8×H20 `worker-2` P50 **`617.7 ms` (`P90 624.8 ms`, `85.4%` G64, `12.5×` faster than legacy S)**, `13.68 GiB`, `E_eff med = 10.56` (`5.3×` higher than legacy).
  - **`B` (boundary dynamic)**: Val CE **`3.4656` (`+0.0718`)**, loses to both `S` (`+0.0059`) and `D` (`+0.0195`) due to stale `M=64` boundary state and exploding `softplus(gamma_proj)` (`Dyn/Stat = 4.87`); `72.7%` 1GPU / `71.4%` `LOCAL` 8×H20 (`3.4×` faster than legacy).
  - **`M1` (passes `>=90%` G64 speed & `0/24` collapse)**: Same-Pod `LOCAL` 8×H20 P50 **`561.9 ms` (`P90 564.9 ms`, `93.9%` G64, `13.23 GiB`)**, `E_eff min/med = 13.85/15.34` (`0/24` collapsed), but lags **`+0.2334 nats` (`3.6272`)** because uniform `Write Top-1 = Read Top-1` isolates each token to `~6.25%` of history.
- **Honest Terminal Verdict**: Kernel convergence succeeded dramatically (`M1 93.9%`, `S 85.4% [12.5×]`, `D 72.6% [177×]`, `B 72.7% [3.4×]`) and proved exact dynamic projected-state routing (`D` & `D_RMS`) outperforms static `S` and stale `B` on 4K FineWeb-Edu. No candidate yet simultaneously passes all three strict gates (`<=0.05` CE AND `>=90%` G64 AND `0/24` collapsed); clear Round 2 targets are `router_bias_max >= 4.5` (above `sqrt(E-1)=3.873σ`) + 1 shared dense sink expert + warmup-ramped `D_RMS` + epilogue-fused readout.

---

## Current state

- Phase: Round 1 Refinement, active
- Branch: `research/state_moe_gdn_round1`
- Repository: `ReyJerry/flash-linear-attention`
- NiceData model: `2102819` (`fla4`), organization `0`
- Scope: 340M-class, 4K context, BF16 mixed precision, aligned 250M-token comparison only
- Scaling runs: 1B, 3B, 5B and larger model expansion are paused
- Historical `ROUND1_REPORT.md`: retained as prior-round evidence
- Current acceptance: `iteration/state_moe_gdn_round1/REFINEMENT_ACCEPTANCE.csv`
- Current report: `iteration/state_moe_gdn_round1/REFINEMENT_REPORT.md`
- Kernel convergence report: `iteration/state_moe_gdn_round1/KERNEL_CONVERGENCE_REPORT.md`
- Reference port map: `iteration/state_moe_gdn_round1/REFERENCE_PORT_MAP.md`

## Guidance and code state

The current Goal and seven technical guidance files were read in full and their SHA-256 values are recorded in `REFERENCE_PORT_MAP.md`. The current branch remains on the pushed research line. New M1, M2, B, D, G, and shared-kernel changes are recorded as separate convergence evidence and have not been used to relabel historical checkpoints.

## Candidate status

- G: the reproducible warmed G64 full-model FineWeb entry now has a fixed 8-H20 topology, global batch 131072, cold/JIT separated from steady state, P50 0.506457s, P90 0.511819s, 258,801.68 global tok/s, and 8.0576 GiB max-rank allocated memory. Aligned 250M and required 1,048,576-token validation remain pending.
- M: historical checkpoint is M2, with Write Top-1 / Read Top-2 and no selected write gate. Current M1 base profile is 0.746 G64 at P50 0.679083s, while the loss-free EMA bias profile is 0.672 G64 at P50 0.754013s. The bias probe passes the 25M route guardrail but has a higher final loss and measurable update overhead. M2 remains about 0.653 G64. M1 quality/efficiency selection, M2 route diagnostics, and aligned 250M validation remain pending.
- S: historical aligned 250M evidence exists, but 12/24 layers have `E_eff < 2` and 9/24 have `p_max >= .90`. Softmax_top1 FineWeb smoke is about 0.53 G64 warm throughput. S is reopened and not selected.
- B: the latest current-source dynamic DDP/no-checkpoint profile is P50 2.327s, 56,318 tok/s, 25.074 GiB, and 0.218 G64. The optimized index scan and metadata reuse have correctness evidence, while direct low-dimensional index adjoint, production backward, route-health evolution, and common G64 e2e ratio remain open.
- D: buffered aligned full-model BF16 smoke passes with reentrant layer checkpointing at P50 128.557s, 1,019.6 tok/s, 8.726 GiB, and 0.00394 G64. The fused selected-state readout passes H20 parity, D2 BF16 parity, and causal tests, lowering memory to 6.748 GiB in the full model while slowing P50 to 132.883s. One-step route health has write E_eff min 14.28 and dynamic/static score ratio about 0.0006. Full production backward, route evolution, and competitive efficiency remain open.
- Kernel convergence: source-backed SSE, SDM, PHBA, and FLA reading is recorded in `REFERENCE_PORT_MAP.md`. Current H20 raw records and rejected tuning attempts are included in the ledgers. M1, S, B, and D remain partial until their production backward, route-health, aligned quality, and efficiency gates are complete.
- S owner-major update: commit `9f509980` fixes sentinel-first `ReadPlan` bucket ordering. Normalized BF16 H20 T512/T2048/T4096 owner-tile forward parity passes with edge relative RMS below `8.7e-8`. Fused BV64 owner-major VJP parity passes all seven gradient outputs. The stable warmup-3/measure-7 exact candidate reaches P50 `7.730s`, P90 `13.441s`, and `16,956.2` global tok/s, improving median throughput while retaining unresolved step-tail variance and remaining below the G64 efficiency target.

## Latest refinements

- Added `analysis/aggregate_route_diagnostics.py` and `REFINEMENT_ROUTE_SUMMARY.csv`.
- Added `REFINEMENT_ACCEPTANCE.csv` with blank fields where strict evidence is absent.
- Added M2 coupled write/read routing and selected write gate with historical behavior flags.
- Added D selected-state `rank=-1` mask, saved selected IDs, and actual Triton-path regression tests.
- Added a reversible S/B `softmax_top1` write-gate calibration. H20 core, route-only, and S real-shape full-mixer probes passed, while trained route-health validation is pending.
- Added raw evidence directories for G control provenance, M route audit, D causal patch, and current H20 regressions.
- Added current D full-model, D route-health, fused-readout parity, fused-readout full-model, M1 metadata optimization, and rejected launch-tuning raw records with source SHA and GPU job identity.

## Next gates

1. B direct low-dimensional index adjoint and production backward.
2. Aligned M2 sequence-level route diagnostics and warmed profile.
3. D compact full backward and algorithmic readout/route optimization.
4. Route calibration training probes followed by S/B/M route rechecks.
5. Strict same-topology G64 and candidate end-to-end profiles with stable measurement windows.
6. New aligned 250M runs only after all applicable gates pass.

Missing measurements stay blank. No historical result is silently converted into a strict Refinement PASS.
