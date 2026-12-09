# Forensic Audit & Corrections (2026-12-09)

This document records the Section 2 forensic audit of commit `c6d4dc1e` and all Wave 1 through Wave 4B raw JSON artifacts before launching the next round of architecture innovation, extreme kernel optimization, 1B+ confirmation, and long-context memory evaluation.

## 1. Authoritative Reference & Goal Document SHA-256 Manifest

| Document | Bytes | SHA-256 |
|---|---:|---|
| `GOAL.md` | 4,343 | `eb0d4d453940ef3f46ce2c38a9d7b84fe5697a8c9362d7f483cbac8d1857fa8e` |
| `ARCHITECTURE_AND_TRITON.md` | 18,486 | `1250d6712cdcf7628c17aff72962113830da70aa7eb31d7371dba9d10629112d` |
| `TRAINING_AND_DECISION.md` | 15,871 | `a8a3d5cb96e4f6b6daedbe266c5d664889177137b76d025f29439ee84192f61d` |
| `ROUND1_REFINEMENT_GOAL.md` | 5,557 | `67100d2572f00567dbd001884208b744af20454d92e32b104cda5ada5c6f5382` |
| `ROUND1_REFINEMENT_ARCHITECTURE.md` | 25,139 | `54841634dbb69a9206a236673fb6d7c68fa2b46085ccab4aab0db2221f0ca863` |
| `ROUND1_REFINEMENT_VALIDATION.md` | 21,186 | `85cdfdef8afbe8169e2b0677671b29b698c81c97eee2bef02cb69e307d9e5880` |
| `ROUND1_KERNEL_REFERENCE_GUIDE.md` | 38,709 | `1320913457b6cfd5389f6096f42569e719c4b61abd1c44a69bcaed7ce354f070` |
| `ROUND1_KERNEL_EXECUTION_V2.md` | 87,663 | `f43d0f97d87bd04e4c123c8e6871415e501b5c8d38a0270b13519cd5f789d45f` |
| `ROUND1_KERNEL_CONVERGENCE_GOAL_V2.md` | 10,587 | `ffa01325b5e65cba2dd4b9e69fc2b4321689bc6a0a874e9ee119673c442a8466` |
| `goal-objective.md` (Sustained Memory Innovation) | 16,209 | `bcb558bea84435ffca289fe9744619ad996bfe4c97846ae104df19985ff63353` |

## 2. Verified Discrepancies Corrected From Raw Execution JSONs

1. **`router_bias_max` actual value (`2.0`) vs prior report text (`6.0`)**
   - Every Wave 2, Wave 3, Wave 4A, and Wave 4B deadzone training JSON (`d_e4_cal_dz_250m.json`, `d_h2_cal_dz_250m.json`, `d_every2_rms_cal_dz_250m.json`, `d_h2_rms_cal_dz_250m.json`, `d_h4_rms_cal_dz_250m.json`, `d_rr4_rms_cal_dz_250m.json`, `b_sg_every2_rms_cal_dz_250m.json`, `d_every3_rms_cal_dz_250m.json`, `d_midcore12_rms_cal_dz_250m.json`, `s_every2_cal_dz_250m.json`, `d_every2_rms_cal_dz_500m.json`, `b_sg_every2_rms_cal_dz_500m.json`, `s_every2_cal_dz_500m.json`) records `router_bias_mode = "deadzone"`, `router_bias_max = 2.0`, `router_bias_step = 0.02`, `router_bias_momentum = 0.9`.
   - Prior report text in `REFINEMENT_REPORT.md`, `MODEL_STATUS.md`, `STATUS.md`, and `REFINEMENT_ACCEPTANCE.csv` erroneously stated `max=6.0`.
   - **Verified mathematical mechanism (fixed-point analysis at `max=2.0`)**: In `fla/layers/state_moe_unified.py` (`step_router_bias`), `ema_legacy` leaks `0.9x` on every step (`b = 0.9 * b + 0.05 * (1 - ratio)`), capping early-stage restoring force during partial collapse (`8 active / 8 dead` at `ratio = 2.0 vs 0.0` reaches fixed point `[-0.500, +0.500]`, only `1.000 sigma` swing; `1 overloaded at 4x / 15 moderate` reaches `[-1.500, +0.100]`, only `1.600 sigma`). By contrast, `deadzone` performs leak-free integral accumulation outside `[0.4, 2.5]` with zero-centering across `[-2.0, +2.0]`, reaching `[-1.987, +1.987]` (`3.973 sigma` swing, `4.0x` stronger than `ema_legacy`) during partial collapse (`8 active / 8 dead`) and `[-2.000, +0.135]` (`2.135 sigma`) at `4x` overload while decaying `0.99x` inside `[0.4, 2.5]` to allow natural specialization. Intercepting multi-expert drift early explains `0` collapsed layers through 500M tokens at `router_bias_max = 2.0` (noting that in already-terminal `1-vs-15` collapse zero-centering yields `[-2.0, +0.136] = 2.136 sigma`, so testing higher `max` remains relevant if 1B+ runs ever approach extreme skew).

2. **500M confirmation LR horizon (`22888`) vs prior report text (`3814`)**
   - `REFINEMENT_REPORT.md` line 45 erroneously wrote `--lr-horizon-steps 3814` for Wave 4B 500M confirmation.
   - All four raw 500M JSONs (`g64_500m.json`, `d_every2_rms_cal_dz_500m.json`, `b_sg_every2_rms_cal_dz_500m.json`, `s_every2_cal_dz_500m.json`) record `lr = 0.0003`, `lr_warmup_steps = 381`, `lr_horizon_steps = 22888` (the shared 3B-token cosine schedule), matching the observed step-3814 learning rate `2.85e-4`.
   - Because all four 500M checkpoints share the 3B-token cosine horizon (`22888` steps), they resume directly toward 1B, 2B, and 3B tokens on the exact same schedule.

3. **Source SHA provenance (`git_sha` vs `source_sha256`)**
   - All Wave 1 through Wave 4B JSONs report `git_sha = 6563a903` because the Ceph checkout `.git` HEAD stayed at `6563a903` while updated source files were overlaid onto Ceph.
   - File-level `source_sha256` maps in the raw JSONs establish exact execution provenance.
     - Wave 2 (`g64_250m`, `d_h2_cal_dz_250m`, `d_e4_cal_dz_250m`, `wave2_samepod_bench_20261208`) matches commit `237e9660` byte-for-byte.
     - Wave 3 (`d_every2_rms_cal_dz_250m`, `d_h4_rms_cal_dz_250m`, `d_h2_rms_cal_dz_250m`, `d_rr4_rms_cal_dz_250m`) ran with `state_moe_unified.py` matching `237e9660` and intermediate Wave 3A versions of `boundary_tc.py` (`54e41f8df2de`), `exact_tc.py` (`7c07b702cce3`), and `fused_router_gate.py` (`db6504d68fe4`).
     - Wave 4A (`b_sg_every2_250m`, `d_every3_250m`, `d_midcore12_250m`, `s_every2_250m`), Wave 4B 500M (`g64_500m`, `d_every2_500m`, `b_sg_every2_500m`, `s_every2_500m`), Wave 3B benchmarks (`wave3b_samepod_bench_20261208`), and 500M interventions all match commit `d8371e23` byte-for-byte.
   - `unified_train_eval.py` now hashes `unified_train_eval.py`, `fla/layers/gated_deltanet.py`, and `fla/models/gated_deltanet/modeling_gated_deltanet.py` alongside `state_moe_unified.py` and `fla/ops/state_moe/*.py`.

4. **Benchmark, intervention, and resume hardening scope**
   - `wave3b_samepod_bench_20261208` measured `24` steady-state steps near initialization (`total_steps = 33`, `warmup = 8`, `cold = 1`). Trained-checkpoint repeated 100-step Same-Pod benchmarks and a fair `G64-Optimized` control (`g64_opt`, matching the fused QKV projection of `UnifiedStateMoELayer`, alongside unmodified official `G64`) are added to separate generic projection fusion from State MoE overhead.
   - Per-layer and block-level `gamma=0` ablations in `interventions_wave2_wave3_20261208`, `interventions_wave4a_20261209`, and `interventions_wave4b_500m_20261209` evaluated `48` validation sequences (`196,560` tokens), while global `gamma=0` evaluated all `264` sequences (`1,081,080` tokens). `diagnose_ckpt_interventions.py` is upgraded to run full-264-sequence per-layer, block, subset, Exact-to-Boundary (`D -> B`), State-content shuffle, and static-margin distribution audits.
   - `unified_train_eval.py` previously omitted RNG state restoration on resume, omitted resume config compatibility checks, and raised `KeyError: 'sha256'` after saving step-3814 checkpoints when `manifest["train"]["sha256"]` was absent. All three are fixed and verified.
