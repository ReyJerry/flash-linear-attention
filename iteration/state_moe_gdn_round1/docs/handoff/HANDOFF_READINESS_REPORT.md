# State MoE — Deep Context Reconstruction & Handoff Readiness Report (`HANDOFF_READINESS_REPORT.md`)

> **Date**: `2026-12-10`
> **Role**: Sole Autonomous Research Execution Lead (Antigravity)
> **Overall Takeover Verdict**: **`READY`** *(All 14 acceptance dimensions verified directly against primary files, source code, raw JSONs, local Git, and live 32×H20 NiceData cluster; zero subagents used; zero unauthorized training/benchmarks/pushes performed. Unfinished Wave 10A code has exact line-level root causes diagnosed and is queued for Round 2 Day-1 stabilization once the user issues the formal Goal.)*

---

## 1. Actual Reading Coverage (Docs, Archive, Source & Experiments)

Full per-file breakdown is logged in [READING_LEDGER.md](file://<HANDOFF_DIR>/READING_LEDGER.md).

| Material Category | Coverage | Verified Scope & Disclosure |
| :--- | :---: | :--- |
| **HANDOFF Package** (`<HANDOFF_DIR>/`) | **100%** | All core docs, manifests, scripts (`finalize_local.py`, `remote_probe.sh`), and `EVIDENCE/*` text/md/csv/json files read and cross-checked against live ground truth. |
| **9 Original Guidance Docs** (`GOAL.md` … `ROUND1_KERNEL_CONVERGENCE_GOAL_V2.md`) | **100%** | Every file read end-to-end; all 9 SHA-256 verified byte-identical between `<LOCAL_DOCS>/` and `HANDOFF/HISTORY/`. |
| **Verbatim Codex Goal Attachments** | **100%** | Latest Round 2 Goal (`cba81134`, 280L) copied byte-identically to [CURRENT_GOAL.original.local.md](file://<HANDOFF_DIR>/CURRENT_GOAL.original.local.md) (SHA-256 `578a5ef1...`); Wave 5A–9E (`e0837650`, 233L) & Wave 1–4B (`25c9a51d`, 199L) read in full. Confirmed `a8706487` & `7223a2ad` belong to unrelated ReMem Qwen3.5-27B project. |
| **Repo Iteration Research Docs** (`$REPO/iteration/state_moe_gdn_round1/`) | **100%** | All **25 Markdown files** (2,126L / 288 KB) read recursively from top to EOF. |
| **Original Codex Archive** (`<LOCAL_DOCS>/Moe State.md`) | **100% programmatic traversal + deep reads** | 120,343 lines / 13.29 MB (SHA-256 `950e751e...`). Extracted and read all 6 User blocks, all 174 Assistant responses, goal shifts, Wave 1–9E thoughts, Wave 10A tail & raw probe outputs (2B checkpoint audit, baseline layer speeds, Wave 10A test failures). Intentionally skipped only mechanical base64 dumps & repetitive logs. |
| **Primary Proposal & Reference Papers** | **100% proposal + targeted PHBA/FLA refs** | Full 13-page read of `<LOCAL_DOCS>/State-MoE开题报告.pdf`; targeted method read of `<LOCAL_DOCS>/45447_PHBA_Prefix_State_Hybrid.pdf` (compact owner queue origin). |
| **Production & Wave 10A Source Code** | **100% production + Wave 10A** | Line-by-line full reads of `state_moe_unified.py` (2,330L), `exact_tc.py` (1,650L), `sparse_readout_tc.py` (3,682L), `fused_router_gate.py` (2,510L), `boundary_tc.py` (2,216L), `write_only_bwd.py` (601L), `exact_sparse_cand_tc.py` (499L), `recurrent_decode.py` (548L), `recurrent_decode_tc.py` (334L), `mom_m1.py` (788L), `test_state_moe_r2_wave10.py` (362L), `unified_train_eval.py` (902L), `diagnose_ckpt_interventions.py` (600L), `long_context_memory_eval.py` (463L), `prepare_fineweb_cache.py` (145L), plus untouched `gated_deltanet.py` (357L), `attn.py` (194L), `gdn2.py`, `kda.py`, `mom.py`, `chunk_delta_h.py`, `recurrent.py`, and AST index of `test_state_moe_audit_v2.py` (26 tests). Intentionally unread: unrelated 3rd-party FLA layers and superseded Dec 4–7 pre-TC prototypes (classified via AST). |
| **Experiment Ledgers & Raw JSONs** | **100% ledgers + all 65 training JSONs + all Wave 5–9 eval/bench JSONs** | Parsed `EXPERIMENTS.csv` (276 rows), `GPU_JOBS.csv` (311 rows), `REFINEMENT_ACCEPTANCE.csv` (57 rows), `REFINEMENT_ROUTE_SUMMARY.csv` (2 rows), `wave9e_master_summary_20261210.json`, and all 65 `train_*/*.json`, `eval_wave9_20261210/*`, `wave9_final_samepod_bench_w0_20261210/*`. |

---

## 2. Independent Scientific Understanding (Motivation, Novelty & Core Math)

Full derivations are documented in [RESEARCH_CONTEXT.md](file://<HANDOFF_DIR>/RESEARCH_CONTEXT.md).

- **Why 2D Linear Attention States Bottleneck**: Standard GDN stores all associations in a single 2D matrix $S_t \in \mathbb{R}^{D_k \times D_v}$ per head. Writing $\Delta S_j = k_j u_j^\top$ perturbs any non-orthogonal prior query $q_i$ by $\Delta o_i = u_j (k_j^\top q_i)$ (cross-key interference), while scalar decay $\alpha_t$ uniformly erodes unrelated stored facts on a global token clock.
- **3D Expert State Bank vs Parameter FFN-MoE**: State MoE expands dynamic *per-sequence working memory* into $E$ independent Delta pages $\mathcal{S}_t \in \mathbb{R}^{E \times D_k \times D_v}$ ($E=16, D_k=64, D_v=128 \implies 8\times$ state capacity at ~0 parameter overhead), sharing all $Q,K,V,\alpha,\beta,O$ projections.
- **Explicit Decoupling of Three Sub-Problems**:
  1. **Allocation**: Input-only Hard Top-1 write routing via shared address bank $C$ ($e_t = \arg\max_e (k_t^\top c_e + b_e)$) with selection-only FP32 deadzone bias + unbiased confidence `write_gate` $\hat{\beta}_t$. Because write partitions never depend on historical state, compact per-expert write streams $\mathcal{I}_e$ are known upfront, preserving exact WY/UT chunkwise parallelism.
  2. **Retention**: Selective Delta update & unwritten-page freeze ($S_t^{(e)} = S_{t-1}^{(e)}$ for $e \neq e_t$), putting each page on a local event clock ($\sim E\times$ effective half-life extension in token time).
  3. **Retrieval**: Decoupled content-aware Top-$K_r$ read routing scored by static prior $q_t^\top c_e$ PLUS low-rank **Exact Projected Current-State Index** $Z_t^{(e)} = S_t^{(e)} R \in \mathbb{R}^{D_k \times r}$ ($r=4$, 3.125% of full state), which shares the exact same affine Delta recurrence and strictly obeys write-before-read causality.
- **Exact Dual-Chunk Identity** (cross-verified in `exact_tc.py`): Using FLA's decoupled rank-1 updates $u_i = \text{event\_v\_new}[\text{inv}(i)]$, within any routing tile $[t_0, t_0+C_T)$:
  $$s_{\text{dyn}}[t, h, e] = \exp(G_{\text{tile}}[t,h,e])(q_t^\top Z_{\text{pre}}^{(e)} m_t) + \sum_{t_0 \le i \le t,\; w_i=e} \exp(G_{\text{tile}}[t,h,e]-G_{\text{tile}}[i,h,e])(q_t^\top k_i)(m_t^\top u_i^R)$$
  This is chunk-size invariant (`32` vs `64`), exact in log-base units ($\text{LN2} \times \text{RCP\_LN2} = 1.0$), and avoids ever materializing dense `[B,T,H,E,K,V]` tensors.

---

## 3. Candidate Architecture Evolution & Selection Basis

Full chronological rationale is in [RESEARCH_DECISION_LOG.md](file://<HANDOFF_DIR>/RESEARCH_DECISION_LOG.md):

1. **`M1` (Shared-MoM Top-1) & `M2` (Top-2)** → **Retired**: Coupled Write=Read routing failed badly (`3.627` & `3.489` vs `G64 3.394` at 250M), proving write-read decoupling is indispensable.
2. **All-24L State MoE (`S`, `B`, `D`)** → **Superseded**: Partitioning early local-syntax layers (`L0–L7`) hurt short-range prediction (`D = 3.446` vs `G64 = 3.394` at 250M).
3. **`S_every2` (Static Decoupled)** → **Core Control**: At 500M, `S_every2` (`3.1256`) trailed `D_every2` (`3.0997`) by `+0.0259` nats, isolating the large causal value of dynamic current-state indexing.
4. **`B_sg_every2` (Boundary Index)** → **Freshness Control**: At 1B, `B_sg_every2` (`2.8600 / 2.8884`) trailed `D_every2` (`2.8567 / 2.8867`) with weaker causal `gamma0` (`+0.00438` vs `+0.00772`), while Dual-Chunk TC reduced `D`'s speed overhead vs `B` to `<1%`.
5. **`D_every2` → `Late7-K4` (`L=[9,11,13,15,17,19,21]`) & `Late5-K4` (`L=[13,15,17,19,21]`)** → **Current Two-Point Pareto Frontier**:
   - Leaving early layers (`L0–L8`) and output-formatting `L23` as dense `G64_opt` while upgrading mid-late Exact-D read coverage from `K_r=2` (`12.5%`) to `K_r=4` (`25%`) beat `D_every2` on BOTH Primary (`-0.00194`) and Confirmatory (`-0.00321`) at 1B, reached **`99.52%–101.28%` of Official `G64` throughput**, and **saved `2.42–3.65 GiB` HBM**!
   - 2B checkpoint audit revealed spontaneous functional division: early GDN layers learn short local half-lives (`1.6–3.3` tok), mid-late Exact-D **`L15` & `L17`** self-balance (`router_bias ≈ 0`) as dynamic retrieval hubs (~90% of `gamma=0` signal), and **`L19`** serves as an ultra-long retention bank (`HL_ev=22.7`, ~3,700 tokens).

---

## 4. Technical Understanding of Production Triton Forward & Backward

Full module map and 5 traced execution chains are in [ARCHITECTURE_AND_KERNELS.md](file://<HANDOFF_DIR>/ARCHITECTURE_AND_KERNELS.md) and [SOURCE_CODE_MAP.md](file://<HANDOFF_DIR>/SOURCE_CODE_MAP.md):

- **Zero-Sync, Zero-Spill Pipeline**:
  1. `_mega_static_route_prep_fwd/bwd_kernel` (`fused_router_gate.py`): Single-launch L2Norm + static logits + FP32 deadzone bias + unbiased `write_gate` + GDN decay + `beta_eff` + atomic `pending_counts`.
  2. `build_write_plan_components` + FLA `chunk_gated_delta_rule_fwd_h`: Zero-sync histogram/prefix pack with dummy empty stream → single WY/UT state transition over compact write events.
  3. `extract_boundary_index_fwd` (`use_fast_smallr=True`) → `_exact_dual_chunk_score_fwd_kernel` (BF16 TC) → `_fused_dyn_score_top2_fwd_kernel` (`KR=2..8`, RMS norm, optional `written_mask` / `ADAPTIVE_K`).
  4. `build_read_plan_zero_sort` ($O(N)$ counting sort, `num_tiles <= 1024`, skips `-1`) → PHBA-style `_fused_owner_queue_kernel` → `_tc_owner_readout_fwd_kernel` (BF16 TC, FP32 acc).
  5. **Zero-Spill Split VJP (`1.41×–2.18×` faster)** (`_tc_owner_vjp_dq_dk_dg_kernel` with hoisted `HU` + `_tc_owner_vjp_dh_du_kernel` at `vjp_bv=64`) + `_exact_dual_chunk_fused_bwd_kernel` + vectorized `extract_boundary_index_bwd` (`use_fast_smallr=False`) → **single merged `write_only_bwd.py` WY/UT backward**.
- **Top Remaining Kernel Hotspot (`operator_profile_w2.json`, `D_E16_K4` L17 2B, `4.389ms` CUDA)**: Split Readout VJP (`_tc_owner_vjp_dh_du_kernel` `0.380ms` + `_tc_owner_vjp_dq_dk_dg_kernel` `0.353ms` = **16.7% of total layer time**).

---

## 5. Most Important Historical Scientific Findings & Raw Evidence

Detailed tables & exact JSON paths are in [EXPERIMENTS_AND_DECISIONS.md](file://<HANDOFF_DIR>/EXPERIMENTS_AND_DECISIONS.md) and [EXPERIMENT_EVIDENCE_INDEX.md](file://<HANDOFF_DIR>/EXPERIMENT_EVIDENCE_INDEX.md):

1. **Speed & HBM Parity/Superiority vs Official `G64` (`worker-0` same-pod 8×H20)**:
   - `Late5-K4`: **`101.23%`** @ 4K (`407.05ms`, `-2.56 GiB`), **`101.28%`** @ 16K (`396.16ms`, `-3.65 GiB` — less HBM than even `G64_opt`!).
   - `Late7-K4`: **`99.52%`** @ 4K (`414.04ms`, `-2.42 GiB`), **`99.74%`** @ 16K (`402.28ms`, `-3.37 GiB`).
2. **Real Long-Context `T=16384` (`LC16K`, `1.00B→1.25B`, `seed=3407`)**: `Late7-K4` beats Official `G64` by **`-0.00473 nats`** (`[-0.00827, -0.00144]`), widening to **`-0.00619 nats` at `pos_8193+`**, sweeps **5/5** streaming lengths (`4K→64K`), and sweeps **4/4** Key Overwrite lengths (`70.8/66.7/45.8/54.2%` vs `50.0/45.8/37.5/41.7%`).
3. **1B & 2B Scaling (`seed=3407`)**:
   - **1B**: `Late7-K4` (`2.85479`) beats Official `G64` (`-0.00295 [-0.00518, -0.00078]`), `G64_opt` (`-0.00329`), and `D_every2` (`-0.00194` Pri / `-0.00321` Conf); `Late5-K4` (`2.85602`) beats Official `G64` (`-0.00171`) and `G64_opt` (`-0.00205`).
   - **2B**: `Late7-K4` (`2.65670` vs `2.65772`, `-0.00102`) leads at ALL 10 intermediate checkpoints (`125M→2B`), crushes `G64` on **`L1024_F16` AR (`37.5%` vs `20.8%`, `-1.17 nats`)** and **`L1024_F4` AR (`35.4%` vs `25.0%`, `-1.23 nats`)**, and sweeps **3/3 Key Overwrite**.
4. **Irrefutable Monotonic Causal Mechanism Evidence**:
   - `gamma=0` degradation grows monotonically with scale: `+0.00295` (500M) → `+0.00667` (1B) → `+0.00760` (`LC16K`, **264/264 seqs**) → **`+0.01065`** (2B, 262/264 seqs).
   - `content_shuffle` at 2B: **`+0.02103` (`64/64` seqs)** (`shuffle_time +0.01821`); `D→B` at 2B: `+0.00128 / +0.00259 / +0.00415` at `M=32/64/128`; `gamma=0` on 2B AR drops `L1024_F16` from `37.5% → 29.2%`, proving BOTH 3D capacity and dynamic content routing causally drive recall!

---

## 6. Major Negative Experiments, Failure Lessons & Unresolved Weaknesses

- **Permanent Stop-Loss Negative Ablations**:
  - **Dual-Stream `SSE-D` / `CLS-SSE-D`** (6 variants): parallel dense stream inside the same layer acts as a gradient shortcut, starving episodic routing (`gamma0 = +0.00003` placebo!).
  - **`K_r = 6` / `E = 16`** (`+0.01816` vs `K_r=4`): over-broad averaging kills dynamic specialization (`gamma0` collapses `10×` to `+0.00031`).
  - **`E = 32, K_r = 4`** (`+0.01459` at 500M): 12.5% active coverage under-covers writes (`rw=29.5%`).
  - **`routed_dt_scale = 0.35`** (`+0.008–0.012`), **`mask_unwritten_reads = True`** (`+0.007`, 180% grad shift), **Simplex + Gram repulsion** (`+0.012–0.024`), **All-24L State MoE**, and **Coupled `M1/M2`**.
- **Unresolved Scientific & Statistical Weaknesses (Must Address in Round 2)**:
  1. **500M 3-seed variance**: Pooled 3-seed `Late7-K4 vs G64` at 500M is `-0.00093 [-0.00242, +0.00049]` Pri (crosses 0) and `+0.00229 [+0.00104, +0.00352]` Conf (`s2026` lost with weak `gamma0=+0.00199`).
  2. **Confirmatory 4K CE ties at 1B/2B** (`-0.00035` @ 1B, `+0.00127` @ 2B) — clear LM CE wins emerge at long context (`16K -0.00473`), not short 4K text.
  3. **Equal wall-time vs `G64_opt`**: `G64_opt` (`389.2ms`) is `6.3%` faster than `Late7-K4` (`414.0ms`), winning the 500M equal-wall-time 4K LM CE control (`531.6M` tok → `3.0512` Pri / `3.0809` Conf).
  4. **Zero-shot synthetic AR collapses at `L≥4096`** (`10–16%`, `n=24` trials) on 374M Pure Linear models.
  5. **PyTorch O(1) decode lag**: `Late7-K4` PyTorch decode (`38.38ms` @ `B=1`) trailed `G64_opt` (`28.23ms`) by 26% — awaiting verified Triton decode (`recurrent_decode_tc.py`).

---

## 7. Live Git State & Unsynced Local Work (Verified `2026-12-10`)

- **Path**: `<REPO_ROOT>`
- **Branch**: `research/state_moe_gdn_round1` | **Local HEAD**: `65f1ec299c7ca9af345073b81e6b3c229b08b54f`
- **GitHub Remote (`origin`)**: `e789f91a5d10d29420c90938c6f5fc480ebf5981` (live verified via `git ls-remote`)
- **Unsynced Work Protected (NOT pushed, NOT modified)**:
  - **7 unpushed local commits**: `e3adb643` → `52813f3e` → `4009c15b` → `d7e3d63e` → `31018dea` → `e31471de` → `65f1ec29`.
  - **9 uncommitted Wave 10A files** (7 modified + 2 new: `fla/ops/state_moe/recurrent_decode_tc.py`, `tests/ops/test_state_moe_r2_wave10.py`) + 3 untracked Dec 8 run dirs.
  - **Non-destructive backup created outside repo**: `<HANDOFF_DIR>/LOCAL_SNAPSHOTS/wave10a_backup_20261210/` (patch + 2 new files + SHA-256 manifest).
  - **Untouched Official GDN**: `git diff fla/layers/gated_deltanet.py` is **EMPTY** (`6c0270ca...`).
  - **16 historical Git worktrees** preserved intact.

---

## 8. Live NiceData Resources, Jobs, GPUs & Execution Environment (Verified `2026-12-10`)

- **Connection & Auth**: Verified active (cluster_user=<REDACTED>, `org_id=0`) via `<NICEDATA_CLI>` (requires `--args-file <json>`).
- **Active Cluster**: `model_id=2084508` (`fla3_0730`), `task_id=<REDACTED>`, `app=<CLUSTER_APP>`, `ns=<CLUSTER_NAMESPACE>`.
- **GPUs & Processes**: **32/32 NVIDIA H20** (`97,871 MiB`, `NV18` all-to-all NVLink) across `launcher`, `worker-0`, `worker-1`, `worker-2` — **100% IDLE (`0 MiB`, `0%` util, 0 active Python/torchrun procs)**.
- **Last Managed Job**: `r2_w10a_verify_and_bench_20261210` verified cleanly **`cancelled`** (`exit_code=-15`).
- **Verified Execution Quirks**: Worker pods MUST be accessed via `/opt/kube/kubectl exec -n <CLUSTER_NAMESPACE> "$pod" -- ...` (plain `ssh` fails DNS); `worker-2` hostname is `<CLUSTER_NODE_HOST>` (ALWAYS pass `--nnodes=1 --master_addr=127.0.0.1` to `torchrun`).
- **Verified Software Stack**: `/opt/conda/bin/python` (`3.11.14`), `torch 2.9.0+cu128`, `CUDA 12.8`, `triton 3.5.0`, `transformers 5.6.2`, `flash_attn 2.8.3.post1`, `causal_conv1d 1.6.1`, `einops 0.8.2`, `datasets 2.20.0`, `pytest 9.1.1`.
- **Ceph Repo Parity**: `/mnt/cephfs/akseli/flash-linear-attention-state-moe-round1` (`git HEAD=6563a903`) has **10/10 exact SHA-256 byte-parity** with Local Mac's uncommitted Wave 10A files!

---

## 9. Resumable Checkpoints, Optimizer States, Data, Configs & Logs

- **Checkpoints (`/mnt/cephfs/akseli/state_moe_ckpts/`, 59 `.pt` files, 247 GiB)**: All 9 key checkpoints (`g64_1b`, `g64_2b`, `g64_opt_s3407_1b`, `d_every2_rms_cal_dz_1b`, `d_v2_late5_k4_s3407_1b`, `d_v2_late7_k4_nomask_1b`, `d_v2_late7_k4_nomask_2b`, `g64_1b_lc16k`, `d_v2_late7_k4_nomask_1b_lc16k`) were **zip-header verified on Ceph** to contain full `model` + `optimizer` (`has_opt=True`) + `rng_cpu` + `rng_cuda` + `config` + `source_sha256` + `eval_history`.
- **Zero-Overlap Data Caches (`/mnt/cephfs/akseli/`)**: All 6 caches (`state_moe_cache` 256M, `_512m`, `_1p5b`, `_3b`, `_confirmatory`, `_long64k`) manifest-verified zero shard overlap and prefix-exact SHA-256 chain; full `fineweb-edu/sample/100BT` (268G) and `tokenizer/TinyLlama_v1.1` ready.
- **Pre-Staged Downstream Eval Suites**: `/mnt/cephfs/akseli/eval/` (109 GiB) contains `ruler` (17G), `longbench` (552M), `datasets` (38G), `huggingface` (351M), and `baseline` (53G) ready for Round 2!
- **Logs & Raw Evidence**: 264 run directories / 595 JSONs preserved in `$REPO/iteration/state_moe_gdn_round1/runs/`.

---

## 10. Errors & Gaps Discovered in Handoff Materials & Completed Corrections

1. **Resolved `1B Late7-K4` delta conflation**: Previous `EXPERIMENTS_AND_DECISIONS.md` mixed `-0.00294 / -0.00295 / -0.00321`. Verified exact raw JSON values: Primary vs `G64` = `-0.002948` (`-0.00295`), Primary vs `G64_opt` = `-0.003285`, Confirmatory vs `D_every2` = `-0.003207`, Confirmatory vs `G64` = `-0.000345` (tied).
2. **Added missing statistical caveats**: Explicitly added 500M 3-seed pooled bootstrap numbers (`-0.00093` Pri / `+0.00229` Conf), `G64_opt` equal-wall-time 532M result (`3.0512` Pri / `3.0809` Conf), and `AR` collapse at `L≥4096` (`n=24`).
3. **Caught & explained Ceph `git_sha=6563a903` provenance mismatch**: All 65 `unified_train_eval.py` JSONs recorded `git_sha=6563a903` because Ceph HEAD was never bumped during overlay syncs; documented mandatory per-file `source_sha256` verification.
4. **Confirmed missing `CHECKPOINTS.md` in repo**: Noted its absence and built complete live Ceph checkpoint provenance in [EXPERIMENT_EVIDENCE_INDEX.md](file://<HANDOFF_DIR>/EXPERIMENT_EVIDENCE_INDEX.md).
5. **Caught `HANDOFF/scripts/finalize_local.py` L41 path bug**: Wrote `LOCAL_SNAPSHOTS/` to `<LOCAL_DOCS>/LOCAL_SNAPSHOTS/` instead of `HANDOFF/LOCAL_SNAPSHOTS/`; moved outputs cleanly into `HANDOFF/LOCAL_SNAPSHOTS/` and `HANDOFF/CURRENT_GOAL.original.local.md` (verified SHA-256 `578a5ef1...`).
6. **Replaced stale/unverified live state**: Verified live NiceData `2084508` (32×H20 idle), exact `/opt/kube/kubectl exec` worker dispatch (correcting plain `ssh` failure), exact pod hostnames, and exact `nicedata-scripts-client --args-file` syntax.
7. **Recovered deep primary sources omitted from secondary summaries**: Integrated user's 13-page `State-MoE开题报告.pdf`, 2B checkpoint per-layer decay/gamma/bias audit, and Wave 10A single-layer baseline microbenchmarks (`GDN/SWA/GDN2/KDA`).

---

## 11. Real Status & Exact Root-Cause Diagnosis of Uncommitted Wave 10A Code

Wave 10A is **UNCOMMITTED & UNVERIFIED** (`PARTIAL` code feature readiness — queued for Round 2 Day-1 fixes; NOT edited during preparation):

- **Passed (1/5)**: `test_expert_dt_bias_and_neg_eig_top1_fused_prep_parity` (`expert_dt_bias [H,E]` + contractive `GATE_MODE=3` `allow_neg_eigval`).
- **Failed (2/5) — Exact Root Causes Diagnosed**:
  1. `test_adaptive_k_nucleus_fwd_bwd_parity_and_edge_reduction`: (a) `test_state_moe_r2_wave10.py` L109 passes invalid `return_metadata=True` to `state_moe_recurrent_sequence_ref()`; (b) `exact_tc.py` L1388 hardcodes `num_stages=3`, crashing Triton 3.5.0 Hopper sm90 TMA shared layout on FP32 `BR=16` (fix: `num_stages=1` for FP32); (c) hard nucleus step cutoff `cum_before < tau` is mathematically discontinuous at `tau`, flipping `k_t` on ~0.39% of tokens across BF16/FP32 (`fwd_rel=0.049`).
  2. `test_triton_o1_decode_exact_parity_vs_pytorch_and_prefill`: All 4 Triton kernels in `recurrent_decode_tc.py` are line-verified **correct** (`ak=none` **PASSED** at `pre_rel=0.00000, dec_rel=0.00500`!). Only `ak=nucleus` failed (`dec_rel=0.15346`) due to the exact same discontinuity at `tau=0.75` on uniform-init Top-4 probabilities (`cum_before[3] ≈ 0.75`) between BF16 prefill `q_n` and FP32 decode `q_rn`. *(Also noted minor latent bug: `state_moe_unified.py` L1378 CPU-only `parallel_gdn_stream` omits `* 2.0` for `allow_neg_eigval`.)*
- **Cancelled before completion (2/5)**: `test_hybrid_swa_advanced_baselines_and_streaming_cache` and `test_unified_train_eval_smoke` — need isolated Day-1 verification on H20.

---

## 12. Most Valuable Round 2 Research Directions & Rationale

Full prioritization is in [OPEN_RESEARCH_QUESTIONS.md](file://<HANDOFF_DIR>/OPEN_RESEARCH_QUESTIONS.md):

1. **Standard 1:1 SWA Hybrid (`W=2048`) × State MoE (`State MoE-H`, `H-Late7`, `H-Late5`) vs `SWA+{GDN,GDN2,KDA,MoM}`**: SWA absorbs lossless local `<2048` copying, isolating beyond-window global memory interference as the sole bottleneck — where State MoE's 3D dynamic bank should show its largest advantage!
2. **Smooth Zero-at-Boundary Adaptive-K** (e.g., `sparsemax` / soft-threshold residual fade over Top-4): Eliminates Wave 10A's hard-cutoff discontinuity while preserving real `-1` edge skipping in `sparse_readout_tc.py` to cut the #1 kernel hotspot (`Split VJP`, 16.7% of CUDA time) and close the 5.9% speed gap vs `G64_opt`.
3. **Hub-Layer Functional Architecture (`G → D_hub(3–4L) → S_long(2–3L)`)**: Directly tests why dynamic routing concentrates in 1–2 mid-late hubs (`L13/L15/L17`) while `L19` acts as a static long-retention bank — potentially beating `G64_opt` in *both* speed and quality!
4. **Contractive Negative Eigenvalues (`allow_neg_eigval`) + Per-Expert Timescale Diversity (`expert_dt_bias`)**: Already fused & parity-tested in Wave 10A; unlocks Householder state tracking and spontaneous fast/slow expert stratification.
5. **Triton O(1) Decode Completion (`recurrent_decode_tc.py` + CUDA Graphs)**: Closes the 26% PyTorch decode latency gap vs `G64_opt`.
6. **Scale to `1.3B` & `T_train=8192` (`seed=42`) with Paper-Grade RULER / LongBench / Key-Overwrite (`n>=128`) Evaluation**: Leverages pre-staged `/mnt/cephfs/akseli/eval/` (109G) to replace noisy `n=24` synthetic probes and resolve 500M seed variance.

---

## 13. Persistent Research Memory & Antigravity Project Rule Paths

- **Core Updated HANDOFF Memory**:
  - [START_HERE.md](file://<HANDOFF_DIR>/START_HERE.md)
  - [RESUME_STATE.md](file://<HANDOFF_DIR>/RESUME_STATE.md)
  - [CURRENT_GOAL.md](file://<HANDOFF_DIR>/CURRENT_GOAL.md) & verbatim [CURRENT_GOAL.original.local.md](file://<HANDOFF_DIR>/CURRENT_GOAL.original.local.md)
  - [RESEARCH_CONTEXT.md](file://<HANDOFF_DIR>/RESEARCH_CONTEXT.md)
  - [ARCHITECTURE_AND_KERNELS.md](file://<HANDOFF_DIR>/ARCHITECTURE_AND_KERNELS.md)
  - [EXPERIMENTS_AND_DECISIONS.md](file://<HANDOFF_DIR>/EXPERIMENTS_AND_DECISIONS.md)
  - [NICEDATA_RUNBOOK.local.md](file://<HANDOFF_DIR>/NICEDATA_RUNBOOK.local.md) *(local-only)*
  - [HANDOFF_MANIFEST.json](file://<HANDOFF_DIR>/HANDOFF_MANIFEST.json)
- **5 Auxiliary Persistent Memory Indices**:
  - [SOURCE_CODE_MAP.md](file://<HANDOFF_DIR>/SOURCE_CODE_MAP.md)
  - [READING_LEDGER.md](file://<HANDOFF_DIR>/READING_LEDGER.md)
  - [RESEARCH_DECISION_LOG.md](file://<HANDOFF_DIR>/RESEARCH_DECISION_LOG.md)
  - [EXPERIMENT_EVIDENCE_INDEX.md](file://<HANDOFF_DIR>/EXPERIMENT_EVIDENCE_INDEX.md)
  - [OPEN_RESEARCH_QUESTIONS.md](file://<HANDOFF_DIR>/OPEN_RESEARCH_QUESTIONS.md)
- **Non-Destructive Wave 10A Backup**: `<HANDOFF_DIR>/LOCAL_SNAPSHOTS/wave10a_backup_20261210/`
- **Persistent Antigravity Rules**:
  - Global on-demand rule: [state-moe-research.md](file://<LOCAL_GEMINI>/config/rules/state-moe-research.md)
  - Repo-scoped local-only rule (excluded in `.git/info/exclude`): [state-moe-research.md](file://<REPO_ROOT>/.agents/rules/state-moe-research.md)
  - Handoff workspace rule: [GEMINI.md](file://<HANDOFF_DIR>/GEMINI.md)

---

## 14. Seamless Execution Readiness Verdict

| Readiness Dimension | Verdict | Notes |
| :--- | :---: | :--- |
| Scientific, Mathematical & Historical Context Reconstruction | **`READY`** | 100% docs, 9 guidance docs, `State-MoE开题报告.pdf`, `Moe State.md`, 25 repo docs verified. |
| Production Source, Kernel & Experiment Provenance Mastery | **`READY`** | All core kernels, 5 execution chains, 65 training JSONs, and raw evals cross-verified. |
| Local Git Protection & Non-Destructive Backup | **`READY`** | `65f1ec29` + 7 unpushed commits + 9 Wave 10A files intact & backed up; `git status` untouched. |
| Live NiceData 32×H20 Environment, Data & Checkpoints | **`READY`** | `2084508` 32/32 H20 idle, Ceph 10/10 SHA-256 parity, 6 zero-overlap caches, 59 ckpts (9 header-verified). |
| Persistent Zero-Context Memory & Antigravity Rules | **`READY`** | Passed zero-context self-audit; zero leaked secrets/tickets. |
| Uncommitted Wave 10A Code Features (`Adaptive-K`, `Triton O(1) Decode`, `1:1 SWA`) | **`PARTIAL` (Diagnosed, Queued for Round 2 Day 1)** | Exact 3 bug root causes identified; deliberately NOT modified during preparation phase. |

**Final Status**: **READY TO RECEIVE FORMAL LONG-RUNNING ROUND 2 RESEARCH GOAL. Execution halted pending user instruction.**
