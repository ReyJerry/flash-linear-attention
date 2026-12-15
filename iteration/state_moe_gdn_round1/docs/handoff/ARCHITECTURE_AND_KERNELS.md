# State MoE — Architecture, Production Triton Kernels & Wave 10A Technical Audit

> Line-verified directly against `$REPO/fla/layers/state_moe_unified.py` (2,330L), `fla/ops/state_moe/*.py`, `fla/layers/{gated_deltanet,attn,gdn2,kda,mom}.py`, `tests/ops/test_state_moe_{audit_v2,r2_wave10}.py`, and `operator_profile_w2.json`.

---

## 1. Production Model Architecture (`fla/layers/state_moe_unified.py`)

### 1.1 Layer Registry & Heterogeneous Scheduling (`build_unified_state_moe_model`)
- Base model: `GatedDeltaNetForCausalLM` (`hidden=1024, 24L, H=8, D_k=64, D_v=128, expand_v=2.0`, `374M` params with TinyLlama `32K` vocab; scalable up to `1.3B` in Round 2).
- **`G64` (Official untouched baseline)**: Uses stock `fla/layers/gated_deltanet.py` (`git diff` is **EMPTY**, SHA-256 `6c0270ca...`).
- **`G64_opt` (`G64OptimizedLayer`)**: Exact mathematical parity with `G64` (`norm_eps=1e-5`, FP32 short-conv weight parity fixed in `e3adb643`), fusing `a,b,g` projections (`fuse_abg_proj=True`) and `FusedRMSNormGated`. **RNG hygiene (`e31471de`)**: wraps `G64OptimizedLayer.__init__` in `torch.random.fork_rng(devices=[])` so `opt_gdn_layers=True` never shifts step-0 router initialization RNG!
- **Layer Schedule Presets**:
  - `every_2`: Odd layers `[1,3,5,7,9,11,13,15,17,19,21,23]` = Exact-D; even layers = GDN (`G64_opt`).
  - `preset:d_late7`: `[9,11,13,15,17,19,21]` = Exact-D (7L); remaining 17L = `G64_opt` (**Quality + Long-Context Champion**).
  - `hetero:13=d,15=d,17=d,19=d,21=d` (`preset:d_late5`): 5L Exact-D + 19L `G64_opt` (**Throughput Champion, >101% Official G64**).
- **Round 2 Standard 1:1 SWA Hybrid & Advanced Baselines (Uncommitted Wave 10A)**:
  - `hybrid_swa=True`: Replaces ALL even layers `{0, 2, ..., 22}` with `fla.layers.attn.Attention(window_size=2048, qk_norm=True, rope_theta=10000.0)` (`4.19M` params/layer at `H=8, kv=8, D=128`, verified constant-memory sliding-window `Cache` in `fla/layers/attn.py` L136–150!).
  - Odd layers `{1, 3, ..., 23}` host the recurrent family: `g64`, `g64_opt`, `gdn2` (`GatedDeltaNet2`), `kda` (`KimiDeltaAttention`), `mom` (`MomAttentionWrapper`, adapting 4-tuple return to 3-tuple), or State MoE (`every_2` = 12D, `preset:d_late7` = 5 GDN + 7D, `preset:d_late5` = 7 GDN + 5D).

### 1.2 Single-Layer Baseline Microbenchmark (`B=2, T=4096, D=1024`, H20 BF16)
From live probe `r2_probe_baselines_and_2b_audit_20261210` (`Moe State.md` L119,062) and `operator_profile_w2.json`:

| Layer (`H=8, D_k=64, D_v=128` unless noted) | Params / Layer | `B=2, T=4096` Fwd+Bwd (`ms`) | `B=1, T=16384` Fwd+Bwd (`ms`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `GDN_official` (`g64`) | `4.22M` | `4.298` (`4.190` W10A probe) | `6.275` | `0.357 GiB` @ 4K, `0.625 GiB` @ 16K |
| `GDN_opt_abg` (`g64_opt`) | `4.22M` | `4.058` (`3.877` W10A probe) | `5.991` | `-5.6%` vs official GDN |
| `SWA_w2048 (h8,kv8,d128)` | `4.19M` | `4.883` (W10A probe) | — | Param-matched to GDN! (`h16,kv4,d64`: `2.62M, 4.448ms`) |
| `GDN2 (h8,d64,v2)` | `5.19M` | `5.861` (W10A probe) | — | `h8,d128,v1`: `6.83M, 7.368ms` |
| `KDA (h8,d64,v2)` | `3.62M` | `5.215` (W10A probe) | — | `h8,d128,v1`: `4.74M, 6.136ms` |
| `S (E=16, K_r=2)` | `4.22M` | `4.817` | `6.472` | Static decoupled control |
| `B_sg (E=16, K_r=2)` | `4.22M` | `5.156` | `7.300` | Boundary index control |
| `D (E=16, K_r=2)` | `4.22M` | `5.350` | `7.872` | Exact Dual-Chunk K2 |
| **`D (E=16, K_r=4)`** | `4.22M` | **`5.647`** (`2.307` fwd + `3.339` bwd) | **`8.813`** (`2.743` + `6.067`) | **Production Champion layer** |
| `D (E=16, K_r=6)` | `4.22M` | `6.107` | `9.799` | Negative ablation (over-smoothed) |
| `D (E=32, K_r=4)` | `4.22M` | `5.702` | `9.478` | Negative ablation (under-covered @ 500M) |

---

## 2. Production Triton Forward & Backward Pipeline (Zero-Sync, Zero-Spill)

The production `Exact-D` execution pipeline eliminates ALL GPU→CPU syncs (`bincount`, `prepare_chunk_indices`), dense `[B,T,H,E,K,V]` materialization, and register spills:

1. **Stage 1 — Fused Static Prep (`fla/ops/state_moe/fused_router_gate.py`)**:
   - `_mega_static_route_prep_fwd_kernel` (single launch!): Q/K L2Norm + address logits $k^\top C, q^\top C$ + FP32 deadzone bias selection (unbiased `write_gate` via `GATE_MODE=1/2/3`) + GDN decay (`-exp(A_log)*softplus(a + dt_bias [+ expert_dt_bias])`) + `beta_eff = sigmoid(b) * write_gate` + in-place atomic `pending_counts` for deadzone EMA update (no sync!).
   - Wave 10A adds `HAS_EXPERT_DT` (`expert_dt_bias [H,E]`) and `GATE_MODE=3` (contractive negative eigenvalue gate `scale * (1 + sp/(1+sp))` ∈ `[1, 2)` for `allow_neg_eigval`).
2. **Stage 2 — Zero-Sort Compact Write Stream & Shared WY/UT (`sparse_readout_tc.py` + FLA `chunk_delta_h.py`)**:
   - `build_write_plan_components`: Zero-sync Triton histogram + prefix scan packs all $B \cdot T$ write tokens by expert into compact write streams (`chunk_size=64`) with a fixed-size dummy empty padding stream (`num_chunks <= B*T//64 + B*E`), eliminating dynamic shapes and CPU syncs.
   - Official FLA `chunk_gated_delta_rule_fwd_h` runs ONCE over compact write chunks, producing chunk boundary states `event_h [N_chunks, H, K, V]` and exact decoupled rank-1 updates `event_v_new [B*T, H, V]` + `event_g_cumsum` (scaled by `RCP_LN2` inside FLA).
3. **Stage 3 — Exact Dual-Chunk Dynamic Score & Top-$K_r$ Selection (`exact_tc.py` + `fused_router_gate.py`)**:
   - `extract_boundary_index_fwd` (`boundary_tc.py`): Uses `_extract_boundary_index_fwd_owner_smallr_kernel` (`use_fast_smallr=True`, `1.22×` faster) to materialize pre-tile projected index `Z_pre [B, N_tiles, H, E, K, r]`.
   - `_exact_dual_chunk_score_fwd_kernel` (`exact_tc.py`): Computes exact `dyn_scores [B, T, H, E]` in BF16 Tensor Cores (pre-tile GEMM + intra-tile exact causal event sum).
   - `_fused_dyn_score_top2_fwd_kernel` (`fused_router_gate.py`): Generalized in `e31471de` for **`KR=2..8`** + optional `written_mask` + Wave 10A `ADAPTIVE_K` (`act_k = (k < k_min) | (cum_before < tau)`, emitting `-1` sentinel for pruned edges). Computes RMS-normalized `dyn_scores`, `shared_scores = static + gamma * dyn_norm`, Top-$K_r$ `read_idx` & `read_weight`.
4. **Stage 4 — O(N) Zero-Sort Read Plan & PHBA-Style Compact Owner Sparse Readout (`sparse_readout_tc.py`)**:
   - `build_read_plan_zero_sort`: $O(N)$ counting-sort planner (no `torch.sort`, supports `num_tiles <= 1024`, i.e., `T=16384, K_r=4`; genuinely skips `read_idx == -1` edges for Adaptive-K!).
   - `_fused_owner_queue_kernel`: PHBA-inspired compact queue of non-empty `(write_chunk, query_tile)` work items.
   - `_tc_owner_readout_fwd_kernel`: Streams each active chunk's boundary state `h` and intra-chunk write updates `k, u` in SRAM (`BK=64, BV=128`), computing exact weighted sparse readout `o [B, T, H, V]` via BF16 Tensor Cores with FP32 accumulation.
5. **Stage 5 — Zero-Spill Split VJP + Merged Write-Only WY/UT Backward (`sparse_readout_tc.py`, `exact_tc.py`, `boundary_tc.py`, `write_only_bwd.py`)**:
   - **Split Readout VJP (`1.41×–2.18×` faster than monolithic VJP)**:
     - Kernel 1 (`_tc_owner_vjp_dq_dk_dg_kernel`, `_SPLIT_P1_HOIST_HU=True`): Computes `d_q_read`, `d_read_weight`, and intra-chunk `d_k, d_g` using exact `w`-factorization.
     - Kernel 2 (`_tc_owner_vjp_dh_du_kernel`, `vjp_bv=64`): Computes `d_h` and `d_v_new` with **zero register spills**.
   - **Dynamic Routing Backward**: `_fused_dyn_score_top2_bwd_kernel` $\to$ `_exact_dual_chunk_fused_bwd_kernel` (fuses `d_a_f * a_mat = d_f * f_mat`, producing `d_q_dyn, d_m, d_Z_pre, d_k_dyn, d_u_dyn, d_g_dyn`) $\to$ `extract_boundary_index_bwd` (uses vectorized `_extract_boundary_index_bwd_owner_kernel`, `use_fast_smallr=False`, faster than scalar reverse-suffix!).
   - **Unified Write-Only WY/UT Backward (`write_only_bwd.py`)**: Merges ALL 3 `d_v_new` sources (`readout + boundary + intra-tile`) and 2 `d_h` sources (`readout + boundary`) into a SINGLE call to FLA's chunked Delta backward (`chunk_gated_delta_rule_bwd_dhu` + `chunk_bwd_dv_local` + `chunk_gated_delta_rule_bwd_dA` / WY adjoint), then `_mega_static_route_prep_bwd_kernel` completes parameter gradients.

### Torch Profiler Bottleneck Breakdown (`D_E16_K4` L17 2B, `B=2, T=4096`, H20, `operator_profile_w2.json`)
Total CUDA time per layer = **`4.389 ms`**. Top non-GEMM bottlenecks (prime targets for Round 2 kernel optimization):
1. `_tc_owner_vjp_dh_du_kernel`: **`0.380 ms` (8.66%)** — #1 custom kernel hotspot!
2. `_tc_owner_vjp_dq_dk_dg_kernel`: **`0.353 ms` (8.04%)** — #2 custom kernel hotspot!
3. Together, Split Readout VJP accounts for **`0.733 ms` (16.7%)** of full layer CUDA time (`>30%` of non-linear-projection time), scaling linearly with $K_r$. This directly motivates **Adaptive-K** (reducing average active edges $K_{\text{eff}} < 4$ without hurting quality) and further `K4` VJP fusion!

---

## 3. Exact Line-Level Root-Cause Audit of Uncommitted Wave 10A Code

At handover (`2026-12-10`), 9 uncommitted Wave 10A files exist locally (identical SHA-256 on Ceph, backed up in `LOCAL_SNAPSHOTS/wave10a_backup_20261210/`). Job `r2_w10a_verify_and_bench_20261210` ran 4 of 5 tests in `tests/ops/test_state_moe_r2_wave10.py`:
- **`test_expert_dt_bias_and_neg_eig_top1_fused_prep_parity`**: **PASSED**!
- **`test_adaptive_k_nucleus_fwd_bwd_parity_and_edge_reduction`**: **FAILED** — 3 exact root causes diagnosed from source:
  1. *Test signature bug*: `tests/ops/test_state_moe_r2_wave10.py` L109 passes `return_metadata=True` to `state_moe_recurrent_sequence_ref()` which takes no such kwarg (it always returns `(out, cache, meta)`).
  2. *Hopper sm90 FP32 Triton TMA crash*: `_exact_dual_chunk_fused_bwd_kernel` (`exact_tc.py` L1388) hardcodes `num_stages=3` (`_EXACT_BWD_NUM_STAGES=3`). Under `torch.float32` + `BR=16`, Triton 3.5.0 throws `Illegal shared layout; expected collapsed shapePerCTA to be at least [8, 32], collapsedTmaShape: [4, 512]`. **Fix**: pass `num_stages=1` when `q.dtype == torch.float32`.
  3. *Mathematical discontinuity of hard nucleus thresholding*: `_fused_dyn_score_top2_fwd_kernel` (`fused_router_gate.py` L867–874) and `_apply_adaptive_k_weights` (`recurrent_decode.py` L44–52) implement identical logic (`act_k = (k < k_min) | (cum_before < tau)`), and `sparse_readout_tc.py` cleanly drops `-1` edges. However, hard step thresholding `cum_before < tau` is **discontinuous at `tau`**: tiny BF16/TF32 score diffs flip `k_t` on ~0.39% of tokens (`read_idx match = 0.9961`), discontinuously dropping an expert's ~25% weight (`fwd_rel = 0.049`, `bwd_rel = 0.034–0.060`).
- **`test_triton_o1_decode_exact_parity_vs_pytorch_and_prefill`**: **FAILED ONLY UNDER `ak=nucleus`** (`ak=none` **PASSED** at `pre_rel=0.00000, dec_rel=0.00500`!).
  - All 4 new Triton kernels in `fla/ops/state_moe/recurrent_decode_tc.py` (`triton_gdn_single_step_inplace`, `triton_state_moe_inplace_write_update`, `triton_state_moe_index_score`, `triton_state_moe_sparse_read`) were line-by-line verified **correct**!
  - The `dec_rel=0.15346` mismatch under `ak=nucleus (k_min=2, tau=0.75)` is the **exact same discontinuity**: at random init, Top-4 softmax probabilities are nearly uniform `[~0.26, ~0.25, ~0.25, ~0.24]`, so `cum_before[3] ≈ 0.75` sits dead-on `tau=0.75`. Prefill computes `q_n` in BF16 while decode computes `q_rn` in FP32 (`state_moe_unified.py` L908), flipping `k_t` between 3 and 4 on boundary tokens!
  - *Minor latent bug also found*: `state_moe_unified.py` L1378 (CPU-only `parallel_gdn_stream` fallback) omits `* 2.0` for `allow_neg_eigval`.
- **`test_hybrid_swa_advanced_baselines_and_streaming_cache`**: Cancelled cleanly (`exit_code=-15`) while running (likely slow cold Triton compilation of `GDN2` + `KDA` + `MoM` + `SWA` or `MomAttention`'s Python routing loops). Needs fast isolated verification on Day 1 of Round 2.


---

## Round 2 Kernel & Systems Update (2026-12-11, Waves 10B–16)

1. **Wave 10A Recovery & Wave 10B Production Gate (`89/89` Pytest Green on H20)**:
   - Fixed `tests/ops/test_state_moe_r2_wave10.py` invalid `return_metadata=True` call.
   - Fixed Hopper `sm90` / Triton `3.5.0` FP32 `BR=16` TMA shared-layout compilation crash in `fla/ops/state_moe/exact_tc.py` (`num_stages=1` for FP32 `BR<=16`).
   - Fixed CPU `parallel_gdn_stream` `allow_neg_eigval` `2.0×` mismatch in `fla/layers/state_moe_unified.py`.
   - Implemented fused $C^1$-smooth `1.5-Entmax` & $C^0$ `Sparsemax` fwd/bwd in `fla/ops/state_moe/fused_router_gate.py` (`ADAPTIVE_K_MODE = 2, 3`) and selected-only Triton O(1) decode in `fla/ops/state_moe/recurrent_decode_tc.py`.
2. **Wave 11B/11C Kernel Innovations (`40/40` H20 Pytest Green)**:
   - **`fla/ops/state_moe/write_only_ew.py`**: Decoupled Erase/Write chunkwise WY/UT kernel + zero-intermediate-HBM `fused_ew_pregate` Triton autograd kernel (`--ew-gate-granularity head`, `+0.025%` params, `-2.3%` faster than coupled K4).
   - **Split-VJP K4 (`fla/ops/state_moe/sparse_readout_tc.py`)**: `split_p1_qb=64, split_p2_bv=128` cut K4 backward latency by **`-14.7%`** (`0.963 ms → 0.821 ms` on H20).
   - **GDN2-Aligned Standard 1:1 SWA Hybrid**: 0-based even = Linear Memory, odd = Causal FlashAttention SWA (`W=2048`, `qk_norm=True`, RoPE `10000.0`).
3. **Production Efficiency at `1.3B` (`8×H20`) & O(1) Decode**:
   - Training: `DS-Every2-v2-1.3B` `120.9k tok/s` (`98.4%` Official GDN `122.9k`, **`+4.8%` > GDN2 `115.3k`**), `56.57 GiB` (**`-11.04 GiB < GDN2 67.61 GiB`**); `DS-All9-H-v2-1.3B` `115.9k tok/s` (`> GDN2-H 113.9k`), `55.31 GiB` (`-5.18 GiB < GDN2-H`).
   - O(1) Decode (`B=1` / `B=32`): `DS-Late4-H-v2-1.3B` **`22.87 ms` / `1341.9 tok/s`** (`< GDN2-H 23.24 ms`, `1.00` parity); `DS-All9-H-v2-1.3B` `26.40 ms` / `1171.4 tok/s` (`1.00` parity); `DS-All18-v2-1.3B` `32.37 ms` / `929.8 tok/s` (`1.00` parity); `DS-Every2-v2-1.3B` `27.19 ms` / `1094.5 tok/s` (`0.88` parity due to BF16/FP32 top-6 tie boundary — documented in §7 of `ROUND2_SYNTHESIS_REPORT.md`).
   - Verified `fla/layers/gated_deltanet.py` SHA-256 unchanged (`6c0270ca32170687c547b599afedc64e56202a95a2b262f32b201b36acc5ca71`).

---

## Round 3 Update (2026-12-15): Pluggable `DSStateMoELayer` (GDN/KDA/GDN2), Pass #5B Adaptive-Window Anchoring & Zero-Sync CUDA-Graph Decode
- **Universal Layer (`fla/layers/ds_state_moe.py`)**: Unifies GDN, KDA (key-channel decay), and GDN2 (key-channel decay/erase + value-channel write) behind one pluggable interface supporting arbitrary layer-wise `shared_heads_map` (including `hr=0` zero-overhead dense layers), strict single-mechanism interventions (`gamma0`, `exact_to_boundary`, `dyn_score_shuffle`, `state_content_shuffle`, `zero_routed`, `zero_shared`), and zero-sync CUDA-Graph decode.
- **Pass #5B Adaptive-Window Sorted-Rank Anchoring (`fla/ops/state_moe/exact_gk_tc.py`)**: Fixes the real-training `99.4%` fast-decay `has_huge` slowdown by splitting diagonal sub-chunks into an overflow-free strict-prefix Tensor Core GEMM (anchored at `g[p_lo-1]`) + tight diagonal band `[p_lo, p_hi]` + hoisted `h_v0` + `BV=128` (`2.22×` `ro_fwd`, `1.93×` `ro_vjp`, `1.49×` routed op, `+6.9%` end-to-end `1.3B Pure` training speed `83.97K -> 89.75K tok/s`, `100%` FP64 parity).
- **Zero-Sync CUDA-Graph Decode (`fla/ops/state_moe/recurrent_decode_gk_tc.py`)**: `1.3B Pure DS-KDA 16S+2R` hits **`2.381 ms/tok` (`420 tok/s`, `12.1×` vs Eager)**; `512p+64d` parity verified **`100.00%` FP32 (`512/512`)** and **`99.22%–99.805%` BF16**.
