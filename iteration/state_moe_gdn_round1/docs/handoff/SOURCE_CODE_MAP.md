# State MoE — Source Code Map & Traced Execution Chains (`SOURCE_CODE_MAP.md`)

> Root repository: `<REPO_ROOT>` (branch `research/state_moe_gdn_round1`, HEAD `65f1ec29`, plus 9 uncommitted Wave 10A files).

---

## 1. Complete Module Classification

### A. Production Training & Inference Stack (Active)
| File | Lines | Status | Responsibility |
| :--- | :---: | :--- | :--- |
| `fla/layers/state_moe_unified.py` | 2,330 | **Production + W10A Mod** | Unified layer registry (`G64OptimizedLayer`, `UnifiedStateMoEAttention`, `MomAttentionWrapper`, `build_unified_state_moe_model`, `build_layer_schedule`), all candidates (`g64`, `g64_opt`, `m1`, `m2`, `s`, `b`, `d`), `hybrid_swa` 1:1 SWA, `gdn2`/`kda`/`mom` baselines, prefill + O(1) decode dispatch. |
| `fla/ops/state_moe/exact_tc.py` | 1,650 | **Production + W10A Mod** | Dual-Chunk BF16 Tensor Core Exact Projected State Routing (`fast_exact_projected_state_routing`, `_FastExactProjectedRoutingFn`, `_exact_dual_chunk_score_fwd_kernel`, `_exact_dual_chunk_fused_bwd_kernel`). |
| `fla/ops/state_moe/sparse_readout_tc.py` | 3,682 | **Production + W10A Mod** | Zero-sort write & read planners (`build_write_plan_components`, `build_read_plan_zero_sort` supporting `T=16384 K_r=4` & `-1` Adaptive-K edge skipping), PHBA compact owner queue (`_fused_owner_queue_kernel`), BF16 TC forward readout (`_tc_owner_readout_fwd_kernel`), and zero-spill Split VJP (`_tc_owner_vjp_dq_dk_dg_kernel` + `_tc_owner_vjp_dh_du_kernel`). |
| `fla/ops/state_moe/fused_router_gate.py` | 2,510 | **Production + W10A Mod** | Single-launch static prep (`_mega_static_route_prep_fwd/bwd_kernel` with FP32 deadzone bias, `GATE_MODE=1/2/3`, `expert_dt_bias`), generalized Top-$K_r$ (`KR=2..8`) dynamic score kernel (`_fused_dyn_score_top2_fwd/bwd_kernel` with `written_mask` & Wave 10A `ADAPTIVE_K`), fused dual-stream gate add, fused per-head index proj. |
| `fla/ops/state_moe/write_only_bwd.py` | 601 | **Production** | Unified single-pass write-only WY/UT backward merging all 3 `dv_new` sources (readout + boundary + intra-tile) and 2 `dh` sources into FLA's chunked Delta backward. |
| `fla/ops/state_moe/boundary_tc.py` | 2,216 | **Production** | Boundary index extraction (`extract_boundary_index_fwd` using `use_fast_smallr=True`; `extract_boundary_index_bwd` using vectorized `use_fast_smallr=False`) and Boundary-B (`fast_boundary_projected_state_routing`) production operator. |
| `fla/ops/state_moe/recurrent_decode.py` | 548 | **Production + W10A Mod** | PyTorch exact math oracle (`state_moe_recurrent_sequence_ref`) + single-step O(1) recurrent decode (`state_moe_recurrent_step`, `_apply_adaptive_k_weights`), Wave 10A hooks to `recurrent_decode_tc.py`. |
| `fla/ops/state_moe/exact_sparse_cand_tc.py` | 499 | **Production (Optional Path)** | Candidate-sparse Top-$C$ dynamic rerank (`rerank_mode="cand_sparse"` / `"exact_margin_prune"`). |
| `fla/ops/state_moe/mom_m1.py` | 788 | **Control/Baseline Op** | Compact write-only Shared-MoM (`M1` / `M2`) operator. |
| `fla/ops/state_moe/__init__.py` | 20 | **Production** | Public package exports. |

### B. Uncommitted / Unverified Wave 10A Code
| File | Lines | Status | Notes |
| :--- | :---: | :--- | :--- |
| `fla/ops/state_moe/recurrent_decode_tc.py` | 334 | **Wave 10A New (Needs W10A Fix)** | 4 fused in-place Triton O(1) decode kernels (`triton_gdn_single_step_inplace`, `triton_state_moe_inplace_write_update`, `triton_state_moe_index_score`, `triton_state_moe_sparse_read`). Passed `ak=none`; `ak=nucleus` failed only due to hard-threshold BF16/FP32 flip jitter. |
| `tests/ops/test_state_moe_r2_wave10.py` | 362 | **Wave 10A New (2 Fail, 1 Pass, 2 Incomplete)** | Tests Adaptive-K, `expert_dt_bias`/`allow_neg_eigval`, Triton O(1) decode, 1:1 SWA Hybrid + advanced baselines, and `unified_train_eval` smoke. |

### C. Official Untouched FLA Baselines & Shared Dependencies
| File | Lines | Status | Notes |
| :--- | :---: | :--- | :--- |
| `fla/layers/gated_deltanet.py` | 357 | **Official Baseline (UNTOUCHED)** | `git diff` empty (SHA-256 `6c0270ca...`). Primary Official `G64` control. |
| `fla/layers/attn.py` | 194 | **Official SWA Layer** | `Attention(window_size=2048, qk_norm=True, rope_theta=10000.0)` with constant-memory sliding-window `Cache` (L136–150). |
| `fla/layers/gdn2.py` / `kda.py` / `mom.py` | 327 / 316 / 864 | **Official Round 2 Baselines** | `GatedDeltaNet2`, `KimiDeltaAttention`, `MomAttention` (4-tuple wrapped by `MomAttentionWrapper`). |
| `fla/ops/common/chunk_delta_h.py` & `fla/ops/gated_delta_rule/chunk.py` | 845 / 250+ | **Official FLA Core** | Chunked WY/UT state transition (`chunk_gated_delta_rule_fwd_h`, `chunk_gated_delta_rule_bwd_dhu`) called inside State MoE's compact write stream. |

### D. Math Reference, Legacy Prototypes & Retired Implementations (Retained for Audit/Evidence Only)
- **Math Oracle**: `fla/ops/state_moe/recurrent.py` (865L) — early expert-major & compact-event recurrent Triton reference (kept for historical audit & unit testing; NEVER used in production training).
- **Legacy / Superseded Ops (9 files)**: `fla/ops/state_moe/{boundary.py, boundary_index.py, boundary_score.py, exact.py, sparse_core.py, sparse_plan.py, sparse_readout.py, static_chunk.py, transition_adjoint.py, write_only_core.py}` — Dec 4–7 pre-TC / pre-zero-sort prototypes; superseded by `*_tc.py` + `write_only_bwd.py` + `fused_router_gate.py`.
- **Legacy / Superseded Layers (6 files)**: `fla/layers/{state_moe.py, state_moe_boundary.py, state_moe_exact.py, state_moe_mom.py, state_moe_route.py, state_moe_static.py}` — early per-candidate wrappers superseded by `state_moe_unified.py`.

### E. Training, Evaluation, Causal Intervention & Test Harnesses
- `iteration/state_moe_gdn_round1/profiling/unified_train_eval.py` (902L, +W10A mod) — Canonical DDP training, checkpoint save/resume, zero-overlap validation, and warm benchmark harness.
- `iteration/state_moe_gdn_round1/profiling/diagnose_ckpt_interventions.py` (600L, +W10A mod) — Confirmatory Val eval + `gamma=0` (global/block/per-layer), `content_shuffle` (expert & time), `D→B`, `ep_gate=0`, `static_rerank_recall`, and layer parameter stats.
- `iteration/state_moe_gdn_round1/eval/long_context_memory_eval.py` (463L) — Constant-memory chunked streaming `4K→64K` CE, synthetic `Associative Recall` (`L1K..16K, F4..32`), `Key Overwrite`, and O(1) recurrent decode parity + latency bench.
- `iteration/state_moe_gdn_round1/profiling/prepare_fineweb_cache.py` (145L) — Deterministic uint16 zero-overlap FineWeb-Edu cache builder with SHA-256 manifest.
- `tests/ops/test_state_moe_audit_v2.py` (1,419L, 26 test functions / 78 parameterized CUDA+CPU tests) — Master regression & parity gate (all 78 passed on H20 at `e31471de`).

---

## 2. Five Mandatory End-to-End Execution Chains (Line-Verified)

### Chain 1: Token Input → Model Output Forward (`state_moe_unified.py`)
1. `GatedDeltaNetForCausalLM.forward(input_ids)` embeds tokens `[B, T] → [B, T, D=1024]`, passes through 24 `GatedDeltaNetBlock` layers (RMSNorm → Mixer → Residual → RMSNorm → SwiGLU MLP → Residual) → final RMSNorm → LM Head `[B, T, 32000]`.
2. In a `G64OptimizedLayer`: `qkv_proj` → fused short-conv1d (`conv_size=4`, SiLU) → fused `abg_proj` → `chunk_gated_delta_rule` (BF16) → `FusedRMSNormGated(eps=1e-5)` → `o_proj`.
3. In a `UnifiedStateMoEAttention` (Exact-D, prefill/train `T > 1`): `q_proj, k_proj, v_proj` → `ShortConvolution(SiLU)` → `a_proj, b_proj, g_proj` → `_mega_static_route_prep` (L2Norm $Q,K$, compute `write_logits`, `read_logits_static`, deadzone `write_idx`, unbiased `write_gate`, `log_decay`, `beta_eff`, update `pending_counts`) → `fast_exact_projected_state_routing(...)` → `FusedRMSNormGated(eps=1e-5)` → `o_proj`.
4. In a `hybrid_swa` even layer: `fla.layers.attn.Attention` applies Q/K/V proj → `qk_norm` → RoPE (`theta=10000`) → FlashAttention sliding window (`W=2048`) → `o_proj`.

### Chain 2: Cross-Entropy Loss → Model Parameter Gradients Backward
1. `F.cross_entropy(logits[:, :-1], labels[:, 1:])` (FP32 logits) triggers PyTorch autograd through `UnifiedStateMoEAttention`.
2. Inside `_FastExactProjectedRoutingFn.backward`:
   - Split Readout VJP (`sparse_readout_tc.py`): Kernel 1 (`_tc_owner_vjp_dq_dk_dg_kernel`) yields `d_q_read`, `d_read_weight`, intra-chunk `d_k, d_g`; Kernel 2 (`_tc_owner_vjp_dh_du_kernel`) yields `d_h_read`, `d_v_new_read`.
   - Dynamic Routing Backward: `_fused_dyn_score_top2_bwd_kernel` propagates `d_read_weight → d_static, d_dyn_scores, d_gamma` → `_exact_dual_chunk_fused_bwd_kernel` yields `d_q_dyn, d_m, d_Z_pre, d_k_dyn, d_u_dyn, d_g_dyn` → `extract_boundary_index_bwd` yields `d_h_bnd, d_v_new_bnd, d_k_bnd, d_g_bnd`.
   - Merged Write-Only WY/UT Backward (`write_only_bwd.py`): sums `d_v_new = read + bnd + intra` and `d_h = read + bnd` → SINGLE call to FLA's chunked Delta backward → un-packs event grads `(d_k, d_v, d_g, d_beta)` back to `[B, T, H, ...]`.
3. `_mega_static_route_prep_bwd_kernel` propagates `(d_q, d_k, d_g, d_beta, d_static, d_write_gate)` through L2Norm, softplus decay, sigmoid beta, and address bank $C$ (and Wave 10A `expert_dt_bias`), then standard linear/conv backward finishes parameter gradients in BF16 autocast → accumulated into FP32 master grads → `clip_grad_norm_(1.0)` → FP32 AdamW step → post-step `update_router_bias()` (under `no_grad`, synced via `all_reduce` across DDP ranks!).

### Chain 3: Write Routing → State Transition → Read Routing → Sparse Readout (`exact_tc.py`)
`k_n, C, router_bias` → `_mega_static_route_prep` (`write_idx [B,T]`, `g [B,T,H]`, `beta_eff [B,T,H]`) → `build_write_plan_components` (zero-sync histogram + prefix pack into compact streams `cu_seqlens`, `chunk_indices`, `event_token_idx`) → FLA `chunk_gated_delta_rule_fwd_h` (`event_h [N_chunks, H, K, V]`, `event_v_new [B*T, H, V]`, `event_g_cumsum`) → `extract_boundary_index_fwd` (`Z_pre [B, N_tiles, H, E, K, r]`) → `_exact_dual_chunk_score_fwd_kernel` (`dyn_scores [B, T, H, E]`) → `_fused_dyn_score_top2_fwd_kernel` (`read_idx [B, T, K_r]`, `read_weight [B, T, K_r]`) → `build_read_plan_zero_sort` (O(N) counting sort, skips `-1`) → `_fused_owner_queue_kernel` → `_tc_owner_readout_fwd_kernel` (`o [B, T, H, V]`).

### Chain 4: Training Script → Real GPU Distributed Execution (`unified_train_eval.py`)
`nicedata_submit_job` (on `launcher` or via `kubectl exec` to `worker-0..2`) → `torchrun --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1` → `init_process_group("nccl")` → memory-map `uint16` cache (`state_moe_cache_3b`) with deterministic rank/step slicing (`seed` + `step * GBS`) → `build_unified_state_moe_model` (identical step-0 weights across ranks; `fork_rng` preserves router init under `opt_gdn_layers`) → `DDP(model)` → microbatch loop (`grad_accum=2`, `no_sync()` on non-final microbatches) → FP32 AdamW + cosine LR (`horizon=22888`) → `all_reduce` deadzone `pending_counts` & update `router_bias` → periodic zero-overlap Primary Val eval → atomic rank-0 checkpoint save (`model`, `optimizer`, `rng_cpu`, `rng_cuda`, `eval_history`, `source_sha256`) + JSON summary.

### Chain 5: Checkpoint Load → Constant-Memory O(1) Recurrent Decoding (`long_context_memory_eval.py` + `recurrent_decode*.py`)
`torch.load(ckpt_path)` → reconstruct exact model from `ckpt["config"]` → `load_state_dict(ckpt["model"])` → initialize FLA `Cache()` (`conv_state [B, D, 4]`, `recurrent_state`: `[B, H, K, V]` for GDN, `[B, H, E, K, V]` for State MoE, sliding `[B, H_kv, W, D]` KV for SWA) → **Prefill** (`T > 1`): runs chunked Triton prefill with `output_final_state=True`, populates `Cache` → **Decode loop** (`T = 1` per token): `UnifiedStateMoEAttention` invokes `state_moe_recurrent_step` (or Wave 10A `recurrent_decode_tc.py` fused in-place Triton kernels: `triton_state_moe_inplace_write_update` → `triton_state_moe_index_score` → Top-$K_r$ → `triton_state_moe_sparse_read`), updating `recurrent_state` in-place in $O(1)$ memory and $O(E D_k r + K_r D_k D_v)$ compute per step!


---

## Round 2 Additions & Verified Core Source SHA-256 (2026-12-11)

- **New Round 2 Production Modules**:
  - `fla/ops/state_moe/write_only_ew.py`: Decoupled Erase/Write chunkwise WY/UT kernel + zero-intermediate-HBM `fused_ew_pregate` Triton autograd kernel.
  - `iteration/state_moe_gdn_round1/eval/paper_eval_suite.py` (`SHA-256: 3586587e22e55c1dbbbfafa903a0e19f654ee707a8ad67eab17f39e1d8374567`): Unified paper evaluation harness (Primary/Confirmatory CE, WikiText-2, LAMBADA, 5-task MCQA, 128-trial MQAR/Beyond-SWA/Key-Overwrite, RULER 1K–16K, BASED FDA/SWDE, 4K–64K length generalization, O(1) decode parity & exact cache accounting, and `--gamma0`/`--d-to-b`/`--shuffle-expert` causal interventions).
  - `tests/ops/test_state_moe_r2_wave11_ew.py`: Full H20 pytest gate for `write_only_ew`, `fused_ew_pregate`, `head-EW`, and Split-VJP K4.
  - `iteration/state_moe_gdn_round1/ROUND2_SYNTHESIS_REPORT.md`: Complete Round 2 synthesis report.
- **Verified Production Core SHA-256 (`2026-12-11`)**:
  - `fla/layers/gated_deltanet.py`: `6c0270ca32170687c547b599afedc64e56202a95a2b262f32b201b36acc5ca71` (**100% UNTOUCHED**)
  - `fla/layers/state_moe_unified.py`: `62f91741839dc6430bc4f1ce4ef3f24e85e30bb0eff8a6e8f3a50e256418f9af`
  - `fla/ops/state_moe/exact_tc.py`: `f949642a64a9d3b7e6117eab8ed08da1f08606a25b929144bb4431cec52176e2`
  - `fla/ops/state_moe/fused_router_gate.py`: `14894dad99ceb4d21e806764768a65958bc4064a5547fe652be6780693e0bef0`
  - `fla/ops/state_moe/sparse_readout_tc.py`: `ff7ecdb04f7c2ba0de518d6f64975d993dfcfec68b765482e8a46ab476f756ad`
  - `fla/ops/state_moe/recurrent_decode_tc.py`: `e5182dea39f9fe11e1e0f59a68b515e9ef367c8e92277d0402a379dc32706405`
  - `iteration/state_moe_gdn_round1/profiling/unified_train_eval.py`: `55e899c79d7e76d2ebd2cd25ca970219a2c3da0181aec67dd90ac749826fa7f6`
  - `tests/ops/test_state_moe_r2_wave10.py`: `ad52bb8bc0ece7c78ac62cf00e12caf3e7a94c36ab51c3de31eae1393018dc1e`

---

## Round 3 New Core Files (2026-12-15)
- `fla/layers/ds_state_moe.py`: Unified pluggable `DSStateMoELayer` (`gdn`, `kda`, `gdn2`), layer-wise `shared_heads_map` (`hr=0` support), strict single-mechanism interventions, zero-sync CUDA-Graph decode.
- `fla/ops/state_moe/exact_gk_tc.py`: Channel-wise decay exact-GK Triton forward & VJP with **Pass #5B Adaptive-Window Sorted-Rank Anchoring** + `BV=128`.
- `fla/ops/state_moe/write_only_gk.py`: Compact channel-decay/EW WY/UT transition kernels & fused decay/gate prep.
- `fla/ops/state_moe/recurrent_decode_gk_tc.py`: Selected-only O(1) inplace Triton decode kernels for `kda_ew` and `gdn2`.
- `iteration/state_moe_gdn_round1/eval/{audit_prefill_decode_and_memory.py, layerwise_head_ablation.py}` & `tests/ops/test_state_moe_r3_gk.py`.
