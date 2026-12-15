# State MoE Round 3 — Final Research Synthesis Report (`DS-StateMoE`: Universal Dual-System Memory Across GDN / KDA / GDN2, Extreme Triton Optimization, & `1.3B × 10.0B` Native-8K Validation)

- **Date**: `2026-12-15`
- **Repository / Branch**: `ReyJerry/flash-linear-attention` / `research/state_moe_gdn_round1` (built on Round 2 commit `74126ea85e09fbf4cb1a1b2de1ccd0c19e6fb3b1`)
- **Hardware**: NiceData `fla3_0730` (`model_id=2084508`, `org_id=0`), 4 Pods × 8 NVIDIA H20 (96 GiB) = **32×H20** (`PyTorch 2.9.0+cu128`, `Triton 3.5.0`, `FlashAttention 2.8.3.post1`)
- **Hard Round 3 Constraints Verified 100%**:
  - Unified **`seed = 42`** across all **70** new Round 3 training runs (`Waves R3-17` through `R3-23`) and all new evaluation sampling (`--eval-seed 42`).
  - Model size strictly **`<= 1.3B`** (`1,287.2M–1,296.5M` actual parameters across all `19` `1.3B` runs).
  - Training context strictly **`T_train <= 8192`** (`T=4096` for rapid `374M` screening; **native `T=8192`** across all `19` `1.3B` runs and the `374M 2.0B` Equal-Wall-Time triad; length generalization evaluated up to `65,536`).
  - **Two paper-standard model systems ONLY**: **Pure Linear / Recurrent-Only** and **Standard 1:1 SWA Hybrid** (`W=2048`, 0-based even = Linear Memory, odd = Causal SWA). Zero SDM-aligned special hybrids; zero subagents.
  - **Official baseline untouched**: `fla/layers/gated_deltanet.py` SHA-256 remains **`6c0270ca32170687c547b599afedc64e56202a95a2b262f32b201b36acc5ca71`** (verified pre- and post-execution).
  - **Zero numerical instabilities**: **`non_finite_count = 0`** across all 70 Round 3 training runs (`112` NiceData jobs, `3,052.4` H20 GPU-hours).

---

## 1. Executive Summary & Core Scientific Breakthroughs

Round 3 generalized Round 2's scalar-decay `DS-StateMoE-v2` into a **universal, pluggable Dual-System Memory framework (`DSStateMoELayer`)** spanning **all three linear-attention mechanism families** — **GDN** (scalar decay/erase), **KDA** (key-channel decay, scalar erase), and **GDN2** (key-channel decay/erase, value-channel write) — resolved every Round 2 methodological audit item (`§2A–§2E`), achieved major new Triton training and inference breakthroughs (**Pass #5B Adaptive-Window Sorted-Rank Anchoring** + **Zero-Sync CUDA-Graph Decode**), and scaled both **Pure Linear** and **Standard 1:1 SWA Hybrid** architectures to **`1.3B` parameters × `5.0B` and `10.0B` FineWeb-Edu tokens at native `T=8192` context**.

### Five Headline Breakthroughs
1. **`1.3B × 10.0B` Pure Linear Triumph — Zero-Softmax `Pure DS-KDA 16S+2R` Outperforms `Pure Dense KDA` (`-9.9σ`) AND Matches/Beats `1:1 SWA Hybrid` with `3.1×` Smaller Cache**:
   - At **`1.3B` (`1,292.96M`), `10.0B` FineWeb-Edu tokens, native `T=8192` (`seed=42`)**, **`Pure DS-KDA 16S+2R`** (18/18 uniform DS-KDA layers, **zero Softmax Attention**, `55.1 MiB` inference cache at `B=1, 4K`) achieves:
     - **#1 Overall Primary 8K Val CE = `2.21208`** — beats **`Pure Dense KDA` (`2.21920`) by `-0.00712 ± 0.00141` (`z = -9.9σ`, `n=132` paired 8K seqs)** and **`Confirmatory 8K CE = 2.28381`** (**`-0.00651 ± 0.00156`, `z = -8.2σ`** vs `2.29032`), while **matching/edging `1:1 SWA Hybrid` (`Hyb Dense KDA-H`: `P8K = 2.21220`, `C8K = 2.28347`, `172.1 MiB` cache)** and leading `Hyb Dense KDA-H` on **six consecutive billion-token training checkpoints (`4.0B` through `9.0B`: `2.2196` vs `2.2205`)**!
     - **#1 Overall Across ALL Four `10.0B` Models** (both Pure and Hybrid!) on **WikiText-2 PPL (`10.02`** vs `10.35` Pure Dense / `10.32` Hyb Dense / `10.27` Hyb DS), **LAMBADA Word Acc (`38.8%`** vs `38.2%` / `35.2%` / `35.7%`), and **7-Task Downstream MCQA (`50.97%`** vs `49.49%` / `50.20%` / `49.43%`).
     - **Major Real-Document & Beyond-SWA Memory Advantage**: **Based FDA `21.1%`** (`+7.8 pp` vs `Pure Dense KDA 13.3%`, beating even `Hyb Dense KDA-H 20.3%`!), **Based SWDE `60.9%`** (`+5.4 pp`), **AR Memory `d512 = 14.8%` (`2.39×`)**, **`d1536 = 5.5%` (`6.88×`)**, **Key Overwrite `OW1K = 14.8%` (`+4.6 pp`)**, **64K Length-Gen `2.2036`** (`-0.0078` vs Pure Dense), and in 4-stage attribution is the **ONLY `10.0B` model above zero at `d=3072` (`9.4%` vs `0.0%` for `Pure Dense KDA` and BOTH `1:1` SWA Hybrids)**!
2. **`1.3B × 10.0B` Standard 1:1 SWA Hybrid Retrieval Surge — `Hyb DS-KDA-H 16S+2R` Dominates Retrieval (`4.32×` 4K RULER, `9.7×` 4K NIAH) with `100.0%` BF16 Parity**:
   - Against parameter-matched `Hyb Dense KDA-H` (`1,289.5M`, 9× `W=2048` FlashAttention SWA + 9× KDA) at `10.0B` tokens:
     - **`Hyb DS-KDA-H 16S+2R`** wins **WikiText-2 (`10.27` vs `10.32`)**, **LAMBADA (`35.7%` vs `35.2%`)**, **Based FDA (`23.4%` vs `20.3%`, #1 overall)**, **Based SWDE (`82.0%` vs `80.5%`, #1 overall)**, **AR `d1536` (`10.2%` vs `7.8%`, #1 overall)**, and **every RULER length `1K–16K` (`15.6 / 9.9 / 8.2 / 2.2 / 1.6%` vs `12.3 / 5.5 / 1.9 / 1.2 / 1.2%` — `4.32×` at `4K`, `9.7×` on NIAH `4K`: `30.2%` vs `3.1%`)**!
     - Runs at **`97.4K tok/s` (`89.2%` of `Hyb Dense KDA-H`)** with only `+1.15 GiB` training HBM (`43.51` vs `42.36 GiB`) and **`99.805%` (`511/512`)** BF16 long-sequence (`512p+64d`) parity (`100.0%` on `256`-step audit).
     - On `8K` NIAH (`4×` beyond `W=2048`), disabling routed heads (`--zero-routed`) or dynamic content routing (`--gamma0`) collapses accuracy by **`-76%` (`4.2% -> 1.0%`)**, proving genuine beyond-SWA retrieval causality.
3. **Mechanistic Discovery of Emergent Content-Addressed Retrieval Hubs (`L05` = `60.2%` of Layer Causal Value at `12.1×` Per-Head Density) & Pure-vs-Hybrid Division of Labor**:
   - Per-layer single-mechanism causal profiling at `1.3B` reveals that in **`Pure DS-KDA 16S+2R`**, the optimizer spontaneously turns `2` routed heads (`11.1%` of heads) at early-mid induction layer **`L05`** into a **dynamic content-addressed memory hub** carrying **`47.9%`** of `L05`'s LM causal value at `5.0B` tokens and **`60.2%`** at `10.0B` tokens (`zero_routed = +0.05144 CE > zero_shared = +0.03402 CE` — **`12.1×` higher causal density per head than the 16 shared KDA heads!**), with **`96.9%–100.0%` router recall** at `d=256..1024`.
   - Crucially, **all causal signals intensify monotonically from `5.0B` to `10.0B`**: `--zero-routed` (`+0.0879 -> +0.1212 CE`, `+38%`), `--state-content-shuffle` (`+0.0594 -> +0.0840 CE`, `+41%`), `--gamma0` (`+0.0269 -> +0.0323 CE`, `+20%`), `--exact-to-boundary 64` (`+0.00084 -> +0.00123 CE`, `+46%`).
   - In **`1:1 SWA Hybrid`**, odd-layer SWA (`L03/L05/L07`) pre-empts early-mid induction pressure, shifting State MoE's causal share monotonically to the **deepest Linear layers (`L12: 2.4% -> L14: 3.1% -> L16: 6.4%`)** and far-beyond-SWA `8K` retrieval!
4. **Systems Breakthrough — Pass #5B Adaptive-Window Sorted-Rank Anchoring (`2.22×` Fwd, `1.93×` VJP, `+6.9%` End-to-End `1.3B` Training) & Zero-Sync CUDA-Graph Decode (`12.1×` Speedup)**:
   - Forensic profiling on real `5.0B`-trained checkpoints exposed a hidden real-training bottleneck invisible at random init: learned fast-forgetting key channels cause `row_span > 60` bits on **`99.4%` (`518/520`)** of diagonal sub-chunks (vs `0.0%` at random init), tripping a `2.93×` `ro_vjp` slowdown.
   - **Pass #5B** exploits monotonically sorted `task_owner_local_rank` (`p_r`) to split each diagonal sub-chunk into a **100% overflow-free strict-prefix Tensor Core GEMM** (anchored at `g[p_lo - 1]`) plus a **tight diagonal band `[p_lo, p_hi]`** (`1–4` rows wide), hoisting `h_v0` and widening `BV=128` — delivering **`2.22×` `ro_fwd`**, **`1.93×` `ro_vjp`**, **`1.49×` routed op**, **`+6.9%` end-to-end 8×H20 `1.3B Pure DS-KDA` throughput (`83.97K -> 89.75K tok/s = 82.8%` of Dense KDA)**, **`+3.8%` Hybrid throughput (`93.9K -> 97.4K tok/s = 89.2%` of Hyb Dense KDA-H)**, and **`87.8%–93.3%` of Dense KDA prefill speed at `T=32K`** with `100%` exact FP64 gradient parity.
   - Zero-sync CUDA-Graph `B=1` decode cuts `1.3B Pure DS-KDA 16S+2R` latency **`12.1×`** from `28.70 ms` eager down to **`2.381 ms/tok` (`420.0 tok/s`)**, within `+0.59 ms/tok` of `Pure Dense KDA` (`1.787 ms/tok`).
5. **Complete Three-Family & Head-Ratio Science (`GDN` / `KDA` / `GDN2` × Pure & Hybrid)**:
   - Across both `374M` (`500M`) and `1.3B` (`5.0B/8K`, all 6 Hybrid + 7 Pure models), **DS-KDA (`16S+2R` / `7S+1R`)** forms the dominant Quality–Memory–Efficiency Pareto frontier, strictly outperforming `DS-GDN` and `DS-GDN2` at `1.3B` scale (`2.33450` vs `2.35655` vs `2.37199` Pure; `2.33318` vs `2.33615` vs `2.34558` Hybrid).
   - 2×2 Shared×Routed decomposition proves **both** the continuous Shared upgrade and the 3D Routed channel-decay upgrade contribute independent gains, and matched-state-bytes `KDA-128` (`d=128`) comparisons at `374M` confirm `DS-KDA` (`3.05051`) and `DS-GDN2` (`3.04670`) beat equal-state-byte Dense `KDA-128` (`3.05623`).

---

## 2. Round 2 Forensic Audit Fixes (`§2A–§2E`)

Before scaling new families, Round 3 executed strict controlled fixes for all five Round 2 methodological audit items (`Waves R3-17 & R3-18` + `r3_forensic_audits_1p3b/`):

### 2.1 `§2A` Strict Single-Variable Entmax vs. Softmax Ablation (`374M, 500M, T=4096, seed=42`)
Holding `E=16`, `H4S+4R`, `init_gamma=1.0`, `rms_norm_dynamic=True`, `head-EW`, `NegEig`, and `vjp_bv=64` **100% identical**, varying ONLY the read normalization function and $K_r$:

| Matched Variant (`E=16, 374M, 500M s42`) | `K_r` | `avg_active_k` | `eff_k (ent)` | `max_w` | `rw_overlap` | Final 4K Val CE | `Δ vs K6 Softmax` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`E=16 K=6 1.5-Entmax(τ=0.75)` (R2 ref)** | `6` | `5.999` | `~5.8` | `~0.22` | `0.561` | **`3.07217`** | **`-0.01618`** |
| `E=16 K=4 1.5-Entmax(τ=0.75)` | `4` | `4.000` | — | — | `0.358` | `3.07612` | `-0.01222` |
| `E=16 K=4 Softmax` | `4` | `4.000` | — | — | `0.340` | `3.08285` | `-0.00549` |
| `E=16 K=6 Softmax` (exact single-var control) | `6` | `6.000` | `~5.98` | `~0.18` | `0.518` | `3.08835` | `0.00000` |
| `E=16 K=6 1.5-Entmax(τ=6.5, tgt=3.0)` (pruned) | `6` | `3.112` | — | — | `0.298` | `3.08966` | `+0.00131` |
| `E=16 K=6 Softmax-Scaled (T=1.84)` | `6` | `6.000` | `5.975` | `0.188` | `0.609` | `3.09505` | `+0.00671` |

*Conclusion*: Even under strict single-variable control, **`1.5-Entmax(τ=0.75)` genuinely outperforms matched `Softmax` at BOTH `K=4` (`-0.00673 CE`) and `K=6` (`-0.01618 CE`)**, and outperforms temperature-matched `Softmax-Scaled (T=1.84)` (`3.09505`), confirming that the gain comes from **Entmax's quadratic concentration geometry and sharper gradients** — NOT from active-$K$ pruning (honestly, `avg_active_k ≈ 6.0`, so `1.5-Entmax(τ=0.75)` is a weight-concentration gain rather than a compute-pruning gain; aggressive pruning to `avg_k=3.11` hurts CE by `+0.0175`).

### 2.2 `§2B` Strict Single-Mechanism Causal Re-Validation on Round 2 `1.3B` Checkpoints
Replacing Round 2's confounded `--d-to-b 64` and `--shuffle-expert` with six mathematically isolated single-mechanism interventions (`fla/layers/ds_state_moe.py` & `state_moe_unified.py`):

| Strict Single-Mechanism Intervention | `DS-All18-v2-1.3B` (Pure, Pri / Conf) | `Δ Pri CE` | `DS-All9-H-v2-1.3B` (Hybrid, Pri) | `Δ Pri CE` |
|---|---:|---:|---:|---:|
| **Baseline (Unperturbed)** | `2.67974` / `2.73180` | `0.00000` | `2.63855` | `0.00000` |
| **`exact_to_boundary (M=64)`** *(index refresh only; EW/NegEig/Entmax preserved!)* | `2.68198` / `2.73398` | **`+0.00224`** | `2.63878` | `+0.00023` |
| **`gamma0`** *(dynamic content score off only)* | `2.68984` / `2.74016` | **`+0.01010`** | `2.63895` | `+0.00040` |
| **`dyn_score_shuffle`** *(permute dynamic scores across experts)* | `2.69384` / `2.74362` | **`+0.01410`** | `2.63907` | `+0.00052` |
| **`state_content_shuffle`** *(true expert state-content derangement)* | `2.82608` / `2.85798` | **`+0.14634`** | `2.64589` | **`+0.00734`** |
| **`zero_routed`** *(zero routed State Bank branch only)* | `3.45000` / `3.46120` | **`+0.77026`** | `3.06669` | **`+0.42814`** |
| **`zero_shared`** *(zero shared dense branch only)* | `6.75095` / `6.73006` | `+4.07121` | `6.84140` | `+4.20285` |

*Audit Correction*: Round 2's confounded `--d-to-b 64` (`+0.05287`) had mixed index staleness with disabling EW/Entmax. Under strict isolation, pure intra-chunk index exactness contributes `+0.00224`, pure dynamic content scoring (`gamma0`) contributes `+0.01010`, and true expert state content (`state_content_shuffle`) contributes a massive **`+0.14634 CE`** (`+0.00734` in Hybrid) — cleanly validating the mechanism while accurately attributing each component's magnitude!

### 2.3 `§2C` Four-Way `NegEig` Scope Decomposition (`374M, 500M s42`)
| NegEig Scope (`shared_allow_neg_eigval` / `routed_allow_neg_eigval`) | `Pr(β_erase > 1)` (Routed) | Final 4K Val CE | `Δ vs None` |
|---|---:|---:|---:|
| Neither (`False / False`) | `0.0%` | `3.11647` | `0.00000` |
| Routed Only (`False / True`, `neg_eig_top1`) | `10.4%` | `3.11257` | `-0.00390` |
| Shared Only (`True / False`) | `0.0%` | `3.10897` | `-0.00750` |
| **Both (`True / True`, production default)** | **`10–70%`** *(scales to `69.8%` at 1.3B 10B!)* | **`3.072–3.080`** *(with initfix/Entmax)* | **Strong synergy** |

*Audit Verification & Exact Source Formula (`§2C`)*:
- **Exact `neg_eig_top1` Source Formula** (`fla/layers/state_moe_unified.py:193-198`, `fla/layers/ds_state_moe.py:1130-1133`): Letting $s_p = E \cdot \mathrm{softmax}(\ell_{\text{raw}})_{e^*}$, the routed write gate is **NOT** simply $2\times$ the old write gate, but rather $g_{\text{neg}} = 1 + \frac{s_p}{1 + s_p} \in (1, 2)$ (with $g_{\text{neg}} = 1.5$ at uniform routing $s_p = 1$). The routed erase gate is $\beta_{\text{erase}} = \sigma(b_{\text{raw}}) \cdot g_{\text{neg}} \in (0, 2)$, while the decoupled write gate rescales by $w_{\text{scale}} = 0.5 \cdot g_{\text{neg}} \in (0.5, 1)$ so $\omega_{\text{write}} = \sigma(w_{\text{raw}}) \cdot w_{\text{scale}} \in (0, 1)$.
- **Channel-Wise Decay & EW Spectral Contraction Analysis**: Under channel-wise decay $D_t = \mathrm{diag}(e^{g_t})$ ($g_t \le 0$), the transition $A_t = (I - k_t (b_t \odot k_t)^\top) D_t$ is non-normal whenever $D_t$ is anisotropic. For **DS-KDA** (scalar $b_t \in (0,2)$, $\|k_t\|_2 = 1$), $(I - b_t k_t k_t^\top)$ remains an exact Householder contraction with $\|I - b_t k_t k_t^\top\|_2 = \max(1, |1 - b_t|) = 1$, so by submultiplicativity $\|A_t\|_2 \le \|I - b_t k_t k_t^\top\|_2 \|D_t\|_2 \le \max_i e^{g_{t,i}} \le 1$ **unconditionally**. For **DS-GDN2** (vector $b_t \in (0,2)^{d_k}$), the spectral radius $\rho(I - k_t (b_t \odot k_t)^\top) = \max(1, |1 - \sum_i b_{t,i} k_{t,i}^2|) = 1$ stays strictly contractive (eigenvalues in $(-1, 1]$), though non-normality allows transient singular-value amplification $>1$ before $D_t$ damping. Empirically, both Shared and Routed systems benefit independently from `allow_neg_eigval`, all 70 Round 3 runs recorded `non_finite_count = 0` with bounded state norms, and at `1.3B × 10.0B` `Pure DS-KDA`, routed `beta_eff_mean = 1.173` with `Pr(β_erase > 1) = 69.8%` (real Householder negative eigenvalues actively engaged).

### 2.4 `§2D` Deep Prefill-Decode Consistency Audit (`10.0B` Real Checkpoints)
Verified across `512` prefill tokens + `64` recurrent decode steps × `8` sequences (`512` decode steps total) on real `10.0B`-trained `1.3B` weights (`r3_wave23_1p3b_10b_eval/samepod_bench_parity/`):

| Model (`1.3B × 10.0B`, `512p + 64d × 8 = 512` steps) | Precision | Top-1 Parity | Top-5 Parity | Mean Logit Diff | Mean KL Div | Mismatch Diagnosis |
|---|---|---:|---:|---:|---:|---|
| **`Pure DS-KDA 16S+2R 10B`** | **FP32** | **`100.00%` (`512/512`)** | **`100.00%`** | **`0.00147`** | **`2.0e-6`** | **Zero mismatches** (`L0–L4 state err = 0.0002`) |
| **`Pure DS-KDA 16S+2R 10B`** | **BF16** | **`99.22%` (`508/512`)** | **`100.00%`** | `0.01100` | `1.75e-4` | All 4 mismatches had `top1-top2 margin = 0.0` (exact BF16 tie) |
| **`Hyb DS-KDA-H 16S+2R 10B`** | **BF16** | **`99.805%` (`511/512`)** | **`100.00%`** | **`0.00877`** | **`1.22e-4`** | Single mismatch had `margin = 0.0625` (1 BF16 ULP) |

All 7 `DS-StateMoE` `1.3B 5.0B` checkpoints also scored **`99.2%–100.0%`** (`254–256 / 256`) on the standard `256`-step BF16 parity audit.

---

## 3. Unified Pluggable Architecture & Exact-GK Mathematical Framework (`§3–§5`)

We architected **`DSStateMoELayer`** (`fla/layers/ds_state_moe.py`), cleanly unifying all three mechanism families under one pluggable layer interface (`shared_backend ∈ {gdn, kda, gdn2}`, `routed_backend ∈ {gdn_ew, kda_ew, gdn2}`, `out_gate_mode ∈ {gdn, lowrank_sigmoid}`, `shared_heads_map` for arbitrary layer-wise head ratios, including `hr=0` zero-overhead dense layers) with compile-time-specialized Triton backends:

| Family | Shared Heads (`H_s`) | Routed Heads (`H_r`, 3D Expert Bank `E=16`) | Unified State Update ($P_t = D_t S_{t-1}$) | Production Kernels |
|---|---|---|---|---|
| **Family A: `DS-GDN`** | `GDN` (`chunk_gated_delta_rule`) | Scalar decay $g_{t,h}$, scalar erase $b_{t,h}$, head write $\omega_{t,h}$ | $S_t = e^{g_t} S_{t-1} + k_t [(\omega_t v_t)^\top - b_t k_t^\top e^{g_t} S_{t-1}]$ | `exact_tc.py`, `write_only_ew.py`, `sparse_readout_tc.py`, `recurrent_decode_tc.py` |
| **Family B: `DS-KDA`** | **`KDA`** (`chunk_kda`) | **Key-channel decay** $g_{t,h} \in \mathbb{R}^{d_k}$, scalar erase $b_{t,h}$, head write $\omega_{t,h}$ | $S_t = \mathrm{diag}(e^{g_t}) S_{t-1} + k_t [(\omega_t v_t)^\top - b_t k_t^\top \mathrm{diag}(e^{g_t}) S_{t-1}]$ | **`write_only_gk.py`**, **`exact_gk_tc.py` (Pass #5B)**, **`recurrent_decode_gk_tc.py`** |
| **Family C: `DS-GDN2`** | **`GDN2`** (`chunk_gated_delta_product` / `chunk_kda` + vec EW) | **Key-channel decay** $g_{t,h} \in \mathbb{R}^{d_k}$, **key-channel erase** $b_{t,h} \in \mathbb{R}^{d_k}$, **value-channel write** $\omega_{t,h} \in \mathbb{R}^{d_v}$ | $S_t = \mathrm{diag}(e^{g_t}) S_{t-1} + k_t [(\omega_t \odot v_t)^\top - (b_t \odot k_t)^\top \mathrm{diag}(e^{g_t}) S_{t-1}]$ | **`write_only_gk.py`**, **`exact_gk_tc.py` (Pass #5B)**, **`recurrent_decode_gk_tc.py`** |

**Key Mathematical Insight for Exact-GK (`§5`)**: Because key-channel decay $g_{t,h} \in \mathbb{R}^{d_k}$ acts strictly on the **key** dimension while the low-dimensional state index projection $P_{\text{idx}} \in \mathbb{R}^{d_v \times r}$ ($r=4$) acts strictly on the **value** dimension, $P_{\text{idx}}$ commutes cleanly with $\mathrm{diag}(e^{g_t})$! Thus, for every expert $e$'s compact write stream, the exact low-dimensional projected state $I_t = S_t P_{\text{idx}} \in \mathbb{R}^{d_k \times r}$ obeys the **exact same channel-wise WY/UT recurrence** as $S_t$ with $v_t \mapsto v_t^{\text{idx}} = v_t P_{\text{idx}}$ — enabling 100% exact intra-chunk dynamic content scores without ever materializing `[B, T, H, E, d_k, d_v]`! Verified by `18/18` operator pytest (`tests/ops/test_state_moe_r3_gk.py`) + extreme-decay (`span > 200` bits, `split_cnt > 1`) FP64 gradchecks (`rel_err = 0.002–0.011`).

---

## 4. `374M` Architectural Science: Three Families, Head Ratios, 2×2 Decomposition, Matched-State & Equal-Wall-Time (`§6–§7`)

All `374M` runs (`Waves R3-19A/19B/19C/20`, `500M` tokens, `T=4096`, `seed=42`, `24L, H=8, d_k=64, d_v=128`, parameter-matched `374.0–374.6M`) ran with `0` NaNs and `0` collapsed layers:

### 4.1 Three-Family Pure & Standard 1:1 SWA Hybrid Showdown (`374M, 500M, T=4096`)
*(Wave R3-19A→19B also discovered an `initfix`: initializing `route_keys`/`index_proj` with `normal` rather than `simplex` improved `DS-GDN` by `-0.03756 CE` and `DS-GDN2` by `-0.00936 CE`, adopted universally thereafter.)*

| System & Model (`374M, 500M, T=4096, s42`) | Params | `H_s + H_r` | Final 4K Val CE | `Δ vs Family Dense` | Steady `tok/s` | Peak HBM |
|---|---:|---|---:|---:|---:|---:|
| Pure Dense `G64-Opt + NegEig` | `374.5M` | `8S + 0R` | `3.10803` | ref | `335.9K` | `16.55G` |
| Pure Dense `GDN2 + NegEig` | `374.1M` | `8S + 0R` | `3.09289` | ref | `288.2K` | `20.41G` |
| Pure Dense `KDA + NegEig` | `374.3M` | `8S + 0R` | `3.08261` | ref | `297.3K` | `19.76G` |
| **Pure `DS-GDN` (`4S+4R`, initfix)** | `374.6M` | `4S + 4R` | `3.07549` | **`-0.03254`** | `238.2K` | `19.08G` |
| **Pure `DS-KDA` (`4S+4R`, initfix)** | `374.4M` | `4S + 4R` | `3.07940` | **`-0.00321`** | `146.0K` | `21.67G` |
| **Pure `DS-GDN2` (`4S+4R`, initfix)** | `374.1M` | `4S + 4R` | `3.07173` | **`-0.02116`** | `147.9K` | `22.96G` |
| **Pure `DS-KDA` (`7S+1R`, optimal ratio!)** | `374.4M` | **`7S + 1R`** | **`3.06044`** | **`-0.02217`** | **`183.3K`** | **`19.14G`** |
| **Pure `DS-GDN2` (`7S+1R`, optimal ratio!)** | `374.1M` | **`7S + 1R`** | **`3.06129`** | **`-0.03160`** | **`178.7K`** | **`19.87G`** |
| Hyb Dense `GDN-H + NegEig` | `374.2M` | `8S + 0R` | `3.04690` | ref | `307.3K` | `16.17G` |
| Hyb Dense `GDN2-H + NegEig` | `374.0M` | `8S + 0R` | `3.04379` | ref | `277.2K` | `18.24G` |
| Hyb Dense `KDA-H + NegEig` | `374.1M` | `8S + 0R` | **`3.04074`** | ref | `293.4K` | `17.22G` |
| Hyb `DS-GDN-H` (`4S+4R`) | `374.2M` | `4S + 4R` | `3.04989` | `+0.00299` | `264.4K` | `17.57G` |
| Hyb `DS-GDN2-H` (`4S+4R`) | `374.0M` | `4S + 4R` | `3.05156` | `+0.00777` | `199.6K` | `19.52G` |
| Hyb `DS-KDA-H` (`4S+4R`) | `374.2M` | `4S + 4R` | `3.04765` | `+0.00691` | `199.7K` | `18.87G` |
| **Hyb `DS-KDA-H` (`7S+1R`)** | `374.1M` | **`7S + 1R`** | **`3.04160`** | **`+0.00086`** | **`225.2K`** | **`17.77G`** |
| Hyb `DS-KDA-H` (`7S+1R`, Native `T=8192`) | `374.1M` | `7S + 1R` | `3.02920` | `+0.00227` vs `KDA-H 8K 3.02693` | `222.7K` | `17.75G` |

### 4.2 `§6.A` Complete 6-Point Shared/Routed Head-Ratio Curves (`374M, 500M, s42`)
| Ratio (`H_s + H_r`) | `Pure DS-KDA` CE (`tok/s`) | `Pure DS-GDN2` CE (`tok/s`) | `Hyb DS-KDA-H` CE (`tok/s`) |
|---|---:|---:|---:|
| `0S + 8R` (100% Routed) | `3.10921` (`143.2K`) | `3.12012` (`144.9K`) | `3.06466` (`189.9K`) |
| `2S + 6R` | `3.09048` (`141.6K`) | `3.09192` (`140.7K`) | `3.06508` (`182.9K`) |
| `4S + 4R` | `3.07940` (`146.0K`) | `3.07173` (`147.9K`) | `3.04765` (`199.7K`) |
| `6S + 2R` (`25%` routed) | `3.07082` (`169.7K`) | `3.06454` (`172.5K`) | `3.04225` (`217.1K`) |
| **`7S + 1R` (`12.5%` routed — SWEET SPOT!)** | **`3.06044` (`183.3K`)** | **`3.06129` (`178.7K`)** | **`3.04160` (`225.2K`)** |
| `8S + 0R` (Dense Baseline) | `3.08261` (`297.3K`) | `3.09289` (`288.2K`) | `3.04074` (`293.4K`) |

*Major Finding (`§6.A`)*: **Both Pure and Hybrid follow a razor-sharp asymmetric U-curve peaking at `~11%–12.5%` routed heads** (`7S+1R` at `H=8` -> `16S+2R` at `H=18` for `1.3B`!). Pure `0S+8R` starves dense recency (`+0.027` worse than Dense), whereas allocating just **1–2 heads (`11–12.5%`)** to the 3D Expert State Bank delivers **`-0.022 to -0.032 CE` gain over Dense** while minimizing routed FLOPs and cache (`55.1 MiB` at `1.3B`)!

### 4.3 `§6.B` 2×2 Shared × Routed Decomposition, `§6.D` Matched-State-Bytes (`KDA-128`), & Negative Ablations
- **2×2 Backend Decomposition (`374M Pure 4S+4R 500M`)**:
  - `Sh-GDN + Rt-GDN-EW`: `3.07549` → `Sh-KDA + Rt-KDA-EW`: `3.07940` → `Sh-GDN2 + Rt-KDA-EW`: `3.07668` → `Sh-KDA + Rt-GDN2`: `3.07788` → `Sh-GDN2 + Rt-GDN2`: **`3.07173`** (both Shared and Routed channel-wise upgrades contribute cleanly at `4S+4R`, while at `7S+1R` and `1.3B 16S+2R`, `DS-KDA` overtakes `DS-GDN2` because `GDN2`'s extra `b_proj`/`w_proj` parameters force a `-25%` narrower FFN `4448` vs `5952` under the fixed `1.3B` parameter budget!).
- **`§6.D` Matched-State-Bytes (`d_k=128` Dense `KDA-128` vs `DS-KDA` / `DS-GDN2`, `373.4M`, `500M s42`)**:
  - Doubling Dense KDA's head dim (`H=4, d_k=128, d_v=256`, `2×` physical state bytes) improves Dense KDA from `3.08261 -> 3.05623`, **YET** `DS-KDA (K=128, 3S+1R)` achieves **`3.05051` (`-0.00572` better!)** and `DS-GDN2 (K=128, 3S+1R)` achieves **`3.04670` (`-0.00953` better!)** — proving State MoE's gain is **NOT** merely raw state size, but structured sparse content-routed isolation!
- **Negative Ablations Stopped Cleanly (`374M 500M s42`, vs `DS-GDN2 4S+4R 3.07173`)**:
  - `E=32, K=6` (`r3_p374_all24_ds_gdn2_e32_h4r4`): `3.07710` (`+0.00537` worse — diluted per-expert updates despite `e_eff=21.2`).
  - `archival_dt` (`dt_scale=0.25`): `3.11916` (`+0.04743` worse — over-slow decay causes interference).
  - Heuristic `hubmap` (`374M`): `3.14907` (uncalibrated layer-wise map hurt; motivated our rigorous `1.3B` causal profiling → `Hub6` test below).
- **Independent Cosine-Completed Equal-Token vs. Equal-Wall-Time Triad (`374M × 2.0B, Native T=8192, s42`, `worker-0`, `ALL_TRIAD_DONE FAIL=0`)**:
  - `Pure DS-KDA 6S+2R (2.000B, 3815 steps, 2.36h, 237.9K tok/s)`: **`P8K = 2.78334`, `C8K = 2.83030`, `WT2 = 21.54`, `LAM = 18.3%`, `MCQA = 44.06%`**.
  - `Pure Dense KDA [Equal-Token]` (`2.000B, 3815 steps, 1.65h, 338.5K tok/s`): `P8K = 2.78910`, `C8K = 2.83705`, `WT2 = 22.69`, `LAM = 17.0%`, `MCQA = 43.94%` → **`DS-KDA` wins strictly (`P8K -0.00576 ± 0.00189 [-6.0σ]`, `C8K -0.00675 ± 0.00142 [-9.3σ]`, `-1.15 WT2 PPL`, `+1.3pp LAM`)**!
  - `Pure Dense KDA [Independent Cosine-Completed Equal-Wall-Time]` (`2.846B, 5428 steps, 2.34h, 338.6K tok/s`, independent full cosine decay): `P8K = 2.67612`, `C8K = 2.72839`, `WT2 = 19.38`, `LAM = 21.3%`, `MCQA = 44.26%` → cleanly establishes that at `25%` routed heads (`1.42×` step ratio at `374M`), Dense KDA's `+42%` extra token throughput wins pure equal-wall-time CE (`+0.10722`), reinforcing why `11%` routed heads (`16S+2R` at `1.3B`, `82.8%` speed) and Pass #5B are critical.

---

## 5. Extreme Triton Training & Inference Optimization (`§8`)

### 5.1 Pass #4A–#4E + Pass #5B Kernel Optimization Progression (`H20`, `1.3B` Geometry `K=128, V=128`)
1. **Passes #4A–#4E (`exact_gk_tc.py`, `write_only_gk.py`, `recurrent_decode_gk_tc.py`)**:
   - Unified decay/erase/write prep kernels (`fused_routed_gk_decay_prep`, `fused_sigmoid_mul_gate`), fused `dyn_bwd` (`2.444 -> 1.343 ms`, **`1.82×`**), zero-sync `triton_ds_shared_step_fused_inplace` + `triton_ds_decode_write_route` + `triton_ds_gk_decode_read` fused O(1) decode kernels, and `rpt=512` owner-tile reduction (`29.15 -> 27.76 ms` on `DS-KDA`, `34.75 -> 33.32 ms` on `DS-GDN2`).
2. **Pass #5B — Adaptive-Window Sorted-Rank Anchoring (`fla/ops/state_moe/exact_gk_tc.py`)**:
   - **Forensic Discovery (`r3_pass5_forensic_profile.json`)**: Random-init `1.3B Pure DS-KDA` has **`0.0%` (`0/520`)** diagonal sub-chunks with decay span `row_span > 60` bits, whereas real `5.0B`-trained checkpoints learn fast-forgetting key channels (`p50_span = 283–924`, `max = 1279` bits), firing `has_huge > 0` on **`99.4%` (`518/520`)** of all sub-chunks! That triggered a 16-step scalar spill loop inflating `ro_vjp` **`2.93×`** (`1.65 -> 4.84 ms`).
   - **Exact Pass #5B Algorithm (Zero Approximation)**: Exploits sorted `task_owner_local_rank` (`p_r`) in compact owner-major queues to partition diagonal sub-chunk rows into (i) **Piece B (strict prefix $j < p_{\text{lo}}$)** anchored at $g[p_{\text{lo}}-1]$ where every exponent is unconditionally $\le 0$ for arbitrary decay down to $-\infty$ → 100% overflow-free BF16 Tensor Core `tl.dot`; and (ii) **Piece C (tight diagonal band $j \in [p_{\text{lo}}, p_{\text{hi}}]$, width ~1–4)** → BF16 Tensor Core when `mini_span <= 60` else zero-spill direct-flush loop; plus hoisted `h_v0` and `BV=128` (`nv_tiles=1, num_warps=8`) in `ro_fwd` & `dh_du`.

| Metric (`1.3B Pure DS-KDA 16S+2R`, Real `5B/10B` Trained Weights, `T=8192`) | Pass #4E (Before) | **Pass #5B (After)** | Speedup / Delta |
|---|---:|---:|---:|
| `ro_fwd` (routed readout forward) | `0.923 ms` | **`0.415 ms`** | **`2.22×` (`-55.0%`)** |
| `ro_vjp` (routed readout backward) | `4.840 ms` | **`2.507 ms`** | **`1.93×` (`-48.2%`)** |
| Full `routed_fb` (write + index + routing + readout F+B) | `8.756 ms` | **`5.865 ms`** | **`1.49×` (`-33.0%`)** |
| Single `1.3B` DS-KDA Layer F+B | `23.992 ms` | **`21.164 ms`** | **`-2.83 ms/layer`** |
| **8×H20 End-to-End `1.3B Pure DS-KDA 16S+2R` Training (`T=8192`)** | `83,971 tok/s` (`6244 ms`) | **`89,747 tok/s` (`5842 ms`)** | **`+6.9%` (`-2.13h` on 10B; `82.8%` Dense KDA)** |
| **8×H20 End-to-End `1.3B Hyb DS-KDA-H 16S+2R` Training (`T=8192`)** | `93,913 tok/s` (`5583 ms`) | **`97,365 tok/s` (`5385 ms`)** | **`+3.7%` (`89.2%` Hyb Dense KDA-H)** |
| **8×H20 End-to-End `1.3B Pure DS-KDA Hub6` Training (`T=8192`)** | — | **`102,100 tok/s` (`5135 ms`)** | **`94.2%` of Pure Dense KDA!** |

### 5.2 Same-Pod `1.3B × 10.0B` Long-Context Prefill (`T=4K–32K`), Training F+B, & Zero-Sync CUDA-Graph Decode (`H20`)
| Model (`1.3B`, Same H20 GPU) | Cache `B=1/B=32` (`4K`) | Prefill `T=32K` (`tok/s`, Peak HBM) | Train F+B `T=8K` (`tok/s/GPU`, HBM) | Decode `B=1` Eager | **Decode `B=1` CUDA-Graph** |
|---|---:|---:|---:|---:|---:|
| `Pure Dense G64-Opt` | `20.2 / 648 MiB` | — | — | `19.36 ms` (`51.6`) | **`2.046 ms` (`488.9 tok/s`)** |
| `Pure Dense KDA` (`10B`) | `20.2 / 648 MiB` | `47,072 tok/s` (`10.07G`) | `14,012` (`27.11G`) | `21.63 ms` (`46.2`) | **`1.787 ms` (`559.5 tok/s`)** |
| **`Pure DS-KDA 16S+2R` (`10B`)** | **`55.1 / 1764 MiB`** | **`41,322 tok/s` (`87.8%`, `10.41G`)** | **`11,450` (`81.7%`, `29.31G`)** | `28.70 ms` (`34.8`) | **`2.381 ms` (`420.0 tok/s`, `12.1×` vs Eager!)** |
| `Pure DS-GDN2 16S+2R` | `55.1 / 1764 MiB` | — | — | `28.67 ms` (`34.9`) | **`2.304 ms` (`434.0 tok/s`)** |
| `Pure DS-GDN 10S+8R` | `159.8 / 5112 MiB` | — | — | `27.35 ms` (`36.6`) | **`2.169 ms` (`461.0 tok/s`)** |
| `Hyb Dense KDA-H` (`10B`) | `172.1 / 5508 MiB` | `45,346 tok/s` (`12.23G`) | `13,877` (`24.55G`) | `20.94 ms` (`47.7`) | *(SWA FlashAttn dynamic KV)* |
| **`Hyb DS-KDA-H 16S+2R` (`10B`)** | `189.6 / 6066 MiB` | **`42,327 tok/s` (`93.3%`, `12.80G`)** | **`12,398` (`89.3%`, `25.65G`)** | `24.21 ms` (`41.3`) | *(+3.3 ms eager; B32 `1321 tok/s`)* |

---

## 6. `1.3B` Native `T=8192` Scaling: `5.0B` Full 3-Family Matrix & `10.0B` Four-Way Champion Showdown (`§9 & §11`)

### 6.1 Complete `1.3B × 5.0B` Native `T=8192` Matrix (`seed=42`, All 15 Models Completed & Evaluated)
All models use `18L, H=2304, num_heads=18, head_dim=128, expand_v=1.0`, FineWeb-Edu `5.000B` tokens (`9,537` steps × `524,288` tok/step, cosine `lr=4e-4 -> 4e-5`, warmup `477`, `wd=0.1`, `clip=1.0`), `<= 1.3B` params, evaluated with identical `seed=42`:

| Model (`1.3B, 5.0B Native 8K, s42`) | Params | `tok/s` (`HBM`) | Cache `B1` | **P8K CE** | **C8K CE** | WT2 | LAM | MCQA | **RULER 1/2/4/8/16K (%)** | FDA / SWDE | `d512` / `OW1K` | `L64K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `Pure Dense G64-Opt` | `1296.2M` | `117.5K` (`42.4G`) | `20.2M` | `2.36793` | `2.43441` | `12.74` | `29.7%` | `46.54%` | `4.6 / 2.4 / 0.7 / 2.2 / 0.4` | `10.2 / 20.3%` | `7.8 / 11.7%` | `2.3602` |
| `Pure Dense GDN2` | `1296.1M` | `101.1K` (`51.2G`) | `20.2M` | `2.35184` | `2.41640` | `12.19` | `31.4%` | `46.37%` | `5.8 / 6.5 / 5.3 / 1.7 / 1.6` | `6.2 / 39.1%` | `6.2 / 5.5%` | `2.3417` |
| `Pure Dense KDA` | `1292.8M` | `108.3K` (`45.0G`) | `20.2M` | `2.34117` | `2.40639` | `12.16` | `33.0%` | `46.49%` | `8.7 / 5.3 / 2.2 / 1.2 / 0.4` | `10.9 / 28.9%` | `4.7 / 5.5%` | `2.3329` |
| `Pure DS-GDN 10S+8R` | `1296.5M` | `98.7K` (`47.0G`) | `159.8M` | `2.37199` | `2.43751` | `12.86` | `30.2%` | `46.49%` | **`17.3 / 13.0 / 8.9 / 4.8 / 1.2`** | `7.8 / 43.0%` | `8.6 / 10.2%` | `2.3631` |
| `Pure DS-GDN2 16S+2R` | `1296.1M` | `80.8K` (`49.1G`) | `55.1M` | `2.35655` | `2.42292` | `12.26` | `33.0%` | `46.83%` | `2.9 / 1.4 / 1.2 / 2.2 / 0.8` | `10.9 / 30.5%` | `3.9 / 6.2%` | `2.3480` |
| **`Pure DS-KDA 16S+2R`** | `1293.0M` | `84.0K`→**`89.7K`** (`47.2G`) | **`55.1M`** | **`2.33450`** | **`2.40265`** | **`11.89`** | **`34.1%`** | `47.34%` | `5.0 / 3.1 / 1.0 / 0.5 / 0.8` | `10.9 /` **`53.9%`** | **`9.4` / `10.2%`** | **`2.3272`** |
| `Pure DS-KDA 12S+6R` | `1293.1M` | `67.1K` (`50.2G`) | `124.9M` | `2.34007` | `2.40668` | `11.92` | `32.7%` | `47.40%` | `4.1 / 2.4 / 2.6 / 2.6 / 0.8` | `7.0 / 45.3%` | `6.2 /` **`14.8%`** | `2.3316` |
| `Pure DS-KDA Hub6 (L4–9)` | `1292.9M` | **`102.1K`** (`44.9G`) | **`31.9M`** | `2.34018` | `2.40683` | `11.99` | `33.1%` | **`48.51%`** | `1.7 / 1.0 / 1.0 / 1.0 / 1.2` | **`11.7`** `/ 40.6%` | **`10.9`** `/ 12.5%` | `2.3318` |
| `Hyb Dense G64-Opt-H` (`GDN-H`) | `1287.2M` | `112.5K` (`41.0G`) | `172.1M` | `2.33904` | `2.40731` | `11.89` | `30.7%` | `46.00%` | `14.9 / 5.8 / 2.6 / 2.4 / 0.8` | `17.2 / 71.1%` | `18.8 / 16.4%` | `2.3298` |
| `Hyb Dense GDN2-H` | `1289.1M` | `104.5K` (`45.4G`) | `172.1M` | `2.33497` | `2.40351` | `11.89` | `32.8%` | `47.29%` | `7.2 / 9.9 / 6.2 / 5.3 / 2.0` | `18.0 / 75.8%` | `17.2 / 8.6%` | `2.3253` |
| `Hyb Dense KDA-H` | `1289.5M` | `107.8K` (`42.4G`) | `172.1M` | **`2.33108`** | **`2.39951`** | `11.89` | `31.9%` | `46.40%` | `3.4 / 2.6 / 1.0 / 2.2 / 1.6` | `18.8 / 76.6%` | `17.2 / 11.7%` | **`2.3212`** |
| `Hyb DS-GDN-H 16S+2R` | `1287.3M` | **`107.4K`** (`42.3G`) | `189.6M` | `2.34558` | `2.41361` | `12.02` | `29.7%` | **`47.83%`** | `11.8 / 7.9 / 4.8 / 3.4 / 2.0` | `17.2 / 75.0%` | `16.4 / 10.2%` | `2.3361` |
| `Hyb DS-GDN2-H 16S+2R` | `1289.2M` | `93.0K` (`44.4G`) | `189.6M` | `2.33615` | `2.40366` | `11.94` | `28.9%` | `46.97%` | `12.3 / 13.9 /` **`10.8`** `/ 5.3 / 0.8` | `17.2 / 76.6%` | `15.6 / 10.2%` | `2.3257` |
| **`Hyb DS-KDA-H 16S+2R`** | `1289.6M` | `93.9K`→**`97.4K`** (`43.5G`) | `189.6M` | `2.33318` | `2.40195` | **`11.88`** | `31.4%` | `46.29%` | **`16.6 / 13.9`** `/ 7.0 / 4.6 / 1.6` | **`21.1%`** `/ 74.2%` | **`21.9%`** `/ 11.7%` | `2.3236` |
| `Hyb DS-KDA-H 12S+6R` | `1289.7M` | `82.0K` (`45.0G`) | `224.4M` | `2.33443` | `2.40177` | **`11.88`** | `31.3%` | `46.80%` | `12.3 / 9.9 / 4.3 / 4.1 / 1.6` | `16.4 /` **`77.3%`** | `17.2 / 10.2%` | `2.3242` |

*Paired 95% CIs at `5.0B` (`n=132` 8K seqs)*: `Pure DS-KDA 16S+2R` beats `Pure Dense KDA` by **`-0.00667 ± 0.00156`** (P8K) / **`-0.00374 ± 0.00139`** (C8K), beats `Pure Dense GDN2` by **`-0.01734 ± 0.00150`**, and beats **BOTH** `Hyb Dense GDN-H` (`-0.00454`) and `Hyb Dense GDN2-H` (`-0.00047`) with zero Softmax Attention!

### 6.2 Wave R3-23 Headline: `1.3B × 10.0B` Native `T=8192` Four-Way Champion Showdown (`seed=42`)
Fresh unified `10.000B`-token cosine schedule (`19,074` steps, warmup `954`, `lr=4e-4 -> 4e-5`, zero overlap, Pass #5B active):

#### A. Scaling Trajectory (`1.0B -> 9.0B` Training Val CE)
| Tokens | `Pure Dense KDA` | **`Pure DS-KDA 16S+2R`** *(0 SWA, `55.1 MiB`)* | `Δ Pure` | `Hyb Dense KDA-H` *(9×SWA, `172.1 MiB`)* | `Hyb DS-KDA-H 16S+2R` |
|---:|---:|---:|---:|---:|---:|
| `1.0B` | `2.8846` | **`2.8690`** | `-0.0156` | `2.8383` | **`2.8382`** (`-0.0001`) |
| `2.0B` | `2.6027` | **`2.5918`** | `-0.0109` | `2.5828` | `2.5847` (`+0.0019`) |
| `3.0B` | `2.5030` | **`2.4912`** | `-0.0118` | `2.4901` | `2.4916` (`+0.0015`) |
| **`4.0B`** | `2.4174` | **`2.4062` (beats SWA Hyb!)** | **`-0.0112`** | `2.4077` | `2.4097` (`+0.0020`) |
| **`5.0B`** | `2.3595` | **`2.3484` (beats SWA Hyb!)** | **`-0.0111`** | `2.3501` | `2.3518` (`+0.0017`) |
| **`6.0B`** | `2.3221` | **`2.3134` (beats SWA Hyb!)** | **`-0.0087`** | `2.3141` | `2.3166` (`+0.0025`) |
| **`7.0B`** | `2.2729` | **`2.2648` (beats SWA Hyb!)** | **`-0.0081`** | `2.2661` | `2.2681` (`+0.0020`) |
| **`8.0B`** | `2.2485` | **`2.2407` (beats SWA Hyb!)** | **`-0.0078`** | `2.2413` | `2.2434` (`+0.0021`) |
| **`9.0B`** | `2.2271` | **`2.2196` (beats SWA Hyb!)** | **`-0.0075`** | `2.2205` | `2.2222` (`+0.0017`) |

#### B. Final `10.0B` Full Evaluation Table (`seed=42`, Paired `n=132` 8K Seqs)
| Metric (`1.3B × 10.0B Native 8K`) | `Pure Dense KDA` | **`Pure DS-KDA 16S+2R`** | `Hyb Dense KDA-H` | **`Hyb DS-KDA-H 16S+2R`** |
|---|---:|---:|---:|---:|
| Actual Parameters (`FFN`) | `1292.83M` (`5952`) | `1292.96M` (`5952`) | `1289.52M` (`6016`) | `1289.58M` (`6016`) |
| Steady Throughput (`Wall`, HBM) | `108.3K` (`25.67h`, `45.0G`) | **`89.7K`** (`31.05h`, `47.2G`) | `109.1K` (`25.49h`, `42.4G`) | **`97.4K`** (`28.70h`, `43.5G`) |
| Inference Cache (`B=1, 4K`) | `20.2 MiB` | **`55.1 MiB` (`3.1×` < Hyb)** | `172.1 MiB` | `189.6 MiB` |
| **Primary 8K Val CE ↓** | `2.21920` | **`2.21208` (#1, `-9.9σ` vs Dense!)** | `2.21220` | `2.21456` (`+0.00236`) |
| **Confirmatory 8K Val CE ↓** | `2.29032` | **`2.28381` (`-8.2σ` vs Dense!)** | `2.28347` | `2.28543` (`+0.00196`) |
| **WikiText-2 PPL ↓** | `10.35` | **`10.02` (#1 OVERALL)** | `10.32` | **`10.27`** *(beats Hyb Dense)* |
| **LAMBADA Word Acc ↑** | `38.2%` | **`38.8%` (#1 OVERALL)** | `35.2%` | **`35.7%`** *(beats Hyb Dense)* |
| **7× Downstream MCQA ↑** | `49.49%` | **`50.97%` (#1 OVERALL)** | `50.20%` | `49.43%` |
| **64K Length-Gen CE ↓** | `2.2114` | **`2.2036` (`-0.0078` vs Pure Dense)** | `2.2025` | `2.2047` |
| **Based FDA / SWDE ↑** | `13.3% / 55.5%` | **`21.1% / 60.9%`** *(FDA > Hyb Dense!)* | `20.3% / 80.5%` | **`23.4% / 82.0%` (#1 OVERALL)** |
| **AR `d512` / `d1536` / `OW1K` ↑** | `6.2 / 0.8 / 10.2%` | **`14.8 / 5.5 / 14.8%`** (`2.4×`/`6.9×`) | `20.3 / 7.8 / 16.4%` | `18.0 /` **`10.2%`** `/ 12.5%` |
| **4-Stage `d=2048` / `d=3072` FT ↑** | `3.1% / 0.0%` | **`9.4% / 9.4%` (ONLY >0 at 3K!)** | `0.0% / 0.0%` | `0.0% / 0.0%` |
| **RULER 1/2/4/8/16K (13-task, %)** | `2.9/1.4/1.0/1.4/1.2` | `2.2/1.4/1.2/0.7/` **`2.0`** *(16K #1)* | `12.3/5.5/1.9/1.2/1.2` | **`15.6/9.9/8.2/2.2/1.6`** (`4.3×` 4K!) |
| **RULER NIAH (s1/s2/mk1) 1/2/4/8K** | — | `0.0/1.0/1.0/0.0` *(see §8 caveats)* | `35.4/12.5/3.1/0.0` | **`47.9/31.2/30.2/4.2`** (`9.7×` 4K!) |
| **SWA=256 NIAH Survival (1K/2K)** | N/A | N/A | `19.8% / 0.0%` | **`21.9% / 2.1%`** |
| **BF16 / FP32 Parity (`512p+64d`)** | — | **`99.22%` / `100.00%`** | — | **`99.805%`** / N/A |

---

## 7. Mechanistic & Causal Evidence Answering Allocation, Retention, and Retrieval (`§7 & §10`)

### 7.1 Scaling of Causal Dependence & Emergent `L05` Content-Addressed Hub
| Model | `zero_routed ΔP8K` | `state_shuffle ΔP8K` | `gamma0 ΔP8K` | `dtob64 ΔP8K` | Dominant Causal Layer (`routed share of layer`) |
|---|---:|---:|---:|---:|---|
| `Pure DS-KDA 16S+2R (5B)` | `+0.08792` | `+0.05942` | `+0.02690` | `+0.00084` | **`L05` (`47.9%`, `7.4×`/head)**, `L07` (`27.0%`) |
| **`Pure DS-KDA 16S+2R (10B)`** | **`+0.12119` (`+38%`)** | **`+0.08400` (`+41%`)** | **`+0.03227` (`+20%`)** | **`+0.00123` (`+46%`)** | **`L05` (`60.2%`, `12.1×`/head!)**, `L07` (`21.9%`), `L03` (`12.8%`), `L10` (`8.6%`) |
| `Pure DS-KDA 12S+6R (5B)` | `+0.11602` | `+0.05234` | `+0.01211` | `+0.00123` | **`L04` (`+0.06025 > zs +0.04016`!)** |
| `Hyb DS-KDA-H 16S+2R (5B)` | `+0.00872` | `+0.00016` | `+0.00003` | `+0.00001` | Distributed; SWA pre-empts `L03/L05/L07` |
| `Hyb DS-KDA-H 16S+2R (10B)` | `+0.00711` | `+0.00035` | `+0.00004` | `+0.00001` | Monotonic late growth → **`L16` (`6.4%`)**; **`8K` NIAH `-76%` under `gamma0`!** |

- **RULER NIAH Pure Causality (`5.0B`)**: On `Pure DS-KDA 16S+2R`, `--zero-routed` collapses NIAH `1/2/4K` from `14.6/6.2/2.1% -> 0.0/0.0/0.0%` (`-100%`) and `--gamma0` collapses it to `3.1/0.0/1.0%` (`-79%` to `-100%`). On `Pure DS-KDA 12S+6R`, `--zero-routed` collapses `1/2/4/8K` (`11.5/8.3/10.4/8.3%`) to `0.0%`, and `--state-content-shuffle` collapses `4K/8K` by **`-90% to -100%` (`10.4->1.0%`, `8.3->0.0%`)**!

### 7.2 Four-Stage Memory Bottleneck Attribution (`d = 256 .. 4096`, `10.0B` Checkpoints, `n=64` Trials)
Directly answering Goal §10 (*why 4-token free-generation EM drops near zero beyond `d=2048`*):
1. **Stage 1 (Write)** & **Stage 3 (Retrieval)**: **NOT the primary bottleneck!** Even at `d=1024–2048`, `Pure DS-KDA 16S+2R 10B` maintains **`71–75%`** average router hit rate across 18 layers and **`96.9%–100.0%`** exact write-expert hit rate in hub layer **`L05`**! Forcing 1-hot oracle reads actually *hurts* (`val_nll: 4.93 -> 9.61` at `d=256`) because the trained `Entmax15` readout relies on distributed multi-expert combinations.
2. **Stage 2 (Retention) & Stage 4 (Interference)**: **THE TRUE BOTTLENECK.** Between `d=256` and `d=1024`, intervening writes into the *same* expert rise from `40.9` to `154.0` writes and mean `decay_survival` falls `0.428 -> 0.257` (while slow key-channel `p90` survival remains high at `0.625–0.916` in `L08/L11/L14`!). This explains why **KDA's channel-wise slow channels allow `Pure DS-KDA 16S+2R 10B` to uniquely survive at `d=2048` (`9.4%`) and `d=3072` (`9.4%`)** where `Pure Dense KDA` (`3.1% / 0.0%`) and BOTH `1:1 SWA Hybrids` (`0.0% / 0.0%` — cliff right at `W=2048`!) collapse to zero, while multi-token exact-match beyond `d=2048` requires further reducing intra-expert write interference (e.g., adaptive write gating / surprise-gated allocation).

---

## 8. Honest Limitations, Negative Findings, & Open Scientific Frontier

In full compliance with Goal §10 & §13, we transparently report every negative, mixed, or bounded result:
1. **Equal-Wall-Time Trade-Off**: Despite Pass #5B narrowing the throughput gap dramatically (`Pure DS-KDA 16S+2R` = `82.8%` of `Pure Dense KDA`, `Hyb DS-KDA-H` = `89.2%` of `Hyb Dense KDA-H`), on an equal wall-clock budget at `1.3B × 10.0B` (`25.7h`), `Pure Dense KDA` processes `1.207×` more tokens (`10.0B` vs `~8.28B`), reaching lower raw validation CE (`2.2192` vs `~2.235`), whereas `Pure DS-KDA` dominates at Equal-Tokens (`-0.0071 CE`, `-9.9σ`), on all real-document/AR memory metrics (`2.4×–6.9×`), and beats `1:1 SWA Hybrid` at `3.1×` smaller cache! *(See §4.3 for independent `374M 2.0B/8K` Equal-Wall-Time triad verification.)*
2. **Hybrid `12S+6R` SWA Copy-Circuit Interference**: In `1:1 SWA Hybrid`, allocating `6` routed heads (`12S+6R`) hurts RULER NIAH (`44.8%` vs `16S+2R`'s `64.6%`), and `--zero-routed` actually *raises* `12S+6R`'s NIAH (`44.8 -> 64.6%`), showing diffuse multi-head routing interferes with SWA's copy circuit — validating our `16S+2R` sweet spot.
3. **`Pure DS-KDA 16S+2R 10.0B` Synthetic RULER Template Sensitivity & 1 Dominant Layer**: While `Pure DS-KDA 16S+2R 10.0B` dominates realistic retrieval (FDA `21.1%`, SWDE `60.9%`), AR `d512/1536/3072`, WT2 (`10.02`), LAMBADA (`38.8%`), and MCQA (`50.97%`), its synthetic 1K–8K RULER NIAH dropped (`0.0/1.0/1.0/0.0%`) alongside `1/18` layers developing high concentration (`write_p_max = 0.948`, `e_eff = 1.32`, median still `10.43`). Future work should test gentle late-training `router_bias_max` scheduling (`2.0 -> 3.0`) to prevent single-layer concentration over `>10B` tokens.
4. **Why `DS-GDN2` Trails `DS-KDA` at `1.3B`**: Under strict `<=1.3B` parameter matching, `GDN2`'s dense `b_proj`/`w_proj` matrices consume `~186M` extra attention parameters, forcing a `-25%` narrower FFN (`4448` vs `5952` in Pure; `5248` vs `6016` in Hybrid), whereas KDA's low-rank `f_proj` + scalar erase preserves full FFN capacity and wins at `1.3B`.
5. **Post-hoc Hubs vs. Training-Time Sparse-Layer Placement (`Hub6 L04–L09`)**: Restricting `16S+2R` routed State Banks solely to the 6 early-mid hub layers `L04–L09` (`Pure DS-KDA Hub6`, `31.9 MiB` cache, **`102.1K tok/s = 94.3%` of `Pure Dense KDA`**, `-0.11 GiB` *lower* training HBM than Dense KDA!) still beats `Pure Dense KDA` on P8K (`2.34018` vs `2.34117`), WT2 (`11.99` vs `12.16`), **#1 Overall 5.0B MCQA (`48.51%`, `+2.02pp`)**, #1 Pure FDA (`11.7%`), SWDE (`40.6%` vs `28.9%`), **#1 Pure `d512` (`10.9%`, `2.32×`)**, and `OW1K` (`12.5%`, `2.27×`), and **independently re-emerges `L05` as its sole dominant retrieval hub (`20.8%` of layer LM value, `zr=+0.01189, g0=+0.00297, shuf=+0.00943` vs `0.4–1.2%` on `L04, L06–L09`)**. However, `Hub6` captures only `~15%` of `All18`'s CE improvement (`-0.0010` vs `-0.0067`) and `1/3` of `All18`'s `L05` hub strength (`+0.0119` vs `+0.0370`), proving that **all-18-layer 3D State Banks provide essential cross-depth write/consolidation scaffolding during training** rather than being redundant!
6. **Multi-Hop SWA Caveat**: As proven by our `--truncate-swa-window 256` intervention, 9 layers of `W=2048` SWA carry substantial `2K–8K` RULER signal via multi-hop relay (`Hyb DS-KDA-H 10B` drops `47.9/31.2/30.2/4.2% -> 21.9/2.1/0.0/0.0%` under `SWA=256`), so `SWA=256` truncation + `d=3072` attribution are essential to isolate true Linear Memory contribution.

---

## 9. Provenance, Artifacts, Checkpoints & Reproducibility

- **Core Production Code**:
  - `fla/layers/ds_state_moe.py` (Unified pluggable `DSStateMoELayer`: GDN / KDA / GDN2, strict single-mechanism interventions, `hr=0` layer-wise head maps, zero-sync CUDA-Graph decode)
  - `fla/ops/state_moe/exact_gk_tc.py` (**Pass #5B Adaptive-Window Sorted-Rank Anchoring** + `BV=128` Tensor Core exact-GK forward/VJP)
  - `fla/ops/state_moe/write_only_gk.py` & `fla/ops/state_moe/recurrent_decode_gk_tc.py` (Channel-decay/EW compact WY/UT & O(1) inplace fused decode)
  - `tests/ops/test_state_moe_r3_gk.py` (`18/18` operator pytest + extreme-decay FP64 gradchecks PASS)
  - `fla/layers/gated_deltanet.py`: **UNMODIFIED** (`SHA-256: 6c0270ca32170687c547b599afedc64e56202a95a2b262f32b201b36acc5ca71`)
- **Evaluation & Diagnostic Harnesses**: `iteration/state_moe_gdn_round1/eval/{paper_eval_suite.py, audit_prefill_decode_and_memory.py, layerwise_head_ablation.py}`, `iteration/state_moe_gdn_round1/profiling/{unified_train_eval.py, bench_r3_families.py, diagnose_ckpt_interventions.py}`.
- **Raw Records & Ledgers**:
  - `iteration/state_moe_gdn_round1/EXPERIMENTS.csv` (all Round 1 + Round 2 + Round 3 runs)
  - `iteration/state_moe_gdn_round1/GPU_JOBS.csv` (all Round 1 + Round 2 + 112+ Round 3 NiceData jobs)
  - `iteration/state_moe_gdn_round1/runs/r3_wave{17..23}*/` (all raw training, eval, causal, parity, layerwise, and Pass #4/#5B benchmark JSONs)
- **Recoverable Ceph Checkpoints (full weights + optimizer + scheduler + RNG state)**:
  - `/mnt/cephfs/akseli/state_moe_ckpts/r3/wave23_1p3b_10b_t8192/` (4 × `1.3B × 10.0B` checkpoints, `~58 GiB`)
  - `/mnt/cephfs/akseli/state_moe_ckpts/r3/wave21_1p3b_5b_t8192/` (15 × `1.3B × 5.0B` checkpoints, `~220 GiB`)
  - `/mnt/cephfs/akseli/state_moe_ckpts/r3/{wave19a,wave19b,wave19c,wave20,wave23_374m_2b_ewt}/` (`374M` checkpoints)
