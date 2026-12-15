# State MoE — Scientific Context, Mathematical Formulations & Mechanism Understanding

> Independently reconstructed and cross-verified from `/Users/lrj/Downloads/State-MoE开题报告.pdf`, the 9 original guidance docs, `/Users/lrj/Downloads/Moe State.md`, `/Users/lrj/Downloads/45447_PHBA_Prefix_State_Hybrid.pdf`, `fla/layers/state_moe_unified.py`, `fla/ops/state_moe/*.py`, and raw Wave 1–9E experimental JSONs.

---

## 1. Core Scientific Problem: Why 2D Linear Attention States Fail & Why 3D State MoE?

Standard Gated DeltaNet (GDN) compresses an entire history into a single 2D associative memory matrix per head $S_t \in \mathbb{R}^{D_k \times D_v}$ updated via:
$$P_t = \alpha_t S_{t-1}, \qquad u_t = \beta_t (v_t - P_t^\top k_t), \qquad S_t = P_t + k_t u_t^\top, \qquad o_t = S_t^\top q_t$$
where $u_t$ performs one step of online gradient descent on $\frac{1}{2}\|v_t - P_t^\top k_t\|_2^2$ with step size $\beta_t$.

**Two structural bottlenecks of a shared 2D state**:
1. **Cross-key interference**: Ignoring decay, writing $\Delta S_j = k_j u_j^\top$ perturbs any prior query $q_i$ by $\Delta o_i = (\Delta S_j)^\top q_i = u_j (k_j^\top q_i)$. Whenever $k_j \not\perp q_i$ (unavoidable once active facts exceed $D_k$), new writes corrupt unrelated stored facts.
2. **Global clock forgetting**: Every token applies scalar decay $\alpha_t$ to the *entire* matrix, even for tokens semantically unrelated to stored entities. Expanding $D_k, D_v$ raises per-step compute and HBM traffic quadratically.

**State MoE's Core Hypothesis (`State-MoE开题报告.pdf` §2–3)**:
Expand each head's recurrent state into a **3D Expert State Bank** $\mathcal{S}_t \in \mathbb{R}^{E \times D_k \times D_v}$ ($E$ independent 2D Delta memory pages $S_t^{(e)} \in \mathbb{R}^{D_k \times D_v}$, default $E=16, D_k=64, D_v=128 \implies 8\times$ total state capacity vs $D_k=D_v=128$ GDN while keeping per-token active write elements at $0.5\times$ and $K_r=2$ read elements at $1\times$, or $2\times$ at $K_r=4$) and **explicitly decouple the three memory sub-problems**:

| Sub-Problem | Scientific Question | State MoE Mechanism | Key Architectural Consequence |
| :--- | :--- | :--- | :--- |
| **1. Allocation** | *Where should a new KV fact be written?* | Input-dependent **Hard Top-1** write routing via shared address bank $C = [c_1,\dots,c_E] \in \mathbb{R}^{D_k \times E}$: $a^{\text{write}}_{t,e} = k_t^\top c_e$, $e_t = \arg\max_e (a^{\text{write}}_{t,e} + b_e)$, unbiased confidence gate $\hat{\beta}_t = \beta_t \cdot g(a^{\text{write}}_{t,e_t})$. | Write partition depends **only on current $k_t$ and static $C$**, NEVER on history state $\implies$ compact per-expert write streams $\mathcal{I}_e$ are known before state transitions, preserving **exact chunkwise WY/UT parallelism**. |
| **2. Retention** | *Should unrelated memory pages decay?* | **Selective Delta Update & Unwritten-Page Freeze**: only page $e_t$ decays ($\alpha_t$) and updates; all $e \neq e_t$ stay frozen ($S_t^{(e)} = S_{t-1}^{(e)}$). | Each page runs on its own **local event clock**. With uniform load, effective retention half-life scales $\sim E\times$ in token time (e.g., $0.99^{10} \approx 0.904$ vs $0.99^{100} \approx 0.366$) without extra parameters! |
| **3. Retrieval** | *Where does the needed fact live right now (after erasures/overwrites)?* | **Decoupled Content-Aware Read Routing**: Query $q_t$ scores all $E$ pages using static address prior $q_t^\top c_e$ PLUS a low-rank **Exact Projected Current-State Index** $Z_t^{(e)} = S_t^{(e)} R \in \mathbb{R}^{D_k \times r}$ ($r=4$, $3.125\%$ of full state): $a^{\text{read}}_{t,e} = q_t^\top c_e + \gamma \cdot \text{Norm}(m^\top (Z_t^{(e)})^\top q_t)$, then Top-$K_r$ sparse full-matrix readout $o_t = \sum_{e \in \mathcal{R}_t} \pi_{t,e} (S_t^{(e)})^\top q_t$. | Query need NOT match the current token's write page (`Allocation ≠ Retrieval`), AND routing observes **actual post-erasure current state content** (unlike static RAM-Net/MoM), obeying strict **write-before-read causality** (token $t$ sees its own write, never $i>t$). |

### Crucial Distinction vs Parameter FFN-MoE
FFN-MoE scales **static model weights** learned across the training corpus. State MoE shares all $Q, K, V, \alpha, \beta, O$ projections across all $E$ pages (almost zero parameter overhead: `+0.03%`–`+0.3%`) and scales **dynamic per-sequence working memory** allocated on-the-fly during inference.

---

## 2. Exact Mathematical Comparison of All Six Candidate Architectures (`G`, `M1`, `M2`, `S`, `B`, `D`)

All 6 candidates share the identical aligned 374M 24-layer backbone (`hidden=1024, H=8, D_k=64, D_v=128`, `use_short_conv=True, conv_size=4`, `FusedRMSNormGated(eps=1e-5)`, `L2Norm` on $Q,K$, GDN SwiGLU MLP `2816`, TinyLlama 32K vocab):

| Candidate | State Geometry | Write Rule | Read Rule | Shared vs Independent | Compute / Memory Profile | Scientific Role & Fate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`G` (`G64` / `G64_opt`)** | $E=1, D_k=64, D_v=128$ (16,384 elems/head? Note: $64\times 128 = 8,192$ elems/head in 8H aligned control) | Dense all tokens | Dense all tokens | Standard GDN (`G64` official untouched; `G64_opt` adds fused `abg` + `FusedRMSNormGated`) | $O(L D_k D_v)$, $412.0\text{ ms}$ (`G64`) / $389.2\text{ ms}$ (`G64_opt`) at 8×H20 4K | **Primary baselines** — NEVER conflate `G64` and `G64_opt`! |
| **`M1` (Shared-MoM Top-1)** | $E=16, D_k=64, D_v=128$ | Hard Top-1 via $k_t^\top c_e$, frozen unwritten | **Coupled** same Top-1 page ($e_t$ only) | Shared $Q,K,V,\alpha,\beta$; no separate read address; no shared dense slot | Fastest sparse op (`m1` compact chunks), `~94%` G64 | **Retired** (`3.627` vs `3.394` at 250M, `+0.233` nats): forcing Read=Write destroys cross-topic retrieval! |
| **`M2` (Shared-MoM Top-2)** | $E=16, D_k=64, D_v=128$ | Soft/Top-2 write (`K_w=2`) | **Coupled** same Top-2 pages | Shared $Q,K,V,\alpha,\beta$; writes & reads same 2 pages | `2×` write events (`460.7ms` at 250M) | **Retired** (`3.489` vs `3.395` at 250M, `+0.094` nats): proves adding capacity without write-read decoupling still loses badly. |
| **`S` (Static Decoupled)** | $E=16, D_k=64, D_v=128$ | Hard Top-1 via $k_t^\top c_e$, frozen unwritten | **Independent Static Top-$K_r$** via $q_t^\top c_e$ ($\gamma=0$) | Shared $Q,K,V,\alpha,\beta, C$; independent write vs read routing | No index overhead (`422ms` every2) | **Control baseline for D** (`S_every2` `3.1256` vs `D_every2` `3.0997` at 500M, `-0.0259` nats): isolates exact causal gain of content-aware dynamic routing! |
| **`B` (Boundary Index)** | $E=16, D_k=64, D_v=128$ | Hard Top-1 via $k_t^\top c_e$, frozen unwritten | Dynamic Top-$K_r$ using **chunk-boundary index** $Z^{(e)}_{b(t)}$ ($b(t)=C\lfloor (t-1)/C \rfloor$), exact current full state $S_t^{(e)}$ for readout | Shares $Z = SR$ affine recurrence; stale within chunk (up to $C=64$ tokens lag in routing score only) | `434.4ms` every2 (`B_sg_every2` 1B) | **Efficiency/freshness control** (`2.8600` vs `D_every2` `2.8567` at 1B; `D->B` ablation degrades `+0.0013/+0.0026/+0.0042` at `M=32/64/128`): proves intra-chunk freshness matters AND Dual-Chunk `D` closed nearly the entire speed gap! |
| **`D` (Exact Projected State Routing)** | $E=16, D_k=64, D_v=128$ | Hard Top-1 via $k_t^\top c_e$, frozen unwritten, calibrated write gate, deadzone bias | **Exact Causal Dynamic Top-$K_r$** using current $Z_t^{(e)} = S_t^{(e)}[:, :r]$ (or per-head $R_h \in \mathbb{R}^{D_v\times r}$) via Dual-Chunk exact identity + sparse exact readout | Shared $Q,K,V,\alpha,\beta$; per-head or shared $C$, per-head $m_h \in \mathbb{R}^r$, scalar/per-head $\gamma_h$ | `Late7-K4`: `414.0ms` (`99.52%` G64); `Late5-K4`: `407.1ms` (`101.23%` G64) | **Production Champion** (`Late7-K4` & `Late5-K4` two-point Pareto frontier). |

---

## 3. Core Mathematical Identities & Design Breakthroughs (Independently Cross-Verified)

### 3.1 Exact Dual-Chunk Projected Routing Identity (`fla/ops/state_moe/exact_tc.py`)
Because the state update is **affine** in $S$ on the value side, $Z_t^{(e)} = S_t^{(e)} R$ satisfies the *exact* same Delta transition with projected values $v_t^R = R^\top v_t$, and in fact the decoupled rank-1 update output from FLA's chunked state transition $u_i = \text{event\_v\_new}[\text{inv}(i)]$ already satisfies $Z_t^{(e)} = S_t^{(e)}[:, :r]$ when $R$ selects the first $r$ channels (or $u_i R_h$ for learnable per-head $R_h$).

For any routing tile $t \in [t_0, t_0 + C_T)$ ($C_T=64$):
$$s_{\text{dyn}}[t, h, e] = \underbrace{\exp(G_{\text{tile}}[t, h, e]) \cdot q_t^\top Z_{\text{pre}}^{(e)} m_t}_{\text{Pre-tile compressed state (Tensor Core GEMM)}} + \underbrace{\sum_{\substack{t_0 \le i \le t \\ w_i = e}} \exp\big(G_{\text{tile}}[t, h, e] - G_{\text{tile}}[i, h, e]\big)\,(q_t^\top k_i)\,(m_t^\top u_i^R)}_{\text{Exact intra-tile causal write-event correction}}$$
where $G_{\text{tile}}[t,h,e] = \sum_{t_0 \le j \le t, w_j=e} g_{j,h}$ is the per-expert cumulative log-decay within the tile.
- **Chunk-size invariance**: Mathematically identical for any `routing_chunk_size` (verified `32` vs `64` in `test_state_moe_audit_v2.py`).
- **Log-base unit consistency** (verified in code): `write_only_bwd.py` scales `g_cumsum` by `RCP_LN2` because FLA's `chunk_gated_delta_rule` uses `exp2`, while `sparse_readout_tc.py` scales `dg_event` by `LN2` so $\text{LN2} \times \text{RCP\_LN2} = 1.0$.
- **Gradient path**: Discrete `write_idx` and `read_idx` are piecewise-constant; gradients flow continuously through:
  1. `write_gate` $\to$ `write_logits` $\to$ $k_t, C$ (for write allocation),
  2. `read_weight` ($\text{softmax}$ over Top-$K_r$) $\to$ `static_scores` ($q_t, C$) AND `dyn_scores` ($\gamma, m, R, q_t, Z_{\text{pre}}, k_i, u_i, g_i$),
  3. Sparse readout $\to$ $q_t$, chunk boundary states $h$, write updates $u_i$, $k_i$, $g_i$ $\to$ merged into ONE write-only WY/UT backward (`write_only_bwd.py`).

### 3.2 Why Deadzone Bias, Calibrated Write Gate, RMS Dynamic Norm, and `nomask` Were Essential
1. **Expert Collapse Prevention (Deadzone Bias + Selection-Only Separation)**: Naive routing suffered severe collapse (`12/24` layers $E_{\text{eff}} < 2$ on Dec 5). Aux-loss-free **FP32 deadzone bias** (`router_bias_mode="deadzone"`, step `0.02`, momentum `0.9`, clamp `±2.0`) nudges under/over-loaded experts outside a tolerance band ONLY inside argmax selection, keeping `write_gate` **unbiased** (`sigmoid` or `softmax_calibrated`: $\text{scale} \cdot \frac{E p_{\text{sel}}}{1 + E p_{\text{sel}}} \cdot 2$ centered near `1.0` at uniform load $p_{\text{sel}}=1/E$). Result: `0/24` collapsed layers across all Wave 2–9E runs (`E_eff ≈ 11.5–13.6 / 16`).
2. **Scale-Invariant RMS Dynamic Normalization**: Raw $m^\top Z^\top q$ grows unboundedly with training/sequence length; `dyn_norm_mode="rms"` normalizes across experts per token (`x / sqrt(mean(x^2) + eps)`) and `gamma` scales it cleanly with `router_logit_scale=4.0`, stabilizing dynamic-to-static std ratio around `0.15–0.35`.
3. **Why `mask_unwritten_reads=False` (`nomask`) Won**: Masking unwritten experts early in a sequence (`sentinel_frac ~ 0.1–5%`) sounds intuitive, but Wave 8 forensic gradient audits proved it creates a **180% gradient magnitude shift** at early positions and degrades 500M CE by `+0.007 nats` (since reading an empty zero page naturally acts as a clean learned "no-op / null retrieval" baseline!).

### 3.3 Why Partial / Late-Layer Placement (`D_every2` → `Late7-K4` / `Late5-K4`) Beat All-24-Layer State MoE
- **All-24L State MoE** (250M Aligned-6: `D = 3.446` vs `G64 = 3.394`, `+0.052` nats worse): Early layers (`L0–L7`) perform dense local n-gram / syntactic mixing where partitioning tokens across 16 sparse pages starves local context (`pos_1_512` hurt badly).
- **Interleaved `D_every2`** (12 odd layers `L1,3,...,23`, 250M: `3.383` vs `3.395`, `-0.012` nats): Dense even GDN layers handle local syntax while odd Exact-D layers handle long-range episodic binding!
- **Late Heterogeneous `Late7-K4` (`L=[9,11,13,15,17,19,21]`) & `Late5-K4` (`L=[13,15,17,19,21]`)**:
  - Dropping Exact-D from early layers (`L1,3,5,7`) and the final output-formatting layer (`L23`) while raising read coverage from `K_r=2` (`12.5%`) to `K_r=4` (`25%` of pages) simultaneously **improved quality** (`Late7-K4` beat `D_every2` on BOTH Primary `-0.00194` and Confirmatory `-0.00321` at 1B!) AND **boosted speed to `99.5%–101.3%` of Official `G64`** while **reducing HBM by `2.4–3.4 GiB`**!
  - **2B Checkpoint Layer Mechanism Audit (`d_v2_late7_k4_nomask_2b.pt`, `Moe State.md` L118,886)**:
    - Early GDN layers (`L00, L01, L03, L04, L07`) learn short local half-lives (`HL_tk = 1.6–3.3 tokens`), whereas `L02` (`47.6`) and `L05` (`12.9`, max `28,738`) act as long-range dense global mixers.
    - Mid-late Exact-D layers **`L15` (`gamma=[3.49..4.05]`, `router_bias=[0.00, 0.00]`) and `L17` (`gamma=[1.81..4.10]`, `router_bias=[0.00, 0.01]`)** emerge as **self-balancing dynamic retrieval hubs** carrying ~90% of global `gamma=0` sensitivity (`L15 +0.00346`, `L17 +0.00557`) and flipping 14–27% of static Top-4 choices!
    - Deep Exact-D layer **`L19`** learns ultra-long retention (`HL_ev = 22.7` write events, max `232.1` ≈ `3,700` tokens) with mostly static routing (`99.0%` static-dynamic agreement).

---

## 4. Positioning Against Related Works

| Method | Relationship & Key Difference vs State MoE |
| :--- | :--- |
| **GDN (`arXiv:2412.06464`)** | Our exact base Delta update rule & official control (`G64`). Single 2D matrix per head; global decay; cross-key interference. |
| **GDN2 (`arXiv:2605.22791`) & KDA (`arXiv:2510.26692`)** | Orthogonal update-rule upgrades (decoupled erase/write; channel-wise decay) on a *single* 2D state. Included as Round 2 baselines (`fla/layers/gdn2.py`, `kda.py`) and potential future drop-in update rules inside State MoE pages. |
| **MoM (`arXiv:2502.13685`)** | Multi-memory + shared dense memory, but **write set = read set** (coupled routing). Solves capacity/allocation but NOT decoupled content-aware retrieval. Full official `MomAttention` is now wrapped for Round 2 baselines (`MomAttentionWrapper`). |
| **SSE (`arXiv:2507.16577`)** | Sparse state expansion with Top-K row-sparse updates + dense branch. Our 6 dual-stream `SSE-D`/`CLS-SSE-D` ablations proved that attaching a parallel *dense* GDN stream inside the *same* routed layer lets the dense shortcut absorb gradients and starve dynamic routing (`gamma0` collapsed to `+0.00003`!). **Layer-wise** interleaving (GDN layers + pure Exact-D layers) avoids shortcut starvation completely! |
| **RAM-Net (`arXiv:2602.11958`)** | Independent key-write / query-read sparse slot addressing, but read address is **static** (input-only, like our `S` control) rather than conditioned on actual post-erasure state contents. |
| **Sparse Delta Memory (SDM)** | Concurrent sparse delta memory work; **explicitly out of scope for custom hybrid alignment in Round 2** (Round 2 evaluates Pure Linear + standard 1:1 SWA Hybrid only). |
| **PHBA (`arXiv:2610.08527`)** | Prefix-State Hybrid Block Attention (also by user): combines exact token blocks + compressed prefix states via online-softmax. Directly inspired State MoE's **PHBA-style compact owner queue** (`_fused_owner_queue_kernel` in `sparse_readout_tc.py`) eliminating empty tiles in sparse readout! |

---

## 5. Honest Assessment of Our Paper Story: What Is Proven vs What Needs Round 2 Evidence

**Strongly Proven**:
- Hardware-efficient exact decoupled content-aware 3D State MoE **matches/exceeds Official GDN training speed (`99.5%–101.3%`) and saves `2.4–3.4 GiB` HBM** at 4K and 16K with zero syncs and zero register spills.
- Dynamic current-state routing (`Exact-D`) is **causally active, monotonic with scale, and non-placebo**: `gamma=0` (`+0.0030` @ 500M → `+0.0067` @ 1B → `+0.01065` @ 2B, `262/264` seqs), `content_shuffle` (`+0.02103`, `64/64` seqs), `D→B` monotonic degradation (`+0.0013/+0.0026/+0.0042`).
- Unmistakable advantages on **real long-context (`LC16K`: `-0.00473 nats`, `pos_8193+ -0.00619 nats`, 5/5 streaming wins)** and **interference/overwrite/recall (`2B AR L1024_F16: 37.5% vs 20.8%`, `OW 3/3` & `LC16K OW 4/4`)**.

**Gaps & Weaknesses Requiring Round 2 Evidence**:
- **4K LM CE gap is small & seed-sensitive at 500M**: 3-seed pooled 500M `Late7-K4 vs G64` is `-0.00093` Pri (crosses 0) and `+0.00229` Conf (`s2026` lost); 1B/2B Confirmatory 4K CE is statistically tied (`-0.00035` @ 1B, `+0.00127` @ 2B); at equal wall-time vs `G64_opt` (6.3% faster), `G64_opt` won 500M 4K LM CE.
- **Zero-shot synthetic AR collapses at `L≥4096`** (`10–16%`, `n=24` trials) on 374M/1B–2B Pure Linear models; need standard **1:1 SWA Hybrid (`W=2048`)**, scaling up to `1.3B` / `T=8192`, stronger baselines (`GDN2`, `KDA`, `MoM`, `SWA+GDN`), and real downstream/RULER/LongBench evaluations.
- **O(1) decode speed**: Pre-Wave 10A PyTorch decode on `Late7-K4` trailed `G64_opt` by 26% (`38.4ms` vs `28.2ms` at `B=1`); Wave 10A's Triton O(1) decode kernels (`recurrent_decode_tc.py`) are written and close to parity but still unverified due to Wave 10A Adaptive-K discontinuity bug.


---

## Round 2 Update (2026-12-11) — Quad-Innovation `DS-StateMoE-v2` Scientific Breakthrough

Round 2 resolved the core Round 1 bottleneck (why uniform all-layer State MoE previously trailed GDN by `+0.060 CE` and why `E=16, K=6` Softmax over-smoothed) via four synergistic mechanisms unified in **`DS-StateMoE-v2`**:

1. **Allocation — Dual-System Head Partitioning (`H_shared + H_routed`)**: Separates dense 2D local working-memory heads from sparse 3D episodic routed heads inside the same QKV/conv/output projection (`-0.06014 CE` on Uniform All-24L, zero extra blocks/params).
2. **Retention — Per-Head Decoupled Erase/Write (`head-EW`) + Householder Negative Eigenvalues (`neg_eig_top1`)**: Independent per-head erase/write (`+0.025%` params, zero FFN shrinkage; `-0.01166 CE`, `5×` Overwrite) + Householder negative eigenvalues (`0` params/HBM; doubles effective sparse write strength `β_eff: ~0.33→0.46–0.62`, eliminating `E=16` write starvation; `-0.00385 CE` Pure / `-0.00362 CE` Hybrid).
3. **Retrieval — Expanded `E=16` Bank + $C^1$-Smooth Quadratic `1.5-Entmax(τ=0.75)` Top-6 Readout**: Factorized `374M 500M s42` proof showed `E=8 K=4 Softmax` (`3.08804`) → `E=16 K=6 Softmax` (`3.08888`, zero gain!) → `E=16 K<=6 Entmax15(τ=6.5, tgt=3.0)` (`3.10099`, over-pruned `ak=3.38`, only `+0.5%` speed) → **`E=16 K=6 1.5-Entmax(τ=0.75)` (`3.07217`, `-0.01671 CE` `[-0.01870, -0.01480]`, `86.7%` wins, WT2 `28.91`, RULER `7.81%`)**. Quadratic weighting eliminates Softmax-K6 over-smoothing and amplifies genuine expert specialization (`--shuffle-expert` causal sensitivity jumps `8×` from `+0.0022` to `+0.0180 CE` at 1.3B!).
4. **Scale-Amplified Dominance (`1.3B`) in BOTH Pure Linear & Standard 1:1 SWA Hybrid**:
   - Pure Linear `1.3B`: `DS-Every2-v2` (`2.67782 CE`, equal-wall-time #1, `5.9×`/`9.3×` RULER) Pareto-dominates BOTH Official `GDN` (`2.69362`) AND NVlabs `GDN2` (`2.68048`, `-11.04 GiB` HBM, `+4.8%` faster); 100% Uniform `DS-All18-v2` (`2.67974 CE`) takes #1 WT2 (`18.41`), #1 RULER (`6.99%` = `6.9×`/`10.9×`), #1 MQAR/`d512`/Overwrite, and suffers `+0.05287 CE` / `-100%` memory collapse under `--d-to-b 64`.
   - Standard 1:1 SWA Hybrid `1.3B` (`W=2048`): 100% Uniform `DS-All9-H-v2` (`2.63856 CE`, `-0.00509` vs `GDN-H`, #1 WT2 `17.10`, #1 MCQA `45.40%`, `1.95×` Beyond-SWA RULER, `+0.01372 CE` `--d-to-b 64`) and `DS-Late4-H-v2` (`2.64046 CE`, **`8.16%` Beyond-SWA RULER = `2.47×` BOTH `GDN-H` & `GDN2-H`**) prove independent global memory value beyond SWA.
   - See full synthesis: `iteration/state_moe_gdn_round1/ROUND2_SYNTHESIS_REPORT.md`.

---

## Round 3 Milestone Summary (2026-12-15)
Round 3 established `DS-StateMoE` as a universal dual-system memory mechanism across GDN, KDA, and GDN2, culminating in `1.3B × 10.0B` native `T=8192` validation where zero-softmax **`Pure DS-KDA 16S+2R`** (`55.1 MiB` cache) achieves `#1` overall LM/WT2/LAMBADA/MCQA and uniquely retains retrieval at `d=3072` (`9.4%` vs `0.0%`), while **`Hyb DS-KDA-H 16S+2R`** delivers `4.32×` 4K RULER (`9.7×` 4K NIAH) and `#1` FDA/SWDE/`d1536`. Full details in `iteration/state_moe_gdn_round1/ROUND3_SYNTHESIS_REPORT.md`.
