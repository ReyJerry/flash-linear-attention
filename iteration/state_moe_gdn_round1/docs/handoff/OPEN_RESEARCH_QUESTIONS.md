# State MoE — Open Scientific Questions & Round 2 Research Priorities (`OPEN_RESEARCH_QUESTIONS.md`)

> Independent research synthesis based on deep audit of `State-MoE开题报告.pdf`, `Moe State.md`, production source code, and raw Wave 1–9E JSONs. **Do NOT execute until the user sends the formal Round 2 Goal.**

---

## 1. Unresolved Core Scientific Questions

### Q1. Why Does Dynamic Content Routing Concentrate in Only 1–2 Mid-Late "Hub" Layers (`L13/L15/L17`)?
- **Empirical Fact**: Across every single seed and variant audited (`exp_audit_part6.txt`), ~85–95% of global `gamma=0` degradation comes from **1–2 mid-late layers**: `L15+L17` in `Late7-K4 (s3407)`, `L13` alone in `Late5-K4 (s3407)`, `L15` alone in `Late7-K4 (s1234)`, `L17` alone in `Late7-K4 (s2026)`. Meanwhile `L9, L11, L19, L21` show `>99%` static-dynamic Top-4 agreement (`static_rerank_recall`) and near-zero `gamma=0` impact (`<0.0002`), even though `L19` learns ultra-long retention (`HL_ev = 22.7`, ~3,700 tokens)!
- **Competing Hypotheses**:
  1. *Intrinsic functional division*: A 24-layer LM genuinely only needs 2–4 dynamic episodic retrieval hubs in mid-late layers (`L11–L17`), while deeper layers (`L19–L21`) work best as long-retention **static-routed** memory banks (`S`, cheaper than `D`!) and early layers (`L0–L8`) as dense local mixers.
  2. *Optimization winner-take-all*: Identical initialization + single LR on `gamma` lets 1–2 layers break symmetry first, absorbing gradient signal before other Exact-D layers specialize.
- **High-Value Round 2 Test**: (a) Compare a **mixed `G → D_hub(3–4 layers) → S_long(2–3 layers)`** architecture (potentially *faster than `G64_opt`* while keeping full dynamic retrieval!), vs (b) per-layer `gamma` warmup/LR schedule to test whether unlocking 4–6 dynamic hubs improves multi-hop recall & long-context CE!

### Q2. Why Did 500M `Late7-K4` Show Higher Seed Variance (`s3407` win, `s1234` tie, `s2026` loss)?
- **Empirical Fact**: On `s2026`, `Late7-K4` had `5×` weaker dynamic routing emergence at 500M (`gamma0 = +0.00199` vs `+0.01241` on `s1234`) and trailed `G64` by `+0.00352` Pri / `+0.00759` Conf.
- **Hypothesis**: Hard Top-1 write assignment (`argmax`) with random initial address matrix $C$ experiences early symmetry-breaking stochasticity during the first ~50M tokens; if dynamic index alignment ($m, Z, \gamma$) lags behind backbone convergence, the network learns to rely on dense GDN layers instead of routed pages.
- **High-Value Round 2 Test**: Diagnostic inspection of step-0..500 `E_eff`, `gamma`, and `write_gate` trajectory across seeds; test clean, geometry-preserving router initialization or gentle warmup on `gamma` / `router_logit_scale` (avoiding the failed hard Gram repulsion from Wave 7!).

### Q3. How Do Pure Linear State MoE and Standard 1:1 SWA Hybrid (`W=2048`) Synergize?
- **Scientific Motivation**: In Pure Linear models, early/even GDN layers must spend capacity on short-range local syntax and exact local copying (`W ≤ 2048`), competing with long-range episodic memory. In a **Standard 1:1 SWA Hybrid** (`even = SWA W=2048`, `odd = recurrent`), SWA handles **exact local retrieval within 2048 tokens** losslessly, freeing the odd recurrent layers to focus 100% on **beyond-window (`>2048`) compressed global memory**!
- **Critical Hypothesis**: Does `1:1 SWA + State MoE` (`State MoE-H` 12D vs `State MoE-H-Late7` vs `State MoE-H-Late5`) create an **even larger gap** over `1:1 SWA + GDN` / `GDN2` / `KDA` / `MoM` at `T=4K–8K` training and `16K–64K` RULER/LongBench/AR retrieval than in Pure Linear? Because once local copying is solved by SWA, the *sole* bottleneck beyond `W=2048` is multi-fact long-range interference — State MoE's exact strength!

### Q4. Can Smooth / Margin-Guarded Adaptive-K Cut Active Read Edges `K_eff` Without Hard-Threshold Discontinuity?
- **Wave 10A Diagnosis**: Hard nucleus thresholding `cum_before < tau` (`tau=0.75`) is mathematically discontinuous at `tau`, causing ~0.39% token flips between BF16 prefill and FP32 decode (jumping output by ~25% when uniform-init probs sit at `0.75`).
- **Principled Alternative**: Replace hard step cutoff with **soft-truncated / entmax / margin-buffered top-$K$** or **temperature-annealed threshold with continuous residual fade** ($w_k \propto \max(0, p_k - \tau_t)$ / `sparsemax` over Top-4, where weight goes smoothly to $0$ right at the pruning boundary!). A smooth zero-at-boundary weight means ANY borderline flip changes output by `~0` (bit-stable across BF16/FP32 prefill & decode!) while STILL emitting `-1` for exact `0`-weight edges so `sparse_readout_tc.py` skips them for real FLOP/HBM savings!

### Q5. Do Contractive Negative Eigenvalues (`allow_neg_eigval`) + Per-Expert Timescale Bias (`expert_dt_bias`) Unlock Long-Range State Tracking & Multi-Timescale Memory?
- **Motivation**: Standard GDN has $\beta_t \in [0, 1]$ (positive eigenvalues only, unable to perform sign flips / parity / Householder reflections needed for state tracking) and uniform decay prior across experts (`dt_bias [H]`).
- **Wave 10A Readiness**: `expert_dt_bias [H, E]` and `GATE_MODE=3` (`write_gate ∈ [1, 2)` for `allow_neg_eigval`) ALREADY PASSED fused prep parity (`test_expert_dt_bias_and_neg_eig_top1_fused_prep_parity`)! Testing whether experts spontaneously stratify into fast-working-memory vs slow-archival-memory pages (without manual `dt_scale=0.35` distortion) is clean, cheap, and theoretically grounded.

### Q6. Can We Close the Remaining `5.9%` Training Gap & `26%` Decode Gap vs `G64_opt`?
- **Training Bottleneck** (`operator_profile_w2.json`): Split Readout VJP (`_tc_owner_vjp_dh_du_kernel` `0.380ms` + `_tc_owner_vjp_dq_dk_dg_kernel` `0.353ms`) is `16.7%` of `D_E16_K4` CUDA time. Reducing `K_eff` from `4.0 → ~2.3` via smooth Adaptive-K + tuning `BV/num_warps`/owner-tile scheduling targets **matching or beating `G64_opt` training speed** (turning `G64_opt` equal-wall-time from a vulnerability into a win!).
- **Decode Bottleneck**: PyTorch decode on `Late7-K4` was `38.4ms` vs `G64_opt 28.2ms` at `B=1`. Wave 10A's `recurrent_decode_tc.py` (4 fused in-place Triton kernels, already verified exact at `ak=none`!) + CUDA Graphs for `T=1` decode should close or beat `G64_opt` O(1) decode latency!

### Q7. Scaling & Paper-Grade Evaluation Beyond `374M / n=24` Synthetic Probes
- **Gap**: Synthetic AR at `L≥4096` collapsed to `10–16%` (`n=24` trials) on 374M 1B–2B models.
- **Round 2 Upgrade Path** (respecting max `1.3B`, max `T_train=8192`, `seed=42`):
  1. Screen architectural innovations at `374M` (`T=4096`, `seed=42`) across Pure Linear and 1:1 SWA Hybrid against Official `GDN`, `G64_opt`, `GDN2`, `KDA`, and `MoM`.
  2. Scale verified winners to **`1.3B`** and **`T_train=8192`** (leveraging 32×H20 and `fineweb-edu` 268G).
  3. Evaluate with statistical rigor on **pre-staged Ceph `<CEPH_STORAGE>/eval/{ruler,longbench,datasets}`** (NIAH, Multi-Query AR / RULER `4K→32K`, Key Overwrite `n>=128`, LongBench, and standard zero-shot LM benchmarks) PLUS causal `gamma=0`/`content_shuffle`/`D→B` mechanism verification!


---

## Round 2 Resolution Status & Round 3 Follow-Up Questions (2026-12-11)

### Resolved in Round 2
1. **Can 100% Uniform All-Layer State MoE beat Official GDN without hiding in Late5/Late7?** -> **YES!** `DS-All18-v2-1.3B` (`2.67974 < GDN 2.69362 & GDN2 2.68048`, #1 WT2/RULER/memory) and `DS-All9-H-v2-1.3B` (`2.63856 < GDN-H 2.64365`, #1 WT2/MCQA, `1.95×` Beyond-SWA).
2. **Does State MoE retain independent global memory value inside a standard 1:1 SWA (`W=2048`) Hybrid?** -> **YES!** `2.47×` (`DS-Late4-H-v2`: `8.16%` vs `3.30%`) and `1.95×` (`DS-All9-H-v2`: `6.42%`) Beyond-SWA RULER at 1.3B, `1.47×` (`17.36%` vs `11.80%`) at 374M 2.0B, and `+0.01372 CE` `--d-to-b 64` causal collapse on `DS-All9-H-v2`.
3. **Can Round 1's Softmax-K6 over-smoothing pathology be solved?** -> **YES!** Proven via exact 4-way `E=16` ablation: `Softmax-K6` gives `0` gain (`3.08888`), while $C^1$-smooth quadratic `1.5-Entmax(τ=0.75)` unlocks `-0.01671 CE` (`86.7%` wins) and `8×` stronger expert specialization.
4. **Can State MoE beat BOTH Official GDN AND NVlabs GDN2 at equal wall-time at `1.3B`?** -> **YES!** `DS-Every2-v2-1.3B` (`2.67972 @ 206.4m`) and `DS-All18-v2-1.3B` (`2.69212 @ 206.4m`) both beat `GDN-1.3B` (`2.69362`) and `GDN2-1.3B` (`2.69447`).

### High-Value Open Questions for Round 3 / Camera-Ready
1. **Dual-System `v2.1` (Upgrading `H_shared` with `head-EW + NegEig`)**: Can upgrading the `H_shared` dense working-memory heads inside `DS-All9-H-v2` / `DS-Late4-H-v2` close the remaining `-0.00886 CE` Hybrid short-range gap vs `GDN2-H-1.3B` while preserving `2×–2.5×` Beyond-SWA RULER and `-5 GiB` HBM savings?
2. **Long-Horizon `1.3B` Continuation (`1.5B → 5B–15B` tokens)**: Resuming from `<CEPH_STORAGE>/state_moe_ckpts/r2/` to test whether Hybrid in-window + beyond-SWA RULER both emerge together at `5B+` tokens (as seen at 374M `500M → 2.0B`) and whether Pure Linear `DS-All18-v2` widens its lead over `GDN2-1.3B`.
3. **BF16-Matched Decode Score Rounding**: Guaranteeing `1.00` prefill-decode parity on `DS-Every2-v2` (currently `0.88`, while `DS-All18-v2`, `DS-Late4-H-v2`, `DS-All9-H-v2` are already `1.00`) by rounding FP32 decode routing scores to BF16 before top-6 `1.5-Entmax`.
4. **Native `T=8192` Scaling of `DS-StateMoE-v2` at `1.3B`** and **Multi-Seed Confirmation** on the top two flagship architectures (`DS-Every2-v2` / `DS-All18-v2` and `DS-All9-H-v2`).

---

## Round 3 Resolution & Remaining Frontier (2026-12-15)
- **Resolved in Round 3**: (1) Single-variable `Entmax15` attribution (`-0.01618` vs matched Softmax K6); (2) Strict single-mechanism causal isolation; (3) 4-way NegEig scope; (4) `10.0B` deep FP32 (`100%`) & BF16 (`99.2–99.8%`) parity; (5) Complete 3-family (GDN/KDA/GDN2) & 6-point Head-Ratio curves; (6) Why Pure vs Hybrid differ mechanistically (`L05` `60.2%` induction hub vs SWA preemption); (7) 4-stage memory bottleneck attribution (Stage 2+4 write interference, NOT Stage 3 routing failure); (8) Pass #5B real-training fast-decay kernel fix + CUDA-Graph decode.
- **Remaining Open Frontier (Round 4)**: (1) Closing remaining `1.20×` Equal-Wall-Time throughput gap on `Pure DS-KDA 16S+2R` (`82.8%` of Dense KDA); (2) Gentle late-training `router_bias_max` ramp (`2.0 -> 3.0`) to eliminate 1-layer concentration (`pmax=0.948`) and preserve synthetic RULER NIAH over `>10B` tokens; (3) Surprise-gated / selective write filtering to break Stage 2+4 intra-expert write interference (`154+` writes at `d=1024`) for high 4-token AR exact match beyond `d=2048`.
