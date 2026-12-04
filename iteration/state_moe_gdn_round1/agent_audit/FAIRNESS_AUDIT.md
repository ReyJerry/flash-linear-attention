# G/M/S/B/D 公共公平性审计

审计基于仓库 `b38f155b16307e4e490d6059fc7947c2c69a0a4a`，分支 `research/state_moe_gdn_round1`。
脚本只读取当前层源码和已提交 run 元数据，没有导入模型、启动 GPU 任务或修改算子代码。

## 结论

S/B/D 已通过共享 backbone contract 的 BF16 H20 gate，统一了 projection、ShortConv、FP32 decay/beta、output gate/norm、residual scale 和初始化入口。
G/M 的 250M 记录可以作为同批次训练观察点，但两者没有独立 validation CE，且 M 的记录 SHA `fcf47213` 早于当前 backward dispatch 修复 `f70da819`。
S 只有 50-step、6.55M-token smoke，B/D 仍没有训练 loss。共享 backbone gate 不能替代完整模型 correctness、正式训练和 held-out CE。

## 实际层级契约

| 候选 | Q/K/V projection | ShortConv | decay / beta | A_log / dt_bias | 初始化 | output gate / norm | residual scale | State budget |
|---|---|---|---|---|---|---|---|---|
| G | q_proj/key_dim, k_proj/key_dim, v_proj/value_dim | q=key_dim, k=key_dim, v=value_dim, activation=silu, conv_size=4 default | a_proj passed to official GDN kernel with A_log and dt_bias / b_proj passed to official GDN kernel, sigmoid in kernel | uniform A in [0,16], log(A), no weight decay / inverse-softplus of log-uniform dt in [1e-3,1e-1], no weight decay | q/k/v/a/b/g/o Linear layers use module defaults in this layer; A_log/dt_bias use the explicit GDN ranges above | FusedRMSNormGated(swish) plus g_proj when use_gate=True, then o_proj | no layer-local residual_scale multiplier | ordinary GDN, no expert routing; formal record omits dimensions; agent audit reconstructs H=8, dk=64, dv=128 |
| M | q_proj/key_dim, k_proj/key_dim, v_proj/value_dim | q=key_dim, k=key_dim, v=value_dim, activation=silu, conv_size=4 default | -exp(A_log) * softplus(a_proj + dt_bias), FP32 gate arithmetic / sigmoid(b_proj), FP32 gate arithmetic | uniform A in [0,16], log(A), no weight decay / inverse-softplus of log-uniform dt in [1e-3,1e-1], no weight decay | q/k/v/router/a/b/g/o Linear layers use module defaults; A_log/dt_bias use the explicit GDN ranges above | FusedRMSNormGated(swish) plus g_proj when use_gate=True, then o_proj | output multiplied by residual_scale, default 1.0 | shared router, write Top-1, read Top-2, E=16; H=8, dk=64, dv=128 |
| S | separate q_proj/key_dim, k_proj/key_dim, v_proj/value_dim | shared causal ShortConvolution q/k/v, kernel_size=4 by default | shared FP32 -softplus(decay_proj - 4.0) / shared FP32 sigmoid(beta_proj - 4.0), with optional continuous write gate | absent in aligned StateMoEBackbone / absent in aligned StateMoEBackbone | shared Xavier uniform gain 2^-2.5 for backbone projections and output path | shared FusedRMSNormGated(swish) plus g_proj when enabled, then o_proj | shared explicit residual_scale field | independent static write/read tables; H/head_dim/value_dim are layer configuration values |
| B | separate q_proj/key_dim, k_proj/key_dim, v_proj/value_dim | shared causal ShortConvolution q/k/v, kernel_size=4 by default | shared FP32 -softplus(decay_proj - 4.0) / shared FP32 sigmoid(beta_proj - 4.0), with optional continuous write gate | absent in aligned StateMoEBackbone / absent in aligned StateMoEBackbone | shared Xavier uniform gain 2^-2.5 for backbone projections and output path | shared FusedRMSNormGated(swish) plus g_proj when enabled, then o_proj | shared explicit residual_scale field | boundary index dynamic read routing; H/head_dim/value_dim are layer configuration values |
| D | separate q_proj/key_dim, k_proj/key_dim, v_proj/value_dim | shared causal ShortConvolution q/k/v, kernel_size=4 by default | shared FP32 -softplus(decay_proj - 4.0) / shared FP32 sigmoid(beta_proj - 4.0), with optional continuous write gate | absent in aligned StateMoEBackbone / absent in aligned StateMoEBackbone | shared Xavier uniform gain 2^-2.5 for backbone projections and output path | shared FusedRMSNormGated(swish) plus g_proj when enabled, then o_proj | shared explicit residual_scale field | exact projected-state routing; legacy_exact remains explicit ablation; H/head_dim/value_dim are layer configuration values |

## 训练证据与 provenance

| 候选 | 证据 | code SHA | global batch | effective tokens | train CE | validation CE | GPU |
|---|---|---|---:|---:|---:|---|---:|
| G | 250M-token formal screening point | `f45015b7` | 131072 | 249954304 | 3.129 | 3.3982165157794952 | 16 |
| M | 250M-token formal screening point | `fcf47213` | 131072 | 249954304 | 3.2052 | 3.4793387055397034 | 16 |
| S | aligned 250M-token early observation | `0bd8c414` | 131072 | 249954304 | 3.1952 | 3.54622420668602 | 8 |
| B | aligned 340M 50-step smoke, 6.55M tokens | `0bd8c414` | 131072 | 6553600 | 6.6378 | 6.673018932342529 | 8 |
| D | operator correctness/benchmark only; no training loss | `f70da819` | missing | missing | missing | missing | missing |

## 会破坏直接 loss 比较的差异

1. **G/M 与 S/B/D 的 decay/beta 仍是不同机制。** G/M 保留官方 `A_log + dt_bias` GDN 参数化，S/B/D aligned mode 使用共享 `-softplus(proj - 4)` 与 sigmoid beta contract。共享 gate 只适用于 S/B/D 内部比较。
2. **D legacy_exact 是显式 ablation。** D 默认 aligned mode 使用共享 backbone，旧 qk_proj/LayerNorm/自定义卷积路径保留为 `legacy_exact`，旧 benchmark 不能混入 aligned loss 矩阵。
3. **训练覆盖不同。** G/M 各有 249,954,304 effective tokens，S 只有 6,553,600 tokens，B/D 没有训练 loss。不同训练长度、GPU 数、吞吐和编译开销不能混入架构质量结论。
4. **Validation CE coverage remains partial.** G/M and aligned S/B now have independent 32768-token Validation CE. D has no full-model training checkpoint, and the validation source for historical G/M uses the current clean FLA import tree rather than the original training SHA.
5. **Code SHA provenance 不完整。** G/M 250M 记录绑定旧 SHA，S smoke 的 clean-source manifest 绑定 `f70da819`，B3/D2 绑定当前候选提交。算子 benchmark 不能推断 full-model loss。

## 公平比较所需的最低修复

- 为 G/M/S/B/D 固定一份共同的 q/k/v projection、ShortConv、norm、output gate、residual scale 和 decay/beta 初始化契约，并在每个 run summary 中记录实际参数计数。
- 明确 G 的普通 GDN `dk=128` 控制与 `dk=64` 控制，不能把 `dk=64` G 结果直接标成唯一普通 GDN 基线。
- 给所有进入 loss 矩阵的候选记录同一数据顺序、seed、global batch、LR schedule、effective tokens、code SHA 和独立 validation CE。
- 在 B/D 完成 formal training gate 前，只报告算子正确性、端到端 benchmark 和显存，不报告架构 loss 优劣。

## 可追溯输入

- G: source `fla/layers/gated_deltanet.py` SHA256 `6c0270ca32170687c547b599afedc64e56202a95a2b262f32b201b36acc5ca71`; run `iteration/state_moe_gdn_round1/runs/gdn_340_250M_formal_16gpu/summary.json` SHA256 `3806fb981add81a38168cc524834b2028add31ef85a93fc5bb92d5cf2c92d1d4`
- M: source `fla/layers/state_moe_mom.py` SHA256 `c3cab44fb645db9eafe162e06199a20ea4618cf7e318a226aeb818d2d65ff84c`; run `iteration/state_moe_gdn_round1/runs/mom_340_250M_formal_16gpu/summary.json` SHA256 `fa6ae48c7a801daacd68fb8a0c5eb82df1425373216cbb2ff326e7e868380b35`
- S: source `fla/layers/state_moe_static.py` SHA256 `7b0c93269086a856b23cdfedf4b64acfad1aebf4a9ebe1b01708594017937fa5`; run `iteration/state_moe_gdn_round1/runs/s_static_aligned_340M_250M_8gpu_r1/summary.json` SHA256 `998fb1a9377e0d9f4308b95656fde45efeb4f44548fdf6a53ad8e23fc9712198`
- B: source `fla/layers/state_moe_boundary.py` SHA256 `bbbb1556e315b067414641c62edb8c5cdcd09732b54ac34eba092861caefdb9a`; run `iteration/state_moe_gdn_round1/runs/b_boundary_aligned_340M_bf16_r1/summary.json` SHA256 `a918a48424c378114687ac568dac1a82d7c315928bfed8468140ecf52ff4e2a5`
- D: source `fla/layers/state_moe_exact.py` SHA256 `6ccfcd964eecdd369542a963b7627683b12894a84e5930a43d0662a2c93860eb`; run `iteration/state_moe_gdn_round1/runs/d_exact_streaming_state_history_20261205/raw_results.json` SHA256 `41a2c81d26629a27e88eacab532cc0446fce9d4721485e71c66277785cc207a9`

重跑命令：`python3 iteration/state_moe_gdn_round1/agent_audit/fairness_audit.py`。
