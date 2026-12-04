# G/M/S/B/D 公共公平性审计

审计基于仓库 `0ba0f8a6314b76fe37e4a3a3f156922c089be805`，分支 `research/state_moe_gdn_round1`。
脚本只读取当前层源码和已提交 run 元数据，没有导入模型、启动 GPU 任务或修改算子代码。

## 结论

当前没有一对候选同时满足统一 backbone 契约、相同训练证据和独立 validation CE，因此不能把已有 train CE 或 smoke CE 作为 G/M/S/B/D 的直接架构排序依据。
G/M 的 250M 记录可以作为同批次训练观察点，但两者没有独立 validation CE，且 M 的记录 SHA `fcf47213` 早于当前 backward dispatch 修复 `f70da819`。
S 只有 50-step、6.55M-token smoke。B/D 没有训练 loss，只有算子正确性或性能证据。

## 实际层级契约

| 候选 | Q/K/V projection | ShortConv | decay / beta | A_log / dt_bias | 初始化 | output gate / norm | residual scale | State budget |
|---|---|---|---|---|---|---|---|---|
| G | q_proj/key_dim, k_proj/key_dim, v_proj/value_dim | q=key_dim, k=key_dim, v=value_dim, activation=silu, conv_size=4 default | a_proj passed to official GDN kernel with A_log and dt_bias / b_proj passed to official GDN kernel, sigmoid in kernel | uniform A in [0,16], log(A), no weight decay / inverse-softplus of log-uniform dt in [1e-3,1e-1], no weight decay | q/k/v/a/b/g/o Linear layers use module defaults in this layer; A_log/dt_bias use the explicit GDN ranges above | FusedRMSNormGated(swish) plus g_proj when use_gate=True, then o_proj | no layer-local residual_scale multiplier | ordinary GDN, no expert routing; formal record omits dimensions; agent audit reconstructs H=8, dk=64, dv=128 |
| M | q_proj/key_dim, k_proj/key_dim, v_proj/value_dim | q=key_dim, k=key_dim, v=value_dim, activation=silu, conv_size=4 default | -exp(A_log) * softplus(a_proj + dt_bias), FP32 gate arithmetic / sigmoid(b_proj), FP32 gate arithmetic | uniform A in [0,16], log(A), no weight decay / inverse-softplus of log-uniform dt in [1e-3,1e-1], no weight decay | q/k/v/router/a/b/g/o Linear layers use module defaults; A_log/dt_bias use the explicit GDN ranges above | FusedRMSNormGated(swish) plus g_proj when use_gate=True, then o_proj | output multiplied by residual_scale, default 1.0 | shared router, write Top-1, read Top-2, E=16; H=8, dk=64, dv=128 |
| S | q_proj/key_dim, k_proj/key_dim, v_proj/projected_value_dim | q=key_dim, k=key_dim, v=projected_value_dim, activation=silu, conv_size=4 default | -softplus(a_proj - 4.0), no A_log or dt_bias / sigmoid(b_proj) multiplied by continuous selected write_gate | absent / absent | q/k/v/a/b/o Xavier uniform with gain 2^-2.5; route tables normal with std=dk^-0.5 | FusedRMSNormGated(swish) plus g_proj when use_gate=True, then o_proj | output multiplied by residual_scale, default 1.0 | independent write/read route keys, write Top-1, read Top-2, E=16; H=8, dk=64, dv=128 |
| B | q_proj/key_dim, k_proj/key_dim, v_proj/value_dim | q=key_dim, k=key_dim, v=value_dim, activation=silu, conv_size=4 default | -softplus(a_proj - 4.0), no A_log or dt_bias / sigmoid(b_proj - 4.0) | absent / absent | q/k/v/a/b/o Linear layers use module defaults; route_keys/index_proj use module-default normal; gamma_proj weight=0 and bias=inv-softplus(0.25) | FusedRMSNormGated(swish) plus g_proj when use_gate=True, then o_proj | output multiplied by residual_scale, default 1.0 | boundary index routing, index_dim=4, read Top-2, E=16; write Top-1 is operator convention and is not explicit in the run config; H=8, dk=64, dv=128 |
| D | qk_proj/2*key_dim combined projection, v_proj/projected_value_dim | disabled by default; optional custom depthwise q/k/v convolution | -softplus(decay_proj), no A_log or dt_bias / sigmoid(beta_proj) | absent / absent | qk/v/beta/decay/o/g Xavier uniform; address/index normal with std=dk^-0.5; gamma initialized to 0.1 | LayerNorm(value_dim), optional g_proj with silu, then o_proj | no layer-local residual_scale multiplier | exact projected state routing, E=16, index_dim=4, read Top-2; one write event per token; H=8, dk=64, dv=128 |

## 训练证据与 provenance

| 候选 | 证据 | code SHA | global batch | effective tokens | train CE | validation CE | GPU |
|---|---|---|---:|---:|---:|---|---:|
| G | 250M-token formal screening point | `f45015b7` | 131072 | 249954304 | 3.129 | missing | 16 |
| M | 250M-token formal screening point | `fcf47213` | 131072 | 249954304 | 3.2052 | missing | 16 |
| S | 50-step smoke, 6.55M tokens | `f70da819b48d1f5b82b706c6b353c05ce6a8bb00` | 131072 | 6553600 | 6.5753 | missing | 8 |
| B | operator correctness/benchmark only; no training loss | `missing` | missing | missing | missing | missing | missing |
| D | operator correctness/benchmark only; no training loss | `f70da819` | missing | missing | missing | missing | missing |

## 会破坏直接 loss 比较的差异

1. **Decay / beta 参数化不同。** G/M 使用 `A_log` 与 `dt_bias` 的官方 GDN 形式。S/B 使用 `-softplus(proj - 4)`，S 还把 beta 乘以连续 write gate。D 使用独立的 `decay_proj` 和 `beta_proj`。这会改变初始记忆时间常数和写入强度。
2. **初始化不同。** S 显式使用 Xavier gain `2^-2.5`，B 的 gamma 从 `softplus^-1(0.25)` 开始，D 使用 Xavier uniform 和固定 gamma=0.1，G/M 的 projection 和 router 大多保留 Linear 默认初始化。相同 seed 不能消除这些初始分布差异。
3. **输出变换不同。** G/M/S/B 默认是 gated RMSNorm with swish。D 是 LayerNorm，再使用可选的 SiLU output gate。D 还没有层级 residual scale 字段。
4. **ShortConv 口径不同。** G/M/S/B 的设计和 S smoke 启用了 q/k/v ShortConv，D 默认关闭。D 的可选卷积实现也不是同一个 `ShortConvolution` 类。
5. **Projection 组织不同。** G/M/S/B 是独立 q/k/v 线性层。D 把 q/k 合并成一个 `qk_proj`，并使用另一套 beta/decay 投影。参数量和初始化路径需要单独对齐后才能比较。
6. **训练覆盖不同。** G/M 各有 249,954,304 effective tokens，S 只有 6,553,600 tokens，B/D 没有训练 loss。不同训练长度、GPU 数、吞吐和编译开销不能混入架构质量结论。
7. **Validation CE 缺失。** G/M 正式记录和 S smoke 的 `validation_ce` 均为空。已有 G/M CSV 的旧值已被审计清空，不能用 train CE 代替 held-out CE。
8. **Code SHA provenance 不完整。** G/M 250M 记录绑定旧 SHA，S smoke 的 clean-source manifest 绑定 `f70da819`，当前仓库 HEAD 是更晚的整合提交。B/D 是当前候选的算子 benchmark，不能推断对应 full-model loss。

## 公平比较所需的最低修复

- 为 G/M/S/B/D 固定一份共同的 q/k/v projection、ShortConv、norm、output gate、residual scale 和 decay/beta 初始化契约，并在每个 run summary 中记录实际参数计数。
- 明确 G 的普通 GDN `dk=128` 控制与 `dk=64` 控制，不能把 `dk=64` G 结果直接标成唯一普通 GDN 基线。
- 给所有进入 loss 矩阵的候选记录同一数据顺序、seed、global batch、LR schedule、effective tokens、code SHA 和独立 validation CE。
- 在 B/D 完成 formal training gate 前，只报告算子正确性、端到端 benchmark 和显存，不报告架构 loss 优劣。

## 可追溯输入

- G: source `fla/layers/gated_deltanet.py` SHA256 `6c0270ca32170687c547b599afedc64e56202a95a2b262f32b201b36acc5ca71`; run `iteration/state_moe_gdn_round1/runs/gdn_340_250M_formal_16gpu/summary.json` SHA256 `2d9506fc830309d5bdf093e8a4282d261caeedf7dcb58eb4a5d67687b9d49167`
- M: source `fla/layers/state_moe_mom.py` SHA256 `c3cab44fb645db9eafe162e06199a20ea4618cf7e318a226aeb818d2d65ff84c`; run `iteration/state_moe_gdn_round1/runs/mom_340_250M_formal_16gpu/summary.json` SHA256 `349c47428a625d9d0b69e7f25c2e3accb0cf6e5cd5f1f9009a53b0412129fe44`
- S: source `fla/layers/state_moe_static.py` SHA256 `7bd775a1db2a0695417f6c7964ad47fa4e7e9a76e8a40d95fa69f30d0ee09cb5`; run `iteration/state_moe_gdn_round1/runs/s_static_clean_340M_bf16_shortconv_r3/summary.json` SHA256 `4612ff45cfc3423281c3930d823a4e73ffdf68331fc663c76b2c03f733604bc7`
- B: source `fla/layers/state_moe_boundary.py` SHA256 `67932e1468e5deb8e389c97977d2b588fbc797d21835969fcebbc1c1e439391c`; run `iteration/state_moe_gdn_round1/runs/b_boundary_full_sequence_h20/summary.json` SHA256 `9a85f69e692150753564c6eac0a2bd6d84228606484316af9aa94c9df048a210`
- D: source `fla/layers/state_moe_exact.py` SHA256 `9c5b8386a9374f26d5f2d608154feacb1b8bfc2a6014fa2a20c99de0cd8b4f37`; run `iteration/state_moe_gdn_round1/runs/d_exact_streaming_state_history_20261205/raw_results.json` SHA256 `41a2c81d26629a27e88eacab532cc0446fce9d4721485e71c66277785cc207a9`

重跑命令：`python3 iteration/state_moe_gdn_round1/agent_audit/fairness_audit.py`。
