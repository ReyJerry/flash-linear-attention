# B P0 梯度审计结论

审计范围是 `fla/ops/state_moe/boundary.py` 的动态 boundary metadata、index-only differentiable path、跨 refresh window 梯度以及 checkpoint on/off 等价性。测试使用真实 NiceData H20，形状为 `B=1,T=10,H=2,dk=4,dv=6,E=4,R=2,Kr=2,refresh=3`，同时运行 FP32 reference accumulation 和 BF16 I/O。

## 结论

1. Forward checkpoint 状态通过了独立串行 write scan 对照，FP32 `checkpoint_max_abs=0`，`checkpoint_max_rel=0`。
2. checkpoint on/off 的 forward、loss、read index 在该测试上相同，FP32 和 BF16 的 `max_abs=0`。
3. checkpoint on/off 的梯度集合不等价。`use_checkpoint=False` 的 `grad_none=[1,2,3,4]`，对应输入顺序中的 `k,v,log_decay,beta`。`use_checkpoint=True` 这四项均有梯度。
4. 跨 refresh window 前缀 token 的 `k`、`v` 梯度在 off 路径为 `None`，在 on 路径的范数分别为 `4.320154190063477` 和 `5.79842472076416`。这不是 finite gradient 通过。
5. 公开 `state_moe_boundary` 的动态 batched path 被 monkeypatch 统计到 `checkpoint_calls=0`。源码调用 `_build_dynamic_boundary_metadata` 时把 `use_checkpoint` 硬编码为 `False`，因此 public dynamic path 没有使用该 helper 的 checkpoint 分支。
6. 独立逐 token write scan 的 index-only backward 与 checkpoint-on path 的 `max_abs=0`、`max_rel=0`，而 checkpoint-off 的 loss `requires_grad=False`，对应梯度全部缺失。这个对照支持 on path 的梯度结构，不能把 off path 视为等价实现。
7. 本地已有 `tests/ops/test_state_moe_boundary.py`，但本地 Python 环境没有 pytest，命令以 exit code 1 阻塞。现有测试也主要检查 finite gradient 和 forward/reference close，没有覆盖本审计要求的跨 refresh index-only 梯度集合等价。

## 源码证据

- `boundary.py` 的 `_build_dynamic_boundary_metadata` 在 `use_checkpoint=False` 分支使用 `with torch.no_grad(): state = write_step(...)`。
- `_boundary_impl` 的 dynamic call site 传入字面量 `False`，即使外层 `state_moe_boundary` 使用 `use_checkpoint=True`。
- private helper 直接传入 `use_checkpoint=True` 时，checkpoint on/off forward 相同且跨窗口 `k/v` 梯度恢复。这个结果只证明 checkpoint 分支能够保留路径，不能证明公开路径已通过。

## 状态判定

`BLOCKED/P0`。当前 B 的 differentiable index path 和 checkpoint on/off 梯度等价性不通过。不得把本次结果标记为正确性通过，也不得启动依赖该路径的长训练。需要修复公共源码后，用新 run_id 重新做同一套 isolated index-only gradient、independent write-scan backward、public-path checkpoint instrumentation，再考虑正式训练。

## 交付文件

- `audit_b_gradient.py`
- `raw_results.json`
- `COMMANDS.txt`
- `SOURCE_SHA256SUMS.txt`
- `CONCLUSION.md`
