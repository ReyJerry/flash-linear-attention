# Agent G ordinary GDN BF16 baseline

This package fixes the Round 1 ordinary GDN control to the public FLA chunkwise training API. The 340M configuration uses `hidden_size=1024`, 24 layers, `head_dim=64`, eight query/value heads, `expand_v=2`, context length 4096, and BF16 mixed precision. The reference global batch is 131,072 tokens per optimizer step.

The operator benchmark uses `fla.ops.gated_delta_rule.chunk_gated_delta_rule` with the same options as `fla.layers.GatedDeltaNet` training. It measures forward or forward-plus-backward CUDA event latency, BF16 tokens per second, peak allocated memory, and the exact Git metadata visible at launch.

Run a correctness gate on an H20 with:

```bash
python -m benchmarks.ops.agent_gdn.benchmark --check-only --seed 42
```

Run the two fair operator cases with:

```bash
python -m benchmarks.ops.agent_gdn.benchmark \
  --case both \
  --mode fwdbwd \
  --seed 42 \
  --output iteration/state_moe_gdn_round1/agent_g/benchmark.json
```

`gdn64` uses eight heads with `K=64, V=128`. `gdn128` uses four heads with `K=128, V=256`, preserving the total Q/K and value projection widths while exposing the original larger key-head dimension.

Generate a launch manifest after exporting the data root:

```bash
export FINEWEB_EDU_ROOT=/mnt/cephfs/akseli/fineweb-edu/sample/100BT
python iteration/state_moe_gdn_round1/agent_g/train_manifest.py \
  --output iteration/state_moe_gdn_round1/agent_g/train_manifest.json \
  --require-clean
```

The manifest records the model dimensions, BF16 precision contract, seed, resolved `FINEWEB_EDU_ROOT`, token budgets, and the exact Git SHA. A generated manifest is an experiment artifact and should be kept with the benchmark or training metrics for that run.
