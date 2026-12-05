# G64 warmed full-model benchmark

The entry point is [benchmark_g64_full_model_warm.py](benchmark_g64_full_model_warm.py). It is a profiling and record-keeping script for the ordinary G64 control.

## Fixed contract

- 374,460,800 parameters with hidden size 1024, 24 layers, 8 heads, `head_dim=64`, and value head dimension 128.
- BF16 model and activations with the ordinary FLA GDN chunk path.
- Context length 4096, one sequence per rank, four microbatches per optimizer step, and global batch 131,072 tokens on eight H20 GPUs.
- FineWeb-Edu `sample/100BT/000_00000.parquet` with the TinyLlama_v1.1 tokenizer.
- AdamW with fused updates, learning rate `3e-4`, betas `(0.9, 0.95)`, and weight decay `0.1`.

## Timing contract

The first optimizer step is recorded as `cold_step_seconds` and includes first-use JIT or autotuning. Three optimizer steps are warmup and are excluded from steady-state statistics. Seven subsequent optimizer steps are recorded individually. P50 and interpolated P90 use only those seven samples. Tokenization and host-to-device transfer happen before the timed region. Peak allocated and reserved memory are reduced across ranks with a maximum operation.

The benchmark records the runtime source snapshot, selected source-file SHA-256 values, dataset file metadata, tokenizer metadata, topology, DDP setting, raw step samples, and the NiceData job identity. It is a short throughput benchmark and does not start a 250M-token run.

## NiceData invocation

```bash
export PYTHONPATH=/workspace/fla:${PYTHONPATH:-}
torchrun --standalone --nproc_per_node=8 --master_port=29642 \
  /tmp/benchmark_g64_full_model_warm_r2.py \
  --data-root /mnt/cephfs/akseli/fineweb-edu/sample/100BT \
  --parquet 000_00000.parquet \
  --tokenizer-root /mnt/cephfs/akseli/tokenizer/TinyLlama_v1.1 \
  --runtime-source-root /workspace/fla \
  --controller-root /workspace/fla \
  --warmup-steps 3 --measure-steps 7 \
  --output /tmp/refine_g64_fineweb_warm_entry_20261206_r2.json
```

The corresponding raw result is under `runs/refine_g64_fineweb_warm_entry_20261206/`. The failed first entry check remains under the `_r1` directory.
