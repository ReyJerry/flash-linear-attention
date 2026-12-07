# Round 1 aligned training protocol

This protocol is the shared contract for G, M, S, B, and D screening runs.

## Model and precision

- Target model size 320–380M parameters, one fixed backbone, context 4096.
- BF16 model activations and kernel I/O.
- FP32 accumulation for transition math, gates, cumulative decay, loss reduction, and optimizer state where required by the implementation.
- Standard next-token CE with the same tokenizer, data order, seed, initialization, optimizer, and schedule.
- State MoE default `E=16`, `dk=64`, `dv=128`, Write Top-1, Read Top-2, head-shared routing.
- Ordinary GDN controls use `dk=128` and an additional `dk=64` operator control.

## CPU reference scope

- CPU implementations may use an independent FP32 reference path for mathematical checks, metadata parity, causal tests, and small gradient comparisons.
- CPU timings and CPU execution choices do not enter candidate throughput ratios or GPU acceptance decisions.
- GPU comparisons must use the same H20 topology, BF16 I/O, FP32 accumulation contract, model shape, context length, global batch, optimizer, warmup separation, and steady-state sampling protocol.

## Token schedule

- Global batch tokens 131,072.
- Common cosine LR horizon 3B tokens.
- Default warmup 50–100M tokens, fixed once the initial smoke is validated.
- Approximate optimizer-step checkpoints 250M, 1B, 1.5B, 2B, 2.5B, and 3B tokens.
- Approximate steps at the fixed batch are 1,907, 7,629, 11,444, 15,259, 19,073, and 22,888.
- Formal screening requires the same effective token count and data order across candidates.

## Data and reproducibility

- Use `FINEWEB_EDU_ROOT` for `/mnt/cephfs/akseli/fineweb-edu/sample/100BT`.
- Use `FINEWEB_TOKENIZER_ROOT` for the TinyLlama tokenizer directory.
- Keep raw source data outside the public repository.
- Record manifest/hash, code SHA, upstream SHA, seed, global batch, effective tokens, GPU allocation, and command in every run summary.

## GPU allocation

- Treat the NiceData hostfile as authoritative.
- Default topology is four Pods with eight H20 GPUs each when the allocation is available.
- Use control-Pod `/opt/kube/kubectl exec` to launch one `torchrun` per allocated Pod.
- Each group gets an independent master port and `MASTER_ADDR` equal to the rank-0 Pod IP.
- Start the longest expected experiment first and refill released nodes immediately.
- Do not promote a candidate into the formal matrix until its BF16 correctness, benchmark, and finite-loss smoke gates pass.

