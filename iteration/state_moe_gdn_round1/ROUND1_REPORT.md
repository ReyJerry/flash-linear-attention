# Round 1 final architecture report

## Decision

Round 1 selects the aligned Independent Static Routing State MoE, S, as the candidate to carry into a future scaling round. S is the only State MoE candidate with an aligned backbone contract, a full 340M BF16 smoke, a 250M-token early observation, independent held-out Validation CE, route diagnostics, and a complete official GDN chunkwise forward/backward path.

The decision uses the current evidence envelope and carries the provenance limits below. No 1B-token or 3B-token run was started.

## Candidate evidence

| Variant | Train tokens | Train CE | Validation CE | H20 evidence | Decision |
|---|---:|---:|---:|---|---|
| G ordinary GDN | 249,954,304 | 3.1290 | 3.398217 | 19,230 tok/s/GPU, 17.50 GiB at 16 GPU | control |
| M shared MoM | 249,954,304 | 3.2052 | 3.479339 | 22,330 tok/s/GPU, 19.68 GiB at 16 GPU | control, quality below G at this point |
| S aligned static | 249,954,304 | 3.1952 | 3.546224 | 7,810 tok/s/GPU, 12.06 GiB at 8 GPU; operator 140,049 tok/s at T512 | **selected** |
| B aligned dynamic boundary | 6,553,600 | 6.6378 | 6.673019 | aligned smoke 1,060 tok/s/GPU, 20.05 GiB; operator 51,404 tok/s at T8192, 2.686 GiB | hold, repair routing collapse |
| D exact projected | operator evidence only | missing | missing | Triton forward/reference backward 685 tok/s at T512, 1.335 GiB | hold, fused backward incomplete |

G/M validation loads historical checkpoints with the current clean FLA import tree. Their training SHA and validation source SHA are recorded separately. S and B validation use aligned checkpoints and the current clean source. Each validation value is token-weighted over 32,768 valid tokens at context 4096.

## Selected architecture

S uses 16 State experts with head-shared Write Top-1 and Read Top-2 static routing. It uses `dk=64`, `dv=128`, shared q/k/v projections, causal ShortConv with kernel size 4, FP32 decay and beta computation, a continuous selected write gate, gated RMSNorm output, residual scale, and the official FLA GDN chunkwise transition/backward. The aligned backbone source is `fla/layers/state_moe_backbone.py`.

Its current computational bottleneck is device-side route metadata construction and sort/inverse mapping. The selected architecture has a complete BF16 training smoke and aligned 250M evidence. The next scaling round should begin with route metadata profiling and a second validation seed before any larger token budget.

## B evaluation

B3 repaired batch/expert stream ordering and checkpoint backward. Clean-source CPU semantics passed 15 tests. The index-only boundary checkpoint path reached 47,291 tok/s at T2048, 50,021 tok/s at T4096, and 51,404 tok/s at T8192. Peak allocation was 0.721, 1.376, and 2.686 GiB respectively.

B's aligned 340M smoke completed with finite CE and independent validation. Route diagnostics then showed write-routing collapse in several layers, with one active write expert in the worst sampled layer. B remains a useful dynamic-routing candidate after a routing repair and a second aligned smoke. Its current evidence does not justify an aligned 250M extension.

## D evaluation

D2 validates a Triton compact transition forward with BF16 inputs and FP32 state accumulation. It improves the PyTorch transition-first benchmark from approximately 521 tok/s to 685 tok/s at T512. D3 preserves the reference backward evidence and explicitly keeps the fused backward gate false. The candidate lacks an independently validated Triton backward for transition, index, route-weight, and selected-readout gradients. D remains a research path and does not enter formal training.

## Reproducibility and scope

All code, configs, raw metrics, GPU job records, source manifests, fairness audits, failed attempts, and checkpoint provenance are under `iteration/state_moe_gdn_round1/`. The research branch is `research/state_moe_gdn_round1`.

Formal results use BF16 activations and kernel I/O with FP32 accumulation. FP64 state and backward evidence is retained as historical diagnostic material and excluded from formal results. No training corpus, model weights, private logs, or credentials were uploaded.

## Remaining limitations

- G/M historical checkpoints were validated through the current clean source tree, so the validation source differs from the recorded historical training SHA.
- S and B validation use one seed and 32,768 valid tokens.
- B routing collapse requires repair before a longer aligned training run.
- D fused backward remains incomplete.
- The current decision selects S for continued research and does not claim downstream memory retrieval or long-context capability.
