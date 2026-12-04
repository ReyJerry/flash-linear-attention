# Round 1 checkpoint report

Round 1 now has aligned early training and independent held-out Validation CE for G, M, S, and B. S and B use the shared StateMoEBackbone contract. B3 has a long-sequence dynamic operator gate. D has a validated Triton transition forward and a reference backward. The final architecture decision remains open because D fused backward is incomplete, B write-routing collapse needs repair, and G/M validation uses the current clean FLA source against historical training checkpoints.

## Current evidence

| Variant | Training evidence | Train CE | Validation CE | Tok/s/GPU | Peak GiB/GPU | Current status |
|---|---|---:|---:|---:|---:|---|
| G ordinary GDN | 249,954,304 tokens, 16 GPU | 3.1290 | 3.398217 | 19,230 | 17.50 | historical source provenance caveat |
| M shared MoM | 249,954,304 tokens, 16 GPU | 3.2052 | 3.479339 | 22,330 | 19.68 | historical source provenance caveat |
| S aligned static | 249,954,304 tokens, 8 GPU | 3.1952 | 3.546224 | 7,810 | 12.06 | strongest current full-model candidate |
| B aligned dynamic boundary | 6,553,600 tokens, 8 GPU | 6.6378 | 6.673019 | 1,060 full-model smoke, 51,404 operator at T8192 | 20.05 full-model smoke, 2.686 operator at T8192 | smoke passed, routing collapse needs repair |
| D exact projected | operator only | missing | missing | 685 Triton-forward/reference-backward at T512 | 1.335 | fused backward gate false |

Validation values use eight batches and 32,768 valid tokens at context 4096. G/M validation loads historical checkpoints with the current clean FLA import tree. Their training SHA and validation source SHA remain separate in the raw records.

## Current recommendation

S is the current candidate for continued aligned screening. It has the aligned 250M point, independent Validation CE, full-model BF16 smoke, route diagnostics, shared backbone contract, and complete official GDN transition backward.

B has a working aligned full-model smoke, independent Validation CE, and a dynamic operator path that remains fast through T8192 after index-only checkpoint compaction. Its write routing collapses in some layers, with one active write expert in the worst sampled layer. B requires routing repair before a 250M extension.

D remains a transition-first research path. Triton transition forward is validated and improves the reference transition-first benchmark. Fused Triton backward and the complete router/readout backward path remain unverified. D is excluded from formal training and loss comparison.

G and M remain necessary controls. Their train and validation CE are now recorded, with the historical code provenance caveat documented.

## Precision and provenance

Formal candidate work uses BF16 activations and kernel I/O with FP32 transition, gate, decay, beta, loss-reduction, and optimizer accumulation where required. FP64 recurrent state and backward are excluded from the formal path. S/B/D aligned mode shares q/k/v projection, causal ShortConv, FP32 decay/beta, gated RMSNorm output, residual scale, and common initialization entry.

All raw metrics, configs, source manifests, GPU jobs, failed attempts, route diagnostics, and fairness audits are under `iteration/state_moe_gdn_round1/`. The active branch is `research/state_moe_gdn_round1`.

## Remaining completion gates

1. Repair B write-routing collapse and decide whether it merits aligned 250M extension.
2. Implement and independently validate D fused Triton backward for q/k/v, decay, beta, index, route-weight, and selected readout gradients.
3. Reconcile historical G/M training SHA with the current validation source or record the provenance limitation in the final decision.
4. Complete the final cost-quality comparison and architecture decision without starting 1B or 3B training.

No 1B-token or 3B-token run has been started.
