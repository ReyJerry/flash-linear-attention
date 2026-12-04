# Round 1 checkpoint report

Round 1 has reached an aligned S early screening point and validated B3 dynamic routing and D2 Triton transition forward. The final architecture decision remains open because G/M lack independent Validation CE, B's full-sequence dynamic route has a high checkpoint-memory cost, and D's fused Triton backward gate is incomplete.

## Current evidence

| Variant | Training evidence | Train CE | Validation CE | Tok/s/GPU | Peak GiB/GPU | Current status |
|---|---|---:|---:|---:|---:|---|
| G ordinary GDN | 249,954,304 tokens, 16 GPU | 3.1290 | missing | 19,230 | 17.50 | aligned early point |
| M shared MoM | 249,954,304 tokens, 16 GPU | 3.2052 | missing | 22,330 | 19.68 | aligned early point, older code SHA |
| S aligned static | 249,954,304 tokens, 8 GPU | 3.1952 | 3.546224 | 7,810 | 12.06 | strongest current full-model candidate |
| B dynamic boundary | operator only | missing | missing | 51,404 at T=8192 | 2.686 at T=8192 | dynamic fused-scan and full-model smoke pending |
| D exact projected | operator only | missing | missing | 685 Triton-forward/reference-backward at T=512 | 1.335 | fused backward gate false |

S validation uses 8 batches and 32,768 valid tokens at context 4096. It supports an early checkpoint comparison and carries single-seed and limited-validation coverage.

## Current recommendation

S is the current candidate for continued aligned screening. It has the only aligned 250M-token training point among S/B/D, an independent Validation CE, a full-model BF16 smoke, an aligned S/B/D backbone contract gate, and a complete official GDN transition backward path.

B remains a quality/efficiency candidate after B3 repaired stream ordering and checkpoint backward. Its full sparse read path is 3.79x faster than refresh-window execution at T=2048. Index-only boundary checkpoints now measure `0.721 GiB` at T=2048, `1.376 GiB` at T=4096, and `2.686 GiB` at T=8192. B still needs a full-model smoke and final fused-scan gate.

D remains a transition-first research path. Its Triton transition forward is validated and improves the reference transition-first benchmark, while its fused backward remains unverified. D evidence is sufficient for continued kernel work and insufficient for formal training or loss comparison.

G and M remain necessary controls. Their 250M records have no independent Validation CE, so their train CE and S Validation CE do not support a direct final ranking.

## Precision and provenance

Formal candidate work uses BF16 activations and kernel I/O with FP32 transition, gate, decay, beta, loss-reduction, and optimizer accumulation where required. FP64 recurrent state and backward are excluded from the formal path. The shared S/B/D backbone contract uses separate q/k/v projection, causal ShortConv, FP32 decay/beta, gated RMSNorm output, residual scale, and common initialization entry.

All raw metrics, configs, source manifests, GPU jobs, failed attempts, and fairness audits are under `iteration/state_moe_gdn_round1/`. The active branch is `research/state_moe_gdn_round1`.

## Remaining completion gates

1. Add independent held-out Validation CE for G/M or record the missing checkpoint as a formal limitation.
2. Reduce B full-sequence boundary checkpoint memory and validate a longer dynamic route path.
3. Implement and independently validate D fused Triton backward, including q/k/v, decay, beta, index, route-weight, and selected readout gradients.
4. Add low-cost route diagnostics for S and confirm the aligned parameter count and source manifest in every formal run.
5. Run an aligned B full-model smoke if the harness branch is available.
6. Reassess whether B or D has enough quality and efficiency evidence to enter a common training matrix.

No 1B-token or 3B-token run has been started.
