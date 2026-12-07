# B bounded efficiency audit

The current B route-score-reuse/index-only path rebuilds compact write metadata in the forward index scan, then rebuilds and sorts the same write stream again when the checkpoint autograd node enters backward. The production backward also merges boundary probes before writes at equal logical time.

Commit `931b5136` saves `event_tokens` and `cu_seqlens` from the forward index-only scan and reuses them in backward. Probe positions are generated per expert stream from boundary insertion ranks, preserving the old stable causal order without a global probe-plus-write argsort. D/S/M interfaces are unchanged, and no FP64 or reference fallback was added.

The final H20 parity test passed at H8/K64/V128/T256 with the official chunkwise GDN backward. The CPU metadata test passed for empty and non-empty expert streams. The real-shape H20 finite BF16 gate passed at H8/K64/V128/T2048. A T4096 H20 component comparison gave 2.6296 ms P50 for `e477ce67` and 2.6025 ms P50 with cached metadata, a 1.03% component improvement under five warmed samples. The 8-GPU full-model attempt is recorded separately and was blocked by launcher DNS before compute, so no end-to-end throughput claim is made.
