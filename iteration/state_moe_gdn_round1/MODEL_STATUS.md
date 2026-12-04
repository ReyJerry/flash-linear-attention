# Round 1 model implementation status

This table tracks formal BF16 training readiness. S/B/D now share an aligned backbone contract gate. The existing compact recurrent operator remains a correctness and decode prototype while chunkwise candidates are developed.

| Model | Code | Triton forward | Triton backward | BF16 correctness | H20 performance | Formal training | Agent | Current blocker | Next step |
|---|---|---|---|---|---|---|---|---|---|
| G ordinary GDN | complete | official FLA path | official FLA path | baseline control passed | 32-GPU control passed | formal 250M point completed | G | hold at 250M while S/B/D candidate gates are completed | compare G/M at equal tokens |
| M shared MoM | correctness path integrated | official GDN chunkwise delegation | official GDN backward delegation | H20 BF16 bring-up passed | 32-GPU screening completed | formal 250M point completed | M | formal quality is slightly below G at this point; hold extension decision until S/B/D gate review | compare G/M at equal tokens |
| S independent static | integrated | Triton route-key kernel plus official GDN chunkwise transition | official GDN transition backward plus autograd route path | 12 BF16 H20 tests passed; T4096 BF16 layer finite; clean 8-GPU full-model smoke passed | operator fwd+bwd 140,049 tok/s at T=512, 0.041 GiB; full smoke final cumulative 2,760 tok/s/GPU and 12.06 GiB | smoke passed, formal matrix pending | S | device sort remains a bottleneck; smoke source manifest records an NHA compatibility stub and no independent validation CE | align backbone/provenance and add held-out validation before formal screening |
| B boundary dynamic | GPU-native compact metadata integrated; fixed-route and B3 dynamic full-sequence dispatch added | official FLA GDN WY/UT transition; write-only boundary scan plus full sparse read | official FLA GDN backward and checkpoint path verified | B3 clean CPU semantics passed 15 tests with exact output/state/read weights; prior B2 regression repaired | B3 BF16 T2048 full sparse read 40,535 tok/s, refresh 10,699 tok/s, full-sequence peak 8.71 GiB | not ready for formal training | B | formal fused-scan gate pending and full-sequence metadata peak is high | reduce batched boundary checkpoint memory and run long-sequence dynamic gate |
| D exact projected | transition-first path plus compact metadata integrated; streamed projected State history; D2 Triton transition forward added | Triton compact transition forward with reference backward; selected-state readout | custom recompute backward; fused Triton backward pending | D2 two-chunk BF16 H20 correctness passed; output/state/grad finite; reference gradient max error 7.45e-9 | D2 Triton-forward/reference-backward 685 tok/s at T=512, 1.335 GiB; PyTorch path 521 tok/s; state history reduction 6.4x | not ready for formal training | D | Triton forward gate passed, fused Triton backward gate false | implement and validate fused backward over compact checkpoints |
| T audit | complete | audit complete | audit complete | H20 causal/race evidence passed | benchmark audit complete | audit only | T | fixed dread_weight race in main | rerun integrated regression |

## Shared aligned backbone gate

S/B/D aligned mode passes the clean-source BF16 H20 layer gate after the shared `StateMoEBackbone` refactor. The gate covers q/k/v projection, ShortConv, FP32 decay/beta, output norm/gate, residual scale, and finite backward gradients. Route operator correctness and formal 340M training remain separate gates.

## Formal precision rule

Formal model training and benchmark results use BF16 inputs and outputs with FP32 accumulation, gate arithmetic, decay accumulation, and optimizer state where the kernel requires it. FP64 reverse adjoints are retained as a diagnostic experiment record and are excluded from formal readiness.

## Readiness gates

Each candidate must pass the same gates in order. It needs a small-shape reference and gradient check, BF16 multi-head/value-tile and long-sequence checks, a warmed H20 fwd+bwd benchmark with no dense fallback, and a short finite-loss training smoke. Only then can it enter the aligned 250M-token screening matrix.

