# Round 1 model implementation status

This table tracks formal BF16 training readiness. The existing compact recurrent operator remains a correctness and decode prototype while chunkwise candidates are developed.

| Model | Code | Triton forward | Triton backward | BF16 correctness | H20 performance | Formal training | Agent | Current blocker | Next step |
|---|---|---|---|---|---|---|---|---|---|
| G ordinary GDN | complete | official FLA path | official FLA path | baseline control passed | 32-GPU control passed | formal 250M point completed | G | hold at 250M while S/B/D candidate gates are completed | compare G/M at equal tokens |
| M shared MoM | correctness path integrated | official GDN chunkwise delegation | official GDN backward delegation | H20 BF16 bring-up passed | 32-GPU screening completed | formal 250M point completed | M | formal quality is slightly below G at this point; hold extension decision until S/B/D gate review | compare G/M at equal tokens |
| S independent static | integrated | Triton route-key kernel plus official GDN chunkwise transition | official GDN transition backward plus autograd route path | 12 BF16 H20 tests passed; T4096 layer finite with nonzero route grads | integrated operator fwd+bwd 140,049 tok/s at T=512, 0.041 GiB; layer 103 tok/s at T=4096 with short conv | not ready for formal training | S | 340M smoke reaches official backward then hits TileLang `b_dq` layout compile failure; device sort remains a bottleneck | fix backend layout path, then rerun aligned smoke |
| B boundary dynamic | GPU-native compact metadata integrated | official FLA GDN WY/UT transition on CUDA, PyTorch refresh-window dispatch | official FLA GDN backward inside refresh-window checkpoint/recompute | 12 BF16 H20 tests passed | integrated 14,317 tok/s at T=512, 0.065 GiB; earlier T2048 path 10,254 tok/s | not ready for formal training | B | refresh loop and sort fusion remain outside kernel, no 340M smoke | fuse refresh loop/sort and run aligned smoke |
| D exact projected | transition-first path plus compact metadata integrated | Triton fixed-capacity write metadata with PyTorch transition-first reference | custom checkpoint backward | 9 BF16 H20 tests passed; output/state/grads and metadata finite | integrated 1,084 tok/s at T=512, 1.383 GiB | not ready for formal training | D | full transition remains PyTorch, no formal Triton gate | lower projected-state materialization and implement Triton transition |
| T audit | complete | audit complete | audit complete | H20 causal/race evidence passed | benchmark audit complete | audit only | T | fixed dread_weight race in main | rerun integrated regression |

## Formal precision rule

Formal model training and benchmark results use BF16 inputs and outputs with FP32 accumulation, gate arithmetic, decay accumulation, and optimizer state where the kernel requires it. FP64 reverse adjoints are retained as a diagnostic experiment record and are excluded from formal readiness.

## Readiness gates

Each candidate must pass the same gates in order. It needs a small-shape reference and gradient check, BF16 multi-head/value-tile and long-sequence checks, a warmed H20 fwd+bwd benchmark with no dense fallback, and a short finite-loss training smoke. Only then can it enter the aligned 250M-token screening matrix.

