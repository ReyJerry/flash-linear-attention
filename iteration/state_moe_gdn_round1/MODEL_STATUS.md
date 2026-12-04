# Round 1 model implementation status

This table tracks formal BF16 training readiness. The existing compact recurrent operator remains a correctness and decode prototype while chunkwise candidates are developed.

| Model | Code | Triton forward | Triton backward | BF16 correctness | H20 performance | Formal training | Agent | Current blocker | Next step |
|---|---|---|---|---|---|---|---|---|---|
| G ordinary GDN | complete | official FLA path | official FLA path | baseline control passed | 32-GPU control passed | formal 250M point completed | G | hold at 250M while S/B/D candidate gates are completed | compare G/M at equal tokens |
| M shared MoM | correctness path integrated | official GDN chunkwise delegation | official GDN backward delegation | H20 BF16 bring-up passed | 32-GPU screening completed | formal 250M point completed | M | formal quality is slightly below G at this point; hold extension decision until S/B/D gate review | compare G/M at equal tokens |
| S independent static | integrated | official GDN chunkwise transition with PyTorch routing metadata | official GDN transition backward plus autograd routing path | BF16 H20 T4096 finite with nonzero route grads | 55,744 tok/s at T=512; 103 tok/s at T=4096 with short conv, 0.520 GiB | not ready for formal training | S | routing metadata and sparse dispatch are not fused, no 340M smoke yet | fuse metadata path and run aligned smoke |
| B boundary dynamic | compact event path integrated | official FLA GDN WY/UT transition on CUDA, PyTorch compact dispatch | official FLA GDN backward inside refresh-window checkpoint/recompute | 11 BF16 H20 tests passed | 9,872 tok/s at T=512 and 10,254 tok/s at T=2048, 0.129/0.239 GiB allocated | not ready for formal training | B | boundary dispatch and refresh control remain PyTorch, no fused Boundary metadata kernel or 340M smoke | fuse metadata/dispatch and run the aligned smoke |
| D exact projected | checkpoint/recompute path integrated | PyTorch BF16 path | PyTorch checkpoint backward | current BF16 H20 gate passed | 258 tok/s at T=512, 0.434 GiB | not ready for formal training | D | no fused Triton kernel yet | implement transition-first compact Triton path |
| T audit | complete | audit complete | audit complete | H20 causal/race evidence passed | benchmark audit complete | audit only | T | fixed dread_weight race in main | rerun integrated regression |

## Formal precision rule

Formal model training and benchmark results use BF16 inputs and outputs with FP32 accumulation, gate arithmetic, decay accumulation, and optimizer state where the kernel requires it. FP64 reverse adjoints are retained as a diagnostic experiment record and are excluded from formal readiness.

## Readiness gates

Each candidate must pass the same gates in order. It needs a small-shape reference and gradient check, BF16 multi-head/value-tile and long-sequence checks, a warmed H20 fwd+bwd benchmark with no dense fallback, and a short finite-loss training smoke. Only then can it enter the aligned 250M-token screening matrix.

