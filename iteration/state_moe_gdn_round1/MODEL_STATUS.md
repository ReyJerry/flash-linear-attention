# Round 1 model implementation status

This table tracks formal BF16 training readiness. The existing compact recurrent operator remains a correctness and decode prototype while chunkwise candidates are developed.

| Model | Code | Triton forward | Triton backward | BF16 correctness | H20 performance | Formal training | Agent | Current blocker | Next step |
|---|---|---|---|---|---|---|---|---|---|
| G ordinary GDN | complete | official FLA path | official FLA path | baseline control passed | 32-GPU control passed | formal 250M point completed | G | continue aligned 1B decision only after candidate gate review | compare G/M at equal tokens |
| M shared MoM | correctness path integrated | official GDN chunkwise delegation | official GDN backward delegation | H20 BF16 bring-up passed | 32-GPU screening active | formal 250M point completed | M | formal quality is slightly below G at this point; Triton benchmark and next extension decision pending | compare M/G at equal tokens |
| S independent static | checkpoint/recompute path integrated | PyTorch chunk path | PyTorch checkpoint backward | H20 correctness passed | prototype H20 fwd+bwd 922 tok/s at T=512 | not ready for formal training | S | Triton fusion pending | fuse and measure |
| B boundary dynamic | correctness path integrated | PyTorch checkpoint path | PyTorch recompute path | small-shape/BF16 checks and H20 correctness passed | prototype H20 fwd+bwd 605 tok/s at T=512 | not ready for formal training | B | no fused Triton kernel yet | migrate checkpoint path to chunkwise Triton and benchmark |
| D exact projected | checkpoint/recompute path integrated | PyTorch BF16 path | PyTorch checkpoint backward | CPU BF16/FP32 and H20 correctness passed | prototype H20 fwd+bwd 520 tok/s at T=512 | not ready for formal training | D | Triton fusion pending | fuse and measure |
| T audit | complete | audit complete | audit complete | H20 causal/race evidence passed | benchmark audit complete | audit only | T | fixed dread_weight race in main | rerun integrated regression |

## Formal precision rule

Formal model training and benchmark results use BF16 inputs and outputs with FP32 accumulation, gate arithmetic, decay accumulation, and optimizer state where the kernel requires it. FP64 reverse adjoints are retained as a diagnostic experiment record and are excluded from formal readiness.

## Readiness gates

Each candidate must pass the same gates in order. It needs a small-shape reference and gradient check, BF16 multi-head/value-tile and long-sequence checks, a warmed H20 fwd+bwd benchmark with no dense fallback, and a short finite-loss training smoke. Only then can it enter the aligned 250M-token screening matrix.

