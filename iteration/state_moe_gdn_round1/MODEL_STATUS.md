# Round 1 model implementation status

This table tracks formal BF16 training readiness. The existing compact recurrent operator remains a correctness and decode prototype while chunkwise candidates are developed.

| Model | Code | Triton forward | Triton backward | BF16 correctness | H20 performance | Formal training | Agent | Current blocker | Next step |
|---|---|---|---|---|---|---|---|---|---|
| G ordinary GDN | partial | official FLA path | official FLA path | baseline control passed | H20 control measured | smoke passed | G | 340M control needs aligned multi-GPU schedule | finalize manifest and 250M run |
| M shared MoM | pending | pending | pending | pending | pending | pending | M | candidate implementation not integrated | add shared-transition candidate |
| S independent static | bring-up recurrent prototype | compact recurrent prototype | formal FP32-accumulation path unstable at deep stack | small-shape passed | operator-only measured | not ready for formal training | S | current path uses long event recurrence | replace with chunk checkpoints/WY backward |
| B boundary dynamic | correctness path integrated | PyTorch checkpoint path | PyTorch recompute path | small-shape/BF16 checks reported by Agent B | pending H20 benchmark | not ready for formal training | B | no fused Triton kernel yet | migrate checkpoint path to chunkwise Triton and benchmark |
| D exact projected | pending | pending | pending | pending | pending | pending | D | candidate implementation not integrated | implement transition-first exact route |
| T audit | active | audit | audit | audit | audit | audit | T | independent evidence pending | report math, BF16 and race findings |

## Formal precision rule

Formal model training and benchmark results use BF16 inputs and outputs with FP32 accumulation, gate arithmetic, decay accumulation, and optimizer state where the kernel requires it. FP64 reverse adjoints are retained as a diagnostic experiment record and are excluded from formal readiness.

## Readiness gates

Each candidate must pass the same gates in order. It needs a small-shape reference and gradient check, BF16 multi-head/value-tile and long-sequence checks, a warmed H20 fwd+bwd benchmark with no dense fallback, and a short finite-loss training smoke. Only then can it enter the aligned 250M-token screening matrix.

