# Round 1 model implementation status

This table tracks formal BF16 training readiness. S/B/D now share an aligned backbone contract gate. The existing compact recurrent operator remains a correctness and decode prototype while chunkwise candidates are developed.

| Model | Code | Triton forward | Triton backward | BF16 correctness | H20 performance | Formal training | Agent | Current blocker | Next step |
|---|---|---|---|---|---|---|---|---|---|
| G ordinary GDN | complete | official FLA path | official FLA path | baseline control passed | 32-GPU control passed | formal 250M point completed | G | hold at 250M while S/B/D candidate gates are completed | compare G/M at equal tokens |
| M shared MoM | correctness path integrated | official GDN chunkwise delegation | official GDN backward delegation | H20 BF16 bring-up passed | 32-GPU screening completed | formal 250M point completed | M | formal quality is slightly below G at this point; hold extension decision until S/B/D gate review | compare G/M at equal tokens |
| S independent static | integrated with aligned StateMoEBackbone | Triton route-key kernel plus official GDN chunkwise transition | official GDN transition backward plus autograd route path | aligned layer gate, 50-step smoke, and aligned 250M point passed | aligned 250M 7,810 tok/s/GPU cumulative, 12.06 GiB, train CE 3.1952, validation CE 3.5462; operator 140,049 tok/s at T=512 | early 250M point completed, 1B pending | S | device sort remains a bottleneck; route diagnostics now passed; validation is single-seed 32768-token sample | add route diagnostics and decide whether S enters next screening stage |
| B boundary dynamic | GPU-native compact metadata integrated; fixed-route and B3 dynamic full-sequence dispatch added | official FLA GDN WY/UT transition; write-only boundary scan plus full sparse read | B3 CPU/H20 operator gates and aligned 50-step full-model smoke passed | aligned smoke 1,060 tok/s/GPU, 20.05 GiB, train CE 6.6378, validation CE 6.6730; T8192 operator 51,404 tok/s | not ready for formal training | B | write-routing collapse in some aligned layers, min active experts 1; fused-scan gate pending | repair/diagnose write routing before B 250M |
| D exact projected | transition-first path plus compact metadata integrated; streamed projected State history; D2 Triton transition forward added | Triton compact transition forward with reference backward; selected-state readout | custom recompute backward; fused Triton backward pending | D2 two-chunk BF16 H20 correctness passed; output/state/grad finite; reference gradient max error 7.45e-9 | D2 Triton-forward/reference-backward 685 tok/s at T=512, 1.335 GiB; PyTorch path 521 tok/s; state history reduction 6.4x | not ready for formal training | D | Triton forward gate passed, fused Triton backward gate false | implement and validate fused backward over compact checkpoints |
| T audit | complete | audit complete | audit complete | H20 causal/race evidence passed | benchmark audit complete | audit only | T | fixed dread_weight race in main | rerun integrated regression |

## Shared aligned backbone gate

S/B/D aligned mode passes the clean-source BF16 H20 layer gate after the shared `StateMoEBackbone` refactor. The gate covers q/k/v projection, ShortConv, FP32 decay/beta, output norm/gate, residual scale, and finite backward gradients. Route operator correctness and formal 340M training remain separate gates.

## Formal precision rule

Formal model training and benchmark results use BF16 inputs and outputs with FP32 accumulation, gate arithmetic, decay accumulation, and optimizer state where the kernel requires it. FP64 reverse adjoints are retained as a diagnostic experiment record and are excluded from formal readiness.

## Readiness gates

Each candidate must pass the same gates in order. It needs a small-shape reference and gradient check, BF16 multi-head/value-tile and long-sequence checks, a warmed H20 fwd+bwd benchmark with no dense fallback, and a short finite-loss training smoke. Only then can it enter the aligned 250M-token screening matrix.

