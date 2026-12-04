# D3 Exact Projected Routing Status

The D2 compact transition forward path passed the direct NiceData H20 check and
warmed benchmark at BF16 input with FP32 transition accumulation. The measured
path uses the Triton transition and selected-state kernels, then recomputes the
PyTorch reference graph for backward.

The D3 fused backward gate is explicitly `false`. The reference backward
gradient comparison is retained as evidence for the fixed-route reference
graph, and is not evidence for a Triton gradient kernel. D3 is closed at this
gate with no long training and no 1B-token run.

The authoritative raw record is `raw_results.json`. D2 compiler and
infrastructure failures remain under the referenced D2 run and are excluded
from correctness.
