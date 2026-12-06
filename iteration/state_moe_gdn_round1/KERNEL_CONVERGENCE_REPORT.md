# Kernel Convergence Report

## Shared S core milestone

The shared fixed-route ABI now has `SequencePlan`, `WritePlan`, `ReadPlan`, and
`WorkspacePlan` in `fla/ops/state_moe/sparse_plan.py`. `WritePlan` contains
stable real-write event order, stream offsets, compact chunk boundaries, event
rank, and event-to-owner mapping. `ReadPlan` contains fixed selected IDs,
latest causal ranks, initial-state `-1` sentinels, owner-major tasks, inverse
edge mapping, and the original continuous `read_weight` tensor.

`fla/ops/state_moe/sparse_readout.py` provides owner-major fixed-route forward
and an analytic VJP covering query, event key, event correction, cumulative
decay, chunk-entry state, initial state, and read weights. The readout does not
insert read events into WY/UT. `write_only_core.py` calls the official FLA
write-only WY/UT forward on CUDA and an independent CPU recurrence oracle.

The existing static write-only entry consumes this shared ABI. Its raw-input
transition backward is still an explicit bridge and is not a formal training
pass.

## Current validation state

- Python compilation and whitespace checks are run locally.
- CPU/H20 pytest execution requires the NiceData runtime because the local
  checkout does not have Triton installed.
- The H20 owner-readout benchmark is preserved as an explicit `not_run` raw
  record at `runs/refine_s_shared_core_owner_readout_h20_20261206/`.
- No 250M, 1B, or larger training was started by this milestone.
