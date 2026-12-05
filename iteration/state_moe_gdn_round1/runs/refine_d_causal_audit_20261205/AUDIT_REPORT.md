# D P0 Causal Audit

Date: 2026-12-05

## Result

The selected-state Triton path passed the rank=-1 prefix causality test on an
NVIDIA H20 with BF16 inputs and FP32 recurrent state.

- The supported-shape predicate was true.
- The direct selected-state test made zero calls to the reference fallback.
- The public `_use_triton_transition=True` path entered the Triton transition function once with a supported shape.
- The selected expert had `read_to_write_rank == -1` for all six prefix positions.
- Changing the first future write changed the future output by `0.625`, while prefix output, selected IDs, and selected weights stayed unchanged.

## Forward/backward selected IDs

The captured forward and custom-backward route IDs were exactly equal. Selected
weights also matched with maximum absolute difference `0.0`, and all backward
gradients were finite.

The custom autograd context does not save selected IDs explicitly. It saves the
inputs and recomputes the reference route in backward. This audit therefore
records `RECOMPUTED_NOT_SAVED`, with deterministic forward/backward equality
verified for the tested inputs. The result does not establish explicit ID
snapshot semantics for mutation or nondeterministic routing.

## Evidence

- [raw_results.json](./raw_results.json)
- [COMMAND.txt](./COMMAND.txt)
- [SOURCE_SHA256SUMS.txt](./SOURCE_SHA256SUMS.txt)
- [audit_d_p0.py](./audit_d_p0.py)

No public source file was changed by this audit. Existing uncommitted source
changes were included in the audited `exact.py` snapshot and are identified by
its SHA-256.
