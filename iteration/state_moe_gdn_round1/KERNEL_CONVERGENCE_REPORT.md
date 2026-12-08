# Kernel Convergence Report

## Shared S core milestone

The shared fixed-route ABI now has `SequencePlan`, `WritePlan`, `ReadPlan`, and
`WorkspacePlan` in `fla/ops/state_moe/sparse_plan.py`. `WritePlan` contains
stable real-write event order, stream offsets, compact chunk boundaries, event
rank, and event-to-owner mapping. `ReadPlan` contains fixed selected IDs,
latest causal ranks, initial-state `-1` sentinels, owner-major tasks, inverse
edge mapping, and the original continuous `read_weight` tensor.

Commit `c34360d7` fixes `WritePlan` chunk geometry for multi-batch expert
streams by using `stream_offsets[:-1]` as chunk starts. A B2/E4/nondivisible
chunk gate now checks stream counts, chunk count, and terminal offsets.

`fla/ops/state_moe/sparse_readout.py` provides owner-major fixed-route forward
and an analytic VJP covering query, event key, event correction, cumulative
decay, chunk-entry state, initial state, and read weights. The readout does not
insert read events into WY/UT. `write_only_core.py` calls the official FLA
write-only WY/UT forward on CUDA and an independent CPU recurrence oracle.

The existing static write-only entry consumes this shared ABI. Its CPU raw-input
transition backward remains an explicit oracle, while the source now contains
an explicit BF16 FLA WY/UT CUDA adapter. The adapter remains pending current-
source H20 correctness and performance gates.

`write_only_core.py` exposes `fixed_route_write_backward_bridge`, which
composes the fixed-route sparse-readout VJP with either the CPU compact
transition oracle or the explicit FLA WY/UT CUDA adapter. Unsupported CUDA
shapes raise instead of silently falling back.

The transition backend contract now exposes explicit `cpu_reference` and
`triton` paths. A Triton request reports a machine-readable shape status and
dispatches only admitted CUDA shapes to the FLA WY/UT adapter. The CPU contract
raw record is
`runs/refine_transition_adjoint_backend_contract_20261206/raw_results.json`.

## S owner-major query-tile convergence update

The owner-major task contract had a real metadata defect. `ReadPlan` sorted
sentinel edges after real owners while `owner_offsets` interpreted the
sentinel bucket as the first range. Commit `9f509980` makes the sentinel
bucket first, so every owner range is contiguous and agrees with
`task_owner_chunk`. The regression assertion is in
`tests/ops/test_state_moe_sparse_core.py`.

The corrected BF16 H20 owner-query-tile forward matches the per-edge path on
normalized H8/K64/V128 inputs. T512, T2048, and T4096 edge relative RMS are
`7.75e-8`, `8.55e-8`, and `8.62e-8`, with finite outputs. The tiled P50 is
`0.304 ms`, `0.683 ms`, and `1.111 ms`, compared with `0.986 ms`, `3.551 ms`,
and `6.983 ms` for the per-edge kernel. Raw records are under
`runs/refine_s_owner_query_tiles_v2_h20_20261208_fixed_t512/`,
`runs/refine_s_owner_query_tiles_v2_h20_20261208_fixed_t2048/`, and
`runs/refine_s_owner_query_tiles_v2_h20_20261208_fixed_t4096/`.

The owner-major VJP now performs real-write query-tile reductions with direct
atomic accumulation into `dQ`, compact event gradients, chunk-entry State
gradients, and read-weight gradients. The fused BV64 H20 production gate
passes with finite gradients, P50 `13.573 ms`, peak allocated memory
`1.666 GiB`, output RMS `1.48e-5`, and final-State RMS `2.07e-4`. The
independent component parity gate passes all seven gradients, with maximum
relative RMS `2.2e-5`. Raw records are under
`runs/refine_s_production_owner_vjp_h20_20261208_r8/` and
`runs/refine_s_owner_vjp_parity_h20_20261208_r7/`.

The query-tile forward and VJP remain explicit candidates because the short
operator gain has not transferred to the full model. The current metadata-
fixed S per-edge baseline has P50 `9.034 s` and `14,509.5` global tokens/s
on the aligned 8xH20 smoke. Forward-only owner tiles reach `10.044 s` and
`13,049.2` tokens/s. Owner-tile forward plus VJP reaches `11.680 s` and
`11,221.5` tokens/s, while reducing peak allocation to `5.535 GiB`. These
full-model candidate records are retained as slow-candidate evidence, and
the formal default remains the compatible per-edge path until launch and
cross-layer reduction costs are removed. Raw records are under
`runs/refine_s_aligned_full_model_baseline_h20_20261208_r2/`,
`runs/refine_s_aligned_full_model_owner_tile_h20_20261208/`, and
`runs/refine_s_aligned_full_model_owner_vjp_h20_20261208/`.

After moving the VJP to a single fused `BV=64` owner/value-tile kernel, the
exact owner-tile full-model candidate reaches P50 `7.631 s`, P90 `8.642 s`,
and `17,176.4` global tokens/s with `5.534 GiB` allocated. This improves the
current metadata-fixed baseline by about 18%, while remaining below the G64
efficiency target. Raw evidence is in
`runs/refine_s_aligned_full_model_exact_fused_h20_20261208/`.

The warmup-3, measure-7 contract with runtime `TILE_COUNT` reports P50
`7.730 s`, P90 `13.441 s`, and `16,956.2` global tokens/s with `8.012 GiB`
allocated. Samples rise from `4.748 s` to `15.170 s`, so the candidate has
an unresolved step-tail variance and is not a stable formal throughput result.
Raw evidence is in
`runs/refine_s_aligned_full_model_exact_runtime_h20_20261208_stable/`.

A query-tile32 sweep is slower and has worse tail variance, with P50 `15.629 s`,
P90 `28.132 s`, and samples rising from `10.785 s` to `29.694 s`. It is
rejected as a tuning direction. Raw evidence is in
`runs/refine_s_aligned_full_model_exact_tile32_h20_20261208_stable/`.

## Current validation state

- Python compilation and whitespace checks are run locally.
- CPU/H20 pytest execution requires the NiceData runtime because the local
  checkout does not have Triton installed.
- The H20 owner-readout benchmark is preserved as an explicit `not_run` raw
  record at `runs/refine_s_shared_core_owner_readout_h20_20261206/`.
- Three later H20 attempts are preserved under `runs/refine_s_shared_core_owner_readout_h20_20261206_r3/`. They failed before kernel execution because of the stale mixed runtime and then Pod network isolation. No H20 shared-core timing or parity number is accepted from those attempts.
- A current-source verifier for commit `4c4e67df` also failed before source upload because the Pod could not reach github.com:443. Its raw evidence is in `runs/refine_runtime_verifier_source_sync_20261207/`.
- No 250M, 1B, or larger training was started by this milestone.

## B write-first boundary-index milestone

`fla/ops/state_moe/boundary_index_only.py` now contains
`boundary_index_only_scan_write_first`. The path builds one stable compact
write stream, obtains official FLA WY/UT `H` and actual `U` intermediates once
at full `dv=128`, maps each pre-write refresh boundary to its actual compact
rank with device-side composite-key `searchsorted`, and extracts only the
`r=4` boundary `Z` columns from the containing chunk. The extraction kernel
replays only the preceding local write rows in that chunk. It creates zero
probe rows and does not run a second full GDN solve. Empty streams use the
nonzero initial state, and the plan retains stream counts, owner rows, compact
chunk base, local rank, and boundary rank for a future transition VJP.

`boundary_index_write_first_adjoint` is a composable rank/owner adapter only.
It returns the boundary gradient with actual stream, chunk, and local rank.
The dK/dG/dU compact transition VJP is still missing, so this path is
explicitly inference-only and is not a formal training pass.

Local `py_compile` and whitespace checks passed. Local pytest cannot import
Triton. Seven bounded H20 gate attempts were preserved under
`runs/refine_b_kernel_convergence_write_first_20261207/raw_results.json`.
They all stopped before kernel execution because the attached Pod exposes an
incompatible mixed `fla` runtime. The observed failures include stale
`/workspace/fla` backend imports, a missing root package `__version__`, and a
runtime `fla.ops.utils.op` missing `unflatten_program_id`. No T4096/T8192
H20 timing or correctness number is claimed from these attempts.

## M1 and control evidence

M1 strict Write-1=Read-1 now has a dedicated official-FLA varlen path in
`fla/ops/state_moe/mom_m1.py`. The H20 raw record reports B1/T4096 operator
P50 `6.285 ms`, B2/T4096 P50 `7.636 ms`, a layer P50 of `11.60 ms`, and a
single-GPU full-model P50 of `0.1989 s` without optimizer or DDP. The path
has exactly T write rows, T read edges, zero padded rows, and passed the
singleton parity, plan, causal, and continuous write-gate checks. This is not
an aligned 8-GPU end-to-end ratio.

Commit `50aade02` moves M1 GPU write-key materialization into a Triton
metadata kernel before the stable sort. CPU keeps the independent stable-sort
reference, and the plan records which metadata backend produced the route.

The local CPU metadata gate for current source SHA `691a6d13` covers B>1,
empty streams, stable inverse mapping, and int32 `cu_seqlens`. Its raw record
is `runs/refine_m1_cpu_metadata_20261207/raw_results.json`.

The current G64 control remains the warmed 8x H20 P50 `0.506457 s` and
`258801.68` global tokens/s. Its historical 250M checkpoint can be parsed,
but a current-source 1,048,576-token validation is blocked by the old
16-process harness and incompatible checkpoint key namespace. That provenance
failure is preserved in the G raw record.

The repository also retains an earlier source-backed S GPU-native H20 gate at
`runs/s_static_gpu_native_h20_bf16_t512/raw_results.json`. Under code SHA
`249b57d3`, 12 BF16 tests passed, T512 forward P50 was `1.652 ms`, fwd+bwd
P50 was `3.904 ms`, and peak allocation was `0.041 GiB`. This is T512
operator evidence for the older S path, not current shared-core or 340M
end-to-end evidence.

The source-backed reference inventory is in `REFERENCE_PORT_MAP.md`. The
SSE supplemental, SDM Python hot paths, PHBA owner metadata, and FLA GDN call
chain are mapped there. SDM CUDA thread-level details remain explicitly
unverified, and no restricted source was copied into this repository.

D now has a `CompactTransitionAdjointBridge` that groups sparse selected-state
cotangents by original write owner and routes `rank=-1` reads into initial
state gradients. Its unit gate passes, but the bridge intentionally leaves
`dK/dV/d_log_decay/d_beta/d_write_gate` unset until the compact WY/UT VJP is
connected. This is a composition milestone, not a formal D backward gate.

The D H20 convergence attempts are preserved in
`runs/refine_d_kernel_convergence_20261206/raw_results.json`. The attached
Pod loaded an older mixed FLA tree and one run used pre-fix D code, so no
current-source D H20 timing or backward result is accepted from those jobs.

The shared core also contains `transition_adjoint.py`, an independent
CPU/FP32 reverse recurrence that consumes sparse readout `dU/dH/dG` and final
State cotangents and returns raw compact `dK/dV/dG/dBeta` plus initial-State
gradients. The source and test cover dY, dFinal, combined cotangents, empty
experts, nondivisible chunks, multi-head and rank=-1. The source-connected
CUDA path uses official `chunk_gated_delta_rule_fwd_intra`, `fwd_h`,
`bwd_dhu`, `bwd_wy_dqkg`, and `chunk_gate_cumsum_bwd`, with an explicit
per-chunk `dht_chunks` seed extension. Its execution raw record is
`runs/refine_shared_transition_adjoint_cpu_20261206/raw_results.json`. The
compact H20 BF16 correctness and parity gates pass for the tested geometry.
Full fixed-route sparse-readout parity, layer performance, and model
integration remain open.

## Formal path audit

- M1 uses the official FLA varlen forward/backward path and records whether
  route-key metadata came from the Triton write-key kernel or the CPU stable
  sort reference.
- S write-only and B write-first entries raise an explicit inference-only
  error when gradients are enabled.
- D transition-first requests reject unsupported Triton shapes instead of
  entering the Python reference recurrence. The independent reference entry
  remains explicit through its separate flag.
- CPU transition adjoint and sparse-readout VJP modules remain test oracles
  and ABI bridges. The source-connected CUDA adapter has passed the compact
  current-source H20 gate and remains excluded from formal training acceptance
  until full sparse-readout parity and model integration pass.
- The existing `fla/ops/state_moe/recurrent.py` Triton backward was reviewed
  and remains a decode/correctness prototype. Its reverse loop reconstructs
  previous State with subtraction and division by decay, so it is rejected as
  the formal training backward under the current convergence contract.

## Explicit transition-adjoint backend contract

`transition_adjoint.py` exposes an explicit `backend` argument with
`"cpu_reference"` and `"triton"` values. The default remains the independent
CPU/FP32 oracle for compatibility. The Triton request path performs a strict
admission check for CUDA, BF16 event/state I/O, H2/H8, `dk=64`, `dv=128`, and
compact chunk sizes 32/64, then uses the FLA WY/UT adapter. The adapter seeds
the official `dhu` reverse scan with compact `d_event_v_new`, final-state
cotangents, and per-chunk `d_chunk_state`, and adds direct event-key and
cumulative-gate cotangents at their corresponding output stages. CUDA callers
therefore cannot silently execute the CPU reference.

The contract gate and `py_compile` evidence are in
`runs/refine_transition_adjoint_backend_contract_20261206/raw_results.json`.
The CPU reference remains passing. The current formal status is
`SOURCE_CONNECTED_H20_COMPACT_VJP_PENDING_FULL_INTEGRATION`. This is a compact
transition milestone, not BF16 production-backward acceptance.

## Transition VJP audit correction

The first source-connected draft of the per-chunk seed loaded `dht_chunks` as
V-major for both state layouts. The correction in the follow-up source keeps
the official K-major and V-major address branches aligned, validates the
`[B, NT, HV, K, V]` or `[B, NT, HV, V, K]` shape, and checks that
`WritePlan.num_chunks` equals the FLA varlen chunk table length. This correction
is recorded before any H20 production claim.

The compact readout ABI defines `d_event_v_new` as the cotangent of the
ungated `fwd_h.v_new` buffer. The owner-major readout already multiplies each
event contribution by its local `exp2(end_g - event_g)` factor, so the seed can
enter the official `bwd_dhu` `dv` input. Its state-path contribution then flows
through `bwd_wy_dqkg`, including the WY/UT triangular dependencies. The compact
current-source H20 gate now covers nonconstant decay, cross-chunk seeds, empty
experts, and nondivisible varlen streams. Full sparse-readout gradient parity
and D layer integration remain required.

The local-source overlay transfer to NiceData is independently recorded in
`runs/refine_source_overlay_sync_20261207/raw_results.json`. Three current
source files were written under an isolated `/data` directory, their SHA-256
digests matched the local checkout, and remote Python compilation passed. This
workflow keeps Git operations local while allowing current source to reach the
Pod without Pod-side GitHub access.

For the complete checkout, a local Git bundle was transferred over the SSH
bridge and cloned into the shared Ceph path
`/mnt/cephfs/akseli/flash-linear-attention-state-moe-round1`. The Pod saw the
same branch and SHA, and the import and H20 VJP jobs succeeded. The bridge
record is `runs/refine_ceph_git_bridge_20261206/raw_results.json`. The original
`/data/workspace/GSA2` checkout was left untouched.

## Current-source H20 transition VJP gate

The first current-source H20 execution completed from the Ceph checkout at
source SHA `6b2265b04aa7927d0337569e57afd73d90eb6099`. It used BF16 event/state
I/O with `H=8`, `K=64`, `V=128`, chunk size 32, two dense rows of length 96,
four experts, four empty streams, and four nondivisible streams. The official
FLA intra-chunk WY/UT forward, chunk-state forward, `dhu` backward, WY/UT
backward, and reverse gate-prefix path all executed. Every returned gradient
was finite.

The raw gate reports cold compilation plus first-use time `55.832 s`, warmed
P50 `1.226 ms`, and peak allocated memory `0.266 GiB` on an NVIDIA H20. This
is a compact transition-VJP gate. Full fixed-route sparse-readout gradient
parity, write-gate parameterization, D layer integration, and aligned 340M
end-to-end training remain separate acceptance gates.

The first combined BF16-versus-CPU parity measurement was deliberately
rejected as diagnostic evidence because it was captured before two corrections.
The mode-split rerun after source SHA `b7ecd77d` covers final-state, chunk-entry
state, and `fwd_h.v_new` cotangents. The chunk-entry fix reduced relative RMS
to `0.38%–0.61%` for `dK/dV/dBeta/dInitial`, and the natural-log decay fix
reduced state-path `dG` to `1.16%` for final-state seeds and `2.66%` for
`v_new` seeds. Other mode-split gradients remain around `0.5%–1.0%`. The
result is a diagnostic mode-split gate. Raw evidence is in
`runs/refine_transition_parity_modes_h20_20261206_r4/raw_results.json`.

The subsequent full combined cotangent run at source SHA `b7ecd77d` also
passed. Relative RMS was `0.80%` for `dK`, `0.54%` for `dV`, `0.98%` for
`dG`, `0.70%` for `dBeta`, and `0.59%` for `dInitial`, with finite outputs.
This closes the compact transition VJP parity diagnostic for the tested
geometry. The full D layer, write-gate parameter chain, and 340M end-to-end
training remain separate acceptance gates. Raw evidence is in
`runs/refine_transition_parity_h20_20261206/raw_results.json`.

A follow-up current-source H20 composition gate ran the write-only FLA forward,
owner-major sparse readout, analytic readout VJP, and compact transition VJP
with the same BF16 geometry. It covered 384 read edges, split evenly between
`rank=-1` initial-state reads and nonnegative written-state reads. The readout
produced a nonzero chunk-state cotangent RMS of `0.2371`, and the composed
transition path returned finite gradients. Warmed composition P50 was
`9.031 ms` with `0.497 GiB` peak allocation. Raw evidence is in
`runs/refine_readout_transition_h20_20261206_r2/raw_results.json`.

The same composition gate reran after the chunk-entry and gate-convention
fixes at source SHA `b7ecd77d`. It retained the 192/192 initial-versus-written
route coverage, nonzero `d_chunk_state` RMS `0.2371`, finite outputs, warmed
P50 `8.948 ms`, and peak allocation `0.497 GiB`. The corrected raw record is
`runs/refine_readout_transition_h20_20261206_b7/raw_results.json`.

The shared adapter now accepts the continuous write gate separately from raw
beta, uses effective beta in the official WY/UT forward/backward, and splits
the result into `dBeta` and `dWriteGate`. The CPU autograd split gate passes.
The H20 gate at source SHA `d4c642d8` returns finite gradients with relative
RMS about `0.7%–1.6%` across transition inputs, including `dWriteGate` at
`0.99%`. Raw evidence is in
`runs/refine_transition_gate_h20_20261206/raw_results.json`.

`write_only_core.py` now exposes `fixed_route_write_readout`, an explicit
autograd entry point that runs official compact write forward, owner-major
sparse readout, and the shared transition VJP in one graph. The H20 gate at
source SHA `c5903f0a` covers 192 initial-state and 192 written-state reads,
finite gradients including `dWriteGate`, warmed P50 `7.178 ms`, and peak
allocation `0.490 GiB`. Raw evidence is in
`runs/refine_fixed_route_autograd_h20_20261206/raw_results.json`.

The exact module now exposes `exact_projected_state_routing_fixed_route`,
which maps exact route IDs to shared plans and invokes the fixed-route
official compact write/read autograd bridge. Its current-source H20 gate at
SHA `212eb866` covers the same initial/written route split, finite gradients,
warmed P50 `9.393 ms`, and peak allocation `0.489 GiB`. This validates the
exact fixed-route entry, while dynamic projected-state route selection and
full D layer integration remain open. Raw evidence is in
`runs/refine_exact_fixed_route_h20_20261207_r4/raw_results.json`.

The dynamic exact shared bridge now keeps differentiable exact route selection
and sends its selected IDs and weights into the shared official compact
autograd entry. The current-source H20 gate at SHA `1bc125d4` covers 192 write
events, 186 written reads, 6 initial reads, finite route/model gradients, and
`0.954 GiB` peak allocation. The route-score forward is still the reference
transition path, so fused route-score efficiency and full D layer integration
remain open. Raw evidence is in
`runs/refine_exact_shared_route_h20_20261207/raw_results.json`.

The Triton route-metadata backend now reuses compact transition forward for
route selection before entering the shared official bridge. Its H20 partial
gate at SHA `db59c7dc` completes in `815 ms` with `0.304 GiB` peak allocation
and finite transition-input gradients. Route-score inputs remain explicitly
unconnected because metadata selection is currently generated under `no_grad`.
Raw evidence is in
`runs/refine_exact_shared_route_triton_h20_20261207_r2/raw_results.json`.

The `triton_scores` route mode now recomputes selected-score softmax from the
Triton selected-state buffer under differentiable PyTorch score operations.
The H20 partial gate at SHA `bbd51f71` connects q/address/index-projection/
gamma route-score gradients, with `1.65 s` elapsed time and `0.352 GiB` peak
allocation. State-dependent route gradients remain detached from the Triton
transition output. Raw evidence is in
`runs/refine_exact_shared_route_triton_scores_h20_20261207_r2/raw_results.json`.

The follow-up source SHA `c7a0dc58` adds selected-state reference
recomputation only for route-score backward. The H20 gate connects q/k/v,
decay, beta, address, index projection, and gamma gradients, with finite
outputs and `0.635 GiB` peak allocation. This closes route-gradient coverage
for the current bridge while retaining an explicit performance limitation in
score backward. Raw evidence is in
`runs/refine_exact_shared_route_triton_scores_h20_20261207_r7/raw_results.json`.

The selected-state VJP is now vectorized over owner-major tasks and supports
CUDA tensors. Its H20 smoke at source SHA `9f098388` covers 192 compact events,
8 chunks, and 192 initial-state reads with finite outputs in `170 ms`. This
removes the Python task loop from the route-state cotangent helper. Raw
evidence is in `runs/refine_selected_state_vjp_h20_20261207/raw_results.json`.

The exact original entry now uses the production shared backward when
`_use_triton_transition=True`. Its current-source H20 gate at SHA `c455e505`
executes exact Triton forward, selected-state VJP, and shared compact
transition VJP with finite gradients and `0.665 GiB` peak allocation. The
tested T96 path takes `16.6 s`, so exact correctness is closed for this gate
while route-state recomputation remains the primary efficiency target. Raw
evidence is in
`runs/refine_exact_original_triton_h20_20261207_r2/raw_results.json`.

The exact original backward now saves the selected-state buffer from forward
and consumes it directly in the vectorized selected-state VJP. The corrected
H20 gate at SHA `fcc61276` reduces T96 elapsed time from `16.6 s` to `0.813 s`,
with finite gradients and `0.694 GiB` peak allocation. This removes the
duplicate selected-state transition scan from the hot backward path. Raw
evidence is in
`runs/refine_exact_original_triton_h20_20261207_r4b/raw_results.json`.

The current exact original production path also completed a T4096 single-GPU
H20 BF16 backward benchmark. Warmed median was `1.231 s`, or `3,327 tokens/s`,
with `4.66 GiB` peak allocated memory and a compact-state history reduction
ratio of `6.4`. Cold compilation/first-use was `115.95 s`, separated from the
steady measurement. This is a single-GPU candidate benchmark and not the
aligned 340M full-model gate. Raw evidence is in
`runs/refine_exact_t4096_h20_benchmark/raw_results.json`.

## Current-state refresh at source `f99ac728`

The historical sections above retain their original milestone snapshots. The
current convergence evidence is recorded in the Refinement ledgers and the
following raw runs.

- M1 current aligned H20 evidence is in `runs/refine_m1_metadata_opt_h20_20261207/`. The strict varlen path passes its CPU metadata and H20 profile gates. The metadata-only optimization does not produce an accepted full-model speed gain.
- D buffered aligned full-model evidence is in `runs/refine_d_aligned_full_model_h20_20261207_r5/`. Reentrant layer checkpointing makes the 24-layer BF16 path runnable at 8xH20, with P50 `128.557 s` and `8.726 GiB` allocated.
- D fused selected-state readout is in `runs/refine_d_fused_readout_h20_20261207/` and `runs/refine_d_fused_readout_full_model_h20_20261207/`. H20 parity, D2 parity, and causal gates pass. The fused path lowers layer memory to `2.765 GiB` and full-model memory to `6.748 GiB`, while P50 is `1.287741 s` at layer scope and `132.883 s` at full-model scope. It remains a memory optimization with a measured speed regression.
- D route-health evidence is in `runs/refine_d_route_health_h20_20261207/`. The one-step diagnostic shows high write E_eff but weak read/write overlap and a near-zero dynamic/static score ratio, so route evolution remains open.
- CPU timing remains reference-only. All performance claims above use H20 warmed records with the BF16/FP32 accumulation contract.
