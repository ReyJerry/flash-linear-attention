# Round1 Kernel Convergence Reference Port Map

## Audit snapshot

研究 checkout 是 `https://github.com/ReyJerry/flash-linear-attention` 的 `research/state_moe_gdn_round1`。本次审计起始 HEAD 为 `1ea0a8514c9b9b5ed44c1d6eb3406fffef34d90b`，提交时间为 `2026-12-06T12:44:26+08:00`，提交说明为 `record kernel convergence contract`。当前工作树另有未提交的 State MoE shared-core、B、G profiling 和 raw-run 改动。本次文档只追加审计内容，不把这些改动放进本文档提交。已有质量和实验汇总见 `iteration/state_moe_gdn_round1/REFINEMENT_REPORT.md`。

七份指导 MD 和新版 Goal 已完整读取。文件 SHA-256 如下。

| 文件 | SHA-256 |
|---|---|
| `/Users/lrj/Downloads/GOAL.md` | `eb0d4d453940ef3f46ce2c38a9d7b84fe5697a8c9362d7f483cbac8d1857fa8e` |
| `/Users/lrj/Downloads/ARCHITECTURE_AND_TRITON.md` | `1250d6712cdcf7628c17aff72962113830da70aa7eb31d7371dba9d10629112d` |
| `/Users/lrj/Downloads/TRAINING_AND_DECISION.md` | `a8a3d5cb96e4f4b6daedbe266c5d664889177137b76d025f29439ee84192f61d` |
| `/Users/lrj/Downloads/ROUND1_REFINEMENT_ARCHITECTURE.md` | `54841634dbb69a9206a236673fb6d7c68fa2b46085ccab4aab0db2221f0ca863` |
| `/Users/lrj/Downloads/ROUND1_REFINEMENT_VALIDATION.md` | `85cdfdef8afbe8169e2b0677671b29b698c81c97eee2bef02cb69e307d9e5880` |
| `/Users/lrj/Downloads/ROUND1_KERNEL_REFERENCE_GUIDE.md` | `1320913457b6cfd5389f6096f42569e719c4b61abd1c44a69bcaed7ce354f070` |
| `/Users/lrj/Downloads/ROUND1_KERNEL_EXECUTION.md` | `d3263a7c9c858958bf386b7b681c9aa08c3cfbcaed035d803f7710aa11121cb7` |
| `/Users/lrj/Downloads/ROUND1_KERNEL_CONVERGENCE_GOAL.md` | `5bc15b63f1ef2682cf29ece92b9f6628107f3f0f11bcb897272b9b930c1d598a` |

`iteration/state_moe_gdn_round1/KERNEL_CONVERGENCE_REPORT.md` 未修改。

This map records the external source reading used for the shared S/State MoE
core.  The implementation in this repository is an independent MIT-compatible
implementation.  No SDM source or SSE supplemental source was copied into the
repository.

## Source versions and licenses

| Reference | Source revision or artifact | License | Use in this work |
|---|---|---|---|
| FLA GDN in the research checkout | current branch at integration time, see the run `source_sha` | MIT | Directly reused official `chunk_local_cumsum`, `chunk_gated_delta_rule_fwd_intra`, and `chunk_gated_delta_rule_fwd_h` APIs for the write-only transition |
| SSE supplemental | `sse_supplemental.zip`, SHA-256 `bcb8de54fca9a0f710e0ce56147a4b239eb1993d4db7d2a8238bb24c63ecfad8` | Supplemental license not asserted here | Read for route masking, stable partition, inverse mapping, and varlen organization. No code copied |
| SSE paper | arXiv `2507.16577v2` | arXiv perpetual non-exclusive license | Algorithm 1 masking and Algorithm 2 varlen dispatch read from the HTML source. Mathematical and organizational reference only |
| Sparse Delta Memory | `deffa360e72092307f87d290fa806e9fa4f5be35` | CC BY-NC 4.0 | Read `wy_solve.py`, `forward.py`, `phase2_kernels.py`, `backward.py`, `movers.py`, `memory_ops.py`, and `layer.py`. Independent WY/owner design only. No source copied |
| PHBA | `3c30a97e1179b185c4fb39daa26821e9e4aad102` | MIT | Read `plans.py`, `metadata.py`, `parallel.py`, `chunk_bwd.py`, `prefix.py`, `routing.py`, and `chunk.py`. Compatible metadata and owner-queue ideas adapted independently |

## Port decisions

| Reference path and functions | Observed contract | State MoE adaptation | Status |
|---|---|---|---|
| SSE `mask_optimize_kernel.py`, `SoftmaxAndMask`, `modeling_sse_h.py` `idx_compute_false`, `gather_compute_false`, `sse_linear_attention_varlen` | Shared QKV can be partitioned by route, processed in parallel, and restored through an inverse map. Short streams may use masking, long streams should use varlen | `WritePlan` keeps one stable `(document, expert, time)` stream with exactly real writes. Read rows never enter the transition. | Implemented as independent metadata, no SSE source copied |
| SSE paper Appendix B Algorithm 1 | Replicate and mask QKV for short per-partition streams | Retained only as a short-stream diagnostic option. It is excluded from the production write-only path because it creates E-shaped activation work. | Documented, rejected as formal T4096 path |
| SSE paper Appendix B Algorithm 2 | Reorder selected route rows, derive new offsets, run one varlen operator, then inverse-map outputs | `WritePlan.stream_offsets` and `ReadPlan.edge_inverse` provide the same role for fixed State MoE routes. | Implemented independently |
| SDM `wy_solve.py` `wy_solve` | Separate key-side triangular solve from value RHS and query response, with fixed tile order | Official FLA WY/UT is invoked once for compact write events. The shared ABI exposes event corrections and chunk-entry states to readout. | Implemented through FLA API |
| SDM `forward.py` `forward_steps`, `phase1_fields` | Precompute a bounded plan, stage time-major data, run the solve once, then execute per-step owners | `WritePlan` is the route geometry and `compact_write_transition` is the transition bridge. No SDM CUDA mover is used. | Implemented independently |
| SDM `backward.py` `sdm_backward`, `pa_plan` | Reverse state adjoints and read/write ownership must be explicit. Do not recover history by inverse decay | `sparse_readout_vjp` emits dQ, dK, dU, dG, dH and dInitial with fixed route IDs. Transition upstream remains a named bridge blocker. | Partial, readout VJP implemented |
| SDM `phase2_kernels.py` `_sdm_dual_matmul` | Shared dot products can serve multiple value tiles and preserve FP32 accumulation | Owner readout uses one compact event list and tiled value output. The first implementation uses a Triton task per edge and a separate query reduction. | Implemented, profile pending |
| SDM `movers.py` `make_mover_dw`, `make_mover_gds` | Every owner row has one writer or a deterministic reduction owner | Read edges are sorted by compact chunk owner. VJP uses indexed accumulation and explicit head/value-tile aggregation. | Implemented for fixed-route bridge |
| PHBA `plans.py` `SequenceLengthPlan`, `OwnerTapePlan` | Immutable sequence geometry and bounded workspace selected from host geometry | `SequencePlan` and `WorkspacePlan` own geometry and byte estimates. Route tensors remain device-native. | Implemented independently |
| PHBA `metadata.py` `canonical_rho`, `build_direct_metadata` | One canonical stable route ordering, counts, offsets, source slots and inverse data | `WritePlan` owns stable event order. `ReadPlan` derives owner tasks and `edge_inverse` from it without a second route sort. | Implemented independently |
| PHBA `parallel.py` `_edge_count`, `_edge_scatter`, `_task_counts`, `_task_scatter`, `_history_partial`, `_owner_merge` | Count/scan/scatter edges into owner-major tasks, then merge back to query order | `ReadPlan.owner_offsets`, task arrays and `edge_inverse` implement this organization for linear readout without softmax. | Implemented independently |
| PHBA `chunk_bwd.py` `direct_sparse_backward`, `build_group_metadata`, `backward_with_tape` | Fixed route backward, producer/owner separation, deterministic or explicit reduction | `sparse_readout_vjp` follows the same producer/owner split for dQ/read weights and dK/dU/dH/dG. | Implemented for readout bridge |
| PHBA `prefix.py` `chunkwise_prefix_states`, `_prefix_reverse_state_kernel` | Chunk-entry state and reverse carry are stored/recomputed without full token snapshots | `chunk_states` is the only readout state checkpoint. No per-token full State is materialized. | Implemented in shared ABI |

## Public ABI introduced in this milestone

The new shared files are `fla/ops/state_moe/sparse_plan.py`,
`fla/ops/state_moe/sparse_readout.py`, and
`fla/ops/state_moe/write_only_core.py`.  They define `SequencePlan`,
`WritePlan`, `ReadPlan`, `WorkspacePlan`, `build_state_moe_plans`,
`compact_write_transition`, `owner_major_sparse_readout`, and
`sparse_readout_vjp`.  Existing State MoE model files are not changed.  The
existing static write-only entry now consumes the shared plans and readout
bridge.  Its upstream raw-input transition backward remains explicitly
incomplete and is not labelled a production training pass.

## Source-backed reading inventory

### SSE

Paper source is `https://arxiv.org/html/2507.16577v2`, version `2507.16577v2`. Appendix B Algorithm 1 and Algorithm 2 are `paper-only`. The verified official supplemental ZIP is `https://proceedings.iclr.cc/paper_files/paper/2026/file/d3b8ce5e27b1c622d1b3da22b215e59b-Supplemental-Conference.zip` with SHA-256 `bcb8de54fca9a0f710e0ce56147a4b239eb1993d4db7d2a8238bb24c63ecfad8`. Its inventory contains exactly four files.

| File | SHA-256 | Functions read |
|---|---|---|
| `sse_h/modeling_sse_h.py` | `6cab5862d240e8685bf97028bb866fa2c1caec794d293c3289e5624578e0f3fc` | `SSEAttention.forward`, `sse_linear_attention_mask`, `sse_linear_attention_mask_ref`, `sse_linear_attention_varlen`, `idx_compute_true`, `idx_compute_false`, `gather_compute_false`, `SSEHAttentioinDecoderLayer.forward`, `SSEHModel.forward`, `SSEHForCausalLM.forward` |
| `sse_h/mask_optimize_kernel.py` | `25d927b287c29319510bb2527d42ccb491540d4c0ae9ed2d358e7143a9b55297` | `_fused_softmax_topk_fwd_kernel`, `_fused_mask_fwd_kernel`, `_fused_mask_bwd_kernel`, `SoftmaxAndMask.forward`, `SoftmaxAndMask.backward`, `torch_impl` |
| `sse_h/configuration_sse_h.py` | `e8aba9296a9f0e8cff03f0e8951992195028896cb9d1bfac57cda2d6eee3ae76` | `SSEHConfig.__init__` |
| `sse_h/__init__.py` | `0b9aef34a8b6b1343557859928d2ac739b8540cacce93bf252f2e7101751d89a` | AutoConfig and AutoModel registration |

The modeling file has an Apache-2.0 header. The other supplemental files do not include an independent license header. The archive has no CUDA or test source. Supplemental code is source-backed for the four files and is kept outside the FLA repository.

### SDM

Repository source is `https://github.com/facebookresearch/sparse-delta-memory`, fixed commit `deffa360e72092307f87d290fa806e9fa4f5be35`. A generated fixed-commit archive has SHA-256 `06d276286aedd7afc15c5f9ec39a0e6e13d9af087d4eb9a9a9c6951bf02a8785`. The repository LICENSE is CC BY-NC 4.0 with SHA-256 `3711f963c05d0be80d53e5923308a6dee31b203da23435c9cfb7c7b6e4dd5e19`.

| File | SHA-256 | Functions read |
|---|---|---|
| `README.md` | `30f834e75af60b7fe876be7092b1608111e6e0eb1e677e27e1f247105e3f2c36` | package layout, packed reset, precision, native admission, CUDA graph and benchmark limits |
| `sparse_delta_memory/README.md` | `bda05226c82363e1c8b3b5c257a17522173523b9524606198a337eb5275c53b0` | recurrence, Phase 1, solve, Phase 2, snapshot and product-key contracts |
| `sparse_delta_memory/memory_ops.py` | `ae78607970a28ad321f712f12b0fc72817262622309d1354813d8aab1546eb32` | `_layout`, `native_route_class`, `_admit`, `_sdm_forward`, `SDMWriteRead.forward`, `SDMWriteRead.backward`, `sdm_write_read`, `head_split`, `head_merge` |
| `sparse_delta_memory/wy_solve.py` | `1df81cba1e22b7aa00e07f838a4b29a9daff077c0f3023ebfcecbfcf1cf3f269` | `_wy_diag_kernel`, `_wy_offdiag_kernel`, `wy_solve` |
| `sparse_delta_memory/forward.py` | `a0398ed5ba075ba1d8e25769f6ea6d50bea29dbf115ce24b67d11f3c6701d9da` | `phase1_fields`, `_det_dual`, `forward_steps`, `DocReset` |
| `sparse_delta_memory/phase2_kernels.py` | `91d4ea1795bc6cf5fc37b0b77c2bae650bdc652aef6d93695ac1af925a4cba44` | `dual_matmul_geom`, `_sdm_dual_matmul`, `make_dual_matmul` |
| `sparse_delta_memory/backward.py` | `508a79257858a2870d52755ab3a6fa0070b1d3764cea509a7734d6665c24cbbb` | `pa_plan`, `compact_rows`, `supported`, `_steps_cpp`, `sdm_backward`, `sdm_backward_dr` |
| `sparse_delta_memory/movers.py` | `001b4c4369796907bd3316049d331d6df79544032a89c9e30e5fafdb669187f7` | `dw_admits`, `gds_admits`, `read_records`, `make_mover_dw`, `make_mover_gds`, `_with_aligned` |
| `sparse_delta_memory/layer.py` | `26d1bbdeba5e57015436a98183b06bfdb6c4a953ca18e4e7686a0266159aee46` | `SparseDeltaMemoryArgs`, `compute_gates`, `_product_keys`, `gated_write_read`, `SparseDeltaMemory.forward`, `init_weights` |
| `tests/phase1_reference.py` | `ed7e1b9e0c7fe6ac1c438e6342f2672679eed23a7a81b15461795ebd8c390153` | `group_maps_reference`, `sorted_kind_rows_reference`, `sorted_rank_reference` |
| `tests/test_correctness.py` | `906621328b2b736ad708fa5ab057040c6c77e685c62b9ab93a6710b877c6ce0f` | chunk-size, tail, train/eval, decode, dispatch and autocast tests |
| `tests/test_bwd_steps.py` | `3c1801dc5d78ea2d414275f96c19d78146fd6a4e9db0d3f28f959f72fae33d51` | `test_step_loop_cpp_matches_the_per_step_loop`, `test_gemm_rows_per_cta_each_specialization`, CUDA graph replay |

The Python call chain is source-backed. `SparseDeltaMemory.forward` projects Q/K/V and gates, `gated_write_read` selects decode or `sdm_write_read`, `SDMWriteRead.forward` calls `forward_steps`, and `forward_steps` stages time-major chunks, calls Phase 1, `wy_solve`, gather, dual matmul and decay/write. Backward calls reverse GWR, Phase A, GDS, solve backward and Phase 1 backward. The underlying CUDA helper files remain partially unverified at thread-level detail.

### PHBA

Repository source is `https://github.com/ReyJerry/flash-linear-attention/tree/add-phba`, fixed commit `3c30a97e1179b185c4fb39daa26821e9e4aad102`. A generated fixed-commit archive has SHA-256 `abc33d65201768f555c89ddbf6969607d700f6133b1945e5e6dae368f6e2d7f1`. Its MIT LICENSE SHA-256 is `41a83c8187efc1e3ccc21909e806a9e52338e69448554d9754706c3d1cd610e7`.

| File | SHA-256 | Functions or tests read |
|---|---|---|
| `fla/ops/phba/README.md` | `5b00f8a5362aa32c9b1e1f30c38412c80f036d08150f313fbf140f49bf44bcb0` | public ABI, storage, layout, precision, limits and test commands |
| `plans.py` | `89da42469e3e3feb4cbc8386a21dfa7eb017a099b82f1040f086cd833e17d11e` | `SequenceLengthPlan`, `BlockLayout`, `owner_branch_tape_plan`, `owner_tape_index32_safe`, `prefix_backward_plan` |
| `metadata.py` | `02cbe97c0c6313ca4c18eff47962db2595c4040f5873b9d4f8a7dd02bb0ae996` | `canonical_rho`, `_route_keys_kernel`, `_sorted_bounds_kernel`, `_branch`, `build_direct_metadata`, `derive_state` |
| `routing.py` | `3da61738c06ec1c1f961c8657b40c5cc44a3f927dba09076360b68be887eb740` | `RoutingLayout`, `build_block_layout`, `compute_block_centroids`, `_topk_kernel`, `route_topk`, `build_routes` |
| `parallel.py` | `e787d71bc82b34a047c41d685f8116c87348b45f402e70a9285689fdac608518` | `_edge_count`, `_edge_scatter`, `_task_counts`, `_task_scatter`, `_history_partial`, `_owner_merge`, `WindowWorkspace`, `build_window_metadata`, `launch_history`, `launch_owner`, `block_major_forward`, `BlockMajorAttentionFn` |
| `chunk_bwd.py` | `b5d740b726cb7ef7acce99023fade625e9c24974db4fab7d91442d8d3b945ff4` | `query_owner_dq_kernel`, `_sparse_bwd_kernel`, `direct_sparse_backward`, `_sparse_bwd_tape_kernel`, `_owner_from_tape_kernel`, `build_group_metadata`, `run_tape_group`, `backward_with_tape`, `attention_backward` |
| `prefix.py` | `b20f3d755a1ad7cb247786f2f65cf9f5e097e87318a6a4ca0cedbbe7d0292aee` | `_local_cumsum_kernel`, `_prefix_fwd_kernel`, `_prefix_bwd_kernel`, `_prefix_reverse_state_kernel`, `_prefix_bwd_segment_kernel`, `ChunkwisePrefixStateFn`, `chunkwise_prefix_states`, `gate_algebra` |
| `chunk.py` | `5d3bb66d8af823e20b85a3fce94a82dbd19b79af118b6d3d050f721d83be98c2` | `chunk_phba` |
| `naive.py` | `3155057b36656ef279de509d9ef260a85114d43a65c600c589b155270054611c` | `HostLayout`, `prefix_states_recurrent`, `reference_a_chunkwise`, `reference_b`, `naive_phba`, `metadata_reference`, `route_reference` |
| `utils.py` | `515c19d911ee2a18f524e40e9e17899f474e3ef6a2f1a911ca4f5726db4b5867` | `PHBAError`, `fail`, `prepare_grad_output` |
| `tests/ops/test_phba.py` | `19f57ddd4dd4dd2e307ae3833eadcae1d27e5eb0b5ccd83f614d8dcea471c785` | chunk parity, prefix final state, gradcheck, route/metadata, fallback and FlashAttention tests |
| `tests/models/test_modeling_phba.py` | `ae89eebad7f95a456a3cb610b7df2e160a297dd5f4629d5282438503d3cc7da9` | model, checkpoint, padding, packed equivalence, loss, initialization and decoder tests |
| `tests/layers/test_phba_linear.py` | `a4cc08920930ea2559f2efc02ab5948280bc560db76c5486613a469ec895c8a3` | projection and MLP autocast bitwise tests |

The PHBA call chain is source-backed from `chunk_phba` through `build_routes`, `gate_algebra`, `chunkwise_prefix_states`, `block_major_attention`, owner-major forward, and `attention_backward`. PHBA's prefix and joint-softmax math is not used as State MoE math. Only metadata, ownership and bounded tape design are portable.

## Current model mapping and evidence

| Candidate | Target code and tests | Source-backed migration | Current evidence | Current blocker |
|---|---|---|---|---|
| M1 | working-tree `fla/ops/state_moe/mom_m1.py`, tests to be integrated with `test_state_moe_mom.py` | SSE Algorithm 2 reorder plus official FLA varlen GDN. Exactly T write events and T read edges. | No accepted H20 or layer profile yet | host sort/bincount, untracked entry, no formal route/backward/profile |
| M2 | `fla/ops/state_moe/mom.py`, `fla/layers/state_moe_mom.py`, `tests/ops/test_state_moe_mom.py`, `test_state_moe_mom_route_health.py` | SSE partition reorder for dispatch, SDM key-side solve principle, PHBA owner read metadata | 12-seed CPU metadata parity, 33.33% candidate reduction, 8 H20 targeted tests pass | merged-event transition and no aligned full-model profile |
| S | `fla/ops/state_moe/static_chunk.py`, `fla/layers/state_moe_static.py`, `tests/ops/test_state_moe_static.py` | SDM write-first WY separation and PHBA owner-major sparse readout | H20 BF16 no-grad T4096 P50 68.43 ms, 59.9k tok/s, 0.138 GiB | inference-only write-only entry, upstream transition backward incomplete, route collapse |
| B | `fla/ops/state_moe/boundary.py`, `boundary_index_only.py`, `fla/layers/state_moe_boundary.py`, `tests/ops/test_state_moe_boundary*.py` | SDM local decay and shared transition, PHBA plan/owner metadata, direct index adjoint target | optimized index scan P50 0.742 ms versus 12.415 ms, H20 normalized max error `1.27e-7`; full-model r10 P50 2.482 s, 52,799 tok/s, 23.913 GiB, 0.2039 G64; fixed-route write-only P50 32.92 ms | official probe backward, no formal fixed-route backward, DDP/quality gates incomplete |
| D | `fla/ops/state_moe/exact.py`, `fla/layers/state_moe_exact.py`, `tests/ops/test_state_moe_exact.py` | SDM phase split, PHBA saved selected IDs and owner tape, official FLA WY/chunk backward | selected-ID reference backward 13 tests pass, rank=-1 causal tests pass, final-state partial pass; T4096 fwd 0.967 s, bwd 5.953 s, 1.647 GiB | public Triton flag defaults false, selected full-state materialization, reference backward and no full profile |

## 许可和未核实范围

SSE supplemental is source-backed for the four files, but its archive has no complete standalone license file. `modeling_sse_h.py` carries an Apache-2.0 header and the other three files do not assert a separate license. No supplemental code is copied.

SDM is CC BY-NC 4.0. No SDM Python, Triton, CUDA, snapshot or mover source is copied. The `wy_solve.py` header credits a separately MIT-licensed FLA triangular-tile derivation. Future code uses the MIT FLA implementation or an independently written equivalent.

PHBA is MIT. Any directly copied compatible metadata code would need its copyright and license notice. This branch currently records independent adaptations of the metadata and owner concepts.

The remaining unverified SDM scope is the full function-level audit of `sparse_delta_memory/cuda/phase1_cuda.py`, `phase1_bwd_cuda.py`, `mover_fx_cuda.py`, `mover_da2_cuda.py`, `gather_cuda.py`, `gather_ns_cuda.py`, `gx_pa2_cuda.py`, `gx_gds_cuda.py`, `bwd_steps_cuda.py` and related `.cuh` files. Their Python admission and launcher callers are read. Their exact thread/block arithmetic, shared-memory layout and device-specific occupancy are not yet source-backed in this map. This scope is explicitly tagged `UNVERIFIED_CUDA_DETAIL`.

The SSE supplemental has no author test suite. Its debug `__main__` path contains `pdb` and is not an acceptance test. The paper's A100 measurements are not H20 evidence. PHBA's FlashAttention dependency was read at interface and test level through its caller, not treated as a separate State MoE port.

## B convergence delta

The B-specific write-first code is confined to `fla/ops/state_moe/boundary_index_only.py`.
It uses the MIT FLA `chunk_gated_delta_rule_fwd_intra` and
`chunk_gated_delta_rule_fwd_h` contracts and does not modify `sparse_plan.py`,
`sparse_readout.py`, `write_only_core.py`, `static_chunk.py`, `exact.py`, or
`mom.py`. The implementation is independent of the SDM CC BY-NC source.

The old B path's probe backward remains available as a historical correctness
oracle. The new path replaces its forward boundary extraction with one full
write-only transition plus actual compact-rank local extraction. The direct
rank adapter is intentionally partial pending compact dK/dG/dU injection.
The first H20 gate was attempted with source hashes recorded in
`runs/refine_b_kernel_convergence_write_first_20261207/raw_results.json`, but
the Pod's mixed FLA runtime failed before import/compile. This is an environment
blocker, not accepted operator evidence.

## Current-state refresh at source `f99ac728`

The original mapping tables above preserve the historical audit snapshot. The
following entries supersede their stale performance/status wording without
discarding the historical evidence.

| Candidate | Current source-backed evidence | Current interpretation |
|---|---|---|
| M1 | `mom_m1.py` strict Write-1=Read-1 varlen path. Current aligned 8xH20 raw run at source `e4708be3` has layer P50 `27.757 ms`, full-model P50 `0.682792 s`, `191,965` global tok/s, `9.455 GiB` allocated, route E_eff min `3.244`, median `12.429`, max write share `0.663`. | CPU metadata optimization and H20 profile pass. Full-model P50 is about `0.55%` slower than the earlier `0.679083 s` record, so no end-to-end speed gain is accepted. |
| D | Current production smoke entry uses `use_triton_transition=True` and reentrant layer checkpointing. Buffered selected-state full-model smoke at source `cfa271f1` has P50 `128.557 s`, `1,019.6` tok/s, `8.726 GiB`. | Full-model path is finite and runnable. It remains far below the G64 target and route evolution is incomplete. |
| D fused readout | `exact.py` source `fe75f930` adds `_selected_readout_kernel`, with H20 fused-vs-buffered parity, D2 BF16 parity, and causal tests passing. Fused layer P50 `1.287741 s`, `2.765 GiB`; fused full-model P50 `132.883 s`, `986.4` tok/s, `6.748 GiB`. | Memory drops substantially while layer speed regresses about `4.3%` and full-model speed regresses about `3.4%`. The implementation is retained as a measured tradeoff, not a competitive production winner. An 8-warp tuning attempt was rejected and reverted. |
| D route health | One-step H20 diagnostic at source `6d633ced` has write E_eff min `14.28`, median `15.07`, max share `0.132`, mean read/write overlap `0.134`, dynamic/static score ratio about `0.0006`. | This is initialization-plus-one-step evidence. Dynamic route usefulness and long-run route evolution remain unverified. |

## Converged BF16 Tensor Core Port Map at source `24bb4fe6` (2026-12-08)

All 9 guidance and goal documents were read in full prior to the BF16 Tensor Core convergence and aligned screening runs:

| Document | SHA-256 |
|---|---|
| `GOAL.md` | `eb0d4d453940ef3f46ce2c38a9d7b84fe5697a8c9362d7f483cbac8d1857fa8e` |
| `ARCHITECTURE_AND_TRITON.md` | `1250d6712cdcf7628c17aff72962113830da70aa7eb31d7371dba9d10629112d` |
| `TRAINING_AND_DECISION.md` | `a8a3d5cb96e4f4b6daedbe266c5d664889177137b76d025f29439ee84192f61d` |
| `ROUND1_REFINEMENT_GOAL.md` | `67100d2572f00567dbd001884208b744af20454d92e32b104cda5ada5c6f5382` |
| `ROUND1_REFINEMENT_ARCHITECTURE.md` | `54841634dbb69a9206a236673fb6d7c68fa2b46085ccab4aab0db2221f0ca863` |
| `ROUND1_REFINEMENT_VALIDATION.md` | `85cdfdef8afbe8169e2b0677671b29b698c81c97eee2bef02cb69e307d9e5880` |
| `ROUND1_KERNEL_REFERENCE_GUIDE.md` | `1320913457b6cfd5389f6096f42569e719c4b61abd1c44a69bcaed7ce354f070` |
| `ROUND1_KERNEL_CONVERGENCE_GOAL_V2.md` | `ffa01325b5e65cba2dd4b9e69fc2b4321689bc6a0a874e9ee119673c442a8466` |
| `ROUND1_KERNEL_EXECUTION_V2.md` | `f43d0f97d87bd04e4c123c8e6871415e501b5c8d38a0270b13519cd5f789d45f` |

All implementations below are independent MIT-licensed Triton/PyTorch implementations reusing only MIT FLA official APIs. No CC BY-NC 4.0 SDM code, no restricted NVlabs code, and no unverified-license SSE supplemental source code was copied into this repository.

| Module | Architectural & Algorithmic Design | Reference Lineage (Math/Concept Only) | Verification Status (H20) |
|---|---|---|---|
| `fla/ops/state_moe/sparse_readout_tc.py` | Zero-sort write rank-table permutation, zero-sync static `chunk_indices` via appended dummy empty stream, direct binary-search sorted-key bucket offsets, PHBA-style compact owner task queue (`rows_per_task=256`), BF16 Tensor Core owner-major readout forward & analytic GEMM VJP (`w`-factorized, Split-Owner Route A and Deterministic PHBA Tape Route B), single shared FLA write-only WY/UT transition with saved `(w, A)`. | MIT FLA official WY/UT APIs (`chunk_local_cumsum`, `chunk_gated_delta_rule_fwd_intra`, `chunk_gated_delta_rule_fwd_h`, `chunk_gated_delta_rule_bwd_dhu`, `chunk_gated_delta_rule_bwd_wy_dqkg`, `chunk_gate_cumsum_bwd`); MIT PHBA compact owner queue concept; independent reimplementation of write-only transition separation. | PASS (11/11 pytest + `verify_tc_core_and_m1_h20_20261208_r5`: all VJP grads `rel_l2 <= 0.0029`, `E=1 == GDN` exact; readout VJP `9.55 ms -> 0.292 ms`, `32.7x` speedup). |
| `fla/ops/state_moe/mom_m1.py` | Single-autograd-node `_FastM1ChunkFn` with zero-sort write permutation, zero-sync dummy-stream `chunk_indices` + precomputed `chunk_offsets` (eliminating all `prepare_chunk_offsets` D2H syncs), strided Q/K/V gather fused with Q/K L2Norm forward & backward, and official FLA `use_gate_in_kernel=True` varlen GDN execution. | MIT FLA official GDN varlen forward/backward APIs; SSE Algorithm 2 varlen permutation concept (independently implemented). | PASS (5/5 `test_state_moe_m1.py` + `test_state_moe_tc_suite.py`; 1-GPU 24-layer full step `476.4 ms` vs G64 `446.7 ms` = `93.8%` G64, identical `6.49 GiB` VRAM). |
| `fla/ops/state_moe/boundary_tc.py` | Write-first shared WY/UT transition -> direct compact-rank boundary index extraction `Z [B, N_b, H, K, E, R]` -> zero-copy Tensor Core windowed projection `window_proj_dyn_fwd/bwd` -> zero-atomic deterministic `extract_boundary_index_bwd` merged with sparse readout cotangents into one shared FLA transition backward (zero probe pass). | Independent MIT reimplementation building on shared `sparse_readout_tc` core and FLA WY/UT APIs. | PASS (`verify_b_d_tc_h20_20261208_r4` + `verify_zerosync_all_ops_h20_20261208` + pytest: isolated cross-window gradient `rel_l2 <= 0.0039`, `W=32 != C=64`, `gamma=0 == S-TC` exact). |
| `fla/ops/state_moe/exact_tc.py` | Dual-Chunk Tensor Core Exact Projected State Routing: reuses shared write-only transition + boundary `Z_pre`, unpacks `U_r`, computes shared intra-tile `A = Q@K^T`, `B = M@U_r^T`, per-expert `G_tile` prefix scan, exact `local_dyn = (F * W_decay) @ E_oh`, exact analytic `[C_t, C_t]` GEMM VJP + reverse suffix scan `d_g_raw` + `dZ_pre` VJP merged into one shared transition backward. | Independent MIT reimplementation of exact projected state routing (`D`). | PASS (`verify_b_d_tc_h20_20261208_r4` + `verify_zerosync_all_ops_h20_20261208` + pytest: token-by-token parity `cos >= 0.99999`, `C_t=32 vs 64` invariant, strict future-perturbation causality `max_abs = 0.0`, `gamma=0 == S-TC` exact; >200x faster than legacy D). |
| `fla/ops/state_moe/fused_router_gate.py` & `fla/layers/state_moe_unified.py` | Single-launch megakernels (`fused_static_route_prep`, `fused_router_decay_beta`, `fused_dyn_score_top2_fwd/bwd`, `fused_qk_l2norm_and_mean`, `fused_row_l2norm`) with scale-invariant selection-only FP32 optimizer-boundary EMA router bias (`1` packed `[L, E]` `all_reduce`), exact `GatedDeltaNetForCausalLM` backbone cloning, and versioned `*_rms`, `*_hybrid_h2`, `*_cal` variants. | Independent MIT implementation; DeepSeek-V3 auxiliary-loss-free selection-only bias concept adapted with scale-invariant standardization and optimizer-boundary sync. | PASS (11/11 pytest parity across all 3 write-gate modes, Top-2 read, strided Q/K L2Norm, RMS-norm dynamic score, and zero bias leak into `write_gate`). |

## Sustained Exploration & Wave 1–3B Extreme Kernel Optimization Port Map (`237e9660` -> `d8371e23`, 2026-12-08/09)

Every file below was authored independently in MIT-compatible Triton and PyTorch on top of official MIT FLA APIs (`fla/layers/gated_delta_net.py` remained unmodified). Exact SHA-256 hashes were verified to match identically between the local Mac git commits (`237e9660`, `d8371e23`) and the remote Ceph checkout `/mnt/cephfs/akseli/flash-linear-attention-state-moe-round1` prior to every Wave 2–4B run.

| Module | Verified SHA-256 (16-hex) | Wave 1–3B Additions & Optimizations | Verification Status (H20) |
|---|---|---|---|
| `fla/ops/state_moe/write_only_bwd.py` | `bccac75931a2eb41` | Dedicated write-only Triton backward kernels (`chunk_write_only_bwd_dhu`, `chunk_write_only_bwd_wy_dkg`, `chunk_write_only_bwd_dv_local`) skipping zero `q`/`do` loads and multiplications during write-transition VJP. | PASS (30/30 pytest; key contributor to `S` `97.12%` and `D` `89.03%` G64 speed). |
| `fla/ops/state_moe/sparse_readout_tc.py` | `318af3784cad1810` | `O(N)` zero-sort 2-pass Triton counting sort for `[B, 2T]` read-edge sorting, fused readout + `o_gate` epilogue, chunk-parallel `dv_local` launch, integrated with `write_only_bwd.py`. | PASS (30/30 pytest; zero D2H syncs; `S` `425.74 ms` / `S_every2` `420.13 ms` `b2_ga2`). |
| `fla/ops/state_moe/exact_tc.py` | `0016d853ddb76e80` | Fused `U_r` unpack + dual-chunk `[C_t, C_t]` intra-tile scoring and analytic GEMM VJP, optional `D-Rerank` Top-K candidate reranking (`rerank_topk`), owner-aligned boundary index integration. | PASS (30/30 pytest; strict `t=97` causality `0.0`; `D` `464.46 ms`, `D_every2` `439.93 ms`). |
| `fla/ops/state_moe/boundary_tc.py` | `b25910771782de58` | Owner-parallel incremental BF16 Tensor Core forward boundary index extraction (`_extract_boundary_index_fwd_owner_kernel`), fused `window_proj_dyn_fwd/bwd`, scalar-gamma fair `B` (`b_scalar_gamma=True`). | PASS (30/30 pytest; `B_sg_every2` `432.66 ms` `95.57%` G64; fixes unbounded `softplus(gamma_proj)` bug). |
| `fla/ops/state_moe/fused_router_gate.py` | `36d0ed8e1e58e73f` | CTA-blocked `BLOCK_T=32` `fused_dyn_score_top2_fwd/bwd` (`32×` lower `d_gamma` atomic contention), `fused_split_qkvab_heads` (with in-register shared Q/K L2Norm and FP32 beta-sigmoid), `fused_concat_heads` Triton fwd/bwd kernels. | PASS (17/17 `test_wave3b_fused_heads.py` FP32/BF16 parity; `-65 ms` on `D_H4`, `-31.8 ms` on `D_H2`). |
| `fla/layers/state_moe_unified.py` | `fde54283834fdc33` | Concatenated single WGMMA QKV GEMM, deadzone selection-only FP32 router bias (`deadzone` mode with `router_bias_max=6.0`), `layer_schedule` interleaving (`all`, `every_2`, `every_3`, `midcore_12`), `num_shared_heads` (`H2`/`H4`), `b_scalar_gamma`, `init_gamma`, `rerank_topk`. | PASS (30/30 pytest; `0/12` and `0/24` collapsed layers across all Wave 2–4B runs). |
| `iteration/state_moe_gdn_round1/profiling/unified_train_eval.py` | `97b9ca63f324b0ad` | Per-file `source_sha256` recording in every JSON, checkpoint save/resume (`--save-ckpt`, `--resume-ckpt`) with full optimizer + scheduler + router-bias state, multi-horizon cosine LR (`--lr-horizon-steps`), zero-overlap cache manifest checks, position-bucket (`1..512` to `2049..4096`) and per-sequence CE arrays. | PASS (14 × 250M runs + 4 × 500M resumed runs, `non_finite=0`). |
| `iteration/state_moe_gdn_round1/profiling/diagnose_ckpt_interventions.py` | `c3ba3671065d1d52` | Post-training causal routing intervention harness evaluating baseline, global `gamma=0`, `gamma=2×`, layer-band `gamma=0` (`early_0_7`, `mid_8_15`, `late_16_23`), and per-layer single-layer `gamma=0` ablations on the fixed 1,081,080-token held-out validation set. | PASS (causally verified genuine non-placebo dynamic routing in `D_every2_rms`, `D_H4_rms`, `B_sg_every2_rms`, `D_RR4_rms`). |
| `iteration/state_moe_gdn_round1/analysis/summarize_sustained_wave.py` | `c79592d95502a35f` | Pure-Python stdlib paired-bootstrap 95% CI analyzer (`2,000` resamples over `264` validation sequences) across full matrices and head-to-head candidate pairs. | PASS (verified locally on synced 250M and 500M JSON artifacts). |
| `tests/ops/test_wave3b_fused_heads.py` | `f10efc99ffbb144e` | 17-test FP32 and BF16 forward/backward numerical parity test suite for `fused_split_qkvab_heads`, `fused_concat_heads`, and `UnifiedStateMoELayer` hybrid head modes (`D_H2`, `D_H4`). | PASS (17/17 PASS alongside 13/13 `test_state_moe_tc_suite.py` in `5.82 s` on H20). |
