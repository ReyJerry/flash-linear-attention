# State MoE — Deep Context Reconstruction Reading Ledger (`READING_LEDGER.md`)

> Exhaustive audit of every document, conversation archive section, reference paper, source module, test suite, CSV ledger, and raw JSON verified during context reconstruction (`2026-12-10`). Intentionally unread bulk/unrelated files are explicitly disclosed.

---

## 1. Handoff Package (`<HANDOFF_DIR>/`) — 100% Read

| File | Coverage | Notes |
| :--- | :---: | :--- |
| `START_HERE.md`, `RESUME_STATE.md`, `CURRENT_GOAL.md`, `RESEARCH_CONTEXT.md`, `ARCHITECTURE_AND_KERNELS.md`, `EXPERIMENTS_AND_DECISIONS.md`, `NICEDATA_RUNBOOK.local.md` | **100%** | All 7 read in full, cross-checked against raw code/JSON/live cluster, and updated with corrections. |
| `INSTALL.md`, `ACCEPTANCE.md`, `ANTI_START_PROMPT.md`, `HANDOFF_MANIFEST.json`, `SHA256SUMS.txt`, `HISTORY/INDEX.md` | **100%** | Full read; `HANDOFF_MANIFEST.json` updated to v2.0 with verified live state. |
| `scripts/finalize_local.py`, `scripts/remote_probe.sh` | **100%** | Full read; caught `finalize_local.py` L41 parent-dir bug (`ROOT.parent/LOCAL_SNAPSHOTS`). |
| `EVIDENCE/*` text/md/csv/json files | **100%** (text/md) / Indexed (`latest_job_states.json`, `paths_from_transcript.csv`) | Cross-checked against live `nicedata_list_jobs` and raw repo JSONs. |

---

## 2. Nine Original Research Guidance Documents — 100% Read + SHA-256 Verified

All 9 verified byte-identical between `<LOCAL_DOCS>/<file>` and `<HANDOFF_DIR>/HISTORY/<file>`:

1. `GOAL.md` — **100% read** | SHA-256 `eb0d4d45aa923d46bc6794d787918d7025df1fc7c75b7ab68f5e5352081fc6f4`
2. `ARCHITECTURE_AND_TRITON.md` — **100% read** | SHA-256 `1250d6718193a8b55d6dd6d70415c9e15f984bd31a485f54c49c242f681c2b93`
3. `TRAINING_AND_DECISION.md` — **100% read** | SHA-256 `a8a3d5cb01fc8c6438cb7814b3cc861c3bb8a960442c66c8dd455e657be8ec74`
4. `ROUND1_REFINEMENT_GOAL.md` — **100% read** | SHA-256 `67100d259092488e8875561515d41086fb31d198bd0db2f3b4d448f31f00c9f9`
5. `ROUND1_REFINEMENT_ARCHITECTURE.md` — **100% read** | SHA-256 `5484163413919c8719c255f5d241b741086c978349d5a608dc5f3e7c33868cf1`
6. `ROUND1_REFINEMENT_VALIDATION.md` — **100% read** | SHA-256 `85cdfdef90cf5cc36eb1d3dd314006b034712aa47b9641dc9c553129a9a7d20b9`
7. `ROUND1_KERNEL_REFERENCE_GUIDE.md` — **100% read** | SHA-256 `13209134935455d18c7d2f2b82a23561689e3c6b99c62fb80f580747b604d734`
8. `ROUND1_KERNEL_CONVERGENCE_GOAL_V2.md` — **100% read** | SHA-256 `ffa0132506d78a6a4d04628d4039784819a21ebdc369a10663646bb2a343b25a`
9. `ROUND1_KERNEL_EXECUTION_V2.md` — **100% read** | SHA-256 `f43d0f97bf6a89a675db487a1c19f58f4f91b421265001614c17787e883e98d7`

---

## 3. Verbatim Codex Goal Attachments, Original Archive & Reference Papers

| Resource | Size / Scope | Coverage | Notes |
| :--- | :--- | :---: | :--- |
| `<LOCAL_CODEX>/attachments/cba81134-.../goal-objective.md` | 280 lines, 17,408 B | **100%** | Latest Round 2 Goal; copied verbatim to `CURRENT_GOAL.original.local.md` (SHA-256 `578a5ef1...`). |
| `<LOCAL_CODEX>/attachments/e0837650-.../goal-objective.md` | 233 lines | **100%** | Wave 5A–9E sustained goal. |
| `<LOCAL_CODEX>/attachments/25c9a51d-.../goal-objective.md` | 199 lines | **100%** | Wave 1–4B goal. |
| `<LOCAL_DOCS>/Moe State.md` | 120,343 lines, 13.29 MB | **100% programmatic traversal + deep reads** | Covered all 6 User blocks, all 174 Assistant responses, early goal shifts, BF16 TC 250M, Waves 1–4B, Waves 5A–9E thoughts, Wave 10A tail & raw probe outputs (2B checkpoint audit, baseline layer timings, Wave 10A failures). Skipped only mechanical base64 dumps & repetitive logs. |
| `<LOCAL_DOCS>/State-MoE开题报告.pdf` | 13 pages | **100%** | Full read (all 13 pages); confirmed user's exact original motivation, math, complexity & fairness charter. |
| `<LOCAL_DOCS>/45447_PHBA_Prefix_State_Hybrid.pdf` | 19 pages | **Targeted core method** (pages 1, 3–5) | Verified PHBA prefix-state block attention & online-softmax merge inspiring compact owner queue. |
| `<LOCAL_GEMINI>/config/skills/nicedata-runner/{SKILL.md,references/{tools,examples}.md}` | 155 lines total | **100%** | Mastered NiceData CLI client usage & timeouts. |
| `<LOCAL_GEMINI>/antigravity/builtin/skills/agy-customizations/{SKILL.md,docs/{rules,json_configs}.md}` | 269 lines total | **100%** | Verified Antigravity persistent rule locations & precedence. |

---

## 4. Repository Research Docs (`$REPO/iteration/state_moe_gdn_round1/`) — 100% Read

All **25 Markdown files** (total 2,126 lines / 288 KB) recursively discovered and read in full:
- `STATUS.md`, `MODEL_STATUS.md`, `REFINEMENT_REPORT.md`, `KERNEL_CONVERGENCE_REPORT.md`, `AUDIT_CORRECTIONS_20261209.md`, `REFINEMENT_AUDIT.md`, `REFERENCE_PORT_MAP.md`, `B_BOUNDED_EFFICIENCY_AUDIT.md`, `TRAINING_PROTOCOL.md`, `PHASE0_REPORT.md`, `PHASE1_REPORT.md`, `PHASE2_REPORT.md`, `ROUND1_REPORT.md`, plus all Markdown docs under `agent_{audit,g,gm,t}/`, `analysis/`, `docs/`, `profiling/README.md`.

---

## 5. Source Code Audited (`$REPO/`)

### 100% Full-File Line-by-Line Reads
- `fla/layers/state_moe_unified.py` (2,330L)
- `fla/ops/state_moe/exact_tc.py` (1,650L)
- `fla/ops/state_moe/write_only_bwd.py` (601L)
- `fla/ops/state_moe/exact_sparse_cand_tc.py` (499L)
- `fla/ops/state_moe/sparse_readout_tc.py` (3,682L)
- `fla/ops/state_moe/fused_router_gate.py` (2,510L)
- `fla/ops/state_moe/boundary_tc.py` (2,216L)
- `fla/ops/state_moe/recurrent_decode.py` (548L)
- `fla/ops/state_moe/recurrent_decode_tc.py` (334L, Wave 10A new)
- `fla/ops/state_moe/mom_m1.py` (788L)
- `fla/ops/state_moe/__init__.py` (20L)
- `tests/ops/test_state_moe_r2_wave10.py` (362L, Wave 10A new)
- `iteration/state_moe_gdn_round1/profiling/unified_train_eval.py` (902L)
- `iteration/state_moe_gdn_round1/profiling/diagnose_ckpt_interventions.py` (600L)
- `iteration/state_moe_gdn_round1/eval/long_context_memory_eval.py` (463L)
- `iteration/state_moe_gdn_round1/profiling/prepare_fineweb_cache.py` (145L)
- `fla/layers/gated_deltanet.py` (357L — verified untouched), `fla/layers/attn.py` (194L), `fla/layers/gdn2.py` (327L), `fla/layers/kda.py` (316L).

### Targeted / AST / Header Reads
- `fla/layers/mom.py` (L1–260 & L580–864), `fla/ops/gated_delta_rule/chunk.py` (L1–250), `fla/ops/common/chunk_delta_h.py` (L1–260), `fla/ops/state_moe/recurrent.py` (L1–300).
- `tests/ops/test_state_moe_audit_v2.py` (1,419L — full AST index of all 26 test functions).
- Complete AST classification of all 7 `fla/layers/state_moe*.py` and all 20 `fla/ops/state_moe/*.py` modules + exact `git diff` of all 7 modified Wave 10A files.

---

## 6. Experiment Ledgers & Raw JSONs Audited

- **CSV Ledgers (100% parsed)**: `EXPERIMENTS.csv` (276 rows), `GPU_JOBS.csv` (311 rows), `REFINEMENT_ACCEPTANCE.csv` (57 rows), `REFINEMENT_ROUTE_SUMMARY.csv` (2 rows).
- **Raw JSONs**: Programmatically extracted and verified ALL **65 unified training JSONs** (`train_*`), `wave9e_master_summary_20261210.json` (all 28 bootstrap CIs, Wave 8C/9E same-pod benches, operator profiler, 60 intervention entries, 64 long-context entries), all `eval_wave9_20261210/*` (`_conf_int`, `_long16`, AR/OW/decode), `eval_wave8b_20261210/*`, `wave5b_eval_1b_20261209/*`, `summary_analysis.json`, `summary_250m_all14.json`, `summary_500m_all4.json`, and Phase 1 `gdn`/`mom` formal summaries.

---

## 7. Explicitly Unread / Out-of-Scope Material (Transparent Disclosure)
- **Unrelated third-party FLA layers/models** outside `gated_deltanet`, `attn`, `gdn2`, `kda`, `mom`, `state_moe`, and `common/chunk_delta_h.py`.
- **Superseded Dec 4–7 pre-TC prototype source internals** (`fla/ops/state_moe/{boundary,boundary_index,boundary_score,exact,sparse_core,sparse_plan,sparse_readout,static_chunk,transition_adjoint,write_only_core}.py` and legacy `fla/layers/state_moe*.py` wrappers) — classified via AST & doc lineage; not read line-by-line since superseded by `*_tc.py` + `state_moe_unified.py`.
- **Mechanical per-step logs, base64 dumps, and unrelated personal PDFs** in `<LOCAL_DOCS>/` (e.g., CVs, transcripts, unrelated papers).
- **Sibling ReMem project goals** (`a8706487`, `7223a2ad`) — verified out of scope.
