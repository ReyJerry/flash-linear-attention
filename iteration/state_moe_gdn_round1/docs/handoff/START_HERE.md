# State MoE — Persistent Research Memory Entrypoint (`START_HERE.md`)

> **Last Verified**: `2026-12-15` (**Round 3 Formal `/goal` COMPLETED** — Universal `DS-GDN / DS-KDA / DS-GDN2`, Pass #5B Triton, `1.3B × 10.0B` Native-8K Showdown, 70 `seed=42` runs, all 32×H20 GPUs 100% idle).
> **Current Phase**: **Round 3 Completed — Clean Local Commit Ready (`research/state_moe_gdn_round1`).** Do NOT push to GitHub until explicitly instructed by the user.

---

## 1. Zero-Context Recovery Reading Order

If conversation context is lost or a new session starts, read these files in order to recover full scientific, systems, experimental, and operational context within minutes:

1. **[RESUME_STATE.md](file://<HANDOFF_DIR>/RESUME_STATE.md)** — Live snapshot of Git (`65f1ec29` vs remote `e789f91a`), uncommitted Wave 10A state + backup + 3 diagnosed test failures, live NiceData `2084508` (32×H20 idle), and exact Day-1 launch checklist.
2. **[CURRENT_GOAL.md](file://<HANDOFF_DIR>/CURRENT_GOAL.md)** and verbatim **[CURRENT_GOAL.original.local.md](file://<HANDOFF_DIR>/CURRENT_GOAL.original.local.md)** (SHA-256 `578a5ef18e9b5e803fa3acbb920aa996a75da0f2df3d6d5cef51a34d14d92a59`) — Round 2 research charter and non-negotiable constraints (`Pure Linear` + `1:1 SWA Hybrid`, NO SDM-aligned special hybrid, `seed=42`, max `1.3B`, max train `T=8192`, NO subagents).
3. **[RESEARCH_CONTEXT.md](file://<HANDOFF_DIR>/RESEARCH_CONTEXT.md)** — First-principles scientific motivation, Allocation/Retention/Retrieval decomposition, exact math of `G/M1/M2/S/B/D`, Dual-Chunk invariance, 2B layer mechanism audit, and positioning vs `GDN/GDN2/KDA/MoM/SSE/RAM-Net/PHBA`.
4. **[ARCHITECTURE_AND_KERNELS.md](file://<HANDOFF_DIR>/ARCHITECTURE_AND_KERNELS.md)** — Production Triton forward/backward kernels, zero-sync/zero-spill architecture, operator profiling breakdown, Wave 10A baseline timings, and exact line-level diagnosis of the 3 Wave 10A test failures.
5. **[EXPERIMENTS_AND_DECISIONS.md](file://<HANDOFF_DIR>/EXPERIMENTS_AND_DECISIONS.md)** — Raw-JSON verified results across 250M/500M/1B/2B/LC16K, same-pod 4K & 16K throughput, 500M 3-seed variance, Official `G64` vs `G64_opt` equal-wall-time distinction, causal interventions, AR/OW/streaming probes, and negative ablations.
6. **[NICEDATA_RUNBOOK.local.md](file://<HANDOFF_DIR>/NICEDATA_RUNBOOK.local.md)** *(local-only, NEVER upload to GitHub)* — Verified NiceData CLI invocation (`--args-file`), `/opt/kube/kubectl exec` across all 4 pods, `torchrun` IPv6 workaround on `worker-2`, Ceph caches, and 59 checkpoints (247 GiB).

### Auxiliary Structured Indices (Created During Deep Context Reconstruction)

- **[SOURCE_CODE_MAP.md](file://<HANDOFF_DIR>/SOURCE_CODE_MAP.md)** — Complete module classification (Production / Math Ref / Legacy / Retired / Wave 10A Unfinished / Tests) and step-by-step tracing of all 5 execution chains.
- **[RESEARCH_DECISION_LOG.md](file://<HANDOFF_DIR>/RESEARCH_DECISION_LOG.md)** — Chronological log of scientific, architectural, and kernel decisions (Dec 3 → Dec 10), supersession across the 9 guidance docs, and stop-loss lessons.
- **[EXPERIMENT_EVIDENCE_INDEX.md](file://<HANDOFF_DIR>/EXPERIMENT_EVIDENCE_INDEX.md)** — Full provenance table linking `run_id ↔ config ↔ seed ↔ tokens ↔ Git/Ceph SHA ↔ raw JSON ↔ checkpoint ↔ verdict`.
- **[OPEN_RESEARCH_QUESTIONS.md](file://<HANDOFF_DIR>/OPEN_RESEARCH_QUESTIONS.md)** — Unresolved scientific questions, mechanism anomalies (`L15/L17` hub concentration, seed variance, hard vs smooth Adaptive-K), and prioritized Round 2 hypotheses.
- **[READING_LEDGER.md](file://<HANDOFF_DIR>/READING_LEDGER.md)** — Exhaustive per-file verification ledger of everything read (100% of docs, 9 guidance docs + SHA-256, `Moe State.md` 120,343L, `State-MoE开题报告.pdf`, core code, raw JSONs).
- **[HANDOFF_READINESS_REPORT.md](file://<HANDOFF_DIR>/HANDOFF_READINESS_REPORT.md)** — Formal 14-point takeover readiness audit.
- **[HANDOFF_MANIFEST.json](file://<HANDOFF_DIR>/HANDOFF_MANIFEST.json)** — Machine-readable inventory of verified paths, Git SHAs, file SHA-256s, and readiness status.

---

## 2. Canonical Paths & Identifiers (Live Verified `2026-12-10`)

| Resource | Verified Path / Value |
| :--- | :--- |
| **Local Git Repo** | `<REPO_ROOT>` |
| **Branch** | `research/state_moe_gdn_round1` |
| **Local HEAD** | `65f1ec299c7ca9af345073b81e6b3c229b08b54f` (7 unpushed commits ahead of `origin`) |
| **GitHub Remote (`origin`)** | `ReyJerry/flash-linear-attention` (`e789f91a5d10d29420c90938c6f5fc480ebf5981`, verified via `git ls-remote`) |
| **Uncommitted Local Work** | 7 modified + 2 new Wave 10A files (backed up in `LOCAL_SNAPSHOTS/wave10a_backup_20261210/`) + 3 untracked Dec 8 run dirs |
| **Ceph Repo** | `/mnt/cephfs/akseli/flash-linear-attention-state-moe-round1` (`git HEAD=6563a903`, overlay files byte-identical to Mac Wave 10A) |
| **NiceData Target** | `model_id=2084508` (`fla3_0730`), `org_id=0`, `task_id=<REDACTED>`, `app=<CLUSTER_APP>`, `ns=<CLUSTER_NAMESPACE>` |
| **Live GPU Allocation** | 4 pods (`launcher`, `worker-0`, `worker-1`, `worker-2`) × 8× NVIDIA H20 (97.87 GiB, NV18) = **32× H20, 100% idle** |
| **NiceData CLI Client** | `<NICEDATA_CLI>` (use `--args-file <json>`) |
| **NiceData Skill** | `<LOCAL_GEMINI>/config/skills/nicedata-runner/SKILL.md` |
| **Ceph Checkpoints** | `/mnt/cephfs/akseli/state_moe_ckpts/` (59 `.pt` files, 247 GiB; 9 key ckpts header-verified resumable with optimizer + RNG) |
| **Ceph Data & Eval** | `/mnt/cephfs/akseli/state_moe_cache{,_512m,_1p5b,_3b,_confirmatory,_long64k}`, `fineweb-edu` (268G), `tokenizer/TinyLlama_v1.1`, `eval/{ruler,longbench,datasets}` |
| **Original Codex Archive** | `<LOCAL_DOCS>/Moe State.md` (120,343 lines, 13.29 MB, SHA-256 `950e751e...`) |
| **Original Proposal PDF** | `<LOCAL_DOCS>/State-MoE开题报告.pdf` (13 pages, author `akseli`) |
| **Persistent Antigravity Rules** | `<LOCAL_GEMINI>/config/rules/state-moe-research.md`, `$REPO/.agents/rules/state-moe-research.md` (git-excluded), `<HANDOFF_DIR>/GEMINI.md` |

---

## 3. Non-Negotiable Safety, Privacy & Scientific Guardrails

1. **No Destructive Git**: Never run `git reset`, `git clean`, `git push --force`, or overwrite uncommitted Wave 10A files. Never push to GitHub without explicit user instruction.
2. **No Secret / Internal Leaks**: Never read/print credentials, tokens, cookies, service tickets, or SSH keys. Never commit/push `NICEDATA_RUNBOOK.local.md`, `CURRENT_GOAL.original.local.md`, `LOCAL_SNAPSHOTS/`, weights, corpus, private logs, or internal cluster info to GitHub.
3. **Never Conflate Baselines**: Always keep **Official `G64`** (`fla/layers/gated_deltanet.py`, untouched `git diff` empty) strictly separate from **`G64_opt`** (`G64OptimizedLayer`, fused `abg` + `FusedRMSNormGated`).
4. **Honest Provenance**: Always record file SHA-256 hashes (not just Ceph `git rev-parse HEAD`, which stayed at `6563a903` during overlay syncs), `PYTHONPATH=$REPO`, `fla.__file__`, exact seed, token budget, and confidence intervals.
5. **Round 2 Hard Rules**: Pure Linear AND 1:1 SWA Hybrid (`W=2048`) only (NO SDM-aligned special hybrid); unified `seed=42`; max `1.3B` params; max train `T=8192`; NO subagents.


---

## Round 3 Final Status Banner (2026-12-15)

- **Round 3 Formal `/goal` is COMPLETED!** Read **`iteration/state_moe_gdn_round1/ROUND3_SYNTHESIS_REPORT.md`** and **`<HANDOFF_DIR>/RESUME_STATE.md`** first for the complete universal Dual-System Memory framework (`DS-GDN / DS-KDA / DS-GDN2`), all §2A–§2E forensic fixes, Pass #5B Adaptive-Window Triton (`2.22×` fwd / `1.93×` VJP / `+6.9%` e2e `1.3B` training) + Zero-Sync CUDA-Graph decode (`2.381 ms/tok`, `12.1×` vs Eager), and the `1.3B × 10.0B` Native-8K showdown (`Pure DS-KDA 16S+2R`: #1 overall `P8K=2.21208 [-9.9σ]`, #1 WT2 `10.02`, #1 LAM `38.8%`, #1 MCQA `50.97%`, beats `1:1 SWA Hybrid` `4B–9B` at `3.1×` smaller cache, ONLY model `>0` at `d=3072` `9.4%`; `Hyb DS-KDA-H 16S+2R`: `4.32×` 4K RULER, `9.7×` 4K NIAH, #1 FDA `23.4%` / SWDE `82.0%` / `d1536 10.2%`, `99.8%` BF16 parity). All **70** Round 3 `seed=42` runs (`112` jobs, `3,052.4` H20 GPU-hours) finished with `non_finite_count=0`, all 32×H20 GPUs are 100% idle (`0 %, 0 MiB`), and Official `fla/layers/gated_deltanet.py` remains 100% untouched (`6c0270ca...`).

## Round 2 Historical Status Banner (2026-12-11)

- **Round 2 Formal `/goal` is COMPLETED!** Read **`iteration/state_moe_gdn_round1/ROUND2_SYNTHESIS_REPORT.md`** and **`<HANDOFF_DIR>/RESUME_STATE.md`** first for the complete `DS-StateMoE-v2` breakthrough across Pure Linear & Standard 1:1 SWA Hybrid up to `1.3B`, the 4-way `E=16` `1.5-Entmax` causal ablation proof, all `55` Round 2 checkpoints (`/mnt/cephfs/akseli/state_moe_ckpts/r2/`), and recommended Round 3 next steps. All 32×H20 GPUs are cleanly released (`0` active processes), and Official `fla/layers/gated_deltanet.py` remains 100% untouched.
