# State MoE GDN Round 1 status

## Current state

- Phase: 0, repository and environment bring-up
- Research branch: `research/state_moe_gdn_round1`
- Upstream baseline: `de713d5bfddf1d7835258d259e63f75c19059f89`
- Repository: `ReyJerry/flash-linear-attention`
- Target model resource: NiceData model `2102819`, organization `0`
- Guidance snapshot: `docs/GUIDANCE_SHA256SUMS.txt`
- Results: no correctness, benchmark, or training result has been recorded yet

## Completed

- Created the branch from the fetched official FLA `main` commit.
- Recorded the three local guidance document SHA-256 values.
- Created the public experiment-recording layout without copying training data, weights, or private logs.

## In progress

- Push the clean baseline and initial research records.
- Inspect the upstream GDN, MoM, chunk/WY/UT, recurrent, and varlen interfaces.
- Verify the NiceData Pod topology, data format, software versions, and available training harness.

## Gates before long training

1. FP32 reference and gradient checks for each implemented State MoE path.
2. BF16 numerical checks and causal/sequence-boundary checks.
3. Warmed H20 forward/backward benchmark with explicit peak-memory and launch accounting.
4. Smoke training with a decreasing standard next-token CE.

## Evidence policy

Every run must have a unique run ID, code commit SHA, configuration, seed, effective token count, raw metrics, resource record, and an explicit terminal status. Missing measurements remain blank and are not inferred.

## Blockers

None recorded yet.

