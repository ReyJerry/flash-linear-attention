# M route audit

This is a read-only audit of the historical `M_shared_mom` run.

The checkpoint is **M2** under the refinement definitions. It uses one hidden-state linear router, hard Write Top-1, and soft Read Top-2. No separate M1 checkpoint or M1 training record was found.

The historical 340M checkpoint configuration uses `state_moe_use_short_conv=false`, `residual_scale=0.1`, `H=8`, `E=16`, `dk=64`, `dv=128`, and chunk size 64. The current layer constructor defaults differ on ShortConv and residual scale, so the historical run is not automatically an aligned refinement result.

The checkpoint weight probe found 24 router tensors with shape `[16, 1024]` and nonzero row norms. The embedding-row proxy activated all 16 experts in every layer. This proxy does not measure route statistics on sequence hidden states, so it cannot establish that the trained model avoids route collapse.

The historical layer has no separate continuous write gate. The projected beta controls the GDN update and is independent of the selected router score. Write Top-1 selection has no direct continuous gradient. M2 retains a continuous read-router path through the soft Read Top-2 weights. M1 would remove that direct path because Read Top-1 softmax is identically one.

The formal historical result is 249,954,304 tokens, train CE 3.2052, validation CE 3.4793387055 on 32,768 tokens, 22,330 tok/s/GPU, and 19.6761 GiB/GPU. These values remain historical evidence. The candidate is unresolved for refinement because sequence route histograms, effective State capacity, and an M1 comparison are absent.

The worktree changed during this audit. The current uncommitted M source now defaults to forced write-in-read coupling and a sigmoid selected-write gate. The CPU route smoke passed for the logic block with write-in-read rate 1.0 and finite selected-write-gate gradients. No training or checkpoint result corresponds to this new source state.
