# G control provenance audit

The historical G 250M summary is retained as evidence for loss, memory, and its original 16-GPU reported throughput. Its summary does not record the model dimensions or a complete run manifest. The fairness audit reconstructs H=8, dk=64, dv=128, ShortConv, and 24 layers from source/config evidence. The standalone agent-G config describes the intended G64 refinement control with a different manifest SHA.

The historical throughput is not used as the strict refinement denominator. A warmed G64 end-to-end benchmark at the same topology, batch, data path, and logging protocol is still required.
