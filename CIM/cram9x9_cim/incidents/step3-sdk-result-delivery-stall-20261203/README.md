# Step 3 Kaiwu SDK result-delivery stall incident

This directory is deliberately outside the formal training output. It records a
single SDK delivery stall and the exact deterministic recovery used by run
`cram9x9_cont_s48_l1_lr001_20261203a`. No file in the formal output was edited to create this bundle.

The remote platform reported step 3 / repeat 0 / task 2 as completed at
2026-12-03 10:20:30 CST, but the SDK did not save a local result. The last
durable optimizer/model/RNG checkpoint therefore remained step 2. Exact resume
used the same task names and matrices. Tasks 0 and 1 were read from their local
SDK checkpoints, while task 2 queried and retrieved the already-completed remote
task without a second submission.

`pre_restart/task_records/` contains verified reconstructions of the original
p0/p1 JSON records. Their exact SHA-256 values had been captured before resume;
the reconstructions match those hashes byte-for-byte. The schedule, input, raw,
and SDK-checkpoint copies are also hash-identical to the pre-resume observations.

The finalizer must be called with the SHA-256 of `recovery_attestation.json` and
the following explicit allowlists:

```text
--allow-local-checkpoint-takeover-slot step_0003_repeat_000_task_0000
--allow-local-checkpoint-takeover-slot step_0003_repeat_000_task_0001
--allow-remote-completed-retrieval-slot step_0003_repeat_000_task_0002
```
