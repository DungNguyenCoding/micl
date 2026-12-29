# Coding conventions

English documentation/comments; descriptive snake_case modules/functions/config keys, PascalCase types. Stable internal method IDs are separate from figure labels. Shapes and dtype are part of the numerical contract. The source uses Python 3.10+ syntax.

One owner for each mathematical operation. CLI scripts call source functions rather than duplicate algorithms. Unknown YAML keys fail instead of silently being ignored. Keep proposal definitions separate from profile choices. No hidden per-client score normalization, implicit damping, dataset re-partitioning or source-hash bypass.

Natural arrays named `dh` and `dl` mean changes of h and positive-precision coefficient lambda; the canonical block is `(dh,-dl/2)`. Undamped fp32 transmitted increments are promoted to float64 for scoring. Server sites/sums are CPU float64. Neural parameters, packets and rho moments are float32. Damping occurs once at commit. Zero transmission is an empty packet, not a bitmap-only message.

Use atomic file replacement for status/metrics/checkpoint pointers. Validate every packet against round/client/dimension/count. Mutate authoritative engine state only after the whole round and diagnostics succeed. On failure, restore the last durable checkpoint; retain stale fragments under local_only rather than mixing them with committed evidence.

Random streams are keyed by training seed, round and client/operation. Training, evaluation, selection and channels do not advance one another's random streams. Record differences from historical sequential RNG implementations; do not claim cross-hardware bitwise equality.

Keep scheduler/import-only tools separate from numerical source identity. Tests use synthetic labels and tiny models unless explicitly marked real. Do not turn synthetic evidence into official full_ results. New dataset/model changes require shape/layout/partition tests; new mathematics requires algebra and small exhaustive reference cases.

All supported entry points have --help. No filesystem deletion, environment upgrade, experiment launch or Git commit occurs merely from importing a module. The queue's default invocation is preview-only. Checkpoint retention is an explicit configured exception: only older local tensor checkpoints are pruned automatically, never numerical metrics. Final tensor retirement is explicitly authorized after verification/export; see RUNBOOK.
