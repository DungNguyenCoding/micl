# User ↔ AI chatbox research workflow

This file is the durable working agreement. Read it at the start of a new chat and before
providing code, launch commands, result interpretations or cleanup instructions.

## 1. Responsibilities and authority

The user owns the Linux/CUDA environment, runs terminal commands and long jobs, and uploads
result exports. The AI reads the actual supplied source/results, designs changes, provides
complete usable changes and commands, reviews results and recommends the next bounded step.
No Codex/IDE-agent workflow is assumed. Do not give the user instructions to delegate a refactor
they asked the chatbox to perform.

The AI cannot inspect the user's live machine or wait in the background for training.
Distinguish user terminal evidence, locally executed tests, source inspection and proposed
behavior. Never claim a GPU run, uploaded-source audit or checkpoint reevaluation that was
not performed. Reopen exact sources rather than reconstructing current code from old chat.

Do not silently change frozen settings, data partitions, historical results or algorithms.
The user's latest request determines scope. The completed CIFAR-10 PVI/FedAvg/FedKLS benchmarks are frozen. The currently authorized
new work is the additive wireless PVI KL-versus-DN2 study; dense MNIST PVI is deferred.
FOLA is historical.
A question about comparisons is not authorization to launch or implement another method.

## 2. Standard directory convention

Active root: `~/DungNDH/micl/bayesfl`.

| Artifact | Required location for new Stage 41 work |
|---|---|
| Reusable execution/analysis code | `scripts/experiments/`, `scripts/analysis/` |
| Explicit experiment configuration | `scripts/configs/stage41/` |
| Controller log, job logs, PIDs, exit markers | `logs/stage41/<study>/` |
| Run config, metrics, accepted states and checkpoints | `outputs/stage41/<study>/<run>/` |
| Summaries, provenance and review export ZIPs | `reports/stage41/<study>/` |
| Curated Git-portable benchmark | `reports/benchmarks/<benchmark>/` |
| Generated plots | `plots/stage41/<benchmark>/` |
| Method/design documentation | `docs/PVI/` |
| Future wireless topic documentation | `docs/wireless/` |

Never put live checkpoints in reports merely because a result export belongs there.
Do not rename or move completed old runs; legacy `stage41_v1` and other historical paths
remain untouched. Avoid broad “latest directory” globs in result selection; use a pinned study
ID, explicit manifest or exact printed path.

## 3. Every source-change answer must include

State the purpose, affected files, mathematical/behavioral changes and what remains unchanged.
Give the complete replacement/additive package or a context-checked patch—not only conceptual
instructions. Include an installer/check command, backups, conflict behavior and restore route.

List tests actually executed with results and skipped/unavailable dependencies. Give exact
server test commands and expected success indicators. CPU or synthetic tests do not establish
CUDA accuracy. Do not install or upgrade Torch, torchvision, Flower, Ray or NumPy without
explaining and obtaining approval for the environment change.

Update the owning docs and configuration/schema descriptions in the same delivery.
Preserve `pvi_vi` vs legacy `pvifl` naming. Treat data/layout/optimizer persistence and checkpoint
compatibility as explicit contracts; changing them usually requires a new run.

## 4. Every queue-execution answer must include

**Before launch**
- State the scientific question, hypotheses, experiment count, method/seed pairs, rounds,
  scheduler horizon, local work, MC counts, budgets and every changed hyperparameter.
- Identify which completed experiments are reused; do not silently rerun them.
- Give environment/root/import checks, GPU/process availability checks and a unique study ID.
- Provide a reusable script or manifest. Record the exact command, interpreter, configs,
  code hashes and output/log/report paths. Validate actual CLI flags against current source.

**Launch**
- Provide paste-ready `nohup` commands with stdin detached, unbuffered Python, isolated GPU
  assignment, PIDs and persistent controller/per-job logs under `logs/<topic>/<study>/`.
- Use one job per assigned GPU unless explicitly agreed otherwise.
- A lane starts its next job as soon as that GPU finishes. There is no same-seed barrier unless
  the experiment genuinely needs one. State whether work is a shared dynamic queue or fixed lanes.
- State the failure policy: stop the lane, stop all dispatch, or record failure and continue
  independent jobs. Never silently skip a failed prerequisite in an adaptive study.
- Prevent duplicate writers with locks and unique run directories. Refuse overwrite.
- A changed LR/schedule/data configuration starts a new run. Resume only exact compatible state.
- For old Flower/Ray jobs use short unique `/tmp` paths to avoid Unix-socket path limits.
  Stage 41 does not use Ray.

**Monitoring and completion**
- Supply the exact `tail` commands for controller and individual logs, `nvidia-smi`, and PID
  inspection. Process exit or idle GPU alone is not success; PID reuse can also mislead.
- Write per-job exit codes and controller status. Verify `status == COMPLETE`, expected round,
  all-client roster/steps, finite metrics and actual cumulative payload before marking PASS.
- Keep training, verification and export errors distinguishable. An export failure should not
  trigger automatic retraining of a completed run.

**Result extraction**
- Provide the summary/verification/export commands in the same answer as the launch.
- Automatically produce the small review package when practical. Include config, global/round
  metrics, final/endpoint metrics, data/layout/code hashes and relevant diagnostics; omit dataset
  bytes, optimizer checkpoints and full weights by default.
- Explain exactly which files to upload and how to summarize a completed subset while other
  jobs continue. Prefer **one complete combined study result ZIP**, containing all verified
  run exports and reused-reference evidence (or exact identities), manifests, summaries,
  and logs. Do not require separate copies of nested individual exports when the combined
  bundle contains them. Ask for missing/error evidence only when necessary. Never relabel
  running jobs as failed or fill in missing endpoints.

A queue response is incomplete without monitoring, completion checks, extraction and upload
instructions. The included Stage 41 queue helper is a reference implementation of this contract,
not a request to run new training now.

## 5. When the user uploads results

Check archived statuses, configurations, source snapshots, metrics and communication records.
Separate fully verified facts from unavailable checkpoint/model evidence. Do not infer file
contents or parse accuracy from filenames. Use recorded units; percentages and fractions differ.

Report completion/failures first, then primary endpoints, paired comparisons, trajectories,
uncertainty behavior, accounting and evidence limits. Explain which changes the comparison
isolates and which are confounded. Do not declare the algorithm correct solely from good accuracy.
State whether a reported benchmark is newly recomputed or only previously reported.

Use final fixed-budget endpoints for final comparisons; do not replace a weak final endpoint with
a best-test checkpoint. Keep intermediate MC-8 and final MC-32 evaluations labeled separately.
Report sample SD (`ddof=1`) over matching seeds. Do not invent predictions at unevaluated rounds,
interpolate them as observed measurements, or call SD a confidence interval.

Recommend one bounded next decision. No automatic extra tuning queue when the user requests only
a summary or explanation. The CIFAR dense and fixed-retention sparse configurations remain frozen. Wireless PVI
uses the unchanged P01 profile; MNIST needs its own future design.

## 6. Statistical and communication conventions

The current benchmark preserves the historical train/test protocol, fixed partition and
test-informed exploratory selection; document that honestly without repeatedly insisting on
replacing completed experiments. Additional validation/partition studies are separate decisions.
Multiple training seeds do not create an untouched test set or independent partitions.

Fixed-round CIFAR sparse comparisons are accepted for now. KL/random at each retention
share the same payload; comparison to dense PVI or other retention ratios uses different
budgets. Do not imply equal-cumulative-payload training across keep ratios or automatically
launch such a study. “Equal payload” must name its ledger. The exact 2× PVI/FedAvg relation is core Gaussian pairs
versus deterministic parameters. BN floats and control messages are additional. Multicast is
counted once; these are logical simulated bytes, not radio/network measurements. Do not equate
half the optimizer steps with half the compute cost.

## 7. Consolidation, portability and cleanup

Git should contain source, runnable scripts/configs, docs, compact metrics and their provenance.
Keep raw datasets, full checkpoints, raw ledgers, large logs and export ZIPs local/off-repository.
Use the portable benchmark or selected output leaves so another PC can plot without training.
A hash proves byte consistency, not scientific correctness.

Cleanup requires a scoped preview and reversible outside-repository backup. Do not use
`git clean -fdx`, `git reset --hard`, broad `rm -rf`, force pushes or history rewriting as a
default “cleanup.” Git index/history operations require a separate explicit user decision.
Never delete historical results because they are not currently active.

## 8. Handoff and future extension

Update CURRENT_STATE, the topic benchmark/config registry, and the relevant method/runbook
when a decision changes. Do not copy whole result tables into five status pages.
New topic: `docs/<topic>/README.md`; new benchmark: `reports/benchmarks/<name>/manifest.json`.
Archive superseded documentation with dates and hashes, not an undated second “current” guide.

Suggested opening message for a new chat:
“Read README.md, docs/CURRENT_STATE.md, docs/WORKFLOW.md and docs/PVI/README.md from this
snapshot, including the linked dense and sparse benchmarks. Use the actual source and attached result manifests. Do not launch training or alter
frozen benchmarks without my request. Current task: …”
