# Simulation queue delivery contract

This document tells an assistant HOW to deliver a queue; RUNBOOK contains the executable interface.

## Required delivery content

A queue response must state the scientific question, dataset/model/partition, objective/profile, methods, case matrix, seeds, horizon/schedule, evaluation conventions, reused references, number of runs and rounds. Distinguish proposed numerical values from experimentally selected ones. Then provide source/install instructions if needed, preflight and preview, detached launch, controller and component monitoring, completion checks, resume, plots, export and exactly one archive to upload. Do not give unverified CLI flags.

## Runtime policy

`--gpus 0,1` keeps both physical GPUs in the scheduler's candidate set. `--gpus auto` uses all visible devices, so use an explicit set on a larger shared server. GPU sharing is enabled without a special flag. `--min-free-mib` is checked on every dispatch. An initially busy device automatically joins later when it satisfies the threshold. One job per GPU from this repository's queues; external jobs are never killed, paused or controlled.

OOM exits are identified by worker exit code 42 and typed status. Retry from the latest verified checkpoint after a cooldown, at most the configured number of retries; the run can migrate to another eligible GPU. An independent job continues after a failure. A dependent matched-count baseline waits for a completed, compatible FedSPT reference; an unrecoverable prerequisite failure blocks only its dependents. Persistent numerical/data errors are not automatically retried.

CPU test execution uses one `cpu` lane, not fake GPUs. Mock scheduler tests do not imply CUDA validation. Host RAM also matters because site/Adam state is deliberately on CPU; preflight reports a lower-bound state estimate, not peak RSS.

## Identity and conflicts

One exclusive controller lock per study and one run lock per output path. Children inherit controller/GPU-lane lock descriptors so an orphan worker cannot be overwritten by a duplicate controller. Never delete lock files as a recovery shortcut. Use the authoritative controller.pid and inspect processes. `nohup` launch logs are not the authoritative controller status.

Source, data, numerical configuration and key numerical-library versions are checked on resume. Queue options (GPU list, free-memory threshold, retry cooldown) do not change the learning method. A different requested end round may extend an individual run only within its already fixed LR horizon; a queue manifest is immutable.

## Approval sequence

Unit/algebra verification → synthetic operational queue → real two-round CUDA smoke with stop/resume → real short pilot → approved main matrix. Full configuration files are templates, not launch authorization. No code silently launches a full benchmark. Main runs must preserve one declared profile across methods and paired seeds.

## Completion and review

Require all requested runs COMPLETE at the expected horizon and successful numerical verification. Controller COMPLETE and export COMPLETE are separate. A failed export is repaired by rerunning analysis/export, never by retraining completed runs. Review ZIPs omit datasets/checkpoints and contain numerical/source identities. Intermediate exports are explicitly partial observational snapshots, not checkpoint backups.

## Storage and official phase (0.1.2)

Before each queue, estimate final checkpoint storage plus active previous/temporary writes, check actual disk availability and enforce the declared headroom. Use completed-only keep-final maintenance where necessary (RUNBOOK). No final tensor deletion without a separate explicit apply and verified completed review export. All seed0 full-horizon Section VI groups must be reviewed before seeds1–3 expansion. Use new official configs against the frozen centered prior, not old zero-prior/sweep templates. Preserve numerical records even if scientific results are unfavorable.
