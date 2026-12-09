# Historical documentation archive

The exact uploaded `bayesfl.zip` documentation snapshot is stored as
[pre_rebuild_20261209.zip](pre_rebuild_20261209.zip).
[INDEX.json](INDEX.json) lists all151 files with original relative path, byte size and SHA-256.
The archive preserves original line endings, repeated status paragraphs, historical manifests,
root package metadata and old instructions. These are evidence, not current operational guidance.

This one ZIP replaces a live tree of100 Markdown files. Historical `AGENTS.md` instructions remain
inert inside the archive; no active Codex workflow is installed.

## Browse without unpacking

```bash
python -B scripts/maintenance/history_docs.py list
python -B scripts/maintenance/history_docs.py search --text "CIFAR"
python -B scripts/maintenance/history_docs.py show --path docs/LOCKED_EXPERIMENTS.md
python -B scripts/maintenance/history_docs.py verify
```

Extraction is optional and must target a fresh outside-project directory:

```bash
python -B scripts/maintenance/history_docs.py extract \
  --destination "$HOME/DungNDH/bayesfl_archive/docs_reference_20261209"
```

The tool rejects unsafe ZIP paths, symlink entries and overwrites. Never extract this archive
over the active root: it contains superseded README/requirements/pyproject files.

## Where old information lives now

| Old family | Current owner / exact historical location |
|---|---|
| START_HERE, README, CHAT_HANDOFF, DECISIONS | CURRENT_STATE + WORKFLOW; full originals in capsule |
| COMMAND_RULES, RUNBOOK | WORKFLOW + RUNBOOK |
| DATA_AND_GIT, RESULTS_AND_PLOTTING | RESULTS_AND_GIT; old plot details in FedKLS topic |
| PVIFL_IMPLEMENTATION | PVI/LEGACY_PVIFL; full old spec in capsule |
| stage41/IMPLEMENTATION_V1 | PVI/METHOD + PVI/BENCHMARK |
| LOCKED_EXPERIMENTS, sparse/algorithm notes | FedKLS/README; exact old statements retained |
| wireless proposals/config/validation/results | wireless/README; complete subtrees in capsule |
| cleanup, install, change manifests | Capsule, original paths and hashes |
| EXPERIMENT_REGISTRY.json | Live compatibility JSON remains unchanged |
| tools/export_handoff.py | Live path retained, documentation/package references updated |

The migration also backs up the actual live docs/root files outside Git. That local backup may
contain server-only changes not present in the uploaded capsule. It is never auto-deleted.
The installer refuses unexpected document drift by default; explicitly allowing drift preserves
it in backup but does not assert it was merged into the new prose.

## Scope of verification

The capsule is a documentation snapshot, not the runtime source/results/dataset backup.
Source and completed results remain in the user's workspace and separate verified archives.
SHA-256 checks prove preservation of the provided bytes; no old experimental conclusion is
upgraded merely because it is now archived.
