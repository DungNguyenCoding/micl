# Results, Git safety and cross-PC reproducibility

Goal: commit enough evidence to regenerate tables/plots, **not** every training artifact.
The Git repository may contain other projects. All cleanup/index decisions must be scoped.

## 1. Three different forms of reproducibility

| Goal | Required files |
|---|---|
| Replot/analyze recorded metrics | code, configs, raw global/round/endpoint CSVs, final metrics, partition/layout/status metadata, provenance |
| Reevaluate trained weights | above + model checkpoint + dataset + exact evaluation code/environment |
| Resume identical training | accepted global/client sites, optimizer states, RNG, BN, committed history and exact compatible code/data |

The frozen Stage41 collections support the first goal. `stage41_dense_v1` preserves 16
completed dense/FedAvg runs; `stage41_sparse_r200_v1` preserves 22 unique sparse runs and
references four already frozen dense P01 seeds without duplicating those runs. Each includes
exact source/partition identities, configuration and recorded metrics/ledgers. Both omit
model/checkpoint tensors, raw client diagnostics and execution logs. Do not claim the other
two goals from a Git metrics clone.

## 2. New .gitignore policy

The old file both allowed `outputs/run*/**` and later excluded `/outputs/` entirely. It also used
an unanchored `data/` rule, which can hide Python source directories named data. The replacement
uses `/data/` and explicitly keeps source data modules eligible.

**Eligible for Git (still review before adding):**
source, tests, scripts/configs, current docs, small selected global/round/endpoint and wireless
metrics, saved configs/status/partition/layout metadata, exact small partition arrays, compact
summary/trajectory tables, curated `reports/benchmarks/`, and selected `plots/publication/` figures.

**Local/off-repository:** raw datasets, all checkpoints, resume directories, raw event ledgers,
client metrics, logs, PIDs/locks, source backups, export ZIPs and uncurated plots.
One explicitly named exception is the roughly1MB historical documentation capsule.
Small test-fixture NPZs and `outputs/partitions/*.npz` are exceptions, not permission for all NPZs.

The output directories remain traversable so allowed leaves can be committed. A blanket
`/outputs/` rule would prevent those exceptions from working.
No raw result is deleted or moved by .gitignore.

## 3. File sizes and already tracked objects

Ignore patterns work on path names, not file sizes. A large `.csv` can still be eligible.
GitHub blocks ordinary Git blobs larger than100MiB; this project uses a more conservative
**20MiB per-file guard**. Do not convert checkpoints into CSV/base64 to circumvent it.

`.gitignore` does not remove already tracked objects or clean old commits.
Run the audit before committing and before pushing:

```bash
python -B scripts/maintenance/check_git_payload.py --staged
python -B scripts/maintenance/check_git_payload.py --tracked
python -B scripts/maintenance/check_git_payload.py --outgoing --base origin/main
```

Staged checks inspect **index blobs**, not only current working files. Tracked checks identify
previously tracked files now prohibited by policy. Outgoing checks inspect all outgoing
repository objects, including older commits, because any can cause a remote rejection.

Optional local hook installation:

```bash
python -B scripts/maintenance/check_git_payload.py --install-hook
```

It refuses to overwrite an existing unrelated hook or configured hooksPath. Other clones need
their own installation. Hooks can be bypassed; manual audits remain useful. No Git commit,
push, history rewrite or index removal is performed by these commands.

To inspect potential index-only removal candidates without changing anything:

```bash
python -B scripts/maintenance/check_git_payload.py --tracked \
  --write-untrack-plan reports/maintenance/untrack_candidates.nul
```

Review the audit output. Applying removals is a separate user decision. Do not indiscriminately
untrack all outputs: small metrics needed for plots are intentionally allowed. For an existing
oversized outgoing commit, a later delete commit is not enough; diagnose unpublished history
separately with backups. This documentation installer does not repair that history.

## 4. Preserve exact metric bytes

`outputs/.gitattributes` and `reports/.gitattributes` prevent newline normalization of selected
hash-sensitive evidence. `docs/.gitattributes` protects the reference report/archive/legacy
registry. No new root `.gitattributes` is needed.
Do not normalize old event ledgers or hashes merely to pass a resume checker.

When committing a selected run, explicitly add its small files rather than `git add .`:
global/round/endpoint metrics, run_config/resolved_config, final/status/partition/layout metadata.
Use `git diff --cached --stat`, the size guard, and `git status` before committing.
Inspect environment metadata for private paths or credentials before sharing.

## 5. Portable benchmark and existing plot scripts

The frozen Stage41 collection contains exact raw evidence and a manifest with original export
names/SHA-256s, individual file sizes/hashes, run IDs, groups and seeds. Its plotter resolves paths
relative to the collection and needs no `/home/micl/...` path. `manifest.json` is the authority;
directory names alone do not select a result.

For ordinary output-based plotters, Git now permits the relevant CSV/config/metadata leaves at
their original relative paths under `outputs/`. The old single-seed FedKLS plotters can therefore
find the same directory layout on another PC. Some old multiseed summaries contain absolute
`run_dir` fields; those require explicit path mapping or regenerated summaries. Do not silently
edit original run metadata or claim every historical script is path-independent.

Generated review ZIPs may include large diagnostics useful for the chat; they stay outside Git.
For a completed study upload only its combined ZIP (if present and complete), rather than
also uploading its nested individual simulation exports. For portability, commit the compact
benchmark directories and their analysis code, not those ZIPs. The sparse capsule uses the
existing allowlist and `reports/.gitattributes`; no .gitignore change is needed.
A curated benchmark is a deliberately smaller, checked selection, not an arbitrary compressed
copy of `outputs/`. A summary alone is not enough to reproduce the trajectory plot: retain its
raw trajectory and byte ledger too.

## 6. Authoritative external guidance

Verified against official documentation on2026-12-09:
- Git ignore patterns / tracked-file behavior: https://git-scm.com/docs/gitignore
- Hook behavior and bypasses: https://git-scm.com/docs/githooks
- GitHub large-file limits: https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github

These links describe Git/GitHub behavior. The20MiB guard, allowlist and capsule layout are
project choices, not GitHub requirements.
