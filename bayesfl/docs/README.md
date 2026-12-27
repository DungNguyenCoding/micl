# Documentation map

Updated: 2026-12-21. This is the current navigation layer; historical status statements do not
override [CURRENT_STATE.md](CURRENT_STATE.md).

## Read in this order

1. [CURRENT_STATE.md](CURRENT_STATE.md): what is implemented, completed, selected and still unknown.
2. [WORKFLOW.md](WORKFLOW.md): the agreement between the user and AI chatbox, including what every
   code delivery, queue command and result analysis must contain.
3. [PVI/README.md](PVI/README.md): topic entry point; [dense benchmark](PVI/BENCHMARK.md)
   and [sparse benchmark](PVI/SPARSE_BENCHMARK.md) preserve completed CIFAR evidence.
4. [RUNBOOK.md](RUNBOOK.md): execution, monitoring, restart and export operations as needed.

## One authoritative home per subject

| Document | Owns |
|---|---|
| [CURRENT_STATE](CURRENT_STATE.md) | Current research decisions and next authorized work |
| [WORKFLOW](WORKFLOW.md) | AI/user responsibilities and response requirements |
| [REPOSITORY_MAP](REPOSITORY_MAP.md) | Folder roles, entry points, environment/metadata locations |
| [RUNBOOK](RUNBOOK.md) | Operational commands and failure handling |
| [RESULTS_AND_GIT](RESULTS_AND_GIT.md) | Portable evidence, Git allowlists, size guards, cross-PC use |
| [PVI/README](PVI/README.md) | PVI topic entry point and extension boundaries |
| [PVI/METHOD](PVI/METHOD.md) | Stage 41 mathematics, model, training and communication contract |
| [PVI/BENCHMARK](PVI/BENCHMARK.md) | Locked profiles, verified selected results and comparison limits |
| [PVI/INSPECTION_R200](PVI/INSPECTION_R200.md) | Completed bounded seed-0 historical inspection |
| [PVI/SPARSE_FEDKLS](PVI/SPARSE_FEDKLS.md) | Sparse site protocol and reproduction contract |
| [PVI/SPARSE_BENCHMARK](PVI/SPARSE_BENCHMARK.md) | Frozen CIFAR fixed-round sweep and multiseed evidence |
| [PVI/LEGACY_PVIFL](PVI/LEGACY_PVIFL.md) | Earlier `pvifl` implementation and diagnostic history |
| [FedKLS/README](FedKLS/README.md) | Original FOLA/FedKLS profiles, reconstruction and historical tooling |
| [wireless/README](wireless/README.md) | Historical FOLA wireless evidence and current extension navigation |
| [wireless/PVI_JOINT_ALLOCATION](wireless/PVI_JOINT_ALLOCATION.md) | New PVI allocation method, schemas, gates, commands and limitations |
| [archive/README](archive/README.md) | Exact old document capsule, index, extraction and provenance |

Together with this index, active guides are organized by topic; the completed R200 inspection guide remains historical. The old
151-file documentation snapshot is one compressed, indexed archive, not 100 competing
current Markdown pages. Its text can be searched without extraction.

## Extend without rebuilding a maze

A topic begins with `docs/<topic>/README.md`. Add `METHOD.md`, `BENCHMARK.md`, or a runbook only
when that content genuinely needs its own owner. Use `docs/PVI/` for current PVI and
`docs/wireless/` for a future radio extension; keep the exact Linux case.

Put large results, logs and figures outside docs. Store machine-readable configurations under
`scripts/configs/<topic>/` and frozen metric collections under `reports/benchmarks/`.
A new result changes the benchmark evidence and current status; it does not duplicate the
whole method description. A superseded design is archived and explicitly dated.

`EXPERIMENT_REGISTRY.json` and `tools/export_handoff.py` remain at their old paths for
historical script compatibility. They are not the current PVI run registry.

## Evidence precedence

For observations: exact source snapshot + saved config + raw metrics > derived summaries >
historical narrative > chat memory. For future intent: the user's latest explicit decision.
Record a conflict and its resolution; do not silently alter historical metrics or hashes.
A reported prior test pass is not a new test execution.
