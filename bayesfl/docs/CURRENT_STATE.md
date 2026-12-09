# Current state and continuation handoff

As of 2026-12-09. This is the single current-status page.

## Active objective and working directory

Work in `~/DungNDH/micl/bayesfl`. The temporary `bayesfl_review.*` workspace was for validation,
not a second permanent development branch. Check `PYTHONPATH` at every new terminal; an older
installation at `~/DungNDH/fedkls` has previously caused imports from the wrong repository.

Focus on **Stage 41 PVI-VI versus matched FedAvg**. Do not recommend more FOLA development
unless the user explicitly reopens it. Preserve finished FOLA/FedKLS and wireless work.
The current request is documentation and reproducibility consolidation, not new training.

## Completed

The separate `src/bayesfl/stage41/` implementation supports PVI-VI and matched ResNet-20
FedAvg in one logical-client process. CUDA smoke/resume and dense seed studies were run by
the user; the result exports were uploaded.

Initial dense tuning is complete. Freeze P04 (PVI R150/H150), P01 (PVI R200/H200), F04
(FedAvg R300/H300) and F02 (FedAvg R400/H400). The primary reference is the R200 budget;
R150 is the lower-budget reference. See [BENCHMARK](PVI/BENCHMARK.md) for exact values.

The documentation release re-read the selected 16 archives. It verified final statuses,
round counts, 704 local optimizer steps/round, client-row counts and embedded source hashes.
The compact benchmark deliberately omits client rows and checkpoints after those source checks.
It supports independent table/plot regeneration, not independent reevaluation of model weights.

## Not implemented or not established

- Sparse PVI / PVI-based FedKLS is a proposal, not an existing method flag.
- Wireless PVI is not implemented. Existing wireless code is the historical FOLA/FedAvg family.
- No original Stage 41 `fl.py`, `common.py`, companion partition JSON or original `model.pt`
  was supplied for independent reference-code/checkpoint equivalence.
- The original R600 four-seed reference result has not been independently reproduced here.
- Source/tests and record consistency do not prove all code bug-free.
- The current benchmark varies training seeds 0–3 on one fixed partition. It does not vary
  partition seeds; tuning used test metrics. Keep these boundaries without repeatedly
  redesigning the benchmark against the user's wishes.
- Fewer optimizer steps do not imply lower FLOPs, GPU time or energy: PVI steps cost more.

## Next work

Complete adoption of the new documentation and frozen metric collection. Verify plotting on
a second PC without datasets or checkpoints. Do not rerun completed dense experiments merely
because documentation moved.

Only after an explicit user request, design sparse PVI before implementing it: accepted
client-site synchronization, omitted-coordinate semantics, proper posterior scoring,
precision safeguards, bitmaps, BN/control bytes and dense-equivalence tests. Do not copy the
old FOLA reconstruction rule into PVI unmodified. No selector direction or sparse schedule is
frozen yet.

## Changes made by this documentation release

Root documents are archived; root package metadata moves to `packaging/pyproject.toml`;
pytest settings move to `tests/pytest.ini`. One compatibility-only edit teaches legacy
`main._project_root()` to recognize the relocated metadata. No trainer, reducer, optimizer,
model, dataset, Stage 41 module or recorded training result is changed.

The old exporter and registry paths remain for legacy/wireless callers. Exporter entry
documentation now points to this page and includes the relocated package metadata.
Actual datasets, outputs, logs, plots and historical checkpoints remain on the server.

## At the end of a future work session

Update this page's date and completed/next-work sections; update the owning method or benchmark
page only when its contract changes. Save commands/configs and execution evidence. A new chat
should receive this page, WORKFLOW, the relevant topic pages and a compact export—not a promise
that chat memory will retain unsaved decisions.
