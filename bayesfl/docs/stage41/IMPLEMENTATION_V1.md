# Stage 41 v1: additive research implementation

This add-on leaves the December 7 reference snapshot unchanged. It is a separate logical-client, single-process simulator, not a registered Flower method. Run `python -m bayesfl.stage41.runner`. No existing `method: pvifl`, FOLA, FedAvg or FedKLS paths have changed. Reference basis: `reference_spec.txt`, especially §§2–9 and §12. The deterministic comparator is a new matched ResNet-20 FedAvg control, not the old BasicCNN baseline.

## Verified contract

- 100 fixed clients, 10,000 balanced CIFAR-10 images, exact reported Dirichlet(0.1) subset-space hash, 704 optimizer steps/round at E2/B32. Independent original-image verification requires the actual companion JSON. No data downloads.
- ResNet-20 option-A shortcuts, 19 biased Bayesian convs + FC, 269,034 Gaussian coordinates, 19 deterministic BN layers, 1,376 BN affine scalars and 1,376 running-stat scalars. Canonical fc-first layout. Flipout with per-example signs and unflipped, shared bias noise.
- Zero-mean prior sigma=.05, initial posterior means from the specified random initialization, global sigma=.01 reconstructed using n_k/N-initialized sites. The sites are initialization guesses, not learned evidence. `softplus(rho)` uncertainty; shared global initialization every round; floored cavity context.
- CE + .1/n_k KL, detached mean in KL; fresh SGD momentum=.9, exact proximal step outside the momentum buffer; persistent per-client Adam moments and counters, reset rho values from global posterior; no PVI weight decay/clipping. E2, B32, skip singleton batches, both cosine schedules (base .08/.001, horizon 500, floor 1%).
- Signed fp32 sites, fp64 sums, damping .03; per-coordinate rejection for all clients when proposed precision <= prior floor. Sample-weighted BN affine and running-stat averaging. Mean network and MC probability averages from raw global state; no BN re-estimation/EMA/SWA. MC8 at R1 and every 10 rounds, MC32 at final and fixed comparison endpoints.
- A logical multicast packet contains global mean/precision and BN floats once. Each client reconstructs its cavity from the common packet and its own accepted site, returns a candidate damped site and BN. Separate client/server accepted-site tensors are checked after the shared commit mask. Version/ID checks reject stale/missing/duplicate updates. Actual fp32 tensor byte counts are logged. The no-rejection control ledger counts an 8-byte downlink version, 12-byte uplink version+client ID per client and 9-byte multicast commit; rejected coordinates add a packed mask. BN counters are set locally (fixed BN momentum=.1), not transmitted. No physical network/framing/retry costs are measured. Reference mode uses fp64 global snapshot, no transport ledger (a numerical control only).

## Known differences and limits

The original `fl.py`, `common.py`, companion JSON and `model.pt` are not provided, so this is a report-based reimplementation, not independently verified identical original code. Exact original constructor RNG consumption and diagnostic evaluation order are unknown; evaluation RNG is intentionally isolated to avoid changing the training trajectory when resuming/reporting. The dummy deterministic constructor is instantiated before the target model; matched PVI/FedAvg mean initialization is tested. Local SGD/Adam are PyTorch standard optimizers. Float32 transport of global mean/precision can introduce small differences from the reported fp64 reference. Server candidate sums and BN averaging use fp64 reductions, then BN/sites are float32. Synthetic CPU parity tests do not establish GPU learning or reference accuracy. BN names in `eval-reference` must match the actual checkpoint; it rejects unknown keys instead of guessing. It uses tensor-only safe checkpoint loading. 

The primary planned comparison is PVI R200 vs FedAvg R400 at **core parameter payload only**, with R150 vs R300 secondary. This is exactly 2x per round. Including BN floats gives R397 and R298 respectively; modeled control bytes are separately logged and excluded from the exact-2x claim. The baseline LR .08 and no weight decay are only initial controls; competitive FedAvg tuning and training-only validation are needed before a performance claim. The reference's 63.51% MC32 is an R600 four-seed mean, not an R200 target. The report's R50 mean MC8 is 49.7%, R200 is 51.1%; use these as approximate sanity checks, not hard seed-0 criteria. No tuning or GPU accuracy has yet been measured by this package.

## Commands

From the installed workspace, set `export PYTHONPATH="$PWD/src"`; use the original dataset directory if this is a separate cleaned review tree. Run the unit tests first:

```bash
python -B -m pytest -q tests/test_stage41_v1.py
python -B docs/tools/verify_reference_snapshot.py
```

For real data use `--data-root "$HOME/DungNDH/micl/bayesfl/data"`. Add `--reference-json /path/to/partition_alpha0.1_partseed0.json` to both training and later resume commands if you actually have the independent original file. Run PVI R1 then R2 with `--resume` (all other flags same) and FedAvg R2 in independent run directories. Do not evaluate synthetic test-only results as CIFAR-10 results.

```bash
ROOT="$PWD/reports/stage41_v1/smoke_seed0"
DATA="$HOME/DungNDH/micl/bayesfl/data"
mkdir -p "$ROOT"
CUDA_VISIBLE_DEVICES=0 python -u -B -m bayesfl.stage41.runner train --data-root "$DATA" --run-dir "$ROOT/pvi" --rounds 1
CUDA_VISIBLE_DEVICES=0 python -u -B -m bayesfl.stage41.runner train --data-root "$DATA" --run-dir "$ROOT/pvi" --rounds 2 --resume
CUDA_VISIBLE_DEVICES=1 python -u -B -m bayesfl.stage41.runner train --data-root "$DATA" --method fedavg --run-dir "$ROOT/fedavg" --rounds 2
python -B scripts/stage41_smoke_check.py --root "$ROOT"
```

Resume extends the target horizon without modifying the scheduler. It checks config, data hashes, code hashes and runtime metadata; optimizer and RNG state are stored in the atomic latest checkpoint. CSV histories are restored from the committed checkpoint. A complete run is resumable; a failed process does not overwrite historical source/output directories. For an optional reference checkpoint evaluation: `CUDA_VISIBLE_DEVICES=0 python -B -m bayesfl.stage41.runner eval-reference --data-root "$DATA" --model /path/to/model.pt`. Check the reference's mean-network metric first. No reference checkpoint was available for validation here.

After R2 checks and review, extend the exact same PVI run to R50 to validate the learning trajectory before committing to R200 and matched FedAvg budgets. `--core-budget` optionally stops before exceeding a core-array cap; use `--rounds 400 --core-budget 43475894400` for the primary FedAvg control once its settings are chosen and fixed. For a shorter cosine horizon or different hyperparameters use a new run directory; do not resume under changed hyperparameters. Export compact results with `python -B -m bayesfl.stage41.runner export --run-dir PATH`. Large optimizer/site checkpoints remain local.
