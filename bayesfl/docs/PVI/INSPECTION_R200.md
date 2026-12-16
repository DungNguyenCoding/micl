# R200/H200 seed-0 Bayesian inspection

Status: **completed seed-0 historical inspection; no further FOLA or alpha=.01 runs requested**.
User requested a bounded FOLA comparison without tuning, and a PVI/FOLA comparison at stronger
heterogeneity. No FOLA redevelopment or further dense PVI tuning is implied. R200/H200 is the
primary future PVI profile. Preserve the frozen 16-run benchmark, including R150, unmodified.

## Fixed design

| Case | Method | Alpha | Run | Status |
|---|---|---:|---|---|
| PVI_a01 | pvi_vi | .1 | frozen P01_s0 | completed: 59.52% MC32, 59.17% mean |
| FOLA_a01 | fola paper_reference adaptation | .1 | R200 | completed: 52.71% mean |
| PVI_a001 | pvi_vi | .01 | R200 | completed: 10.82% mean, 10.28% MC32 |
| FOLA_a001 | fola paper_reference adaptation | .01 | R200 | completed: 15.21% mean |

All use seed 0, subset seed 0, partition seed 0, the same 10,000 class-balanced CIFAR-10 training
images and official test set, normalization, no augmentation, ResNet20 option-A shortcuts,
canonical 269,034 mean coordinates and deterministic BN. 100 clients, all participate,
E2/B32, mean LR .08, momentum .9, zero weight decay, no gradient clipping, H200 and floor .01.
PVI uses unchanged P01 training (rho LR .001, beta .1, damping .03, prior sigma .05, sigma0 .01).
FOLA's posterior curvature is independent of PVI's variance initialization. Both use the
Stage41 round-indexed cosine schedule, not the older legacy FOLA schedule convention.

## Alpha .01 requires an explicit repair

Use the same class-wise Dirichlet allocation with independent RandomState(0). The raw .01 draw
has 49 empty clients, 12 singleton clients, and 994 max samples. Keeping the fixed 100-client
roster and existing BN-safe local updates requires at least two samples per client. For each
underfull client in ascending ID, transfer one random sample at a time from the current largest
client (lowest ID tie), using independent RandomState(12345), until size 2. This transfers 110
of 10,000 images; nothing is duplicated or discarded. Sort final lists. This is a *repaired*
alpha=.01 experiment, not an untouched Dirichlet draw. Both new .01 runs must share identical
raw and repaired allocation. Alpha=.1 retains the original partition exactly.

| Statistic | .1 | repaired .01 |
|---|---:|---:|
| Empty/singleton before repair | 0/0 | 49/12 |
| Min/median/max after repair | 4/70/702 | 2/2/935 |
| Mean classes/client | 4.06 | 1.61 |
| Optimizer steps/round | 704 | 786 |
| Examples processed/round | 19,990 | 20,000 |

The step-count difference follows unequal local batch counts; it is not a training-epoch
change. Both methods at each alpha use the same number of steps and samples. PVI's original
`optimizer_steps` and singleton-remainder skip are reused. The .01 subset-index SHA256 is
`d1ac8d3fb681a9694c52ce8a929db551d4034b93b93c61ba76bb8fb8f71d7f73`.
The preflight reproduces the raw/repaired hashes. Actual data loading also compares the
exact original image assignments and image-byte hashes with the frozen alpha=.1 capsule.

## FOLA adaptation and fixed parameters

Reference the historical `src/bayesfl/training/fola.py::_train_fola_paper_reference` and
`src/bayesfl/posterior/aggregation.py::aggregate_fola`. The archived selected CIFAR
`run_confirm_newsrc_cifar_basiccnn_a0p01_fola_cos400_n20_f1_seed0_e10_b32_lr002_lam0p01_r150_20261010_195905/resolved_config.yaml`
uses prior_lambda=.01, initial_precision=0, aggregation_epsilon=1e-5, paper_mean_only_eval=true.
Use these once for both alpha values, rather than tune or claim optimality on ResNet20.

At round r (1-based), each client's mean starts at the global mean. Per batch, accumulate raw
curvature `omega_local += (b/n_k)*grad(CE)^2` from task gradients only, starting with the global
omega. Train on `CE + .01/(2*r)*sum(omega_global*(mu-mu_global)^2)` with the shared SGD
settings. The server computes `omega_g=sum(n_k/N*omega_k)` and
`mu_g=sum(n_k/N*omega_k*mu_k)/(omega_g+1e-5)`. No PVI site, cavity, rho Adam, proximal step,
variance flooring or artificial precision matching is introduced. Raw zero curvature is allowed,
including at initialization; it is not a proper Gaussian precision, and the epsilon shrinkage
at low curvature is part of the historical reducer. FOLA uses deterministic mean-only evaluation,
not MC sampling from an unjustified variance calibration. This is a faithful adaptation of the
historical core equations, not an identical legacy experiment: Stage41 BN is excluded from
curvature and prior loss, trained using CE, and sample-weighted on the server exactly like PVI BN.

Primary direct accuracy comparison: posterior-mean networks for both methods. Also report PVI
MC8 curves and MC32 endpoint separately. NLL/ECE are available for the mean networks and PVI
predictive distribution. The frozen P01 MC32 figure must not be confused with its mean accuracy.
No tuning, extra seeds, FedAvg reruns, or causal conclusions about the isolated PVI mechanisms
from this single exploratory comparison.

## Historical operational contract (not a new launch request)

New additive modules: `src/bayesfl/stage41_inspection/`. The frozen `stage41/` and legacy
FOLA sources are unchanged. Queue plan: `scripts/configs/stage41/inspection_r200.json`;
queue: `scripts/experiments/stage41_inspection_queue.py`. All actual training uses the original
PVI Engine for PVI and the independent FOLA engine for FOLA, never Flower/Ray.

```bash
cd ~/DungNDH/micl/bayesfl
conda activate dungndh
export PYTHONPATH="$PWD/src"
python -B -m bayesfl.stage41_inspection.runner preflight
python -B -m pytest -c tests/pytest.ini -q tests/test_stage41_inspection.py tests/test_stage41_v1.py
STUDY="inspection_r200_seed0_$(date +%Y%m%d_%H%M%S)"
python -B scripts/experiments/stage41_inspection_queue.py --study "$STUDY"
# Check nvidia-smi and free space before opt-in launch.
mkdir -p "logs/stage41/$STUDY"
nohup python -u -B scripts/experiments/stage41_inspection_queue.py \
    --study "$STUDY" --gpus 0,1 --launch \
    > "logs/stage41/$STUDY/controller.log" 2>&1 < /dev/null &
echo "$!" > "logs/stage41/$STUDY/launcher.pid"
echo "$STUDY"
```

Use the printed exact study ID after reconnecting. `tail -f logs/stage41/$STUDY/controller.log`;
per-case logs, command lines, PIDs, status/exit codes are in the same folder. Jobs dispatch
dynamically, one per GPU, independent failures are recorded without stopping other jobs.
`--summarize` (without --launch) verifies available complete results and writes partial summary
and trajectory. It never starts training. After the controller has exited, `--launch --recover`
with the same study and GPU list resumes compatible partial checkpoints or exports verified
complete runs again; changed settings/source/runtime are not compatible. An unresumable
failed directory is preserved. Avoid concurrent launches on busy GPUs.

Outputs: `outputs/stage41/<study>/<case>/`. Reports: `reports/stage41/<study>/summary.csv`,
`trajectory.csv`, `comparison.csv`, controller status and `R200_inspection_*.zip` (upload this
bundle; it includes the three successful per-case exports when complete). Each new real-data
run must have 200 rounds, 20,000 client fit records, matching partition/initial layout/source,
finite final metrics and exact core budget. A FAILED controller is not a successful benchmark.
No physical networking claimed. Core is 217,379,472 bytes/round = 43,475,894,400 bytes at R200.
BN adds 1,111,808 bytes/round for each method; version metadata and any PVI commit bitmap
are separately counted. Total modeled payload may differ if a PVI safeguard triggers.

CPU/synthetic tests verify local FOLA arithmetic against archived code, aggregation including
zero curvature, matched initialization, fixed partition checks and two-round CLI resume/export.
These do not establish real CIFAR accuracy, GPU equivalence, or globally optimal FOLA settings.

## Result export identities

Final metrics re-read during the sparse add-on delivery. The complete raw exports remain
historical artifacts, not copied into the frozen PVI benchmark.

| Archive | SHA256 |
|---|---|
| `FOLA_a01_results_20261210_004714_501708.zip` | `ded8686ee0ef1d7311e4d29cc7974dcbe4e180142b85fb482e2efd86b185a319` |
| `PVI_a001_results_20261210_014017_256381.zip` | `be6387512a9b5fdce03efdab1c2eadff5ea12d4778d1510d780cc8e32d68eda4` |
| `FOLA_a001_results_20261210_012304_003565.zip` | `a465f6e8aeb3670a862c21646e81958ebc8d22c7dd13e2f484e210c6fc125ede` |
