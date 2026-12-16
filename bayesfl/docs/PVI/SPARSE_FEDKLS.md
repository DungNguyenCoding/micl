# PVI-FedKLS v1 — sparse accepted-site protocol

Status: implemented additively; CUDA smoke, full seed-0 sweep and four-seed verification
at keep=.25 and .1 completed. Frozen CIFAR-10 results are in [SPARSE_BENCHMARK](SPARSE_BENCHMARK.md).
This is an extension of frozen Stage 41 P01, not a replacement of its dense implementation.
Keep existing dense, inspection, FOLA and wireless evidence.

## Fixed benchmark and mathematical definition

Use CIFAR-10 (same 10,000 balanced training images, 10,000 test images, fixed subset and
Dirichlet alpha=0.1 partition seed 0), 100 fully participating clients, ResNet-20, D=269034,
2752 deterministic BN floats, E=2, B=32, seeds 0–3 as recorded, R200/H200. All P01 local settings are
unchanged: mean LR .08, rho LR .001, beta .1, damping .03, prior sigma .05, initial sigma .01,
momentum .9, cosine floor .01, no weight decay, no augmentation, MC-8 trajectories and
MC-32 endpoints. See [METHOD](METHOD.md) and [BENCHMARK](BENCHMARK.md).

The client receives one common fp32 global mean and precision and its own previously accepted
site is retained locally. The frozen `fit_client` function trains to the cavity, updates per-client
Adam memory and returns the damped candidate `(eta, lambda)` site in float32. Compute the
candidate increments `(delta_eta, delta_lambda)` in float64 from the actual candidate and old
float32 site values. For coordinate j, write broadcast global mean `mu`, precision `t`, and
single-client replacement precision `t_new = t + delta_lambda`. The replacement mean is
`(t*mu + delta_eta)/t_new`. The score is `KL(global || replacement)`:

```text
u = delta_lambda / t
score = 0.5 * [u - log(1+u) + (delta_eta - mu*delta_lambda)^2 / t_new]
```

The expression is the forward Gaussian KL in precision coordinates. It avoids subtracting
large posterior means and uses `log1p`. Tiny negative roundoff is bounded and floored at zero.
A candidate precision <=0 or nonfinite score **fails the round** (both selectors); no clipping,
priority fallback, altered learning rule or silent mask substitution. A proper candidate below
the prior floor may still be scored; the original joint prior-floor safeguard controls commit.

With m=ceil(r*D), KL picks the m largest scores (stable ties by lower coordinate index).
Random samples m distinct coordinates uniformly without replacement using its own PCG64
SeedSequence of training seed, zero-based round version, client ID and constant `0x53504931`.
The selector does not consume the training torch/NumPy RNG. Both selectors compute KL
for diagnostic comparability. For m=D neither computes scores nor consumes selector RNG.

For a single client's proper diagonal replacement posterior, the sparse posterior agrees with
the replacement on selected coordinates and global on omitted coordinates. Its forward KL
from sparse to replacement is exactly the sum of omitted scores. Top-m therefore minimizes
that **individual-client** reconstruction error under fixed count. This is not a joint multi-client
optimality theorem, convergence proof, or direct predictive-accuracy guarantee.

## Packet, commit, persistence

The selected absolute candidate site pairs are serialized, not deltas or local Gaussian means.
The wire format is 12-byte little-endian version/client ID (`<QI`), optional packed D-bit
bitmap (little-endian bits, unused padding zero), then m little-endian fp32 eta values and m
fp32 lambda values in increasing coordinate order. D and m are locked in the shared protocol.
The BN block is unchanged dense float32. Signed site precisions are allowed. Packet decoder
checks length, bitmap count/padding, finite values, client version and roster. At full retention
there is no bitmap. No source tensor is counted as a transmitted dense message after compression.

Server reconstructs selected coordinates against its retained site, and the corresponding
client reconstruction agrees against its independent client copy. Omitted coordinates retain
old **accepted** sites, not a global posterior fill. Reuse the dense `State.commit` kernel for
frozen snapshot validation, BN aggregation and the joint precision safeguard. Rejected
coordinates retain all old client factors; the common commit bitmap synchronizes acceptance.
This is a logical-client simulator, not a physical communication implementation. Independent
client reconstruction is checked in the same process; the dense kernel applies the accepted mask.

Per-client rho Adam memories are not compressed or masked: all local optimizer steps update
memory, including omitted/rejected site coordinates. Mean SGD momentum is reset as before.
No error feedback, residual accumulation, altered damping, BN compression or sparse downlink.

## Communication accounting

Core per round: `8*D + K*(8*m + ceil(D/8))` for m<D, no bitmap at m=D. Core includes
selection bitmaps; dense BN adds 1,111,808 bytes per round. Control ledger remains 8-byte
version + 12 bytes/client + 9-byte common commit header + optional packed rejection bitmap.
The sparse state derives uplink from actual wire lengths and replaces the internal dense
reconstruction accounting. These are logical modeled bytes, not measured network traffic.

| Keep | m | Core bytes/round | Core bytes R200 |
|---:|---:|---:|---:|
| 1 | 269034 | 217379472 | 43475894400 |
| .75 | 201776 | 166936072 | 33387214400 |
| .5 | 134517 | 113128872 | 22625774400 |
| .25 | 67259 | 59322472 | 11864494400 |
| .1 | 26904 | 27038472 | 5407694400 |
| .05 | 13452 | 16276872 | 3255374400 |

Round records include selected count, bitmap/pair bytes, union coverage and pre-commit
candidate/retained KL totals. A retained KL fraction measures this selector's own candidate
updates before joint rejection, not retained global accuracy. Different training trajectories
have different candidate scores. Client records include local work and Adam counters.

## Implementation and operational use

- `src/bayesfl/stage41_sparse/protocol.py`: KL, selectors, packet codec and sparse commit.
- `src/bayesfl/stage41_sparse/train.py`: calls unchanged `stage41.train.fit_client`.
- `src/bayesfl/stage41_sparse/runner.py`: fixed P01 CLI, source/partition checks, checkpoints,
  evaluation, verification and compact export. Reuses endpoint MC evaluation as final at R200.
- `scripts/configs/stage41/sparse_r200_v1.json`: explicit four-job seed0 plan.
- `scripts/experiments/stage41_sparse_queue.py`: shared dynamic GPU queue.
- `tests/test_stage41_sparse_v1.py`: mathematical, packet and CPU recovery checks.

The complete dense module remains untouched. At r=1, the codec has no bitmap; the two-round
synthetic test compares exact accepted sites, posterior, BN, Adam states, training RNG and
original round/client metrics against dense Stage 41. Synthetic tests do not prove GPU parity
or model quality. Real CIFAR runs verify actual training/test image hashes and manifest against
P01. Source snapshots include both module families; checkpoint identity includes the selector,
retention, settings, runtime and data. No compatibility with dense checkpoint resume is claimed.

## Completed operational studies (reproduction only)

The original sparse implementation and all queue scripts remain unchanged. No rerun is
required for documentation consolidation. The three completed plans are:

| Study | Configuration | Queue |
|---|---|---|
| Smoke and initial four seed-0 runs | `sparse_r200_v1.json` | `stage41_sparse_queue.py` |
| Remaining six seed-0 runs | `sparse_r200_remaining_v1.json` | `stage41_sparse_remaining_queue.py` |
| Twelve additional multiseed runs | `sparse_r200_multiseed_v1.json` | `stage41_sparse_multiseed_queue.py` |

Configurations live in `scripts/configs/stage41/`, queue scripts in `scripts/experiments/`.
Use exact study IDs recorded in the original reports. The first queue supports `--smoke`
(R1 then restart/resume R2), the remaining and multiseed queues are full R200 studies.
The multiseed queue verifies and reuses the original seed-0 exports and dense capsule.

All execution follows [WORKFLOW](../WORKFLOW.md) and [RUNBOOK](../RUNBOOK.md):
read-only preview before opt-in `--launch`; unique study, one job per GPU, dynamic dispatch,
controller/job logs and exit codes under `logs/stage41/<study>/`; training artifacts under
`outputs/stage41/<study>/`; verified export and summaries under `reports/stage41/<study>/`.
`--summarize` does not start training. After all old processes exit, `--launch --recover`
with the exact same study and original mode/GPU list resumes compatible partial checkpoints
or re-exports verified completed runs. Independent jobs continue on failure. A failed
improper-posterior round must be diagnosed, not silently clipped or retrained with changed
settings under the same study. Use the combined `PVI_FedKLS_*.zip` as the ordinary handoff.

For analysis without training, see [SPARSE_BENCHMARK](SPARSE_BENCHMARK.md):
`python -B scripts/analysis/stage41_sparse_benchmark.py verify` (or `summary` / `plot`).
The existing CPU dense-parity tests remain useful. Real CUDA smoke established operational
readiness, and completed training records establish the benchmark outcomes, not bit-exact
GPU equivalence or a convergence theorem.

The user accepts this fixed-round CIFAR benchmark for now. Do not perform additional sparse
equal-budget studies or tuning unless explicitly requested. The next topic is dense MNIST PVI.
