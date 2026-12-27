# Wireless PVI joint allocation — implementation and operations v1

**Delivery:** 2026-12-21. **Base snapshot:** `bayesfl20261216.zip`, SHA-256
`22c84ce30d5b9a18ecbe4f8f388a90f42011d7634a16f59074bfcb2788dd73c8`.

**State of evidence:** source implementation, analytic/protocol tests, and tiny synthetic
CPU integration tests. No new CIFAR-10 training, CUDA accuracy, physical-radio measurement,
or paper-level performance claim is included. The exact user design handoff is retained in
[the reference file](reference/PVI_JOINT_ALLOCATION_HANDOFF_20261221.md).
Frozen dense/sparse/FOLA results and source modules are not changed.

## 1. Study contract

The new `src/bayesfl/stage41_wireless/` package reuses the existing
`stage41.train.fit_client`, `stage41_sparse.protocol.kl_scores`, sparse encoder/decoder,
and `stage41.protocol.State.commit`. It does not invoke Flower/Ray or the FOLA allocator.

| Method | Coordinate selector | Bandwidth/count policy |
|---|---|---|
| EQ-KL | KL | Equal B/K; largest feasible menu count |
| JOINT-KL | KL | Minimize unweighted sum of KL tails |
| EQ-DN2 | Canonical DN2 | Exactly the same equal-share counts as EQ-KL |
| JOINT-DN2 | Canonical DN2 | Minimize unweighted sum of DN2 tails |

P01 remains unchanged: CIFAR-10 balanced 10,000-image subset, 10,000 test images,
100 fully participating clients, fixed Dirichlet alpha 0.1 partition, Bayesian ResNet-20,
D=269034 Gaussian coordinates, 2752 dense BN floats, E2/B32, mean LR .08, rho LR .001,
beta .1, momentum .9, prior sigma .05, initial sigma .01, site damping .03,
H200 cosine with .01 floor, no augmentation or PVI weight decay. Nonzero initial sites,
mean proximal updates, fresh mean SGD, persistent per-client rho Adam, cavity fallback,
BN aggregation and common precision rejection are the original implementation.

Real training is CUDA-only. CPU mode uses the existing 2-client/10-example synthetic
fixture with the full ResNet architecture and is never treated as CIFAR evidence.

## 2. Scores and allocation

Let h denote the source array named `eta`. Subtract actual fp32 candidate/old sites
only after promotion to fp64. The unchanged local trainer has already damped the candidate.

```text
dh = candidate_eta.double() - old_eta.double()
dl = candidate_lam.double() - old_lam.double()
canonical increment = (dh, -dl/2)
DN2 = dh**2 + 0.25*dl**2
KL = existing kl_scores(snapshot, old_eta, old_lam, candidate_eta, candidate_lam)
```

KL compares the broadcast posterior with the hypothetical posterior after replacing ONE
client site. It does not compare sites as normalized distributions. Both methods execute
its validity check; undefined/improper one-client candidates fail the round without clipping.
Ranks are descending stable sorts, ties by coordinate index. Selected pairs are serialized
in increasing coordinate order. There is no client/layer normalization or sample weighting
in the allocation objective. BN/sample weighting inside the original learner stays unchanged.

The allocation API has separate selector and objective metric arguments. Crossed diagnostic
objectives follow the selector's ranking, not an undisclosed resorting. Primary trajectories
use matched KL/KL or DN2/DN2. No error feedback or additional damping is added.

For client k, report tail D_k(m) at a finite shared menu of counts. The server solves:

```text
min sum_k D_k(m_k)
subject to sum_k [L(m_k)/beta_k] <= B*U, m_k in menu
```

The binary multiple-choice MILP is implemented through `scipy.optimize.milp`. Every original
menu option is kept, including dense without a bitmap. A validated equal-share feasible
solution is retained OUTSIDE the solver as a fallback; SciPy's public `milp` interface does
not take that solution as a warm start. Common objective scaling does not reweight clients.

Default solver limits: relative MIP gap 1e-8, node limit 10000, **no wall-clock cutoff**.
This avoids host-speed-dependent stop times in the primary deterministic allocation path.
A time limit is configurable only as an explicit configuration change. Solver status,
message, node count, objective, dual lower bound, absolute/relative gap, objective scale,
resource slack and measured solve time are logged. Final counts and physical feasibility
are rechecked. A feasible fallback is never labeled optimal. Claims concern the REPORTED
MENU, not every integer count or predictive accuracy.

Joint bandwidth recovery is `B_k=B*(L(m_k)/beta_k)/sum_j(L(m_j)/beta_j)`.
Equal-share policy keeps exactly B/K; it does not redistribute unused share.
Official solver reference: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html

## 3. Control schemas and bytes

For real D=269034 the default 15-count menu is:

```text
1, 2691, 6726, 13452, 20178, 26904, 40356, 53807,
67259, 94162, 134517, 174873, 201776, 242131, 269034
```

Counts use exact rational ceil. A sparse option with no smaller wire cost than dense is
removed. This matters for tiny test dimensions as well as near-dense menu extensions.

| Message | Encoding / size |
|---|---|
| Model broadcast | 8D Gaussian bytes + 4F_BN BN bytes + 8 version bytes; one multicast |
| Model upload | Original `<QI` 12-byte version/client header; optional ceil(D/8) bitmap; 8m selected pair bytes; 4F_BN BN bytes |
| Tail report | `<4sQIBB32s32sH>` 84-byte header + 14 float64 tails = **196 bytes/client** |
| Grant | `<4sQIId32s32s>` = **92 bytes/client** |
| Commit | Original 9-byte common header; add ceil(D/8) bitmap only for rejections |
| CSI/report request | Zero per round: fixed efficiencies and reporting policy are pre-shared |

Both report and grant bind snapshot, client, menu hash and layout hash. Reports also bind
selector and metric. Dense tail is exactly zero and is not sent. No full score, candidate,
index vector, or Adam memory is transmitted to the allocator.

For this model, bitmap=33630 bytes, BN=11008 bytes; minimum sparse model upload=44658
bytes including header and BN; dense upload=2163292 bytes. Header bytes appear once in
upload airtime, even though accounting classifies them as control. Client candidates and
server reconstructed arrays are internal storage, not dense network messages.

The fixed-channel/menu/layout/config setup is encoded once as `setup_wire.json`. Its length,
hash and modeled multicast time are stored in `communication.json`. Round cumulative totals
exclude this one-time setup; summary tables and plots add it explicitly. It occurs before
fixed training slots. This convention is not a measurement of physical packet framing/FEC.

EQ sends no score reports in the native byte ledger. All methods reserve the SAME worst-case
control capacity so allocation comparisons do not gain a hidden larger upload window.

## 4. Synthetic radio and virtual timing

Three self-contained configurations are included:

- `scripts/configs/stage41/wireless_moderate_v1.json`: primary approximately 25% equal-share retention.
- `scripts/configs/stage41/wireless_tight_v1.json`: approximately 10%, separate later study.
- `scripts/configs/stage41/wireless_homogeneous_v1.json`: diagnostic efficiency 10 for every client.

Each contains the full pinned 100-client efficiency vector and its SHA-256. The heterogeneous
vector was generated once with isolated PCG64 seed 20261221, log-uniform in [7.24036,23.05202].
Subsequent runs decode these exact values. Synthetic 2-client tests use the first two entries;
they do not reuse the 100-client timing budget. No test accuracy informs calibration.

Explicit proposed modeling choices, not measurements:

| Parameter | Value |
|---|---:|
| Total bandwidth | 1e6 Hz |
| Downlink efficiency | 10 bit/s/Hz |
| Uplink PSD | 1e-9 W/Hz |
| Noise PSD | 1e-17 W/Hz |
| Per-client total transmit-power cap | .01 W; conservatively nonbinding even at full B |
| Virtual preparation per presented example | .001 s |
| Virtual preparation per optimizer step | .002 s |
| Virtual proposal preparation per client | .02 s |
| Reserved virtual server computation | 5 s per round, all policies |
| Signaling allowance | .006 s per round |
| Numerical window slack | 1e-10 relative |

Preparation uses the maximum client's actual E2 workload (including the original singleton
skip rule), not serial simulator wall time. The fixed partition has 704 local optimizer steps
and 19,990 presented examples per round, checked rather than substituted for the roster.

U is the smallest all-client-EQ-feasible menu breakpoint attaining the target average retention,
with only the declared numerical slack. For the pinned moderate profile: U≈41.5163457881 s,
actual equal-share mean retention≈0.2505014236, fixed slot≈49.8208442903 s. These are calculations,
not observed latency. Preflight prints full exact identities and values.

Control reserve includes worst-case parallel equal-share report airtime, one multicast grant
batch, worst-case commit bitmap airtime, virtual server computation and signaling. Actual
modeled control use must fit the reserve. Every round consumes the fixed slot; early completion
is idle, not extra training. Measured local fitting/solver wall time is logged separately and
does not determine U. Fixed PSD makes beta independent of allocated bandwidth. Active power
caps, fixed-total-power rates, packet losses, retransmissions and analog channel noise are
not included. No physical propagation validation is claimed.

## 5. Round transaction, memory and failure handling

1. Freeze one original multicast snapshot.
2. Fit every client once using unchanged `fit_client` and its original accepted site/Adam state.
3. Cache fp32 proposals/BN and pending Adam states on CPU; compute both scores and stable ranks.
4. Joint methods encode compact reports; the production allocator receives only their decoded
   tables. EQ allocates from channels/menu without receiving scores.
5. Encode exact count/bandwidth grants and original absolute-site packets.
6. Validate all packet identities, counts, BN, budget/control/power conditions.
7. Reconstruct each omitted coordinate using the SAME CLIENT's previous accepted site.
8. Reuse the original common acceptance/BN commit. Only then adopt pending Adam memories.
9. Update accepted-transmission ages, ledgers, diagnostics and committed checkpoints.

`prepare()` cannot be called twice before finish/abort. Allocation queries never retrain.
Rejected coordinates keep all clients' old sites; optimizer history is not masked coordinatewise.
Exceptions restore the prior in-memory state/memories/ages and round-start training RNG.
No uncommitted pending round may be checkpointed. Persistent recovery uses the last atomic
full committed checkpoint; a partially written CSV is replaced from its committed history.

Core site tables remain on the original protocol device. CPU caches avoid holding every new
candidate/score/Adam state on the GPU. Expect substantial host RAM: 100 clients ×269034
coordinates with multiple fp32/fp64 arrays can require several GB including probes and
checkpoint I/O. This is not sparse model training. Do not reduce E2, batch size or the MC
chunk to hide memory pressure without documenting a separate configuration.

Checkpoints contain accepted sites, independent client reconstruction, BN, persistent Adam,
site ages, RNG, histories, source/config/runtime/radio/menu identities. Safe `weights_only=True`
loading stays enabled. Metadata is normalized to plain JSON types before serialization.
A metric capsule or model-only file cannot resume this learner. Old FOLA/dense/sparse checkpoint
formats are not silently converted. `probe --from-run` supports this new full-state schema only.

Source/hash/runtime identity is strict for resume. Line-ending-aware base validation is not a
permission to ignore raw resume hashes. A rejected resume leaves the prior result status intact.
The target round may increase without changing H200. Re-evaluations use isolated RNG.

Checkpoints at 0,10,50,100,199 and final requested round are retained; latest is overwritten
atomically. Each real full checkpoint is roughly half a GB before histories/serialization
(the exact size is inventoried), so keep sufficient disk for several retained states per run.
Large tensors/checkpoints stay local and are omitted from ordinary review ZIPs.

## 6. Diagnostics and same-state probes

Every client/round records both KL and DN2 totals, retained/omitted amounts, separate h and
precision norm components, counts, example/step counts, bandwidth, channel efficiency,
wire lengths, transmit power and model-upload energy. Offline menu-tail tables for BOTH
metrics under the chosen ranking are logged as compact JSON columns. These audit records
are NOT extra modeled network messages; EQ does not send them to the production allocator.
Actual report/grant hashes let the verifier reconstruct and check control message identities.

Round records include actual natural aggregate omission, local omitted energy sum, M-times
sum bound and cancellation ratio; separate rejection energy; raw-dense versus accepted-sparse
error; valid committed dense-versus-sparse KL; properness flags before attempting raw Gaussian
KL; broadcast fp32 conversion error; sigma quantiles, floor/rejection counts, selection union,
site-update ages; complete dynamic traffic and timing ledgers; solver bound/status/gap.

Raw dense proposals can be improper. No distributional KL is computed on an invalid raw
posterior. Accepted-state comparisons are different from raw omission. Float64 addition and
broadcast conversion are finite-precision computations, not wireless update noise.

A probe fits each client once and evaluates six cloned branches: four primary methods,
JOINT-KL counts with DN2 selection, and JOINT-DN2 counts with KL selection. Crossed branches
are explicitly diagnostic and have no newly optimized objective/certificate. Their counts and
bandwidths are reused. Reports include mask overlap/Jaccard, stable-index rank correlation,
per-layer retained counts, and common-seed MC-32 evaluations. The original committed state
and RNG are not changed by a probe.

The inherited evaluator reports accuracy, NLL and ECE for mean/MC predictions; it does not
currently produce Brier scores. No Brier result is invented.

## 7. Environment, tests and read-only preflight

Work in the existing repository/environment; do NOT pip-upgrade dependencies implicitly.
SciPy must provide `optimize.milp`. Preflight fails clearly if unavailable; inspect the existing
environment before choosing any dependency change. No install/upgrade is performed by this code.

```bash
cd ~/DungNDH/micl/bayesfl || exit 1
conda activate dungndh
export PYTHONPATH="$PWD/src"
python -B -c 'import sys,torch,scipy; print(sys.executable); print(torch.__version__,torch.cuda.is_available()); print(scipy.__version__)'
python -B -c 'import bayesfl.stage41_wireless.runner as m; print(m.__file__)'
python -B scripts/analysis/stage41_benchmark.py verify
python -B scripts/analysis/stage41_sparse_benchmark.py verify
python -B scripts/maintenance/check_documentation.py
python -B -m pytest -c tests/pytest.ini \
  tests/test_stage41_v1.py tests/test_stage41_sparse_v1.py \
  tests/test_stage41_inspection.py tests/test_docs_v2.py \
  tests/test_stage41_wireless_v1.py
python -B -m bayesfl.stage41_wireless.runner preflight \
  --config scripts/configs/stage41/wireless_moderate_v1.json
nvidia-smi
```

Read-only queue previews create no output folders and start no jobs. GPU lanes refuse launch
when `nvidia-smi` reports an existing compute process on an assigned GPU.
Use `--allow-shared-gpu` to explicitly permit sharing; the queue logs a warning instead.
The flag changes launch policy only, not the learning or radio configuration.

## 8. First GPU execution: same-state probe and restart smoke

Use a new explicit study ID. The following smoke consists of two independent jobs: the
initialization probe and an R1 run followed by a separate-process exact-compatible R2 resume.
They use the unchanged P01 learner and MC protocol. A one-GPU lane is sufficient; choose an
idle GPU by inspecting `nvidia-smi`. This command shows GPU 0 explicitly, not an automatic
claim that it is free.

```bash
SMOKE=pviwireless_smoke_20261221_v1
python -B scripts/experiments/stage41_wireless_queue.py \
  --stage smoke --study "$SMOKE" --gpus 0

mkdir -p "logs/stage41/$SMOKE"
nohup python -B -u scripts/experiments/stage41_wireless_queue.py \
  --stage smoke --study "$SMOKE" --gpus 0 --launch \
  > "logs/stage41/$SMOKE/controller.log" 2>&1 < /dev/null &
echo $! > "logs/stage41/$SMOKE/nohup.pid"
```

No long jobs are launched by installing the package or running preflight. The user runs the
above command on their server; this delivery did not execute it on CUDA.

## 9. Pilot only after the smoke gate passes

The queue validates the named smoke study's probe, separate-process restart record, source
and configuration before dispatching the four seed-0 R20/H200 methods. No P01 hyperparameters
change. The example uses two explicitly chosen idle GPUs, one job/GPU, a shared dynamic
queue and no same-seed barrier. A failure stops new dispatch; already running independent
jobs finish. The tight-resource scenario is not launched automatically.

```bash
SMOKE=pviwireless_smoke_20261221_v1
PILOT=pviwireless_pilot_20261221_v1
python -B scripts/experiments/stage41_wireless_queue.py \
  --stage pilot --study "$PILOT" --smoke-study "$SMOKE" --gpus 0,1

mkdir -p "logs/stage41/$PILOT"
nohup python -B -u scripts/experiments/stage41_wireless_queue.py \
  --stage pilot --study "$PILOT" --smoke-study "$SMOKE" --gpus 0,1 --launch \
  > "logs/stage41/$PILOT/controller.log" 2>&1 < /dev/null &
echo $! > "logs/stage41/$PILOT/nohup.pid"
```

Actual selected GPU IDs are operational choices, not part of the synthetic radio topology.
A completed smoke/probe is not evidence that either selector produces good CIFAR accuracy.

## 10. Monitoring, verification, recovery and export

```bash
STUDY=pviwireless_pilot_20261221_v1
tail -f "logs/stage41/$STUDY/controller.log"
tail -n 80 "logs/stage41/$STUDY/JOINT-KL_s0.log"
cat "logs/stage41/$STUDY/controller_status.json"
cat "logs/stage41/$STUDY/JOINT-KL_s0.exitcode"
ps -fp "$(cat "logs/stage41/$STUDY/controller.pid")"
nvidia-smi

python -B -m bayesfl.stage41_wireless.runner verify \
  --run-dir "outputs/stage41/$STUDY/JOINT-KL_s0" --rounds 20 --require-real
python -B scripts/analysis/stage41_wireless_study.py summarize \
  --study "$STUDY" --export --plots
```

The controller automatically attempts a combined export; export errors have a separate
`export_status.json` and never trigger automatic retraining. Summarization can be rerun for
completed subsets while other jobs run; unfinished jobs remain explicitly RUNNING/MISSING,
not fabricated endpoints. Ordinary final review uses **one combined study ZIP**, printed by
the exporter under `reports/stage41/<study>/`. It includes configs, source snapshots, round/
client/global/probe metrics, checkpoint inventory, summaries and logs, but not checkpoints.

Recovery of an interrupted training queue uses the SAME command and study ID with `--resume`
added alongside `--launch`, and appends (`>>`) rather than truncates its controller log.
Source/config/runtime/data identities must still match. A failed probe is not a resumable
training trajectory: preserve its failed folder and use a fresh smoke study. A live PID alone
is not completion evidence; require COMPLETE status, exit code 0 and successful verification.

To audit an available committed state after the pilot (read-only branch study):

```bash
python -B -m bayesfl.stage41_wireless.runner probe \
  --from-run outputs/stage41/pviwireless_pilot_20261221_v1/JOINT-KL_s0 \
  --checkpoint outputs/stage41/pviwireless_pilot_20261221_v1/JOINT-KL_s0/checkpoints/state_r0010.pt \
  --output-dir reports/stage41/pviwireless_pilot_20261221_v1/probe_r0010 \
  --device cuda
```

Use a fresh probe output path. Additional standalone probes are separate artifacts unless
explicitly added to a study manifest; the normal queue's initialization probe is included
automatically in its smoke review ZIP. They do not require reconstructing missing historical
sites/Adam state from CSVs.

## 11. R200 gate and continuation

The source supports R200/H200 and all four seeds, but real targets above R20 require a reviewed
readiness file. `stage41_wireless_study.py approve-main` validates all four real R20 methods,
real initialization probe and the separate-process R1/R2 record, source/config identities,
and an explicit user research-review note. It writes an immutable `MAIN_APPROVED.json`.
No approval is created by CPU tests, smoke/pilot completion alone, or the installer.

Main-queue support uses the approved pilot's seed-0 run directories for continuation and new
run directories for seeds 1–3: 16 trajectories total, not 16 plus duplicated pilots. Existing
H200 and source identity remain unchanged. Main-launch commands are intentionally not
released as the next action before actual pilot review. Enabling the gate does not require
editing the learner or changing the checkpoint source hash.

## 12. Source map and limits

| File | Responsibility |
|---|---|
| `scores.py` | Existing KL wrapper, canonical DN2, stable ranks, exact tail sums |
| `reports.py` | Menu, actual PWR1/PWG1 control codecs and model-upload costs |
| `allocation.py` | Equal policy, MILP, feasible fallback, bounds and recovery |
| `radio.py` | Fixed-vector fixed-PSD calibration, virtual preparation/control/slots |
| `protocol.py` | Heterogeneous decoding and unchanged commit kernel |
| `diagnostics.py` | Raw omission, rejection, properness and aggregate error |
| `train.py` | Cached prepare/report/grant/upload/commit transaction |
| `runner.py` | Locked P01, hashes, safe checkpoints, strict dynamic verifier and CLI |
| `probe.py` | Same-state four-method and crossed-count branch audit |

Operational scripts are `scripts/experiments/stage41_wireless_queue.py` and
`scripts/analysis/stage41_wireless_study.py`. Their bytes are included in runtime source
identity along with all three Stage 41 module directories.

No globally best retention, winning selector, convergence theorem for this implementation,
physical throughput validation, multi-partition significance, or equal-total-byte superiority
is claimed by a passing test. A bounded solver incumbent remains labeled as such. The
existing frozen accuracy references are context, not new deadline-matched wireless baselines.
MNIST, unrestricted count-oracle allocation, error feedback, changing damping, outages,
quantization, active power caps and a real propagation/topology model remain separate work.
