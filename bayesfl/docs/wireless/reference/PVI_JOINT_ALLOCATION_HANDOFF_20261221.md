# FedKLS-PVI joint wireless allocation: KL versus natural-increment magnitude

**Status:** implementation and experiment handoff, not a report of new training results.  
**Basis:** `bayesfl20261216.zip`, the attached two-study summary, and the current FedKLS manuscript discussions.  
**Source ZIP SHA-256:** `22c84ce30d5b9a18ecbe4f8f388a90f42011d7634a16f59074bfcb2788dd73c8`.  
**Primary deliverable for the next chat:** an additive, tested wireless-allocation extension of the existing Stage 41 PVI simulator, followed by explicitly staged comparisons of KL and increment-norm selection/allocation.  
**Historical evidence must remain unchanged.** No new neural-network training or radio-allocation experiment was run while preparing this handoff.

---

## 0. Instructions to the receiving chat

Read this file, the attached `FedKLS_Two_Trial_Studies_Summary_20261216.md`, and the actual source before implementing anything. Do not infer the implemented learner from the manuscript's idealized equations.

The user now explicitly requests a **new wireless PVI allocation study**. This changes the previous project scope, which froze CIFAR studies and listed MNIST as the next direction. It does **not** authorize rewriting frozen CIFAR benchmarks, retuning the P01 learner, or treating the old FOLA allocator as a PVI training implementation. Preserve those references and add a new study/module.

Interpret the requested comparison as:

1. **KL selection + KL-tail allocation:** the existing PVI-FedKLS score, extended to adaptive client counts and bandwidths.
2. **Natural-increment norm selection + squared-norm-tail allocation:** a direct comparator motivated by the omitted-update error.

The phrase “eta objective” must not silently become the norm of an **absolute** posterior or client site. The meaningful comparator here is the change in the complete two-component Gaussian natural-parameter block. The source's scalar `eta` array is only one component; Section 4 defines the distinction.

Use the stable Stage 41 P01 learner unchanged for the primary experiment. Separate this practical experiment from the manuscript's one-step Euclidean-gradient convergence theorem. Implement tests, a same-state comparison, and a short pilot before releasing long experiment commands. Do not start background jobs or claim live GPU access without the actual available tools and environment. Follow the repository's user-terminal workflow.

### Recommended decisions at a glance

| Decision | Primary study |
|---|---|
| Learning implementation | Existing `stage41.train.fit_client`; no training-rule changes |
| Dataset/model | Frozen CIFAR-10 P01 setup: 10,000 training images, 100 clients, Bayesian ResNet-20 |
| Site damping | Preserve `0.03`, once, before scoring |
| Norm score | Squared canonical natural-block norm: `delta_h**2 + 0.25 * delta_lambda**2` |
| Score interpretation | Compare KL versus the above norm; do not assume either wins |
| Selection | Top retained count under the selected metric, stable coordinate-index ties |
| Allocation objective | Unweighted sum of omitted per-coordinate scores, using the same chosen metric |
| Reporting | Small predefined retained-count menu, float64 tail summaries; no full score upload |
| Radio | Reliable digital, fixed transmit PSD, full participation, modeled timing and counted control |
| Allocator | Exact finite-menu formulation; LP/integer recovery or MILP with explicit gap/status |
| Core comparison | `EQ-KL`, `JOINT-KL`, `EQ-DN2`, `JOINT-DN2` |
| First resource scenario | Equal-bandwidth reference approximately 25% mean retention |
| Second scenario | Approximately 10%, after primary gates pass |
| Main horizon | R200/H200, four paired training seeds 0–3 |
| Scope of conclusions | Per-round objective, actual update distortion, predictive learning, and full communication cost—not an automatic convergence proof |

## 1. Inputs and evidence hierarchy

### 1.1 Required inputs

- `bayesfl20261216.zip`: implementation and frozen benchmark evidence.
- `FedKLS_Two_Trial_Studies_Summary_20261216.md`: retrospective explanation and source map.
- This handoff.
- Current manuscript Sections III-B/IV and supporting appendices, when available. Their relevant optimization equations are restated below, so absence of those files does not require guessing.

Use the source code and exact run configurations as the authority on **what was executed**. Use the manuscript as the authority on **what its theorem assumes**. The two are not identical. The summary distinguishes historical archival evidence from directly included metrics; preserve those distinctions.

### 1.2 Read these repository files first

Paths below are relative to the extracted `bayesfl/` root.

| Path | Why it matters |
|---|---|
| `docs/WORKFLOW.md` | User/AI execution contract, no overwrites, launch/export requirements |
| `docs/CURRENT_STATE.md` | Historical frozen scope; record the new task without erasing that history |
| `docs/RUNBOOK.md`, `docs/RESULTS_AND_GIT.md` | Environment, results, checkpoint and artifact conventions |
| `docs/PVI/METHOD.md` | Actual dense PVI algorithm |
| `docs/PVI/SPARSE_FEDKLS.md` | Existing sparse score, packet, state and commit contracts |
| `docs/PVI/BENCHMARK.md`, `docs/PVI/SPARSE_BENCHMARK.md` | Frozen result identities and comparison limits |
| `src/bayesfl/stage41/protocol.py` | Cavity fallback, damped proposals, acceptance, server/client state |
| `src/bayesfl/stage41/train.py` | Split local optimization and persistent Adam state |
| `src/bayesfl/stage41_sparse/protocol.py` | KL score, selectors, sparse codec, uniform-count commit |
| `src/bayesfl/stage41_sparse/train.py` | One local fit per client; scoring after damping |
| `src/bayesfl/stage41_sparse/runner.py` | Fixed-profile identity, resume, accounting and validation assumptions |
| `src/bayesfl/wireless/oracle.py` | Existing scalar count/price queries; full score reporting is not required |
| `src/bayesfl/wireless/allocation.py` | Historical FOLA allocator and numerical-gap limitations |
| `src/bayesfl/wireless/payload.py`, `channel.py`, `config.py` | Existing digital payload/radio helpers and their assumptions |
| `scripts/configs/stage41/frozen_profiles.json` | Explicit P01 settings; bare defaults are not enough |
| `tests/test_stage41_v1.py`, `tests/test_stage41_sparse_v1.py` | Dense parity, malformed packets, rejection, resume and RNG tests |

### 1.3 Checks performed for this handoff

The ZIP hash above was verified. Source files listed here were inspected directly. The following read-only validators were executed on a separate extracted copy:

```text
PASS: 16 frozen runs, byte hashes, source hashes, paired seeds and core payload
PASS: 22 sparse + 4 reused dense PVI endpoints, frozen hashes, seeds, layout and ledgers
```

A separate 100-case synthetic algebra check compared the actual `kl_scores` function with the direct Gaussian KL formula, checked canonical norm construction, identical rankings for block norm versus its square, the local omission identity, and the aggregate Cauchy–Schwarz inequality. It passed; the largest absolute KL difference was approximately `5.32e-16`.

These are source/evidence and algebra checks—not new training results, GPU parity, or evidence that either allocation score wins.

## 2. Current research situation

### 2.1 What has already been tested

**Wireless FOLA-FedKLS:** adaptive retained counts and digital bandwidth were tested on 20 clients, a BasicCNN with 878,538 coordinates, and a different CIFAR partition/training recipe. Joint allocation improved final accuracy in five of seven matched scenarios, not all seven. The allocator minimizes a weighted local KL-tail objective; it does not certify global integer optimality. This is useful allocator/protocol experience, not evidence for wireless PVI accuracy.

**Stage 41 PVI-FedKLS:** fixed shared retention was tested on 100 clients and 269,034 Gaussian coordinates plus deterministic BN. KL beat the tested random selector, including the four-seed 25% and 10% cases. The report records dense MC-32 accuracy `58.50 ± 1.00%`, KL25 `57.13 ± 1.01%`, and KL10 `54.50 ± 1.19%`. These are historical fixed-R200 results on a shared partition, not newly measured results or equal-total-byte wireless comparisons.

**Not yet tested:** PVI joint wireless allocation; a natural-increment norm comparator; adaptive heterogeneous counts under the Stage 41 commit rule; full reporting/solver overhead for this new PVI protocol.

### 2.2 Why the requested experiment is valuable

The reviewer's criticism is valid for the particular **Euclidean omitted-increment surrogate**: the increments themselves are available locally, so their squared norms directly quantify each client's omitted vector energy without the Gaussian-curvature conversion used for KL.

That does not establish superiority for prediction, posterior fidelity, uncertainty, or the exact multi-client aggregate error. KL and Euclidean norm measure different things. The experiment should test this distinction rather than defend KL by construction.

Also, old sparse PVI results show reduced posterior-sigma growth under aggressive compression. Therefore, track uncertainty evolution and site coverage, not only accuracy or the selector's own retained-score fraction.

## 3. Freeze the implemented PVI learner

Use the following primary profile, matching P01 and the completed sparse experiments:

| Item | Required setting |
|---|---|
| Data | CIFAR-10; balanced 10,000-image training subset; 10,000 official test images |
| Partition | Dirichlet alpha `0.1`, 100 clients, fixed subset/partition seed 0 |
| Partition SHA-256 | `a22b167a36d9f6332893d76abc39f3e48bd357a15d14dce1dfcaacfc1e130904` |
| Model | Bayesian ResNet-20, frozen canonical coordinate layout |
| Gaussian dimension | `D = 269034` |
| Communicated deterministic BN floats | `2752` per model state/reply |
| Participation | All 100 clients every round |
| Local work | E=2, batch size=32; existing singleton-remainder handling |
| Learning rates | Mean `0.08`; rho `0.001` |
| Local KL coefficient | `beta/n_k`, beta=`0.1` |
| Mean optimizer | Fresh momentum SGD, momentum=`0.9`, plus the existing proximal mean step |
| Rho optimizer | Adam, moments/step count persistent per client |
| Site damping | `0.03` |
| Prior | Mean zero, sigma=`0.05` |
| Initial posterior | Existing initialized mean network, sigma0=`0.01` |
| Schedule | Cosine H200, floor fraction=`0.01`; R200 for main study |
| Training sampling | Existing one Flipout pass/sample per minibatch |
| Evaluation | MC-8 trajectories every 10 rounds; MC-32 endpoints; separate mean-network metrics |
| Training seeds | 0, 1, 2, 3 for main paired study |
| Augmentation/weight decay | No augmentation; PVI weight decay zero |

The existing benchmark has 704 optimizer steps and 19,990 example presentations per round. Verify against the actual partition and helper; do not hard-code these values instead of checking them.

**Do not instantiate bare `Settings()` and forget the schedule override:** the default in `stage41/train.py` is H500, whereas P01 requires `Settings(sched_rounds=200, seed=...)`.

### 3.1 Initialization is not the manuscript's zero-site initialization

The code initializes nonzero sites using client sample proportions, with global initial sigma0 different from the prior sigma. The server satisfies

\[
\lambda_g=\lambda_p+\sum_k T_{\lambda,k},\qquad
h_g=\sum_k T_{h,k},\qquad \mu_g=h_g/\lambda_g.
\]

The original prior mean is zero. Preserve these initial guesses. Do not reset sites to zero merely to make the code resemble the manuscript.

### 3.2 Damping and safeguards are part of the baseline

After local VI, `site_proposal` forms an undamped site using the **effective cavity after its existing fallback**, then applies

\[
\widehat T_k=(1-\delta)T_k^{old}+\delta F_k,\qquad \delta=0.03.
\]

This is done once before fp32 serialization and before sparse scoring. The server's joint precision safeguard accepts a coordinate only when its aggregate candidate precision is strictly greater than the prior precision (`400`); otherwise it rejects that coordinate for all clients and keeps the old accepted sites. Signed site precisions are permitted.

Do not add a second damping operation during allocation or aggregation, individually clamp sites, change the cavity rule, or roll back Adam history coordinatewise. Those would create a different experiment.

## 4. Define the two scores without notation ambiguity

### 4.1 Translate the source's arrays into manuscript coordinates

In the source:

- `eta` is the **linear** natural coefficient, denoted here by \(h=\lambda\mu\).
- `lam` or `lambda` is the **positive posterior precision**, or the signed precision contribution for a site.
- The manuscript's canonical natural-parameter block is \((h,-\lambda/2)\), not \((h,\lambda)\).

For a coordinate of client \(k\), let \((T_h,T_\lambda)\) be its old accepted fp32 site and \((\widehat T_h,\widehat T_\lambda)\) the damped candidate fp32 site returned by the unchanged local trainer. Compute in float64:

\[
\delta h=\widehat T_h-T_h,\qquad
\delta\lambda=\widehat T_\lambda-T_\lambda,\qquad
u_{t,k,i}=\begin{pmatrix}\delta h\\-\delta\lambda/2\end{pmatrix}.
\]

**Use differences of the actual fp32 values, promoted to float64 before subtraction.** Do not compute scores on an unrounded proposal and transmit a different rounded proposal. Do not use the raw local posterior before damping.

### 4.2 Primary score A: existing KL score

For the received fp32 global mean/precision, promoted to float64, set

\[
\lambda'=\lambda_g+\delta\lambda,\qquad
\mu'=\frac{\lambda_g\mu_g+\delta h}{\lambda'}.
\]

The existing score is

\[
\phi^{KL}_{t,k,i}
=D_{KL}\!\left(\mathcal N(\mu_g,\lambda_g^{-1})
\;\Vert\;\mathcal N(\mu',(\lambda')^{-1})\right)
=\frac12\left[
 v-\log(1+v)+\frac{(\delta h-\mu_g\delta\lambda)^2}{\lambda'}
\right],\quad v=\delta\lambda/\lambda_g.
\]

Call the existing `stage41_sparse.protocol.kl_scores`; preserve its `log1p`, finite-value, tiny-roundoff, and improper-candidate behavior.

This is KL from the broadcast posterior to the posterior after **one client's damped site replacement**. It is not KL to the raw local VI posterior, KL to the cavity, KL between sites, or KL of the final multi-client aggregate.

### 4.3 Primary score B: squared canonical natural-increment norm

Define

\[
\boxed{\phi^{DN2}_{t,k,i}=\|u_{t,k,i}\|_2^2
=(\delta h)^2+\tfrac14(\delta\lambda)^2.}
\]

A reference implementation fragment is:

```python
# Existing source convention: candidate/old `eta` arrays contain h, not the
# whole two-component canonical natural-parameter block.
delta_h = candidate_eta.double() - old_eta.double()
delta_lam = candidate_lam.double() - old_lam.double()
score_dn2 = delta_h.square() + 0.25 * delta_lam.square()
# Require finite values. Ranking: descending, stable ties by coordinate ID.
```

Retain both entries of each selected coordinate, exactly as with KL. Do not rank the two scalar entries separately or change the Gaussian coordinate layout.

The norm and squared norm have the same top-m ranking for fixed counts. However, **summing omitted norms and summing omitted squared norms are different cross-client allocation objectives**. Use the squared score for the primary comparison because the existing error bound concerns squared Euclidean error. An unsquared-norm objective is an explicitly labeled optional ablation, not an interchangeable implementation.

### 4.4 Optional sensitivity scores—not primary defaults

- `DN2_WIRE`: \((\delta h)^2+(\delta\lambda)^2\). This measures Euclidean change in the source's stored pair convention. It is not the same metric as the manuscript's canonical block.
- `DN1_CANONICAL`: \(\sqrt{(\delta h)^2+(\delta\lambda)^2/4}\). Same within-client ranking as DN2 but potentially different count allocation.
- Fisher-quadratic diagnostic: \((\delta h-\mu_g\delta\lambda)^2/(2\lambda_g)+(\delta\lambda)^2/(4\lambda_g^2)\). This is the small-change expansion of KL, useful diagnostically; do not silently replace exact KL with it.

Do not introduce per-layer or per-client normalization in the primary score. Such normalization changes cross-client priorities. A single common positive scaling of **the whole optimization objective** is permissible for solver conditioning, provided original-unit values and gaps are recovered.

### 4.5 What the norm comparison actually tests

For any fixed mask \(c_{t,k,i}\), the omitted canonical site increment has exact energy

\[
\|\varepsilon_{t,k}\|_2^2
=\sum_i(1-c_{t,k,i})\phi^{DN2}_{t,k,i}.
\]

Therefore, top-DN2 minimizes each client's omitted Euclidean energy for a prescribed count. It also minimizes the separable global surrogate

\[
\left\|\sum_k\varepsilon_{t,k}\right\|^2
\le M\sum_k\|\varepsilon_{t,k}\|^2.
\]

The manuscript's bounded-Gaussian result gives, for the same mask,

\[
M\sum_{k,i}(1-c_{t,k,i})\phi^{DN2}_{t,k,i}
\le\frac{2M}{a_A}\sum_{k,i}(1-c_{t,k,i})\phi^{KL}_{t,k,i}.
\]

Thus DN2 directly targets a Euclidean surrogate, avoiding that extra curvature upper bound. This is a legitimate reason to include it, not a proof of superior predictive learning.

Conversely, KL measures changes in normalized Gaussian distributions and accounts for the current uncertainty. Locally, it is a curvature-weighted natural displacement; the raw Euclidean norm depends on the coordinate parameterization. A change from `(h, lambda)` to `(h, -lambda/2)` already changes a Euclidean score. Precision-related terms can dominate when precisions are large. Log the two norm components separately.

Neither local score accounts exactly for cross-client cancellation. Neither is guaranteed to optimize the final global KL, test accuracy, or long-horizon learning.

## 5. Important separation: practical simulation versus convergence theorem

The manuscript analyzes one common Euclidean stochastic-gradient step in canonical natural parameters, followed by masked summation. The P01 implementation uses E2 minibatch training, mean SGD momentum, a proximal mean step, persistent rho Adam, tempered local KL, nonzero initial sites, damping, deterministic BN aggregation, and positivity safeguards.

Therefore:

- Do not claim the current convergence theorem directly guarantees these training runs.
- Do not replace the successful learner with single-step natural-parameter SGD in this experiment. That would confound the allocation/selection question.
- The algebraic omitted-increment comparison remains meaningful for realized proposals. The full stationarity claim requires more than that algebra.
- `rho` in the code is a parameterization of posterior standard deviation; `rho_lr` is its optimizer LR. Neither is automatically the manuscript's common \(\rho_t\).
- Do not normalize the empirical KL tails by `rho_lr**2` and label that quantity the theorem's \(\overline{\mathcal S}_T\).
- Preserve Gaussian validity checks and count their activations. A run with activations is not invalid evidence, but the raw omission bound no longer describes all deviations from the raw dense reference.

Use explicit configuration names such as `kl_beta`, `site_damping`, `mu_lr`, `rho_lr`, and `spectral_efficiency` to avoid symbol collisions.

## 6. Joint allocation objective for both metrics

Let \(a\in\{KL,DN2\}\). Each client ranks its own \(\phi^a\) and, for each allowable count \(m\), computes

\[
D^a_{t,k}(m)=\sum_{i\notin I^a_{t,k}(m)}\phi^a_{t,k,i}.
\]

For fixed proposals, solve

\[
\begin{aligned}
\min_{\{m_k,B_k\}}\quad&\sum_kD^a_{t,k}(m_k)\\
\text{s.t.}\quad&L_k(m_k)\le U_t B_k\beta_{t,k},\\
&\sum_kB_k\le B,\quad B_k>0,\quad m_k\in\mathcal M_t.
\end{aligned}
\]

Here \(L_k(m)\) is the actual data-upload bit cost including the mandatory BN and reply header, \(U_t\) is the available model-upload time after budgeted overhead, and \(\beta_{t,k}\) is fixed-PSD spectral efficiency. Definitions and accounting are in Sections 8–9 below.

**Primary client objective weights are one, not \(n_k/N\).** Site aggregation is always an unweighted sum. Client weights remain in the existing initial sites and BN aggregation only. An objective averaged uniformly by `1/M` has the same minimizer, but preserve its scaling in comparisons and solver gaps.

Keep selection and allocation metrics separate in the new API, even though the primary methods match them. An optional `KL-selection / DN2-allocation` experiment must evaluate DN2 tails **along the KL ranking**, not sort by DN2 behind the user's back. The converse applies to `DN2-selection / KL-allocation`.

### 6.1 Exact bandwidth elimination

Under the stated fixed-PSD, uncapped-bandwidth model,

\[
\sum_k\frac{L_k(m_k)}{\beta_{t,k}}\le BU_t
\]

is equivalent to existence of a feasible bandwidth vector. After selecting counts, use

\[
B_k^\dagger=B\frac{L_k(m_k)/\beta_{t,k}}{\sum_jL_j(m_j)/\beta_{t,j}},
\qquad
T^{UL}=\frac1B\sum_k\frac{L_k(m_k)}{\beta_{t,k}}.
\]

This equalizes upload completion time and minimizes its maximum for those counts. It is a closed-form bandwidth recovery—not a closed-form solution for the integer retained counts.

If individual power/bandwidth caps are introduced, check them explicitly and replace uncapped recovery as required. The simple expression must not be used with silently active caps or with fixed **total** power rates.

### 6.2 Solver and optimality status

The manuscript's Section IV gives bandwidth elimination, finite-choice LP relaxation, integer recovery, and optional branch-and-bound. These steps apply to any reported nonnegative tail values, including DN2. For a small reporting menu, a standard binary multiple-choice MILP is also an appropriate independent solver/reference:

\[
\min_x\sum_{k,\ell}D^a_{k}(m_\ell)x_{k\ell},\quad
\sum_\ell x_{k\ell}=1,\quad
\sum_{k,\ell}\frac{L_k(m_\ell)}{\beta_k}x_{k\ell}\le BU_t,\quad
x_{k\ell}\in\{0,1\}.
\]

Use the existing environment; do not upgrade dependencies silently. `scipy.optimize.milp`, when installed, exposes termination status, a dual bound and MIP gap. Pin/log the actual SciPy/HiGHS version. A time-limited incumbent is not certified globally optimal. See the official documentation in Section 18.

Required solver behavior:

- Explicit minimum-payload feasibility check; no dropped clients or changed deadline on failure.
- Handle the separate dense endpoint and its missing bitmap.
- Preserve original integer options above a lower convex hull for integer recovery/refinement; they can matter to the integer optimum.
- Log original-unit objective, LP/dual bound, absolute and relative gap, termination reason, resource slack, and solve time.
- Recheck integer counts and physical feasibility after floating-point optimization.
- Include a feasible equal-bandwidth solution as an incumbent when available, so a heuristic joint result is never accepted with a worse own-metric objective than that incumbent.
- Use common objective rescaling if needed; do not normalize each client's tail independently.
- Label optimality as “optimal/tolerance-optimal over the reported menu,” not over all \(1,\ldots,D\), unless the unrestricted domain was actually solved.

## 7. Reporting overhead: primary design and optional oracle alternative

### 7.1 Primary: a small shared candidate menu

Do **not** transmit D scores or D tail values from every client every round. With D=269,034, a full fp32 score vector is 1,076,136 bytes per client before metadata, a substantial upload compared with sparse site messages.

Use a versioned, predefined menu shared by server and clients. A proposed starting menu is

```text
counts = unique_sorted({1} union
    {ceil(D*r) for r in
     [0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20,
      0.25, 0.35, 0.50, 0.65, 0.75, 0.90, 1.0]})
```

Use exact rational/decimal conversion for `ceil`, as the existing `keep_count` does. Remove a sparse option when its actual wire payload is no smaller than dense. Keep the true minimum-payload option and dense. For D=269,034, the displayed menu has 15 distinct entries before any pruning.

Each client computes its own ranking and reverse cumulative sums locally, then reports **only the chosen metric's tail for each menu option except dense**, whose tail is known to be zero. Use float64 tail summaries initially. Fifteen menu options require 14 float64 values, or 112 bytes per client, excluding headers and CSI.

Float64 reports are intentionally different from the fp32 model packet representation. Specify this in the schema rather than assuming the same `b` for everything.

A menu report can contain:

```text
snapshot_version, client_id, metric_id, menu_id/hash,
tail_values_float64_for_non_dense_options,
optional_channel_summary_if_not_already_known
```

Counts and coordinate indices need not be repeated if the menu is shared. The optimizer must not access full client score arrays through an in-process shortcut. Full arrays may be used by a separate offline auditor, not by the deployable allocation API.

This restricts the optimization domain. The numerical optimum is exact only within that menu. Report menu-density sensitivity on fixed cached proposals before choosing a larger menu; do not tune it to test accuracy.

### 7.2 Existing alternative: cached scalar price/count oracles

The historical FOLA implementation already avoids full score uploads. `wireless/oracle.py::ScoreState` caches scores, a stable ranking and reverse cumulative tails, then replies to count/price queries with scalars.

This is useful for an optional unrestricted-count PVI extension. Repeated queries do not retrain a client or retransmit model arrays. They do add round trips and control bytes; count all of them.

Do not copy its adapter blindly:

- The legacy allocator requires positive client weights summing to one. Passing all ones fails validation. Uniform `1/M` is an equivalent objective scaling, but report/tolerance scales must be adjusted; using `n_k/N` changes the new objective.
- Its priced marginal threshold hard-codes 64 bits per selected pair and ignores new BN/header constants in feasibility. Extend the payload adapter rather than dropping required traffic.
- The existing `Response.discarded_kl` name is wrong for DN2; use a generic new score-tail response.
- The threshold shortcut requires ranking by the same per-coordinate score being priced. It is not valid for a crossed selector/allocation-metric ablation without a new oracle calculation.
- The historical solver explicitly sets `certified_optimal=False`; its numerical dual diagnostic is not a proof of exact global integer optimality.

Primary recommendation: implement finite-menu reporting first. Keep the scalar oracle as a later efficiency/quantization-domain study, not an extra variable in the first comparison.

## 8. Full round protocol for the new PVI study

All clients use one frozen round-start snapshot, even if their fits run serially in the simulator.

| Phase | Action and data | Key requirement |
|---|---|---|
| Setup, once | Shared layout, menu, metric policy, radio/config identity | Same D, ordering, dtype and menu hash on both sides |
| Broadcast | Global mean + precision + dense BN + round version | Preserve current Stage 41 snapshot, not the manuscript mean/variance wire format |
| Prepare locally | `fit_client` once; damped absolute site proposal; next Adam memory; scores and ranking | No retraining when the server changes a query or count |
| Report | Small tail summary and required channel information | No full site, score or index-vector upload |
| Allocate/grant | Server returns exact integer count, bandwidth/subband and version | Every client receives a grant; count determines decoder layout |
| Upload | Existing sparse codec: absolute candidate site pairs + bitmap if sparse + dense BN | Same fp32 values as scored; no extra damping |
| Joint commit | Reconstruct against each client's old accepted site; call unchanged joint acceptance logic | Rejected coordinates revert all clients' sites together |
| Commit message | Common all-accepted flag or acceptance bitmap + version | Clients and server update the same accepted coordinates |
| Finish | Update persistent memories, evaluate if scheduled, checkpoint committed state and ledgers | No checkpoint labeled complete before consistent commit |

The score is based on an **increment**, but the source wire packet carries an **absolute candidate site**. This is not a contradiction: the receiver has the old site and obtains the increment by subtraction. Preserve the proven codec instead of changing it while testing allocation.

The old sparse engine accepts one common `m`; the new engine must explicitly support `m_by_client`. Grants must be tied to the immutable round version/client ID/layout. Decode each packet using that client's granted m, not a guessed count from packet length.

## 9. Communication and timing ledger

### 9.1 Required upload cost

Let `F_BN=2752`, `D=269034`, and `mask_bytes=ceil(D/8)=33630`. For a client retaining m coordinates, use

\[
\ell_k(m)=12+4F_{BN}+8m+\mathbf1_{m<D}\lceil D/8\rceil\quad\text{bytes},
\qquad L_k(m)=8\ell_k(m)\quad\text{bits}.
\]

This includes the existing 12-byte reply header and the mandatory dense BN block. Control bookkeeping may classify that header as control, but it must enter modeled transmission time **once**, not be omitted or double-counted.

For this model:

- Dense Gaussian pair array: 2,152,272 bytes.
- Dense BN block: 11,008 bytes.
- Minimum sparse model upload including header/BN: 44,658 bytes.
- Dense model upload including header/BN: 2,163,292 bytes.

Do not reuse `wireless.payload.payload_bits` alone as the entire upload cost: it covers the pair/bitmap core, not the Stage 41 BN/header additions.

One logical multicast carries `8D + 4F_BN + 8` bytes for fp32 mean/precision, BN and the version header. Count it once, not once per client. The actual prior stays pre-shared.

### 9.2 Required control categories

Count separately: report requests if any, client tail reports, CSI feedback if not obtained elsewhere, grants/subband assignments, query round trips if any, commit header, and optional commit bitmap. The existing common commit has a 9-byte header and adds `ceil(D/8)` bytes when rejections occur. It is one common broadcast under the current multicast accounting.

Report at least:

```text
core_down_bytes, core_up_bytes, bn_down_bytes, bn_up_bytes,
selection_bitmap_bytes, packet_header_bytes,
score_report_up_bytes, score_request_down_bytes,
allocation_down_bytes, csi_bytes, commit_down_bytes,
total_logical_down_bytes, total_logical_up_bytes, total_logical_bytes
```

Preserve compatible historical core/BN columns, but define how the new total is assembled. No server-internal reconstruction or cached full candidate is a network message.

### 9.3 Timing and overhead reserve

Use reliable digital rates with fixed PSD:

\[
\beta_{t,k}=\log_2(1+P_{k,PSD}g_{t,k}/N_0),\qquad R_{t,k}=B_{t,k}\beta_{t,k}.
\]

Introduce a control/solver reserve before solving the data allocation:

\[
U_t=T_t^{max}-T_t^{DL}-\max_k T^{prep}_{t,k}-T_t^{ctrl,reserve}.
\]

The control reserve must cover modeled report/grant/commit airtime, signaling delays and the declared allocation-computation model. Budget the worst-case commit bitmap or use a clearly specified conservative reserve. Check actual modeled control use against the reservation. Do not increase the remaining upload window when the solver happened to be faster unless the protocol explicitly permits that.

Use a fixed-slot experiment as the primary fairness convention: every completed round consumes the declared slot including unused reserve/early-completion idle time. Also log active modeled time. Do not turn early completion into extra training rounds without a separate equal-time experiment.

Measured GPU/CPU runtime is not radio or device-computation time. Local fitting is serial in this simulator but models synchronous clients; modeled preparation is the maximum per-client duration. Calibrate or explicitly declare a virtual compute profile based on the actual PVI workload, not the old FOLA E10 profile. Report measured solver time separately even when a virtual server-compute model is used.

### 9.4 Feasibility and physical consistency

For a menu, compute `L_min = min(L(m) for m in menu)` rather than assume the old `d+2b` expression. With positive efficiencies and U, communication feasibility is

\[
\sum_k L_{min}/\beta_{t,k}\le BU_t.
\]

Check individual power caps if modeled: total transmit power is `PSD * allocated_bandwidth`. If all `PSD_k * B <= Pmax_k`, the caps cannot bind under any allowed allocation; otherwise uncapped recovery may violate them.

Digital noise/fading affect achievable rates, not additive update noise in this initial study. No packet-drop, retransmission or quantization-noise model is added. Finite fp32 source arithmetic still exists and must be respected by score/commit validation.

## 10. Reproducible radio scenarios and comparison fairness

Do not copy the historical 20-client gain vector into a 100-client study, repeat it silently, or reuse the FOLA 180-second slot without recalibration. The old radio settings were explicitly illustrative and not paper-approved.

Start with fixed channels; no new outage policy is needed. Use independent, pinned radio randomness, not the training RNG.

A concrete **proposed diagnostic profile**, when no approved 100-client topology is provided, is:

1. Homogeneous diagnostic: 100 efficiencies equal to 10 bit/s/Hz.
2. Heterogeneous primary: generate 100 efficiencies with an isolated NumPy PCG64 generator, seed `20261221`, log-uniform between `7.24036` and `23.05202` bit/s/Hz; save the full vector and hash. This borrows the historical efficiency range, not its topology or validation.
3. Use fixed `B=1e6 Hz` for the starting comparison. Convert efficiencies to gains with the declared PSD/noise parameters if the radio helper requires gains: `g_k = (2**beta_k - 1)*N0/PSD_k`. Retain exact generated values.
4. Explicitly label this a synthetic fixed-spectral-efficiency experiment, not a realistic propagation claim. A physical path-loss/topology study is a later extension.

To choose resource-tight windows without inspecting learning outcomes, calibrate U using the equal-bandwidth policy and the fixed menu/payload model. For target mean retention 0.25 (then 0.10), find the smallest all-client-feasible U for which the equal-bandwidth maximum feasible menu counts have mean `m_k/D` at least the target. Search the finite feasibility breakpoints `M*L(m)/(B*beta_k)`, checking the dense alternative. Freeze the resulting U and record actual achieved mean retention. Discrete menus may prevent exact target matching. Add only a declared tiny numerical slack for serialization/roundoff feasibility, not an unreported resource increase.

This calibration depends on radio/payload choices, not KL, DN2 or test accuracy. Every compared method receives the same trace, slot, bandwidth, menu and reserve. A later varying-channel extension must pin a complete trace and define what happens at infeasible rounds before training.

For allocation-only comparisons, reserve the same control capacity for equal and joint methods to isolate allocation quality. Also report native overhead accounting, where an equal-bandwidth method need not send unnecessary score reports. Explain which comparison is used; do not pretend every baseline incurs an unnecessary report in deployment.

## 11. Experimental design

### 11.1 Primary factorial comparison

| ID | Coordinate selector | Allocation objective/policy | Purpose |
|---|---|---|---|
| `EQ-KL` | Top KL | Equal bandwidth; largest feasible menu count per client | KL without score-adaptive resource allocation |
| `JOINT-KL` | Top KL | Minimize sum of omitted KL tails | Current proposal |
| `EQ-DN2` | Top canonical DN2 | Same equal-bandwidth counts as EQ-KL | Isolate coordinate-score choice |
| `JOINT-DN2` | Top canonical DN2 | Minimize sum of omitted DN2 tails | Reviewer-motivated comparator |

Equal-bandwidth counts must be identical between its two selectors for the same channel/menu/budget. Joint methods need not use the same number of transmitted coordinates: they share resource constraints, not necessarily total bytes. Record both quantities.

A dense PVI reference is informative but cannot be called feasible under a deadline that cannot support it. Historical fixed-retention KL/random runs may be reused as context, not as matched new wireless runs. Do not launch new FOLA or FedAvg tuning for this question.

### 11.2 Stage A: tests and preflight; no accuracy study

Run the tests in Section 14. Verify report size, candidate caching, heterogeneous decode, byte sums, minimum feasibility, bandwidth recovery and optimizer status. Build and freeze the radio/menu manifests. Verify that all-dense mode preserves the original dense learner and commit behavior.

### 11.3 Stage B: same-state allocation/selection probes

This is mandatory before interpreting separate learning trajectories.

At each selected committed PVI state, freeze global state, accepted client sites, per-client rho Adam memories, BN and RNG. Train each client **once** from that snapshot and cache the resulting candidate site/BN/memory. Apply all candidate selectors/allocators to those same local proposals without repeating local training.

Suggested checkpoints: initialization plus early, middle and late states (e.g. versions 10, 50, 100 and 199) if complete compatible checkpoints exist. Benchmark metric capsules and model-only exports do not contain all required state. If they are absent, use genuinely available pilot checkpoints first; do not fabricate or reconstruct missing Adam/site state from metrics. A later normal training run can save the additional probe snapshots.

At a minimum, compare the four primary methods. Also compute crossed frozen-state diagnostics:

- Use JOINT-KL's counts with both KL and DN2 masks.
- Use JOINT-DN2's counts with both KL and DN2 masks.

These are diagnostics, not newly optimized allocations. They distinguish choosing coordinates from choosing client budgets. Optional random masks with the same counts provide a selector sanity check, with RNG isolated from training.

Use a cloned state for each aggregate/commit. Offline diagnostics may access cached full proposals to calculate actual errors; the production allocator must still see only reports. Reuse the same evaluation seed/MC procedure across compared branch models and restore the training RNG afterward.

For the same candidates and feasible menu, a proven joint optimum must have an own-metric objective no larger than equal bandwidth. If not, diagnose the solver/domain/accounting rather than interpreting it as a learning result.

### 11.4 Stage C: operational pilot

Use four primary methods, training seed 0, the moderate resource scenario, R20/H200. A two-round real CUDA restart/resume smoke should pass first. Keep every local hyperparameter unchanged. A poor test endpoint alone is not permission to tune one method.

Gate long runs on valid states, complete packet/accounting records, successful exact-compatible resume, consistent work, feasible radio allocations, and interpretable optimization gaps. Report pilot results before releasing the main queue commands.

### 11.5 Stage D: primary endpoint experiment

Primary main study: four methods × four seeds 0–3 × one moderate resource scenario = **16 R200/H200 trajectories**. Seed-0 pilot jobs can continue to R200 only through compatible checkpoints with unchanged final source/config/provenance. They are not additional independent seeds.

After this study, the tight-resource extension adds another 16 trajectories. Do not automatically launch all extensions, norm parameterization ablations, channel seeds, partitions and equal-byte studies together.

Use fixed final endpoints; separate MC-8 histories from MC-32 endpoint measurements. Report paired seed differences and sample SD, not only the best run or best test checkpoint. Keep the shared data partition limitation explicit.

### 11.6 Optional follow-ups only after the primary result

- `DN2_WIRE` sensitivity: whether the factor 1/4 in canonical coordinates matters.
- Fixed-count DN2 at 0.25 and 0.10 to connect with frozen sparse KL references.
- KL-selector/DN2-allocation and DN2-selector/KL-allocation trajectories if same-state cross diagnostics motivate them.
- Coarser/finer menus on frozen proposals; unrestricted scalar price-oracle allocation.
- New independent radio seeds/client-channel permutations.
- Error feedback, damping tuning, alternative optimizers, different datasets/partitions, quantization/outages or equal-cumulative-byte extension: separate studies, not hidden changes to the primary experiment.

## 12. Diagnostics that answer the scientific question

### 12.1 Record both metrics under every selected mask

For each client and round, log total, retained and omitted KL; total, retained and omitted DN2; each norm component `(delta_h)^2` and `0.25*(delta_lambda)^2`; exact retained count; example count; channel efficiency; allocated bandwidth; and upload cost/time.

Do not compare the raw KL objective number of JOINT-KL with the raw DN2 objective number of JOINT-DN2. Their units and scales differ. Compare both metrics on every mask and compare learning/resource outcomes.

Useful same-state summaries include rank agreement, overlap/Jaccard at fixed counts, per-layer retained counts, retention versus client sample count/channel quality, and how much uncertainty-related versus mean-related change is omitted. Avoid making per-layer normalization part of the algorithm merely because it is useful diagnostically.

### 12.2 Raw aggregate distortion

With canonical blocks \(u_k\), define

\[
v^{dense}=\sum_k u_k,\qquad
v^{sparse}=\sum_k c_k\odot u_k,\qquad
e^{omit}=v^{dense}-v^{sparse}.
\]

Log

\[
\|e^{omit}\|^2,\quad
\sum_k\|\varepsilon_k\|^2,\quad
M\sum_k\|\varepsilon_k\|^2,
\]

and a cancellation ratio such as

\[
\frac{\|e^{omit}\|^2}{M\sum_k\|\varepsilon_k\|^2},
\]

with an explicit zero-denominator convention. This ratio should lie in [0,1] up to numerical tolerance. A lower summed local norm does not necessarily give lower actual aggregate error.

Use server natural sums for aggregate diagnostics. Scoring uses the received fp32 snapshot as required by the existing protocol. These are not exactly identical numerical representations: `snapshot.mean * snapshot.precision` can differ slightly from the server's fp64 accepted-site sum. Record/tolerate the known conversion difference rather than diagnosing it as wireless noise or weakening site-consistency checks.

### 12.3 Joint rejection is a separate error mechanism

Let \(a_i\) be the common acceptance indicator after sparse aggregation. The accepted canonical increment is \(a_i v^{sparse}_i\). Relative to the raw dense proposal,

\[
v^{dense}-a\odot v^{sparse}
=e^{omit}+(1-a)\odot v^{sparse}.
\]

The second term is discarded by the joint properness safeguard, not by the selection mask. Log it separately. Dense and sparse branches can also have different acceptance masks. Comparing their **accepted** states is useful, but is not the same as measuring \(e^{omit}\).

A raw dense aggregate is an algebraic reference and may be improper. Do not compute Gaussian KL/NLL from an invalid raw posterior or silently clamp it. Use a validity flag and report raw natural-vector errors regardless; compute distribution-level diagnostics only for proper distributions. Separately compare two valid committed branch models if available.

For the primary KL versus DN2 study, maintain the same existing one-client-hypothetical-posterior checks in both methods. If KL scoring is undefined, do not let only the norm branch silently bypass the current sparse-protocol contract. Diagnose and label any intentional change as a new variant.

### 12.4 Learning and uncertainty

Retain the existing accuracy, predictive NLL, Brier/ECE where available, MC evaluation conventions and mean-network results. Log sigma quantiles/min/max, global precision extremes, cavity fallback count, joint rejection count, union coverage, per-coordinate last accepted update age, and client count allocation statistics.

Old sparse runs had no recorded cavity-floor/rejection activations but suppressed sigma growth. Adaptive allocation may behave differently. Do not assume historical zero rejections continue.

### 12.5 Resources and optimizer diagnostics

Log core/BN/report/grant/commit/CSI/total bytes separately; modeled DL/preparation/control/UL/slot times; actual host/GPU runtime; all feasibility residuals; total/client power if relevant; objective, lower bound, absolute and relative gaps, solver termination, and menu identity.

Accuracy-versus-round, accuracy-versus-total-logical-bytes and accuracy-versus-modeled-slot-time are different comparisons. Label them. Historical core-byte savings are not full-traffic savings for the new protocol.

## 13. Source changes needed, and what must remain untouched

Prefer a **new additive module**, for example `src/bayesfl/stage41_wireless/`. This path does not exist in the inspected snapshot; it is a proposed location, not an executable entry point yet.

Suggested responsibilities:

| New component | Responsibility |
|---|---|
| `scores.py` | Metric registry; canonical DN2; KL wrapper; stable ranks and tails |
| `reports.py` | Menu-report codec, grant identity, actual bytes |
| `allocation.py` | Equal-share policy, exact menu problem, solver/gap verification, bandwidth recovery |
| `protocol.py` | Heterogeneous-count sparse decode and common existing commit kernel |
| `train.py` | Frozen prepare → report → allocate → upload → commit sequence |
| `runner.py` | New schema/config/provenance, dynamic ledgers, exact resume/fork distinction |
| `radio.py` or adapter | Existing fixed-PSD helpers with PVI payload/compute/control changes |
| New tests/scripts/docs | Verification, read-only preview, queue, export and analysis |

Specific old assumptions that must be generalized in the new module:

1. `SparseState.commit_sparse(snapshot, packets, m)` decodes every packet with the same scalar m. Replace with counts indexed by validated client ID.
2. `budget(d,k,m,bn_floats)` multiplies one count by K. Replace with sums over exact client packet lengths and masks.
3. `SparseEngine.step` trains and immediately selects using `self.m`. Split preparation from selection; all cached proposals must exist before joint allocation, without additional fits.
4. The current runner expects one static `per` byte dictionary and checks `round * per['core_bytes']`. Dynamic counts require cumulative sums of actual round ledgers.
5. The runner locks `selector` to KL/random/all and fixed keep ratio in provenance. Add explicit metric, allocation policy, candidate menu, radio, control model and solver identities in a new schema.
6. Snapshot/source hashes and resume need to include all new modules and configs. Preserve old validators for old results.
7. `State.commit` already does the essential signed-site validation, synchronized rejection, BN aggregation and reconstruction. Reuse it; do not reimplement its mathematical behavior unnecessarily.

Memory planning matters: storing all old site mirrors, Adam vectors, dense candidate sites, pending memories and score/rank caches for 100 clients can consume substantial memory. Cache pending proposals on CPU when appropriate, without changing their fp32 values or RNG order. A cached full candidate is not a transmitted dense packet.

## 14. Acceptance tests before main training

### 14.1 Existing regression tests

Run the frozen benchmark validators and relevant Stage 41 tests. Preserve old dense/sparse behavior and old result hashes. Do not rewrite old benchmark evidence to make a new test pass.

### 14.2 New score tests

- Actual existing KL versus direct Gaussian KL, including tiny positive/negative precision changes.
- DN2 equals the squared canonical pair `(delta_h, -delta_lambda/2)` from actual stored candidate/old values.
- Norm/squared norm have identical fixed-count ranks; allocation objectives remain separately named.
- Stable index ties and zero-score behavior; no training RNG consumption.
- Simple constant-variance/global-precision example where KL and DN2 rankings coincide.
- Constructed unequal-variance example where their ranks differ.
- Exhaustive small-D top-m tests: KL minimizes the omitted KL sum; DN2 minimizes local omitted canonical energy.
- Finite checks and existing invalid-hypothetical-posterior behavior.

### 14.3 New protocol/state tests

- Different integer counts for every client; mixed sparse/dense packets; byte-perfect decoder round trip.
- Omitted coordinates preserve the same client's old accepted site, not the global posterior.
- Signed site precision remains legal; joint rejection affects every client consistently.
- Malformed count/bitmap/padding/version/client roster fails without a partial commit.
- Candidate local fit called once per client regardless of solver iterations.
- Full retention matches dense State/Engine in synthetic tests: site tables, BN, posterior, memories and training RNG.
- Equal shared counts reproduce old sparse protocol behavior.
- Restart/resume exactness for the new dynamic-count schema.
- Failed mid-round work leaves the last committed checkpoint authoritative; pending optimizer state is not silently committed.

### 14.4 Allocation tests

- Small K/D/menu exhaustive enumeration versus the chosen integer solver.
- LP lower bound ≤ integer optimum ≤ feasible recovered objective within declared tolerance.
- Own-metric joint solution no worse than its feasible equal-share incumbent.
- Dense endpoint dominance and bitmap discontinuity.
- Minimum feasible U/B, infeasible instances, all-dense feasible instances, zero score arrays, tied scores.
- Large/small metric values and common objective rescaling with correct back-transformed gaps.
- Physical bandwidth sum, upload times and optional power caps after recovery.
- Heterogeneous BN/header/report costs if generalized; no forgotten constants.
- Same candidate table yields identical allocations under repeated deterministic calls.

### 14.5 Accounting and operational gates

- Sum individual actual encoded message lengths into the total; no full-score upload shortcut.
- Reports, grants and commit bitmap time fit the declared reserve, or fail explicitly.
- Channel/query RNG independent of training/evaluation RNG.
- Pilot resume survives an intentional stop at a clean checkpoint.
- All clients/rounds/steps present; finite metrics; clear complete/failed status and exit code.

Synthetic/CPU success is not proof of CUDA learning quality. Record exactly which tests ran and which did not.

## 15. Result interpretation and decision rules

The questions to answer, in order, are:

1. **Does the new protocol preserve the established PVI learner and site consistency?** If no, do not interpret accuracy comparisons.
2. **Does the allocator solve or tightly approximate its declared current-state objective under the full traffic model?** If no, separate solver error from metric choice.
3. **At fixed candidates and counts, does DN2 reduce local Euclidean omission as expected, and does KL reduce local posterior KL as expected?** Both should satisfy their own objective claims.
4. **How do these choices affect the exact aggregate natural error, valid global KL, rejections, and uncertainty?** Cancellation and geometry can change the ordering.
5. **Does adaptive allocation improve predictive learning relative to equal bandwidth for each metric under the same resources?** Use paired seeds and fixed endpoints.
6. **Which joint method offers the better accuracy/NLL/calibration/uncertainty versus full communication/time trade-off?** Do not decide using one surrogate alone.

Possible conclusions must remain conditional:

- DN2 lower Euclidean error and better learning supports the reviewer's practical proposal for this configuration.
- DN2 lower Euclidean error but poorer predictive/posterior results shows that the selected Euclidean surrogate is not sufficient to choose the learning method.
- KL lower KL tail but worse learning likewise reveals a surrogate limitation.
- Similar ranks/results may arise from small damping and similar Gaussian scales; report agreement instead of inventing a difference.
- Joint worse than equal under some tight resources is scientifically useful, especially given historical FOLA failures; inspect client concentration, data coverage, rejection and sigma behavior before tuning.

No method is declared the winner in advance. Neither per-round optimality nor a small observed tail proves the manuscript's normalized multi-round penalty vanishes.

## 16. Execution, checkpoints and final export

Use the repository workflow and active root `~/DungNDH/micl/bayesfl` with the existing `dungndh` environment. Existing read-only checks are:

```bash
cd ~/DungNDH/micl/bayesfl
conda activate dungndh
export PYTHONPATH="$PWD/src"
python -B scripts/analysis/stage41_benchmark.py verify
python -B scripts/analysis/stage41_sparse_benchmark.py verify
```

These commands already exist. New wireless runner/queue commands must be supplied **after their actual implementation**, with validated flags; do not present invented commands as runnable today.

Use a new explicit study ID and the established `scripts/configs/stage41/`, `logs/stage41/`, `outputs/stage41/`, `reports/stage41/` and `plots/stage41/` organization. Provide read-only preview by default, explicit launch, one job per assigned GPU, persistent logs and exit codes, unique output locks, monitoring, verification, summarize/export and recovery commands. Never overwrite historical experiments.

Exact resume requires sites, client mirrors or validated reconstruction, per-client Adam state, BN, training RNG, channel/selector RNG or counter identities, committed histories, source/config/runtime identity, and new protocol/menu/solver identity. A model-only checkpoint or metrics capsule is insufficient.

Do not weaken old hash checks to load a checkpoint into a new method. If a same-state diagnostic needs an old full checkpoint, implement an explicit read-only conversion/fork with original provenance and validation, rather than pretending it is an unchanged resume.

The final combined review ZIP should include:

- Source patch/snapshot and environment/version manifest.
- Study/config/menu/channel identities and hashes.
- Completed and failed run statuses, exit codes and verification results.
- Endpoint, global, round and client metrics; compact score/solver/distortion diagnostics.
- Full communication/control/timing accounting and allocation summaries.
- Same-state probe results, with exact snapshot identities.
- Paired comparison tables and clearly labeled plots.
- Reused-reference identities, not duplicated/invented historical runs.
- A short interpretation distinguishing observation, implementation verification, theory and limitations.

Keep large checkpoints/datasets local and list their exact paths/hashes; do not require uploading every model tensor for ordinary review. Preserve genuinely needed snapshots for reproducible follow-up probes.

## 17. First response expected from the receiving chat

Before modifying code, return a short source-grounded plan confirming:

- P01, damping, scoring timing, absolute-site packets and commit safeguards will be preserved.
- The primary norm is canonical DN2, and its distinction from the source's positive-precision pair is understood.
- The new experiment crosses selector and allocation policy without hidden sample weights.
- Reporting/menu size, BN, headers and commit costs are budgeted.
- The fixed-menu solver and its optimality/gap status are explicitly chosen.
- The exact source files to add/change and the tests/probe/pilot order.

Then deliver actual additive code and usable commands according to `docs/WORKFLOW.md`. Do not return only conceptual advice when the user asks for implementation. Do not launch the full main matrix before the defined readiness gates.

## 18. Provenance and supplementary references

### Source anchors inspected in this handoff

- `src/bayesfl/stage41/protocol.py:48–71`: cavity and damped site proposal.
- `src/bayesfl/stage41/protocol.py:110–143`: initial sites and global reconstruction.
- `src/bayesfl/stage41/protocol.py:159–227`: synchronized acceptance, BN and message accounting.
- `src/bayesfl/stage41/train.py:17–54,96–161`: settings/schedule and actual local optimizer.
- `src/bayesfl/stage41_sparse/protocol.py:18–34,37–88`: retained-count/payload helpers, KL and selector.
- `src/bayesfl/stage41_sparse/protocol.py:108–195`: codec and uniform-count sparse commit.
- `src/bayesfl/stage41_sparse/train.py:23–64`: post-fit scoring and current fixed-count engine.
- `src/bayesfl/stage41_sparse/runner.py`: fixed-profile/provenance/accounting constraints.
- `src/bayesfl/wireless/oracle.py:1–88`: cached local tails and scalar price/count replies.
- `src/bayesfl/wireless/allocation.py:1–48,62–191`: legacy weight normalization and approximate solver status.
- `src/bayesfl/wireless/payload.py:28–61`: exact bitmap/dense costs and feasible count handling.
- `src/bayesfl/wireless/channel.py:1–74`: fixed-PSD radio and legacy timing conventions.
- `scripts/configs/stage41/frozen_profiles.json`: frozen P01 reference.
- Summary: Parts A.5, B.3–B.7, B.9 and C.2–C.4.

Selected raw source hashes from this ZIP:

| File | SHA-256 |
|---|---|
| `stage41/protocol.py` | `5da7c024c677ac37170e196f44806e0ce2ddc37d2cc3a34ec0e2e18b2a4a496f` |
| `stage41/train.py` | `149c405042193be734c75c2b6dd600527790bcbe4094738e9d7ed916cd731844` |
| `stage41_sparse/protocol.py` | `ccf2c0241f55f7b8ae24b5fd1d8ac7bd7b6d78aaf3e964efb0c757703a0eebbe` |
| `stage41_sparse/train.py` | `8e4910feae3dcec404daf4f916c6391cdbaae00b4889beaafecfff6e331caf25` |
| `stage41_sparse/runner.py` | `255319eab7520e45e9f511f3a902d5213e342d1c6ac2571a3689dd14a1801734` |

Hashes refer to extracted bytes, including their line endings. Old frozen capsules may store LF-normalized snapshots. Follow existing provenance rules; a normalization-aware baseline check is not permission to weaken resume identity checks.

### External primary references, separate from project evidence

- Official SciPy `milp` documentation: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html . Relevant only to the optional finite-menu solver implementation and its status/gap reporting. Verify compatibility with the installed version; no dependency upgrade is prescribed.
- Karimireddy et al., *Error Feedback Fixes SignSGD and other Gradient Compression Schemes*, ICML 2019: https://proceedings.mlr.press/v97/karimireddy19a.html . Background on biased compression and why error feedback would be a separate algorithmic extension. It is **not** a theorem for the current Stage 41 PVI implementation and is not used to assert norm or KL superiority.

All proposed experiment choices, new metric comparisons and new radio/control configurations above are recommendations for the requested study, not claims about completed simulations.

---

## Final handoff summary

Extend the existing successful **damped, persistent-site PVI** rather than transplanting FOLA aggregation. Compare **KL** with the **squared norm of the actual damped canonical site increment**, using the same learner, codec, candidate menu, radio resources and safety rules. First compare masks and allocations on **identical cached proposals**, then run the **four-method paired wireless study**. Count every report, BN block, grant and commit message. Keep solver optimality, local surrogate optimality, aggregate distortion, predictive accuracy and theoretical convergence as separate claims.
