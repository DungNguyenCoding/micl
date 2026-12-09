# Stage 41 PVI-VI: implemented method

Basis: the supplied [Stage 41 reimplementation specification](reference/STAGE41_REFERENCE.txt),
plus `source/*.py` in the frozen [benchmark capsule](../../reports/benchmarks/stage41_dense_v1/manifest.json).
This is the successful report-based implementation, **not** the earlier legacy `pvifl` trainer,
and not an exact reproduction of every experimental detail in the original PVI paper.

## 1. Data and model

CIFAR-10: 10,000 balanced training images, 1,000/class, selected with NumPy `RandomState(0)` in
class order from the original five training batches. All 10,000 test images. No augmentation;
divide by 255, normalize with mean `(0.4914,0.4822,0.4465)` and std `(0.2470,0.2435,0.2616)`.

Use an independent `RandomState(0)` for the per-class Dirichlet(0.1) split across 100 clients.
Sort each client's subset indices. The fixed subset-space partition SHA-256 is
`a22b167a36d9f6332893d76abc39f3e48bd357a15d14dce1dfcaacfc1e130904`.
Client sizes min/median/max are 4/70/702; mean classes/client 4.06.
The original companion JSON was not supplied: reconstructed original image assignments are
consistent across our runs but not independently checked against that file.

ResNet-20: biased 3×3 stem, three stages of three residual blocks, channels 16/32/64,
option-A strided slicing + zero-channel padding shortcuts, global average pool, biased FC.
Gaussian parameters include 19 convs and FC, weights and biases: **D=269,034**.
Nineteen deterministic BN layers have 1,376 affine and 1,376 running-stat floats.
BN is not in the Gaussian KL or site product.

Conv means use Kaiming-normal fan-in; FC mean std is 0.125; bias means are zero.
Canonical Gaussian order is FC first, then conv1 and residual convs, weight then bias.
The deterministic comparator shares initial mean weights and the corresponding BN handling.

## 2. Variational family and Flipout

For each Gaussian coordinate, `sigma = softplus(rho)` and precision `lambda = sigma^-2`.
Training uses one Flipout pass per minibatch. Each layer draws shared Gaussian weight/bias
noise but independent per-example input/output Rademacher signs:

`y = op(x, mu_w, mu_b + sigma_b*eps_b) + s_out * op(x*s_in, sigma_w*eps_w, no_bias)`.

The bias noise is shared, not sign-flipped. Mean-network evaluation removes all perturbations.
The local network is in train mode, so BN uses batch statistics; final global evaluation uses
aggregated running statistics without recalibration.

## 3. Persistent PVI state and initialization

Represent each site by signed natural coordinates `(T_lambda[k], T_eta[k])`.
`eta = lambda*mu`; server sums use float64, sites use float32.

`q_g ∝ p * product_k t_k`
`lambda_sum = lambda_p + sum_k T_lambda[k]`
`eta_sum = eta_p + sum_k T_eta[k]`.

The prior is zero-mean with sigma 0.05: lambda_p=400, eta_p=0.
Initial global mean is the shared random network, not zero; sigma0=0.01, lambda0=10,000.
For w_k=n_k/10,000 initialize:

`T_lambda[k] = w_k*(lambda0-lambda_p)`
`T_eta[k] = w_k*(lambda0*mu0-eta_p)`.

Thus the accepted global posterior is tight **before** any local training. These initial sites
are optimization guesses, not data-derived evidence. Sample weighting initializes sites and
aggregates BN; do not multiply every later site update by w_k again.

Each client persists its accepted site plus Adam moments and step counters for rho.
The server stores an independent accepted-site copy for synchronization checks.

## 4. One synchronous round

All clients see one frozen global snapshot and BN state; aggregation waits until all finish.

1. Multicast global mean/precision and BN once, with version metadata.
2. Each client computes raw cavity precision `lambda_sum - T_lambda[k]`.
   Use floor 400. At raw precision <=400, use **global mean** as cavity mean.
   Otherwise `(eta_sum-T_eta[k])/lambda_c`.
3. Reset local mean, rho and BN from the global posterior, not from the cavity.
4. Create fresh momentum-SGD for means + BN affine: momentum 0.9, no Nesterov or weight decay.
   Restore the client's Adam state for rho, then set its current scheduled LR.
5. Train E=2, batch32, new GPU permutation per epoch; skip remainder batches of size1.
   The locked partition produces **704 optimizer steps/round** across 100 clients.
6. Compute batch-mean CE plus `(beta/n_k)*KL(q_k || cavity)`, beta=0.1.
   Detach mean in the KL gradient. Step mean/BN SGD on CE, then apply the mean proximal map
   outside the momentum buffer:
   `a = lr_mu * beta/n_k * lambda_c`,
   `mu <- (mu_after_SGD + a*mu_c)/(1+a)`.
   Step rho Adam on CE plus variance-KL. BN has CE only; do not regularize BN with the Gaussian KL.
7. Save rho Adam state. Propose a damped site:
   `f_lambda=lambda_local-lambda_c`,
   `f_eta=lambda_local*mu_local-lambda_c*mu_c`,
   `T_new=.97*T_old+.03*f`.
   Negative site precision is allowed.
8. Server checks all proposals. Where proposed global precision <=400, reject the coordinate
   for **every client**, retaining old sites; do not clamp each site independently.
   Broadcast the common commit decision/mask; client/server accepted sites must agree.
9. Recompute global natural sums/posterior; average BN affine, running means and running
   variances with n_k/N. This variance average is not a pooled-variance calculation.
10. Evaluate at declared checkpoints; atomically commit the consistent state, histories and RNG.

## 5. Learning-rate schedules and budgets

For zero-based round index t and horizon H:

`lr(t)=base*[0.01 + 0.99*(1+cos(pi*min(t,H)/H))/2]`.

Both SGD mean LR and rho Adam LR use the schedule. At R150 the last index is149.
`R` is the training-round limit; `H` is the decay horizon. They may differ.
The reference report used H500/R600. Our successful frozen configurations use R150/H150
and R200/H200, with different rho base LRs; see BENCHMARK.

Core float32 payload with K=100:
- PVI: `8D(K+1)=217,379,472` bytes/round.
- FedAvg: `4D(K+1)=108,689,736` bytes/round.
- BN adds `4*2,752*(K+1)=1,111,808` bytes/round to either.

Control messages are additional: for no rejection PVI uses 8 downlink version bytes,
12 uplink bytes/client and a 9-byte multicast commit. A rejected coordinate mask adds
packed bitmap bytes. Read actual ledgers for totals, rather than assuming constant overhead.
FedAvg has its recorded protocol overhead. BN counters are not transmitted.
These are logical digital-message counts, not physical link measurements.

## 6. Evaluation, persistence and known differences

Training curves use MC-8; final and predefined comparison endpoints use MC-32.
Average softmax probabilities, not logits. Report mean-network accuracy separately.
NLL uses true-class probability floored at1e-12; ECE uses15 `(lo,hi]` bins, weighted and in%.
Test batches contain2,000 images. No EMA/SWA/BN re-estimation enters selected results.

The runner isolates evaluation RNG, allowing extra endpoint checks without shifting training.
This differs from the reference report's shared RNG consumption. Float32 multicast transport,
unknown original constructor RNG order and nondeterministic GPU kernels also prevent a claim
of bit-exact reference reproduction.

`checkpoints/latest.pt` holds accepted state, per-client optimizer state, RNG, provenance and
committed metric histories. Resume checks model code hashes, settings, data hashes and runtime;
changing H/LR/beta/partition is a new experiment, not a compatible resume. Extending target rounds
does not change the scheduler. A model-only checkpoint or compact metrics capsule cannot resume.

The successful runs have no recorded coordinate rejections/cavity floors/sigma-cap activations.
That observation is limited to those runs, not a guarantee for future sparse or tuned variants.
