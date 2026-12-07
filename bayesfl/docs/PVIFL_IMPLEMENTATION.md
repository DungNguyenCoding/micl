# Synchronous PVIFL / Partitioned Variational Inference implementation

Status: **new research method, implementation v1; not yet run on MNIST/CIFAR-10**.

Primary reference: Matthew Ashman et al., *Partitioned Variational Inference: A Framework for Probabilistic Federated Learning*, arXiv:2202.12275v4 (28 Apr 2022), supplied in this project as `08_PVIFL.pdf`.

This implementation adds `method: pvifl` alongside the existing `fedavg`, `bbb`, and `fola` methods. It implements **full-participation synchronous PVI with a diagonal-Gaussian variational family**. It is not ordinary local BBB followed by averaging, and it does not reuse the FOLA gradient-squared precision estimator.

## 1. What the paper proposes

PVI represents the global posterior approximation as

\[
q^{(i)}(\theta) \propto p(\theta)\prod_{k=1}^{K}t_k^{(i)}(\theta),
\]

where `p(theta)` is the prior and `t_k` is client k's approximate likelihood factor. Initially, every factor is one and the global approximation is the prior.

For client k, remove its previous factor to form the cavity distribution

\[
q_{-k}^{(i-1)}(\theta) \propto
\frac{q^{(i-1)}(\theta)}{t_k^{(i-1)}(\theta)}.
\]

The client then solves a local variational problem

\[
q_k^{(i)} = \arg\max_{q\in\mathcal Q}
\left\{\mathbb E_q[\log p(D_k\mid\theta)]
-\mathrm{KL}(q\Vert q_{-k}^{(i-1)})\right\}.
\]

The new approximate likelihood factor is

\[
t_k^{(i)}(\theta) \propto
\frac{q_k^{(i)}(\theta)}{q^{(i-1)}(\theta)}
 t_k^{(i-1)}(\theta),
\]

and the server combines factor updates to form the next global posterior.

The paper describes sequential, synchronous and asynchronous PVI. This code implements **synchronous PVI**: all clients optimize against cavities computed from the same old global posterior, and all factor updates are applied together. The paper explicitly notes that a synchronous product can become improper; its proposed practical remedy is damping:

\[
t_k^{(i)}(\theta) \propto
\left(\frac{q_k^{(i)}(\theta)}{q^{(i-1)}(\theta)}\right)^\rho
 t_k^{(i-1)}(\theta),\qquad 0<\rho\le 1.
\]

The paper reports `rho=0.025` for its highly inhomogeneous MNIST split (100 clients, 600 examples/client, two digits/client), `rho=0.2` for homogeneous MNIST (10 clients), and `rho=0.3` for sequential PVI on the inhomogeneous split. It says damping approximately scales as `1/K` for synchronous PVI. In its inhomogeneous experiment, the authors also report that severe partition disagreement and the large number of clients harmed final predictive performance; synchronous PVI did not automatically solve extreme non-IID learning.

The paper's MNIST BNN is a single-hidden-layer network with 200 hidden units. The current FedKLS comparison uses different CNN architectures and much smaller MNIST client datasets. Its reported hyperparameters and accuracy are therefore starting references, not guaranteed optima for this repository.

## 2. Gaussian natural-parameter implementation

The implementation uses a diagonal Gaussian for the global posterior, every cavity, and every local variational posterior:

\[
q(\theta)=\mathcal N(\mu,\operatorname{diag}(\tau^{-1})).
\]

Its natural parameters are

\[
\eta_1=\tau\odot\mu,\qquad \eta_2=-\tfrac12\tau.
\]

The prior and client factors are represented in this same exponential family. The global natural parameters are

\[
\eta_{q,1}=\eta_{p,1}+\sum_k\eta_{t_k,1},\qquad
\eta_{q,2}=\eta_{p,2}+\sum_k\eta_{t_k,2}.
\]

For client k, the cavity is obtained by subtracting that client's factor natural parameters from the global natural parameters. The resulting cavity precision must be strictly positive.

The damped factor update is especially simple in natural parameters:

\[
\boxed{\eta_{t_k,\mathrm{new}}=
\eta_{t_k,\mathrm{old}}+
\rho\left(\eta_{q_k,\mathrm{local}}-\eta_{q,\mathrm{old}}\right)}.
\]

All local posteriors in a synchronous round use the same old global natural parameters. The server computes a candidate factor table and validates the candidate global precision **before committing** it. If any global precision is nonfinite, nonpositive, or outside the configured numerical bounds, the round is rejected without mutating the factor table. There is no silent clipping of the global natural parameters and no automatic damping change.

The approximate likelihood factors themselves are not required to be normalisable; an individual factor's natural precision can have either sign. The **global posterior and every cavity**, however, must be proper.

## 3. Local free-energy optimisation

The local variational family is mean-field Gaussian. Each client optimizes a mean tensor and a log-standard-deviation tensor using reparameterized samples

\[
\theta^{(s)}=\mu_q+\exp(\log\sigma_q)\odot\epsilon^{(s)},
\quad \epsilon^{(s)}\sim\mathcal N(0,I).
\]

The implemented minibatch objective is an unbiased stochastic estimate of the *summed* local log likelihood minus the cavity KL:

\[
\mathcal L_{k,\mathcal B}=
N_k\,\frac1{|\mathcal B|}\sum_{n\in\mathcal B}
\operatorname{CE}(f_{\theta}(x_n),y_n)
+\mathrm{KL}(q_k\Vert q_{-k}),
\]

where `CE` is negative log likelihood and `N_k` is the full number of examples assigned to client k. For multiple Monte Carlo samples, the likelihood term is averaged over the samples. The analytic diagonal-Gaussian KL is evaluated exactly. The KL term is **not divided by K or N_k**; the data term is a sum over the client's local observations. This is important: PVI already incorporates client sample size through the local likelihood, so the server must not apply a second sample-count weight to the client factors.

The local q is initialized at its cavity, the local optimizer is fresh Adam for each client-round fit, and the configured local epoch count is used as a bounded approximation to the paper's local free-energy optimization. The project-wide limit `E <= 10` is enforced for PVIFL. This truncated optimization is a deliberate engineering approximation; it is not a claim that ten epochs reach the local PVI optimum.

The implementation uses the existing deterministic model architecture and `torch.func.functional_call` to evaluate sampled parameter dictionaries. It does not replace the model with a separate BBB architecture and does not change FOLA.

## 4. Server/client state and communication

For this Flower simulation, the server centrally stores one pair of natural-parameter factor arrays per client. It sends each client its own cavity Gaussian (mean and precision), rather than sending a common global q plus that client's old factor. This is algebraically equivalent for the local objective and has the same tensor shape as one diagonal Gaussian message. The client returns its optimized local posterior q_k; the server performs the damped factor update.

This central factor table is a simulation/state-management choice. It is not an additional probabilistic approximation. It does mean the server stores O(KD) factor state. For the current K=20 settings this is manageable, but CIFAR-10's large parameter count makes checkpoint size and I/O worth monitoring.

PVIFL requires full participation each synchronous round and client-specific cavity downlinks, so the configuration requires `clients_per_round == num_clients`, deterministic logical client IDs, and `communication.downlink_mode: unicast`. The communication ledger counts one mean/precision cavity message per client downlink and one mean/precision local-posterior message per client uplink. This is dense non-wireless PVIFL; sparse FedKLS and wireless resource allocation are not implemented for this method.

The per-client factor table is saved in the same atomic resume generation as the global posterior. A PVIFL resume is rejected if the factor state is missing, has the wrong layout, or does not reconstruct the committed global posterior. This is necessary: a global q alone is insufficient to continue PVI because each client's old factor is needed to form its next cavity.

## 5. Predictive evaluation

PVIFL reports two accuracies:

- `accuracy` / `pvifl_mc_accuracy`: posterior-predictive accuracy using Monte Carlo samples from the global q.
- `pvifl_mean_accuracy`: accuracy of the posterior-mean network.

The mean-network metric is provided for a direct diagnostic comparison with the existing FOLA paper-mean evaluation. For the primary Bayesian predictive comparison, use posterior-predictive metrics (accuracy, NLL, Brier, ECE, entropy and mutual information) and report the evaluation MC count. Do not compare PVIFL's MC accuracy to FOLA's mean-only accuracy without labeling the distinction. A fair secondary comparison should also evaluate FOLA with its MC posterior predictive enabled, or compare posterior-mean metrics for both.

## 6. Exact comparison conditions used in the supplied configs

The two supplied configs preserve the repository's selected FOLA non-IID/data-availability conditions:

| Setting | MNIST | CIFAR-10 |
|---|---|---|
| Clients / participation | 20 / 20 | 20 / 20 |
| Partition | fixed labels, 10 samples/client, 1 label/client | paper Dirichlet, alpha=0.01 |
| Local data fraction | 200 assigned examples total | 1.0 (all examples in each Dirichlet client partition) |
| Model | `mnist_cnn_16_32_128` | `paper_basiccnn` |
| Batch size | 10 | 32 |
| Local epochs | 5 | 10 |
| Global rounds | 150 | 150 |

**Important:** the selected CIFAR-10 *main paper* FOLA profile has `local_data_fraction=1.0`. It is strongly non-IID (`alpha=0.01`) but does not additionally subsample each client's Dirichlet partition, so it should not be described as extra data-scarce. The original archive also contains a matched CIFAR-10 FOLA/FedAvg half-data condition (`alpha=0.01`, `local_data_fraction=0.5`). To explicitly test data scarcity on CIFAR-10, use the supplied `pvifl_cifar10_a0p01_f0p5.yaml` and compare it with that exact half-data FOLA baseline. Do not compare `f=0.5` PVIFL with `f=1.0` FOLA.

The configs use the same data partition definitions, model architecture, client participation, batch size and local epoch limit as their corresponding FOLA conditions. PVI-specific optimizer/prior/damping parameters are separate and explicit.

## 7. Paper-faithful versus matched-initialization prior

The paper uses a standard Normal prior. The config field `pvifl.prior_mean_mode` exposes two choices:

- `zero`: standard zero-mean Gaussian prior, the paper-faithful mean choice.
- `model_init`: Gaussian prior centered at the common deterministic model initialization. This is a matched-initialization adaptation intended to reduce initialization as a confound when comparing against the repository's FOLA/FedAvg runs.

Both use `pvifl.prior_std`. The supplied primary configs default to `model_init`, `prior_std=1.0`; companion `*_paperprior.yaml` configs set `prior_mean_mode=zero` with all other settings unchanged. Include the zero-mean prior as a prior-sensitivity ablation before claiming the result is robust to prior choice.

## 8. What this implementation does not claim

- It does not implement sequential or asynchronous PVI.
- It does not use full-covariance or structured variational factors; it uses diagonal Gaussians.
- It does not implement local personalization heads or a separate personalized prediction model. All clients contribute to one shared global posterior.
- It does not reproduce the paper's 200-hidden-unit MNIST architecture or its 600-examples/client split.
- It does not promise convergence. PVI can oscillate or diverge; damping and numerical checks are required.
- It does not support sparse PVI messages or the current wireless allocator.
- It has not yet been run on the user's GPUs. Passing unit tests is not evidence of accuracy improvement.

## 9. Validation and run readiness

PVIFL-specific tests cover natural-parameter conversion, cavity removal, damped factor updates, improper global posterior rejection, full-client synchronous participation, local reparameterized optimization, posterior-predictive evaluation, config restrictions and factor-state checkpoint/resume. The existing FedAvg/BBB/FOLA implementations and experiment configurations are not intended to change.

Before full experiments, first run a one-round/one-client numerical smoke test on a toy model, then a small Flower/Ray run on the locked MNIST and CIFAR profiles. No full training should be launched until those integration checks pass.

## 10. Recommended staged hyperparameter tuning

Do not launch a large grid immediately. First establish a numerically stable setting with short runs, then tune one factor at a time. Keep `E<=10` throughout.

### MNIST: 20 clients, 10 examples/client, one label/client

Start from the supplied `pvifl_mnist_s10.yaml` (E=5, B=10, Adam, lr=0.002, rho=0.025, prior std=1, matched model-init prior).

1. **Prior sensitivity (10–20 rounds):** compare `prior_mean_mode=model_init` and `zero`; for each, try `prior_std` in `{0.1, 0.3, 1.0}`. Keep damping at 0.025 and lr at 0.002. The zero-mean/std-1 run is the closest to the paper's stated prior; model-init is the matched-initialisation variant.
2. **Damping stability:** with the best prior candidates, try `rho` in `{0.01, 0.025, 0.05, 0.10}`. Prefer the largest rho that keeps every global and cavity precision proper with no abrupt precision explosion. The paper's 0.025 was for 100 clients, so it is a conservative anchor, not a value to assume optimal for K=20.
3. **Local optimizer:** try Adam lr in `{5e-4, 1e-3, 2e-3}`. Keep `mc_train=1` initially; compare `mc_train=3` only if the ELBO/accuracy traces are noisy.
4. **Local compute:** primary comparison uses E=5 to match the selected FOLA profile. As an allowed ablation, try E=10; never exceed 10. Keep B=10 because each client has only 10 examples.

### CIFAR-10: 20 clients, Dirichlet alpha=0.01, local fraction=1.0

Start from `pvifl_cifar10_a0p01_f1.yaml` (E=10, B=32, Adam, lr=0.001, rho=0.025, prior std=1, matched model-init prior, gradient clip 10).

1. **Prior scale:** try `prior_std` in `{0.03, 0.1, 0.3, 1.0}`. Compare `model_init` against `zero` at least for std 0.1 and 1.0. Deep CNN weights are sensitive to prior scale; the paper's standard Normal prior is a reference, not necessarily the best scale for this architecture.
2. **Damping:** try `rho` in `{0.005, 0.01, 0.025, 0.05}`. Severe alpha=0.01 heterogeneity and the large parameter dimension make conservative damping important. Reject any run that produces an improper global/cavity precision.
3. **Local optimizer:** try Adam lr in `{3e-4, 1e-3, 2e-3}`. Start with `mc_train=1`; compare 3 only after the basic run is stable.
4. **Local compute:** keep E=10 (the project maximum) and B=32 for the primary matched comparison. Do not raise E to compensate for a poor damping/prior choice.

### Pilot protocol and acceptance gates

- First run a tiny toy-model test and one-round Flower/Ray smoke on each dataset. Then run 10–20-round pilots on the exact locked partitions. No full run until those pass.
- Keep seeds, client partitions, models, client participation, evaluation set, B and E fixed against the selected FOLA profile. PVIFL-specific prior, rho, Adam lr and MC counts may be tuned, but record every choice.
- Log `pvi_damping`, global precision min/max, client posterior precision min/max, KL-to-cavity, local free-energy/task loss, posterior-mean accuracy and MC predictive accuracy.
- Reject a candidate on any NaN/Inf, nonpositive cavity/global precision, precision-bound violation, failed checkpoint/factor reconstruction, or incomplete client round.
- Choose a setting using validation/pilot behavior (stability, NLL, calibration and accuracy), then freeze it before multi-seed test evaluation. Do not tune on the final test set.
- Compare both posterior-mean accuracy (`pvifl_mean_accuracy`) and MC predictive accuracy (`accuracy`). For FOLA, either compare mean-to-mean or rerun/evaluate FOLA MC-to-MC; label the metric definition.
- Use at least the existing multi-seed protocol (seeds 0–9) for final claims. Report mean and standard deviation and per-seed paired differences versus FOLA and FedAvg. A single seed or a short pilot is not evidence of a general performance gap.
