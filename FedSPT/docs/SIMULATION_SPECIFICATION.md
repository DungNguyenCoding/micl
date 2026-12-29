# Simulation profiles and configuration contract

Base settings are resolved through `src/fedspt/config.py`. The complete resolved dictionary is frozen in each run; unknown keys fail. Study YAML defines method/seed/case combinations and strict overrides. These values are implementation starting points, not newly optimized research hyperparameters.

## Original CIFAR-10 diagnostic manuscript profile (historical control)

`base/cifar10_manuscript.yaml`: 10,000 class-balanced training images,10,000 test images,100 clients, frozen P01 Dirichlet0.1 subset/partition seeds0; ResNet-20 with269,034 Gaussian coordinates and2,752 BN floats. Partition hash `a22b167a36d9f6332893d76abc39f3e48bd357a15d14dce1dfcaacfc1e130904`; client sizes4/70/702 min/median/max; E2/B32 yields704 optimizer steps and19,990 presentations/round. No augmentation.

Prior N(0,.05²), initial q=prior, zero sites, beta1, damping.01. Mean LR.08, rho LR.001, momentum.9, cosineH200 floor.01, no Bayesian weight decay. Fresh mean SGD each client visit; rho Adam moments retained. FedAvg scalar model weight decay.0005 is a separate configurable baseline setting. Strict cavity and commit; numerical precision floor1e-8.

MC8 trajectories at round0,1,every10 and requested endpoint; MC32 final endpoints saved separately. NELBO uses4 training-data draws per minibatch by default, covers ALL selected train examples including local singleton remainders. ECE15bins. Evaluation batch256, progress every10batches.

Example radio:1MHz total bandwidth,20s upload deadline,0.01W fixed TOTAL power/client,N0=1e-17W/Hz,pathloss exponent3.5,distancesuniform50–200m,independent Rayleigh power fades each round,seed20261228. These are declared synthetic radio-model settings, NOT the old 25% fixed-PSD scenario and NOT calibrated to a proven final accuracy. Selection count can be0. Reporting adaptive16segments, numerical relative tolerance1e-7. Greedy LP/integer recovery over the unrestricted useful integer count domain; optional small MILP capped at10,000variables/30s.

## P01 reference bridge

`base/cifar10_p01_reference.yaml`: preserves the established CIFAR data/model/optimizer settings, random initial means and sigma0.01 vs prior.05, beta.1,damping.03, reference cavity floor and coordinate rejection. The new radio, undamped scores,CPU fp64site state and keyed RNG still apply. It is an explicit engineering bridge, NOT a bitwise replay of the completed FedKLS benchmark and NOT loadable from its checkpoint files. Do not mix this profile with strict manuscript runs under one method label.

## MNIST

`base/mnist_manuscript.yaml`: one28x28channel,normalization(.1307,.3081),LeNet,balanced10,000train and10,000test,100clientsDirichlet.5,min2,subset/partitionseed0. Shared strict manuscript optimizer/prior/damping; independent shape-aware architecture. The MNIST learning settings are initial choices, not tuned results. Dynamic layouts supply all payload dimensions.

## Synthetic verification

`base/synthetic_test.yaml`: explicit synthetic images/labels with CIFAR or MNIST shape,20train10test,2IIDclients,Tiny network,E1/B4,R2/H200,MC2trajectory/MC3endpoint,1NELBOdraw,4reportsegments. It cannot use a full_ study name. It tests code paths without downloading or impersonating real data.

## Independent identities

Training seeds alter model/stochastic local fits. Partition/subset seeds and radio seed have their own fields. Channel trace and random masks are counter/key based, not consumed from training RNG. Evaluation temporarily isolates RNG. Explicitly log shared partition/channel realization when summarizing multiple training seeds.

## Storage and state

Site h/lambda arrays are CPU fp64; rho moments fp32; agesint32,seenbool. Approximately K*d*29 bytes of long-lived Bayesian site/memory/age state plus global arrays after Adam initialization; candidate/model/dataset/diagnostics and transactional copies add substantial peak RAM. Preflight reports only this base estimate.

Active atomic checkpoints keep explicitly named rounds plus latest2; official centered CIFAR studies set keep_rounds: []. After a successful verified CLI completion the operational 0.1.2 policy retains the final checkpoint (and explicit pinned rounds). See RUNBOOK for manual retirement and disk planning. During atomic writes extra disk space is required. For100-clientResNet, a state can approach0.8GB before history/serialization. Estimate a study's retained checkpoint cost from measured files and run matrix; do not promise that a fixed amount of disk is always enough. Large client diagnostics are one gzipCSV per round, not a growing single>50MB file. Logical checkpoints stay local even when small.

## Fixed-prior diagnosis (0.1.1; historical)

`studies/debug_cifar10_prior_diagnosis_r20.yaml` uses Unconstrained-PVI only, seed0, R20, H200, beta1, damping.01 and strict validity. Its four cases cross prior center (zero vs seeded constructor mean) and prior/initial posterior standard deviation (.05 vs .01). All cases start at the specified prior with zero sites. The original zero-center .05 case is replayed under the new source to check that the previous control is reproducible. The two centered cases use exactly the same seeded ResNet mean as P01 initialization; unlike P01 their Gaussian prior is centered there, their sigma0 equals prior_sigma, and their sites start at zero. This is a different fixed prior, not a re-interpretation of the old prior or an empirical Bayes fit. The actual center vector is preserved in checkpoints and its SHA-256 (canonical little-endian float64 encoding) is recorded in run_config.json. Resume/verification checks the center identity. No default manuscript or P01 base setting has been changed. This diagnostic is complete. See RESULTS and CURRENT_STATE.

## Frozen official CIFAR-10 profile

`base/cifar10_manuscript_centered.yaml` is authoritative for the seed0 manuscript phase. It keeps the CIFAR data, model, optimization and evaluation settings above, but uses centered_prior, prior_sigma=sigma0=.01, beta1, damping.01, strict validity, R200/H200, 8MHz and 20s, adaptive16segments; checkpoint_every10, keep_rounds empty. This fixed prior was selected after the controlled 2x2 diagnosis and R50 pilot. No posthoc selection based on which method wins. Item 4 changes only selector and fixed retention; Item 5 changes only reporting mode/segments. MC8 trajectory and MC32 final endpoint remain separate. All Bayesian methods share the seed-dependent fixed prior center within each seed. The deterministic BN side state and approximate local solver must be described as implementation details when interpreting the theorem.
