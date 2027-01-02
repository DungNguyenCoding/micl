# Section VI Item 6(a): bandwidth sweep, seed 0

The frozen R200 centered-prior CIFAR-10 configuration is unchanged. Use
`full_bandwidth_sweep_cifar10_seed0.yaml` for the new 1, 4 and 32 MHz cases
(21 runs = 3 bandwidths x 7 methods). Reuse all seven completed compatible
8 MHz runs in `full_convergence_cifar10_seed0`. There are 28 run cells in the
combined figure, but only 21 new runs. Every matched-count baseline depends
on FedSPT within its own case and seed. Unconstrained-PVI is retained as a
control in each new case; do not treat repeated controls as independent seeds.

The chosen levels span severe restriction, intermediate partial transmission,
the frozen reference, and almost-full equal-bandwidth feasibility. The same
20 s paper-core deadline, fixed power, Rayleigh channel trace, data partition,
learning objective, R200/H200, reporting N=16, MC8 trajectory, MC32 endpoint,
and MC4 NELBO settings are maintained. The 30% target is chosen before the
new bandwidth runs as a reachable intermediate milestone for the existing
selective Bayesian reference, not to guarantee a win. Record the first
measured crossing; a method that does not reach the target is right-censored
at R200 (blank, not 200 in the crossing statistics). The analysis-only
35% sensitivity target is separate and must not overwrite the 30% figure.

After both source studies pass verification, run from repository root:

```bash
python -B scripts/plot/bandwidth_sweep_combined.py \
  --studies full_bandwidth_sweep_cifar10_seed0 full_convergence_cifar10_seed0 \
  --seeds 0 --bandwidths-mhz 1 4 8 32 --target-accuracy 30
```

The helper rejects incomplete, duplicate or incompatible cells. It uses
only recorded results and the existing plotting utilities, writes PNG/PDF/CSV
plus a combined provenance manifest, and does not alter existing manifests,
checkpoints or numerical source. `--target-accuracy 35` writes a separate
folder. Preserve both studies for future plotting. Use the standard verify
and export scripts for the new study. Its review ZIP does not duplicate the
8 MHz source study; retain the original convergence review ZIP separately.
