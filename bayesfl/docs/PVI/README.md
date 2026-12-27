# PVI research

The completed CIFAR-10 Stage 41 PVI and PVI-FedKLS reference is frozen at
R200/H200, alpha=.1. Active extension: [wireless PVI joint allocation](../wireless/PVI_JOINT_ALLOCATION.md),
with the unchanged learner. Dense MNIST PVI is deferred; no MNIST Stage 41
implementation or chosen configuration exists. See [CURRENT_STATE](../CURRENT_STATE.md).

- [METHOD](METHOD.md): dense PVI mathematics, training and communication.
- [BENCHMARK](BENCHMARK.md): frozen dense PVI/FedAvg settings and results.
- [SPARSE_FEDKLS](SPARSE_FEDKLS.md): sparse accepted-site protocol and reproduction.
- [SPARSE_BENCHMARK](SPARSE_BENCHMARK.md): completed fixed-round CIFAR sparse results,
  seed-0 sweep, four-seed comparisons, portable evidence and limitations.
- [INSPECTION_R200](INSPECTION_R200.md): bounded historical FOLA and repaired alpha=.01 study.
- [LEGACY_PVIFL](LEGACY_PVIFL.md): earlier unsuccessful `pvifl` diagnostics.
- [Stage 41 reference report](reference/STAGE41_REFERENCE.txt): original text.

Dense `pvi_vi` in `src/bayesfl/stage41/` and PVI-FedKLS in `src/bayesfl/stage41_sparse/`
are separate entry points; the sparse runner reuses the frozen dense local trainer.
Neither is the older legacy `method: pvifl`. The next MNIST setting should be additive;
preserve the CIFAR reference and historical sources without modification.
