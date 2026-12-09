# PVI research

**Active implementation:** Stage 41 `pvi_vi` in `src/bayesfl/stage41/`.
Its matched comparator is `fedavg` in the same runner. The older `method: pvifl` is separate.

Read [METHOD](METHOD.md) for mathematics and state flow; [BENCHMARK](BENCHMARK.md) for frozen
settings/results; [LEGACY_PVIFL](LEGACY_PVIFL.md) for the earlier unsuccessful implementation.
The exact supplied [Stage 41 report](reference/STAGE41_REFERENCE.txt) is retained as a reference,
not overwritten by the adapted R150/R200 results.

Dense tuning is complete for the current development objective. The completed studies compare
PVI after 150/200 rounds with FedAvg after 300/400 at equal core multicast payload.
Do not mistake H150/H200 (LR decay horizons) for different algorithms.

## Next possible extension, not yet implemented

PVI-based FedKLS would need a sparse **accepted-site update** protocol. A missing coordinate
retains the client's previous accepted site; it is not automatically replaced using the
FOLA decoder. Clients and server must apply the same accepted-coordinate mask, including any
precision rejection. Signed sites are not necessarily normalizable Gaussians.

KL scores should compare valid posterior distributions, not arbitrary signed sites.
One proposed reference is the posterior resulting from replacing one client's site, compared
with the broadcast global posterior. Properness and KL direction must be stated explicitly.
A per-coordinate diagonal KL reconstruction argument is not a proof of joint multi-client
optimality or accuracy. No selector, packet layout or sparse LR schedule is frozen yet.

Before any implementation: define site state/versioning, inclusion/mask payload, dense limit,
random comparator, BN/control accounting, properness handling, resume semantics and tests.
The dense `r=1` limit must agree with the existing implementation under controlled RNG.
Error feedback, wireless allocation, clipping or changed precision floors are separate
algorithmic changes; they must not be silently bundled into “compression.”

No sparse PVI or wireless PVI training is authorized by this documentation release.
