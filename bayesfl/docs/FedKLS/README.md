# Historical FOLA-based FedKLS reference

Preserved research, not the current development target. Stage41 PVI/FedAvg is a separate setting.
The detailed original notes, manifests, mathematical proposals and commands remain in the
[indexed documentation archive](../archive/README.md). The live compatibility registry stays at
[../EXPERIMENT_REGISTRY.json](../EXPERIMENT_REGISTRY.json).

## Algorithm and round flow

Broadcast one global diagonal Gaussian. Every participating client trains the **full model**.
FOLA obtains a mean and raw precision estimate using its saved local-prior and squared-gradient
curvature settings. Score coordinates with `KL(global_before || local_after)` and rank model-wide;
random selection is the comparison. Upload selected float32 mean/raw-precision pairs plus bitmap.

An omitted coordinate means use this round's exact broadcast value for that client's reconstruction,
not zero weight, local pruning, or another round's model. The server uses the original
sample-weighted Gaussian-product reducer, without per-coordinate client-weight renormalization
or1/r scaling. Coordinates omitted by all clients are restored exactly. Compression is after
training and does not reduce the local network's training dimension.

CIFAR can have zero raw precision: a score-only floor regularizes KL scoring, not the stored,
transmitted or aggregated raw precision. Preserve the recorded policy rather than treating
score flooring as posterior precision learning.

## Locked legacy primary profiles

| Setting | MNIST repository primary | CIFAR repository primary |
|---|---|---|
| Model/dimension | CNN16–32–128 /80,202 | BasicCNN /878,538 |
| Clients |20/20|20/20|
| Data |10 images,1 label/client, seed0|alpha0.01, fraction1.0, seed0|
| E/B |5/10|10/32|
| FOLA LR |0.1 constant|0.02 cosine H400, min0.0001|
| Prior coefficient |0.01|0.01|
| Dense/sparse clipping |off|norm10|
| Primary FedAvg |0.1 constant, clipped recovered Stage23|0.01 constant|
| Dense/FedAvg plotted endpoint |R150/R300|R150/R300|
| Core reference budget |2,021,090,400 bytes|22,139,157,600 bytes|

The first-submission manuscript says MNIST five samples/client, whereas the later repository's
selected main profile is s10/seed0. The s5/seed3 alternative is retained. Do not silently equate
these settings. Historical CIFAR allocator flooring/backfilling means fraction1.0 is not an
automatic guarantee of exactly50,000 unique assignments.

The old notes report selected single-seed endpoints MNIST89.44% dense FOLA vs88.23% FedAvg and
CIFAR53.10% vs47.28%. These are historical document records; this documentation migration does
not retrain or independently revalidate those checkpoints. Never compare them directly with
Stage41's ResNet-20/100-client results as an algorithm-only accuracy gain.

## Communication and plots

Dense FOLA core bytes: `8*d*(K+1)`; FedAvg: `4*d*(K+1)`.
Sparse core bytes with m=ceil(r*d): `8*d + K*(8*m + ceil(d/8))`.
Use the saved packet version/full-retention behavior. The fixed byte cap can allow many more
sparse rounds; LR horizon is not automatically changed to that cap.

Existing main plotter:
`python -B scripts/plot_ieee_multicast_results_mnist_s10_stage22.py --mnist-fedavg clipped`
after reading its `--help` in the actual source.
Its old display smoothing and zoom are historical plotting choices, not raw result smoothing.

Cross-PC requirements: preserve exact relative output paths, global metric CSVs, configs,
partition metadata and the registry. Some multiseed plotting helpers read absolute `run_dir`
values in old summaries; a copied CSV does not automatically rewrite those paths.
Use explicit path mapping/updated plotting code rather than pretending the old server path exists.

## Tools and evidence retention

`docs/tools/export_handoff.py --check` still validates the24 selected primary endpoints;
it does not select the Stage41 benchmark. Its explicit wireless mode remains available.
Earlier root reports/install notes are in the archive and are not current commands.

Keep completed multiseed results, missing-ratio supplements and old publication figures.
Do not delete failed/partial outputs without distinguishing them from selected completed runs.
No new FOLA tuning or source migration is requested in this documentation phase.
