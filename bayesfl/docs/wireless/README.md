# Wireless research — historical FOLA and additive PVI study

Active extension (2026-12-21): [PVI joint allocation implementation and runbook](PVI_JOINT_ALLOCATION.md).
It is a separate module, with CPU/synthetic evidence only at delivery. Real CUDA pilot/main
results are pending. The existing dense/fixed-retention Stage 41 runners remain non-radio references.

The remainder of this page records the historical **FOLA/FedKLS wireless** implementation,
not the new PVI implementation.

Detailed implementation/configuration/runbook/proposal/validation records are preserved under
`docs/wireless/` inside the [indexed old documentation archive](../archive/README.md).
Use that exact evidence for deeper changes rather than deriving an algorithm from this overview.

## Implemented contract

Opt-in legacy `wireless.enabled`; methods remain FOLA/FedAvg. The new code lives under
`src/bayesfl/wireless/` and uses local or Flower/Ray adapters. All clients train a full local model
once per round and cache ranked KL scores. Repeated allocation/price queries do not retrain.

Lifecycle: PREPARE global snapshot → TAIL/PRICE queries → integer-count/bandwidth GRANT →
UPLOAD selected pairs → RELEASE → aggregation/evaluation → completed-round commit.
Only PREPARE carries the model downlink; queries carry scalars. Snapshot/layout/client/round
bindings and packet validation reject stale or malformed responses.

For remaining upload window U and spectral efficiency c_k, a packet with m<d coordinates has
`L(m)=64m+8ceil(d/8)` bits; the v2 dense alternative has `L(d)=64d` with no bitmap.
Required bandwidth is `L(m)/(U*c_k)`. The joint objective is sample-weighted discarded KL.
The allocator returns a feasible integer solution with numerical lower-bound/gap diagnostics,
not a universally certified global integer optimum.

Strict/score-floored KL uses raw FOLA precisions consistently. Omitted coordinates reconstruct
from the immutable broadcast and use the original reducer. No PVI sites are involved.

## Physical and resource assumptions

Fixed PSD: SNR=PSD*gain/noise_PSD; c=log2(1+SNR), independent of allocated bandwidth.
Fixed gains, counter-seeded block-Rayleigh gains, or pinned traces are supported.
A fixed-total-power model would change this derivation; it is not an equivalent config switch.

Time counts dense worst-channel multicast, maximum modeled full local preparation, reserved
control, maximum upload duration and idle to a fixed slot boundary. It is not GPU wall time.
Successful digital decoding does not add analog noise to the transmitted parameter values.
UL/DL transmit energy is PSD*bandwidth*airtime, not total device/compute/control energy.
No AirComp, client dropping, retransmissions or mid-round resume is implied.

## Recorded completed studies

The old November9 “not yet run” status was superseded by dated November10/12 evidence.
The archived joint reference reached52.63% atR150, CIFAR alpha0.01/fraction1.0,20 clients,
seed0, fixed gains, B=1MHz and U=58.973s.
Sensitivity endpoints recorded in the November12 report:
U48.973/38.973/28.973s →50.25/52.47/43.43%;
B0.55/0.75/0.95MHz atU58.973s →47.29/52.53/54.01%.

These are single-seed modeled studies. Accuracy is non-monotone, and a shorter U also changes
modeled elapsed time. Historical scenario labels included `EXAMPLE_NOT_LOCKED`.
Additional equal-bandwidth results were later supplied in chat; do not treat a chat summary as
a substitute for its exact raw run/config when generating a new table.

Some transferred wireless resume JSON/ledger files previously failed raw-byte hashes after
line-ending conversion. Do not weaken integrity checks or resume from a metric-only copy.
Preserve complete raw checkpoint/ledger pairs and verify the exact run before continuation.

## Operational files and compatibility

Outputs include global, wireless-round and wireless-client CSVs, resolved/source configs,
partition/environment metadata, wireless protocol/layout, pinned traces, event ledger and
wireless_resume JSON/NPZ. The Git allowlist retains plot-ready CSVs and small configs, not
full events, allocation histories or resume arrays.

`scripts/prepare_wireless_study.py` and `scripts/check_cifar_wireless_scenario_v1.py` still read
`docs/EXPERIMENT_REGISTRY.json`; it is retained unchanged.
`docs/tools/export_handoff.py` supports explicit `--wireless-run-dir` selection.
The known commands/physical values must be read from the archived RUNBOOK/CONFIGURATION before
launching a historical scenario; no new wireless queue is authorized here.

The new PVI extension defines its separate site synchronization, sparse packet model, feasibility,
timing and validation gates in the linked owning guide; do not apply the historical FOLA contract to it.
Do not label the current PVI multicast byte budget a wireless latency result.
