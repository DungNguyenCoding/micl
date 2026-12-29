# FedSPT 0.1.0 — verification report

Release date: 2026-12-28. Numerical source SHA-256: `67fd373ef2e76ec130ba495997c063ddfeef1ac1e5b00b69abc1729246f7f4fc`.

## Executed verification

| Check | Result |
|---|---|
| Final unit/regression suite | **80 passed** |
| Full subprocess CPU synthetic queue | **14/14 completed**: seven primary methods, two image shapes, two rounds each |
| Numerical/packet/work/endpoint checks and checkpoint loads | **14/14 passed**, 28 rounds, 56 client-round records |
| Separate-process checkpoint exercise | Intentional R1 pause (exit75), fresh process resume to R2 (exit0), verified checkpoint |
| Exact uninterrupted versus resumed CPU state | Passed, including sites, posterior, BN and persistent Adam |
| Completed queue resumed again | No training jobs relaunched; all42 metric CSVs unchanged |
| Mock physical-GPU scheduling | Two lanes, injected OOM, bounded retry/resume while another job continues, completed-job skipping |
| Mathematical reference checks | Fisher matrix/closed form, minimax knots vs exhaustive search, independent LP/MILP/integer references |
| Original CIFAR partition | Exact P01 hash;704 steps/round and client sizes reproduced |
| Inherited ResNet kernels | Deterministic/Bayesian initial parameters and train/eval, sampled/mean forward outputs byte-identical to extracted original model.py |
| CIFAR/MNIST model/config preflight | Passed without downloading or accessing real datasets |
| Data interfaces | MNIST/CIFAR shape and real uint8 normalization interfaces tested |
| Plotting | All six interfaces tested; actual synthetic trajectory PNG/PDF/CSV generation; four-seed sample-SD fixture verified |
| Plot-only imports | Verified without importing torch/torchvision |
| Repository safety | Prefix ignore rules, forced checkpoint rejection and >50,000,000-byte INDEX blob rejection tested |
| Source compatibility | Maintained Python parsed with Python3.10 grammar; executed on Python3.13.5 |
| Documentation | All local links, Python syntax and base/study config schemas checked |

The completed operational queue used Tiny networks and synthetic images/labels in MNIST and CIFAR input shapes, NOT real datasets or full ResNet training. The ResNet parity check compares inherited network kernels, not complete old/new training trajectories.

## Local environment

```json
{
  "python": "3.13.5",
  "numpy": "2.3.5",
  "torch": "2.10.0+cpu",
  "scipy": "1.17.0",
  "cuda_build": null,
  "platform": "Linux-6.18.64-x86_64-with-glibc2.41"
}
```

## Not performed

No real CIFAR-10/MNIST dataset download, full real-data local training, CUDA execution, real GPU OOM recovery, remote server installation or new research accuracy benchmark was performed here. The new manuscript profile is not empirically tuned. Actual peak host RAM/VRAM and full-size allocation/training throughput require server measurement. The fake-GPU test proves controller behavior, not physical memory reservation.

No original bayesfl source, historical experimental records or user server processes were modified. Existing historical checkpoints are not compatible with this new implementation.

## Evidence

The separate `FedSPT_v0.1.0_Verification_Evidence.zip` contains final pytest, documentation, model-parity, preflight, subprocess-run/restart/verification and completed-run-skip logs; numerical verification JSON; compact synthetic review records; and generated synthetic figures. Model checkpoint tensors are excluded from the review archive. The release source archive contains no generated debug studies.

Development checks caught and corrected a JSON scientific-notation parsing issue before final validation. Tool-imposed timeouts also interrupted earlier local checks; final validation used complete uninterrupted test invocations. Neither is hidden as a successful real CUDA run.

## CLI import-path hotfix (2026-12-28)

The user's server passed the original 80 tests and release/documentation checks, but real-data preflight failed because `scripts/tools/profile.py` shadowed standard-library `profile`. The same class of collision was possible with `scripts/experiments/queue.py`. The error was independently reproduced in a fresh local Python process, then fixed in the shared bootstrap without changing numerical source. Both new subprocess regression cases, the complete 82-test suite, torch/torchvision imports, CPU preflight (no real data access), smoke queue preview and documentation checks passed locally. The real CUDA/data-check gate must still be rerun on the server.

## Next gate

Follow RUNBOOK: fresh-directory install/integrity → tests → real-data preflight → two-round real CUDA smoke → review → short pilot → approved full study. Sharing is allowed; VRAM checks reduce but cannot eliminate contention-related OOM risk.

## 0.1.1 centered prior extension (2026-12-28)

Numerical source SHA-256 `3df113d699c5b46b4c3edf2cb294fd92503f36c81625b3b71b7f4ae7894e9650`. Local CPU full pytest: 89 passed (82 prior tests plus 7 centered-prior tests). Added tests cover q0=p, zero sites, same constructor center across sigma=.05/.01 and historical P01, seed reproducibility, silent commit, analytic nonzero-center KL, natural-parameter aggregation/cavity identities, two synthetic FedSPT rounds under both sigma choices, strict config validation and exact synthetic uninterrupted/resumed PVI checkpoint state with center identity. Verified four-job queue preview. Ran four two-round synthetic comparisons on both old and new source (zero prior and P01-reference x Unconstrained-PVI and FedSPT); all non-timing fields matched exactly in all 12 global/round/endpoint CSVs. This is not an old/new real CUDA parity test. See CURRENT_STATE/RESULTS for the reviewed server evidence using 0.1.0. No physical CUDA or real CIFAR-10/MNIST training was performed with 0.1.1 here. The test suite does not establish learning accuracy, theorem assumptions or final hyperparameter choices.

## 0.1.2 checkpoint lifecycle (2026-12-29)

97/97 local CPU tests passed (89 existing + 8 lifecycle/Item5 regression tests). Tested dry-run, verified final-only trimming, idempotence, preserved metrics and inventory, explicit verified-export requirement for all-tensor retirement, mismatched export/hash refusal, missing-without-receipt refusal, paused/locked study refusal, preflight of all selected runs before any removal, CLI pause/resume and automatic pruning, pinned rounds and unchanged numerical source identity. A real subprocess synthetic CPU queue completed adaptive/common/exact reporting (3/3 two-round jobs); all kept exactly one final tensor and passed strict checkpoint verification; reporting plots generated. Explicit remove-all against verified review ZIP then numerical verification and completed-queue resume succeeded; no worker relaunched and all metric hashes remained unchanged. The nine-job official Item5 preview passed. Item4 uploaded real archive: 3377 hashes and 15/15 numeric verifications passed, with all fixed counts checked; actual tensors not included. An initial unbounded-thread pytest invocation timed out; the final complete suite with OMP/MKL/OpenBLAS thread counts set to one passed. These local tests do not exercise real CUDA cleanup on the server or full-size exact-reporting training. No user study outputs were modified in packaging.
