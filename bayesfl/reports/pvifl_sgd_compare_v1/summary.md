# PVIFL one-shot tuning results

Screening rounds: 20
Seed: 0

Mean accuracy is the primary apples-to-apples metric against FOLA.
MC predictive accuracy, NLL, ECE and precision diagnostics are reported separately.

| Dataset | Candidate | Status | E | Prior std | Damping | LR | Mean acc % | MC acc % | MC NLL | KL-to-cavity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist | sgd01 | COMPLETE | 5 | 0.03 | 0.05 | 0.0001 | 13.16 | 11.93 | 2.308323821283513 | 0.1056318473815918 |
| mnist | sgd02 | COMPLETE | 5 | 0.03 | 0.05 | 0.0005 | 15.989999999999998 | 12.659999999999998 | 2.2997235552287982 | 1.5305800965428353 |
| mnist | sgd03 | COMPLETE | 5 | 0.03 | 0.05 | 0.001 | 15.06 | 12.42 | 2.2996574825235245 | 4.034891764223576 |
| cifar10_f0p5 | sgd01 | COMPLETE | 5 | 0.03 | 0.05 | 0.001 | 15.39 | 14.04 | 2.346786433883598 | 160.1041933314957 |
| cifar10_f0p5 | sgd02 | COMPLETE | 5 | 0.03 | 0.05 | 0.003 | 16.56 | 15.540000000000001 | 2.3535212588540997 | 224.39926715322184 |
| cifar10_f0p5 | sgd03 | COMPLETE | 5 | 0.03 | 0.05 | 0.01 | 17.5 | 16.66 | 2.3390151902195817 | 338.1658070700789 |

## Interpretation notes

- Do not select a candidate using accuracy alone.
- Reject non-finite or incomplete runs.
- Check that global precision remains positive and does not saturate its configured bounds.
- Prefer candidates with improving posterior-mean and MC predictive performance.
- This is a single-seed screening experiment, not a final statistical comparison.
- Do not rank candidates by ELBO alone.
