# PVIFL one-shot tuning results

Screening rounds: 20
Seed: 0

Mean accuracy is the primary apples-to-apples metric against FOLA.
MC predictive accuracy, NLL, ECE and precision diagnostics are reported separately.

| Dataset | Candidate | Status | E | Prior std | Damping | LR | Mean acc % | MC acc % | MC NLL | KL-to-cavity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist | 01_oa01 | COMPLETE | 1 | 0.03 | 0.005 | 0.0005 | 11.18 | 11.29 | 2.314771383350439 | -0.0008199766278266906 |
| mnist | 02_oa02 | COMPLETE | 5 | 0.03 | 0.005 | 0.002 | 11.25 | 11.459999999999999 | 2.318372479213501 | 48.63875095933676 |
| mnist | 03_oa03 | COMPLETE | 5 | 0.03 | 0.05 | 0.0005 | 19.34 | 13.819999999999999 | 2.289827213573431 | 5.285085606575012 |
| mnist | 04_oa04 | COMPLETE | 1 | 0.03 | 0.05 | 0.002 | 12.23 | 10.45 | 2.296420651365406 | -0.0003954842686653137 |
| mnist | 05_oa05 | COMPLETE | 5 | 0.1 | 0.005 | 0.0005 | 12.520000000000001 | 9.569999999999999 | 2.509135996191847 | 1.8148197492957114 |
| mnist | 06_oa06 | COMPLETE | 1 | 0.1 | 0.005 | 0.002 | 11.97 | 9.64 | 2.5260153472464344 | 0.0005279526114463807 |
| mnist | 07_oa07 | COMPLETE | 1 | 0.1 | 0.05 | 0.0005 | 12.01 | 9.629999999999999 | 2.5081083245894287 | 0.0005061477422714233 |
| mnist | 08_oa08 | COMPLETE | 5 | 0.1 | 0.05 | 0.002 | 10.100000000000001 | 8.9 | 2.335124306329821 | 9.683067890703677 |
| mnist | 09_anchor_midstd03 | COMPLETE | 5 | 0.3 | 0.025 | 0.001 | 14.42 | 10.71 | 4.715879137496039 | 1.0034652930498122 |
| mnist | 10_anchor_current_matched | COMPLETE | 5 | 1.0 | 0.025 | 0.002 | 10.100000000000001 | 10.72 | 5.2903110051448285 | 0.9379934310913086 |
| mnist | 11_anchor_paper_standard_normal | COMPLETE | 5 | 1.0 | 0.025 | 0.002 | 8.92 | 10.11 | 5.20191731700569 | 0.9307567399740219 |
| mnist | 12_anchor_tight_rho025 | COMPLETE | 5 | 0.1 | 0.025 | 0.002 | 10.13 | 9.27 | 2.3562507429279376 | 13.288687953352929 |
| cifar10_f0p5 | 01_oa01 | COMPLETE | 5 | 0.03 | 0.005 | 0.0003 | 12.659999999999998 | 12.479999999999999 | 2.326521706039554 | 320.552766882117 |
| cifar10_f0p5 | 02_oa02 | COMPLETE | 1 | 0.03 | 0.005 | 0.001 | 11.55 | 11.5 | 2.339062292499622 | 875.5573094175454 |
| cifar10_f0p5 | 03_oa03 | COMPLETE | 5 | 0.03 | 0.05 | 0.0003 | 16.04 | 14.790000000000001 | 2.3466408140645822 | 443.1602489578928 |
| cifar10_f0p5 | 04_oa04 | COMPLETE | 1 | 0.03 | 0.05 | 0.001 | 13.01 | 13.209999999999999 | 2.353266775583871 | 866.3669737915363 |
| cifar10_f0p5 | 05_oa05 | COMPLETE | 1 | 0.1 | 0.005 | 0.0003 | 10.95 | 10.82 | 2.627298631422282 | 159.59692614557756 |
| cifar10_f0p5 | 06_oa06 | COMPLETE | 5 | 0.1 | 0.005 | 0.001 | 10.13 | 10.68 | 2.584807409692015 | 921.2509423996252 |
| cifar10_f0p5 | 07_oa07 | COMPLETE | 1 | 0.1 | 0.05 | 0.0003 | 10.71 | 10.51 | 2.528871994439253 | 13.088264181730588 |
| cifar10_f0p5 | 08_oa08 | COMPLETE | 5 | 0.1 | 0.05 | 0.001 | 10.0 | 10.18 | 2.312541588948616 | 232.71022344975324 |
| cifar10_f0p5 | 09_anchor_midstd03 | COMPLETE | 5 | 0.3 | 0.025 | 0.0005 | 10.0 | 9.86 | 4.3235563091619165 | 122.11755156901148 |
| cifar10_f0p5 | 10_anchor_current_matched | COMPLETE | 10 | 1.0 | 0.025 | 0.001 | 10.0 | 9.67 | 3.6588775433343255 | 245.44529214539622 |
| cifar10_f0p5 | 11_anchor_paper_standard_normal | COMPLETE | 10 | 1.0 | 0.025 | 0.001 | 10.0 | 10.02 | 3.63963179287989 | 242.69371336584555 |
| cifar10_f0p5 | 12_anchor_tight_rho025 | COMPLETE | 5 | 0.1 | 0.025 | 0.001 | 10.0 | 10.290000000000001 | 2.3853669393227848 | 698.8465945472063 |

## Interpretation notes

- Do not select a candidate using accuracy alone.
- Reject non-finite or incomplete runs.
- Check that global precision remains positive and does not saturate its configured bounds.
- Prefer candidates with improving posterior-mean and MC predictive performance.
- This is a single-seed screening experiment, not a final statistical comparison.
- Do not rank candidates by ELBO alone.
