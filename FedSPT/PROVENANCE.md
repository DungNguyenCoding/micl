# Source and manuscript provenance

Release0.1.0 is newly assembled for this project, based on user-provided source and manuscript. No third-party license is invented or granted by this package; retain the user's original project/third-party obligations.

## Input identities

- `bayesfl20261216.zip`: `22c84ce30d5b9a18ecbe4f8f388a90f42011d7634a16f59074bfcb2788dd73c8`
- supplied manuscript (copied to docs/reference/JointOptimalProposal.pdf): `28a215e732d24c4ef2ba99bc56042bbe52540ac7b67414af76424e732c9794a4`

Reference Stage41 extracted-byte identities (line endings included):

| Original source | SHA-256 |
|---|---|
| `model.py` | `b372c17c2160737b7e47506526aa13421f1ade62a62d0561670dcee801d90fb0` |
| `train.py` | `149c405042193be734c75c2b6dd600527790bcbe4094738e9d7ed916cd731844` |
| `data.py` | `2aba6a74cd8e0d2f99b8427a4c2939b1a3698da7066c7309c74d2f312d949cac` |
| `protocol.py` | `5da7c024c677ac37170e196f44806e0ce2ddc37d2cc3a34ec0e2e18b2a4a496f` |

## Inheritance and changes

Adapted the Flipout operation, canonical ResNet layout/BN and local split optimizer from model.py/train.py. Reproduced the exact P01 CIFAR subset/partition recipe from data.py. Added general shape interfaces, MNIST/LeNet, CPU authoritative site state, independent keyed RNG and explicit strict/reference profiles. No runtime import of bayesfl is present, and no old checkpoint compatibility is claimed.

Fisher scoring, adaptive reports, full-domain fixed-total-power allocation, global NELBO, new protocol, scheduler, output conventions and tests are newly implemented for the proposal. Record actual run source snapshots and environments; the delivered ZIP alone is not a new learned result.

## Primary API references consulted

- PyTorch safe checkpoint loading: https://docs.pytorch.org/docs/stable/generated/torch.load.html
- PyTorch CUDA/reproducibility: https://docs.pytorch.org/docs/stable/notes/cuda.html and https://docs.pytorch.org/docs/stable/notes/randomness.html
- SciPy MILP: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html
- Git ignore semantics: https://git-scm.com/docs/gitignore
- NVIDIA management query utility: https://docs.nvidia.com/deploy/nvidia-smi/index.html

These references establish API behavior only; the supplied manuscript and code determine the scientific implementation. No automatic dependency upgrade is prescribed.

## 0.1.1 extension

Built against the exact hotfixed 0.1.0 packaged source and the reviewed server diagnosis archive. The earlier numerical source SHA-256 is `67fd373ef2e76ec130ba495997c063ddfeef1ac1e5b00b69abc1729246f7f4fc`; the extension is `3df113d699c5b46b4c3edf2cb294fd92503f36c81625b3b71b7f4ae7894e9650`. Existing results and source snapshots are unchanged. The optional prior center is sampled only from the seeded constructor, before any client updates, not fitted to data.

## 0.1.2 operational lifecycle extension

Based on the exact 0.1.1 packaged source verified against the Item4 review archive. Changes are outside the numerical source manifest: CLI, orchestration lifecycle, tests, docs and official configs. Numerical source SHA-256 is unchanged: `3df113d699c5b46b4c3edf2cb294fd92503f36c81625b3b71b7f4ae7894e9650`. Existing studies and checkpoints are not migrated or rewritten by the patch.
