# Git and portable research results

`debug_` unifies smoke, debugging and tuning; it is always local. `full_` means results intentionally retained as research evidence, including a single-seed study. Prefix the generated STUDY directory under outputs/logs/reports, not every metric filename. Plots have analysis-group names and are reproducible, so are ignored.

`.gitignore` allows full_ descendants and excludes debug directories, downloaded data, checkpoints, local_only,plots,cache,PID/lock/temp files. The separate staged validator enforces **50,000,000 bytes maximum per individual blob**, checks the INDEX (not only the working tree), and rejects forbidden paths even when forced with git add -f. No automatic Git commits or pushes occur.

```bash
# Once per clone, after initializing/cloning Git:
python scripts/maintenance/install_git_hooks.py
# Preview only:
python scripts/maintenance/stage_results.py --study full_convergence_cifar10
# Stage eligible compact files, NOT checkpoint tensors:
python scripts/maintenance/stage_results.py --study full_convergence_cifar10 --apply
python scripts/maintenance/check_git_files.py
git diff --cached --stat
# Review, then commit using your normal Git workflow.
```

Custom existing hook paths are not silently overwritten. Hooks can be bypassed by users, so CI/review should also run check_git_files.py. A .gitignore change does not untrack already indexed files; inspect Git history before removing anything. Enforcing a per-file limit does not bound aggregate repository/history size. Avoid repeatedly committing transient full_ logs during training; commit verified stable evidence intentionally.

## Another PC

Clone source plus full_ output metrics/config manifests; install only `requirements-analysis.txt` and run the plotting scripts. No datasets, checkpoints, CUDA or torchvision are required. Summaries/plots use repository-relative manifests. This reproduces figures from recorded data, NOT training state or a model reevaluation.

Client details are per-round compressed CSV shards, allowing analysis without a huge single table. Archives live in reports/<study>/local_only to avoid committing duplicate copies of already tracked evidence. Generated source provenance ZIPs are small and eligible; large model tensors are never bundled into Git.

## Never commit

Downloaded CIFAR/MNIST, model checkpoint tensors even if<50MB, local credentials/environment directories, debug/tuning results, lock/PID/temp files, duplicate review archives or generated plot images. Package font files are not included; plotting uses installed fonts.
