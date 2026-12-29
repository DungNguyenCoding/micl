# outputs

Generated studies live under debug_<purpose> or full_<purpose>. Read the study_manifest.json to locate cases/methods/seeds. Full numerical metrics are portable; checkpoints and local_only are excluded from Git. See docs/ARCHITECTURE.md.

Historical checkpoint_inventory.json/latest_checkpoint.json can include retired tensors; checkpoint_retirement.json records their authorized retirement. See docs/RUNBOOK.md. Numerical metrics are always preserved.
