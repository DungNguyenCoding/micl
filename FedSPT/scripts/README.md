# scripts

User-facing CLI wrappers only; algorithms live in src/fedspt/. Run from the repository root or pass --root. Each command has --help. Queue is preview-only until --launch; study IDs require debug_ or full_.

Maintenance: manage_checkpoints.py defaults to dry-run, selects only fully completed verified study tensors and never removes final tensors unless explicitly requested with a verified review ZIP and --apply. See docs/RUNBOOK.md.
