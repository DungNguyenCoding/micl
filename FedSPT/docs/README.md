# Documentation index and reading order

The repository, not a conversation transcript, is the durable project handoff. Start with `CURRENT_STATE.md`, `WORKFLOW.md`, `QUEUE_GUIDELINES.md`, then inspect the actual code/configuration relevant to the task.

| Authoritative document | Responsibility |
|---|---|
| [CURRENT_STATE.md](CURRENT_STATE.md) | What exists, what was validated, and the next action |
| [WORKFLOW.md](WORKFLOW.md) | User/GPT collaboration and handoff rules |
| [QUEUE_GUIDELINES.md](QUEUE_GUIDELINES.md) | Required contents of a simulation delivery |
| [START_HERE.md](START_HERE.md) | Server installation and initial smoke commands |
| [RUNBOOK.md](RUNBOOK.md) | Actual supported commands, monitoring, recovery, exports |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Module boundaries, paths and extensions |
| [CODING_CONVENTIONS.md](CODING_CONVENTIONS.md) | Numerical, naming and development conventions |
| [MATHEMATICAL_FORMULATION.md](MATHEMATICAL_FORMULATION.md) | Implemented scientific definitions |
| [MATHEMATICAL_REVIEW_20270102.md](MATHEMATICAL_REVIEW_20270102.md) | Conditional tempered extension and unresolved theory coverage |
| [PAPER_MAPPING.md](PAPER_MAPPING.md) | Manuscript equations → source → tests |
| [METHODS.md](METHODS.md) | Methods, references and matched-count semantics |
| [SIMULATION_SPECIFICATION.md](SIMULATION_SPECIFICATION.md) | Profiles, values, data and evaluation policies |
| [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) | Six paper experiment groups and runnable matrices |
| [RESULTS.md](RESULTS.md) | New-study evidence status; not historical results relabeled |
| [GIT_GUIDELINES.md](GIT_GUIDELINES.md) | Official-result eligibility and staged size limit |
| [CHANGELOG.md](CHANGELOG.md) | Significant implementation changes |
| [VALIDATION.md](VALIDATION.md) | Exact verification performed and not performed |
| [../PROVENANCE.md](../PROVENANCE.md) | Inherited source identity and external API references |

Evidence precedence: raw source + resolved configuration determine executed behavior; committed metrics/checkpoint manifests determine recorded outcomes; the manuscript determines its stated mathematics. Documentation explains these sources and must not override conflicting facts. A live server status is unknown unless the user supplies it or a genuine server tool reads it.

One owner per subject. Link instead of copying whole tables among documents. Configuration YAML and resolved `run_config.json` are authoritative numerical values; this index is not a second configuration registry.
