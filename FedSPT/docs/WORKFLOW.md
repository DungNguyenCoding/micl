# User / assistant working agreement

The user runs Linux/CUDA simulations through SSH. The assistant reads supplied code/evidence, proposes or implements changes, supplies complete copy-and-paste commands, and reviews returned archives. Neither side should rely on old conversation context as the sole scientific record.

## Before changing code

Read README, CURRENT_STATE, QUEUE_GUIDELINES, relevant owner documents, and exact current source. Identify what is mathematical, numerical or operational. Preserve completed studies. No hidden retuning, automatic dataset downloading, dependency upgrade, deletion of results or reclassification of debug runs as real evidence.

## Every implementation delivery

Deliver actual files or a self-contained archive, not only snippets. State affected modules, mathematics, configuration changes, compatibility, installation/rollback, tests actually executed, remaining untested paths and exact operating commands. Update the owner documents and CHANGELOG. Validate links and script arguments. Never claim a GPU run, trained accuracy or successful remote installation without evidence.

## Every simulation delivery

Follow QUEUE_GUIDELINES. Explain purpose, full method/seed/case matrix, reused references and fixed endpoint. Provide preflight, read-only preview, detached launch, individual component logs, status, safe stop/resume, verification, plotting and one combined review ZIP. Do not force the user to launch individual matrix jobs manually. Prefer both physical GPUs; free memory, not merely process occupancy, governs admission. A free-memory check cannot reserve VRAM against other users.

## Result review

Read resolved configs, manifests, statuses, raw per-seed metrics, allocation constraints, solver gaps and recovery history. Distinguish trajectory MC from endpoint MC. Preserve paired seed sets and report sample SD. Do not infer global NELBO from predictive NLL/local CE. Do not label LP recovery as an exact integer solution. Do not infer learning quality from unit tests.

## No live-source changes during a numerical run

Numerical source hashes and environment are locked for resume. Scheduler/analysis/docs are deliberately excluded from that hash, but record their changes separately; avoid editing a controller while it is active. A numerical change requires a new study or an explicitly validated migration, not bypassing identity checks. Old artifacts remain intact.

## Conversation handover prompt

> I am continuing FedSPT development. The attached repository and review archive contain the current implementation and evidence. Read README, docs/CURRENT_STATE.md, WORKFLOW.md and QUEUE_GUIDELINES.md, then inspect relevant code/configs. Confirm implemented versus validated features and the next action before modifying source or launching a new research matrix.

At handover include source ZIP/Git identity, current study names, latest controller/run statuses provided by the user, known issues, exact next commands, and the available review archive. Do not require checkpoint tensors for normal review; retain active recovery states on the server; use the documented completed checkpoint lifecycle after verification.
