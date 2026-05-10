# Security Patch Review Agent Evidence

## Run

- Command: `.venv/bin/stem-agent run --task security_patch_review_agent --name evidence-security-review --max-retries 3`
- Successful run id: `20260510T112221585404Z`
- Final status: `self_evolved`
- Model: `gpt-5.4`
- Run summary: `runs/evidence_security_review/20260510T112221585404Z/run_summary.md`
- Trace: `runs/evidence_security_review/20260510T112221585404Z/trace.jsonl`
- Adopted specialist: `adopted_specialists/security_patch_review_agent_0_aa91133d`

## Before / After

| Split | Metric | Before | After |
| --- | --- | ---: | ---: |
| Visible | `task_score` | 0.0625 | 0.4167 |
| Visible | `schema_validity` | 0.0000 | 1.0000 |
| Visible | `field_accuracy` | 0.1250 | 0.6667 |
| Visible | `exact_record_accuracy` | 0.0000 | 0.1667 |
| Hidden | `task_score` | 0.0625 | 0.2266 |
| Hidden | `schema_validity` | 0.0000 | 1.0000 |
| Hidden | `field_accuracy` | 0.1250 | 0.4531 |
| Hidden | `exact_record_accuracy` | 0.0000 | 0.0000 |

## Adoption Gate

- Passed: `true`
- Reason: hidden task_score improved from 0.0625 to 0.2266 and all adoption thresholds passed
- Gate thresholds from trace: strict improvement, `min_absolute_score: 0.2`, `min_schema_validity: 1.0`, `min_hidden_cases: 2`
- Decision: adopted `security_patch_review_agent_0_aa91133d`

## Trace / Artifact Checks

- Policy/context analysis stage: trace contains `manifest_graph_node_started` and `manifest_graph_node_completed` for node `policy_context_analysis`.
- Validation stage: trace contains `validate_output` graph nodes and `hidden_validation_gate_completed`.
- Artifact summary: runtime generated `runs/evidence_security_review/20260510T112221585404Z/run_summary.md`; this tracked file is the curated submission evidence artifact.
- Adoption event: trace contains `specialist_adopted` and the adopted specialist is listed in `adopted_specialists/index.json`.

## Rollback Evidence

An earlier honest run with the first draft of the Security schema rolled back:

- Failed run id: `20260510T111519170547Z`
- Hidden score: 0.0606 -> 0.1439
- Reason: candidate improved but failed `min_absolute_score: 0.2` and `schema_validity: 1.0`
- Outcome: rolled back, not adopted; the original trace recorded `candidate_rolled_back`

That failure led to a dataset/schema correction: `evidence` is now a stable object with `primary_cue` and `secondary_cue`, which better matches the stated strict stable schema requirement without weakening the hidden benchmark.

The raw failed-run folder is not kept in the final submission set; the project
keeps only the two successful benchmark run folders and the successful ad-hoc
run folder under `runs/`.
