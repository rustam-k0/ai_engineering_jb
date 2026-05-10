# Deep Research Brief Builder Evidence

## Run

- Command: `.venv/bin/stem-agent run --task deep_research_brief_builder --name evidence-deep-research --max-retries 3`
- Run id: `20260510T110555839842Z`
- Final status: `self_evolved`
- Model: `gpt-5.4`
- Run summary: `runs/evidence_deep_research/20260510T110555839842Z/run_summary.md`
- Trace: `runs/evidence_deep_research/20260510T110555839842Z/trace.jsonl`
- Adopted specialist: `adopted_specialists/deep_research_brief_builder_0_46ecc0c4`

## Before / After

| Split | Metric | Before | After |
| --- | --- | ---: | ---: |
| Visible | `task_score` | 0.0500 | 0.3584 |
| Visible | `schema_validity` | 0.0000 | 0.8333 |
| Visible | `field_accuracy` | 0.1000 | 0.7167 |
| Hidden | `task_score` | 0.0500 | 0.3688 |
| Hidden | `schema_validity` | 0.0000 | 1.0000 |
| Hidden | `field_accuracy` | 0.1000 | 0.7375 |

## Adoption Gate

- Passed: `true`
- Reason: hidden task_score improved from 0.0500 to 0.3688 and all adoption thresholds passed
- Gate intent: strict hidden improvement, strict schema validity, at least two hidden cases, task-level prototype threshold `min_absolute_score: 0.2`

## Notes

The run exercised analyze, scout/research, synthesis of three candidate organism manifests, subprocess sandboxing, hidden validation, adoption, execution, and local trace/run-summary artifacts. No rollback example was produced naturally in this successful run.
