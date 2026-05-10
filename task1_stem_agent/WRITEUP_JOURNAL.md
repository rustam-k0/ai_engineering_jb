# Task #1 Work Journal

## What I Thought The Task Was Asking

The stem-cell metaphor is the main requirement. A stem cell does not begin as a
neuron or a blood cell. It reads signals, differentiates, and has safeguards
when differentiation goes wrong.

For agents, that ruled out the easiest answer: a set of hand-built domain
agents behind a router. That would be an agent factory. The project
interpretation made this explicit: self-evolution was expected, not a factory,
and the system should be universal enough to approach different domains.

My interpretation became:

- keep the base runtime small and domain-neutral;
- let each run infer what kind of specialist is needed;
- generate the specialist during the run;
- treat generated code as untrusted;
- adopt it only after sandboxing and validation;
- preserve enough trace evidence to explain both success and failure.

## Background That Shaped The Design

Before CS I studied linguistics, and that changed how I read the assignment.
Formal grammar works until it meets the next edge case. Agents have a similar
failure mode: a hand-built prompt and tool harness works until the task changes
slightly.

That is why I avoided deterministic branches like "if the prompt mentions
security, load the security agent." The base runtime should not contain that
kind of domain recipe. It should read the current task signal and build the
needed capability from it.

I also think the biological metaphor is doing real work here, not just making
the task sound poetic. Hassabis' work often treats neuroscience as a source of
useful abstractions for AI: memory, planning, replay, imagination, and world
models. Hinton's career is full of productive biological analogies that are not
literal copies of brains: distributed representations, Boltzmann machines,
capsules, and the idea that intelligence can emerge from many simple adaptive
parts. Sutton's Bitter Lesson pulls in the opposite direction, but it still
fits the metaphor: do not hand-design every mature behavior; build a general
learning/search process that can discover the useful specialization.

I did not want to imitate biology too literally. Cells do not run pytest, and organisms do not write JSON manifests. But biology
is valuable as an analogy for open-ended adaptation: genotype versus phenotype,
differentiation, environmental signals, selection pressure, mutation, failed
development, and rollback-like safeguards. The implementation translates those
ideas into engineering objects: a stable runtime, generated capabilities,
phenotype manifests, hidden validation, adoption, reuse, and rollback.

## Architecture Decision

I used LangGraph only as explicit finite-state-machine plumbing. I did not use
high-level LangChain agent wrappers because the important part of this project
is the state boundary: a plausible generated tool must not become a real
capability just because it looks good.

The runtime loop is:

```text
baseline -> analyze -> research -> synthesize -> sandbox
-> hidden/ad-hoc gate -> adopt or rollback -> execute
```

The main modules are:

- `core/agent.py`: the state machine;
- `evolution/synthesize.py`: task analysis and candidate generation;
- `evolution/scout.py`: optional Tavily research context;
- `evolution/sandbox.py`: subprocess execution boundary for generated code;
- `evolution/validate.py`: hidden benchmark gate and ad-hoc contract gate;
- `evolution/adopt.py`: persisted specialist adoption and reuse;
- `evolution/rollback.py`: failed candidate preservation.

The generated specialist must expose `run(case) -> dict`. The task class and
dataset define what that output must contain.

## What I Cut

The first versions had too much scaffolding: deterministic hints, demo-specific
task names, and some extra memory ideas. I removed them because they made the
project look more like a factory.

The minimum useful loop is simpler:

1. generate a candidate capability;
2. run it outside the main process;
3. compare it with a baseline;
4. adopt it only if it improves safely;
5. keep the failure evidence when it does not.

I also dropped vector memory. It would make sense later, but for this task it
would hide the more important question: can the agent become task-specific
without preloading a domain agent?

## The Two Modes

The project now has two run modes.

### Dataset-backed mode

This is the quantitative mode. A task has visible cases, visible gold answers,
hidden cases, and hidden gold answers. The hidden split is used for adoption.

This mode answers: did the evolved specialist improve over the blank baseline?

Current measured tasks:

- `deep_research_brief_builder`: turns messy research requests and source notes
  into a structured executive brief.
- `security_patch_review_agent`: reviews PR snippets against policy clauses and
  distinguishes real vulnerabilities from false positives or mitigated cases.

These are deliberately different domains. Deep Research tests evidence
synthesis. Security tests calibrated policy reasoning.

### Ad-hoc prompt mode

This is the qualitative mode. The user can pass a new prompt directly through
the terminal. The agent still analyzes, synthesizes, sandboxes, validates, and
adopts or rolls back.

But without gold answers, I cannot honestly claim a before/after task score.
The gate checks the contract instead: required paths, structured output,
declared artifacts, validation checks, and sandbox success.

This mode shows adaptation to a new request. Dataset-backed mode measures it.

The successful ad-hoc evidence run used a household plant-care notes prompt. It
had no gold answers, so it should not be read as a benchmark. It is still useful
because the task was not one of the prepared domains. The run analyzed the
prompt, scouted context, generated three candidate architectures, sandboxed
them, passed the ad-hoc contract gate, and adopted a
`household_plant_care_note_structurer` specialist.

## Why Hidden Validation Matters

The dangerous object is the adopted specialist registry. Once a tool is adopted,
future runs can reuse it as a capability. That means adoption has to be harder
than "the code compiled."

The hidden gate asks three questions:

- did the candidate improve over the blank baseline?
- did it produce schema-valid output?
- did it pass on held-out cases it did not see during synthesis?

If the answer is no, the registry is unchanged. The candidate folder remains as
evidence, but the system does not gain that capability.

This is the main safeguard that makes the result closer to self-evolution than
to a script generator.

## Evidence Runs

### Deep Research

Command:

```bash
.venv/bin/stem-agent run \
  --task deep_research_brief_builder \
  --name evidence-deep-research \
  --max-retries 3
```

Result:

| Metric | Before | After |
| --- | ---: | ---: |
| Hidden task score | 0.0500 | 0.3688 |
| Hidden schema validity | 0.0000 | 1.0000 |
| Hidden field accuracy | 0.1000 | 0.7375 |

The candidate became `deep_research_brief_builder_0_46ecc0c4` and was adopted.
The full curated summary is in
`evidence/deep_research_brief_builder_run_summary.md`.

### Security Review

Command:

```bash
.venv/bin/stem-agent run \
  --task security_patch_review_agent \
  --name evidence-security-review \
  --max-retries 3
```

Result:

| Metric | Before | After |
| --- | ---: | ---: |
| Hidden task score | 0.0625 | 0.2266 |
| Hidden schema validity | 0.0000 | 1.0000 |
| Hidden field accuracy | 0.1250 | 0.4531 |

The candidate became `security_patch_review_agent_0_aa91133d` and was adopted.
The exact-record score stayed at 0.0000, which is an important limitation: the
specialist learned a useful partial policy review behavior, not production AppSec
judgment.

The full curated summary is in
`evidence/security_patch_review_agent_run_summary.md`.

### Ad-Hoc Household Plant-Care Notes

Command:

```bash
.venv/bin/stem-agent run \
  --name evidence-ad-hoc-plant-care \
  --prompt "Create a reusable specialist for household plant-care notes. It reads a messy note and returns plant_actions, plant_risks, missing_information, evidence_cues, and care_priority. Notes: The monstera has yellow lower leaves after being watered three times this week. The basil on the kitchen sill is wilting by noon even though the soil is damp. The snake plant has not been watered for five weeks but looks firm. The west window gets harsh afternoon sun. I do not know when the monstera was last repotted. Mia can move plants tonight, and Leo can check drainage holes tomorrow." \
  --max-retries 3
```

Result:

| Metric | Value |
| --- | --- |
| Final status | `self_evolved` |
| Adopted specialist | `household_plant_care_note_structurer_0_3cc7656c` |
| Quantitative score | not applicable; no gold answers |

The full curated summary is in
`evidence/ad_hoc_success_run_summary.md`.

I do not treat this as proof of broad plant-care quality. It is a successful
prompt-conditioned adaptation run: useful for showing the runtime can create
and adopt a new tool from a prompt, but not a benchmark.

## A Useful Failure

The earlier security run `20260510T111519170547Z` rolled back. It improved the
hidden score from 0.0606 to 0.1439, but failed the adoption gate because the
score stayed below 0.2000 and schema validity was only 0.1250.

That failure was useful. It exposed a bad output contract: the `evidence` field
was too unstable. I changed it into a stable object with `primary_cue` and
`secondary_cue`. The next evidence run passed schema validity and adoption.

This is the kind of failure the task asks to show. The system did not silently
accept a plausible specialist. It rejected it, kept the trace, and forced the
task contract to become clearer.

## Reuse

An adopted specialist is not just a run artifact. It is persisted under
`adopted_specialists/` and listed in `adopted_specialists/index.json`.

On a future compatible run, the stem agent scans the index, loads the specialist,
and revalidates it against the current task contract before using it. If it
passes, the run status becomes `reused_specialist`. If it fails, the runtime can
fall back to fresh synthesis.

This is the "cell" idea in practical form: the runtime can differentiate, keep
the validated phenotype, and express it again later under a safety check.

## Observability

I added local JSONL tracing and optional Langfuse because a self-changing agent
without traces is impossible to debug.

Each run writes:

- `run_summary.md`: human-readable status, metrics, candidate table, and FSM
  timeline;
- `trace.jsonl`: detailed events for state transitions, tool calls, validation,
  adoption, rollback, and final status;
- `candidate_*` folders: generated code, manifests, sandbox output, and failure
  files;
- adopted specialist files when a candidate passes the gate.

The trace is intentionally more detailed than the terminal output. The terminal
is for a quick demo. The files are for review.

## Current Limits

The implementation is viable, not reliable.

- The datasets are compact custom benchmarks.
- Generated specialists are Python tools; richer multi-agent structure is mostly
  represented in manifests and execution metadata.
- Ad-hoc prompts are contract-checked rather than semantically scored.
- Model output can still be shallow or overfit to the prompt.
- A real production version would need larger hidden splits, adversarial cases,
  stronger cost controls, and better failure-memory distillation.

I think these limits are acceptable for the assignment because the claim is
narrow: the system demonstrates a measured evolution boundary, not universal
task mastery.

## Conclusion

The project does not prove that LLM agents can autonomously solve every task.
It proves a smaller engineering point: a minimal agent can generate a
task-specific specialist, test it outside the main process, reject bad
candidates, adopt validated ones, and reuse them later under revalidation.
