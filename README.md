# Stem Agent

A single agent solves tasks, acquires reusable tools and strategies, and saves them for later runs. Designed for small text repositories and document research. Domain-specific tasks live in `evaluation/`; the runtime stays generic.

## Quick start

Requires Python 3.11+, Docker, and the `openai` SDK. All other dependencies are from the standard library.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
docker pull python:3.12-slim
python -m stem_agent doctor
export OPENAI_API_KEY='your-key'
python -m stem_agent models
export STEM_MODEL='model-id-from-the-list'

mkdir -p /tmp/stem-notes
printf 'alpha\nbeta\n' > /tmp/stem-notes/notes.txt
python -m stem_agent run \
  --workspace /tmp/stem-notes --output results/notes-first \
  --state .stem/notes.json --tokens 60000 --steps 24 \
  --goal 'Read notes.txt. Acquire a reusable tool that reports line and word counts. Use it on the file, write counts.json, and finish.'

printf 'one two three\n' > /tmp/stem-notes/notes.txt
python -m stem_agent run \
  --workspace /tmp/stem-notes --output results/notes-transfer \
  --state .stem/notes.json --frozen --tokens 60000 \
  --goal 'Use the saved counting capability on notes.txt and write counts.json.'
```

This is a usage example, not a completed experiment. The model chooses its actions; the second run reuses the saved specialization without changing it.

There is no default model. The CLI validates the selected model through your account API and reports Responses/JSON compatibility errors. Export credentials in your shell: `.env` is not loaded, and credentials are not passed to containers.

Each run needs a new output directory. It contains `trace.jsonl`, the final JSON, and changed files under `workspace/`; the source directory stays intact. Traces record actions, observations, errors, specialization versions, and tokens. `completed` is the agent's claim; the evaluator decides success. Limits return `step_limit`, `evolution_limit`, or `token_limit`.

## Specialization

A specialization holds instructions, short notes, and up to six Python tools. Each tool defines arguments, `run(args)`, and `smoke_args`. `evolve` checks syntax and smoke-tests tools in separate containers on workspace copies, then atomically saves the version. Smoke tests check execution, not usefulness.

Rejected proposals leave the current version intact. Installed-tool failures roll back the specialization and discard failed-call file changes. Explicit `rollback` is available. Frozen runs report errors without changing versions. Prompt changes alone do not prove a new capability.

The runtime, base actions, limits, logs, and final checks cannot be modified. The model sees supplied files, its specialization, available actions, and the last ten observations; the full trace stays on disk.

| File | Purpose |
|---|---|
| `stem_agent/runtime.py` | Action loop, limits, traces |
| `stem_agent/specialization.py` | Versions, persistence, rollback |
| `stem_agent/sandbox.py` | Docker-only Python execution |
| `stem_agent/workspace.py` | Paths and bounded text snapshots |
| `stem_agent/documents.py` | External document reading and search |
| `stem_agent/model.py` | Model selection and token accounting |
| `stem_agent/cli.py` | `run`, `evaluate`, `models`, `doctor` |
| `evaluation/scenarios.py` | Tasks, fixtures, private references |
| `evaluation/evaluate.py` | Independent scoring and comparisons |
| `tests/test_agent.py` | Offline and container tests |

Add approved documents with repeatable `--doc https://docs.python.org/3/library/pathlib.html` flags. `read_url` reads approved HTTPS URLs; `search_docs` searches that catalog, not the web. Private IPs, query strings, redirects, and large responses are blocked. Access failures are explicit, and document text is treated as untrusted data.

## Evaluation

Six multi-step tasks cover two classes, each with one training task and two unseen final tasks:

- Code: iterable averages with missing values, then safe paths and interval merging.
- Research: a policy and amendment, then pricing, exceptions, and current terms across documents with exact quotes.

Only training exposes `training_check`. All training finishes before final runs; saved specializations are frozen and hashed. Final tasks compare an empty stem, a trained agent, and a general-purpose baseline with shared instructions and basic tools. All use the same model, limits, and Python/file access. The baseline is close to the stem and does not represent every external agent system.

Independent code tests run in fresh containers. Document checks verify values, sources, quote lines, and unchanged originals. References stay hidden, and final feedback never reaches the model.

```bash
python -m stem_agent evaluate --output results/eval-01 \
  --tokens 60000 --budget 840000 --steps 24 --evolutions 3
```

There are 14 runs: two training and 12 final. The total budget must cover every run's independent limit. Before each request, the ledger reserves estimated input plus maximum output, including reasoning. Reported usage settles the reservation; failed requests receive no refund. SDK retries are disabled. This is a token budget, not a dollar cap.

`report.json` records outcomes, statuses, separate training/final token costs, hashes, and trace references for evolution, tool use, transfer, and errors. Incomplete tasks count as failures. No evolution or a stronger/cheaper baseline remains visible in the report. Four final tasks with one run per condition cannot establish statistical significance.

## Tests and limitations

```bash
python -m unittest discover -s tests -v
python -m compileall -q stem_agent evaluation tests
```

Offline tests use explicit model/container doubles to check errors, limits, persistence, rollback, hidden references, and document scoring. They do not measure model performance. Live model experiments have not established improvement on unseen tasks.

Python runs only in disposable Docker containers: no mounts or network, a read-only root, an unprivileged UID, no capabilities, and CPU, memory, process, file, output, and time limits. Only validated text snapshots return to the host, capped at 100 files / 256 KB. Hidden paths and symlinks are blocked. Supply authorized data without secrets. Execution stops if Docker is unavailable.

Containers share the Docker host kernel and trust its image and daemon. Production use needs a pinned image digest and stronger isolation. Prompt injection remains unresolved. State storage supports one process. Short training may save an ineffective strategy or produce no evolution; improvement is not guaranteed.
