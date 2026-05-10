# 🧬 Stem Agent: Self-Evolving Runtime

> **Task #1 Submission for JetBrains AI Engineering Intern.**
>
> This is a functional prototype of a "Stem Agent"—a system that starts without domain-specific tools and autonomously evolves specialized "specialist" agents through a design-sandbox-validate loop.

---

## 🌀 The Core Lifecycle

The agent follows a "biological" differentiation loop, moving from a multi-potent baseline to a specialized phenotype:

```mermaid
graph TD
    A[Blank Baseline] --> B{Task Analysis}
    B --> C[Scout Research]
    C --> D[Architectural Synthesis]
    D --> E[Sandboxed Generation]
    E --> F{Validation Gate}
    F -- Pass --> G[Adopt & Execute]
    F -- Fail --> H[Reflect & Retry]
    H --> D
    F -- Safety Risk --> I[Rollback]
```

---

## 🧠 Mental Model

### The "Stem" (Stable Infrastructure)
*   **Orchestration**: A LangGraph finite-state loop in `src/stem_agent/core/agent.py`.
*   **Capabilities**: Orchestrates task analysis, synthesis, sandboxing, and validation.
*   **Persistence**: Manages the `index.json` and local trace storage.

### The "Differentiated" (Generated Specialist)
*   **Genome**: Metadata describing the intended architecture and role.
*   **Phenotype**: Executable Python code (`generated_specialist.py`) generated at runtime.
*   **Contract**: Strict JSON schema validation for outputs and artifact requirements.

---

## 📊 Run Modes & Evidence

### 1. Dataset-backed Specialization (Benchmarks)
Used for measurable before/after evidence. The adoption gate requires strict improvement over the baseline on hidden test cases.

| Task Class | Domain | Baseline | Specialized | Status |
| :--- | :--- | :---: | :---: | :--- |
| `deep_research_brief_builder` | Research Synthesis | 0.05 | **0.37** | ✅ Adopted |
| `security_patch_review_agent` | Security Review | 0.06 | **0.23** | ✅ Adopted |

> 📁 **View Results**: Detailed run summaries are available in the `evidence/` directory.

### 2. Ad-hoc Prompt Specialization
Allows giving the agent any text prompt. The gate validates the generated contract, sandbox success, and structural integrity.

*   **Example**: `household_plant_care_note_structurer` (Successfully self-evolved from a messy prompt).

---

## 🛠️ Setup & Usage

### Installation
```bash
make setup
cp .env.example .env
# Fill in OPENAI_API_KEY
```

### Running Benchmarks
```bash
make run-deep-research
make run-security
```

### Ad-hoc Specialization
```bash
.venv/bin/stem-agent run \
  --name custom-demo \
  --prompt "Build a specialist that converts raw server logs into a structured incident report JSON."
```

---

## 🔍 Inspection & Observability

The system is instrumented for deep observability, allowing you to track traces, costs, and performance metrics.

![Langfuse Dashboard](evidence/langfuse_dashboard.png)

The system maintains a local index of all runs and specialists for auditability:

*   **List Runs**: `stem-agent runs list`
*   **Inspect Latest**: `stem-agent runs inspect latest`
*   **View Last Trace**: `stem-agent trace-last`

### Filesystem Layout
*   `src/stem_agent/`: Core engine and evolution logic.
*   `adopted_specialists/`: Validated specialists (genome + phenotype).
*   `datasets/`: JSONL splits (Visible/Hidden) for benchmarks.
*   `runs/`: Local trace artifacts and candidate logs (Ignored by Git, except for index).

---

## 📝 Design Notes
*   **Safety First**: Generated code is treated as untrusted and executed in a dedicated sandbox.
*   **Evidence-Weighted**: Every decision (Adoption, Rollback) is backed by trace evidence and scoring.
*   **Fail-Safe**: If a candidate fails validation, the system rolls back to the baseline or reflects on the failure for a retry.

For a detailed narrative of the technical journey and bio-inspired philosophy, read the **[WRITEUP_JOURNAL.md](WRITEUP_JOURNAL.md)**.
