# 🧬 JetBrains AI Engineering Intern Submission

This repository contains my submission for the JetBrains AI Engineering Intern tasks. The primary focus is **Task #1: Stem Agent Architecture**—a self-evolving agent system designed to adapt to diverse domains through runtime specialization.

## 📁 Repository Structure

*   **`task1_stem_agent/`**: A fully functional "Stem Agent" prototype. It starts without domain-specific logic and evolves into a specialized specialist through a design-sandbox-validate loop.
*   **`task2_autonomy_report/`**: A detailed analytical report exploring the future of agentic autonomy, multi-agent systems, and the engineering challenges of self-evolving architectures.

---

## 🚀 Task #1: Quick Start

To see the agent in action with the pre-validated specialists:

### 1. Environment Setup
```bash
cd task1_stem_agent
make setup
# or: python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

### 2. Configuration
Copy the template and add your `OPENAI_API_KEY`:
```bash
cp .env.example .env
# Edit .env to add your keys
```

### 3. Verification & Execution
Run the fast offline test suite:
```bash
make test
```

Run a specialized benchmark (requires API key):
```bash
make run-deep-research
# or
make run-security
```

---

## 🧠 Key Documents

For a deep dive into the engineering process and architectural decisions, please review these documents in order:

1.  **[Engineering Journal](task1_stem_agent/WRITEUP_JOURNAL.md)**: The "behind the scenes" narrative of the design path, failures, and bio-inspired architectural choices.
2.  **[Stem Agent README](task1_stem_agent/README.md)**: Technical documentation, mental model, and detailed run instructions.
3.  **[Evidence Directory](task1_stem_agent/evidence/)**: Curated summaries of successful specialization runs for Deep Research, Security Review, and Ad-hoc tasks.

---

## 🛠️ Tech Stack
*   **Engine**: Python 3.11+
*   **Orchestration**: LangGraph (Finite State Machine)
*   **Runtime**: Custom Sandboxed Python Execution
*   **Models**: OpenAI GPT series (Optimized for GPT-4o / gpt-4-turbo)
*   **Search**: Tavily (Optional)
