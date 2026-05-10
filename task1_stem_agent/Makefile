.PHONY: setup test lint typecheck run-deep-research run-security bench-real specialists-list smoke-openai smoke-langfuse trace-last clean

PYTHON ?= python3.11
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python
STEM := $(VENV)/bin/stem-agent

ifneq (,$(wildcard .env))
include .env
export
endif

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install -e ".[dev]"

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests

typecheck:
	$(PY) -m compileall -q src tests

run-deep-research:
	$(STEM) run --task deep_research_brief_builder --name deep-research-demo --max-retries 3

run-security:
	$(STEM) run --task security_patch_review_agent --name security-review-demo --max-retries 3

bench-real:
	$(STEM) bench --task deep_research_brief_builder --runs $(or $(RUNS),5) --max-retries 3

specialists-list:
	$(STEM) specialists list

trace-last:
	$(STEM) trace-last --json

smoke-openai:
	$(STEM) smoke-openai

smoke-langfuse:
	$(STEM) smoke-langfuse

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache runs src/*.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f \( -name '*.pyc' -o -name '.DS_Store' \) -delete
