from __future__ import annotations

import json
import re
import hashlib
from pathlib import Path
from typing import Any

from stem_agent.core.manifest import AgentGenome, SpecialistManifest, ToolManifest
from stem_agent.core.phenotype import SpecialistPhenotype
from stem_agent.core.state import SandboxResult, TaskSpec, ToolCandidate
from stem_agent.evaluation.benchmark import describe_gold_contract, infer_required_output_keys
from stem_agent.llm import LLMClient


ANALYZE_SYSTEM = """You are the Analyze state of a LangGraph finite state machine.
Reject GOFAI-style decision trees. Read the prompt and environment, then infer
the missing runtime capability that a blank stem agent must synthesize.
Return only a JSON object. Always respond in English, regardless of the input language."""


SYNTHESIZE_SYSTEM = """You are the Design/Acquire/Build state of a minimal stem organism.
You must not choose from a fixed enum of domain architectures or roles. Design
several candidate organisms from task/environment evidence, then acquire a
capability graph. The only runtime invariants are traceability, sandboxing,
permission profiles, validation gates, and rollback.
The generated Python must define a `run(case: dict) -> dict` function. The `case` dict contains the task input, and may also contain `_scout_context` (web search results) and `_scratchpad` (intermediate state from prior nodes). Use these instead of outer-scope variables.
`test_code` must be a standalone snippet that calls `run()`. NEVER use the variable name `candidate` in your code or tests; it is a reserved word for the runtime and will cause NameErrors.
CRITICAL: Use Python literals ONLY (True, False, None). Do NOT use JSON-style literals (true, false, null) in your Python code.
Ensure your code is preflight-compilable (python -m py_compile) by avoiding syntax errors.
Give specialists descriptive, human-readable names reflecting their specialized role.
Return only a JSON object."""


REFLECT_SYSTEM = """You are the Reflect state of a LangGraph finite state machine.
Read one failed sandbox attempt and compress it into repair guidance for the
next synthesis attempt. Identify the underlying algorithmic or contract
constraint, not the last line to patch. Do not copy traceback frames, file paths,
generated code, or assertion text verbatim. Return only a JSON object.
IMPORTANT: You MUST respond in English for "lesson_learned" and "constraint" keys, even if the task description or previous errors are in another language."""


def analyze_prompt(
    *,
    spec: TaskSpec,
    raw_prompt: str,
    cases: list[dict[str, Any]],
    llm: LLMClient,
    trace: Any,
) -> dict[str, Any]:
    user = f"""
Raw user prompt:
{raw_prompt}

Task environment:
{spec.as_prompt()}

Visible input cases, if any:
{json.dumps(cases[:4], ensure_ascii=False, indent=2)}

Evaluator contract:
{_evaluator_contract(spec)}

Produce this JSON shape:
{{
        "task_profile": "domain-neutral summary of the benchmark structure and objective",
        "specialist_name": "suggested_snake_case_role_name",
        "problem_class": "short domain-neutral label",
    "missing_capabilities": ["capability the blank runtime lacks"],
    "search_queries": [
      "live web search query for typical solution patterns",
      "live web search query for common libraries/tools",
      "live web search query for evaluation methods and failure modes"
    ],
        "required_output_keys": ["minimum keys the synthesized tool should return"],
    "success_contract": "how the sandbox can tell the organism is usable",
  "mock_cases": [{{"id": "mock", "input": "small synthetic case or relevant fields"}}]
}}

Use the visible cases only as environment signals, not as a hardcoded answer key.
"""
    result = llm.complete_json(system=ANALYZE_SYSTEM, user=user, trace=trace, name="analyze_prompt")
    analysis = result.parsed_json or {}
    analysis.setdefault("search_queries", [f"Python best practices for {spec.objective}"])
    analysis.setdefault("required_output_keys", ["id"])
    analysis.setdefault("mock_cases", cases[:2])
    analysis["required_output_keys"] = _required_output_keys(spec, analysis["required_output_keys"])
    trace.event("task_profile_created", task_profile=analysis.get("task_profile") or analysis.get("problem_class"))
    trace.event("analysis_completed", analysis=analysis)
    return analysis


def synthesize_candidate_tool(
    *,
    spec: TaskSpec,
    raw_prompt: str,
    analysis: dict[str, Any],
    scout_context: str,
    run_dir: Path,
    attempt: int,
    llm: LLMClient,
    trace: Any,
    failure_constraints: list[str] | None = None,
) -> ToolCandidate:
    constraints = failure_constraints or []
    constraint_text = (
        "\n".join(f"- {constraint}" for constraint in constraints)
        if constraints
        else "None. This is the first synthesis attempt."
    )
    user = f"""
Original user prompt:
{raw_prompt}

Task environment:
{spec.as_prompt()}

Analyze state output:
{json.dumps(analysis, ensure_ascii=False, indent=2)}

Evaluator contract:
{_evaluator_contract(spec)}

Visible gold schema examples (DO NOT hardcode these answers or use hidden ones):
{json.dumps(_visible_gold_examples(spec), ensure_ascii=False, indent=2)}

Scout state web context:
{scout_context}

Reflection constraints from prior sandbox failures:
{constraint_text}

Synthesis priorities:
- do not optimize only for schema validity; the hidden gate also requires semantic field accuracy and task_score
- build field-specific logic for every required output key instead of returning generic defaults
- use visible gold examples to infer canonical phrasing, allowed labels, and taxonomy boundaries
- generate tests with negative or mitigated cases as well as positive happy-path cases
- for deep research brief tasks, separate trusted source evidence from weaker claims, normalize the research question, synthesize findings from evidence cues, preserve open questions, and recommend measurable next steps
- when cases include structured evidence signals, use them as noisy research notes to synthesize the brief rather than as an answer key to blindly echo
- for security patch review tasks, build an explicit policy/context analysis stage before classification: read policy_clauses, scanner_hints, context_hints, mitigation_notes, and diff_snippet together
- for security patch review tasks, output only the stable contract labels and evidence cue ids requested by the gold schema; do not copy long free-text explanations into fields that expect controlled labels
- for security patch review tasks, the evidence field is an object with primary_cue and secondary_cue strings, not a variable-length list
- for security patch review tasks, cues like "no sanitizer", "no owner check", "no allowlist", and "no parameter binding" are missing-control evidence, not mitigation evidence
- for security patch review tasks, include tests for true vulnerabilities, false positives, mitigated scary-looking snippets, ambiguous medium dependency risk, and harmless-looking policy violations
- for security patch review tasks, represent the phenotype execution_graph with policy_context_analysis and validate_output/contract_validator nodes so the trace shows both reasoning and validation stages
- for artifact-producing ad-hoc tasks, the sandboxed Python must NOT claim the task is blocked merely because direct file I/O is forbidden; instead return a complete JSON artifact plan for the runtime materializer
- artifact plans should include stable non-empty relative paths, source_document or plan.source_document_preview, and structured content items such as landmarks, entries, attractions, pages, slides, rows, or assets
- when the user asks for an exact count, include that many structured items and matching asset paths; for a 10-item illustrated guide, return 10 entries and 10 image paths
- use validation/verification checks to describe what the runtime should verify after materialization, but do not set requested checks to false just because the sandbox itself did not write files

Design multiple possible specialist organisms. Each organism must include a
manifest with architecture, acquired capabilities, permission profile, memory,
execution graph, evaluator, and rollback. Architecture is open-ended free-form
manifest data, not an enum. The generated Python may expose run(case: dict) ->
dict for sandbox compatibility, but it is only one acquired capability inside
the organism. If the task needs LLM calls, web search, memory, validators, or
external tools, represent them as capability packages and graph nodes instead
of hiding them inside the Python function.

Required JSON shape:
{{
  "specialist_name": "snake_case_name",
  "description": "one sentence",
  "architecture_candidates": [
    {{"name": "free-form topology name", "topology": "graph/team/wrapper/executor/etc", "research_basis": "what scout result influenced it", "tradeoffs": "why it may or may not fit"}}
  ],
  "phenotype": {{
    "organism_name": "what the agent became",
    "architecture": {{"name": "free-form name", "topology": "arbitrary topology description"}},
    "execution_graph": {{"nodes": [{{"id": "prepare", "action": "prepare_case"}}, {{"id": "invoke", "action": "tool_call", "capability": "run"}}, {{"id": "validate", "action": "validate_contract", "capability": "contract_validator"}}, {{"id": "return", "action": "return"}}], "edges": [["prepare", "invoke"], ["invoke", "validate"], ["validate", "return"]]}},
    "capabilities": [{{"name": "run", "kind": "python", "source": "synthesized", "purpose": "generated capability", "install": {{"method": "none"}}, "use": {{"entrypoint": "run"}}, "permissions": ["code_execution"], "inputs": {{"type": "object"}}, "outputs": {{"type": "object"}}, "validation": {{"method": "unit_tests_and_hidden_gate"}}, "rollback": {{"remove_artifacts": true}}}}],
    "dependencies": [],
    "memory_policy": {{"scope": "stateless|scratchpad|episodic|retrieval-backed|other", "rationale": "what state is retained or forbidden"}},
    "execution_policy": {{"permission_profile": ["no_io", "code_execution"], "sandbox": {{"subprocess": true, "network": false, "file_write": false}}}},
    "evaluation_policy": {{"kind": "exact_json|generic_json|fuzzy_semantic|rubric_llm_judge|artifact_validation|unit_tests|browser_verification|security_checklist|image_prompt_artifact|synthetic_eval", "required_output_keys": ["keys"], "rubric": ["task-specific measurable criterion"]}},
    "adoption_gate": {{"require_strict_improvement": true, "min_absolute_score": 0.55, "min_schema_validity": 1.0, "min_hidden_cases": 2}},
    "rollback_plan": {{"revert_manifest": true, "revert_capabilities": true, "revert_memory": true, "revert_index": true}},
    "reflection_policy": {{"may_change": ["architecture", "capabilities", "dependencies", "evaluator", "memory", "permission_profile", "entire_design"]}},
    "research_influence": ["specific pattern/tool/eval/failure mode from scout context that changed this design"],
    "genome_diff": {{"before": {{"architecture": "minimal_stem", "capabilities": []}}, "mutations": [{{"op": "add_capability", "target": "run", "why": "closes the task gap"}}], "after": {{"architecture": "selected architecture name", "capabilities": ["run"]}}}},
    "rationale": "why this phenotype fits the task profile"
  }},
  "capability_packages": [
    {{"name": "run", "kind": "python", "source": "synthesized", "entrypoint": "generated_specialist.py:run", "reason": "minimum executable capability for sandbox trials"}},
    {{"name": "contract_validator", "kind": "validator", "source": "runtime", "reason": "checks required keys and evaluation policy"}}
  ],
  "genome_diff": {{"before": {{"architecture": "minimal_stem", "capabilities": []}}, "mutations": [{{"op": "add_capability", "target": "run", "why": "closes the task gap"}}], "after": {{"architecture": "selected architecture name", "capabilities": ["run"]}}}},
  "selected_genome": {{
    "architecture": "same selected free-form architecture name",
    "capabilities": ["capability this specialist has"],
    "tool_plan": ["runtime tool or library plan"],
    "memory_policy": "what state is retained or forbidden",
    "execution_policy": "how run(case) executes safely",
    "verification_policy": "how outputs are checked before adoption",
    "stop_rule": "when evolution stops",
    "rationale": "why this phenotype fits the task profile and scout context"
  }},
  "required_output_keys": ["keys that must exist in the output dict"],
  "output_contract": "short natural language contract",
  "python_code": "complete Python source defining run(case: dict) -> dict as one acquired capability",
  "test_code": "Python assertions; assumes run is already bound; no imports from generated_tool"
}}

Code constraints:
- define exactly one public entrypoint: run(case: dict) -> dict
- use standard-library Python first; third-party imports are allowed only if the scout context justifies them
- no network calls, file writes, subprocesses, or persistent stores inside the generated capability unless an explicit permission_profile and validation gate justify it; default to no_io/code_execution
- preserve case["id"] when an id is present
- return JSON-serializable dictionaries
- artifact-producing code should return declarative artifact manifests, not perform file I/O; the runtime can materialize keys like source_document_path, pdf_path, image_paths, source_document, landmarks, plan.entries, and plan.source_document_preview after sandbox validation
- infer output structure from the evaluator contract and visible cases
- use the visible gold schema examples to learn shape and edge semantics; do not hardcode ids or fixture answers
- keep the implementation decomposed into small helper functions that py_compile can parse cleanly (preflight py_compile is enforced)
- tests must use mock data and must fail loudly with an AssertionError that prints the failing input and actual output in its message
- tests should exercise visible policy edges and schema shape instead of only happy-path placeholder output
- tests must include at least one negative, mitigated, or false-positive case when the task has policy, security, or classification labels
- do not include markdown fences
- strictly avoid JSON-style lowercase boolean/null literals (`true`, `false`, `null`) in `python_code` or `test_code`; use Python-native `True`, `False`, and `None` instead.
Capability graph constraints:
- use capability kind "python" for the generated run function
- use capability kind "llm" only for a prompt/module the runtime can call later
- use capability kind "web_search" only when the task evidence needs live retrieval
- use capability kind "validator" for checks over intermediate or final outputs
- do not smuggle network, file, or API access into python_code; declare it as a capability and permission instead
"""
    result = llm.complete_json(system=SYNTHESIZE_SYSTEM, user=user, trace=trace, name="synthesize_specialist")
    payload = result.parsed_json or {}
    genome = AgentGenome.from_payload(payload.get("selected_genome") or payload.get("genome"))
    architecture_candidates = _architecture_candidates(payload, genome)
    raw_required_keys = [
        str(item)
        for item in payload.get(
            "required_output_keys",
            analysis.get("required_output_keys", ["id"]),
        )
    ]
    phenotype = SpecialistPhenotype.from_payload(
        payload.get("phenotype") or payload.get("selected_phenotype") or payload.get("selected_genome"),
        spec=spec,
        required_output_keys=raw_required_keys,
        architecture_candidates=architecture_candidates,
    )
    capability_packages = _capability_packages(payload, phenotype)
    genome_diff = _genome_diff(payload, phenotype, spec)
    phenotype.genome_diff = genome_diff
    trace.event("architecture_candidates_generated", attempt=attempt, candidates=architecture_candidates)
    trace.event("selected_genome_created", attempt=attempt, genome=genome.__dict__)
    trace.event(
        "phenotype_proposed",
        attempt=attempt,
        organism_name=phenotype.organism_name,
        architecture=phenotype.architecture,
        execution_graph=phenotype.execution_graph,
        policies={
            "memory": phenotype.memory_policy.model_dump(mode="json"),
            "execution": phenotype.execution_policy.model_dump(mode="json"),
            "evaluation": phenotype.evaluation_policy.model_dump(mode="json"),
            "adoption_gate": phenotype.adoption_gate.model_dump(mode="json"),
        },
    )
    candidate = ToolCandidate(
        name=_safe_tool_name(str(payload.get("specialist_name") or payload.get("tool_name") or "runtime_specialist")),
        description=str(payload.get("description") or "Runtime synthesized tool"),
        code=str(payload["python_code"]),
        test_code=str(payload["test_code"]),
        required_output_keys=phenotype.evaluation_policy.required_output_keys,
        output_contract=str(payload.get("output_contract") or analysis.get("success_contract", "")),
        attempt=attempt,
        genome=genome,
        architecture_candidates=architecture_candidates,
        specialization_id=_specialization_id(spec, attempt, payload, genome),
        phenotype=phenotype,
        capability_packages=capability_packages,
        genome_diff=genome_diff,
    )
    candidate_dir = save_candidate(spec, run_dir, candidate)
    trace.event(
        "candidate_specialist_synthesized",
        candidate_dir=str(candidate_dir),
        specialist_name=candidate.name,
        specialization_id=candidate.specialization_id,
        attempt=attempt,
        required_output_keys=candidate.required_output_keys,
        capability_packages=capability_packages,
        genome_diff=genome_diff,
        phenotype=phenotype.manifest_payload(),
    )
    trace.event(
        "candidate_mutation",
        attempt=attempt,
        specialization_id=candidate.specialization_id,
        failure_constraints=constraints,
        genome=genome.__dict__,
        phenotype=phenotype.manifest_payload(),
    )
    return candidate


def synthesize_candidate_organisms(
    *,
    spec: TaskSpec,
    raw_prompt: str,
    analysis: dict[str, Any],
    scout_context: str,
    run_dir: Path,
    attempt: int,
    llm: LLMClient,
    trace: Any,
    failure_constraints: list[str] | None = None,
    min_candidates: int = 3,
) -> list[ToolCandidate]:
    """Build a small pool of organism manifests from one synthesis pass.

    The generated executable capability can be shared, but each candidate gets a
    distinct architecture manifest/execution graph so validation can select an
    organism rather than merely a function body.
    """

    primary = synthesize_candidate_tool(
        spec=spec,
        raw_prompt=raw_prompt,
        analysis=analysis,
        scout_context=scout_context,
        run_dir=run_dir,
        attempt=attempt,
        llm=llm,
        trace=trace,
        failure_constraints=failure_constraints,
    )
    organisms = [primary]
    seen = {json.dumps(primary.phenotype.manifest_payload(), sort_keys=True, ensure_ascii=False)}
    candidates = primary.architecture_candidates or []
    for index, candidate_design in enumerate(candidates):
        if len(organisms) >= max(1, min_candidates):
            break
        if not isinstance(candidate_design, dict):
            continue
        phenotype_payload = primary.phenotype.manifest_payload()
        architecture = {
            "name": str(candidate_design.get("name") or f"open_candidate_{index + 1}"),
            "topology": str(candidate_design.get("topology") or candidate_design.get("tradeoffs") or "manifest graph"),
            "research_basis": candidate_design.get("research_basis"),
        }
        phenotype_payload["architecture"] = architecture
        phenotype_payload["execution_graph"] = _candidate_graph_from_design(candidate_design, architecture["name"])
        phenotype_payload["alternatives_considered"] = candidates
        phenotype_payload["rationale"] = str(
            candidate_design.get("tradeoffs")
            or phenotype_payload.get("rationale")
            or "Alternate organism from design-candidate pool."
        )
        try:
            phenotype = SpecialistPhenotype.from_payload(
                phenotype_payload,
                spec=spec,
                required_output_keys=primary.required_output_keys,
                architecture_candidates=candidates,
            )
        except Exception:
            continue
        key = json.dumps(phenotype.manifest_payload(), sort_keys=True, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        variant = ToolCandidate(
            name=_safe_tool_name(f"{primary.name}_{index + 1}"),
            description=f"{primary.description} Alternate organism: {architecture['name']}",
            code=primary.code,
            test_code=primary.test_code,
            required_output_keys=primary.required_output_keys,
            output_contract=primary.output_contract,
            attempt=attempt * 10 + index + 1,
            genome=AgentGenome(
                architecture=architecture["name"],
                capabilities=primary.genome.capabilities if primary.genome else [],
                tool_plan=primary.genome.tool_plan if primary.genome else [],
                memory_policy=primary.genome.memory_policy if primary.genome else "manifest-defined",
                execution_policy=primary.genome.execution_policy if primary.genome else "manifest-defined",
                verification_policy=primary.genome.verification_policy if primary.genome else "manifest-defined",
                stop_rule=primary.genome.stop_rule if primary.genome else "validation gate",
                rationale=str(candidate_design.get("tradeoffs") or "alternate manifest candidate"),
            ),
            architecture_candidates=candidates,
            specialization_id=_specialization_id(
                spec,
                attempt * 10 + index + 1,
                {"specialist_name": f"{primary.name}_{index + 1}", "architecture": architecture},
                primary.genome or AgentGenome.from_payload(None),
            ),
            phenotype=phenotype,
            capability_packages=primary.capability_packages,
            genome_diff=_variant_genome_diff(primary.genome_diff, phenotype),
        )
        save_candidate(spec, run_dir, variant)
        organisms.append(variant)
    trace.event(
        "candidate_organism_pool_created",
        attempt=attempt,
        count=len(organisms),
        organisms=[
            {
                "name": item.name,
                "attempt": item.attempt,
                "architecture": _candidate_architecture_name(item),
                "capabilities": [cap.name for cap in item.phenotype.capabilities] if item.phenotype else [],
                "code_hash": hashlib.sha256(item.code.encode("utf-8")).hexdigest()[:12],
                "shares_code_with_primary": item.code == primary.code and item is not primary,
            }
            for item in organisms
        ],
    )
    return organisms


def summarize_sandbox_failure(
    *,
    spec: TaskSpec,
    raw_prompt: str,
    analysis: dict[str, Any],
    candidate: ToolCandidate,
    sandbox_result: SandboxResult,
    previous_constraints: list[str],
    llm: LLMClient,
    trace: Any,
) -> str:
    user = f"""
Original user prompt:
{raw_prompt}

Task environment:
{spec.as_prompt()}

Analyze state output:
{json.dumps(analysis, ensure_ascii=False, indent=2)}

Evaluator contract:
{_evaluator_contract(spec)}

Candidate metadata:
{json.dumps(
    {
        "tool_name": candidate.name,
        "description": candidate.description,
        "required_output_keys": candidate.required_output_keys,
        "output_contract": candidate.output_contract,
        "attempt": candidate.attempt,
    },
    ensure_ascii=False,
    indent=2,
)}

Prior reflection constraints:
{json.dumps(previous_constraints, ensure_ascii=False, indent=2)}

Sandbox failure traceback (including failing assertion input/output if the test logged it):
{sandbox_result.traceback}

Produce this JSON shape:
{{
  "lesson_learned": "one concise sentence naming the root constraint for the next implementation",
  "constraint": "imperative repair rule beginning with a verb"
}}

Rules:
- infer the general failure mode from the traceback and contract
- prefer algorithmic constraints over local assertion patching
- keep the lesson under 40 words
- do not include traceback frames, file paths, line numbers, or generated code
- do not tell Synthesize to hardcode a visible test case
- ALWAYS PROVIDE THE LESSON AND CONSTRAINT IN ENGLISH.
"""
    result = llm.complete_json(system=REFLECT_SYSTEM, user=user, trace=trace, name="reflect_sandbox_failure")
    payload = result.parsed_json or {}
    lesson = str(payload.get("constraint") or payload.get("lesson_learned") or "").strip()
    lesson = _clean_reflection_constraint(lesson)
    if not lesson:
        lesson = "Rebuild the candidate around the evaluator contract instead of patching the failing assertion."
    trace.event(
        "sandbox_failure_reflected",
        attempt=sandbox_result.attempt,
        lesson=lesson,
    )
    return lesson


def summarize_hidden_validation_failure(
    *,
    spec: TaskSpec,
    raw_prompt: str,
    analysis: dict[str, Any],
    candidate: ToolCandidate,
    validation_gate: dict[str, Any],
    previous_constraints: list[str],
    llm: LLMClient,
    trace: Any,
) -> str:
    user = f"""
Original user prompt:
{raw_prompt}

Task environment:
{spec.as_prompt()}

Analyze state output:
{json.dumps(analysis, ensure_ascii=False, indent=2)}

Evaluator contract:
{_evaluator_contract(spec)}

Visible gold schema examples:
{json.dumps(_visible_gold_examples(spec), ensure_ascii=False, indent=2)}

Candidate metadata:
{json.dumps(
    {
        "tool_name": candidate.name,
        "description": candidate.description,
        "required_output_keys": candidate.required_output_keys,
        "output_contract": candidate.output_contract,
        "attempt": candidate.attempt,
    },
    ensure_ascii=False,
    indent=2,
)}

Hidden validation result, without hidden gold answers:
{json.dumps(_hidden_gate_feedback(validation_gate), ensure_ascii=False, indent=2)}

Prior reflection constraints:
{json.dumps(previous_constraints, ensure_ascii=False, indent=2)}

Produce this JSON shape:
{{
  "lesson_learned": "one concise sentence naming the hidden-generalization gap",
  "constraint": "imperative repair rule beginning with a verb"
}}

Rules:
- infer the missing domain heuristic from rejected hidden outputs and visible contract only
- use candidate_score, baseline_score, schema_validity, weakest fields, aggregate mismatch counts, candidate outputs, and rejection reasons to target the repair
- produce repair constraints that directly address the weakest fields and likely false-positive/false-negative patterns
- prefer robust extraction/classification rules over threshold tweaking
- keep the lesson under 40 words
- do not mention or invent hidden gold labels
- do not tell Synthesize to hardcode a visible or hidden case
- ALWAYS PROVIDE THE LESSON AND CONSTRAINT IN ENGLISH.
"""
    result = llm.complete_json(system=REFLECT_SYSTEM, user=user, trace=trace, name="reflect_hidden_validation_failure")
    payload = result.parsed_json or {}
    lesson = str(payload.get("constraint") or payload.get("lesson_learned") or "").strip()
    lesson = _clean_reflection_constraint(lesson)
    if not lesson:
        lesson = "Broaden the extraction heuristics using visible schema edges instead of returning default-safe placeholder fields."
    trace.event(
        "hidden_validation_failure_reflected",
        attempt=candidate.attempt,
        lesson=lesson,
    )
    return lesson


def save_candidate(spec: TaskSpec, run_dir: Path, candidate: ToolCandidate) -> Path:
    candidate_dir = candidate_dir_for(run_dir, candidate.attempt, candidate.name)
    candidate_dir.mkdir(parents=True, exist_ok=True)
    genome = candidate.genome or AgentGenome.from_payload(None)
    specialization_id = candidate.specialization_id or _specialization_id(
        spec,
        candidate.attempt,
        {
            "name": candidate.name,
            "description": candidate.description,
            "required_output_keys": candidate.required_output_keys,
        },
        genome,
    )
    genome.save(candidate_dir / "genome.json")
    phenotype = candidate.phenotype or SpecialistPhenotype.from_payload(
        {
            "architecture": {"name": genome.architecture, "topology": genome.architecture},
            "organism_name": "runtime_specialist",
            "memory_policy": genome.memory_policy,
            "execution_policy": {"permission_profile": ["no_io", "code_execution"]},
            "verification_policy": genome.verification_policy,
            "stop_rule": genome.stop_rule,
            "rationale": genome.rationale,
        },
        spec=spec,
        required_output_keys=candidate.required_output_keys,
        architecture_candidates=candidate.architecture_candidates or [],
    )
    (candidate_dir / "phenotype.json").write_text(
        json.dumps(phenotype.manifest_payload(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    capability_packages = candidate.capability_packages or [
        {
            "name": "run",
            "kind": "python",
            "source": "synthesized",
            "entrypoint": "generated_specialist.py:run",
            "reason": "backward-compatible executable capability",
        }
    ]
    genome_diff = candidate.genome_diff or _genome_diff({}, phenotype, spec)
    (candidate_dir / "capabilities.json").write_text(
        json.dumps(capability_packages, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (candidate_dir / "genome_diff.json").write_text(
        json.dumps(genome_diff, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (candidate_dir / "generated_specialist.py").write_text(candidate.code, encoding="utf-8")
    (candidate_dir / "generated_tool.py").write_text(candidate.code, encoding="utf-8")
    (candidate_dir / "sandbox_test.py").write_text(candidate.test_code, encoding="utf-8")
    specialist_manifest = SpecialistManifest(
        specialization_id=specialization_id,
        task_slug=spec.slug,
        task_kind=spec.kind,
        name=candidate.name,
        description=candidate.description,
        entrypoint="generated_specialist.py",
        genome_path="genome.json",
        phenotype_path="phenotype.json",
        generated_for=spec.objective,
        validation_status="candidate",
        adopted=False,
        required_output_keys=candidate.required_output_keys,
        output_contract=candidate.output_contract,
        attempt=candidate.attempt,
        architecture_candidates=candidate.architecture_candidates or [],
        role={"name": phenotype.organism_name, "goal": candidate.description},
        architecture=phenotype.architecture,
        execution_graph=phenotype.execution_graph,
        tools=[tool.model_dump(mode="json") for tool in phenotype.capabilities],
        capability_packages=capability_packages,
        genome_diff=genome_diff,
        memory_policy=phenotype.memory_policy.model_dump(mode="json"),
        execution_policy=phenotype.execution_policy.model_dump(mode="json"),
        evaluation_policy=phenotype.evaluation_policy.model_dump(mode="json"),
        adoption_gate=phenotype.adoption_gate.model_dump(mode="json"),
        rollback_plan=phenotype.rollback_plan.model_dump(mode="json"),
    )
    specialist_manifest.save(candidate_dir / "specialist_manifest.json")
    manifest = ToolManifest(
        task_slug=spec.slug,
        tool_name=candidate.name,
        entrypoint="generated_specialist.py",
        generated_for=spec.objective,
        validation_status="candidate",
        adopted=False,
        required_output_keys=candidate.required_output_keys,
        output_contract=candidate.output_contract,
        attempt=candidate.attempt,
    )
    manifest.save(candidate_dir / "manifest.json")
    return candidate_dir


def candidate_dir_for(run_dir: Path, attempt: int, candidate_name: str | None = None) -> Path:
    candidates = sorted(run_dir.glob(f"candidate_{attempt + 1:02d}_*"))
    if candidates:
        return candidates[0]
    legacy = run_dir / f"candidate_attempt_{attempt}"
    if legacy.exists():
        return legacy
    safe_name = _safe_tool_name(candidate_name or "specialist").replace("_", "-")[:42].strip("-")
    return run_dir / f"candidate_{attempt + 1:02d}_id_{attempt}_{safe_name or 'specialist'}"


def _clean_reflection_constraint(value: str) -> str:
    cleaned = " ".join(value.split())
    cleaned = re.sub(r'File "[^"]+"', "a traceback frame", cleaned)
    cleaned = re.sub(r"line \d+", "a traceback line", cleaned, flags=re.IGNORECASE)
    if len(cleaned) > 260:
        cleaned = cleaned[:257].rstrip() + "..."
    return cleaned


def _safe_tool_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", value.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        return "runtime_tool"
    if cleaned[0].isdigit():
        cleaned = f"tool_{cleaned}"
    return cleaned


def _required_output_keys(spec: TaskSpec, fallback: list[Any]) -> list[str]:
    inferred = infer_required_output_keys(spec)
    if inferred != ["id"]:
        return inferred
    keys = [str(item) for item in fallback if item]
    return keys or ["id"]


def _evaluator_contract(spec: TaskSpec) -> str:
    return describe_gold_contract(spec)


def _visible_gold_examples(spec: TaskSpec, limit: int = 2) -> list[dict[str, Any]]:
    path = spec.dataset_dir / "gold.jsonl"
    if not path.exists():
        return []
    examples: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                examples.append(item)
            if len(examples) >= limit:
                break
    return examples


def _hidden_gate_feedback(validation_gate: dict[str, Any]) -> dict[str, Any]:
    candidate_metrics = validation_gate.get("candidate_metrics") or {}
    return {
        "reason": validation_gate.get("reason"),
        "rejection_reasons": validation_gate.get("rejection_reasons"),
        "baseline_score": validation_gate.get("baseline_score"),
        "candidate_score": validation_gate.get("candidate_score"),
        "schema_validity": candidate_metrics.get("schema_validity"),
        "weakest_fields": validation_gate.get("weakest_fields") or candidate_metrics.get("weakest_fields"),
        "aggregate_mismatch_counts": validation_gate.get("field_mismatch_counts")
        or candidate_metrics.get("field_mismatch_counts"),
        "baseline_metrics": validation_gate.get("baseline_metrics"),
        "candidate_metrics": candidate_metrics,
        "candidate_outputs": validation_gate.get("candidate_outputs"),
    }


def _architecture_candidates(payload: dict[str, Any], genome: AgentGenome) -> list[dict[str, Any]]:
    raw_candidates = payload.get("architecture_candidates")
    if isinstance(raw_candidates, list) and raw_candidates:
        candidates = [item for item in raw_candidates if isinstance(item, dict)]
        if candidates:
            return candidates
    return [
        {
            "name": genome.architecture,
            "topology": genome.architecture,
            "tradeoffs": "selected by the synthesis model; no alternate candidates were returned",
        }
    ]


def _candidate_graph_from_design(candidate_design: dict[str, Any], fallback_name: str) -> dict[str, Any]:
    graph = candidate_design.get("execution_graph")
    if isinstance(graph, dict) and graph.get("nodes"):
        return graph
    name = str(candidate_design.get("name") or fallback_name).lower()
    if "critic" in name or "refine" in name:
        return {
            "nodes": [
                {"id": "draft", "action": "tool_call"},
                {"id": "critique_contract", "action": "validate_contract"},
                {"id": "return", "action": "return"},
            ],
            "edges": [["draft", "critique_contract"], ["critique_contract", "return"]],
        }
    if "retrieval" in name or "research" in name:
        return {
            "nodes": [
                {"id": "load_research_context", "action": "load_context"},
                {"id": "invoke", "action": "tool_call"},
                {"id": "validate", "action": "validate_contract"},
                {"id": "return", "action": "return"},
            ],
            "edges": [["load_research_context", "invoke"], ["invoke", "validate"], ["validate", "return"]],
        }
    return {
        "nodes": [
            {"id": "prepare", "action": "prepare_case"},
            {"id": "invoke", "action": "tool_call"},
            {"id": "validate", "action": "validate_contract"},
            {"id": "return", "action": "return"},
        ],
        "edges": [["prepare", "invoke"], ["invoke", "validate"], ["validate", "return"]],
    }


def _capability_packages(payload: dict[str, Any], phenotype: SpecialistPhenotype) -> list[dict[str, Any]]:
    raw = payload.get("capability_packages")
    packages = [dict(item) for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []
    if not packages:
        packages = [
            {
                "name": capability.name,
                "kind": capability.kind,
                "source": capability.source,
                "entrypoint": capability.use.get("entrypoint", "run"),
                "permissions": capability.permissions,
                "reason": capability.purpose,
            }
            for capability in phenotype.capabilities
        ]
    if not any(str(item.get("kind", "python")) == "python" for item in packages):
        packages.insert(
            0,
            {
                "name": "run",
                "kind": "python",
                "source": "synthesized",
                "entrypoint": "generated_specialist.py:run",
                "reason": "sandbox-compatible executable capability",
            },
        )
    return packages


def _genome_diff(payload: dict[str, Any], phenotype: SpecialistPhenotype, spec: TaskSpec) -> dict[str, Any]:
    raw = payload.get("genome_diff")
    if isinstance(raw, dict) and raw:
        return raw
    phenotype_diff = phenotype.genome_diff
    if isinstance(phenotype_diff, dict) and phenotype_diff:
        return phenotype_diff
    capability_names = [capability.name for capability in phenotype.capabilities]
    mutations = [
        {
            "op": "add_capability",
            "target": name,
            "why": "closes a capability gap inferred from task analysis",
        }
        for name in capability_names
    ]
    return {
        "before": {
            "architecture": "minimal_stem",
            "capabilities": [],
            "task_kind": spec.kind,
        },
        "mutations": mutations
        or [{"op": "set_execution_graph", "target": phenotype.architecture_name, "why": "specialize for the task environment"}],
        "after": {
            "architecture": phenotype.architecture_name,
            "capabilities": capability_names,
            "memory_policy": phenotype.memory_policy.scope,
            "evaluation_policy": phenotype.evaluation_policy.kind,
        },
    }


def _variant_genome_diff(base: dict[str, Any] | None, phenotype: SpecialistPhenotype) -> dict[str, Any]:
    diff = dict(base or {})
    after = dict(diff.get("after") or {})
    after["architecture"] = phenotype.architecture_name
    after["capabilities"] = [capability.name for capability in phenotype.capabilities]
    diff["after"] = after
    mutations = list(diff.get("mutations") or [])
    mutations.append(
        {
            "op": "mutate_architecture",
            "target": phenotype.architecture_name,
            "why": "alternate phenotype from candidate organism pool",
        }
    )
    mutations.append(
        {
            "op": "reuse_executable_strategy",
            "target": "generated_specialist.py",
            "why": "variant differs by manifest/execution graph only; code hash is shared with primary",
        }
    )
    diff["mutations"] = mutations
    return diff


def _candidate_architecture_name(candidate: ToolCandidate) -> str:
    phenotype = candidate.phenotype
    if phenotype is not None and hasattr(phenotype, "architecture_name"):
        return str(phenotype.architecture_name)
    return str(candidate.genome.architecture if candidate.genome else "manifest_graph")


def _specialization_id(
    spec: TaskSpec,
    attempt: int,
    payload: dict[str, Any],
    genome: AgentGenome,
) -> str:
    name_hint = payload.get("specialist_name") or payload.get("name") or spec.slug
    name_hint = _safe_tool_name(name_hint.lower())
    raw = json.dumps(
        {
            "task": spec.slug,
            "attempt": attempt,
            "name": name_hint,
            "genome": genome.__dict__,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{name_hint}_{attempt}_{digest}"
