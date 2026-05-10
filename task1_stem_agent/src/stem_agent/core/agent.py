from __future__ import annotations

import json
import traceback
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

warnings.filterwarnings(
    "ignore",
    category=PendingDeprecationWarning,
)
try:
    from langchain_core._api.deprecation import LangChainPendingDeprecationWarning

    warnings.filterwarnings("ignore", category=LangChainPendingDeprecationWarning)
except Exception:
    pass

from langgraph.graph import END, START, StateGraph

from stem_agent.artifacts import materialize_artifacts
from stem_agent.core.architectures import execute_specialist_case
from stem_agent.core.phenotype import SpecialistPhenotype
from stem_agent.core.state import AgentRunResult, SandboxResult, StemAgentRunResult, StemAgentState, TaskSpec, ToolCandidate
from stem_agent.evaluation.benchmark import evaluate_outputs, has_hidden_split, infer_required_output_keys, load_cases
from stem_agent.evolution.adopt import RuntimeTool, assimilate_candidate_tool, compatible_adopted_specialists
from stem_agent.evolution.rollback import rollback_candidate
from stem_agent.evolution.sandbox import SandboxedToolInvoker, run_candidate_in_sandbox
from stem_agent.evolution.scout import scout_web, summarize_scout_results
from stem_agent.evolution.synthesize import (
    analyze_prompt,
    candidate_dir_for,
    summarize_hidden_validation_failure,
    summarize_sandbox_failure,
    synthesize_candidate_organisms,
)
from stem_agent.evolution.validate import validate_candidate, validate_hidden_improvement
from stem_agent.journal import WriteupJournal
from stem_agent.llm import LLMClient
from stem_agent.paths import PROJECT_ROOT
from stem_agent.tracing import TraceLogger


class RuntimeStemAgent:
    """LangGraph finite-state stem agent with an in-memory tool registry."""

    def __init__(self, *, llm: LLMClient | None = None, max_retries: int = 2) -> None:
        self.tools: dict[str, RuntimeTool] = {}
        self.llm = llm or LLMClient()
        self.max_retries = max_retries
        self.graph = self._build_graph()

    def run(
        self,
        spec: TaskSpec,
        trace: TraceLogger,
        run_dir: Path,
        *,
        raw_prompt: str | None = None,
        journal: WriteupJournal | None = None,
    ) -> StemAgentRunResult:
        prompt = raw_prompt or spec.as_prompt()
        cases = load_cases(spec.dataset_dir)
        if not cases:
            cases = [{"id": "prompt", "input": prompt, "prompt": prompt}]
        hidden_cases = load_cases(spec.dataset_dir, split="hidden") or cases
        active_journal = journal or WriteupJournal(PROJECT_ROOT / "WRITEUP_JOURNAL.md")

        trace.set_context(task_slug=spec.slug, model=self.llm.model, status="running")
        trace.event(
            "stem_agent_started",
            initial_tools=list(self.tools),
            task_profile={
                "slug": spec.slug,
                "title": spec.title,
                "kind": spec.kind,
                "objective": spec.objective,
                "dataset_dir": str(spec.dataset_dir),
                "expected_capabilities": spec.expected_capabilities,
                "success_metrics": spec.success_metrics,
                "has_hidden_split": has_hidden_split(spec),
            },
        )
        baseline_outputs = BaselineAgent().run_cases(cases, trace).outputs
        baseline_hidden_outputs = BaselineAgent().run_cases(hidden_cases, trace).outputs
        trace.event(
            "before_metrics_recorded",
            visible=evaluate_outputs(spec, baseline_outputs),
            hidden=evaluate_outputs(spec, baseline_hidden_outputs, split="hidden") if has_hidden_split(spec) else None,
        )
        reused = self._try_reuse_adopted_specialist(
            spec=spec,
            cases=cases,
            hidden_cases=hidden_cases,
            baseline_hidden_outputs=baseline_hidden_outputs,
            run_dir=run_dir,
            trace=trace,
        )
        if reused is not None:
            active_journal.log(
                "Adopted Specialist Reused",
                traceback="None",
                why_the_model_failed="No new candidate was needed; a persisted specialist matched the task class and passed revalidation.",
                fsm_routing="The runtime took the reuse path before fresh synthesis, then executed the stored specialist through its saved architecture adapter.",
                philosophical_tie_back="Persistence makes the stem agent grow over time instead of archiving one-off generated scripts.",
            )
            trace.set_context(status="reused_specialist")
            trace.event("stem_agent_finished", status="reused_specialist")
            trace.flush()
            return StemAgentRunResult(
                spec.slug,
                baseline_outputs,
                reused["outputs"],
                reused["evolution"],
                trace.path,
                run_dir,
            )
        initial_state: StemAgentState = {
            "spec": spec,
            "raw_prompt": prompt,
            "cases": cases,
            "hidden_cases": hidden_cases,
            "baseline_outputs": baseline_outputs,
            "baseline_hidden_outputs": baseline_hidden_outputs,
            "tools": dict(self.tools),
            "retry_count": 0,
            "max_retries": self.max_retries,
            "errors": [],
            "failure_constraints": [],
            "evolution": {"status": "started", "max_retries": self.max_retries},
            "run_dir": run_dir,
            "trace": trace,
            "journal": active_journal,
            "_current_state": "START",
        }

        try:
            final_state = self.graph.invoke(initial_state)
        except Exception as exc:
            tb = traceback.format_exc()
            trace.set_context(status="failed")
            trace.event("stem_agent_failed", error=str(exc), traceback=tb)
            active_journal.log(
                "FSM Runtime Failure",
                traceback=tb,
                why_the_model_failed="The failure happened outside the candidate sandbox, so the graph could not treat it as a repairable tool hallucination.",
                fsm_routing="The run aborted before assimilation; the active tool registry was left unchanged.",
                philosophical_tie_back="Statistical synthesis still needs hard runtime boundaries. When the provider or environment is missing, pretending with deterministic logic would recreate GOFAI.",
            )
            trace.flush()
            return StemAgentRunResult(
                spec.slug,
                initial_state["baseline_outputs"],
                initial_state["baseline_outputs"],
                {"status": "failed", "error": str(exc)},
                trace.path,
                run_dir,
            )

        status = final_state.get("evolution", {}).get("status", "finished")
        trace.set_context(status=str(status))
        trace.event("stem_agent_finished", status=status)
        trace.flush()
        return StemAgentRunResult(
            spec.slug,
            final_state.get("baseline_outputs", []),
            final_state.get("final_outputs", []),
            final_state.get("evolution", {}),
            trace.path,
            run_dir,
        )

    def _try_reuse_adopted_specialist(
        self,
        *,
        spec: TaskSpec,
        cases: list[dict[str, Any]],
        hidden_cases: list[dict[str, Any]],
        baseline_hidden_outputs: list[dict[str, Any]],
        run_dir: Path,
        trace: TraceLogger,
    ) -> dict[str, Any] | None:
        required_keys = infer_required_output_keys(spec)
        matches = compatible_adopted_specialists(spec.kind, required_keys)
        trace.event(
            "adopted_specialist_reuse_scan",
            required_output_keys=required_keys,
            candidates=[
                {
                    "specialization_id": item.get("specialization_id"),
                    "task_kind": getattr(item.get("manifest"), "task_kind", None),
                    "architecture": getattr(item.get("manifest"), "architecture", None),
                }
                for item in matches
            ],
        )
        for item in matches:
            manifest = item["manifest"]
            specialist_dir = Path(str(item["path"]))
            phenotype = _phenotype_from_adopted_manifest(manifest, specialist_dir, spec)
            invoker = SandboxedToolInvoker(
                specialist_dir,
                manifest.required_output_keys or required_keys,
                manifest.capability_packages,
                manifest.name,
            )
            gate = validate_hidden_improvement(
                spec=spec,
                baseline_outputs=baseline_hidden_outputs,
                hidden_cases=hidden_cases,
                candidate_dir=specialist_dir,
                candidate_callable=lambda case, invoker=invoker, phenotype=phenotype: execute_specialist_case(
                    tool=invoker,
                    case=case,
                    phenotype=phenotype,
                    trace=trace,
                ).output,
                trace=trace,
                adoption_gate=phenotype.adoption_gate,
            )
            trace.event(
                "adopted_specialist_revalidated",
                specialization_id=manifest.specialization_id,
                passed=gate.passed,
                reason=gate.reason,
            )
            if not gate.passed:
                continue
            tool = RuntimeTool(
                name=manifest.name,
                description=manifest.description,
                func=invoker,
                required_output_keys=manifest.required_output_keys or required_keys,
            )
            self.tools[tool.name] = tool
            outputs: list[dict[str, Any]] = []
            paths: list[list[str]] = []
            artifact_failures: list[dict[str, Any]] = []
            for case in cases:
                execution = execute_specialist_case(tool=tool, case=case, phenotype=phenotype, trace=trace)
                output = materialize_artifacts(execution.output, run_dir=run_dir, trace=trace)
                failed_checks = _failed_artifact_checks(output)
                if failed_checks:
                    artifact_failures.append({"case_id": case.get("id"), "failed_checks": failed_checks})
                outputs.append(output)
                paths.append(execution.path)
            trace.event(
                "adopted_specialist_reused",
                specialization_id=manifest.specialization_id,
                tool=tool.name,
                architecture=phenotype.architecture,
                outputs=outputs,
                paths=paths,
            )
            status = "artifact_validation_failed" if artifact_failures else "reused_specialist"
            if artifact_failures:
                trace.event("artifact_validation_failed", failures=artifact_failures)
            return {
                "outputs": outputs,
                "evolution": {
                    "status": status,
                    "specialization_id": manifest.specialization_id,
                    "tool": tool.name,
                    "phenotype": phenotype.manifest_payload(),
                    "capability_packages": manifest.capability_packages or manifest.tools or [],
                    "genome_diff": manifest.genome_diff or phenotype.genome_diff,
                    "hidden_validation": asdict(gate),
                    "artifact_failures": artifact_failures,
                },
            }
        return None

    def _build_graph(self):
        graph = StateGraph(StemAgentState)
        graph.add_node("analyze", self._analyze)
        graph.add_node("research", self._scout)
        graph.add_node("design_candidates", self._synthesize)
        graph.add_node("validate", self._sandbox)
        graph.add_node("reflect", self._reflect)
        graph.add_node("adopt", self._assimilate)
        graph.add_node("execute", self._execute)
        graph.add_node("rollback", self._rollback)

        graph.add_edge(START, "analyze")
        graph.add_edge("analyze", "research")
        graph.add_edge("research", "design_candidates")
        graph.add_edge("design_candidates", "validate")
        graph.add_conditional_edges(
            "validate",
            self._route_after_sandbox,
            {
                "assimilate": "adopt",
                "reflect": "reflect",
                "rollback": "rollback",
            },
        )
        graph.add_edge("reflect", "design_candidates")
        graph.add_edge("adopt", "execute")
        graph.add_edge("execute", END)
        graph.add_edge("rollback", END)
        return graph.compile()

    def _analyze(self, state: StemAgentState) -> StemAgentState:
        self._enter(state, "analyze")
        analysis = analyze_prompt(
            spec=state["spec"],
            raw_prompt=state["raw_prompt"],
            cases=state["cases"],
            llm=self.llm,
            trace=state["trace"],
        )
        return self._state_update(state, "analyze", {"analysis": analysis, "_current_state": "analyze"})

    def _scout(self, state: StemAgentState) -> StemAgentState:
        self._enter(state, "research")
        queries = [str(query) for query in state["analysis"].get("search_queries", []) if query]
        if not queries:
            queries = [f"Python best practices for {state['analysis'].get('problem_class', 'dynamic task solving')}"]
        state["trace"].event("scout_queries_selected", queries=queries[:3])
        scout_results = scout_web(queries[:3], state["trace"])
        scout_context = summarize_scout_results(scout_results)
        state["trace"].event("scout_completed", result_count=len(scout_results), results=scout_results)
        return self._state_update(
            state,
            "research",
            {
                "scout_results": scout_results,
                "scout_context": scout_context,
                "_current_state": "research",
            },
        )

    def _synthesize(self, state: StemAgentState) -> StemAgentState:
        self._enter(state, "design_candidates")
        candidates = synthesize_candidate_organisms(
            spec=state["spec"],
            raw_prompt=state["raw_prompt"],
            analysis=state["analysis"],
            scout_context=state["scout_context"],
            run_dir=state["run_dir"],
            attempt=state["retry_count"],
            llm=self.llm,
            trace=state["trace"],
            failure_constraints=state.get("failure_constraints", []),
        )
        candidate = candidates[0]
        return self._state_update(
            state,
            "design_candidates",
            {
                "proposal": candidate,
                "candidate_pool": candidates,
                "phenotype": candidate.phenotype,
                "_current_state": "design_candidates",
            },
        )

    def _sandbox(self, state: StemAgentState) -> StemAgentState:
        self._enter(state, "validate")
        mock_cases = _mock_cases(state)
        evaluations: list[dict[str, Any]] = []
        best: tuple[ToolCandidate, Any, Any, Any] | None = None
        for candidate in state.get("candidate_pool", [state["proposal"]]):
            candidate_dir = candidate_dir_for(state["run_dir"], candidate.attempt)
            sandbox_result, run_callable = run_candidate_in_sandbox(
                candidate=candidate,
                candidate_dir=candidate_dir,
                mock_cases=mock_cases,
                trace=state["trace"],
            )
            validate_candidate(candidate_dir, sandbox_result, state["trace"])
            if not sandbox_result.ok or run_callable is None:
                evaluations.append(
                    {
                        "candidate": candidate.name,
                        "attempt": candidate.attempt,
                        "passed": False,
                        "stage": "sandbox",
                        "traceback": sandbox_result.traceback,
                    }
                )
                state["trace"].event(
                    "candidate_organism_rejected",
                    candidate=candidate.name,
                    attempt=candidate.attempt,
                    stage="sandbox",
                    traceback=sandbox_result.traceback,
                )
                continue
            phenotype = _candidate_phenotype(candidate)

            def run_with_selected_architecture(case: dict[str, Any], run_callable=run_callable, phenotype=phenotype) -> dict[str, Any]:
                return execute_specialist_case(
                    tool=run_callable,
                    case=case,
                    phenotype=phenotype,
                    trace=state["trace"],
                    scout_context=state.get("scout_context", ""),
                ).output

            gate = validate_hidden_improvement(
                spec=state["spec"],
                baseline_outputs=state["baseline_hidden_outputs"],
                hidden_cases=state["hidden_cases"],
                candidate_dir=candidate_dir,
                candidate_callable=run_with_selected_architecture,
                trace=state["trace"],
                adoption_gate=phenotype.adoption_gate,
            )
            evaluation = {
                "candidate": candidate.name,
                "attempt": candidate.attempt,
                "architecture": phenotype.architecture,
                "passed": gate.passed,
                "stage": "hidden_validation",
                "gate": asdict(gate),
            }
            evaluations.append(evaluation)
            state["trace"].event("candidate_organism_evaluated", **evaluation)
            if gate.passed and (
                best is None or gate.candidate_score > best[3].candidate_score
            ):
                best = (candidate, run_callable, sandbox_result, gate)

        if best is None:
            last = evaluations[-1] if evaluations else {}
            candidate = state.get("candidate_pool", [state["proposal"]])[-1]
            last_stage = last.get("stage")
            sandbox_result = SandboxResult(
                ok=last_stage in {"hidden_validation", "artifact_validation"},
                stdout="",
                stderr="",
                traceback=str(last.get("traceback") or last.get("gate", {}).get("reason") or "no candidate organism passed validation"),
                attempt=candidate.attempt,
            )
            gate = last.get("gate") or {"passed": False, "reason": sandbox_result.traceback}
            if last_stage == "hidden_validation":
                state["trace"].event("hidden_validation_rejected", gate=gate)
            if last_stage == "artifact_validation":
                state["trace"].event("artifact_validation_rejected", gate=gate)
            state["journal"].log(
                f"Candidate Pool Rejected Attempt {state['retry_count']}",
                traceback=sandbox_result.traceback,
                why_the_model_failed="Every proposed organism failed sandbox execution, hidden validation, or artifact materialization validation.",
                fsm_routing="Validate routes to Reflect while retries remain; otherwise Rollback preserves the previous active organism before adoption.",
                philosophical_tie_back="The stem cell tried multiple forms before deciding none were safe enough to adopt.",
            )
            return self._state_update(
                state,
                "validate",
                {
                    "proposal": candidate,
                    "sandbox_result": sandbox_result,
                    "candidate_callable": None,
                    "validation_gate": gate,
                    "candidate_evaluations": evaluations,
                    "errors": [*state.get("errors", []), sandbox_result.traceback],
                    "_current_state": "validate",
                },
            )

        candidate, run_callable, sandbox_result, gate = best
        artifact_gate = _validate_candidate_artifacts(
            candidate=candidate,
            run_callable=run_callable,
            validation_case=state["cases"][0] if state["cases"] else {"id": "prompt", "input": state["raw_prompt"]},
            run_dir=state["run_dir"],
            trace=state["trace"],
        )
        selected_gate = _merge_gate_with_artifact_result(asdict(gate), artifact_gate)
        if not artifact_gate["passed"]:
            evaluations.append(
                {
                    "candidate": candidate.name,
                    "attempt": candidate.attempt,
                    "architecture": _candidate_phenotype(candidate).architecture,
                    "passed": False,
                    "stage": "artifact_validation",
                    "gate": selected_gate,
                    "artifact_gate": artifact_gate,
                }
            )
            sandbox_result = SandboxResult(
                ok=True,
                stdout=sandbox_result.stdout,
                stderr=sandbox_result.stderr,
                traceback=str(selected_gate.get("reason") or artifact_gate.get("failed_checks")),
                attempt=candidate.attempt,
            )
            state["trace"].event("artifact_validation_rejected", gate=selected_gate)
            return self._state_update(
                state,
                "validate",
                {
                    "candidate": candidate,
                    "sandbox_result": sandbox_result,
                    "candidate_callable": None,
                    "validation_gate": selected_gate,
                    "candidate_evaluations": evaluations,
                    "errors": [*state.get("errors", []), sandbox_result.traceback],
                    "_current_state": "validate",
                },
            )
        state["trace"].event(
            "candidate_organism_selected",
            candidate=candidate.name,
            attempt=candidate.attempt,
            architecture=_candidate_phenotype(candidate).architecture,
            capability_packages=candidate.capability_packages or [],
            genome_diff=candidate.genome_diff or {},
            reason=selected_gate.get("reason", gate.reason),
            evaluated=len(evaluations),
        )
        return self._state_update(
            state,
            "validate",
            {
                "candidate": candidate,
                "phenotype": candidate.phenotype,
                "sandbox_result": sandbox_result,
                "candidate_callable": run_callable,
                "validation_gate": selected_gate,
                "candidate_evaluations": evaluations,
                "_current_state": "validate",
            },
        )

    def _reflect(self, state: StemAgentState) -> StemAgentState:
        self._enter(state, "reflect")
        next_retry = state["retry_count"] + 1
        gate = state.get("validation_gate") or {}
        if state["sandbox_result"].ok and gate and not gate.get("passed"):
            lesson = summarize_hidden_validation_failure(
                spec=state["spec"],
                raw_prompt=state["raw_prompt"],
                analysis=state["analysis"],
                candidate=state["proposal"],
                validation_gate=gate,
                previous_constraints=state.get("failure_constraints", []),
                llm=self.llm,
                trace=state["trace"],
            )
        else:
            lesson = summarize_sandbox_failure(
                spec=state["spec"],
                raw_prompt=state["raw_prompt"],
                analysis=state["analysis"],
                candidate=state["proposal"],
                sandbox_result=state["sandbox_result"],
                previous_constraints=state.get("failure_constraints", []),
                llm=self.llm,
                trace=state["trace"],
            )
        constraints = [*state.get("failure_constraints", []), lesson]
        state["trace"].event(
            "reflect_mutate_retry_scheduled",
            retry=next_retry,
            max_retries=state["max_retries"],
            lesson=lesson,
        )
        return self._state_update(
            state,
            "reflect",
            {
                "retry_count": next_retry,
                "failure_constraints": constraints,
                "errors": [*state.get("errors", []), lesson],
                "_current_state": "reflect",
            },
        )

    def _assimilate(self, state: StemAgentState) -> StemAgentState:
        self._enter(state, "assimilate")
        candidate = state["proposal"]
        candidate_dir = candidate_dir_for(state["run_dir"], candidate.attempt)
        tool = assimilate_candidate_tool(
            candidate=candidate,
            candidate_dir=candidate_dir,
            run_callable=state["candidate_callable"],
            trace=state["trace"],
            validation=state.get("validation_gate"),
        )
        self.tools[tool.name] = tool
        tools = {**state.get("tools", {}), tool.name: tool}
        state["trace"].event(
            "mutation_applied",
            specialization_id=candidate.specialization_id,
            capability_packages=candidate.capability_packages or [],
            genome_diff=candidate.genome_diff or {},
        )
        state["journal"].log(
            f"Successful Assimilation: {tool.name}",
            traceback="None",
            why_the_model_failed="No failure on this attempt; the synthesized code satisfied subprocess sandbox checks, hidden validation, and Pydantic runtime contracts.",
            fsm_routing="Sandbox and the hidden gate routed to Assimilate, which wrapped the subprocess proxy with Pydantic schemas and injected it into the in-memory registry.",
            philosophical_tie_back="Evolution requires standardization: boring Python plus a small schema boundary produced a tool the runtime could adopt without a pre-written domain template.",
        )
        return self._state_update(
            state,
            "assimilate",
            {
                "tools": tools,
                "evolution": {
                    **state.get("evolution", {}),
                    "status": "assimilated",
                    "tool": tool.name,
                    "specialization_id": candidate.specialization_id,
                    "phenotype": _candidate_phenotype(candidate).manifest_payload(),
                    "capability_packages": candidate.capability_packages or [],
                    "genome_diff": candidate.genome_diff or {},
                    "attempt": candidate.attempt,
                    "required_output_keys": candidate.required_output_keys,
                    "hidden_validation": state.get("validation_gate"),
                },
                "_current_state": "assimilate",
            },
        )

    def _execute(self, state: StemAgentState) -> StemAgentState:
        self._enter(state, "execute")
        tool_name = state.get("evolution", {}).get("tool")
        tool = state["tools"][tool_name]
        outputs = []
        artifact_failures: list[dict[str, Any]] = []
        phenotype = _candidate_phenotype(state["proposal"])
        for case in state["cases"]:
            try:
                execution = execute_specialist_case(
                    tool=tool,
                    case=case,
                    phenotype=phenotype,
                    trace=state["trace"],
                    scout_context=state.get("scout_context", ""),
                )
                output = execution.output
                output = materialize_artifacts(output, run_dir=state["run_dir"], trace=state["trace"])
                failed_checks = _failed_artifact_checks(output)
                if failed_checks:
                    artifact_failures.append({"case_id": case.get("id"), "failed_checks": failed_checks})
                state["trace"].event(
                    "specialist_architecture_path",
                    architecture=phenotype.architecture,
                    case_id=case.get("id"),
                    path=execution.path,
                    diagnostics=execution.diagnostics,
                )
                state["trace"].tool_call(tool.name, case, output)
            except Exception as exc:
                output = {"id": case.get("id"), "error": str(exc)}
                state["trace"].tool_call(tool.name, case, output, failed=True)
                artifact_failures.append({"case_id": case.get("id"), "failed_checks": ["execution_error"]})
            outputs.append(output)
        state["trace"].event(
            "specialist_execution_completed",
            tool=tool.name,
            architecture=phenotype.architecture,
            execution_graph=phenotype.execution_graph,
            capability_packages=state.get("evolution", {}).get("capability_packages", []),
            genome_diff=state.get("evolution", {}).get("genome_diff", {}),
            outputs=outputs,
            cases=len(outputs),
        )
        after_metrics = evaluate_outputs(state["spec"], outputs)
        before_metrics = evaluate_outputs(state["spec"], state["baseline_outputs"])
        state["trace"].event(
            "before_after_metrics_recorded",
            before=before_metrics,
            after=after_metrics,
            hidden=state.get("validation_gate"),
        )
        status = "artifact_validation_failed" if artifact_failures else "self_evolved"
        if artifact_failures:
            state["trace"].event("artifact_validation_failed", failures=artifact_failures)
        return self._state_update(
            state,
            "execute",
            {
                "final_outputs": outputs,
                "evolution": {**state.get("evolution", {}), "status": status, "artifact_failures": artifact_failures},
                "_current_state": "execute",
            },
        )

    def _rollback(self, state: StemAgentState) -> StemAgentState:
        self._enter(state, "rollback")
        candidate = state["proposal"]
        candidate_dir = candidate_dir_for(state["run_dir"], candidate.attempt)
        gate = state.get("validation_gate") or {}
        reason = (
            str(gate.get("reason"))
            if gate and not gate.get("passed")
            else state.get("sandbox_result").traceback
            if state.get("sandbox_result")
            else "unknown sandbox failure"
        )
        rollback_candidate(candidate_dir, reason, state["trace"])
        state["trace"].event(
            "before_after_metrics_recorded",
            before=evaluate_outputs(state["spec"], state["baseline_outputs"]),
            after=evaluate_outputs(state["spec"], state["baseline_outputs"]),
            hidden=state.get("validation_gate"),
        )
        state["journal"].log(
            "Rollback After Validation Failure",
            traceback=reason,
            why_the_model_failed="The candidate either exhausted sandbox retries or failed to beat the hidden-split baseline.",
            fsm_routing="The graph took the Rollback edge. The candidate directory was marked rolled back and the in-memory registry was not mutated.",
            philosophical_tie_back="The safeguard matters because statistical synthesis can hallucinate. The architecture accepts that and limits damage empirically.",
        )
        return self._state_update(
            state,
            "rollback",
            {
                "final_outputs": state["baseline_outputs"],
                "evolution": {
                    **state.get("evolution", {}),
                    "status": "rolled_back",
                    "attempts": candidate.attempt + 1,
                    "hidden_validation": state.get("validation_gate"),
                },
                "_current_state": "rollback",
            },
        )

    def _route_after_sandbox(
        self, state: StemAgentState
    ) -> Literal["assimilate", "reflect", "rollback"]:
        result = state["sandbox_result"]
        if result.ok:
            gate = state.get("validation_gate") or {}
            if gate and not gate.get("passed"):
                if state["retry_count"] < state["max_retries"]:
                    state["trace"].event(
                        "fsm_route_decision",
                        from_state="sandbox",
                        to_state="reflect",
                        attempt=result.attempt,
                        reason=gate.get("reason"),
                    )
                    return "reflect"
                state["trace"].event(
                    "fsm_route_decision",
                    from_state="sandbox",
                    to_state="rollback",
                    attempt=result.attempt,
                    reason=gate.get("reason"),
                )
                return "rollback"
            state["trace"].event("fsm_route_decision", from_state="sandbox", to_state="assimilate", attempt=result.attempt)
            return "assimilate"
        if state["retry_count"] < state["max_retries"]:
            state["trace"].event("fsm_route_decision", from_state="sandbox", to_state="reflect", attempt=result.attempt)
            return "reflect"
        state["trace"].event("fsm_route_decision", from_state="sandbox", to_state="rollback", attempt=result.attempt)
        return "rollback"

    def _enter(self, state: StemAgentState, node: str) -> None:
        previous = state.get("_current_state", "START")
        if previous != node:
            state["trace"].transition(previous, node)
        state["trace"].event("fsm_state_entered", state=node)

    def _state_update(self, state: StemAgentState, node: str, update: StemAgentState) -> StemAgentState:
        state["trace"].event(
            "state_diff",
            node=node,
            changed_keys=[key for key in update if key != "_current_state"],
            update={key: _summarize_for_trace(value) for key, value in update.items()},
        )
        return update


class BaselineAgent:
    """Blank-slate probe: no task-specific tools and no domain branches."""

    def run_cases(self, cases: list[dict[str, Any]], trace: TraceLogger) -> AgentRunResult:
        outputs = []
        for case in cases:
            trace.event("baseline_probe_case_started", case_id=case.get("id"))
            outputs.append(
                {
                    "id": case.get("id"),
                    "raw_observation": json.dumps(case, ensure_ascii=False),
                    "needs_tool_synthesis": True,
                }
            )
        trace.event("baseline_probe_completed", cases=len(outputs))
        return AgentRunResult("runtime", "blank_slate_probe", outputs, trace.path)


def _mock_cases(state: StemAgentState) -> list[dict[str, Any]]:
    analysis_cases = state.get("analysis", {}).get("mock_cases") or []
    cases = [case for case in analysis_cases if isinstance(case, dict)]
    cases.extend(state["cases"][:2])
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for case in cases:
        key = json.dumps(case, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            deduped.append(case)
    return deduped or [{"id": "mock", "input": state["raw_prompt"]}]


def _candidate_phenotype(candidate) -> SpecialistPhenotype:
    if isinstance(candidate.phenotype, SpecialistPhenotype):
        return candidate.phenotype
    return SpecialistPhenotype.from_payload(
        None,
        spec=TaskSpec(
            slug="runtime",
            title="Runtime",
            kind="runtime",
            objective=candidate.description,
            dataset_dir=Path("."),
            expected_capabilities=[],
            success_metrics=[],
        ),
        required_output_keys=candidate.required_output_keys,
        architecture_candidates=candidate.architecture_candidates or [],
    )


def _failed_artifact_checks(output: dict[str, Any]) -> list[str]:
    validation = output.get("validation") if isinstance(output, dict) else None
    checks = validation.get("checks") if isinstance(validation, dict) else None
    if not isinstance(checks, dict):
        return []
    return [str(key) for key, value in checks.items() if value is not True]


def _validate_candidate_artifacts(
    *,
    candidate: ToolCandidate,
    run_callable: Any,
    validation_case: dict[str, Any],
    run_dir: Path,
    trace: TraceLogger,
) -> dict[str, Any]:
    artifact_run_dir = run_dir / "artifact_validation" / f"candidate_{candidate.attempt + 1:02d}_id_{candidate.attempt}"
    try:
        output = run_callable(validation_case)
        materialized = materialize_artifacts(output, run_dir=artifact_run_dir, trace=trace)
        failed_checks = _failed_artifact_checks(materialized)
        result = {
            "passed": not failed_checks,
            "failed_checks": failed_checks,
            "output": materialized,
            "artifact_run_dir": str(artifact_run_dir),
        }
        trace.event(
            "candidate_artifact_validation_completed",
            candidate=candidate.name,
            attempt=candidate.attempt,
            **result,
        )
        return result
    except Exception as exc:
        result = {
            "passed": False,
            "failed_checks": ["artifact_materialization_error"],
            "error": str(exc),
            "artifact_run_dir": str(artifact_run_dir),
        }
        trace.event(
            "candidate_artifact_validation_completed",
            candidate=candidate.name,
            attempt=candidate.attempt,
            **result,
        )
        return result


def _merge_gate_with_artifact_result(gate: dict[str, Any], artifact_gate: dict[str, Any]) -> dict[str, Any]:
    if artifact_gate.get("passed"):
        merged = dict(gate)
        merged["artifact_validation"] = artifact_gate
        return merged
    rejection_reasons = list(gate.get("rejection_reasons") or [])
    failed_checks = artifact_gate.get("failed_checks") or []
    rejection_reasons.append(f"artifact_validation: failed checks {failed_checks}")
    merged = {
        **gate,
        "passed": False,
        "reason": "adoption gate rejected candidate: " + "; ".join(rejection_reasons),
        "rejection_reasons": rejection_reasons,
        "artifact_validation": artifact_gate,
    }
    return merged


def _phenotype_from_adopted_manifest(manifest, specialist_dir: Path, spec: TaskSpec) -> SpecialistPhenotype:
    phenotype_path = specialist_dir / "phenotype.json"
    if phenotype_path.exists():
        return SpecialistPhenotype.model_validate(json.loads(phenotype_path.read_text(encoding="utf-8")))
    return SpecialistPhenotype.from_payload(
        {
            "role": manifest.role,
            "architecture": manifest.architecture,
            "execution_graph": manifest.execution_graph,
            "tools": manifest.tools,
            "capability_packages": manifest.capability_packages,
            "genome_diff": manifest.genome_diff,
            "memory_policy": manifest.memory_policy,
            "execution_policy": manifest.execution_policy,
            "evaluation_policy": manifest.evaluation_policy,
            "adoption_gate": manifest.adoption_gate,
            "rollback_plan": manifest.rollback_plan,
        },
        spec=spec,
        required_output_keys=manifest.required_output_keys or infer_required_output_keys(spec),
        architecture_candidates=manifest.architecture_candidates or [],
    )


def _summarize_for_trace(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return {
            "type": "list",
            "len": len(value),
            "preview": [_summarize_for_trace(item) for item in value[:2]],
        }
    if isinstance(value, dict):
        return {
            "type": "dict",
            "keys": sorted(str(key) for key in value.keys())[:20],
        }
    if hasattr(value, "__dict__"):
        return {
            "type": value.__class__.__name__,
            "fields": sorted(str(key) for key in value.__dict__.keys()),
        }
    return {"type": value.__class__.__name__}
