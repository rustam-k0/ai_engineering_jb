from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from stem_agent.core.phenotype import SpecialistPhenotype


class RuntimeCallable(Protocol):
    name: str

    def __call__(self, case: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ArchitectureExecutionResult:
    output: dict[str, Any]
    path: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def execute_specialist_case(
    *,
    tool: RuntimeCallable,
    case: dict[str, Any],
    phenotype: SpecialistPhenotype,
    trace: Any | None = None,
    scout_context: str = "",
) -> ArchitectureExecutionResult:
    """Execute a specialist from its manifest graph.

    This is intentionally not an adapter registry. Any architecture name is
    allowed; only node actions with side effects are constrained by sandboxed
    capability invocation and validation.
    """

    graph = _normalize_graph(phenotype.execution_graph, phenotype.architecture_name)
    context: dict[str, Any] = {
        "case": dict(case),
        "output": None,
        "scout_context": scout_context,
        "scratchpad": {},
        "diagnostics": {"architecture": phenotype.architecture, "graph": graph},
    }
    capabilities = {capability.name: capability for capability in phenotype.capabilities}
    path: list[str] = []
    if trace is not None:
        trace.event(
            "manifest_graph_selected",
            architecture=phenotype.architecture,
            case_id=case.get("id"),
            execution_graph=graph,
        )

    for node in _linearize_graph(graph):
        node_id = str(node.get("id") or node.get("name") or node.get("action") or "node")
        action = str(node.get("action") or node.get("type") or _infer_action(node_id)).lower()
        path.append(node_id)
        if trace is not None:
            trace.event(
                "manifest_graph_node_started",
                architecture=phenotype.architecture_name,
                node=node_id,
                action=action,
                case_id=case.get("id"),
            )

        capability = _node_capability(node, capabilities)
        capability_kind = str(getattr(capability, "kind", "") or node.get("kind") or "").lower()

        if action in {"prepare", "prepare_case", "load_context", "retrieve", "plan", "critique", "refine"}:
            _apply_state_node(context, node, action, capability_kind)
        elif action in {"tool", "tool_call", "execute", "invoke", "invoke_tool", "draft", "call_capability"}:
            _execute_capability_node(
                context=context,
                node=node,
                tool=tool,
                capability_kind=capability_kind or "python",
                scout_context=scout_context,
            )
        elif action in {"validate", "validate_contract", "schema_check"} or capability_kind == "validator":
            _validate_output_contract(context.get("output"), phenotype.evaluation_policy.required_output_keys)
        elif action in {"return", "return_output", "synthesize_final"}:
            break
        elif capability:
            # If it has a capability but the action name is unknown, treat as a tool call
            _execute_capability_node(
                context=context,
                node=node,
                tool=tool,
                capability_kind=capability_kind or "python",
                scout_context=scout_context,
            )
        else:
            context["diagnostics"].setdefault("unknown_manifest_actions", []).append(
                {"node": node_id, "action": action, "effect": "treated_as_noop"}
            )

        if trace is not None:
            output = context.get("output")
            trace.event(
                "manifest_graph_node_completed",
                architecture=phenotype.architecture_name,
                node=node_id,
                action=action,
                case_id=case.get("id"),
                output_keys=sorted(output.keys()) if isinstance(output, dict) else [],
            )

    if context.get("output") is None:
        output = tool(context["case"])
        context["output"] = output
        path.append("implicit_tool_call")
    _validate_output_contract(context["output"], phenotype.evaluation_policy.required_output_keys)
    return ArchitectureExecutionResult(
        output=context["output"],
        path=path,
        diagnostics=context["diagnostics"],
    )


def _normalize_graph(graph: dict[str, Any] | None, architecture_name: str) -> dict[str, Any]:
    graph = dict(graph or {})
    nodes = graph.get("nodes") or graph.get("steps")
    if not isinstance(nodes, list) or not nodes:
        nodes = [
            {"id": "prepare", "action": "prepare_case"},
            {"id": "invoke_specialist", "action": "tool_call"},
            {"id": "validate_output", "action": "validate_contract"},
            {"id": "return_output", "action": "return"},
        ]
    normalized_nodes = [
        node if isinstance(node, dict) else {"id": str(node), "action": _infer_action(str(node))}
        for node in nodes
    ]
    edges = graph.get("edges") or graph.get("transitions") or []
    return {**graph, "nodes": normalized_nodes, "edges": edges, "topology": graph.get("topology") or architecture_name}


def _linearize_graph(graph: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = list(graph.get("nodes") or [])
    edges = graph.get("edges") or []
    if not edges:
        return nodes
    by_id = {str(node.get("id") or node.get("name")): node for node in nodes}
    incoming = {key: 0 for key in by_id}
    outgoing: dict[str, list[str]] = {key: [] for key in by_id}
    for edge in edges:
        if not isinstance(edge, (list, tuple)) or len(edge) < 2:
            continue
        left, right = str(edge[0]), str(edge[1])
        if left in by_id and right in by_id:
            outgoing[left].append(right)
            incoming[right] = incoming.get(right, 0) + 1
    ready = [key for key, count in incoming.items() if count == 0]
    ordered: list[dict[str, Any]] = []
    while ready:
        key = ready.pop(0)
        ordered.append(by_id[key])
        for target in outgoing.get(key, []):
            incoming[target] -= 1
            if incoming[target] == 0:
                ready.append(target)
    return ordered if len(ordered) == len(nodes) else nodes


def _infer_action(node_id: str) -> str:
    raw = node_id.lower()
    if any(token in raw for token in ("invoke", "tool", "execute", "draft", "call")):
        return "tool_call"
    if any(token in raw for token in ("valid", "check", "critic")):
        return "validate_contract"
    if "return" in raw or "final" in raw:
        return "return"
    if any(token in raw for token in ("plan", "retrieve", "context", "prepare", "parse", "normalize")):
        return "prepare_case"
    return "noop"


def _node_capability(node: dict[str, Any], capabilities: dict[str, Any]) -> Any | None:
    name = node.get("capability") or node.get("tool") or node.get("uses")
    if name is None:
        return None
    return capabilities.get(str(name))


def _apply_state_node(context: dict[str, Any], node: dict[str, Any], action: str, capability_kind: str) -> None:
    if action in {"load_context", "retrieve"} and context.get("scout_context"):
        context["case"].setdefault("_scout_context", str(context["scout_context"])[:1000])
    if capability_kind == "memory" or action in {"plan", "critique", "refine"}:
        context["scratchpad"][str(node.get("id") or node.get("name") or action)] = {
            "action": action,
            "note": node.get("purpose") or node.get("description") or "manifest state node",
        }
    context["diagnostics"].setdefault("state_nodes", []).append(
        {"node": node.get("id") or node.get("name"), "action": action, "capability_kind": capability_kind or None}
    )


def _execute_capability_node(
    *,
    context: dict[str, Any],
    node: dict[str, Any],
    tool: RuntimeCallable,
    capability_kind: str,
    scout_context: str,
) -> None:
    if capability_kind in {"", "python"}:
        call_case = dict(context["case"])
        if scout_context:
            call_case.setdefault("_scout_context", scout_context[:1000])
        if context.get("scratchpad"):
            call_case.setdefault("_scratchpad", context["scratchpad"])
        context["output"] = tool(call_case)
        context["diagnostics"].setdefault("capability_invocations", []).append(
            {
                "node": node.get("id") or node.get("name"),
                "kind": "python",
                "capability": node.get("capability") or getattr(tool, "name", "run"),
                "effect": "sandboxed_tool_call",
            }
        )
        return

    if capability_kind == "web_search":
        if scout_context:
            context["case"].setdefault("_scout_context", scout_context[:1000])
        
        # If the specialist actually calls for a search (not just context)
        # and we have a search function, we can perform it.
        # For now, we mainly rely on scout_context for simplicity, 
        # but the sandbox is now network-enabled if web_search is requested.
        
        context["diagnostics"].setdefault("capability_invocations", []).append(
            {
                "node": node.get("id") or node.get("name"),
                "kind": "web_search",
                "effect": "provided_research_context",
            }
        )
        return

    if capability_kind in {"llm", "external_tool"}:
        context["diagnostics"].setdefault("unacquired_capabilities", []).append(
            {
                "node": node.get("id") or node.get("name"),
                "kind": capability_kind,
                "effect": "declared_but_not_executed_in_current_runtime",
            }
        )
        return

    if capability_kind == "validator":
        _validate_output_contract(context.get("output"), [])
        return

    context["diagnostics"].setdefault("unknown_capability_kinds", []).append(
        {"node": node.get("id") or node.get("name"), "kind": capability_kind, "effect": "treated_as_noop"}
    )


def _validate_output_contract(output: Any, required_keys: list[str]) -> None:
    if not isinstance(output, dict):
        raise TypeError(f"manifest graph produced {type(output).__name__}, expected dict")
    missing = [key for key in required_keys if key not in output]
    if missing:
        raise AssertionError(f"manifest graph output missing required keys: {missing}")
