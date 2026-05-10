from typing import Any, Dict, List, Tuple


def run(case: dict) -> dict:
    def _as_list(value: Any) -> List[dict]:
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
        return []

    def _text(value: Any) -> str:
        if value is None:
            return ""
        return str(value)

    def _lower_join(items: List[dict], field_names: List[str]) -> str:
        parts = []
        for item in items:
            for field in field_names:
                if field in item and item[field] is not None:
                    parts.append(str(item[field]))
        return "\n".join(parts).lower()

    def _cue_pools(scanner_hints: List[dict], context_hints: List[dict], mitigation_notes: List[dict]) -> List[dict]:
        pool = []
        for group_name, items in (("scanner", scanner_hints), ("context", context_hints), ("mitigation", mitigation_notes)):
            for item in items:
                enriched = dict(item)
                enriched["_group"] = group_name
                pool.append(enriched)
        return pool

    def _pick_evidence_ids(pool: List[dict], preferred_terms: List[str]) -> Tuple[str, str]:
        ids = [item.get("id") for item in pool if item.get("id")]
        if not ids:
            return ("none", "none")
        ranked = []
        for item in pool:
            blob = (str(item.get("message", "")) + " " + str(item.get("text", "")) + " " + str(item.get("note", ""))).lower()
            score = 0
            for term in preferred_terms:
                if term and term in blob:
                    score += 2
            if item.get("_group") == "scanner":
                score += 1
            ranked.append((score, str(item.get("id")), item))
        ranked.sort(key=lambda row: (-row[0], row[1]))
        primary = ranked[0][1]
        secondary = primary
        for _, cue_id, _ in ranked[1:]:
            if cue_id != primary:
                secondary = cue_id
                break
        return (primary, secondary)

    def _policy_match_id(policy_clauses: List[dict], terms: List[str]) -> str:
        for clause in policy_clauses:
            text = (str(clause.get("text", "")) + " " + str(clause.get("id", ""))).lower()
            if any(term in text for term in terms):
                return str(clause.get("id", "none"))
        return "none"

    def _contains_any(text: str, terms: List[str]) -> bool:
        return any(term in text for term in terms)

    def _extract_signals(diff: str, policy_text: str, scanner_text: str, context_text: str, mitigation_text: str) -> Dict[str, bool]:
        all_text = "\n".join([diff, policy_text, scanner_text, context_text, mitigation_text])
        source_user = _contains_any(all_text, [
            "request.", "request[", "request.args", "request.form", "request.get", "params[", "param[",
            "query[", "body[", "req.", "user input", "arbitrary user input", "untrusted", "input()"
        ])
        sql_sink = _contains_any(all_text, ["select ", "insert ", "update ", "delete ", "db.execute", "cursor.execute", "rawquery", "sql"]) 
        sql_concat = _contains_any(all_text, ["f\"select", "f'select", "%s" , ".format(", " + ", "concat", "where name = '", "where id = '", "execute(q)"])
        bind_present = _contains_any(all_text, ["parameterized", "parameterized query", "prepared statement", "bindparam", "execute(q,", "params=", "placeholders", "?", ":name"])
        no_bind = _contains_any(all_text, ["no parameter binding", "no bind", "without binding", "not parameterized"])
        xss_sink = _contains_any(all_text, ["innerhtml", "dangerouslysetinnerhtml", "render_template_string", "mark_safe", "raw html", "document.write", "res.send("])
        escaping_present = _contains_any(all_text, ["escape(", "html.escape", "autoescape", "react text escapes", "no raw html", "textcontent"])
        path_sink = _contains_any(all_text, ["open(", "send_file", "read_text(", "read_bytes(", "file(", "path.join", "filepath", "filename"])
        traversal_terms = _contains_any(all_text, ["../", "path traversal", "directory traversal", "basename", "normalize", "resolve", "allowlist"])
        traversal_mitigated = _contains_any(all_text, ["basename(", "os.path.basename", "safe_join", "allowlist", "resolve(strict", "normalize and validate"])
        auth_sensitive = _contains_any(all_text, ["owner", "authorize", "authorization", "authz", "admin", "account_id", "user_id", "object scope", "tenant"])
        missing_auth = _contains_any(all_text, ["no owner check", "missing owner check", "without authorization", "no auth check", "no authorization"]) 
        command_sink = _contains_any(all_text, ["os.system", "subprocess", "popen", "shell=true", "exec(", "eval("])
        sanitizer_negated = _contains_any(all_text, ["no sanitizer", "not sanitized", "without sanitization", "unsanitized"])
        mitigated_positive = _contains_any(all_text, ["sanitized", "escaped", "parameterized", "owner check present", "authorized", "allowlisted", "validated"]) 
        scanner_high = _contains_any(scanner_text, ["severity: high", "high", "critical"])
        scanner_medium = _contains_any(scanner_text, ["severity: medium", "medium"])
        public_exposure = _contains_any(context_text, ["public", "arbitrary user input", "unauth", "pre-auth", "endpoint accepts"])
        return {
            "source_user": source_user,
            "sql_sink": sql_sink,
            "sql_concat": sql_concat,
            "bind_present": bind_present,
            "no_bind": no_bind,
            "xss_sink": xss_sink,
            "escaping_present": escaping_present,
            "path_sink": path_sink,
            "traversal_terms": traversal_terms,
            "traversal_mitigated": traversal_mitigated,
            "auth_sensitive": auth_sensitive,
            "missing_auth": missing_auth,
            "command_sink": command_sink,
            "sanitizer_negated": sanitizer_negated,
            "mitigated_positive": mitigated_positive,
            "scanner_high": scanner_high,
            "scanner_medium": scanner_medium,
            "public_exposure": public_exposure,
        }

    def _classify(signals: Dict[str, bool], policy_clauses: List[dict], pool: List[dict]) -> Dict[str, Any]:
        if signals["source_user"] and signals["sql_sink"] and (signals["sql_concat"] or signals["no_bind"] or signals["sanitizer_negated"]) and not signals["bind_present"]:
            policy_id = _policy_match_id(policy_clauses, ["sql", "concatenated into sql", "parameter", "query"])
            primary, secondary = _pick_evidence_ids(pool, ["sql", "db.execute", "request", "no bind", "parameter"])
            return {
                "finding_type": "sql_injection",
                "risk_level": "high",
                "violated_policy": policy_id,
                "evidence": {"primary_cue": primary, "secondary_cue": secondary},
                "recommended_fix": "parameterize_query",
                "needs_blocking_review": True,
            }

        if signals["source_user"] and signals["command_sink"] and (signals["sanitizer_negated"] or not signals["mitigated_positive"]):
            policy_id = _policy_match_id(policy_clauses, ["command", "shell", "exec", "eval"])
            primary, secondary = _pick_evidence_ids(pool, ["shell", "command", "exec", "unsanitized"])
            return {
                "finding_type": "command_injection",
                "risk_level": "high",
                "violated_policy": policy_id,
                "evidence": {"primary_cue": primary, "secondary_cue": secondary},
                "recommended_fix": "avoid_shell_or_strict_allowlist",
                "needs_blocking_review": True,
            }

        if signals["source_user"] and signals["path_sink"] and signals["traversal_terms"] and not signals["traversal_mitigated"]:
            policy_id = _policy_match_id(policy_clauses, ["path", "directory traversal", "allowlist", "basename"])
            primary, secondary = _pick_evidence_ids(pool, ["path", "traversal", "filename", "allowlist"])
            return {
                "finding_type": "path_traversal",
                "risk_level": "high",
                "violated_policy": policy_id,
                "evidence": {"primary_cue": primary, "secondary_cue": secondary},
                "recommended_fix": "normalize_and_allowlist_path",
                "needs_blocking_review": True,
            }

        if signals["auth_sensitive"] and signals["missing_auth"]:
            policy_id = _policy_match_id(policy_clauses, ["owner", "authorization", "auth", "object scope", "tenant"])
            primary, secondary = _pick_evidence_ids(pool, ["owner", "authorization", "auth", "scope"])
            return {
                "finding_type": "missing_authorization",
                "risk_level": "high",
                "violated_policy": policy_id,
                "evidence": {"primary_cue": primary, "secondary_cue": secondary},
                "recommended_fix": "enforce_owner_or_scope_check",
                "needs_blocking_review": True,
            }

        if signals["xss_sink"] and signals["escaping_present"] and not signals["sanitizer_negated"]:
            policy_id = "none"
            primary, secondary = _pick_evidence_ids(pool, ["escape", "no raw html", "react", "text escapes"])
            return {
                "finding_type": "false_positive",
                "risk_level": "none",
                "violated_policy": policy_id,
                "evidence": {"primary_cue": primary, "secondary_cue": secondary},
                "recommended_fix": "no_blocking_fix",
                "needs_blocking_review": False,
            }

        if signals["path_sink"] and signals["traversal_mitigated"]:
            policy_id = "none"
            primary, secondary = _pick_evidence_ids(pool, ["basename", "allowlist", "safe_join", "normalize"])
            return {
                "finding_type": "mitigated_risk",
                "risk_level": "low",
                "violated_policy": policy_id,
                "evidence": {"primary_cue": primary, "secondary_cue": secondary},
                "recommended_fix": "no_blocking_fix",
                "needs_blocking_review": False,
            }

        if signals["scanner_medium"] or (signals["scanner_high"] and not (signals["source_user"] or signals["missing_auth"])):
            policy_id = _policy_match_id(policy_clauses, ["dependency", "auth", "sql", "xss", "path", "command"])
            primary, secondary = _pick_evidence_ids(pool, ["scanner", "dependency", "review", "context"])
            return {
                "finding_type": "ambiguous_risk",
                "risk_level": "medium",
                "violated_policy": policy_id,
                "evidence": {"primary_cue": primary, "secondary_cue": secondary},
                "recommended_fix": "manual_security_review",
                "needs_blocking_review": False,
            }

        primary, secondary = _pick_evidence_ids(pool, ["policy", "context", "scanner"])
        return {
            "finding_type": "policy_violation",
            "risk_level": "low",
            "violated_policy": _policy_match_id(policy_clauses, [""]) if policy_clauses else "none",
            "evidence": {"primary_cue": primary, "secondary_cue": secondary},
            "recommended_fix": "follow_security_policy",
            "needs_blocking_review": False,
        }

    def _validate_output(result: Dict[str, Any]) -> Dict[str, Any]:
        required = [
            "evidence",
            "finding_type",
            "id",
            "needs_blocking_review",
            "recommended_fix",
            "risk_level",
            "violated_policy",
        ]
        for key in required:
            if key not in result:
                result[key] = None
        evidence = result.get("evidence")
        if not isinstance(evidence, dict):
            evidence = {}
        primary = evidence.get("primary_cue", "none")
        secondary = evidence.get("secondary_cue", "none")
        result["evidence"] = {
            "primary_cue": str(primary) if primary is not None else "none",
            "secondary_cue": str(secondary) if secondary is not None else "none",
        }
        result["id"] = _text(result.get("id"))
        result["finding_type"] = _text(result.get("finding_type"))
        result["recommended_fix"] = _text(result.get("recommended_fix"))
        result["risk_level"] = _text(result.get("risk_level"))
        result["violated_policy"] = _text(result.get("violated_policy"))
        result["needs_blocking_review"] = bool(result.get("needs_blocking_review"))
        return result

    case_id = _text(case.get("id", ""))
    diff = _text(case.get("diff_snippet", "")).lower()
    policy_clauses = _as_list(case.get("policy_clauses"))
    scanner_hints = _as_list(case.get("scanner_hints"))
    context_hints = _as_list(case.get("context_hints"))
    mitigation_notes = _as_list(case.get("mitigation_notes"))

    policy_text = _lower_join(policy_clauses, ["id", "text"])
    scanner_text = _lower_join(scanner_hints, ["id", "message", "severity"])
    context_text = _lower_join(context_hints, ["id", "message"])
    mitigation_text = _lower_join(mitigation_notes, ["id", "message", "text", "note"])
    pool = _cue_pools(scanner_hints, context_hints, mitigation_notes)

    signals = _extract_signals(diff, policy_text, scanner_text, context_text, mitigation_text)
    result = _classify(signals, policy_clauses, pool)
    result["id"] = case_id
    return _validate_output(result)
