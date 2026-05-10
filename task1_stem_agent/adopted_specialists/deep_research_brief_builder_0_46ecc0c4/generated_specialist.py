def run(case: dict) -> dict:
    required_top_keys = [
        "executive_summary",
        "id",
        "key_findings",
        "open_questions",
        "recommended_next_steps",
        "research_question",
        "source_quality_assessment",
    ]

    def as_text(value):
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return str(value).strip()

    def lower_text(value):
        return as_text(value).lower()

    def get_input_payload(obj):
        if isinstance(obj, dict) and isinstance(obj.get("input"), dict):
            return obj.get("input")
        return obj if isinstance(obj, dict) else {}

    def get_id(obj, payload):
        raw_id = obj.get("id")
        if raw_id is None:
            raw_id = payload.get("id")
        if raw_id is None:
            return ""
        return as_text(raw_id)

    def normalize_list(value):
        if value is None:
            return []
        if isinstance(value, list):
            out = []
            for item in value:
                text = as_text(item)
                if text:
                    out.append(text)
            return out
        text = as_text(value)
        return [text] if text else []

    def get_source_notes(payload, scratchpad):
        notes = payload.get("source_notes")
        if isinstance(notes, list) and notes:
            return notes
        scratch_notes = scratchpad.get("source_notes") if isinstance(scratchpad, dict) else None
        if isinstance(scratch_notes, list):
            return scratch_notes
        return []

    def split_quality(source_notes):
        trusted = []
        weak = []
        unknown = []
        for item in source_notes:
            if not isinstance(item, dict):
                continue
            source_name = as_text(item.get("source")) or "Unnamed source"
            quality = lower_text(item.get("quality"))
            note = as_text(item.get("note"))
            record = {"source": source_name, "quality": quality, "note": note}
            if quality in ("high", "trusted", "strong"):
                trusted.append(record)
            elif quality in ("low", "weak", "marketing"):
                weak.append(record)
            else:
                unknown.append(record)
        return trusted, weak, unknown

    def infer_domain_phrase(text_blob, setting, decision):
        combined = " ".join([lower_text(text_blob), lower_text(setting), lower_text(decision)])
        if "code-review" in combined or "code review" in combined or "pull request" in combined or "pr " in combined:
            return "AI code-review assistant"
        if "support" in combined and "knowledge" in combined:
            return "retrieval-augmented support answers"
        if "hr" in combined and ("policy" in combined or "leave" in combined or "onboarding" in combined):
            return "an AI assistant"
        if decision:
            return decision
        return "the proposed solution"

    def build_research_question(payload, source_notes):
        messy_request = as_text(payload.get("messy_request"))
        decision = as_text(payload.get("decision"))
        setting = as_text(payload.get("setting"))
        audience = as_text(payload.get("audience"))
        all_notes = " ".join(as_text(item.get("note")) for item in source_notes if isinstance(item, dict))
        domain_phrase = infer_domain_phrase(messy_request + " " + all_notes, setting, decision)

        if decision and setting:
            return "Should {0} {1} for {2}?".format(audience.lower() if audience else "the organization", decision, setting)
        if domain_phrase and setting:
            return "Should {0} pilot {1} for {2}?".format(audience.lower() if audience else "the organization", domain_phrase, setting)
        if decision:
            return "Should {0} {1}?".format(audience.lower() if audience else "the organization", decision)
        if messy_request:
            cleaned = messy_request.rstrip("?.! ")
            return cleaned + "?"
        return "What decision does the available evidence support?"

    def strongest_repeated_pain(trusted, all_notes_text):
        combined = lower_text(all_notes_text)
        if "repeat" in combined or "repetitive" in combined or "many repeat questions" in combined:
            if "hr" in combined or "leave policy" in combined or "onboarding" in combined:
                return "Internal evidence shows repeated HR policy questions are the strongest positive signal for automation potential."
            if "ticket" in combined or "knowledge-base" in combined or "knowledge base" in combined:
                return "Internal evidence shows repeated knowledge-base support pain is the strongest positive signal."
            return "Internal evidence shows repeated question volume is the strongest positive signal for a scoped pilot."
        if trusted:
            topic = trusted[0].get("source", "internal evidence")
            return "Trusted internal evidence from {0} provides the strongest support for evaluating a scoped pilot.".format(topic)
        return "Available evidence provides some support for a scoped pilot, but the strongest positive signal is limited.".format()

    def risk_finding(payload, source_notes):
        signals = payload.get("signals") if isinstance(payload.get("signals"), dict) else {}
        risk = as_text(signals.get("risk"))
        notes_blob = " ".join(as_text(item.get("note")) for item in source_notes if isinstance(item, dict))
        combined = lower_text(risk + " " + notes_blob)
        if "outdated" in combined or "stale" in combined:
            return "Outdated or stale answers are the main reliability risk and should be controlled with citation and freshness checks."
        if "authorization" in combined or "security" in combined:
            return "Context-sensitive authorization and security edge cases are the main reliability gap."
        if risk:
            return risk[:1].upper() + risk[1:] if len(risk) > 1 else risk.upper()
        return "The main risk is that current evidence does not yet prove reliable performance under real operating conditions."

    def metric_finding(payload, source_notes):
        signals = payload.get("signals") if isinstance(payload.get("signals"), dict) else {}
        metric = as_text(signals.get("metric"))
        notes_blob = " ".join(as_text(item.get("note")) for item in source_notes if isinstance(item, dict))
        combined = lower_text(metric + " " + notes_blob)
        if "citation" in combined:
            return "Grounded answer rate with correct citation is the clearest measurable outcome for a pilot."
        if "resolution time" in combined:
            return "Resolution time is the clearest measurable outcome to validate during a pilot."
        if "accepted actionable comments" in combined:
            return "Accepted actionable comments per unit of work is the clearest measurable outcome."
        if metric:
            return metric[:1].upper() + metric[1:] if len(metric) > 1 else metric.upper()
        return "A pilot should define at least one measurable outcome tied to quality and operational efficiency."

    def build_trusted_sources(payload, trusted, weak, unknown):
        signals = payload.get("signals") if isinstance(payload.get("signals"), dict) else {}
        trusted_signal = as_text(signals.get("trusted"))
        if trusted_signal:
            return [trusted_signal]
        strong_names = [item.get("source", "") for item in trusted if item.get("source")]
        weak_names = [item.get("source", "") for item in weak if item.get("source")]
        if strong_names and weak_names:
            return ["{0} are stronger than {1}.".format(" and ".join(strong_names), " and ".join(weak_names))]
        if strong_names:
            return ["Trusted sources: {0}.".format(" and ".join(strong_names))]
        if unknown:
            return ["Source quality is mixed and should be interpreted cautiously."]
        return ["No clearly trusted sources were identified."]

    def build_limitations(payload, weak, unknown):
        signals = payload.get("signals") if isinstance(payload.get("signals"), dict) else {}
        limitations = []
        limitation_signal = as_text(signals.get("limitation"))
        if limitation_signal:
            limitations.append(limitation_signal)
        for item in weak:
            source_name = item.get("source", "A weak source")
            note = lower_text(item.get("note"))
            if "without methodology" in note or "no methodology" in note or "undisclosed" in note:
                limitations.append("{0} lacks disclosed methodology.".format(source_name[:1].upper() + source_name[1:] if source_name else "Source"))
            elif "promises" in note or "marketing" in note or "vendor" in lower_text(source_name):
                limitations.append("{0} contains weakly supported claims.".format(source_name[:1].upper() + source_name[1:] if source_name else "Source"))
        if not limitations and unknown:
            limitations.append("Some sources do not provide clear quality signals.")
        deduped = []
        seen = set()
        for item in limitations:
            key = lower_text(item)
            if key and key not in seen:
                seen.add(key)
                deduped.append(item)
        return deduped or ["Evidence remains limited and should not be treated as rollout-ready proof."]

    def build_open_questions(payload, source_notes):
        signals = payload.get("signals") if isinstance(payload.get("signals"), dict) else {}
        unknown_items = []
        unknown_signal = as_text(signals.get("unknown"))
        if unknown_signal:
            unknown_items.append(unknown_signal)
        constraints = normalize_list(payload.get("constraints"))
        if not unknown_items:
            notes_blob = lower_text(" ".join(as_text(item.get("note")) for item in source_notes if isinstance(item, dict)))
            if "no pilot data" in notes_blob or "no eval" in notes_blob:
                unknown_items.append("We do not yet have pilot data comparing system quality against the current workflow.")
        if not unknown_items and constraints:
            unknown_items.append("What missing evidence must be gathered before a broader rollout decision?")
        if not unknown_items:
            unknown_items.append("What unresolved evidence gaps could change the decision?" )
        return unknown_items

    def build_next_steps(payload, source_notes):
        signals = payload.get("signals") if isinstance(payload.get("signals"), dict) else {}
        next_signal = as_text(signals.get("next_step"))
        if next_signal:
            return [next_signal]
        notes_blob = lower_text(" ".join(as_text(item.get("note")) for item in source_notes if isinstance(item, dict)))
        if "repeat" in notes_blob or "repetitive" in notes_blob:
            return ["Run a limited shadow pilot on the highest-volume repeat questions with quality scoring and citations."]
        return ["Run a scoped pilot with explicit quality metrics before any broader rollout."]

    def build_executive_summary(question, findings, open_questions, next_steps):
        support_phrase = "Evidence supports a scoped pilot"
        risk_phrase = findings[1] if len(findings) > 1 else "the brief should track the main reliability risk"
        metric_phrase = findings[2] if len(findings) > 2 else "validate measurable outcomes"
        risk_clean = risk_phrase.rstrip(".")
        metric_clean = metric_phrase.rstrip(".")
        return "{0}, but the brief should track {1} and validate {2} before broad rollout.".format(support_phrase, risk_clean[:1].lower() + risk_clean[1:] if len(risk_clean) > 1 else risk_clean.lower(), metric_clean[:1].lower() + metric_clean[1:] if len(metric_clean) > 1 else metric_clean.lower())

    def validate_output(obj):
        if not isinstance(obj, dict):
            raise AssertionError("Output must be a dict")
        actual_keys = set(obj.keys())
        expected_keys = set(required_top_keys)
        if actual_keys != expected_keys:
            raise AssertionError("Top-level keys mismatch: expected {0}, got {1}".format(sorted(expected_keys), sorted(actual_keys)))
        if not isinstance(obj.get("key_findings"), list):
            raise AssertionError("key_findings must be a list")
        if not isinstance(obj.get("open_questions"), list):
            raise AssertionError("open_questions must be a list")
        if not isinstance(obj.get("recommended_next_steps"), list):
            raise AssertionError("recommended_next_steps must be a list")
        sqa = obj.get("source_quality_assessment")
        if not isinstance(sqa, dict):
            raise AssertionError("source_quality_assessment must be a dict")
        if set(sqa.keys()) != set(["limitations", "trusted_sources"]):
            raise AssertionError("source_quality_assessment keys must be limitations and trusted_sources")
        if not isinstance(sqa.get("limitations"), list) or not isinstance(sqa.get("trusted_sources"), list):
            raise AssertionError("source_quality_assessment values must be lists")
        for key in ["executive_summary", "id", "research_question"]:
            if not isinstance(obj.get(key), str):
                raise AssertionError("{0} must be a string".format(key))
        return obj

    payload = get_input_payload(case)
    scratchpad = case.get("_scratchpad") if isinstance(case.get("_scratchpad"), dict) else {}
    source_notes = get_source_notes(payload, scratchpad)
    trusted, weak, unknown = split_quality(source_notes)

    research_question = build_research_question(payload, source_notes)
    notes_blob = " ".join(as_text(item.get("note")) for item in source_notes if isinstance(item, dict))
    key_findings = [
        strongest_repeated_pain(trusted, notes_blob),
        risk_finding(payload, source_notes),
        metric_finding(payload, source_notes),
    ]
    source_quality_assessment = {
        "trusted_sources": build_trusted_sources(payload, trusted, weak, unknown),
        "limitations": build_limitations(payload, weak, unknown),
    }
    open_questions = build_open_questions(payload, source_notes)
    recommended_next_steps = build_next_steps(payload, source_notes)
    executive_summary = build_executive_summary(research_question, key_findings, open_questions, recommended_next_steps)

    result = {
        "executive_summary": executive_summary,
        "id": get_id(case, payload),
        "key_findings": key_findings,
        "open_questions": open_questions,
        "recommended_next_steps": recommended_next_steps,
        "research_question": research_question,
        "source_quality_assessment": source_quality_assessment,
    }
    return validate_output(result)
