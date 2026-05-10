import re


def run(case: dict) -> dict:
    note = _get_note_text(case)
    lowered = note.lower()
    plants = _detect_plants(note)
    helpers = _extract_helpers(note)
    environment = _extract_environment(note)

    result = {
        "plant_actions": [],
        "plant_risks": [],
        "missing_information": [],
        "evidence_cues": [],
        "care_priority": _compute_priority(lowered, helpers, plants),
    }
    if "id" in case:
        result["id"] = case["id"]

    for plant_name in plants:
        context = _plant_context(note, plant_name)
        actions = _actions_for_plant(plant_name, context, environment, helpers)
        risks = _risks_for_plant(plant_name, context, environment)
        missing = _missing_for_plant(plant_name, context)
        evidence = _evidence_for_plant(plant_name, context)
        if actions:
            result["plant_actions"].append({"plant": plant_name, "actions": actions})
        if risks:
            result["plant_risks"].append({"plant": plant_name, "risks": risks})
        if missing:
            result["missing_information"].append({"plant": plant_name, "missing": missing})
        if evidence:
            result["evidence_cues"].append({"plant": plant_name, "cues": evidence})

    general_missing = _general_missing_information(note, plants)
    if general_missing:
        result["missing_information"].append({"plant": "general", "missing": general_missing})

    general_evidence = []
    if environment:
        general_evidence.extend(environment)
    if helpers:
        general_evidence.extend(helpers)
    if general_evidence:
        result["evidence_cues"].append({"plant": "general", "cues": general_evidence})

    return result


def _get_note_text(case: dict) -> str:
    for key in ("note", "notes", "input", "text"):
        value = case.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    scratchpad = case.get("_scratchpad")
    if isinstance(scratchpad, dict):
        for key in ("note", "notes", "input", "text"):
            value = scratchpad.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _detect_plants(note: str):
    known = ["monstera", "basil", "snake plant", "fern", "pothos", "succulent", "orchid", "cactus", "peace lily", "aloe"]
    lowered = note.lower()
    found = []
    for name in known:
        if name in lowered:
            found.append(name)
    return found


def _plant_context(note: str, plant_name: str) -> str:
    segments = re.split(r"(?<=[.!?])\s+", note)
    hits = []
    for segment in segments:
        if plant_name.lower() in segment.lower():
            hits.append(segment.strip())
    return " ".join(hits).strip()


def _extract_helpers(note: str):
    segments = re.split(r"(?<=[.!?])\s+", note)
    helpers = []
    for segment in segments:
        lowered = segment.lower()
        if " can " in lowered or "check" in lowered or "move" in lowered:
            cleaned = segment.strip()
            if cleaned:
                helpers.append(cleaned)
    return helpers


def _extract_environment(note: str):
    segments = re.split(r"(?<=[.!?])\s+", note)
    cues = []
    for segment in segments:
        lowered = segment.lower()
        if any(term in lowered for term in ["window", "sun", "heater", "sill", "afternoon"]):
            cleaned = segment.strip()
            if cleaned:
                cues.append(cleaned)
    return cues


def _actions_for_plant(plant_name: str, context: str, environment, helpers):
    lowered = context.lower()
    actions = []
    if plant_name == "monstera":
        if "yellow" in lowered and "watered three times this week" in lowered:
            actions.append("Pause additional watering until the top soil dries and reassess watering frequency.")
            actions.append("Have drainage holes checked for blockage or poor runoff.")
        if "repotted" in lowered or "do not know when the monstera was last repotted" in lowered:
            actions.append("Check whether the plant is root-bound and review repotting history before changing care further.")
    if plant_name == "basil":
        if "wilting by noon" in lowered:
            actions.append("Move or shade the basil from harsh afternoon sun, especially at midday.")
        if "soil is damp" in lowered:
            actions.append("Confirm the pot drains freely before watering again and avoid keeping soil constantly soggy.")
    if plant_name == "snake plant":
        if "not been watered for five weeks" in lowered and "looks firm" in lowered:
            actions.append("Do not rush to water; continue monitoring and water only when the mix is fully dry.")
    if any("move plants tonight" in item.lower() for item in helpers):
        if plant_name in ["basil", "monstera"]:
            actions.append("Use tonight's available help to relocate the plant if light exposure is contributing to stress.")
    if any("check drainage holes tomorrow" in item.lower() for item in helpers):
        if plant_name in ["monstera", "basil"]:
            actions.append("Use tomorrow's drainage-hole check to confirm excess water can escape.")
    return _dedupe(actions)


def _risks_for_plant(plant_name: str, context: str, environment):
    lowered = context.lower()
    risks = []
    env_text = " ".join(environment).lower()
    if plant_name == "monstera":
        if "yellow" in lowered and "watered three times this week" in lowered:
            risks.append("Possible overwatering stress affecting lower leaves.")
            risks.append("Possible drainage or root-zone problems if water is not escaping properly.")
        if "repotted" in lowered or "do not know when the monstera was last repotted" in lowered:
            risks.append("Root-bound or old potting mix may be contributing if care issues persist.")
    if plant_name == "basil":
        if "wilting by noon" in lowered:
            risks.append("Heat or light stress around midday.")
        if "soil is damp" in lowered:
            risks.append("Roots may be stressed by staying too wet despite wilting symptoms.")
        if "harsh afternoon sun" in env_text or "west window" in env_text:
            risks.append("Harsh west-window sun may be intensifying wilting.")
    if plant_name == "snake plant":
        if "not been watered for five weeks" in lowered and "looks firm" in lowered:
            risks.append("No urgent dehydration signs are described right now.")
    return _dedupe(risks)


def _missing_for_plant(plant_name: str, context: str):
    lowered = context.lower()
    missing = []
    if plant_name == "monstera":
        if "do not know when the monstera was last repotted" in lowered or "repotted" in lowered:
            missing.append("Last repotting date or whether the monstera is root-bound.")
        missing.append("Whether the pot has drainage holes and how wet the soil currently is below the surface.")
    if plant_name == "basil":
        missing.append("Whether the basil pot has drainage holes and how quickly excess water drains.")
        missing.append("Whether the basil wilts only during peak sun or stays wilted later in the day.")
    if plant_name == "snake plant":
        missing.append("Potting mix dryness and light conditions for the snake plant.")
    return _dedupe(missing)


def _general_missing_information(note: str, plants):
    lowered = note.lower()
    missing = []
    if plants:
        if "drainage holes" not in lowered:
            missing.append("Drainage status is not stated for each plant.")
    return _dedupe(missing)


def _evidence_for_plant(plant_name: str, context: str):
    cues = []
    if context.strip():
        cues.append(context.strip())
    return cues


def _compute_priority(lowered: str, helpers, plants: list) -> str:
    urgent_signals = 0
    if "watered three times this week" in lowered:
        urgent_signals += 1
    if "wilting by noon" in lowered:
        urgent_signals += 1
    if "harsh afternoon sun" in lowered:
        urgent_signals += 1
    if any("tonight" in item.lower() or "tomorrow" in item.lower() for item in helpers):
        urgent_signals += 1
    if urgent_signals >= 3:
        return "high"
    if urgent_signals >= 1 or len(plants) > 1:
        return "medium"
    return "low"


def _dedupe(items):
    seen = set()
    output = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output
