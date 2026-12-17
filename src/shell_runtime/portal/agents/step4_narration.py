"""LLM-first Step 4 prose; numeric estimates remain owned by Python."""

from copy import deepcopy
import json
import logging
import time

from portal.gemini_service import call_gemini_json, get_gemini_api_key, get_openai_api_key

logger = logging.getLogger(__name__)
VERSION = "step4-llm-first-v1"
FALLBACK_RETRY_SECONDS = 300


def is_current(payload):
    meta = payload.get("step4_generation") or {}
    if meta.get("user_expectation"):
        return True
    return meta.get("version") == VERSION and (
        meta.get("source") in {"llm", "no_evidence"}
        or time.time() - meta.get("generated_at", 0) < FALLBACK_RETRY_SECONDS
    )


def _llm_json(prompt, deeper=False):
    instruction = (
        "Generate proposed remediation scenarios using only the supplied evidence. "
        "Return complete JSON. Never invent observations, causal findings or quantified benefits."
    )
    from narration import active_agent

    if active_agent.get() is not None:
        candidate = call_gemini_json(prompt, system_instruction=instruction)
        if _valid(candidate, deeper=deeper):
            return candidate, candidate.get("_llm_provider", "Hosted LLM")
        return None, None
    if get_gemini_api_key():
        candidate = call_gemini_json(
            prompt, system_instruction=instruction, max_models=1,
            timeout_ms=45000, allow_openai_fallback=False,
        )
        if _valid(candidate, deeper=deeper):
            return candidate, candidate.get("_llm_provider", "Google Gemini")
    key = get_openai_api_key()
    if key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=key, timeout=45.0, max_retries=2)
            response = client.chat.completions.create(
                model="gpt-4o-mini", temperature=0.2, max_tokens=2600 if deeper else 2000,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": instruction},
                          {"role": "user", "content": prompt}],
            )
            candidate = json.loads(response.choices[0].message.content)
            if _valid(candidate, deeper=deeper):
                return candidate, "OpenAI gpt-4o-mini"
        except Exception as exc:
            logger.warning("Step 4 OpenAI narration unavailable (%s)", type(exc).__name__)
    return None, None


def _valid(candidate, deeper=False):
    if not isinstance(candidate, dict):
        return False
    scenarios = candidate.get("scenarios")
    if not isinstance(scenarios, list) or len(scenarios) != 3:
        return False
    if {s.get("level") for s in scenarios if isinstance(s, dict)} != {"L1", "L2", "L3"}:
        return False
    min_bullets = 3
    max_bullets = 5 if deeper else 3
    max_words = 95 if deeper else 65
    for scenario in scenarios:
        for key in ("title", "owner", "horizon", "effort_cost", "timeline"):
            value = scenario.get(key)
            if not isinstance(value, str) or not value.strip() or len(value.split()) > 35:
                return False
        bullets = scenario.get("bullets")
        if not isinstance(bullets, list) or not (min_bullets <= len(bullets) <= max_bullets):
            return False
        if any(not isinstance(b, str) or not 8 <= len(b.split()) <= max_words for b in bullets):
            return False
    return True


def narrate_step4(payload, code, telemetry, narrator=None, user_expectation=None, deeper=False):
    """Replace prose atomically, preserving recovery, selection and evidence."""
    result = deepcopy(payload)
    base = result.get("agentic_remediation_scenarios") or []
    drivers = result.get("agentic_interpret_drivers") or []
    expectation_str = str(user_expectation or "").strip()
    metadata = {
        "version": VERSION,
        "generated_at": time.time(),
        "source": "no_evidence",
        "provider": None,
        "user_expectation": expectation_str or None,
        "deeper": bool(deeper),
    }
    if not base or not drivers:
        result["step4_generation"] = metadata
        return result
    context = {
        "solution_code": code,
        "target_metric": telemetry.get("meta", {}).get("name", code),
        "observed": telemetry.get("observed_val"),
        "proposed_target": telemetry.get("target_thresh"),
        "unit": telemetry.get("unit_str"),
        "verified_drivers": [{"name": d.get("name"), "impact": d.get("impact_badge")}
                             for d in drivers[:3]],
    }
    if expectation_str:
        context["user_expectation"] = expectation_str

    depth_directive = (
        "DEPTH DIRECTIVE: The user explicitly requested DEEPER, more detailed Step 4 recommendations. "
        "Provide 4-5 rich, step-by-step operational action bullets per scenario (30-80 words each), "
        "specifying exact diagnostic checks, operational execution steps, cross-team owner handoffs, and measurable KPI guardrails. "
        if deeper
        else "Each scenario needs exactly three substantive action bullets, normally 20-45 words each, maximum 65. "
    )
    expectation_directive = (
        f"USER EXPECTATION DIRECTIVE: Tailor every scenario specifically to satisfy this user expectation: "
        f"\"{expectation_str}\". Stay strictly grounded in the verified drivers and supplied telemetry. "
        if expectation_str
        else ""
    )
    prompt = (
        "Create three distinct Step 4 remediation scenarios for this selected dashboard only. "
        "L1 is a tactical investigation or controlled trial; L2 is coordinated operational improvement; "
        "L3 is longer-term process or system improvement. Use the supplied driver names and metric "
        "to explain specifically what to check, propose doing, and monitor. Do not use generic supply-chain "
        "actions for a digital, fraud, payment or customer-service dashboard. No template scenario text is supplied. "
        + depth_directive
        + expectation_directive
        + "Treat actions, owners, effort and timelines as proposals requiring validation, not observed facts. "
        "Do not infer causal direction from importance or invent supplier/city/facility names, thresholds, "
        "existing contracts, installed technology, financial savings, feasibility percentages or recovery values. "
        "Missing operational details must be investigated, not asserted. Do not include monetary claims. "
        "Python calculates recovery estimates and chooses the highlighted level separately; do not change them. "
        "Return {\"scenarios\":[{\"level\":\"L1\",\"title\":\"...\",\"owner\":\"suggested role\","
        "\"horizon\":\"Tactical (proposed period)\",\"bullets\":[\"...\",\"...\",\"...\"],"
        "\"effort_cost\":\"qualitative effort, subject to validation\",\"timeline\":\"proposed implementation period\"},"
        "{same fields for L2},{same fields for L3}]}.\nEVIDENCE:\n"
        + json.dumps(context, ensure_ascii=False)
    )
    try:
        if narrator is not None:
            candidate, provider = narrator(prompt)
        else:
            candidate, provider = _llm_json(prompt, deeper=bool(deeper))
    except Exception as exc:
        logger.warning("Step 4 narration unavailable (%s)", type(exc).__name__)
        candidate, provider = None, None
    valid = _valid(candidate, deeper=bool(deeper))
    metadata.update(source="llm" if valid else "template", provider=provider if valid else None)
    by_level = {s["level"]: s for s in candidate["scenarios"]} if valid else {}
    top_driver_name = (drivers[0].get("name") if isinstance(drivers[0], dict) else "") or code
    for scenario in base:
        scenario["generation_source"] = metadata["source"]
        if valid:
            generated = by_level[scenario["level"]]
            for key in ("title", "owner", "horizon", "bullets"):
                scenario[key] = generated[key]
            trade = scenario.setdefault("trade_offs", {})
            for key in ("effort_cost", "timeline"):
                trade[key] = generated[key]
        elif expectation_str or deeper:
            # Grounded fallback enrichment so Step 4 visibly reflects the user's expectation even offline
            bullets = list(scenario.get("bullets") or [])
            lvl = scenario.get("level", "L1")
            deep_note = (
                f"Targeted {lvl} Action ({top_driver_name}): Audit operational telemetry specifically for "
                f"'{expectation_str or 'requested deeper execution steps'}', define owner sign-off checkpoints, "
                f"and monitor KPI variance daily before full rollout."
            )
            if deep_note not in bullets:
                bullets.append(deep_note)
            scenario["bullets"] = bullets
        scenario.setdefault("trade_offs", {})["confidence"] = "Requires validation"
    result["step4_generation"] = metadata
    exp_prefix = f"Refined per user expectation ('{expectation_str}'). " if expectation_str else ""
    result.setdefault("step_info", {})["step4_sub"] = (
        exp_prefix
        + (
            "AI-generated proposed actions grounded in the selected dashboard's verified drivers. "
            if valid
            else "Template fallback: LLM scenario generation was unavailable or unusable. "
        )
        + "Recovery figures are heuristic estimates, not validated outcomes; proposed effort and timelines require validation."
    )
    return result
