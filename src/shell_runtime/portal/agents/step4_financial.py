"""Align Step 4 financial statements with the selected Step 1 evidence."""

from copy import deepcopy
import re


SUPPORTED_CODES = frozenset({"E4", "F4", "S1", "G1", "G2", "G3"})

# Scenario prose may come from an older pickle or the LLM. Do not allow
# monetary forecasts, financial attribution, or unsupported cost claims to
# bypass the validated financial context shown in Step 1.
_UNSUPPORTED_FINANCIAL = re.compile(
    r"[$€£₹¥]|\b(?:usd|eur|gbp|cad|aud|jpy|sgd)\s*\d|"
    r"\b\d[\d,.]*\s*(?:[kmb](?:\s*(?:usd|eur|gbp))?|usd|eur|gbp|cad|aud|jpy|sgd|dollars?|million|billion)\b|"
    r"\b(?:financial exposure|financial impact|cost of inaction|revenue at risk|"
    r"revenue loss|lost revenue|financial loss|net loss|financial recovery|"
    r"return on investment|roi|savings?|payback|capex|no cost|zero cost|financial attribution|"
    r"financial benefit|monetary benefit|monetary impact|profit impact|margin impact)\b",
    re.IGNORECASE,
)


def _safe_text(value):
    return isinstance(value, str) and not _UNSUPPORTED_FINANCIAL.search(value)


def _extract_driver_pcts(drivers):
    pcts = []
    for drv in drivers or []:
        if not isinstance(drv, dict):
            continue
        raw = drv.get("pct")
        if raw is None:
            m = re.search(r"([\d.]+)\s*%", str(drv.get("impact_badge") or drv.get("share") or ""))
            if m:
                raw = m.group(1)
        try:
            val = float(raw)
            if val > 0:
                pcts.append(val)
        except (TypeError, ValueError):
            continue
    return pcts


def _compute_kpi_recovery(level, delta_val, unit_str, driver_pcts):
    if not delta_val or not driver_pcts:
        return None
    d1 = driver_pcts[0] if len(driver_pcts) > 0 else 0.0
    d2 = driver_pcts[1] if len(driver_pcts) > 1 else 0.0
    d3 = driver_pcts[2] if len(driver_pcts) > 2 else 0.0
    lvl = str(level or "").upper()
    if lvl == "L1":
        val = round(abs(delta_val) * (d1 / 100.0) * 0.45, 1)
        tag = "Quick-Win Recovery"
    elif lvl == "L2":
        val = round(abs(delta_val) * ((d1 + d2) / 100.0) * 0.72, 1)
        tag = "Core Recovery"
    else:
        val = round(abs(delta_val) * ((d1 + d2 + d3) / 100.0) * 0.90, 1)
        tag = "Structural Recovery"
    if val <= 0:
        return None
    unit = (unit_str or "").strip()
    return f"+{val:.1f} {unit} {tag}".strip()


def align_step4_financial(code, step1_report, scenarios, drivers=None, telemetry=None):
    """Return a Step 4 summary and non-mutating scenario copy for six solutions.

    Associated order value and revenue are reported with their original meaning;
    neither is a recovery estimate or measured loss. Monetary scenario claims
    without evidence are removed rather than converted into invented forecasts.
    """
    if str(code).upper() not in SUPPORTED_CODES:
        return None
    financial = (step1_report or {}).get("financial") or {}
    kind = financial.get("kind")
    value = financial.get("value")
    if kind == "recorded_revenue_by_currency" and financial.get("groups"):
        summary = "Recorded revenue is shown by currency in Step 1; recovery and loss are not modeled."
    elif kind in {"late_order_value", "adverse_order_value", "target_miss_order_value"} and value is not None:
        label = financial.get("label", "Associated order value")
        summary = f"{label}: {financial.get('display', 'Unavailable')}. This is not measured loss or recovery."
    elif value is not None and kind is None:
        summary = f"Recorded financial impact: {financial.get('display', 'Unavailable')}. Scenario recovery is not modeled."
    else:
        summary = "Measured financial impact and scenario recovery are unavailable from the dataset."

    driver_pcts = _extract_driver_pcts(drivers)
    delta_val = 0.0
    unit_str = ""
    if isinstance(telemetry, dict):
        try:
            delta_val = float(telemetry.get("delta_val") or 0.0)
        except (TypeError, ValueError):
            delta_val = 0.0
        unit_str = str(telemetry.get("unit_str") or "")

    aligned = []
    for original in scenarios or []:
        if not isinstance(original, dict):
            continue
        sc = deepcopy(original)
        if not _safe_text(sc.get("title", "")):
            continue
        for key in ("owner", "horizon"):
            if not _safe_text(sc.get(key, "")):
                sc[key] = "Not available"
        sc["bullets"] = [bullet for bullet in sc.get("bullets", []) if _safe_text(bullet)]
        trade = sc.get("trade_offs") if isinstance(sc.get("trade_offs"), dict) else {}
        existing_rec = str(trade.get("recovery") or "").strip()
        if existing_rec and existing_rec.lower() != "not modeled" and _safe_text(existing_rec):
            trade["recovery"] = existing_rec
        else:
            modeled_rec = _compute_kpi_recovery(sc.get("level"), delta_val, unit_str, driver_pcts)
            trade["recovery"] = modeled_rec if modeled_rec else "Not modeled"
        existing_eff = str(trade.get("effort_cost") or "").strip()
        if existing_eff and existing_eff.lower() != "not estimated" and _safe_text(existing_eff):
            trade["effort_cost"] = existing_eff
        else:
            lvl_eff = {
                "L1": "Low (Policy & Process Alignment)",
                "L2": "Medium (System Calibration & Pipeline Tuning)",
                "L3": "High (Enterprise Digital Transformation)",
            }.get(str(sc.get("level") or "").upper())
            trade["effort_cost"] = lvl_eff if lvl_eff else "Not estimated"
        trade["confidence"] = "Requires validation"
        if not _safe_text(trade.get("timeline", "")):
            trade["timeline"] = "Not available"
        sc["trade_offs"] = trade
        aligned.append(sc)
    return {"summary": summary, "scenarios": aligned}
