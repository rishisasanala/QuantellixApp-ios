"""
Standalone 3-Tier Solution Readiness Gate for Agent 1.
Evaluates uploaded/merged datasets against the 37 solutions (E1-E10, F1-F12, S1-S5, G1-G10)
and classifies each into:
  - ready   (Green):  Native target + >=2 business/stage drivers + >=60% driver coverage -> Auto-run
  - partial (Yellow): Backup/derived target OR 35%-59% coverage -> Ask user before proceeding
  - blocked (Red):    Missing/constant target OR <2 drivers OR <35% coverage -> Auto-skip
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

# Canonical Order Fulfillment native outcome column names (normalized)
_FULFILLMENT_NATIVE_OUTCOMES: Dict[str, Set[str]] = {
    "F1": {"s1_order_acceptance_outcome", "order_acceptance_outcome"},
    "F2": {"s2_order_validation_outcome", "order_validation_outcome"},
    "F3": {"s3_payment_verification_outcome", "payment_verification_outcome"},
    "F4": {"s4_inventory_allocation_outcome", "inventory_allocation_outcome"},
    "F5": {"s5_inventory_reservation_outcome", "inventory_reservation_outcome"},
    "F6": {
        "s6a_picking_outcome",
        "s6a_picking_outcome_proxy_from_s6_warehouse_timeliness",
        "s6_warehouse_fulfillment_timeliness_outcome",
    },
    "F7": {"s6b_packing_outcome"},
    "F8": {"quality_inspection_outcome"},
    "F9": {"s7_dispatch_timeliness_outcome"},
    "F10": {"s8_transit_timeliness_outcome"},
    "F11": {"s9_eta_accuracy_outcome"},
    "F12": {"s10_delivery_completion_outcome"},
}


_SOLUTION_PREFIX_RE = re.compile(r"^(?:e(?:10|[1-9])|f(?:1[0-2]|[1-9])|s(?:10|[1-9])|g(?:10|[1-9]))_")


def _norm(name: str) -> str:
    bare = name.split("__")[-1] if "__" in name else name
    cleaned = re.sub(r"[^a-z0-9]+", "_", bare.strip().lower()).strip("_")
    return _SOLUTION_PREFIX_RE.sub("", cleaned)


def _module_for_code(code: str) -> str:
    cu = code.upper()
    if cu.startswith("G"):
        return "Get Order"
    if cu.startswith("E"):
        return "Execute Order"
    if cu.startswith("F"):
        return "Order Fulfillment"
    if cu.startswith("S"):
        return "Service Order"
    return "Other"


def _load_registry_bundle() -> Dict[str, Any]:
    reg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions_registry.json")
    if os.path.exists(reg_path):
        with open(reg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"solutions": {}, "stage_feature_hints": {}}


def _load_solutions_registry() -> Dict[str, Dict[str, Any]]:
    try:
        from portal.sxi_engine import ORDER_EXECUTION_SOLUTIONS
        return ORDER_EXECUTION_SOLUTIONS
    except ImportError:
        return _load_registry_bundle().get("solutions", {})


def _load_stage_hints() -> Dict[str, List[str]]:
    try:
        from portal.dataset_validator import STAGE_FEATURE_HINTS
        return STAGE_FEATURE_HINTS
    except ImportError:
        return _load_registry_bundle().get("stage_feature_hints", {})


def _resolve_target_standalone(df: pd.DataFrame, cfg: Dict[str, Any]) -> Tuple[Optional[str], Optional[pd.Series]]:
    """Fallback target resolver when portal.sxi_engine is not present."""
    df_cols = [c for c in df.columns if not c.startswith("_")]
    code_l = str(cfg.get("code", "")).strip().lower()
    candidates = [cfg.get("target_column", "")] + list(cfg.get("target_aliases", []))
    if code_l:
        candidates.extend([f"{code_l}_target", f"{code_l}_outcome", f"{code_l}_kpi"])
    for cand in candidates:
        if not cand:
            continue
        hit = _find_col(cand, df_cols)
        if hit is not None:
            s = df[hit]
            if s.nunique(dropna=True) > 1:
                return hit, s
    return None, None


def get_available_solutions() -> List[Dict[str, str]]:
    """Return all 37 solutions with code, name, stage, and module for UI selection."""
    sols = _load_solutions_registry()
    out: List[Dict[str, str]] = []
    for code, cfg in sols.items():
        out.append({
            "code": code.upper(),
            "raw_code": code,
            "name": cfg.get("name", code.upper()),
            "stage": cfg.get("stage", ""),
            "module": _module_for_code(code),
        })
    return out


def _find_col(target: str, df_cols: List[str], allow_substring: bool = False) -> Optional[str]:
    t_norm = _norm(target)
    for c in df_cols:
        if c == target:
            return c
    for c in df_cols:
        if _norm(c) == t_norm:
            return c
    if allow_substring and len(t_norm) >= 6:
        for c in df_cols:
            if t_norm in _norm(c):
                return c
    return None


def evaluate_solution_readiness(
    df: pd.DataFrame,
    selected_codes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate 3-tier readiness for selected solutions (or all 37 if None).
    Supports both Omni-Channel drivers (actionable + context) and native
    stage drivers (STAGE_FEATURE_HINTS).
    """
    try:
        from portal.sxi_engine import resolve_target_column
    except ImportError:
        resolve_target_column = None

    sols = _load_solutions_registry()
    stage_hints_map = _load_stage_hints()

    if selected_codes:
        norm_sel = [c.strip().lower() for c in selected_codes if c.strip()]
        target_codes = [c for c in norm_sel if c in sols]
    else:
        target_codes = list(sols.keys())

    df_cols = [c for c in df.columns if not c.startswith("_")]
    results: List[Dict[str, Any]] = []
    counts = {"ready": 0, "partial": 0, "blocked": 0}

    for code in target_codes:
        cfg = sols[code]
        code_upper = code.upper()
        name = cfg.get("name", code_upper)
        module = _module_for_code(code)
        target_col = cfg.get("target_column", "")
        actionable = list(cfg.get("actionable_drivers", []))
        context = list(cfg.get("context_drivers", []))
        stage_hints = list(stage_hints_map.get(code_upper, []))

        # 1. Prefer literal native target (target_column, <CODE>_target/outcome/kpi, or canonical module outcome)
        native_col = _find_col(target_col, df_cols)
        if not native_col:
            for gen in (f"{code.lower()}_target", f"{code.lower()}_outcome", f"{code.lower()}_kpi"):
                for c in df_cols:
                    bare_c = re.sub(r"[^a-z0-9]+", "_", (c.split("__")[-1] if "__" in c else c).strip().lower()).strip("_")
                    if bare_c == gen:
                        native_col = c
                        break
                if native_col:
                    break
        if not native_col and code_upper in _FULFILLMENT_NATIVE_OUTCOMES:
            for cand_norm in _FULFILLMENT_NATIVE_OUTCOMES[code_upper]:
                hit = _find_col(cand_norm, df_cols)
                if hit:
                    native_col = hit
                    break

        resolved_target, y_target = (None, None)
        if native_col is not None:
            s_nat = df[native_col]
            is_valid_nat = (
                s_nat.nunique(dropna=True) > 1 and float(s_nat.std() or 0) > 0
                if pd.api.types.is_numeric_dtype(s_nat)
                else s_nat.nunique(dropna=True) > 1
            )
            if is_valid_nat:
                resolved_target, y_target = native_col, s_nat

        if resolved_target is None:
            if resolve_target_column is not None:
                resolved_target, y_target = resolve_target_column(df, cfg, allow_synthetic_fallback=False)
            else:
                resolved_target, y_target = _resolve_target_standalone(df, cfg)

        target_found = bool(resolved_target is not None and y_target is not None)
        target_valid = False
        if target_found and len(y_target) > 0:
            if pd.api.types.is_numeric_dtype(y_target):
                target_valid = bool(y_target.nunique(dropna=True) > 1 and float(y_target.std() or 0) > 0)
            else:
                target_valid = bool(y_target.nunique(dropna=True) > 1)

        literally_in_df = bool(
            target_found and resolved_target and _find_col(resolved_target, df_cols) is not None
        )
        res_norm = _norm(resolved_target) if resolved_target else ""
        res_bare = re.sub(r"[^a-z0-9]+", "_", (resolved_target.split("__")[-1] if "__" in resolved_target else resolved_target).strip().lower()).strip("_") if resolved_target else ""
        is_native_target = bool(
            literally_in_df and (
                res_norm == _norm(target_col)
                or res_norm in {_norm(x) for x in _FULFILLMENT_NATIVE_OUTCOMES.get(code_upper, set())}
                or res_bare in (f"{code.lower()}_target", f"{code.lower()}_outcome", f"{code.lower()}_kpi")
            )
        )
        target_source = (
            "native" if is_native_target else ("backup" if literally_in_df else ("derived" if target_found else "missing"))
        )

        # 2. Match Omni-Channel drivers (actionable + context) AND Stage Feature Hints
        matched_actionable: List[str] = []
        missing_actionable: List[str] = []
        for d in actionable:
            found = _find_col(d, df_cols)
            if found and found != resolved_target:
                if found not in matched_actionable:
                    matched_actionable.append(found)
            else:
                missing_actionable.append(d)

        matched_context: List[str] = []
        for d in context:
            found = _find_col(d, df_cols)
            if found and found != resolved_target and found not in matched_context:
                matched_context.append(found)

        matched_stage: List[str] = []
        missing_stage: List[str] = []
        for d in stage_hints:
            found = _find_col(d, df_cols, allow_substring=True)
            if found and found != resolved_target:
                if found not in matched_stage:
                    matched_stage.append(found)
            else:
                missing_stage.append(d)

        total_act = len(actionable)
        total_ctx = len(context)
        total_expected = total_act + total_ctx
        total_matched = len(matched_actionable) + len(matched_context)

        actionable_pct = round((len(matched_actionable) / total_act) * 100.0, 1) if total_act > 0 else 100.0
        omni_pct = round((total_matched / total_expected) * 100.0, 1) if total_expected > 0 else 0.0
        stage_pct = round((len(matched_stage) / len(stage_hints)) * 100.0, 1) if stage_hints else 0.0

        # Use the best schema coverage (Omni-Channel vs Native Stage Hints)
        using_stage_schema = stage_pct > omni_pct and len(matched_stage) >= 2
        driver_pct = max(omni_pct, stage_pct)

        # 3. 3-Tier Traffic Light Gate
        min_act_required = 2 if total_act >= 2 else total_act
        has_enough_core_drivers = (len(matched_actionable) >= min_act_required) or (len(matched_stage) >= 2)
        core_pct_ok = (actionable_pct >= 50.0) or (stage_pct >= 60.0)

        if not target_found:
            tier = "blocked"
            action = "Auto-Skipped"
            reason = f"Missing target column '{target_col}' (and no valid backup column found)."
        elif not target_valid:
            tier = "blocked"
            action = "Auto-Skipped"
            reason = f"Target column '{resolved_target}' has only 1 unique value (no variation to analyze)."
        elif (not has_enough_core_drivers) or driver_pct < 35.0:
            tier = "blocked"
            action = "Auto-Skipped"
            missing_preview = missing_stage[:4] if using_stage_schema else missing_actionable[:4]
            reason = (
                f"Not enough key business drivers ({driver_pct}% coverage). "
                f"Missing: {', '.join(missing_preview)}."
            )
        elif (not is_native_target) or driver_pct < 60.0 or (not core_pct_ok):
            tier = "partial"
            action = "Ask User"
            notes = []
            if not literally_in_df:
                notes.append(f"target '{target_col}' is not literally in your file (estimated from other columns)")
            elif not is_native_target:
                notes.append(f"using backup column '{resolved_target}' instead of '{target_col}'")
            if driver_pct < 60.0 or not core_pct_ok:
                notes.append(f"{driver_pct}% driver coverage")
            reason = "Partial data: " + "; ".join(notes) + ". Confirm whether to run or skip."
        else:
            tier = "ready"
            action = "Auto-Run"
            schema_note = "native stage drivers" if using_stage_schema else "full drivers"
            reason = f"Full native data found ('{resolved_target}', {driver_pct}% {schema_note})."

        counts[tier] += 1
        results.append({
            "code": code_upper,
            "name": name,
            "module": module,
            "tier": tier,
            "action": action,
            "target_column": target_col,
            "resolved_target": resolved_target,
            "is_native_target": is_native_target,
            "target_source": target_source,
            "driver_coverage_pct": driver_pct,
            "actionable_coverage_pct": actionable_pct,
            "matched_actionable_count": len(matched_stage) if using_stage_schema else len(matched_actionable),
            "total_actionable_count": len(stage_hints) if using_stage_schema else total_act,
            "matched_context_count": len(matched_context),
            "total_context_count": total_ctx,
            "missing_actionable": (missing_stage if using_stage_schema else missing_actionable)[:6],
            "reason": reason,
        })

    return {
        "total_checked": len(results),
        "counts": counts,
        "solutions": results,
    }
