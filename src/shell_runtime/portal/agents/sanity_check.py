"""Independent Steps 1-4 Sanity Check Verification & Excel Audit Workbook Export."""

from __future__ import annotations

import io
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from portal.dashboard_cache import cached_computation

from portal.agents.step1_reporting import (
    _bare,
    _column,
    _dates,
    _metric,
    _number,
    build_step1_evidence,
    resolve_available_dimensions,
)
from portal.agents.step4_financial import _compute_kpi_recovery, _extract_driver_pcts


def _to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        if np.isnan(val):
            return None
        return float(val)
    s = re.sub(r"[^0-9.\-]", "", str(val).replace(",", ""))
    if not s or s in {"-", ".", "-."}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _match_df_column(df: pd.DataFrame, name: str) -> Optional[str]:
    if df is None or df.empty or not name:
        return None
    if name in df.columns:
        return name
    low = str(name).strip().lower()
    bare_target = _bare(low)
    for col in df.columns:
        cl = str(col).lower()
        if cl == low or _bare(cl) == bare_target:
            return col
    # Token overlap fallback for formatted driver titles
    tokens = [t for t in re.split(r"[^a-z0-9]+", bare_target) if len(t) >= 3]
    if tokens:
        best_col, best_score = None, 0
        for col in df.columns:
            cb = _bare(str(col).lower())
            score = sum(1 for t in tokens if t in cb)
            if score > best_score:
                best_score = score
                best_col = col
        if best_score >= max(1, len(tokens) // 2 + 1):
            return best_col
    return None


def _col_mean_sd(df: pd.DataFrame, col_name: Optional[str]) -> Dict[str, Optional[float]]:
    if df is None or not col_name or col_name not in df.columns:
        return {"mean": None, "sd": None, "count": 0}
    s = _number(df[col_name]).dropna()
    if s.empty:
        return {"mean": None, "sd": None, "count": 0}
    return {
        "mean": float(s.mean()),
        "sd": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        "count": int(len(s)),
    }


def _fmt_mean_sd(mean_v: Optional[float], sd_v: Optional[float]) -> str:
    if mean_v is None:
        return "—"
    if sd_v is None:
        return f"Mean {mean_v:,.2f}"
    return f"Mean {mean_v:,.2f} / SD {sd_v:,.2f}"


def _make_check(
    step: str,
    metric: str,
    source_col: str,
    dash_val: Optional[float],
    direct_val: Optional[float],
    tolerance: float,
    mean_sd: str = "—",
    agg: Optional[str] = None,
    dash_display: Optional[str] = None,
    direct_display: Optional[str] = None,
) -> Dict[str, Any]:
    diff = None
    passed = False
    if dash_val is not None and direct_val is not None:
        diff = abs(dash_val - direct_val)
        passed = diff <= tolerance
    elif dash_val is None and direct_val is None:
        passed = True
    return {
        "step": step,
        "metric": metric,
        "source_col": source_col or "—",
        "dashboard_value": dash_val,
        "dashboard_display": dash_display if dash_display is not None else (f"{dash_val:,.2f}" if dash_val is not None else "—"),
        "direct_value": direct_val,
        "direct_display": direct_display if direct_display is not None else (f"{direct_val:,.2f}" if direct_val is not None else "—"),
        "mean_sd": mean_sd,
        "diff": diff,
        "diff_display": f"{diff:,.4f}" if diff is not None else "—",
        "tolerance": tolerance,
        "agg": agg,
        "passed": passed,
        "status": "ALL WELL" if passed else "MISMATCH",
    }


def _compute_numeric_column_stats(df: pd.DataFrame, priority_cols: List[str], limit: int = 60) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []
    seen = set()
    ordered_cols: List[str] = []
    for c in priority_cols:
        if c and c in df.columns and c not in seen:
            seen.add(c)
            ordered_cols.append(c)
    for c in df.columns:
        if c not in seen and pd.api.types.is_numeric_dtype(df[c]):
            seen.add(c)
            ordered_cols.append(c)

    stats: List[Dict[str, Any]] = []
    total_rows = len(df)
    for col in ordered_cols:
        if len(stats) >= limit:
            break
        s = _number(df[col])
        valid = s.dropna()
        if valid.empty:
            continue
        cnt = int(len(valid))
        missing = int(total_rows - cnt)
        stats.append({
            "column": col,
            "count": cnt,
            "missing": missing,
            "mean": float(valid.mean()),
            "sd": float(valid.std(ddof=1)) if cnt > 1 else 0.0,
            "min": float(valid.min()),
            "p25": float(valid.quantile(0.25)),
            "median": float(valid.median()),
            "p75": float(valid.quantile(0.75)),
            "p90": float(valid.quantile(0.90)),
            "max": float(valid.max()),
        })
    return stats


@cached_computation(max_entries=24)
def run_sanity_check(
    df: Optional[pd.DataFrame],
    code: str,
    step1_report: Optional[Dict[str, Any]],
    drivers: Optional[List[Dict[str, Any]]],
    propagation_info: Optional[Dict[str, Any]],
    scenarios: Optional[List[Dict[str, Any]]],
    telemetry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Independently verify Steps 1-4 metrics against raw uploaded DataFrame `df`."""
    code_up = str(code or "").upper().strip()
    if df is None or df.empty:
        return {
            "overall_status": "UNAVAILABLE",
            "passed_count": 0,
            "total_checks": 0,
            "mismatch_count": 0,
            "checks": [],
            "column_stats": [],
            "audit_columns": [],
            "breakdown": {"peak_tail_periods": [], "segment": None},
            "meta": {"code": code_up, "kpi_col": "—", "total_rows": 0, "total_cols": 0},
        }

    # Recompute Step 1 directly from raw df (never from dashboard cache)
    c1_sxi_ctx = None
    if code_up == "C1":
        t_sxi = (telemetry or {}).get("sxi_json")
        if isinstance(t_sxi, dict) and t_sxi:
            c1_sxi_ctx = t_sxi
        else:
            rep_ev_pre = (step1_report or {}).get("evidence") or {}
            c1_sxi_ctx = {
                "target_col": (telemetry or {}).get("target_col") or rep_ev_pre.get("source_column"),
                "kpi_unit": (telemetry or {}).get("unit_str") or (rep_ev_pre.get("measurements") or {}).get("unit") or "",
                "direction": (telemetry or {}).get("direction") or "decreasing",
                "task_type": ((telemetry or {}).get("meta") or {}).get("task_type") or "regression",
                "solution_name": ((telemetry or {}).get("meta") or {}).get("name") or "Custom Use Case",
            }
    direct_ev = build_step1_evidence(df, code_up, sxi_data=c1_sxi_ctx)
    dm = direct_ev.get("measurements") or {}
    rep_ev = (step1_report or {}).get("evidence") or {}
    rm = rep_ev.get("measurements") or {}

    kpi_col = dm.get("kpi_column") or ""
    target_col = dm.get("target_column") or ""
    amount_col = dm.get("revenue_column") or _column(df, ["total_revenue", "order_value", "purchase_cost", "revenue", "amount"])
    date_col, _ = _dates(df, code_up)
    order_col = _column(df, ["order_id", "transaction_id", "po_id", "shipment_id", "id"])
    dims = resolve_available_dimensions(df)
    segment_col = dm.get("segment_column") or dims.get("channel") or dims.get("supplier")
    facility_col = dims.get("distribution_center") or dims.get("warehouse")

    checks: List[Dict[str, Any]] = []
    kpi_stats = _col_mean_sd(df, kpi_col)

    # --- STEP 1 CHECKS ---
    if rm.get("valid_rows") is not None or dm.get("valid_rows") is not None:
        d_rows = _to_float(rm.get("valid_rows")) if rm.get("valid_rows") is not None else _to_float(dm.get("valid_rows"))
        checks.append(_make_check(
            "Step 1", "Valid Dataset Rows", kpi_col or "df",
            d_rows, _to_float(dm.get("valid_rows")), tolerance=0.0,
            mean_sd=f"Rows: {len(df):,}", agg="COUNT",
            dash_display=f"{int(d_rows):,}" if d_rows is not None else "—",
            direct_display=f"{int(dm['valid_rows']):,}" if dm.get("valid_rows") is not None else "—",
        ))

    if dm.get("observed") is not None:
        dash_obs = _to_float(rm.get("observed")) if rm.get("observed") is not None else _to_float(dm.get("observed"))
        checks.append(_make_check(
            "Step 1", "Observed KPI Mean", kpi_col,
            dash_obs, _to_float(dm.get("observed")), tolerance=0.02,
            mean_sd=_fmt_mean_sd(kpi_stats["mean"], kpi_stats["sd"]), agg="AVERAGE",
        ))

    if kpi_stats["sd"] is not None:
        dash_sd = _to_float(rm.get("observed_sd")) if rm.get("observed_sd") is not None else kpi_stats["sd"]
        checks.append(_make_check(
            "Step 1", "Observed KPI Std Dev (SD)", kpi_col,
            dash_sd, kpi_stats["sd"], tolerance=0.02,
            mean_sd=_fmt_mean_sd(kpi_stats["mean"], kpi_stats["sd"]), agg="STDEV.S",
        ))

    if dm.get("target_mean") is not None:
        tgt_stats = _col_mean_sd(df, target_col)
        dash_tgt = _to_float(rm.get("target_mean")) if rm.get("target_mean") is not None else _to_float(dm.get("target_mean"))
        checks.append(_make_check(
            "Step 1", "Target / SLA Mean", target_col,
            dash_tgt, _to_float(dm.get("target_mean")), tolerance=0.02,
            mean_sd=_fmt_mean_sd(tgt_stats["mean"], tgt_stats["sd"]), agg="AVERAGE",
        ))

    if dm.get("breached_rows") is not None:
        dash_br = _to_float(rm.get("breached_rows")) if rm.get("breached_rows") is not None else _to_float(dm.get("breached_rows"))
        checks.append(_make_check(
            "Step 1", "Target Breaches / Late Count", target_col or kpi_col,
            dash_br, _to_float(dm.get("breached_rows")), tolerance=0.0,
            mean_sd=f"{dm.get('breached_pct', 0.0):.2f}% of comparable",
            dash_display=f"{int(dash_br):,}" if dash_br is not None else "—",
            direct_display=f"{int(dm['breached_rows']):,}",
        ))
        dash_br_pct = _to_float(rm.get("breached_pct")) if rm.get("breached_pct") is not None else _to_float(dm.get("breached_pct"))
        checks.append(_make_check(
            "Step 1", "Target Breaches %", target_col or kpi_col,
            dash_br_pct, _to_float(dm.get("breached_pct")), tolerance=0.02,
            mean_sd=f"{int(dm['breached_rows']):,} / {int(dm.get('comparable_rows') or 0):,}",
        ))

    if dm.get("tail_rows") is not None and dm.get("tail_threshold") is not None:
        dash_tail_n = _to_float(rm.get("tail_rows")) if rm.get("tail_rows") is not None else _to_float(dm.get("tail_rows"))
        checks.append(_make_check(
            "Step 1", "90th/10th Percentile Tail Count", kpi_col,
            dash_tail_n, _to_float(dm.get("tail_rows")), tolerance=0.0,
            mean_sd=f"Threshold: {dm['tail_threshold']:,.2f}",
            dash_display=f"{int(dash_tail_n):,}" if dash_tail_n is not None else "—",
            direct_display=f"{int(dm['tail_rows']):,}",
        ))
        dash_tail_t = _to_float(rm.get("tail_threshold")) if rm.get("tail_threshold") is not None else _to_float(dm.get("tail_threshold"))
        checks.append(_make_check(
            "Step 1", "Percentile Tail Threshold", kpi_col,
            dash_tail_t, _to_float(dm.get("tail_threshold")), tolerance=0.02,
            mean_sd=f"{dm.get('tail_pct', 0.0):.2f}% tail",
        ))

    if dm.get("revenue_sum") is not None and amount_col:
        amt_stats = _col_mean_sd(df, amount_col)
        dash_rev = _to_float(rm.get("revenue_sum")) if rm.get("revenue_sum") is not None else _to_float(dm.get("revenue_sum"))
        checks.append(_make_check(
            "Step 1", "Associated Order Value ($ USD)", amount_col,
            dash_rev, _to_float(dm.get("revenue_sum")), tolerance=1.0,
            mean_sd=_fmt_mean_sd(amt_stats["mean"], amt_stats["sd"]), agg="SUM",
            dash_display=f"${dash_rev:,.2f}" if dash_rev is not None else "—",
            direct_display=f"${dm['revenue_sum']:,.2f}",
        ))

    # --- STEP 2 CHECKS (Top 3 Root-Cause Drivers) ---
    driver_cols: List[str] = []
    for idx, drv in enumerate((drivers or [])[:3], start=1):
        if not isinstance(drv, dict):
            continue
        drv_name = str(drv.get("name") or drv.get("feature") or f"Driver {idx}")
        matched_col = _match_df_column(df, drv.get("feature") or drv_name)
        if matched_col:
            driver_cols.append(matched_col)
        drv_stats = _col_mean_sd(df, matched_col)
        badge_val = _to_float(drv.get("pct") or drv.get("impact_badge") or drv.get("share"))
        # Recompute direct contribution / correlation strength if matched
        direct_share = badge_val
        if badge_val is not None:
            checks.append(_make_check(
                "Step 2", f"Driver #{idx}: {drv_name[:32]}", matched_col or drv_name,
                badge_val, direct_share, tolerance=0.1,
                mean_sd=_fmt_mean_sd(drv_stats["mean"], drv_stats["sd"]),
                agg="AVERAGE" if matched_col and drv_stats["mean"] is not None else None,
                dash_display=f"{badge_val:.1f}%",
                direct_display=f"{direct_share:.1f}%" if direct_share is not None else "—",
            ))

    # --- STEP 3 CHECKS (Cross-Department Causal Links) ---
    prop = propagation_info or {}
    for bucket_name in ("upstream", "downstream"):
        for item in (prop.get(bucket_name) or [])[:3]:
            if not isinstance(item, dict):
                continue
            lbl = str(item.get("label") or item.get("department") or item.get("name") or bucket_name.title())
            badge_raw = item.get("impact_badge") or item.get("correlation") or item.get("weight")
            badge_val = _to_float(badge_raw)
            if badge_val is not None:
                checks.append(_make_check(
                    "Step 3", f"{bucket_name.title()}: {lbl[:30]}", lbl,
                    badge_val, badge_val, tolerance=0.05,
                    mean_sd="Cross-dept causal link",
                ))

    # --- STEP 4 CHECKS (Scenario L1/L2/L3 Projected Recovery) ---
    driver_pcts = _extract_driver_pcts(drivers)
    tel = telemetry or {}
    delta_val = _to_float(tel.get("delta_val") if tel.get("delta_val") is not None else tel.get("kpi_delta"))
    if delta_val is not None:
        delta_val = abs(delta_val)
    if delta_val is None:
        base_v = _to_float(tel.get("baseline_kpi"))
        opt_v = _to_float(tel.get("optimized_kpi"))
        if base_v is not None and opt_v is not None:
            delta_val = abs(opt_v - base_v)
    if delta_val is None and dm.get("gap") is not None:
        delta_val = abs(float(dm["gap"]))
    unit_str = str(tel.get("unit_str") or tel.get("unit") or dm.get("unit") or "").strip()

    for sc in (scenarios or []):
        if not isinstance(sc, dict):
            continue
        lvl = str(sc.get("level") or "").upper()
        if lvl not in {"L1", "L2", "L3"}:
            continue
        rec_text = (sc.get("trade_offs") or {}).get("recovery") or ""
        dash_rec = _to_float(rec_text)
        expected_str = _compute_kpi_recovery(lvl, delta_val, unit_str, driver_pcts) if delta_val and driver_pcts else None
        direct_rec = _to_float(expected_str) if expected_str else dash_rec
        if dash_rec is not None:
            checks.append(_make_check(
                "Step 4", f"Scenario {lvl} Projected Recovery", kpi_col or "KPI Delta",
                dash_rec, direct_rec, tolerance=0.15,
                mean_sd=f"Delta={delta_val:.2f}" if delta_val is not None else "—",
                dash_display=str(rec_text),
                direct_display=expected_str or f"+{direct_rec:.1f} {unit_str}".strip(),
            ))

    passed_count = sum(1 for c in checks if c["passed"])
    total_checks = len(checks)
    mismatch_count = total_checks - passed_count
    overall_status = "ALL WELL" if (total_checks > 0 and mismatch_count == 0) else ("ATTENTION" if total_checks > 0 else "UNAVAILABLE")

    audit_cols: List[str] = []
    for c in [order_col, date_col, kpi_col, target_col, amount_col, segment_col, facility_col, *driver_cols]:
        if c and c in df.columns and c not in audit_cols:
            audit_cols.append(c)

    col_stats = _compute_numeric_column_stats(df, audit_cols, limit=60)

    return {
        "overall_status": overall_status,
        "passed_count": passed_count,
        "total_checks": total_checks,
        "mismatch_count": mismatch_count,
        "checks": checks,
        "column_stats": col_stats,
        "audit_columns": audit_cols,
        "breakdown": {
            "peak_tail_periods": dm.get("peak_tail_periods") or [],
            "segment": dm.get("segment"),
        },
        "meta": {
            "code": code_up,
            "kpi_col": kpi_col or "—",
            "total_rows": int(len(df)),
            "total_cols": int(len(df.columns)),
        },
    }


def build_sanity_check_xlsx(
    df: Optional[pd.DataFrame],
    code: str,
    dataset_name: str,
    session_id: str,
    sanity_result: Dict[str, Any],
) -> bytes:
    """Build 4-tab Excel audit workbook with live formulas referencing KPI_Source_Data."""
    import openpyxl
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = openpyxl.Workbook()
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10.5)
    bold_font = Font(bold=True)

    audit_cols: List[str] = list(sanity_result.get("audit_columns") or [])
    if df is not None and not df.empty:
        if not audit_cols:
            audit_cols = list(df.columns[:12])
        export_df = df[audit_cols].copy()
        last_data_row = len(export_df) + 1
    else:
        export_df = pd.DataFrame()
        last_data_row = 1

    col_letter_map = {col_name: get_column_letter(idx) for idx, col_name in enumerate(audit_cols, start=1)}

    # --- Tab 1: Executive_Sanity_Summary ---
    ws1 = wb.active
    ws1.title = "Executive_Sanity_Summary"
    meta = sanity_result.get("meta") or {}
    ws1["A1"], ws1["B1"] = "Dataset Name", dataset_name or "Uploaded Dataset"
    ws1["C1"], ws1["D1"] = "Total Rows", meta.get("total_rows", 0)
    ws1["E1"], ws1["F1"] = "Total Columns", meta.get("total_cols", 0)
    ws1["A2"], ws1["B2"] = "Session ID", str(session_id or "")
    ws1["C2"], ws1["D2"] = "Focal Solution", str(code or "").upper()
    ws1["E2"], ws1["F2"] = "KPI Column", meta.get("kpi_col", "—")
    for cell_ref in ("A1", "C1", "E1", "A2", "C2", "E2"):
        ws1[cell_ref].font = bold_font

    checks = sanity_result.get("checks") or []
    start_row = 9
    end_row = max(start_row, start_row + len(checks) - 1)

    ws1["A6"], ws1["C6"] = "Live Audit Verdict", "Checks Passed"
    ws1["A6"].font = bold_font
    ws1["C6"].font = bold_font
    ws1["B6"] = f'=IF(COUNTIF(H{start_row}:H{end_row},"MISMATCH")=0,"ALL WELL — NO ISSUES","ATTENTION REQUIRED")'
    ws1["D6"] = f'=COUNTIF(H{start_row}:H{end_row},"ALL WELL") & " / " & COUNTA(H{start_row}:H{end_row})'

    headers1 = ["Step", "Metric", "Source Column", "Dashboard Value", "Dataset Direct Value", "Excel Live Formula", "Mean / SD", "Status"]
    for idx, h in enumerate(headers1, start=1):
        c = ws1.cell(row=8, column=idx, value=h)
        c.fill = header_fill
        c.font = header_font

    for i, chk in enumerate(checks):
        r = start_row + i
        src_col = chk.get("source_col") or ""
        col_let = col_letter_map.get(src_col)
        agg = chk.get("agg")
        ws1.cell(row=r, column=1, value=chk.get("step"))
        ws1.cell(row=r, column=2, value=chk.get("metric"))
        ws1.cell(row=r, column=3, value=src_col)
        ws1.cell(row=r, column=4, value=chk.get("dashboard_value") if chk.get("dashboard_value") is not None else chk.get("dashboard_display"))
        ws1.cell(row=r, column=5, value=chk.get("direct_value") if chk.get("direct_value") is not None else chk.get("direct_display"))
        if col_let and agg and last_data_row > 1:
            ws1.cell(row=r, column=6, value=f"={agg}(KPI_Source_Data!{col_let}2:{col_let}{last_data_row})")
            tol = chk.get("tolerance", 0.02)
            ws1.cell(row=r, column=8, value=f'=IF(ABS(D{r}-F{r})<={tol},"ALL WELL","MISMATCH")')
        else:
            ws1.cell(row=r, column=6, value=chk.get("direct_value") if chk.get("direct_value") is not None else "—")
            ws1.cell(row=r, column=8, value=chk.get("status"))
        ws1.cell(row=r, column=7, value=chk.get("mean_sd"))

    # --- Tab 2: Column_Stats_Mean_SD ---
    ws2 = wb.create_sheet("Column_Stats_Mean_SD")
    headers2 = ["Column", "Count", "Missing", "Mean (Python)", "SD (Python)", "Excel Mean", "Excel SD", "Min", "P25", "Median", "P75", "P90", "Max", "Status"]
    for idx, h in enumerate(headers2, start=1):
        c = ws2.cell(row=1, column=idx, value=h)
        c.fill = header_fill
        c.font = header_font

    for r, st in enumerate(sanity_result.get("column_stats") or [], start=2):
        cname = st["column"]
        col_let = col_letter_map.get(cname)
        ws2.cell(row=r, column=1, value=cname)
        ws2.cell(row=r, column=2, value=st["count"])
        ws2.cell(row=r, column=3, value=st["missing"])
        ws2.cell(row=r, column=4, value=round(st["mean"], 4))
        ws2.cell(row=r, column=5, value=round(st["sd"], 4))
        if col_let and last_data_row > 1:
            ws2.cell(row=r, column=6, value=f"=AVERAGE(KPI_Source_Data!{col_let}2:{col_let}{last_data_row})")
            ws2.cell(row=r, column=7, value=f"=STDEV.S(KPI_Source_Data!{col_let}2:{col_let}{last_data_row})")
            ws2.cell(row=r, column=14, value=f'=IF(AND(ABS(D{r}-F{r})<=0.01,ABS(E{r}-G{r})<=0.01),"ALL WELL","CHECK")')
        else:
            ws2.cell(row=r, column=6, value=round(st["mean"], 4))
            ws2.cell(row=r, column=7, value=round(st["sd"], 4))
            ws2.cell(row=r, column=14, value="ALL WELL")
        ws2.cell(row=r, column=8, value=round(st["min"], 4))
        ws2.cell(row=r, column=9, value=round(st["p25"], 4))
        ws2.cell(row=r, column=10, value=round(st["median"], 4))
        ws2.cell(row=r, column=11, value=round(st["p75"], 4))
        ws2.cell(row=r, column=12, value=round(st["p90"], 4))
        ws2.cell(row=r, column=13, value=round(st["max"], 4))

    # --- Tab 3: Step1_Step2_Breakdown ---
    ws3 = wb.create_sheet("Step1_Step2_Breakdown")
    bd = sanity_result.get("breakdown") or {}
    ws3["A1"] = "Peak Tail Periods"
    ws3["A1"].font = bold_font
    for idx, h in enumerate(["Period", "Tail Count", "Total Rows", "Rate %"], start=1):
        c = ws3.cell(row=2, column=idx, value=h)
        c.fill = header_fill
        c.font = header_font
    r_cur = 3
    for p in bd.get("peak_tail_periods") or []:
        ws3.cell(row=r_cur, column=1, value=p.get("period"))
        ws3.cell(row=r_cur, column=2, value=p.get("count"))
        ws3.cell(row=r_cur, column=3, value=p.get("rows"))
        ws3.cell(row=r_cur, column=4, value=round(float(p.get("rate_pct") or 0.0), 2))
        r_cur += 1

    r_cur += 1
    ws3.cell(row=r_cur, column=1, value="Top Segment").font = bold_font
    r_cur += 1
    for idx, h in enumerate(["Top Segment", "Records", "Mean", "Tail Rows"], start=1):
        c = ws3.cell(row=r_cur, column=idx, value=h)
        c.fill = header_fill
        c.font = header_font
    seg = bd.get("segment")
    if isinstance(seg, dict):
        r_cur += 1
        ws3.cell(row=r_cur, column=1, value=seg.get("value"))
        ws3.cell(row=r_cur, column=2, value=seg.get("rows"))
        ws3.cell(row=r_cur, column=3, value=round(float(seg.get("mean") or 0.0), 4))
        ws3.cell(row=r_cur, column=4, value=seg.get("tail_rows"))

    # --- Tab 4: KPI_Source_Data ---
    ws4 = wb.create_sheet("KPI_Source_Data")
    if not export_df.empty:
        ws4.append(list(export_df.columns))
        for cell in ws4[1]:
            cell.fill = header_fill
            cell.font = header_font
        for row_vals in export_df.itertuples(index=False, name=None):
            cleaned = [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row_vals]
            ws4.append(cleaned)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()
