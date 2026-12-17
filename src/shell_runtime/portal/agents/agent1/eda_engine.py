"""
Upgraded Automated EDA Engine for Agent 1.
Generates:
- Explicit Before/After Cleaning Row & Column Counts
- Merge & Lineage Summary
- Data Quality & Cleaning Audit
- Statistical & Segment Profiling (Mean, SD, Min, Median, P95, Max, Skewness; Top-K segments)
- Target & Cross-Module Correlations + Leakage/Collinearity Warnings + Time-Series Trend
- 7+ Visual PNG Charts (including Correlation Heatmap, Multi-KPI Distributions, Segment-vs-KPI Impact, Boxplots, Time-Series)
- 5-8 Dynamic Deep Key Insights at the bottom of the Executive EDA HTML Report
"""

import base64
import datetime
import html
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PROTECTED_KPI_COLUMNS, SEGMENT_CANDIDATE_COLUMNS


_SOLUTION_PREFIX_RE = re.compile(r"^(?:e(?:10|[1-9])|f(?:1[0-2]|[1-9])|s(?:10|[1-9])|g(?:10|[1-9]))_")


def _bare(col: str) -> str:
    b = (col.split("__")[-1] if "__" in col else col).strip().lower()
    return _SOLUTION_PREFIX_RE.sub("", b)


def _detect_kpi_columns(df: pd.DataFrame, max_kpis: int = 12) -> List[str]:
    """Identify numeric KPI columns present in the dataset."""
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not c.startswith("_")]
    kpis: List[str] = []
    for c in num_cols:
        if _bare(c) in PROTECTED_KPI_COLUMNS and not _bare(c).endswith("_id"):
            if df[c].nunique(dropna=True) > 1:
                kpis.append(c)
    if len(kpis) < max_kpis:
        for c in num_cols:
            if (
                c not in kpis
                and not _bare(c).endswith("_id")
                and _bare(c) not in ("year", "month", "day", "weekday", "weekofyear")
                and df[c].nunique(dropna=True) > 1
            ):
                kpis.append(c)
            if len(kpis) >= max_kpis:
                break
    return kpis[:max_kpis]


def _compute_numeric_stats(df: pd.DataFrame, cols: List[str]) -> List[Dict[str, Any]]:
    """Compute Mean, SD, Min, Median, P95, Max, Skewness for numeric columns."""
    stats: List[Dict[str, Any]] = []
    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) == 0:
            continue
        stats.append({
            "column": col,
            "count": int(len(s)),
            "missing_pct": round((int(df[col].isna().sum()) / max(1, len(df))) * 100.0, 2),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 4),
            "min": round(float(s.min()), 4),
            "median": round(float(s.median()), 4),
            "p95": round(float(s.quantile(0.95)), 4),
            "max": round(float(s.max()), 4),
            "skewness": round(float(s.skew()) if len(s) > 2 else 0.0, 3),
        })
    return stats


def _compute_segment_profiles(df: pd.DataFrame, top_k: int = 5) -> List[Dict[str, Any]]:
    """Compute top-K value frequencies for key categorical/segment columns."""
    profiles: List[Dict[str, Any]] = []
    seen_bare = set()
    candidates: List[str] = []
    for col in df.columns:
        if col.startswith("_"):
            continue
        if _bare(col) in SEGMENT_CANDIDATE_COLUMNS:
            candidates.append(col)
    for col in df.select_dtypes(include=["object", "category"]).columns:
        if col.startswith("_") or col in candidates:
            continue
        nunique = df[col].nunique(dropna=True)
        if 2 <= nunique <= 200:
            candidates.append(col)
        if len(candidates) >= 12:
            break

    for col in candidates[:10]:
        b = _bare(col)
        if b in seen_bare and "__" in col:
            continue
        seen_bare.add(b)
        vc = df[col].dropna().astype(str).value_counts().head(top_k)
        if vc.empty:
            continue
        total = max(1, int(df[col].notna().sum()))
        profiles.append({
            "column": col,
            "cardinality": int(df[col].nunique(dropna=True)),
            "top_values": [
                {"value": str(idx), "count": int(cnt), "pct": round((cnt / total) * 100.0, 2)}
                for idx, cnt in vc.items()
            ],
        })
    return profiles


def _compute_correlations_and_warnings(df: pd.DataFrame, kpi_cols: List[str]) -> Dict[str, Any]:
    """Compute correlation matrix, top correlated predictors per KPI, and leakage warnings."""
    num_df = df.select_dtypes(include=[np.number])
    valid_cols = [
        c for c in num_df.columns
        if not c.startswith("_")
        and not _bare(c).endswith("_id")
        and not c.endswith("__is_missing")
        and num_df[c].nunique(dropna=True) > 1
    ]
    if len(valid_cols) < 2 or not kpi_cols:
        return {"kpi_correlations": {}, "leakage_collinearity_warnings": [], "heatmap_cols": [], "corr_matrix": None}

    # Prioritize KPI columns + top variance numeric columns for heatmap & correlation
    ordered_cols: List[str] = []
    for c in kpi_cols:
        if c in valid_cols and c not in ordered_cols:
            ordered_cols.append(c)
    for c in valid_cols:
        if c not in ordered_cols:
            ordered_cols.append(c)
        if len(ordered_cols) >= 60:
            break

    sample_df = num_df[ordered_cols]
    if len(sample_df) > 25000:
        sample_df = sample_df.sample(n=25000, random_state=42)

    corr_mat = sample_df.corr()
    kpi_corrs: Dict[str, List[Dict[str, Any]]] = {}
    warnings: List[Dict[str, Any]] = []

    for kpi in kpi_cols[:6]:
        if kpi not in corr_mat.columns:
            continue
        s = corr_mat[kpi].drop(labels=[kpi], errors="ignore").dropna()
        top_preds = s.reindex(s.abs().sort_values(ascending=False).index).head(6)
        kpi_corrs[kpi] = [
            {"feature": feat, "pearson_r": round(float(val), 4)}
            for feat, val in top_preds.items()
        ]
        for feat, val in top_preds.items():
            if abs(float(val)) >= 0.95:
                warnings.append({
                    "type": "HIGH_COLLINEARITY_OR_LEAKAGE",
                    "kpi": kpi,
                    "feature": feat,
                    "pearson_r": round(float(val), 4),
                    "note": f"|r|={abs(float(val)):.3f} between {kpi} and {feat} — verify for target leakage before modeling.",
                })

    heatmap_cols = [c for c in ordered_cols[:14] if c in corr_mat.columns]
    return {
        "kpi_correlations": kpi_corrs,
        "leakage_collinearity_warnings": warnings[:15],
        "heatmap_cols": heatmap_cols,
        "corr_matrix": corr_mat,
    }


def _compute_time_series_summary(df: pd.DataFrame, kpi_cols: List[str]) -> Optional[Dict[str, Any]]:
    """Compute monthly trend summary if a valid date column exists."""
    date_col = None
    for c in df.columns:
        if _bare(c) in ("date", "order_date", "created_at") and not c.startswith("_"):
            date_col = c
            break
    if date_col is None:
        return None

    dt = pd.to_datetime(df[date_col], errors="coerce")
    valid = dt.notna()
    if valid.sum() < 10:
        return None

    tmp = pd.DataFrame({"_ym": dt[valid].dt.to_period("M").astype(str)})
    metric_col = kpi_cols[0] if kpi_cols else None
    if metric_col and metric_col in df.columns:
        tmp["_metric"] = pd.to_numeric(df.loc[valid, metric_col], errors="coerce")
        grouped = tmp.groupby("_ym").agg(row_count=("_ym", "size"), metric_mean=("_metric", "mean")).sort_index()
    else:
        grouped = tmp.groupby("_ym").agg(row_count=("_ym", "size")).sort_index()

    periods = grouped.tail(24)
    return {
        "date_column": date_col,
        "metric_column": metric_col,
        "min_date": str(dt[valid].min().date()),
        "max_date": str(dt[valid].max().date()),
        "periods": [
            {
                "period": str(idx),
                "row_count": int(row["row_count"]),
                "metric_mean": round(float(row["metric_mean"]), 4) if "metric_mean" in row and pd.notna(row["metric_mean"]) else None,
            }
            for idx, row in periods.iterrows()
        ],
    }


def _friendly_name(col: str) -> str:
    """Turn a technical column name (e.g. table__purchase_cost) into plain English."""
    bare = col.split("__")[-1] if "__" in col else col
    return bare.replace("_", " ").strip().title()


def _generate_deep_insights(
    raw_df: pd.DataFrame,
    kpi_cols: List[str],
    kpi_stats: List[Dict[str, Any]],
    segments: List[Dict[str, Any]],
    corr_info: Dict[str, Any],
    time_series: Optional[Dict[str, Any]],
    merge_audit: Dict[str, Any],
    cleaning_audit: Dict[str, Any],
) -> List[Dict[str, str]]:
    """
    Dynamically mine 5 to 8 deep, surprising, plain-English insights
    that any non-technical business reader can immediately understand.
    """
    insights: List[Dict[str, str]] = []
    n_rows = max(1, len(raw_df))

    # 1. Sudden Drop or Spike Over Time
    if time_series and len(time_series.get("periods", [])) >= 3:
        pts = time_series["periods"]
        max_drop_pct = 0.0
        drop_pair = None
        max_surge_pct = 0.0
        surge_pair = None
        for i in range(1, len(pts)):
            prev_c = pts[i - 1]["row_count"]
            curr_c = pts[i]["row_count"]
            if prev_c >= 10:
                pct_chg = ((curr_c - prev_c) / prev_c) * 100.0
                if pct_chg < max_drop_pct:
                    max_drop_pct = pct_chg
                    drop_pair = (pts[i - 1]["period"], pts[i]["period"], prev_c, curr_c)
                if pct_chg > max_surge_pct:
                    max_surge_pct = pct_chg
                    surge_pair = (pts[i - 1]["period"], pts[i]["period"], prev_c, curr_c)

        if drop_pair and max_drop_pct <= -25.0:
            p1, p2, c1, c2 = drop_pair
            insights.append({
                "badge": "SUDDEN BUSINESS DROP",
                "tone": "danger",
                "headline": f"Activity Dropped by {abs(max_drop_pct):.0f}% in a Single Month ({p1} to {p2})",
                "detail": (
                    f"Monthly records fell sharply from {c1:,} in {p1} down to just {c2:,} in {p2} "
                    f"({abs(max_drop_pct):.1f}% fewer records)."
                ),
                "impact": "Check if a data feed stopped, a sales channel went offline, or demand genuinely collapsed after that month.",
            })
        elif surge_pair and max_surge_pct >= 35.0:
            p1, p2, c1, c2 = surge_pair
            insights.append({
                "badge": "SUDDEN GROWTH SPIKE",
                "tone": "info",
                "headline": f"Activity Jumped by {max_surge_pct:.0f}% Overnight ({p1} to {p2})",
                "detail": f"Monthly records surged from {c1:,} in {p1} to {c2:,} in {p2}.",
                "impact": "Confirm whether this jump came from a successful campaign, seasonal rush, or newly added store/channel data.",
            })

    # 2. Big Gap Between Best & Worst Groups (e.g., Category, Supplier, City)
    best_disparity = None
    best_ratio = 0.0
    for seg in segments[:5]:
        seg_col = seg["column"]
        if seg_col not in raw_df.columns:
            continue
        top_vals = [v["value"] for v in seg["top_values"][:6]]
        sub = raw_df[raw_df[seg_col].astype(str).isin(top_vals)]
        if len(sub) < 20:
            continue
        for kpi in kpi_cols[:5]:
            if kpi not in sub.columns:
                continue
            grp = sub.groupby(sub[seg_col].astype(str))[kpi].agg(["mean", "count"]).dropna()
            grp = grp[grp["count"] >= 10]
            if len(grp) < 2:
                continue
            hi_idx = grp["mean"].idxmax()
            lo_idx = grp["mean"].idxmin()
            hi_val = float(grp.loc[hi_idx, "mean"])
            lo_val = float(grp.loc[lo_idx, "mean"])
            if lo_val > 0 and hi_val / lo_val > best_ratio and (hi_val - lo_val) > 1e-6:
                ratio = hi_val / lo_val
                if ratio >= 1.25:
                    best_ratio = ratio
                    best_disparity = (seg_col, kpi, hi_idx, hi_val, lo_idx, lo_val, int(grp.loc[hi_idx, "count"]))

    if best_disparity:
        seg_col, kpi, hi_idx, hi_val, lo_idx, lo_val, hi_cnt = best_disparity
        kpi_label = _friendly_name(kpi)
        seg_label = _friendly_name(seg_col)
        insights.append({
            "badge": "BIG PERFORMANCE GAP",
            "tone": "warning",
            "headline": f"'{hi_idx}' Has {best_ratio:.1f}x Higher {kpi_label} Than '{lo_idx}'",
            "detail": (
                f"When looking at {seg_label}, '{hi_idx}' averages {hi_val:,.2f} ({hi_cnt:,} records), "
                f"while '{lo_idx}' averages only {lo_val:,.2f}."
            ),
            "impact": f"Focusing attention on '{hi_idx}' can deliver quick wins without changing your entire operation.",
        })

    # 3. 80/20 Concentration (A Few Players Driving Most of the Total)
    for seg in segments[:6]:
        seg_col = seg["column"]
        if seg_col not in raw_df.columns:
            continue
        n_uniq = raw_df[seg_col].nunique(dropna=True)
        if n_uniq < 5:
            continue
        for kpi in kpi_cols[:4]:
            s = pd.to_numeric(raw_df[kpi], errors="coerce")
            if s.min() < 0 or s.sum() <= 0:
                continue
            grp_sum = raw_df.assign(_v=s).groupby(raw_df[seg_col].astype(str))["_v"].sum().sort_values(ascending=False)
            top_n = max(1, int(np.ceil(0.20 * len(grp_sum))))
            share_pct = (grp_sum.head(top_n).sum() / max(1e-9, grp_sum.sum())) * 100.0
            if share_pct >= 50.0:
                kpi_label = _friendly_name(kpi)
                seg_label = _friendly_name(seg_col)
                insights.append({
                    "badge": "HEAVY CONCENTRATION",
                    "tone": "accent",
                    "headline": f"Just {top_n} {seg_label}s Account for {share_pct:.0f}% of All {kpi_label}",
                    "detail": (
                        f"Out of {len(grp_sum):,} total {seg_label}s, the top {top_n} alone drive {share_pct:.1f}% of the entire {kpi_label}."
                    ),
                    "impact": "Your business relies heavily on a small handful of top performers — if even one slows down, the impact is huge.",
                })
                break
        if any(i["badge"] == "HEAVY CONCENTRATION" for i in insights):
            break

    # 4. Hidden Extreme Cases (Skip binary 0/1 flags so we pick real continuous numbers!)
    tail_candidates = []
    for st in kpi_stats:
        col = st["column"]
        if raw_df[col].dropna().nunique() <= 2:
            continue
        med = st["median"]
        p95 = st["p95"]
        if med > 0 and p95 / med >= 1.8:
            tail_candidates.append((p95 / med, st))
        elif abs(st["skewness"]) >= 1.5 and st["max"] > st["median"] * 1.5:
            tail_candidates.append((abs(st["skewness"]), st))
    if tail_candidates:
        tail_candidates.sort(key=lambda x: x[0], reverse=True)
        _, st = tail_candidates[0]
        kpi_label = _friendly_name(st["column"])
        insights.append({
            "badge": "HIDDEN EXTREME CASES",
            "tone": "warning",
            "headline": f"The Worst 5% of Cases Spike Way Above Typical {kpi_label}",
            "detail": (
                f"A typical record has a {kpi_label} of {st['median']:,.2f}, but the highest 5% of cases jump to "
                f"{st['p95']:,.2f}–{st['max']:,.2f}."
            ),
            "impact": "Looking only at averages hides these expensive spikes. Fixing just the worst 5% of cases can save significant cost or time.",
        })

    # 5. Surprising Binary Switch (e.g., Promo, Weekend, Holiday, Stockout)
    bool_cols = [
        c for c in raw_df.columns
        if not c.startswith("_") and raw_df[c].dropna().nunique() == 2 and c not in kpi_cols[:1]
    ]
    best_mult = None
    best_lift = 0.0
    for bcol in bool_cols[:12]:
        vals = sorted(raw_df[bcol].dropna().unique(), key=str)
        if len(vals) != 2:
            continue
        for kpi in kpi_cols[:3]:
            if raw_df[kpi].dropna().nunique() <= 2:
                continue
            g = raw_df.groupby(bcol)[kpi].agg(["mean", "count"])
            if len(g) != 2 or g["count"].min() < 20:
                continue
            m0 = float(g.iloc[0]["mean"])
            m1 = float(g.iloc[1]["mean"])
            if abs(m0) > 1e-6:
                lift = abs((m1 - m0) / m0) * 100.0
                if lift > best_lift and lift >= 12.0:
                    best_lift = lift
                    best_mult = (bcol, kpi, vals[0], m0, vals[1], m1, m1 > m0)
    if best_mult:
        bcol, kpi, v0, m0, v1, m1, is_up = best_mult
        b_label = _friendly_name(bcol)
        kpi_label = _friendly_name(kpi)
        direction = "higher" if is_up else "lower"
        ratio_str = f"{m1 / m0:.1f}x higher" if (is_up and m0 > 0 and m1 / m0 >= 2.0) else f"{best_lift:.0f}% {direction}"
        insights.append({
            "badge": "SURPRISING TRIGGER",
            "tone": "info",
            "headline": f"When '{b_label}' Is Active ({v1}), {kpi_label} Is {ratio_str}",
            "detail": (
                f"Records with {b_label} = {v1} average {m1:,.2f} on {kpi_label}, compared to just {m0:,.2f} when it is {v0}."
            ),
            "impact": f"'{b_label}' has a massive direct effect on {kpi_label} — review how and when it is triggered.",
        })

    # 6. Overlapping / Duplicate Metrics OR Strongest Business Driver
    leak_warns = corr_info.get("leakage_collinearity_warnings", [])
    if leak_warns:
        w = leak_warns[0]
        k1 = _friendly_name(w["kpi"])
        k2 = _friendly_name(w["feature"])
        insights.append({
            "badge": "OVERLAPPING METRICS",
            "tone": "danger",
            "headline": f"'{k1}' and '{k2}' Move Together Almost 100% of the Time",
            "detail": (
                f"We found {len(leak_warns)} pair(s) of columns that mirror each other almost identically "
                f"(for example, {k1} and {k2} have a {abs(w['pearson_r']) * 100:.0f}% match)."
            ),
            "impact": "Because they measure the same underlying thing, our AI models will automatically avoid double-counting them.",
        })
    else:
        for kpi, preds in corr_info.get("kpi_correlations", {}).items():
            if preds:
                top = preds[0]
                insights.append({
                    "badge": "KEY BUSINESS DRIVER",
                    "tone": "info",
                    "headline": f"'{_friendly_name(top['feature'])}' Strongly Influences '{_friendly_name(kpi)}'",
                    "detail": f"Across all {n_rows:,} records, changes in {_friendly_name(top['feature'])} closely track changes in {_friendly_name(kpi)}.",
                    "impact": "Improving this single lever is one of the fastest ways to move your target outcome.",
                })
                break

    # 7. How Your Uploaded Files Were Combined
    steps = merge_audit.get("steps", [])
    if len(steps) > 1:
        unmatched_total = sum(s.get("unmatched_left", 0) + s.get("unmatched_right", 0) for s in steps)
        insights.append({
            "badge": "ALL FILES COMBINED",
            "tone": "accent",
            "headline": f"All {len(steps)} Uploaded Files Merged Cleanly Into {n_rows:,} Complete Records",
            "detail": (
                f"Every column ({len(raw_df.columns)} total) and every row from your {len(steps)} files was preserved "
                f"with {unmatched_total:,} unmatched records safely kept."
            ),
            "impact": "You now have one unified view across all departments without losing a single order or customer record.",
        })

    # 8. Data Cleaning Summary
    if len(insights) < 6:
        insights.append({
            "badge": "DATA HEALTH CHECK",
            "tone": "info",
            "headline": f"Your Data Is Clean & Ready ({cleaning_audit.get('rows_after', n_rows):,} Valid Records)",
            "detail": (
                f"We checked {cleaning_audit.get('rows_before', n_rows):,} rows, removed "
                f"{cleaning_audit.get('exact_duplicates_removed', 0):,} exact duplicate rows, cleared out "
                f"{len(cleaning_audit.get('zero_variance_dropped', []))} empty/unchanging columns, and filled missing gaps for modeling."
            ),
            "impact": "Your master dataset is clean, accurate, and ready for reliable predictions.",
        })

    return insights[:8]


def _generate_charts(
    df: pd.DataFrame,
    kpi_cols: List[str],
    kpi_stats: List[Dict[str, Any]],
    segments: List[Dict[str, Any]],
    corr_info: Dict[str, Any],
    cleaning_audit: Dict[str, Any],
    time_series: Optional[Dict[str, Any]],
    charts_dir: str,
) -> List[Dict[str, str]]:
    """Generate 7-8 rich PNG charts for the EDA report."""
    os.makedirs(charts_dir, exist_ok=True)
    charts: List[Dict[str, str]] = []

    # 1. Correlation Heatmap (Top KPIs & Drivers)
    corr_mat = corr_info.get("corr_matrix")
    hm_cols = corr_info.get("heatmap_cols", [])
    if corr_mat is not None and len(hm_cols) >= 3:
        try:
            sub_corr = corr_mat.loc[hm_cols, hm_cols]
            fig, ax = plt.subplots(figsize=(9, 7))
            im = ax.imshow(sub_corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            short_labels = [c.split("__")[-1][:20] for c in hm_cols]
            ax.set_xticks(range(len(hm_cols)))
            ax.set_yticks(range(len(hm_cols)))
            ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(short_labels, fontsize=8)
            for i in range(len(hm_cols)):
                for j in range(len(hm_cols)):
                    val = sub_corr.values[i, j]
                    if np.isfinite(val):
                        txt_color = "white" if abs(val) > 0.55 else "#0f172a"
                        ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=7)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
            ax.set_title("Correlation Heatmap (Top KPIs & Numeric Drivers)", fontsize=12, fontweight="bold", pad=12)
            p = os.path.join(charts_dir, "correlation_heatmap.png")
            fig.savefig(p, dpi=140, bbox_inches="tight")
            plt.close(fig)
            charts.append({"title": "Correlation Heatmap", "file": "correlation_heatmap.png", "path": p})
        except Exception:
            plt.close("all")

    # 2. Top Driver Correlations Bar Chart for Primary KPI
    kpi_corrs = corr_info.get("kpi_correlations", {})
    if kpi_cols and kpi_cols[0] in kpi_corrs and kpi_corrs[kpi_cols[0]]:
        try:
            primary_kpi = kpi_cols[0]
            preds = kpi_corrs[primary_kpi][:8]
            feats = [x["feature"].split("__")[-1][:24] for x in preds][::-1]
            vals = [x["pearson_r"] for x in preds][::-1]
            colors = ["#10b981" if v >= 0 else "#ef4444" for v in vals]
            fig, ax = plt.subplots(figsize=(7, 4.2))
            ax.barh(feats, vals, color=colors)
            ax.axvline(0, color="#64748b", linewidth=0.9)
            ax.set_xlim(-1.05, 1.05)
            ax.set_xlabel("Pearson Correlation (r)")
            ax.set_title(f"Top Correlated Drivers for {primary_kpi.split('__')[-1]}", fontsize=11, fontweight="bold")
            p = os.path.join(charts_dir, "top_kpi_drivers.png")
            fig.savefig(p, dpi=140, bbox_inches="tight")
            plt.close(fig)
            charts.append({"title": f"Top Drivers ({primary_kpi.split('__')[-1]})", "file": "top_kpi_drivers.png", "path": p})
        except Exception:
            plt.close("all")

    # 3. Multi-KPI Distributions (2x2 Grid)
    if kpi_stats:
        try:
            top4 = kpi_stats[:4]
            n_plots = len(top4)
            ncols = 2 if n_plots > 1 else 1
            nrows = int(np.ceil(n_plots / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(9, 3.6 * nrows))
            axes_flat = np.atleast_1d(axes).ravel()
            for idx, st in enumerate(top4):
                ax = axes_flat[idx]
                s = pd.to_numeric(df[st["column"]], errors="coerce").dropna()
                ax.hist(s.values, bins=28, color="#2563eb", edgecolor="white", alpha=0.85)
                ax.axvline(st["mean"], color="#ef4444", linestyle="--", linewidth=1.3, label=f"Mean: {st['mean']:.2f}")
                ax.axvline(st["median"], color="#10b981", linestyle="-", linewidth=1.3, label=f"Med: {st['median']:.2f}")
                ax.set_title(st["column"].split("__")[-1], fontsize=10, fontweight="bold")
                ax.legend(fontsize=7)
            for j in range(n_plots, len(axes_flat)):
                axes_flat[j].axis("off")
            fig.suptitle("Key KPI Distributions (Mean vs Median)", fontsize=12, fontweight="bold", y=1.02)
            p = os.path.join(charts_dir, "kpi_distributions.png")
            fig.savefig(p, dpi=140, bbox_inches="tight")
            plt.close(fig)
            charts.append({"title": "KPI Distributions (Top 4)", "file": "kpi_distributions.png", "path": p})
        except Exception:
            plt.close("all")

    # 4. Segment vs KPI Impact Chart (Mean of primary KPI across top segment values)
    if segments and kpi_cols:
        try:
            seg = segments[0]
            seg_col = seg["column"]
            kpi = kpi_cols[0]
            top_vals = [v["value"] for v in seg["top_values"][:6]]
            sub = df[df[seg_col].astype(str).isin(top_vals)]
            grp = sub.groupby(sub[seg_col].astype(str))[kpi].mean().sort_values(ascending=True)
            if len(grp) >= 2:
                fig, ax = plt.subplots(figsize=(7, 4.0))
                ax.barh([str(x)[:24] for x in grp.index], grp.values, color="#8b5cf6")
                ax.set_xlabel(f"Average {kpi.split('__')[-1]}")
                ax.set_title(f"{kpi.split('__')[-1]} by {seg_col.split('__')[-1]}", fontsize=11, fontweight="bold")
                p = os.path.join(charts_dir, "segment_kpi_impact.png")
                fig.savefig(p, dpi=140, bbox_inches="tight")
                plt.close(fig)
                charts.append({"title": f"KPI Impact by {seg_col.split('__')[-1]}", "file": "segment_kpi_impact.png", "path": p})
        except Exception:
            plt.close("all")

    # 5. Top Segment Breakdowns (up to 2 segments side by side)
    if segments:
        try:
            top_segs = segments[:2]
            fig, axes = plt.subplots(1, len(top_segs), figsize=(5.2 * len(top_segs), 4.0))
            axes_flat = np.atleast_1d(axes).ravel()
            for idx, seg in enumerate(top_segs):
                ax = axes_flat[idx]
                vals = [x["count"] for x in seg["top_values"]]
                labels = [x["value"][:20] for x in seg["top_values"]]
                ax.barh(labels[::-1], vals[::-1], color="#0891b2")
                ax.set_title(f"Top {seg['column'].split('__')[-1]}", fontsize=10, fontweight="bold")
                ax.set_xlabel("Row Count")
            p = os.path.join(charts_dir, "top_segments.png")
            fig.savefig(p, dpi=140, bbox_inches="tight")
            plt.close(fig)
            charts.append({"title": "Dominant Segment Breakdowns", "file": "top_segments.png", "path": p})
        except Exception:
            plt.close("all")

    # 6. Time-Series Volume & KPI Trend (2-panel)
    if time_series and time_series.get("periods"):
        try:
            pts = time_series["periods"]
            xs = [p["period"] for p in pts]
            ys = [p["row_count"] for p in pts]
            ms = [p["metric_mean"] for p in pts]
            has_metric = any(v is not None for v in ms)

            fig, axes = plt.subplots(2 if has_metric else 1, 1, figsize=(8.5, 5.2 if has_metric else 3.5), sharex=True)
            axes_flat = np.atleast_1d(axes).ravel()
            axes_flat[0].plot(xs, ys, marker="o", color="#4f46e5", linewidth=2)
            axes_flat[0].fill_between(range(len(xs)), ys, color="#4f46e5", alpha=0.12)
            axes_flat[0].set_ylabel("Row Volume")
            axes_flat[0].set_title(f"Time-Series Trend ({time_series['date_column']})", fontsize=11, fontweight="bold")

            if has_metric:
                clean_ms = [v if v is not None else np.nan for v in ms]
                axes_flat[1].plot(xs, clean_ms, marker="s", color="#059669", linewidth=2)
                axes_flat[1].set_ylabel(f"Mean {time_series['metric_column'].split('__')[-1]}")
                axes_flat[1].tick_params(axis="x", rotation=45, labelsize=8)
            else:
                axes_flat[0].tick_params(axis="x", rotation=45, labelsize=8)

            p = os.path.join(charts_dir, "time_trend.png")
            fig.savefig(p, dpi=140, bbox_inches="tight")
            plt.close(fig)
            charts.append({"title": "Time-Series Volume & KPI Trend", "file": "time_trend.png", "path": p})
        except Exception:
            plt.close("all")

    # 7. Missingness Before vs After (Fixed Y-axis scaling!)
    try:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        labels = ["Raw Merged", "Cleaned Raw", "SXI Matrix"]
        vals = [
            cleaning_audit.get("missingness_before_pct", 0.0),
            cleaning_audit.get("missingness_after_raw_pct", 0.0),
            cleaning_audit.get("missingness_after_sxi_pct", 0.0),
        ]
        max_v = max(vals) if vals else 0.0
        y_top = max(5.0, max_v * 1.25)
        bars = ax.bar(labels, vals, color=["#ef4444", "#f59e0b", "#10b981"], width=0.45)
        ax.set_ylim(0, y_top)
        ax.set_ylabel("Missing Cells (%)")
        ax.set_title("Data Quality: Missingness Before vs After", fontsize=11, fontweight="bold")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + y_top * 0.03, f"{v:.2f}%", ha="center", fontsize=9, fontweight="bold")
        p = os.path.join(charts_dir, "missingness_audit.png")
        fig.savefig(p, dpi=140, bbox_inches="tight")
        plt.close(fig)
        charts.append({"title": "Missingness Before vs After", "file": "missingness_audit.png", "path": p})
    except Exception:
        plt.close("all")

    return charts


def _resolve_eda_columns(df: pd.DataFrame, requested_columns: List[str], expectation_text: str) -> List[str]:
    """Match user-mentioned column names or concepts (e.g. 'lead time', 'distance') to real columns in `df`."""
    if df is None or df.empty:
        return []

    def _norm(s: str) -> str:
        return " ".join(
            "".join(ch if ch.isalnum() else " " for ch in str(s or "").lower()).split()
        )

    def _leaf(col_name: str) -> str:
        s = str(col_name or "")
        return s.split("__")[-1] if "__" in s else s

    # Map each column to (col, normalized_leaf_name, normalized_full_name) so table prefixes like "base__" never create false word hits.
    col_norm_map = [(col, _norm(_leaf(col)), _norm(col)) for col in df.columns]
    matched: List[str] = []

    def _add_match(col_name: str) -> None:
        if col_name in df.columns and col_name not in matched:
            matched.append(col_name)

    # 1. Explicit requested_columns (also splits "X, Y" or "X and Y" if passed as one string)
    expanded_reqs: List[str] = []
    for req in requested_columns or []:
        r_str = str(req or "").strip()
        if not r_str:
            continue
        r_norm = _norm(_leaf(r_str)) or _norm(r_str)
        if any(ln == r_norm or fn == r_norm for _, ln, fn in col_norm_map):
            expanded_reqs.append(r_str)
        elif "," in r_str or " and " in r_str.lower():
            for chunk in r_str.split(","):
                for sub in chunk.split(" and "):
                    s_clean = sub.strip()
                    if s_clean:
                        expanded_reqs.append(s_clean)
        else:
            expanded_reqs.append(r_str)

    for req in expanded_reqs:
        req_n = _norm(_leaf(req)) or _norm(req)
        if not req_n:
            continue
        exact = next((c for c, ln, fn in col_norm_map if ln == req_n or fn == req_n), None)
        if exact:
            _add_match(exact)
            continue
        req_words = set(req_n.split())
        best_col = None
        best_score = 0.0
        for c, ln, _fn in col_norm_map:
            c_words = set(ln.split())
            if req_n in ln or ln in req_n:
                score = 2.0 + len(req_n) / max(1, len(ln)) + (0.2 if ln.startswith(req_n) else 0.0)
            elif req_words and c_words:
                overlap = len(req_words & c_words)
                score = overlap / max(1, len(req_words))
            else:
                score = 0.0
            if score > best_score and score >= 0.5:
                best_score = score
                best_col = c
        if best_col:
            _add_match(best_col)

    # 2. Scan expectation_text for multi-word or single-word column mentions + common domain synonyms
    low_exp = _norm(expectation_text)
    if low_exp:
        exp_words = set(low_exp.split())
        _generic_words = {
            "time", "date", "days", "rate", "flag", "type", "name", "code", "mode", "tier", "status",
            "order", "orders", "report", "dataset", "table", "chart", "plot", "graph", "visual",
            "value", "values", "count", "counts", "number", "total", "average", "avg", "mean", "median",
            "sum", "min", "max", "std", "variance", "skew", "column", "columns", "feature", "features",
            "metric", "metrics", "filter", "filtered", "exclude", "excluded", "remove", "removed",
            "record", "records", "row", "rows", "data", "info", "summary", "stat", "stats",
            "statistical", "analysis", "score", "index", "level", "group", "grouped", "groupby",
        }
        scored_cols: List[Tuple[float, str]] = []
        for c, ln, _fn in col_norm_map:
            if not ln or len(ln) < 3:
                continue
            if ln in low_exp and ln not in _generic_words:
                scored_cols.append((10.0 + len(ln), c))
                continue
            all_leaf_tokens = ln.split()
            c_words = [w for w in all_leaf_tokens if len(w) >= 3]
            if len(all_leaf_tokens) >= 2 and c_words:
                hits = sum(1 for w in c_words if w in exp_words)
                if hits >= 2 or (hits / len(all_leaf_tokens)) >= 0.6:
                    scored_cols.append((hits + hits / len(all_leaf_tokens), c))
                elif hits == 1:
                    matched_toks = [w for w in c_words if w in exp_words and w not in _generic_words]
                    if any(len(w) >= 5 for w in matched_toks):
                        scored_cols.append((1.2 + 0.05 * max(len(w) for w in matched_toks), c))
            elif len(all_leaf_tokens) == 1 and all_leaf_tokens[0] in exp_words and all_leaf_tokens[0] not in _generic_words:
                scored_cols.append((1.5, c))

        scored_cols.sort(key=lambda item: item[0], reverse=True)
        for _, c in scored_cols:
            _add_match(c)

        # Common domain synonyms ONLY if no already-matched column covers that concept
        synonym_groups = [
            (["lead time", "leadtime", "delivery time", "transit time"], ["lead_time", "lead time", "eta delta", "delivery", "transit", "latency", "days"]),
            (["distance", "km", "miles"], ["distance", "km", "route distance"]),
            (["cost", "price", "revenue", "spend"], ["purchase_cost", "total_price", "average order value", "price", "cost", "revenue"]),
            (["location", "city", "hub", "region", "country"], ["location", "city", "country", "region", "hub"]),
            (["defect", "failure", "quality", "risk", "fraud"], ["failure", "defect", "quality", "risk", "fraud", "mismatch"]),
        ]
        for triggers, targets in synonym_groups:
            if any(t in low_exp for t in triggers):
                # Skip if already matched a column covering any target in this synonym group
                if any(any(tg in _norm(_leaf(mc)) for tg in targets) for mc in matched):
                    continue
                for c, ln, _fn in col_norm_map:
                    if any(tg in ln for tg in targets) and c not in matched:
                        _add_match(c)
                        break

    return matched


def _has_negated_plot_request(expectation_text: str) -> bool:
    """Return True when the user explicitly asked for NO charts/plots or non-visual-only output."""
    low = " ".join("".join(ch if ch.isalnum() else " " for ch in str(expectation_text or "").lower()).split())
    if not low:
        return False
    neg_phrases = (
        "no plot", "no plots", "no chart", "no charts", "no graph", "no graphs", "no visual", "no visuals",
        "without plot", "without plots", "without chart", "without charts", "without visual",
        "non visual", "non viual", "nonvisual", "non vis", "nonvis", "not visual",
        "non visual analysis", "non viual analysis", "only statistical", "only tables",
    )
    return any(p in low for p in neg_phrases)


def _has_dataset_scope_phrase(text: str) -> bool:
    """Return True when the user referred to the whole dataset (including typos like 'enter dataset' / 'data sets')."""
    low = " ".join("".join(ch if ch.isalnum() else " " for ch in str(text or "").lower()).split())
    if not low:
        return False
    scope_phrases = (
        "entire dataset", "entire data set", "enter dataset", "enter data set",
        "whole dataset", "whole data set", "full dataset", "full data set",
        "all dataset", "all data sets", "data sets", "datasets",
        "all columns", "all features", "every column", "entire data",
    )
    return any(p in low for p in scope_phrases)


def _is_broad_nonvisual_bundle(expectation_text: str) -> bool:
    """
    Return True when user requested general non-visual / statistical analysis bundle
    (e.g. 'non-visual analysis', 'non -viual analysis', 'statistical analysis', 'enter dataset non-visual').
    """
    low = " ".join("".join(ch if ch.isalnum() else " " for ch in str(expectation_text or "").lower()).split())
    if not low:
        return False
    bundle_phrases = (
        "non visual", "non viual", "nonvisual", "non vis", "nonvis",
        "statistical analysis", "statistical report", "statistics analysis",
        "tabular analysis", "quantitative analysis",
    )
    return any(p in low for p in bundle_phrases)


def infer_eda_analyses_from_text(expectation_text: str) -> List[str]:
    """
    Token- and phrase-accurate detector for requested non-visual / statistical EDA analyses.
    Supports exact single analyses AND broad non-visual bundle requests (including typos like 'non -viual',
    'enter dataset', 'data sets', and 'descriptive statistics').
    """
    norm_txt = " ".join("".join(ch if ch.isalnum() else " " for ch in str(expectation_text or "").lower()).split())
    if not norm_txt:
        return []
    toks = norm_txt.split()
    tok_set = set(toks)
    analyses: List[str] = []

    def _has_seq(seq: Tuple[str, ...]) -> bool:
        n = len(seq)
        return any(tuple(toks[i : i + n]) == seq for i in range(max(0, len(toks) - n + 1)))

    # 1. Value Counts
    if (
        any(_has_seq(p) for p in (
            ("value", "count"), ("value", "counts"), ("value", "distribution"),
            ("frequency", "table"), ("frequency", "count"), ("frequency", "counts"),
            ("frequency", "distribution"), ("count", "by"), ("counts", "of"), ("counts", "by"),
            ("category", "counts"), ("categorical", "counts"), ("categorical", "breakdown"), ("breakdown", "by"),
        ))
        or "frequencies" in tok_set
        or "value_count" in str(expectation_text or "").lower()
    ):
        analyses.append("value_counts")

    # 2. Summary / Descriptive Statistics
    if (
        any(_has_seq(p) for p in (
            ("summary", "stat"), ("summary", "stats"), ("summary", "statistics"),
            ("statistical", "summary"), ("statistical", "analysis"), ("statistical", "table"),
            ("statistics", "analysis"), ("statistical", "report"),
            ("descriptive", "stat"), ("descriptive", "stats"), ("descriptive", "statistics"),
            ("descriptive", "analysis"), ("descriptive", "summary"),
            ("non", "visual"), ("non", "viual"), ("non", "vis"),
            ("summary", "table"), ("min", "max"), ("standard", "deviation"),
        ))
        or bool(tok_set & {
            "nonvisual", "nonvis", "describe", "mean", "median", "std", "stddev",
            "variance", "percentile", "percentiles", "quartile", "quartiles",
            "quantile", "quantiles", "iqr", "skew", "skewness", "statistics",
        })
    ):
        analyses.append("summary_stats")

    # 3. Group-By Aggregations (token-safe check for 'by <col>' or 'per <col>', never 'percent')
    agg_words = {"average", "avg", "mean", "median", "sum", "total", "min", "max", "count", "stats", "statistics", "breakdown"}
    has_by_metric = (
        any(_has_seq(("group", "by")) or _has_seq(("grouped", "by")) or _has_seq(("aggregate", "by")) or _has_seq(("aggregated", "by")) for _ in [0])
        or "groupby" in tok_set
        or (bool(tok_set & agg_words) and any(toks[i] in {"by", "per"} and i + 1 < len(toks) and toks[i + 1] not in {"the", "all"} for i in range(len(toks))))
    )
    if has_by_metric:
        analyses.append("groupby")

    # 4. Correlation Matrix / Pairwise Correlations
    if (
        bool(tok_set & {"correlation", "correlations", "correlate", "correlated", "pearson", "spearman", "kendall"})
        or _has_seq(("linear", "relationship"))
        or _has_seq(("pairwise", "relationship"))
    ):
        analyses.append("correlation")

    # 5. Column Schema & Missingness Inventory
    if (
        any(_has_seq(p) for p in (
            ("column", "inventory"), ("column", "schema"), ("data", "type"), ("data", "types"),
            ("missing", "value"), ("missing", "values"), ("null", "value"), ("null", "values"),
            ("null", "count"), ("all", "columns"), ("list", "columns"), ("show", "columns"),
            ("column", "info"), ("dataset", "info"), ("column", "list"), ("schema", "info"),
        ))
        or bool(tok_set & {"schema", "dtype", "dtypes", "missingness"})
    ):
        analyses.append("column_inventory")

    # 6. Sample Rows Preview
    has_n_rows = any(
        toks[i] in {"first", "top", "last", "sample"}
        and i + 2 < len(toks)
        and toks[i + 1].isdigit()
        and toks[i + 2] in {"row", "rows", "record", "records"}
        for i in range(len(toks))
    )
    if (
        has_n_rows
        or any(_has_seq(p) for p in (
            ("sample", "rows"), ("sample", "row"), ("show", "rows"), ("preview", "rows"),
            ("dataset", "rows"), ("row", "preview"), ("filtered", "rows"), ("filtered", "data"),
            ("raw", "rows"), ("data", "preview"), ("table", "preview"),
        ))
    ):
        analyses.append("sample_rows")

    # 7. Dataset-scope non-visual bundle ('entire dataset' / 'enter data set' / 'data sets' + non-visual/stats)
    if _has_dataset_scope_phrase(expectation_text) and (analyses or _is_broad_nonvisual_bundle(expectation_text)):
        for bundle_tag in ("summary_stats", "value_counts", "correlation", "column_inventory"):
            if bundle_tag not in analyses:
                analyses.append(bundle_tag)

    return analyses


def _extract_explicit_groupby_col(df: pd.DataFrame, expectation_text: str, candidate_cols: List[str]) -> Optional[str]:
    """Prefer the column mentioned right after 'by' / 'grouped by' / 'group by' / 'per'."""
    norm_txt = " ".join("".join(ch if ch.isalnum() else " " for ch in str(expectation_text or "").lower()).split())
    toks = norm_txt.split()
    for i, t in enumerate(toks):
        if t in ("by", "per") and i + 1 < len(toks):
            phrase = " ".join(toks[i + 1 : i + 5])
            hits = _resolve_eda_columns(df, [phrase], "")
            if not hits:
                hits = _resolve_eda_columns(df, [toks[i + 1]], "")
            for h in hits:
                if not candidate_cols or h in candidate_cols or df[h].nunique(dropna=True) <= max(100, int(0.2 * len(df))):
                    return h
    return None


def generate_custom_eda_visuals_and_tables(
    df: pd.DataFrame,
    plot_types: List[str],
    requested_columns: List[str],
    requested_analyses: List[str],
    expectation_text: str,
    charts_dir: str,
    version: int = 2,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generate user-requested custom visual plots (base64 + PNG) AND non-visual/statistical tables
    (summary stats, value counts, group-by aggregations, correlation matrix, column inventory,
    and filtered row preview) directly from `df`.
    """
    if df is None or df.empty:
        return [], []

    os.makedirs(charts_dir, exist_ok=True)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not str(c).startswith("_")]
    cat_cols = [c for c in df.select_dtypes(exclude=[np.number]).columns if not str(c).startswith("_")]

    def _is_id_like(col_name: str) -> bool:
        n_rows = max(1, len(df))
        low_c = str(col_name).lower()
        if any(tok in low_c for tok in ("order_id", "customer_name", "customer_id", "tracking_id", "transaction_id")):
            return True
        if n_rows > 30 and df[col_name].nunique(dropna=True) >= 0.85 * n_rows and col_name in cat_cols:
            return True
        return False

    non_id_cat_cols = [c for c in cat_cols if not _is_id_like(c)] or cat_cols
    non_id_num_cols = [c for c in num_cols if not _is_id_like(c)] or num_cols

    # Ignore meta/dataset-scope phrases passed inside requested_columns so they never block analysis
    def _norm_req(s: str) -> str:
        return " ".join("".join(ch if ch.isalnum() else " " for ch in str(s or "").lower()).split())

    _meta_req_ignores = {
        "all columns", "all numeric columns", "numeric columns", "numerical columns",
        "categorical columns", "boolean columns", "date columns", "all features",
        "dataset", "datasets", "data sets", "data set", "entire dataset", "entire data set",
        "enter dataset", "enter data set", "whole dataset", "full dataset",
        "non visual analysis", "statistical analysis", "descriptive statistics",
    }
    raw_reqs = [str(r).strip() for r in (requested_columns or []) if str(r or "").strip()]
    explicit_reqs = [r for r in raw_reqs if _norm_req(r) not in _meta_req_ignores]
    explicit_matched = _resolve_eda_columns(df, explicit_reqs, "") if explicit_reqs else []
    unmatched_requested = [
        req for req in explicit_reqs
        if not _resolve_eda_columns(df, [req], "")
    ]
    if _has_dataset_scope_phrase(expectation_text) and not explicit_reqs:
        matched_cols = []
    elif explicit_matched:
        matched_cols = explicit_matched
    elif explicit_reqs and unmatched_requested:
        matched_cols = []
    else:
        matched_cols = _resolve_eda_columns(df, [], expectation_text)

    if explicit_reqs and unmatched_requested and not matched_cols:
        # Never silently plot/tabulate random fallback columns when explicit requested columns don't exist
        sel_num = []
        sel_cat = []
        matched_num = []
        matched_cat = []
    else:
        matched_num = [c for c in matched_cols if c in num_cols]
        matched_cat = [c for c in matched_cols if c in cat_cols]
        sel_num = matched_num or non_id_num_cols[:4]
        sel_cat = matched_cat or non_id_cat_cols[:3]

    low_exp = str(expectation_text or "").lower()
    analyses = list(dict.fromkeys(str(a).strip().lower() for a in (requested_analyses or []) if str(a).strip()))
    inferred_from_exp = infer_eda_analyses_from_text(expectation_text)
    for inf_a in inferred_from_exp:
        if inf_a not in analyses:
            analyses.append(inf_a)

    # For broad non-visual/statistical bundle queries on named numeric/categorical columns,
    # include descriptive summary stats + correlation (if numeric) + value counts (if categorical/discrete).
    if _is_broad_nonvisual_bundle(expectation_text):
        if "summary_stats" not in analyses:
            analyses.append("summary_stats")
        if len(matched_num) >= 2 and "correlation" not in analyses:
            analyses.append("correlation")
        has_explicit_vc = "value_counts" in inferred_from_exp or "value count" in low_exp
        if not has_explicit_vc and matched_cols and not _has_dataset_scope_phrase(expectation_text):
            # Only keep value_counts automatically for categorical or low-cardinality discrete columns
            has_discrete_or_cat = any(
                (c in cat_cols) or (df[c].nunique(dropna=True) <= 30)
                for c in matched_cols
            )
            if not has_discrete_or_cat and "value_counts" in analyses:
                analyses.remove("value_counts")

    desired_plots = list(dict.fromkeys(str(p).strip().lower() for p in (plot_types or []) if str(p).strip()))
    if not desired_plots and not _has_negated_plot_request(expectation_text) and (
        "plot" in low_exp or "chart" in low_exp or "graph" in low_exp
    ):
        if len(sel_num) >= 2:
            desired_plots = ["scatter", "histogram"]
        elif sel_cat:
            desired_plots = ["bar"]
        elif sel_num:
            desired_plots = ["histogram"]

    custom_charts: List[Dict[str, Any]] = []
    for idx, ptype in enumerate(desired_plots):
        fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=130)
        fname = f"custom_v{version}_{idx + 1}_{ptype}.png"
        fpath = os.path.join(charts_dir, fname)
        title = ""
        try:
            if ptype == "scatter" and len(sel_num) >= 2:
                # Prefer non-binary continuous columns for scatter axes when >= 2 are available
                non_bin_num = [c for c in sel_num if df[c].nunique(dropna=True) > 2]
                scatter_cols = non_bin_num if len(non_bin_num) >= 2 else sel_num
                # If user wrote "Y vs X" (e.g. "lead time vs distance"), put X=scatter_cols[1], Y=scatter_cols[0]
                xcol, ycol = scatter_cols[1], scatter_cols[0]
                clean_df = df[[xcol, ycol]].dropna()
                sample_df = clean_df.sample(n=3000, random_state=42) if len(clean_df) > 3000 else clean_df
                if sample_df.empty:
                    plt.close(fig)
                    continue
                ax.scatter(sample_df[xcol], sample_df[ycol], alpha=0.55, color="#2563eb", edgecolors="none", s=20)
                if len(sample_df) >= 3 and sample_df[xcol].nunique() > 1:
                    try:
                        z = np.polyfit(sample_df[xcol].astype(float), sample_df[ycol].astype(float), 1)
                        xs = np.linspace(float(sample_df[xcol].min()), float(sample_df[xcol].max()), 50)
                        ax.plot(xs, z[0] * xs + z[1], color="#dc2626", linewidth=1.6, linestyle="--", label="Trend")
                        ax.legend(frameon=False, fontsize=9)
                    except Exception:
                        pass
                title = f"{_friendly_name(ycol)} vs. {_friendly_name(xcol)} (Scatter Plot)"
                ax.set_title(title, fontsize=11, fontweight="bold")
                ax.set_xlabel(_friendly_name(xcol))
                ax.set_ylabel(_friendly_name(ycol))
                ax.grid(alpha=0.25)
            elif ptype == "bar" and (sel_cat or sel_num):
                col = sel_cat[0] if sel_cat else sel_num[0]
                vc = df[col].astype(str).value_counts().head(12)
                vc.plot(kind="bar", ax=ax, color="#2563eb")
                title = f"Top Categories in {_friendly_name(col)} (Bar Chart)"
                ax.set_title(title, fontsize=11, fontweight="bold")
                ax.set_ylabel("Count")
                ax.tick_params(axis="x", rotation=30)
            elif ptype == "pie" and sel_cat:
                col = sel_cat[0]
                vc = df[col].astype(str).value_counts().head(8)
                vc.plot(kind="pie", ax=ax, autopct="%1.1f%%")
                ax.set_ylabel("")
                title = f"Share Breakdown of {_friendly_name(col)} (Pie Chart)"
                ax.set_title(title, fontsize=11, fontweight="bold")
            elif ptype == "histogram" and sel_num:
                col = sel_num[0]
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                ax.hist(s, bins=min(30, max(6, int(s.nunique()))), color="#0891b2", edgecolor="#ffffff")
                title = f"Distribution of {_friendly_name(col)} (Histogram)"
                ax.set_title(title, fontsize=11, fontweight="bold")
                ax.set_xlabel(_friendly_name(col))
                ax.set_ylabel("Frequency")
            elif ptype in ("box", "violin") and sel_num:
                cols_box = sel_num[:4]
                df[cols_box].dropna().plot(kind="box", ax=ax)
                title = f"Box Plot: {', '.join(_friendly_name(c) for c in cols_box)}"
                ax.set_title(title, fontsize=11, fontweight="bold")
                ax.tick_params(axis="x", rotation=20)
            elif ptype == "line" and sel_num:
                col = sel_num[0]
                s = pd.to_numeric(df[col], errors="coerce").dropna().reset_index(drop=True).head(400)
                ax.plot(s.index, s.values, color="#7c3aed", linewidth=1.6)
                title = f"Trend of {_friendly_name(col)} (Line Plot)"
                ax.set_title(title, fontsize=11, fontweight="bold")
                ax.set_ylabel(_friendly_name(col))
            elif ptype == "heatmap" and len(sel_num) >= 2:
                cols_hm = sel_num[:8]
                corr = df[cols_hm].corr(numeric_only=True)
                im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
                ax.set_xticks(range(len(corr.columns)))
                ax.set_yticks(range(len(corr.columns)))
                ax.set_xticklabels([_friendly_name(c) for c in corr.columns], rotation=35, ha="right", fontsize=8)
                ax.set_yticklabels([_friendly_name(c) for c in corr.columns], fontsize=8)
                fig.colorbar(im, ax=ax)
                title = "Correlation Heatmap (Requested Features)"
                ax.set_title(title, fontsize=11, fontweight="bold")
            else:
                plt.close(fig)
                continue

            fig.tight_layout()
            fig.savefig(fpath, bbox_inches="tight")
            plt.close(fig)
            custom_charts.append({"title": title, "file": fname, "path": fpath, "plot_type": ptype})
        except Exception:
            plt.close(fig)

    custom_tables: List[Dict[str, Any]] = []
    if unmatched_requested:
        custom_tables.append({
            "title": "Requested Column Validation Notice",
            "subtitle": "One or more requested columns could not be matched in the active dataset.",
            "headers": ["Requested Column", "Status", "Available Numeric Sample", "Available Categorical Sample"],
            "rows": [
                [
                    str(missing_col),
                    "Not Found in Dataset",
                    ", ".join(num_cols[:6]) or "None",
                    ", ".join(cat_cols[:6]) or "None",
                ]
                for missing_col in unmatched_requested
            ],
        })

    # 1. Summary Statistics Table (ONLY when summary_stats is explicitly requested)
    if "summary_stats" in analyses:
        if matched_cols:
            stats_num_cols = list(matched_num)
            stats_cat_cols = list(matched_cat)
        elif not unmatched_requested:
            stats_num_cols = [c for c in non_id_num_cols if df[c].nunique(dropna=True) > 2][:15] or non_id_num_cols[:15]
            stats_cat_cols = []
        else:
            stats_num_cols = []
            stats_cat_cols = []

        if stats_num_cols:
            desc_rows = []
            for c in stats_num_cols[:20]:
                s = pd.to_numeric(df[c], errors="coerce").dropna()
                if s.empty:
                    continue
                desc_rows.append([
                    _friendly_name(c),
                    f"{len(s):,}",
                    f"{s.sum():.3f}",
                    f"{s.mean():.3f}",
                    f"{s.std():.3f}" if len(s) > 1 else "0.000",
                    f"{s.min():.3f}",
                    f"{s.quantile(0.25):.3f}",
                    f"{s.median():.3f}",
                    f"{s.quantile(0.75):.3f}",
                    f"{s.max():.3f}",
                    f"{(df[c].isna().sum() / max(1, len(df)) * 100):.2f}%",
                ])
            if desc_rows:
                custom_tables.append({
                    "title": "Statistical Summary (Numeric Features)",
                    "subtitle": f"Computed across {len(df):,} rows for {', '.join(_friendly_name(c) for c in stats_num_cols[:6])}.",
                    "headers": ["Column", "Count", "Sum", "Mean", "Std Dev", "Min", "25%", "Median", "75%", "Max", "Missing %"],
                    "rows": desc_rows,
                })

        if stats_cat_cols and ("value_counts" not in analyses or not stats_num_cols):
            cat_stat_rows = []
            total_n = max(1, len(df))
            for c in stats_cat_cols[:15]:
                non_null_s = df[c].dropna()
                vc = non_null_s.astype(str).value_counts()
                top_val = str(vc.index[0]) if len(vc) > 0 else "—"
                top_cnt = int(vc.iloc[0]) if len(vc) > 0 else 0
                cat_stat_rows.append([
                    _friendly_name(c),
                    f"{len(non_null_s):,}",
                    f"{int(df[c].nunique(dropna=True)):,}",
                    top_val[:40],
                    f"{top_cnt:,}",
                    f"{(top_cnt / total_n * 100):.2f}%",
                    f"{(df[c].isna().sum() / total_n * 100):.2f}%",
                ])
            if cat_stat_rows:
                custom_tables.append({
                    "title": "Statistical Summary (Categorical Features)",
                    "subtitle": f"Computed across {len(df):,} rows for {', '.join(_friendly_name(c) for c in stats_cat_cols[:6])}.",
                    "headers": ["Column", "Non-Null Count", "Unique Values", "Most Frequent Value", "Top Count", "Top Share %", "Missing %"],
                    "rows": cat_stat_rows,
                })

    # 2. Value Counts Table(s) (ONLY when value_counts is explicitly requested; supports categorical, boolean & discrete numeric columns)
    if "value_counts" in analyses:
        if matched_cols:
            # Prefer non-continuous / categorical / boolean / integer columns first, or any matched column requested by user
            vc_cols = [
                c for c in matched_cols
                if c in cat_cols or df[c].nunique(dropna=True) <= 50
            ] or list(matched_cols)
        elif not unmatched_requested:
            vc_cols = [c for c in non_id_cat_cols if df[c].nunique(dropna=True) <= max(50, int(0.5 * len(df)))][:4] or non_id_cat_cols[:4]
        else:
            vc_cols = []
        for c in vc_cols[:6]:
            vc = df[c].fillna("(Missing)").astype(str).value_counts().head(20)
            total_n = max(1, len(df))
            vc_rows = [
                [str(k), f"{int(v):,}", f"{(int(v) / total_n * 100):.2f}%"]
                for k, v in vc.items()
            ]
            if vc_rows:
                custom_tables.append({
                    "title": f"Value Counts — {_friendly_name(c)}",
                    "subtitle": f"Top {len(vc_rows)} values out of {df[c].nunique(dropna=True):,} unique entries.",
                    "headers": [_friendly_name(c), "Row Count", "Share %"],
                    "rows": vc_rows,
                })

    # 3. Group-By Aggregation Table
    if "groupby" in analyses:
        explicit_g = _extract_explicit_groupby_col(df, expectation_text, matched_cols)
        g_col = explicit_g or (
            matched_cat[0] if matched_cat
            else next((c for c in matched_cols if 2 <= df[c].nunique(dropna=True) <= 50), None)
            or (next((c for c in non_id_cat_cols if 2 <= df[c].nunique(dropna=True) <= 50), non_id_cat_cols[0] if non_id_cat_cols else None) if not unmatched_requested else None)
        )
        m_cols = [c for c in matched_num if c != g_col] or (
            [c for c in non_id_num_cols if c != g_col and df[c].nunique(dropna=True) > 2][:1] if (not matched_num and not unmatched_requested) else []
        )
        if g_col and m_cols:
            grp_key = df[g_col].fillna("(Missing)").astype(str)
            for m_col in m_cols[:3]:
                try:
                    s_num = pd.to_numeric(df[m_col], errors="coerce")
                    tmp_df = pd.DataFrame({"__g": grp_key, "__m": s_num}).dropna(subset=["__m"])
                    grp = (
                        tmp_df.groupby("__g")["__m"]
                        .agg(["count", "sum", "mean", "median", "min", "max"])
                        .sort_values(by="count", ascending=False)
                        .head(20)
                    )
                    grp_rows = [
                        [
                            str(idx_v),
                            f"{int(r['count']):,}",
                            f"{r['sum']:.3f}",
                            f"{r['mean']:.3f}",
                            f"{r['median']:.3f}",
                            f"{r['min']:.3f}",
                            f"{r['max']:.3f}",
                        ]
                        for idx_v, r in grp.iterrows()
                    ]
                    if grp_rows:
                        custom_tables.append({
                            "title": f"Group-By Statistical Breakdown: {_friendly_name(m_col)} by {_friendly_name(g_col)}",
                            "subtitle": f"Top {len(grp_rows)} segments sorted by row count.",
                            "headers": [_friendly_name(g_col), "Count", "Sum", f"Mean ({_friendly_name(m_col)})", "Median", "Min", "Max"],
                            "rows": grp_rows,
                        })
                except Exception:
                    pass

    # 4. Correlation Matrix / Target Correlation Table
    if "correlation" in analyses:
        corr_cols = list(matched_num) if matched_cols else (
            [c for c in non_id_num_cols if df[c].nunique(dropna=True) > 2][:8] if not unmatched_requested else []
        )
        if len(corr_cols) >= 2:
            corr_cols = corr_cols[:10]
            try:
                corr_df = df[corr_cols].corr(numeric_only=True).round(3)
                c_headers = ["Feature"] + [_friendly_name(c) for c in corr_df.columns]
                c_rows = [
                    [_friendly_name(idx_c)] + [f"{corr_df.loc[idx_c, col_c]:.3f}" for col_c in corr_df.columns]
                    for idx_c in corr_df.index
                ]
                custom_tables.append({
                    "title": "Pearson Correlation Matrix (Requested Numeric Features)",
                    "subtitle": f"Pairwise linear correlation coefficients (-1.0 to +1.0) across {', '.join(_friendly_name(c) for c in corr_cols[:5])}.",
                    "headers": c_headers,
                    "rows": c_rows,
                })
            except Exception:
                pass
        elif len(corr_cols) == 1:
            target_c = corr_cols[0]
            peer_cols = [c for c in non_id_num_cols if c != target_c and df[c].nunique(dropna=True) > 2][:25]
            if peer_cols:
                try:
                    t_series = pd.to_numeric(df[target_c], errors="coerce")
                    pairs = []
                    for pc in peer_cols:
                        p_series = pd.to_numeric(df[pc], errors="coerce")
                        r_val = t_series.corr(p_series)
                        if pd.notna(r_val):
                            pairs.append((pc, float(r_val)))
                    pairs.sort(key=lambda item: abs(item[1]), reverse=True)
                    if pairs:
                        custom_tables.append({
                            "title": f"Pearson Correlations with {_friendly_name(target_c)}",
                            "subtitle": f"Top {min(12, len(pairs))} correlated numeric features sorted by |r|.",
                            "headers": ["Feature", "Pearson r", "Abs |r|", "Direction"],
                            "rows": [
                                [_friendly_name(pc), f"{rv:.3f}", f"{abs(rv):.3f}", "Positive" if rv >= 0 else "Negative"]
                                for pc, rv in pairs[:12]
                            ],
                        })
                except Exception:
                    pass

    # 5. Full Column Inventory (filtered to requested columns or requested dtype when specified)
    if "column_inventory" in analyses:
        inv_cols = [c for c in df.columns if not str(c).startswith("_")]
        wants_all_cols = any(k in low_exp for k in ("all columns", "entire schema", "full schema", "dataset info"))
        if matched_cols and not wants_all_cols:
            inv_cols = list(matched_cols)
        elif "numeric" in low_exp and "categorical" not in low_exp:
            inv_cols = list(num_cols)
        elif "categorical" in low_exp and "numeric" not in low_exp:
            inv_cols = list(cat_cols)
        inv_rows = []
        total_n = max(1, len(df))
        for c in inv_cols[:80]:
            non_null = int(df[c].notna().sum())
            miss_pct = (1.0 - non_null / total_n) * 100.0
            uniq = int(df[c].nunique(dropna=True))
            sample_vals = ", ".join(str(v) for v in df[c].dropna().unique()[:3])[:60]
            inv_rows.append([
                str(c),
                str(df[c].dtype),
                f"{non_null:,}",
                f"{miss_pct:.1f}%",
                f"{uniq:,}",
                sample_vals or "—",
            ])
        if inv_rows:
            custom_tables.append({
                "title": f"Column Schema & Missingness Inventory ({len(inv_rows)} Columns)",
                "subtitle": f"Current dataset dimensions: {len(df):,} rows x {len(df.columns)} columns.",
                "headers": ["Column Name", "Data Type", "Non-Null Rows", "Missing %", "Unique Values", "Sample Values"],
                "rows": inv_rows,
            })

    # 6. Sample Rows Table (uses requested columns when specified)
    if "sample_rows" in analyses:
        preview_cols = matched_cols[:12] if matched_cols else (
            [c for c in df.columns if not str(c).startswith("_")][:8] if not unmatched_requested else []
        )
        if preview_cols:
            sub = df[preview_cols].head(15)
            s_rows = [[str(v)[:45] for v in row] for row in sub.fillna("—").values.tolist()]
            custom_tables.append({
                "title": f"Dataset Rows Preview (First {len(s_rows)} of {len(df):,} Rows)",
                "subtitle": f"Showing {len(preview_cols)} column(s) from the active dataset.",
                "headers": [str(c) for c in preview_cols],
                "rows": s_rows,
            })

    return custom_charts, custom_tables


def run_upgraded_eda(
    raw_df: pd.DataFrame,
    sxi_df: pd.DataFrame,
    ingestion_summary: Dict[str, Any],
    merge_audit: Dict[str, Any],
    cleaning_audit: Dict[str, Any],
    output_dir: str,
    session_id: str = "standalone",
) -> Dict[str, Any]:
    """Run the full upgraded EDA suite and save JSON + HTML report to output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    charts_dir = os.path.join(output_dir, "charts")

    kpi_cols = _detect_kpi_columns(raw_df)
    kpi_stats = _compute_numeric_stats(raw_df, kpi_cols)
    segments = _compute_segment_profiles(raw_df)
    corr_info = _compute_correlations_and_warnings(sxi_df, kpi_cols)
    time_series = _compute_time_series_summary(raw_df, kpi_cols)

    deep_insights = _generate_deep_insights(
        raw_df=raw_df,
        kpi_cols=kpi_cols,
        kpi_stats=kpi_stats,
        segments=segments,
        corr_info=corr_info,
        time_series=time_series,
        merge_audit=merge_audit,
        cleaning_audit=cleaning_audit,
    )

    high_card_cols = [
        {"column": c, "cardinality": int(raw_df[c].nunique(dropna=True))}
        for c in raw_df.select_dtypes(include=["object"]).columns
        if not c.startswith("_") and raw_df[c].nunique(dropna=True) > 0.5 * max(1, len(raw_df))
    ][:15]

    charts = _generate_charts(
        df=raw_df,
        kpi_cols=kpi_cols,
        kpi_stats=kpi_stats,
        segments=segments,
        corr_info=corr_info,
        cleaning_audit=cleaning_audit,
        time_series=time_series,
        charts_dir=charts_dir,
    )

    eda_summary: Dict[str, Any] = {
        "session_id": session_id,
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_profile": {
            "rows_before_cleaning": cleaning_audit.get("rows_before", int(len(raw_df))),
            "rows_after_cleaning": cleaning_audit.get("rows_after", int(len(raw_df))),
            "raw_rows": int(len(raw_df)),
            "raw_columns": int(len(raw_df.columns)),
            "sxi_rows": int(len(sxi_df)),
            "sxi_columns": int(len(sxi_df.columns)),
            "detected_kpis": kpi_cols,
            "high_cardinality_flags": high_card_cols,
        },
        "ingestion_summary": ingestion_summary,
        "merge_audit": {
            k: v for k, v in merge_audit.items() if k != "column_lineage"
        },
        "cleaning_audit": cleaning_audit,
        "numeric_kpi_stats": kpi_stats,
        "segment_profiles": segments,
        "correlations": {
            "kpi_correlations": corr_info.get("kpi_correlations", {}),
            "leakage_collinearity_warnings": corr_info.get("leakage_collinearity_warnings", []),
        },
        "time_series_summary": time_series,
        "charts": charts,
        "deep_insights": deep_insights,
    }

    eda_summary["agent1_eda"] = True
    eda_summary["dataset_name"] = ", ".join(t["name"] for t in ingestion_summary.get("tables", [])) or "Uploaded Dataset"

    json_path = os.path.join(output_dir, "eda_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2, default=str)

    html_path = os.path.join(output_dir, "eda_report.html")
    generate_upgraded_eda_html(eda_summary, html_path)

    eda_summary["json_path"] = json_path
    eda_summary["html_path"] = html_path
    return eda_summary


def _build_plain_merge_summary(ma: Dict[str, Any], dp: Dict[str, Any]) -> str:
    """Build a short, plain-English explanation of how uploaded files were combined."""
    steps = ma.get("steps", [])
    if len(steps) <= 1:
        tbl = steps[0].get("table", "your file") if steps else "your file"
        rows = steps[0].get("input_rows", dp.get("raw_rows", 0)) if steps else dp.get("raw_rows", 0)
        return (
            f"<p style='margin:0;'>You uploaded 1 file (<strong>{html.escape(str(tbl))}</strong> with "
            f"<strong>{rows:,}</strong> rows), so no merging was needed.</p>"
        )

    bullets = []
    for s in steps:
        tbl = html.escape(str(s.get("table", "File")))
        rows = s.get("input_rows", 0)
        jtype = str(s.get("join_type", ""))
        jkey = html.escape(str(s.get("join_key") or ""))
        mpct = s.get("match_pct", 0)

        if jtype == "Anchor":
            bullets.append(f"<li><strong>{tbl}</strong> ({rows:,} rows) was used as the main starting table.</li>")
        elif "N:M Sequence-Aligned" in jtype:
            bullets.append(
                f"<li><strong>{tbl}</strong> ({rows:,} rows) was matched using <strong>{jkey}</strong> "
                f"({mpct}% matched), pairing repeated IDs 1-to-1 in order so totals aren't double-counted.</li>"
            )
        elif "Primary Key" in jtype:
            bullets.append(
                f"<li><strong>{tbl}</strong> ({rows:,} rows) was matched side-by-side using <strong>{jkey}</strong> "
                f"({mpct}% matched), keeping all records safely.</li>"
            )
        elif "Vertical Union" in jtype:
            bullets.append(
                f"<li><strong>{tbl}</strong> ({rows:,} rows) had the same columns, so its rows were stacked below the existing data.</li>"
            )
        elif "Commonality Bucket" in jtype:
            bullets.append(
                f"<li><strong>{tbl}</strong> ({rows:,} rows) had no shared ID, so it was matched using shared <strong>{jkey}</strong> ({mpct}% matched).</li>"
            )
        elif "Positional Horizontal" in jtype:
            bullets.append(
                f"<li><strong>{tbl}</strong> ({rows:,} rows) had no shared ID, but matched the exact same row count ({rows:,}), so it was paired row-by-row.</li>"
            )
        else:
            bullets.append(
                f"<li><strong>{tbl}</strong> ({rows:,} rows) had different columns and a different row count, so all its rows were safely kept without dropping anything.</li>"
            )

    return (
        "<ul style='margin:6px 0 8px; padding-left:20px;'>" + "".join(bullets) + "</ul>"
        f"<p style='margin:0; font-size:13px; color:#1e40af;'><strong>Result:</strong> Combined all {len(steps)} files into "
        f"<strong>{dp['raw_rows']:,} rows</strong> and <strong>{dp['raw_columns']} columns</strong> with zero data lost.</p>"
    )


def generate_upgraded_eda_html(eda: Dict[str, Any], output_path: str) -> str:
    """Render a clean, self-contained Executive EDA HTML Report."""
    dp = eda["dataset_profile"]
    ma = eda["merge_audit"]
    ca = eda["cleaning_audit"]

    rows_before = ca.get("rows_before", dp["raw_rows"])
    rows_after = ca.get("rows_after", dp["raw_rows"])

    merge_rows = "".join(
        f"<tr><td>{html.escape(str(s.get('table')))}</td>"
        f"<td>{html.escape(str(s.get('join_type')))}</td>"
        f"<td><code>{html.escape(str(s.get('join_key') or '-'))}</code></td>"
        f"<td>{s.get('input_rows', 0):,}</td>"
        f"<td>{s.get('input_cols', 0)}</td>"
        f"<td>{s.get('matched_rows', 0):,} ({s.get('match_pct', 0)}%)</td>"
        f"<td>{s.get('unmatched_left', 0):,} / {s.get('unmatched_right', 0):,}</td></tr>"
        for s in ma.get("steps", [])
    )

    kpi_rows = "".join(
        f"<tr><td><strong>{html.escape(k['column'])}</strong></td>"
        f"<td>{k['mean']}</td><td>{k['std']}</td><td>{k['min']}</td>"
        f"<td>{k['median']}</td><td>{k['p95']}</td><td>{k['max']}</td>"
        f"<td>{k['skewness']}</td><td>{k['missing_pct']}%</td></tr>"
        for k in eda.get("numeric_kpi_stats", [])
    )

    warn_items = "".join(
        f"<li><strong>{html.escape(w['kpi'])} ↔ {html.escape(w['feature'])}</strong> "
        f"(r = {w['pearson_r']}): {html.escape(w['note'])}</li>"
        for w in eda.get("correlations", {}).get("leakage_collinearity_warnings", [])
    ) or "<li>No high-collinearity or target-leakage warnings detected.</li>"

    chart_cards_list = []
    for ch in eda.get("charts", []):
        img_src = f"charts/{html.escape(ch['file'])}"
        ch_path = ch.get("path", "")
        if ch_path and os.path.exists(ch_path):
            try:
                with open(ch_path, "rb") as img_f:
                    b64 = base64.b64encode(img_f.read()).decode("ascii")
                img_src = f"data:image/png;base64,{b64}"
            except Exception:
                pass
        chart_cards_list.append(
            f"<div class='card'><h4>{html.escape(ch['title'])}</h4>"
            f"<img src='{img_src}' alt='{html.escape(ch['title'])}'/></div>"
        )
    chart_cards = "".join(chart_cards_list)

    def _render_chart_card(ch: Dict[str, Any]) -> str:
        img_src = f"charts/{html.escape(str(ch.get('file', '')))}"
        ch_path = ch.get("path", "")
        if ch_path and os.path.exists(ch_path):
            try:
                with open(ch_path, "rb") as img_f:
                    b64 = base64.b64encode(img_f.read()).decode("ascii")
                img_src = f"data:image/png;base64,{b64}"
            except Exception:
                pass
        return (
            f"<div class='card'><h4>{html.escape(str(ch.get('title', 'Chart')))}</h4>"
            f"<img src='{img_src}' alt='{html.escape(str(ch.get('title', 'Chart')))}'/></div>"
        )

    custom_charts_html = ""
    custom_charts_list = eda.get("custom_charts") or []
    if custom_charts_list:
        c_cards = "".join(_render_chart_card(c) for c in custom_charts_list if isinstance(c, dict))
        custom_charts_html = (
            f"<div class='section' style='border-left:4px solid #2563eb;'>"
            f"<h2>Requested Visual Analysis ({len(custom_charts_list)} Custom Plot{'s' if len(custom_charts_list) != 1 else ''})</h2>"
            f"<div class='charts'>{c_cards}</div></div>"
        )

    custom_tables_html = ""
    custom_tables_list = eda.get("custom_tables") or []
    if custom_tables_list:
        tbl_blocks = []
        for tbl in custom_tables_list:
            if not isinstance(tbl, dict):
                continue
            ths = "".join(f"<th>{html.escape(str(h))}</th>" for h in (tbl.get("headers") or []))
            trs = "".join(
                "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>"
                for row in (tbl.get("rows") or [])
            )
            sub_p = (
                f"<p style='color:#64748b;font-size:12.5px;margin:0 0 10px;'>{html.escape(str(tbl['subtitle']))}</p>"
                if tbl.get("subtitle")
                else ""
            )
            tbl_blocks.append(
                f"<div style='margin-bottom:20px;'>"
                f"<h3 style='margin:0 0 4px;font-size:15px;color:#0f172a;'>{html.escape(str(tbl.get('title', 'Table')))}</h3>"
                f"{sub_p}"
                f"<div style='overflow-x:auto;'><table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table></div>"
                f"</div>"
            )
        if tbl_blocks:
            custom_tables_html = (
                f"<div class='section' style='border-left:4px solid #059669;'>"
                f"<h2>Requested Statistical &amp; Non-Visual Analysis</h2>"
                f"{''.join(tbl_blocks)}</div>"
            )

    version_banner_html = ""
    vb = eda.get("version_banner")
    if isinstance(vb, dict) and vb.get("version"):
        filt_badge = (
            f"<div style='margin-top:6px;font-size:13px;color:#065f46;'>"
            f"<strong>Active Data Filter:</strong> {html.escape(str(vb['filter_summary']))}</div>"
            if vb.get("filter_summary")
            else ""
        )
        exp_line = (
            f"<div style='margin-top:4px;font-size:13px;color:#1e293b;'>"
            f"<strong>Request Applied:</strong> {html.escape(str(vb['user_expectation']))}</div>"
            if vb.get("user_expectation")
            else ""
        )
        version_banner_html = (
            f"<div style='background:#eff6ff;border:1px solid #bfdbfe;border-left:4px solid #2563eb;"
            f"border-radius:10px;padding:14px 18px;margin-bottom:18px;'>"
            f"<div style='font-weight:700;color:#1e40af;font-size:14px;'>"
            f"Agent 4 EDA Update — Version v{html.escape(str(vb['version']))}</div>"
            f"{exp_line}{filt_badge}</div>"
        )

    tone_colors = {
        "danger": ("#fef2f2", "#dc2626", "#991b1b"),
        "warning": ("#fffbeb", "#d97706", "#92400e"),
        "accent": ("#f5f3ff", "#7c3aed", "#5b21b6"),
        "info": ("#eff6ff", "#2563eb", "#1e40af"),
    }
    insight_cards = []
    for idx, ins in enumerate(eda.get("deep_insights", []), 1):
        bg, border, badge_col = tone_colors.get(ins.get("tone", "info"), tone_colors["info"])
        insight_cards.append(
            f"<div class='insight-card' style='background:{bg}; border-left: 4px solid {border};'>"
            f"  <div class='insight-top'>"
            f"    <span class='insight-badge' style='color:{badge_col}; border:1px solid {border}40;'>#{idx} &bull; {html.escape(ins['badge'])}</span>"
            f"  </div>"
            f"  <h3 class='insight-title'>{html.escape(ins['headline'])}</h3>"
            f"  <p class='insight-detail'>{html.escape(ins['detail'])}</p>"
            f"  <p class='insight-impact'><strong>Why it matters:</strong> {html.escape(ins['impact'])}</p>"
            f"</div>"
        )
    insights_html = "".join(insight_cards)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>Agent 1 — Master Dataset EDA Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; padding: 24px; background: #f8fafc; color: #0f172a; }}
  .container {{ max-width: 1240px; margin: 0 auto; }}
  h1, h2 {{ color: #1e293b; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 14px; margin: 18px 0; }}
  .stat {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 15px; }}
  .stat .label {{ font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: 0.03em; }}
  .stat .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #0f172a; }}
  .stat .sub {{ font-size: 12px; color: #64748b; margin-top: 2px; }}
  .section {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 22px; margin-bottom: 22px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 18px; }}
  .card {{ border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; background: #fff; }}
  .card h4 {{ margin: 0 0 10px; font-size: 14px; color: #1e293b; }}
  .card img {{ width: 100%; height: auto; border-radius: 4px; }}
  .badge-ok {{ background: #dcfce7; color: #166534; padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .insights-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-top: 12px; }}
  .insight-card {{ border-radius: 10px; padding: 16px 18px; border: 1px solid #e2e8f0; }}
  .insight-badge {{ font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; background: #fff; display: inline-block; }}
  .insight-title {{ margin: 10px 0 6px; font-size: 16px; color: #0f172a; }}
  .insight-detail {{ margin: 0 0 8px; font-size: 13.5px; color: #334155; }}
  .insight-impact {{ margin: 0; font-size: 12.5px; color: #475569; }}
  .header-row {{ display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px; }}
  .pdf-btn {{
    display: inline-flex; align-items: center; gap: 8px;
    background: #2563eb; color: #fff; border: none; border-radius: 8px;
    padding: 10px 18px; font-size: 14px; font-weight: 600; cursor: pointer;
    box-shadow: 0 1px 3px rgba(0,0,0,0.12);
  }}
  .pdf-btn:hover {{ background: #1d4ed8; }}
  @media print {{
    body {{ background: #fff; padding: 0; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    .no-print {{ display: none !important; }}
    .section, .card, .insight-card {{ break-inside: avoid; page-break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="container">
  <div class="header-row">
    <div>
      <h1 style="margin-top:0;">Agent 1 — Master Dataset &amp; EDA Report</h1>
      <p>Session: <code>{html.escape(eda['session_id'])}</code> &bull; Generated: {html.escape(eda['generated_at'])} &bull;
         Verification Gate: <span class="badge-ok">{'PASSED' if ma.get('verification_gate', {}).get('passed') else 'FAILED'}</span></p>
    </div>
    <button type="button" class="pdf-btn no-print" onclick="window.print()">Download as PDF</button>
  </div>

  {version_banner_html}
  {custom_charts_html}
  {custom_tables_html}

  <div class="grid">
    <div class="stat"><div class="label">Input Tables</div><div class="val">{ma.get('input_tables', 1)}</div></div>
    <div class="stat"><div class="label">Rows Before Cleaning</div><div class="val">{rows_before:,}</div></div>
    <div class="stat"><div class="label">Rows After Cleaning</div><div class="val">{rows_after:,}</div><div class="sub">{ca.get('exact_duplicates_removed', 0):,} duplicates removed</div></div>
    <div class="stat"><div class="label">Raw Clean Columns</div><div class="val">{dp['raw_columns']}</div></div>
    <div class="stat"><div class="label">SXI Matrix Columns</div><div class="val">{dp['sxi_columns']}</div></div>
    <div class="stat"><div class="label">Missingness (Before &rarr; SXI)</div><div class="val">{ca.get('missingness_before_pct', 0)}% &rarr; {ca.get('missingness_after_sxi_pct', 0)}%</div></div>
  </div>

  <div class="section">
    <h2>1. Merge &amp; Lineage Summary</h2>
    <div style="background:#eff6ff; border:1px solid #bfdbfe; border-left:4px solid #2563eb; border-radius:8px; padding:14px 16px; margin-bottom:16px; font-size:13.5px; color:#1e293b;">
      <div style="font-weight:700; color:#1e40af; margin-bottom:6px;">How Your Files Were Combined</div>
      {_build_plain_merge_summary(ma, dp)}
    </div>
    <table>
      <thead><tr><th>Table</th><th>Join Type</th><th>Join Key</th><th>Rows</th><th>Cols</th><th>Matched (%)</th><th>Unmatched (L / R)</th></tr></thead>
      <tbody>{merge_rows}</tbody>
    </table>
  </div>

  <div class="section">
    <h2>2. Data Quality &amp; Cleaning Audit</h2>
    <ul>
      <li><strong>Row Count Audit:</strong> {rows_before:,} rows before cleaning &rarr; <strong>{rows_after:,} rows after cleaning</strong> ({ca.get('exact_duplicates_removed', 0):,} exact duplicates removed)</li>
      <li><strong>Column Count Audit:</strong> {ca.get('cols_before', dp['raw_columns'])} merged columns &rarr; {ca.get('cols_after_raw', dp['raw_columns'])} raw clean columns &rarr; {ca.get('cols_after_sxi', dp['sxi_columns'])} SXI matrix columns</li>
      <li><strong>Currency/Pct Converted:</strong> {len(ca.get('currency_pct_converted', []))} columns</li>
      <li><strong>Dates Parsed:</strong> {len(ca.get('dates_parsed', []))} columns (+{len(ca.get('calendar_parts_added', []))} calendar parts)</li>
      <li><strong>Boolean Standardized (SXI):</strong> {len(ca.get('boolean_standardized', []))} columns</li>
      <li><strong>Zero-Variance Dropped:</strong> {len(ca.get('zero_variance_dropped', []))} columns</li>
      <li><strong>Protected KPI/ID Columns Preserved:</strong> {ca.get('protected_columns_preserved_count', 0)}</li>
      <li><strong>Missingness Flags Added (SXI):</strong> {ca.get('missing_flags_added_count', 0)}</li>
      <li><strong>Non-Target Outliers Winsorized (SXI):</strong> {ca.get('outliers_clipped_columns', 0)} columns</li>
    </ul>
  </div>

  <div class="section">
    <h2>3. Numeric KPI Statistical Profile</h2>
    <table>
      <thead><tr><th>KPI</th><th>Mean</th><th>SD</th><th>Min</th><th>Median</th><th>P95</th><th>Max</th><th>Skew</th><th>Missing</th></tr></thead>
      <tbody>{kpi_rows}</tbody>
    </table>
  </div>

  <div class="section">
    <h2>4. Leakage &amp; Collinearity Warnings</h2>
    <ul>{warn_items}</ul>
  </div>

  <div class="section">
    <h2>5. Visual Diagnostics ({len(eda.get('charts', []))} Charts)</h2>
    <div class="charts">{chart_cards}</div>
  </div>

  <div class="section">
    <h2>6. Top Deep Key Insights (Data Intelligence)</h2>
    <p style="color:#64748b; font-size:13px; margin-top:0;">Automatically discovered anomalies, structural concentrations, regime shifts, and hidden operational triggers from your uploaded datasets.</p>
    <div class="insights-grid">{insights_html}</div>
  </div>
</div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    return output_path
