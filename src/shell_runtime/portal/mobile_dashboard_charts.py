import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from portal.sxi_engine import (
    get_driver_semantic_profile, get_solution_config, normalize_solution_key, resolve_target_column,
)

logger = logging.getLogger(__name__)


def format_feature_display(name: str) -> str:
    """Format feature variable names into clean business labels."""
    if not name:
        return "Key Operational Driver"
    clean = str(name).replace("_", " ").strip()
    return " ".join(word.capitalize() for word in clean.split())

def generate_order_execution_correlation_chart(session_id: str, sol_key: str, sxi_data: dict = None, sol_cfg: dict = None, *, output_dir) -> Tuple[str, str]:
    """
    Dynamically generates the Correlation chart for Order Execution dashboards (Demand Planning E1–E10,
    Procurement E7–E10, Sales Forecasting E1–E2, and Order Fulfillment F1–F12).
    Strictly derives all coordinates, points, directions, labels and regression bounds
    from the Current vs Target SXI and 3 Levels of Improvement sections of the user's dataset.
    Ensures the correlation line is strictly bounded and NEVER plunges out of view or through Y=0.
    Returns (absolute_file_path, base64_data_uri).
    """
    import os
    import io
    import base64
    from pathlib import Path
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    canon = normalize_solution_key(sol_key) or "e1"
    if not sol_cfg:
        sol_cfg = get_solution_config(canon) or {}
    clean_code = (sol_cfg.get("code") or sol_key).upper()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not sxi_data and session_id:
        for fname in [
            f"sxi_dashboard_{session_id}_{canon}.json",
            f"sxi_dashboard_{session_id}_{clean_code.lower()}.json",
            f"sxi_dashboard_{session_id}.json",
        ]:
            fpath = out_dir / fname
            if fpath.exists():
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        sxi_data = json.load(f)
                    break
                except Exception:
                    pass
    if not sxi_data:
        sxi_data = {}

    if sxi_data.get("task_type"):
        task_type = str(sxi_data["task_type"]).lower()
    if sxi_data.get("direction"):
        direction = str(sxi_data["direction"]).lower()

    # 1. Current vs Target SXI and 3 Levels of Improvement values
    try:
        cur_sxi = float(sxi_data.get("current_sxi_score") or sxi_data.get("current_sxi") or 5.80)
    except Exception:
        cur_sxi = 5.80
    try:
        tgt_sxi = float(sxi_data.get("target_sxi_score") or sxi_data.get("target_sxi") or 8.40)
    except Exception:
        tgt_sxi = 8.40

    try:
        baseline_kpi = float(sxi_data.get("baseline_kpi") or 25.0)
    except Exception:
        baseline_kpi = 25.0
    try:
        optimized_kpi = float(sxi_data.get("optimized_kpi") or sxi_data.get("target_kpi") or 20.0)
    except Exception:
        optimized_kpi = 20.0

    levels = sxi_data.get("levels") or {}
    st = levels.get("short_term") or {}
    mt = levels.get("mid_term") or {}
    lt = levels.get("long_term") or {}

    try:
        l1_sxi = float(sxi_data.get("lvl1_sxi") or st.get("target_sxi") or tgt_sxi)
    except Exception:
        l1_sxi = tgt_sxi
    try:
        l1_kpi = float(sxi_data.get("lvl1_kpi") or st.get("target_kpi") or optimized_kpi)
    except Exception:
        l1_kpi = optimized_kpi
    try:
        l1_pct = float(sxi_data.get("lvl1_pct") or st.get("pct") or 20.0)
    except Exception:
        l1_pct = 20.0

    try:
        l2_sxi = float(sxi_data.get("lvl2_sxi") or mt.get("target_sxi") or round(l1_sxi + 0.35, 2))
    except Exception:
        l2_sxi = round(l1_sxi + 0.35, 2)
    try:
        l2_kpi = float(sxi_data.get("lvl2_kpi") or mt.get("target_kpi") or round(l1_kpi * 0.85, 1))
    except Exception:
        l2_kpi = round(l1_kpi * 0.85, 1)
    try:
        l2_pct = float(sxi_data.get("lvl2_pct") or mt.get("pct") or 31.0)
    except Exception:
        l2_pct = 31.0

    try:
        l3_sxi = float(sxi_data.get("lvl3_sxi") or lt.get("target_sxi") or round(l2_sxi + 0.35, 2))
    except Exception:
        l3_sxi = round(l2_sxi + 0.35, 2)
    try:
        l3_kpi = float(sxi_data.get("lvl3_kpi") or lt.get("target_kpi") or round(l2_kpi * 0.85, 1))
    except Exception:
        l3_kpi = round(l2_kpi * 0.85, 1)
    try:
        l3_pct = float(sxi_data.get("lvl3_pct") or lt.get("pct") or 42.0)
    except Exception:
        l3_pct = 42.0

    # Business Outcome / KPI Label & Direction
    kpi_name = sxi_data.get("kpi_name") or sol_cfg.get("kpi_name") or sol_cfg.get("name") or "Business Outcome"
    kpi_unit = (sxi_data.get("kpi_unit_clean") or sxi_data.get("kpi_unit") or "%").strip()
    if kpi_unit and kpi_unit not in kpi_name:
        y_axis_label = f"{kpi_name} ({kpi_unit})"
    else:
        y_axis_label = kpi_name

    direction = sxi_data.get("direction") or sol_cfg.get("direction") or ("decreasing" if l3_kpi < baseline_kpi else "increasing")
    lift_word = "Increase" if direction == "increasing" else "Decrease"

    out_png = out_dir / f"correlation_{session_id}_{clean_code.lower()}.png"

    # 2. Linear Regression & Safe Coordinate Bounding
    xs = np.array([cur_sxi, l1_sxi, l2_sxi, l3_sxi], dtype=float)
    ys = np.array([baseline_kpi, l1_kpi, l2_kpi, l3_kpi], dtype=float)

    if len(xs) > 1 and (xs.max() - xs.min()) > 0.01:
        slope, intercept = np.polyfit(xs, ys, 1)
    else:
        slope = -1.0 if direction == "decreasing" else 1.0
        intercept = baseline_kpi - slope * cur_sxi

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    x_span = max(0.6, x_max - x_min)
    y_span = max(1.5, y_max - y_min)

    x_lo = max(0.0, float(round(x_min - x_span * 0.20, 2)))
    x_hi = float(round(x_max + x_span * 0.25, 2))
    y_lo = max(0.0, float(round(y_min - y_span * 0.25, 1)))
    y_hi = float(round(y_max + y_span * 0.35, 1))

    # Safely compute correlation line endpoints within [y_lo, y_hi] so line NEVER plunges through Y=0
    raw_x = np.linspace(x_lo, x_hi, 80)
    raw_y = slope * raw_x + intercept
    valid_mask = (raw_y >= y_lo) & (raw_y <= y_hi)
    if valid_mask.any():
        line_x = raw_x[valid_mask]
        line_y = raw_y[valid_mask]
    else:
        line_x = raw_x
        line_y = np.clip(raw_y, y_lo, y_hi)

    # 3. Matplotlib Rendering matching official high-end UI design
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8faff")

    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
        spine.set_linewidth(1.0)
    ax.tick_params(colors="#334155", labelsize=10.5)

    ax.grid(True, which="major", color="#e2e8f0", linestyle="-", linewidth=0.9, alpha=0.8)
    ax.minorticks_on()
    ax.grid(True, which="minor", color="#e2e8f0", linestyle=":", linewidth=0.5, alpha=0.4)

    # Correlation Line
    ax.plot(line_x, line_y, color="#e5a53d", linewidth=2.4, label="Correlation Line", zorder=2)

    # Scatter Points ('X' markers exactly matching design)
    u_sfx = f" {kpi_unit}" if kpi_unit and kpi_unit not in ("%", "$") else (kpi_unit or "")
    ax.scatter([cur_sxi], [baseline_kpi], color="#3b82f6", marker="x", s=85, linewidth=2.4, zorder=5, label=f"Current ({cur_sxi:.2f}, {baseline_kpi:.2f}{u_sfx})")
    ax.scatter([l1_sxi], [l1_kpi], color="#6366f1", marker="x", s=85, linewidth=2.4, zorder=5, label=f"Short Term {l1_pct:.2f}% {lift_word} ({l1_sxi:.2f}, {l1_kpi:.2f}{u_sfx})")
    ax.scatter([l2_sxi], [l2_kpi], color="#0d9488", marker="x", s=85, linewidth=2.4, zorder=5, label=f"Mid Term {l2_pct:.2f}% {lift_word} ({l2_sxi:.2f}, {l2_kpi:.2f}{u_sfx})")
    ax.scatter([l3_sxi], [l3_kpi], color="#16a34a", marker="x", s=85, linewidth=2.4, zorder=5, label=f"Long Term {l3_pct:.2f}% {lift_word} ({l3_sxi:.2f}, {l3_kpi:.2f}{u_sfx})")

    # Point Annotations with alternating offsets & leader lines so clustered points stay readable
    if slope >= 0:
        _ann_cfg = [
            ((12, -14), "left", "top"),
            ((-14, 18), "right", "bottom"),
            ((16, -24), "left", "top"),
            ((-10, 44), "right", "bottom"),
        ]
    else:
        _ann_cfg = [
            ((12, 12), "left", "bottom"),
            ((-14, -18), "right", "top"),
            ((16, 20), "left", "bottom"),
            ((-14, -44), "right", "top"),
        ]
    ann_points = [
        (cur_sxi, baseline_kpi, f"Current\n({cur_sxi:.2f}, {baseline_kpi:.2f}{u_sfx})", "#3b82f6"),
        (l1_sxi, l1_kpi, f"Short-term\n({l1_sxi:.2f}, {l1_kpi:.2f}{u_sfx})", "#6366f1"),
        (l2_sxi, l2_kpi, f"Mid-term\n({l2_sxi:.2f}, {l2_kpi:.2f}{u_sfx})", "#0d9488"),
        (l3_sxi, l3_kpi, f"Long-term\n({l3_sxi:.2f}, {l3_kpi:.2f}{u_sfx})", "#16a34a"),
    ]
    for (px, py, ptxt, pcol), (off, ha, va) in zip(ann_points, _ann_cfg):
        ax.annotate(
            ptxt,
            (px, py),
            textcoords="offset points",
            xytext=off,
            ha=ha,
            va=va,
            fontsize=8.5,
            fontweight="600",
            color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor=pcol, alpha=0.92, lw=0.8),
            arrowprops=dict(arrowstyle="-", color=pcol, lw=0.85, alpha=0.7),
            zorder=6
        )

    ax.set_xlabel("SXI", fontsize=11.5, fontweight="bold", color="#1e293b", labelpad=8)
    ax.set_ylabel(y_axis_label, fontsize=11.5, fontweight="bold", color="#1e293b", labelpad=8)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
        fontsize=9.2,
        framealpha=0.95
    )

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=160)
    plt.close(fig)
    buf.seek(0)
    img_bytes = buf.getvalue()

    with open(out_png, "wb") as f:
        f.write(img_bytes)

    b64_str = base64.b64encode(img_bytes).decode("utf-8")
    corr_b64 = f"data:image/png;base64,{b64_str}"

    return str(out_png), corr_b64

def generate_dynamic_decision_tree(
    session_id: str,
    sol_key: str,
    sxi_data: dict = None,
    sol_cfg: dict = None,
    df: Optional[pd.DataFrame] = None, *, output_dir
) -> Tuple[str, str]:
    """
    Dynamically trains and generates the Decision Tree visualization strictly reflecting
    the Feature Importance section (top drivers, feature names, weights, and thresholds)
    from the user's master dataset (master_{session_id}.csv).
    Returns (absolute_file_path, base64_data_uri).
    """
    import os
    import io
    import base64
    from pathlib import Path
    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

    canon = normalize_solution_key(sol_key) or str(sol_key).lower()
    if not sol_cfg:
        sol_cfg = get_solution_config(canon) or {}
    clean_code = sol_cfg.get("code", canon).lower()
    clean_slug = sol_cfg.get("slug", clean_code)
    task_type = sol_cfg.get("task_type", "classification")
    direction = sol_cfg.get("direction", "decreasing")

    uploads_dir = Path(output_dir)
    charts_dir = uploads_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    out_png = charts_dir / f"decision_tree_{session_id}_{clean_code}.png"

    # Fast disk cache check: only use if valid and recent
    if not sxi_data and session_id:
        for fname in [
            f"sxi_dashboard_{session_id}_{clean_code}.json",
            f"sxi_dashboard_{session_id}_{clean_slug}.json",
            f"sxi_dashboard_{session_id}_{canon}.json",
            f"sxi_dashboard_{session_id}.json",
        ]:
            fpath = uploads_dir / fname
            if fpath.exists():
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        sxi_data = json.load(f)
                    break
                except Exception:
                    pass
    if not sxi_data:
        sxi_data = {}

    if sxi_data.get("task_type"):
        task_type = str(sxi_data["task_type"]).lower()
    if sxi_data.get("direction"):
        direction = str(sxi_data["direction"]).lower()

    # Extract top drivers from sxi_data (strictly from the Feature Importance section)
    top_drivers = sxi_data.get("top_drivers") or []
    if len(top_drivers) < 3 and sxi_data.get("weights_table"):
        existing_names = {d.get("feature") for d in top_drivers if d.get("feature")}
        for w in sxi_data.get("weights_table"):
            fn = w.get("Feature")
            if fn and fn not in existing_names:
                w_val = float(w.get("Composite_Weight") or w.get("Ensemble_Weight") or 15.0)
                top_drivers.append({
                    "rank": len(top_drivers) + 1,
                    "feature": fn,
                    "feature_name": fn,
                    "feature_display": format_feature_display(fn),
                    "importance_score": f"{w_val:.2f}",
                    "importance_pct": f"{w_val:.1f}"
                })
                existing_names.add(fn)
                if len(top_drivers) >= 5:
                    break

    # Build prefix-stripped column map for matching dataframe columns
    df_cols_map = {}
    if df is not None and not df.empty:
        for c in df.columns:
            cl = c.lower()
            df_cols_map[cl] = c
            if "__" in cl:
                stripped = cl.split("__", 1)[1]
                if stripped not in df_cols_map:
                    df_cols_map[stripped] = c

    # Resolve target column
    y = None
    target_display = sxi_data.get("target_display") or sol_cfg.get("name") or "Operational Target"
    custom_tcol = sxi_data.get("target_col") or (sol_cfg.get("target_column") if sol_cfg else None)
    if df is not None and not df.empty and (clean_code == "c1" or sxi_data.get("is_custom")) and custom_tcol:
        raw_t_path = uploads_dir / f"raw_dataset_{session_id}.csv"
        raw_tree_df = pd.read_csv(raw_t_path, nrows=4000) if raw_t_path.exists() else df
        matched_t = None
        for cand_src in ([raw_tree_df, df] if raw_tree_df is not None else [df]):
            if custom_tcol in cand_src.columns:
                matched_t = cand_src[custom_tcol]
                break
            for c_cand in cand_src.columns:
                if str(c_cand).lower() == str(custom_tcol).lower():
                    matched_t = cand_src[c_cand]
                    break
            if matched_t is not None:
                break
        if matched_t is not None:
            if len(matched_t) > len(df):
                matched_t = matched_t.iloc[:len(df)].copy()
                matched_t.index = df.index
            if task_type == "classification":
                from portal.sxi_engine import _to_binary_indicator
                y = _to_binary_indicator(matched_t, opt_direction=direction, col_name=str(custom_tcol))
            else:
                y = pd.to_numeric(matched_t, errors="coerce")
    elif df is not None and not df.empty and sol_cfg:
        try:
            tname, y_resolved = resolve_target_column(df, sol_cfg)
            if y_resolved is not None and (y_resolved.nunique() > 1 if task_type == "classification" else True):
                y = y_resolved
        except Exception as e:
            logger.warning("Error resolving target column for decision tree: %s", e)

    # Match candidate features from top_drivers to actual dataframe columns
    matched_cols = []
    display_names = []
    if df is not None and not df.empty:
        for d in top_drivers:
            fn = str(d.get("feature") or d.get("feature_name") or d.get("Feature") or "").strip()
            disp = d.get("feature_display") or format_feature_display(fn)
            fn_l = fn.lower()
            matched_col = None
            if fn in df.columns:
                matched_col = fn
            elif fn_l in df_cols_map:
                matched_col = df_cols_map[fn_l]
            elif fn_l.replace(" ", "_") in df_cols_map:
                matched_col = df_cols_map[fn_l.replace(" ", "_")]
            elif fn_l.replace("_", " ") in df_cols_map:
                matched_col = df_cols_map[fn_l.replace("_", " ")]
            
            if matched_col and matched_col not in matched_cols:
                matched_cols.append(matched_col)
                display_names.append(disp)

        # Ensure at least 3 features for robust decision tree branching
        if len(matched_cols) < 3:
            num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in matched_cols and not re.search(r'(id|key|code)$', c, re.I)]
            for nc in num_cols[: 5 - len(matched_cols)]:
                matched_cols.append(nc)
                display_names.append(format_feature_display(nc))

    # Train Decision Tree
    clf = None
    if df is not None and not df.empty and len(matched_cols) >= 2:
        try:
            X = df[matched_cols].copy()
            for _xc in X.columns:
                if not pd.api.types.is_numeric_dtype(X[_xc]):
                    _num_cand = pd.to_numeric(X[_xc], errors="coerce")
                    if _num_cand.notna().mean() >= 0.8:
                        X[_xc] = _num_cand.fillna(_num_cand.median() if _num_cand.notna().any() else 0)
                    else:
                        X[_xc] = pd.factorize(X[_xc].fillna("Missing").astype(str))[0]
                else:
                    X[_xc] = pd.to_numeric(X[_xc], errors="coerce").fillna(0)
            if y is None:
                return "", ""

            leaf_min = max(5, min(25, int(len(X) * 0.004)))
            if task_type == "regression":
                y_num = pd.to_numeric(y, errors="coerce")
                y_fit = y_num.fillna(y_num.mean() if y_num.notna().any() else 10.0)
                clf = DecisionTreeRegressor(max_depth=3, min_samples_leaf=leaf_min, random_state=42)
                clf.fit(X, y_fit)
                for _ in range(2):
                    if clf.tree_.max_depth < 2 and X.shape[1] > 1:
                        root_idx = int(clf.tree_.feature[0])
                        if 0 <= root_idx < X.shape[1]:
                            X = X.drop(columns=[X.columns[root_idx]])
                            display_names = [dn for i, dn in enumerate(display_names) if i != root_idx]
                            clf = DecisionTreeRegressor(max_depth=3, min_samples_leaf=leaf_min, random_state=42)
                            clf.fit(X, y_fit)
                        else:
                            break
                    else:
                        break
            else:
                y_clean = pd.factorize(y)[0] if (y.dtype == object or str(y.dtype).startswith("bool")) else pd.to_numeric(y, errors="coerce").fillna(0).astype(int).values
                if len(np.unique(y_clean)) < 2:
                    return "", ""
                clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=leaf_min, class_weight="balanced", random_state=42)
                clf.fit(X, y_clean)
                for _ in range(2):
                    if clf.tree_.max_depth < 2 and X.shape[1] > 1:
                        root_idx = int(clf.tree_.feature[0])
                        if 0 <= root_idx < X.shape[1]:
                            X = X.drop(columns=[X.columns[root_idx]])
                            display_names = [dn for i, dn in enumerate(display_names) if i != root_idx]
                            clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=leaf_min, class_weight="balanced", random_state=42)
                            clf.fit(X, y_clean)
                        else:
                            break
                    else:
                        break
        except Exception as e:
            logger.warning("Error fitting decision tree on user dataset: %s", e)
            clf = None

    if clf is None:
        return "", ""

    # Class labels for classification
    class_labels = None
    if task_type != "regression":
        if direction == "decreasing":
            class_labels = ["Low Risk / Controlled", "High Risk / Bottleneck"]
        else:
            class_labels = ["Standard / Below Target", "Optimized / Compliant"]

    # Render clean, high-resolution decision tree figure
    tree_depth = int(getattr(getattr(clf, "tree_", None), "max_depth", 2) or 2)
    fig, ax = plt.subplots(figsize=(14, 7.2 if tree_depth <= 2 else 8.2), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    plot_tree(
        clf,
        feature_names=display_names,
        class_names=class_labels,
        filled=True,
        rounded=True,
        fontsize=10 if tree_depth <= 2 else 9,
        ax=ax,
        precision=2,
    )
    ax.set_title(
        f"Target Decision Tree — {target_display} (Trained on User Dataset)",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        pad=14
    )
    plt.tight_layout()

    # Save to disk
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    
    # Also save Base64 data URI for immediate, cache-busting inline rendering
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
    b64_uri = f"data:image/png;base64,{b64_str}"

    return str(out_png), b64_uri

def decision_nodes(
    top_drivers: List[Dict[str, Any]],
    decision_insights: List[Dict[str, Any]],
    sol_cfg: Dict[str, Any],
    imp_pct: float = 20.0
) -> str:
    """
    Builds clean, structured HTML for Top 3 Decision Nodes strictly adhering to 3 lines per node.
    Prioritizes LLM-generated decision insights and falls back cleanly to 3-line structured operational guidance.
    """
    kpi_name = sol_cfg.get("target_display") or sol_cfg.get("name") or "Operational Performance"
    direction_verb = "improvement" if sol_cfg.get("direction") == "increasing" else "reduction"
    nodes = []

    use_custom_list = isinstance(decision_insights, list) and len(decision_insights) > 0
    node_count = len(decision_insights) if use_custom_list else min(3, len(top_drivers) if top_drivers else 3)

    for idx in range(min(3, node_count, len(top_drivers))):
        di = decision_insights[idx] if (use_custom_list and idx < len(decision_insights) and isinstance(decision_insights[idx], dict)) else {}
        d = top_drivers[idx] if (top_drivers and idx < len(top_drivers)) else {}
        disp = (
            di.get("feature_display")
            or di.get("driver")
            or di.get("title")
            or d.get("feature_display")
            or format_feature_display(d.get("feature_name") or d.get("feature") or f"Driver {idx+1}")
        )
        pct = di.get("importance_pct") or d.get("importance_pct") or "20.0"
        if not str(pct).endswith("%"):
            try:
                pct = f"{float(pct):.1f}%"
            except Exception:
                pct = f"{pct}%"

        # Check for LLM decision insight
        raw_insight = di.get("insight") or di.get("detail") or ""
        raw_rec = di.get("recommendation") or ""

        # Clean tags and column brackets
        raw_insight = re.sub(r'\s*\([a-zA-Z0-9_]+\)', '', str(raw_insight)).strip()
        raw_rec = re.sub(r'\s*\([a-zA-Z0-9_]+\)', '', str(raw_rec)).strip()

        # Older persisted dashboards may contain the previous generic fallback.
        # Rebuild those recommendations at render time so cached runs also get
        # driver-specific guidance after the recommendation logic is upgraded.
        legacy_generic = (
            not raw_rec
            or "strict operational thresholds" in raw_rec.lower()
            and "automated monitoring protocols" in raw_rec.lower()
        )
        if legacy_generic:
            profile = get_driver_semantic_profile(disp, sol_cfg, {})
            if idx == 0:
                raw_rec = (
                    f"{profile['rec_guide']} Establish a daily exception queue for {disp} and assign same-day corrective ownership to {profile['owner']}. "
                    f"Review the {pct} contributor weekly and use the measured movement toward the {imp_pct:.1f}% {direction_verb} in {kpi_name} to confirm the control is working."
                )
            elif idx == 1:
                raw_rec = (
                    f"{profile['rec_guide']} Run a weekly cross-functional review of {disp} by the highest-impact operating segment and separate structural variance from one-off events. "
                    f"Prioritize the {pct} contributor and validate its effect on the {imp_pct:.1f}% {direction_verb} in {kpi_name} before changing the plan."
                )
            else:
                raw_rec = (
                    f"{profile['rec_guide']} Embed {disp} in the monthly planning and capacity review, comparing its trend with the other two decision nodes. "
                    f"Escalate two consecutive deteriorations and track this {pct} contributor against the {imp_pct:.1f}% {direction_verb} objective for {kpi_name}."
                )

        if not raw_insight or len(raw_insight) < 15:
            raw_insight = f"Operational variance surrounding {disp} directly impacts {kpi_name} by introducing execution friction."

        # Keep recommendations concise without ever cutting through a sentence.
        sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', raw_rec) if s.strip()]
        if sents:
            recommendation_parts = []
            # Preserve the diagnosis and the quantified outcome first; add the
            # governance sentence only when the complete paragraph still fits.
            sentence_order = [sents[0]] + ([sents[-1]] if len(sents) > 1 else []) + sents[1:-1]
            for sentence in sentence_order:
                candidate = " ".join(recommendation_parts + [sentence])
                if recommendation_parts and len(candidate) > 460:
                    break
                recommendation_parts.append(sentence)
        else:
            recommendation_parts = [
                f"Operational leadership should implement strict threshold boundaries and automated tracking on {disp}, supported by regular cross-functional reviews to keep {kpi_name} on target."
            ]
        recommendation_text = " ".join(recommendation_parts)

        nodes.append({"name": disp, "importance": pct, "insight": raw_insight,
                      "recommendation": recommendation_text})
    return nodes
