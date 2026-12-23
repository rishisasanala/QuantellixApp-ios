"""Analysis adapters and the dashboard result contract."""

from base64 import b64encode
import json
import os
import re
import shutil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd

from narration import HostedAgent, active_agent

CATALOGUE = json.loads((Path(__file__).parent / "assets" / "catalogue.json").read_text(encoding="utf-8"))
SOLUTION_TITLES = {item["badge"]: item["display_name"] for item in CATALOGUE}

TABS = ("EDA", "Score", "Correlation Chart", "Decision Tree", "Predictions", "Improve", "Agentic Summary")
MAX_UPLOAD_MB = 50
MAX_BYTES = MAX_UPLOAD_MB * 1024 * 1024
UPLOAD_LIMIT_MESSAGE = f"Choose a file up to {MAX_UPLOAD_MB} MB."
MAX_ROWS = 20_000


def _model_visuals(result, frame, session_id, output_dir, config):
    from portal.mobile_dashboard_charts import (
        decision_nodes, generate_dynamic_decision_tree, generate_order_execution_correlation_chart,
    )

    data = result["dashboard_data"]
    code = result["solution_code"].lower()
    _, correlation = generate_order_execution_correlation_chart(
        session_id, code, data, config, output_dir=output_dir,
    )
    _, tree = generate_dynamic_decision_tree(
        session_id, code, data, config, df=frame, output_dir=output_dir,
    )
    drivers = (result.get("top_drivers") or [])[:5]
    return {"png": correlation.partition(",")[2]}, {
        "png": tree.partition(",")[2],
        "features": [(driver["feature_display"], float(driver["importance_pct"])) for driver in drivers],
        "descriptions": decision_nodes(
            drivers, data.get("decision_insights"), config,
            abs(float(result["improvement_pct"])),
        ),
    }


def read_dataset(path: Path) -> pd.DataFrame:
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(UPLOAD_LIMIT_MESSAGE)
    if path.suffix.lower() not in {".csv", ".xlsx"}:
        raise ValueError("Choose a CSV or XLSX file.")

    _load_shell()
    from portal.agents.agent1.ingestion import ingest_files
    from portal.agents.agent1.merge_engine import merge_tables

    tables, _ = ingest_files([str(path)], nrows=MAX_ROWS)
    if sum(len(table.df) for table in tables) >= MAX_ROWS:
        raise ValueError("Use a dataset with fewer than 20,000 rows.")
    frame = tables[0].df if len(tables) == 1 else merge_tables(tables)[0]
    if frame.empty or len(frame) >= MAX_ROWS or len(frame.columns) < 2:
        raise ValueError("Use 1–19,999 data rows and at least two columns.")
    return frame


def _eda(frame):
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "missing_cells": int(frame.isna().sum().sum()),
    }


def _load_shell():
    roots = Path(__file__).resolve().parents
    configured = os.environ.get("SRIYA_SHELL_ROOT")
    bundled = Path(__file__).resolve().parent / "shell_runtime"
    candidates = [Path(configured)] if configured else [
        bundled, *(root / "Sell-2-Ship-final" for root in roots)
    ]
    shell = next(
        (
            root for root in candidates
            if any((root / "portal" / name).is_file() for name in ("sxi_engine.py", "sxi_engine.pyc"))
        ),
        None,
    )
    if shell is None:
        raise ValueError("The Sell 2 Ship engine is unavailable. Set SRIYA_SHELL_ROOT to Sell-2-Ship-final.")
    if shell == bundled:
        os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    if str(shell) not in sys.path:
        sys.path.insert(0, str(shell))


def suggested_targets(frame):
    _load_shell()
    from portal.sxi_engine import list_dynamic_target_candidates

    profiles = list_dynamic_target_candidates(frame)
    return sorted(
        (item for item in profiles if frame[item["target_col"]].nunique(dropna=True) > 1),
        key=lambda item: item["target_col"].casefold(),
    )


def target_profile(frame, column):
    _load_shell()
    from portal.sxi_engine import inspect_dynamic_target_column
    return inspect_dynamic_target_column(frame, column)


def match_target(columns, text):
    query = text.strip().strip("`")
    exact = [column for column in columns if column.casefold() == query.casefold()]
    if len(exact) == 1:
        return exact[0]
    normalized = re.sub(r"[^a-z0-9]", "", query.casefold())
    matches = [column for column in columns
               if re.sub(r"[^a-z0-9]", "", column.casefold()) == normalized]
    return matches[0] if normalized and len(matches) == 1 else None


def run_other(path: Path, target: str, direction: str, **kwargs):
    return run_sell(path, "C1", target=target, direction=direction, **kwargs)


def format_metric(value, unit):
    number = f"{value:g}"
    if unit in ("%", ""):
        return number + unit
    if unit in ("$", "₹", "€", "£"):
        return unit + number
    return f"{number} {unit}"


def _prediction_error_unit(code, result, dashboard):
    from portal.sxi_engine import inspect_dynamic_target_column

    target = result.get("target_name") or dashboard.get("target_col") or ""
    units = {
        "usd": "$", "eur": "€", "gbp": "£", "inr": "₹",
        "day": "days", "days": "days", "d": "days",
        "hour": "hours", "hours": "hours", "hr": "hours", "hrs": "hours", "h": "hours",
        "minute": "min", "minutes": "min", "min": "min", "mins": "min",
        "second": "s", "seconds": "s", "sec": "s", "s": "s", "ms": "ms",
        "kg": "kg", "g": "g", "km": "km", "m": "m", "cm": "cm", "mm": "mm",
        "units": "units", "items": "items", "%": "%",
    }
    for symbol in ("$", "€", "£", "₹"):
        if symbol in target:
            return symbol
    explicit = re.search(r"(?:\[([^\]]+)\]|\(([^()]+)\)|[_\s]([A-Za-z%]+))\s*$", target)
    if explicit:
        tag = next(part for part in explicit.groups() if part is not None).strip().lower()
        if tag in units:
            return units[tag]
    configured = (result.get("kpi_unit") or dashboard.get("kpi_unit_clean") or "").strip()
    if configured:
        return units.get(configured.lower(), configured)
    if code == "G2":
        return "$"  # The desktop Revenue dashboard formats these errors in dollars.
    return inspect_dynamic_target_column(None, target)["kpi_unit"].strip()


def _recommended_action(action):
    if not isinstance(action, dict):
        return action
    fields = (
        ("action", "recommendation"),
        ("business_impact", "impact"),
        ("suggestion_method", "method"),
        ("proposed_solution", "solution"),
    )
    result = {}
    if action.get("insights"):
        result["insight"] = action["insights"]
    for primary, fallback in fields:
        value = action.get(primary) or action.get(fallback)
        if value:
            result[primary] = value
    return result


def run_sell(path: Path, code: str, *, target: str | None = None, direction: str = "Decrease",
             agent: HostedAgent | None = None, on_progress=None, csv_path: Path | None = None):
    """Run the bundled Sell-2-Ship workflow and collect display data before cleanup."""
    _load_shell()
    from portal.agents.agent1 import run_agent1_pipeline
    from portal.agents.react_dashboard_bridge import get_or_run_react_agent_dashboard
    from portal.agents.step1_reporting import get_step1_report
    from portal.dataset_validator import DatasetIncompatibleError
    from portal.sxi_engine import build_dynamic_solution_config, get_solution_config, run_sxi_optimization

    run_id = uuid4().hex
    with TemporaryDirectory(prefix="sriya-run-") as work:
        agent1 = run_agent1_pipeline([str(path)], work, session_id=run_id, selected_solutions=[code.lower()], on_progress=on_progress)
        readiness = agent1["readiness_report"]
        if code != "C1" and readiness["counts"].get("blocked"):
            row = next(iter(readiness.get("solutions", [])), {})
            raise ValueError(f"{code} readiness blocked this file. {row.get('reason') or 'Check the required dataset columns and values.'}")
        raw = agent1["raw_df"]
        selected = [{"code": code}]
        custom = None
        if code == "C1":
            if target not in raw.columns or raw[target].nunique(dropna=True) < 2:
                raise ValueError("Choose a target with at least two distinct values after cleaning.")
            custom = build_dynamic_solution_config(raw, target, direction=direction)
            selected = [custom]
            meta = {"solution_keys": ["c1"], "custom_solution_cfg": custom}
            (Path(work) / f"session_meta_{run_id}.json").write_text(json.dumps(meta), encoding="utf-8")
        if on_progress:
            on_progress(4)
        token = active_agent.set(agent)
        try:
            result = run_sxi_optimization(
                agent1["sxi_df"], code.lower(), output_dir=work,
                session_id=run_id, dataset_name=path.name, raw_df=raw, custom_cfg=custom,
            )
        except DatasetIncompatibleError as error:
            raise ValueError(str(error)) from error
        finally:
            active_agent.reset(token)
        if csv_path is not None:
            shutil.copyfile(agent1["sxi_csv_path"], csv_path)
        dashboard = result.get("dashboard_data") or {}
        if on_progress:
            on_progress(5)
        current = active_agent.set(agent)
        try:
            agentic = get_or_run_react_agent_dashboard(
                session_id=run_id, primary_code=code, master_df=raw,
                focal_solutions=[code], uploads_dir=work, selected_solutions=selected,
            ) or {}
            anomalies = get_step1_report(raw, code, run_id, work)
        finally:
            active_agent.reset(current)
        drivers = agentic.get("agentic_interpret_drivers") or []
        impact = agentic.get("agentic_propagation_info") or {}
        related = {
            title: [{"title": entry.get("dashboard_name") or entry.get("dashboard_code"),
                     "text": entry.get("detail")}
                    for entry in impact.get(f"{key}_items", []) if isinstance(entry, dict)
                    and (entry.get("dashboard_name") or entry.get("dashboard_code")) and entry.get("detail")]
            for key, title in (("upstream", "Upstream"), ("downstream", "Downstream"))
        }
        driver_names = ("PRIMARY DRIVER #1", "SYSTEMIC DRIVER #2", "OPERATIONAL CONTRIBUTOR #3")
        console = {
            "Deep Search": {name.title(): anomalies.get(name) for name in ("what", "when", "where")},
            "Interpret": {
                rank: {
                    "name": driver.get("name"),
                    "Detailed Finding": driver.get("detailed_finding") or driver.get("finding"),
                    "Remediation Pivot": driver.get("remediation_pivot"),
                }
                for rank, driver in zip(driver_names, drivers)
            },
            **({"Reason": related} if code != "C1" else {}),
            "Explore": {
                f"Scenario {item['level']}": {
                    "Title": item.get("title"),
                    "Recommended": True if item.get("is_recommended") else None,
                    "Proposal Source": {"llm": "AI-generated proposal", "template": "Template fallback proposal"}.get(item.get("generation_source")),
                    "Horizon": item.get("horizon"),
                    "Owner": item.get("owner"),
                    "Steps": item.get("bullets"),
                    "Trade-Off Evaluation": {
                        label: item["trade_offs"][key]
                        for key, label in (
                            ("recovery", "Projected Recovery"),
                            ("effort_cost", "Effort / Cost" if code == "C1" else "Effort / Capex"),
                            ("timeline", "Implementation"),
                            ("confidence", "AI Feasibility"),
                        )
                        if (item.get("trade_offs") or {}).get(key)
                    },
                }
                for item in (agentic.get("agentic_remediation_scenarios") or [])
                if isinstance(item, dict) and item.get("level") in {"L1", "L2", "L3"}
            },
        }
        recommendation = _recommended_action(dashboard.get("recommended_action"))
        eda = _eda(raw)
        summary = agent1["eda_summary"]
        eda["charts"] = [
            {"title": chart["title"], "png": b64encode(Path(chart["path"]).read_bytes()).decode("ascii")}
            for chart in summary.get("charts", []) if Path(chart["path"]).is_file()
        ]
        eda["numeric_kpi_stats"] = summary.get("numeric_kpi_stats")
        eda["deep_insights"] = [
            {key: insight[key] for key in ("badge", "headline", "detail", "impact") if insight.get(key)}
            for insight in (summary.get("deep_insights") or [])
        ]
        correlation, tree = _model_visuals(
            result, agent1["sxi_df"], run_id, work, custom or get_solution_config(code.lower()),
        )
        target_name = dashboard.get("target_display") or result.get("target_display") or result.get("target_name")
        unit = (result.get("kpi_unit") or "").strip()
        current = result.get("baseline_kpi")
        goal = result.get("optimized_kpi")
        goal_direction = {"decreasing": "Decrease", "increasing": "Increase"}[dashboard["direction"]]
        model_metrics = dict(result.get("model_performance") or {})
        calibrated = model_metrics.pop("desktop_calibrated", False)
        error_unit = _prediction_error_unit(code, result, dashboard)
        error_metrics = {
            label: format_metric(model_metrics[key], suffix)
            for label, key, suffix in (("WMAPE", "wmape", "%"), ("RMSE", "rmse", error_unit), ("MAE", "mae", error_unit))
            if model_metrics.get(key) is not None
        }
        return dict(zip(TABS, (
            eda,
            {"solution": SOLUTION_TITLES.get(code, result.get("solution_name")), "task_type": result.get("task_type"),
             "target": target_name, "goal": goal_direction,
             f"Current {target_name}": f"{current} {unit}".strip() if current is not None else None,
             f"Target {target_name}": f"{goal} {unit}".strip() if goal is not None else None,
             "current_sxi": result.get("current_sxi_score"), "target_sxi": result.get("target_sxi_score")},
            correlation,
            tree,
            {"task_type": result.get("task_type"), "metrics": model_metrics, "formatted_errors": error_metrics, "desktop_calibrated": calibrated,
             "rows": result.get("predictions") or dashboard.get("predictions") or []},
            {"recommended_action": recommendation,
             "generation_source": (dashboard.get("recommended_action") or {}).get("generation_source")
             if isinstance(dashboard.get("recommended_action"), dict) else None},
            console,
        )))
