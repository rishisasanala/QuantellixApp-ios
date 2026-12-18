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

TABS = ("EDA", "Score", "Correlate", "Decision Tree", "Predictions", "Improve", "Agentic")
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

    tables, _ = ingest_files([str(path)], nrows=MAX_ROWS + 1)
    if sum(len(table.df) for table in tables) > MAX_ROWS:
        raise ValueError("Use a dataset with no more than 20,000 rows.")
    frame = tables[0].df if len(tables) == 1 else merge_tables(tables)[0]
    if frame.empty or len(frame) > MAX_ROWS or len(frame.columns) < 2:
        raise ValueError("Use 1–20,000 data rows and at least two columns.")
    return frame


def _eda(frame):
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "missing_cells": int(frame.isna().sum().sum()),
        "column_summary": {
            column: {"type": str(frame[column].dtype), "missing": int(frame[column].isna().sum())}
            for column in frame.columns
        },
    }


def _load_shell():
    roots = Path(__file__).resolve().parents
    configured = os.environ.get("SRIYA_SHELL_ROOT")
    bundled = Path(__file__).resolve().parent / "shell_runtime"
    candidates = [Path(configured)] if configured else [
        bundled, *(root / "shell_v1_3" for root in roots)
    ]
    shell = next(
        (
            root for root in candidates
            if any((root / "portal" / name).is_file() for name in ("sxi_engine.py", "sxi_engine.pyc"))
        ),
        None,
    )
    if shell is None:
        raise ValueError("The Sell 2 Ship engine is unavailable. Set SRIYA_SHELL_ROOT to shell_v1_3.")
    if shell == bundled:
        os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    if str(shell) not in sys.path:
        sys.path.insert(0, str(shell))


def suggested_targets(frame):
    _load_shell()
    from portal.sxi_engine import list_custom_target_candidates

    candidates = list_custom_target_candidates(frame, max_candidates=8)
    if candidates:
        return candidates
    return [{"target_col": column} for column in frame.columns
            if frame[column].nunique(dropna=True) > 1][:8]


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


def run_sell(path: Path, code: str, *, target: str | None = None, direction: str = "Decrease",
             agent: HostedAgent | None = None, on_agent_start=None, csv_path: Path | None = None):
    """Run the bundled v1.3 workflow and collect display data before cleanup."""
    _load_shell()
    from portal.agents.agent1 import run_agent1_pipeline
    from portal.agents.react_dashboard_bridge import get_or_run_react_agent_dashboard
    from portal.agents.sanity_check import run_sanity_check
    from portal.agents.step1_reporting import get_step1_report
    from portal.agents.step4_financial import align_step4_financial
    from portal.dataset_validator import DatasetIncompatibleError
    from portal.sxi_engine import build_custom_solution_config, get_solution_config, run_sxi_optimization

    run_id = uuid4().hex
    with TemporaryDirectory(prefix="sriya-run-") as work:
        agent1 = run_agent1_pipeline([str(path)], work, session_id=run_id, selected_solutions=[code.lower()])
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
            custom = build_custom_solution_config(raw, target, direction=direction)
            selected = [custom]
            meta = {"solution_keys": ["c1"], "custom_solution_cfg": custom}
            (Path(work) / f"session_meta_{run_id}.json").write_text(json.dumps(meta), encoding="utf-8")
        try:
            result = run_sxi_optimization(
                agent1["sxi_df"], code.lower(), output_dir=work,
                session_id=run_id, dataset_name=path.name, raw_df=raw, custom_cfg=custom,
            )
        except DatasetIncompatibleError as error:
            raise ValueError(str(error)) from error
        if csv_path is not None and result.get("download_csv_url"):
            artifact = Path(work) / f"{result['run_id']}_optimization_results.csv"
            shutil.copyfile(artifact, csv_path)
        dashboard = result.get("dashboard_data") or {}
        if on_agent_start is not None:
            on_agent_start()
        current = active_agent.set(agent)
        try:
            agentic = get_or_run_react_agent_dashboard(
                session_id=run_id, primary_code=code, master_df=raw,
                focal_solutions=[code], uploads_dir=work, selected_solutions=selected,
            ) or {}
            anomalies = get_step1_report(raw, code, run_id, work)
        finally:
            active_agent.reset(current)
        providers = dict.fromkeys(
            provider for provider in (
                agentic.get("analysis_provider"),
                (agentic.get("step4_generation") or {}).get("provider"),
                (anomalies.get("generation") or {}).get("provider"),
            )
            if provider and "Local Python" not in provider
        )
        if providers:
            source = ", ".join(providers)
        elif agent is not None:
            source = "Local Python · hosted narration unavailable or could not be validated"
        else:
            source = "Local Python"
        agent_sections = agentic.get("step_info") or {}
        agent_findings = {
            agent_sections[f"step{step}_name"]: agent_sections[f"step{step}_sub"]
            for step in range(1, 5)
            if agent_sections.get(f"step{step}_name") and agent_sections.get(f"step{step}_sub")
        }
        drivers = agentic.get("agentic_interpret_drivers") or []
        impact = agentic.get("agentic_propagation_info") or {}
        scenarios = agentic.get("agentic_remediation_scenarios") or []
        aligned = align_step4_financial(code, anomalies, scenarios, drivers=drivers)
        if aligned:
            scenarios = aligned["scenarios"]
        qa = run_sanity_check(df=raw, code=code, step1_report=anomalies, drivers=drivers,
                              propagation_info=impact, scenarios=scenarios, telemetry=None)
        eda = _eda(raw)
        summary = agent1["eda_summary"]
        eda["charts"] = [
            {"title": chart["title"], "png": b64encode(Path(chart["path"]).read_bytes()).decode("ascii")}
            for chart in summary.get("charts", []) if Path(chart["path"]).is_file()
        ]
        for key in ("numeric_kpi_stats", "segment_profiles", "deep_insights", "time_series_summary"):
            eda[key] = summary.get(key)
        correlation, tree = _model_visuals(
            result, agent1["sxi_df"], run_id, work, custom or get_solution_config(code.lower()),
        )
        target_name = result.get("target_name") or result.get("target_display")
        unit = (result.get("kpi_unit") or "").strip()
        current = result.get("baseline_kpi")
        goal = result.get("optimized_kpi")
        return dict(zip(TABS, (
            eda,
            {"solution": result.get("solution_name"), "task_type": result.get("task_type"),
             "target": target_name, "goal": result.get("direction"),
             f"Current {target_name}": f"{current} {unit}".strip() if current is not None else None,
             f"Target {target_name}": f"{goal} {unit}".strip() if goal is not None else None,
             "current_sxi": result.get("current_sxi_score"), "target_sxi": result.get("target_sxi_score")},
            correlation,
            tree,
            {"task_type": result.get("task_type"), "metrics": result.get("model_performance") or {},
             "rows": result.get("predictions") or dashboard.get("predictions") or []},
            {"recommended_action": dashboard.get("recommended_action"), "scenarios": scenarios},
            {"analysis_source": source, "executive_findings": agent_findings,
             "anomaly_audit": anomalies.get("summary"), "drivers": drivers,
             "downstream_impact": impact, "scenarios": scenarios, "qa": qa},
        )))
