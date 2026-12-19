"""
Agent 1 End-to-End Standalone Pipeline Orchestrator.
Runs ingestion -> lossless merge -> leakage-safe cleaning -> dual CSV outputs -> upgraded EDA.
"""

import json
import os
import uuid
from typing import Any, Dict, List, Optional, Set

from .cleaning import clean_and_preprocess
from .eda_engine import run_upgraded_eda
from .ingestion import ingest_files
from .merge_engine import merge_tables
from .readiness import evaluate_solution_readiness


def run_agent1_pipeline(
    file_paths: List[str],
    output_dir: str,
    session_id: Optional[str] = None,
    extra_protected_cols: Optional[Set[str]] = None,
    save_csvs: bool = True,
    selected_solutions: Optional[List[str]] = None,
    on_progress=None,
) -> Dict[str, Any]:
    """
    Execute the complete Agent 1 pipeline on 1..N CSV/Excel files.
    Returns paths, audits, and DataFrames.
    """
    if not session_id:
        session_id = uuid.uuid4().hex[:10]

    session_dir = os.path.join(output_dir, f"session_{session_id}")
    os.makedirs(session_dir, exist_ok=True)

    # 1. Multi-file ingestion & schema profiling
    if on_progress:
        on_progress("Reading dataset and checking columns…")
    tables, ingestion_summary = ingest_files(file_paths)

    # 2. Intelligent lossless merge (with & without primary key)
    if on_progress:
        on_progress("Preparing and preprocessing the dataset…")
    merged_df, merge_audit = merge_tables(tables)

    # 3. Leakage-safe cleaning & dual-output preprocessing
    raw_df, sxi_df, cleaning_audit = clean_and_preprocess(
        merged_df, extra_protected_cols=extra_protected_cols
    )

    raw_csv_path = os.path.join(session_dir, "total.csv")
    sxi_csv_path = os.path.join(session_dir, f"master_{session_id}.csv")
    if save_csvs:
        raw_df.to_csv(raw_csv_path, index=False)
        sxi_df.to_csv(sxi_csv_path, index=False)

    column_roles = cleaning_audit.pop("column_roles", {})

    # 4. Upgraded Automated EDA
    if on_progress:
        on_progress("Generating exploratory data analysis…")
    eda_summary = run_upgraded_eda(
        raw_df=raw_df,
        sxi_df=sxi_df,
        ingestion_summary=ingestion_summary,
        merge_audit=merge_audit,
        cleaning_audit=cleaning_audit,
        output_dir=session_dir,
        session_id=session_id,
    )

    # 5. 3-Tier Solution Readiness Gate
    readiness_report = evaluate_solution_readiness(raw_df, selected_codes=selected_solutions)

    # 6. Persist machine-readable Data Contract for downstream SXI & Agent 2
    slug_by_name = {t["name"]: t["slug"] for t in ingestion_summary.get("tables", [])}
    column_to_modules: Dict[str, List[str]] = {}
    for tbl_name, col_map in merge_audit.get("column_lineage", {}).items():
        slug = slug_by_name.get(tbl_name, tbl_name)
        for _orig, final_col in col_map.items():
            column_to_modules.setdefault(final_col, [])
            if slug not in column_to_modules[final_col]:
                column_to_modules[final_col].append(slug)

    module_manifest = [
        {
            "name": t["name"],
            "slug": t["slug"],
            "rows": t["rows"],
            "columns": t["columns"],
            "domain": t["domain"],
        }
        for t in ingestion_summary.get("tables", [])
    ]

    data_contract_path = os.path.join(session_dir, "data_contract.json")
    data_contract = {
        "session_id": session_id,
        "raw_csv_path": raw_csv_path if save_csvs else None,
        "sxi_csv_path": sxi_csv_path if save_csvs else None,
        "eda_html_path": eda_summary["html_path"],
        "eda_json_path": eda_summary["json_path"],
        "module_manifest": module_manifest,
        "column_to_modules": column_to_modules,
        "column_roles": column_roles,
        "merge_summary": {k: v for k, v in merge_audit.items() if k != "column_lineage"},
        "cleaning_audit": cleaning_audit,
        "readiness_summary": readiness_report.get("counts", {}),
    }
    with open(data_contract_path, "w", encoding="utf-8") as f:
        json.dump(data_contract, f, indent=2, default=str)

    return {
        "session_id": session_id,
        "output_dir": session_dir,
        "raw_csv_path": raw_csv_path if save_csvs else None,
        "sxi_csv_path": sxi_csv_path if save_csvs else None,
        "eda_html_path": eda_summary["html_path"],
        "eda_json_path": eda_summary["json_path"],
        "data_contract_path": data_contract_path,
        "data_contract": data_contract,
        "column_roles": column_roles,
        "ingestion_summary": ingestion_summary,
        "merge_audit": merge_audit,
        "cleaning_audit": cleaning_audit,
        "eda_summary": eda_summary,
        "readiness_report": readiness_report,
        "raw_df": raw_df,
        "sxi_df": sxi_df,
    }
