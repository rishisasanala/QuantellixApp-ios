"""Stage the reviewed shell analytics sources for an offline SriyaApp build."""
import argparse
import ast
from pathlib import Path
import shutil

MODULES = (
    "__init__.py", "catalog.py", "pricing.py", "dashboard_cache.py",
    "dataset_validator.py", "sxi_engine.py", "request_cache.py",
)
OFFLINE_DATABASE = """from contextlib import contextmanager

@contextmanager
def get_neon_connection():
    raise RuntimeError("The mobile analytics engine uses local run artifacts.")
    yield

def get_run_artifact(*args, **kwargs):
    return None

def list_run_artifact_keys(*args, **kwargs):
    return []

def save_run_artifact(*args, **kwargs):
    # The analysis and report generators already write their local copies.
    return None
"""
OFFLINE_AI = """from narration import active_agent

CANDIDATE_MODELS = ()

def get_gemini_api_key():
    return ""

def get_openai_api_key():
    return ""

def call_gemini_json(*args, **kwargs):
    agent = active_agent.get()
    return agent.complete(*args, **kwargs) if agent is not None else None

def call_gemini_chat(*args, **kwargs):
    return ""

def _safe_extract_text(response):
    return ""
"""


def bundle_desktop_charts(source: Path, output: Path) -> None:
    """Bundle the desktop chart and decision-node formatters without Django views."""
    desktop = (source / "order_execution_views.py").read_text(encoding="utf-8")
    functions = {node.name: ast.get_source_segment(desktop, node)
                 for node in ast.parse(desktop).body if isinstance(node, ast.FunctionDef)}
    correlation = functions["generate_order_execution_correlation_chart"].replace(
        "sol_cfg: dict = None)", "sol_cfg: dict = None, *, output_dir)"
    ).replace('Path(PROJECT_ROOT) / "portal" / "uploads"', "Path(output_dir)")
    tree = functions["generate_dynamic_decision_tree"].replace(
        "df: Optional[pd.DataFrame] = None", "df: Optional[pd.DataFrame] = None, *, output_dir"
    ).replace('Path(PROJECT_ROOT) / "portal" / "uploads"', "Path(output_dir)")
    start = tree.index("            if y is None:")
    end = tree.index("            leaf_min", start)
    tree = tree[:start] + '            if y is None:\n                return "", ""\n\n' + tree[end:]
    start = tree.index("                    y_clean = y_clean.copy()")
    end = tree.index("                clf = DecisionTreeClassifier", start)
    tree = tree[:start] + '                    return "", ""\n' + tree[end:]
    start = tree.index("    # Resilient fallback tree")
    end = tree.index("    # Class labels", start)
    tree = tree[:start] + '    if clf is None:\n        return "", ""\n\n' + tree[end:]
    tree = tree[:tree.index("    # Also copy to static folder")] + "    return str(out_png), b64_uri"
    # The caller supplies its own analyzed frame. Keep all writes local to the run.
    start = tree.index("    # Load master dataset")
    end = tree.index("    # Extract top drivers", start)
    tree = tree[:start] + tree[end:]
    tree = tree.replace("read_csv_cached(raw_t_path, nrows=4000)", "pd.read_csv(raw_t_path, nrows=4000)")
    nodes = functions["build_3_line_decision_nodes_html"].replace(
        "build_3_line_decision_nodes_html", "decision_nodes"
    ).replace("    nodes_html = \"\"", "    nodes = []").replace("range(node_count)", "range(min(3, node_count, len(top_drivers)))")
    nodes = nodes[:nodes.index("        node_num =")] + (
        '        nodes.append({"name": disp, "importance": pct, "insight": raw_insight,\n'
        '                      "recommendation": recommendation_text})\n'
        '    return nodes'
    )
    imports = """import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from portal.sxi_engine import (
    get_driver_semantic_profile, get_solution_config, normalize_solution_key, resolve_target_column,
)

logger = logging.getLogger(__name__)
"""
    (output / "mobile_dashboard_charts.py").write_text(
        "\n\n".join((imports, functions["format_feature_display"], correlation, tree, nodes)) + "\n",
        encoding="utf-8",
    )


def bundle(source: Path, dest: Path) -> None:
    portal = source / "portal"
    output = dest / "portal"
    files = [portal / name for name in MODULES]
    files.extend((portal / "agents").rglob("*.py"))
    files.extend((portal / "agents" / "config").glob("*.yaml"))
    files.append(portal / "agents" / "agent1" / "solutions_registry.json")
    for path in files:
        relative = path.relative_to(portal)
        if path.is_symlink() or not path.resolve().is_relative_to(portal.resolve()):
            raise ValueError(f"Unexpected source path: {path}")
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    bundle_desktop_charts(portal, output)
    ingestion = output / "agents" / "agent1" / "ingestion.py"
    code = ingestion.read_text(encoding="utf-8")
    old = "    df.columns = cleaned\n    return df"
    if code.count(old) != 1:
        raise ValueError("The shell header normalization changed. Review the dtype adapter.")
    code = code.replace(old, """    df.columns = cleaned
    # The downstream shell cleaning functions expect text columns as object.
    for column, dtype in df.dtypes.items():
        if isinstance(dtype, pd.StringDtype):
            df[column] = df[column].astype(object)
    return df""")
    code = code.replace("np.issubdtype(series.dtype, np.datetime64)",
                        "pd.api.types.is_datetime64_any_dtype(series.dtype)")
    # Extend the desktop reader with a bounded preview and Unicode BOM detection.
    code = code.replace("sep: Optional[str] = None)", "sep: Optional[str] = None, *, nrows=None)")
    code = code.replace('encodings = ["utf-8-sig", "utf-8", "latin-1", "cp1252"]', """with open(file_path, "rb") as stream:
        prefix = stream.read(4096)
    if prefix.startswith((b"\\xff\\xfe\\x00\\x00", b"\\x00\\x00\\xfe\\xff")):
        encodings = ["utf-32"]
    elif prefix.startswith((b"\\xff\\xfe", b"\\xfe\\xff")):
        encodings = ["utf-16"]
    elif b"\\x00" in prefix and prefix:
        encodings = ["utf-16-le", "utf-16-be"] if prefix[1::2].count(0) >= prefix[::2].count(0) else ["utf-16-be", "utf-16-le"]
    else:
        encodings = ["utf-8-sig", "cp1252", "latin-1"]""")
    code = code.replace('"low_memory": False}', '"low_memory": False, "nrows": nrows}')
    code = code.replace('            return df, enc\n', '            if sep is None and len(df.columns) < 2:\n                continue\n            return df, enc\n')
    code = code.replace('                on_bad_lines="skip",', '                on_bad_lines="skip",\n                nrows=nrows,')
    code = code.replace('def ingest_files(file_paths: List[str])', 'def ingest_files(file_paths: List[str], *, nrows=None)')
    code = code.replace('df = xl.parse(sheet)', 'df = xl.parse(sheet, nrows=nrows)')
    code = code.replace('_read_csv_with_encoding_fallback(path, sep=sep)', '_read_csv_with_encoding_fallback(path, sep=sep, nrows=nrows)')
    ingestion.write_text(code, encoding="utf-8")
    cleaning = output / "agents" / "agent1" / "cleaning.py"
    code = cleaning.read_text(encoding="utf-8").replace(
        "np.issubdtype(s.dtype, np.datetime64)", "pd.api.types.is_datetime64_any_dtype(s.dtype)"
    )
    cleaning.write_text(code, encoding="utf-8")
    engine = output / "sxi_engine.py"
    code = engine.read_text(encoding="utf-8")
    anchor = '        "sxi_artifacts": sxi_artifact_ptr,'
    if code.count(anchor) != 1:
        raise ValueError("The shell result contract changed. Review the prediction adapter.")
    code = code.replace(anchor, """        "predictions": [
            {"row": int(index) + 1, "observed": float(observed), "predicted": float(predicted)}
            for index, observed, predicted in zip(y_test.index[:50], y_test.iloc[:50], y_pred[:50])
        ],
""" + anchor)
    engine.write_text(code, encoding="utf-8")
    step4 = output / "agents" / "step4_narration.py"
    code = step4.read_text(encoding="utf-8")
    anchor = "    if get_gemini_api_key():"
    if code.count(anchor) != 1:
        raise ValueError("The shell Step 4 integration changed. Review the hosted adapter.")
    code = code.replace(anchor, """    from narration import active_agent

    if active_agent.get() is not None:
        candidate = call_gemini_json(prompt, system_instruction=instruction)
        if _valid(candidate, deeper=deeper):
            return candidate, candidate.get("_llm_provider", "Hosted LLM")
        return None, None
""" + anchor)
    step4.write_text(code, encoding="utf-8")
    bridge = output / "agents" / "react_dashboard_bridge.py"
    code = bridge.read_text(encoding="utf-8")
    anchor = '    print(f"Active Provider: {active_tier}")'
    if code.count(anchor) != 1:
        raise ValueError("The shell Agentic provider reporting changed. Review the hosted adapter.")
    code = code.replace(anchor, '    final_payload["analysis_provider"] = active_tier\n' + anchor)
    bridge.write_text(code, encoding="utf-8")
    (output / "database.py").write_text(OFFLINE_DATABASE, encoding="utf-8")
    (output / "gemini_service.py").write_text(OFFLINE_AI, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("shell", type=Path)
    args = parser.parse_args()
    bundle(args.shell, Path(__file__).resolve().parents[1] / "src" / "shell_runtime")
