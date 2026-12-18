"""
Multi-File CSV & Excel Ingestion and Schema Profiler.
Supports single or multiple CSV/XLSX/XLS files (including multi-sheet Excel),
encoding normalization, header BOM/whitespace cleanup, and per-table profiling.
"""

import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import DOMAIN_SIGNATURES, JOIN_KEY_SYNONYMS


@dataclass
class LoadedTable:
    """Represents a single ingested dataset table and its schema profile."""
    name: str
    slug: str
    source_path: str
    sheet_name: Optional[str]
    df: pd.DataFrame
    profile: Dict[str, Any] = field(default_factory=dict)


def _slugify(text: str) -> str:
    """Convert filename or sheet name into a clean lowercase identifier."""
    base = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return base or "table"


def _downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Losslessly downcast float64/int64 on large tables to cut RAM usage."""
    if df.shape[0] * df.shape[1] < 500_000:
        return df
    df = df.copy()
    for col in df.select_dtypes(include=["int64"]).columns:
        c_min, c_max = df[col].min(), df[col].max()
        if c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
            df[col] = df[col].astype(np.int32)
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype(np.float32)
    return df


def _clean_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Strip BOM, leading/trailing whitespace, and collapse internal newlines in headers."""
    cleaned = []
    seen: Dict[str, int] = {}
    for col in df.columns:
        c = str(col).replace("\ufeff", "").replace("\xa0", " ").strip()
        c = re.sub(r"\s+", " ", c)
        if not c or c.lower().startswith("unnamed:"):
            # Keep non-empty unnamed columns with a deterministic name if they contain data
            c = f"unnamed_col_{len(cleaned)}"
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 0
        cleaned.append(c)
    df = df.copy()
    df.columns = cleaned
    # The downstream shell cleaning functions expect text columns as object.
    for column, dtype in df.dtypes.items():
        if isinstance(dtype, pd.StringDtype):
            df[column] = df[column].astype(object)
    return df


def _read_csv_with_encoding_fallback(file_path: str, sep: Optional[str] = None, *, nrows=None) -> Tuple[pd.DataFrame, str]:
    """Try utf-8-sig, utf-8, latin-1, cp1252, and finally delimiter sniffing."""
    with open(file_path, "rb") as stream:
        prefix = stream.read(4096)
    if prefix.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        encodings = ["utf-32"]
    elif prefix.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ["utf-16"]
    elif b"\x00" in prefix and prefix:
        encodings = ["utf-16-le", "utf-16-be"] if prefix[1::2].count(0) >= prefix[::2].count(0) else ["utf-16-be", "utf-16-le"]
    else:
        encodings = ["utf-8-sig", "cp1252", "latin-1"]
    last_err: Optional[Exception] = None
    for enc in encodings:
        try:
            kwargs: Dict[str, Any] = {"encoding": enc, "low_memory": False, "nrows": nrows}
            if sep is not None:
                kwargs["sep"] = sep
            df = pd.read_csv(file_path, **kwargs)
            if sep is None and len(df.columns) < 2:
                continue
            return df, enc
        except Exception as e:
            last_err = e
    # Fallback: python engine with delimiter sniffing
    for enc in encodings:
        try:
            df = pd.read_csv(
                file_path,
                encoding=enc,
                sep=sep if sep is not None else None,
                engine="python",
                on_bad_lines="skip",
                nrows=nrows,
            )
            return df, f"{enc} (sniffed)"
        except Exception as e:
            last_err = e
    raise ValueError(f"Failed to parse delimited file '{file_path}': {last_err}")


def _extract_zip_to_temp(zip_path: str, temp_dirs: List[str]) -> List[str]:
    """Safely extract supported data files from a .zip archive into a temp folder."""
    supported = {".csv", ".tsv", ".xlsx", ".xls", ".parquet"}
    extract_dir = tempfile.mkdtemp(prefix="agent1_zip_")
    temp_dirs.append(extract_dir)
    extracted: List[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            name = member.filename
            if "__MACOSX" in name or os.path.basename(name).startswith("."):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext not in supported:
                continue
            safe_name = os.path.basename(name)
            dest = os.path.join(extract_dir, safe_name)
            idx = 2
            while os.path.exists(dest):
                stem, e = os.path.splitext(safe_name)
                dest = os.path.join(extract_dir, f"{stem}_{idx}{e}")
                idx += 1
            with zf.open(member) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(dest)
    return sorted(extracted)


def detect_domain(columns: List[str]) -> str:
    """Infer the business domain of a table from its column names."""
    col_set = {c.lower() for c in columns}
    col_joined = " ".join(col_set)
    best_domain = "General / Multi-Domain"
    best_score = 0
    for domain, sigs in DOMAIN_SIGNATURES.items():
        score = sum(1 for s in sigs if s in col_set or s in col_joined)
        if score > best_score:
            best_score = score
            best_domain = domain
    return best_domain


def normalize_key_name(col_name: str) -> str:
    """Normalize a column name for join-key matching."""
    return re.sub(r"[^a-z0-9]+", "_", col_name.strip().lower()).strip("_")


def resolve_canonical_key_group(col_name: str) -> Optional[str]:
    """Map a column name to a known canonical join key group if it matches."""
    norm = normalize_key_name(col_name)
    for canonical, aliases in JOIN_KEY_SYNONYMS.items():
        alias_norms = {normalize_key_name(a) for a in aliases}
        if norm == canonical or norm in alias_norms:
            return canonical
    return None


def profile_table(df: pd.DataFrame, name: str) -> Dict[str, Any]:
    """Compute a comprehensive per-table schema profile."""
    n_rows, n_cols = df.shape
    col_profiles: Dict[str, Dict[str, Any]] = {}
    candidate_keys: List[Dict[str, Any]] = []
    date_columns: List[str] = []

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        null_pct = round((null_count / n_rows * 100.0) if n_rows > 0 else 0.0, 2)
        non_null = series.dropna()
        n_unique = int(non_null.nunique()) if len(non_null) > 0 else 0
        uniqueness_ratio = round((n_unique / len(non_null)) if len(non_null) > 0 else 0.0, 4)

        col_profiles[col] = {
            "dtype": str(series.dtype),
            "null_count": null_count,
            "null_pct": null_pct,
            "cardinality": n_unique,
            "uniqueness_ratio": uniqueness_ratio,
        }

        key_group = resolve_canonical_key_group(col)
        is_id_like = key_group is not None or normalize_key_name(col).endswith("_id") or normalize_key_name(col) == "id"
        if is_id_like and n_unique > 0:
            candidate_keys.append({
                "column": col,
                "canonical_group": key_group or normalize_key_name(col),
                "uniqueness_ratio": uniqueness_ratio,
                "non_null_count": int(len(non_null)),
            })

        if any(tok in col.lower() for tok in ("date", "timestamp", "time", "created_at", "order_date")):
            if series.dtype == object or pd.api.types.is_datetime64_any_dtype(series.dtype):
                date_columns.append(col)

    return {
        "table_name": name,
        "rows": int(n_rows),
        "columns": int(n_cols),
        "total_null_pct": round((int(df.isna().sum().sum()) / max(1, n_rows * n_cols)) * 100.0, 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "detected_domain": detect_domain(list(df.columns)),
        "candidate_keys": sorted(candidate_keys, key=lambda x: x["uniqueness_ratio"], reverse=True),
        "date_columns": date_columns,
        "column_profiles": col_profiles,
    }


def ingest_files(file_paths: List[str], *, nrows=None) -> Tuple[List[LoadedTable], Dict[str, Any]]:
    """
    Ingest 1 or more CSV, TSV, Excel (multi-sheet), Parquet, or ZIP files.
    Returns (list of LoadedTable, ingestion_summary).
    """
    if not file_paths:
        raise ValueError("No input files provided to ingest_files.")

    tables: List[LoadedTable] = []
    slug_counts: Dict[str, int] = {}
    errors: List[Dict[str, str]] = []
    temp_dirs: List[str] = []

    expanded_paths: List[str] = []
    for path in file_paths:
        if os.path.exists(path) and os.path.splitext(path)[1].lower() == ".zip":
            try:
                inner = _extract_zip_to_temp(path, temp_dirs)
                if not inner:
                    errors.append({"file": path, "error": "ZIP archive contains no supported data files"})
                expanded_paths.extend(inner)
            except Exception as e:
                errors.append({"file": path, "error": f"Failed to read ZIP: {e}"})
        else:
            expanded_paths.append(path)

    try:
        for path in expanded_paths:
            if not os.path.exists(path):
                errors.append({"file": path, "error": "File does not exist"})
                continue

            ext = os.path.splitext(path)[1].lower()
            base_name = os.path.basename(path)
            stem = os.path.splitext(base_name)[0]

            if ext in (".xlsx", ".xls"):
                try:
                    xl = pd.ExcelFile(path)
                    for sheet in xl.sheet_names:
                        df = xl.parse(sheet, nrows=nrows)
                        if df.empty or len(df.columns) < 1:
                            continue
                        df = _downcast_numeric(_clean_headers(df))
                        table_name = f"{base_name}::{sheet}" if len(xl.sheet_names) > 1 else base_name
                        raw_slug = _slugify(f"{stem}_{sheet}" if len(xl.sheet_names) > 1 else stem)
                        slug_counts[raw_slug] = slug_counts.get(raw_slug, 0) + 1
                        slug = raw_slug if slug_counts[raw_slug] == 1 else f"{raw_slug}_{slug_counts[raw_slug]}"
                        prof = profile_table(df, table_name)
                        prof["encoding"] = "excel"
                        tables.append(LoadedTable(
                            name=table_name,
                            slug=slug,
                            source_path=path,
                            sheet_name=sheet,
                            df=df,
                            profile=prof,
                        ))
                except Exception as e:
                    errors.append({"file": path, "error": str(e)})
            elif ext in (".csv", ".tsv"):
                try:
                    sep = "\t" if ext == ".tsv" else None
                    df, enc = _read_csv_with_encoding_fallback(path, sep=sep, nrows=nrows)
                    if df.empty or len(df.columns) < 1:
                        errors.append({"file": path, "error": f"{ext.upper()} is empty or has no columns"})
                        continue
                    df = _downcast_numeric(_clean_headers(df))
                    raw_slug = _slugify(stem)
                    slug_counts[raw_slug] = slug_counts.get(raw_slug, 0) + 1
                    slug = raw_slug if slug_counts[raw_slug] == 1 else f"{raw_slug}_{slug_counts[raw_slug]}"
                    prof = profile_table(df, base_name)
                    prof["encoding"] = f"{enc} ({ext.lstrip('.')})"
                    tables.append(LoadedTable(
                        name=base_name,
                        slug=slug,
                        source_path=path,
                        sheet_name=None,
                        df=df,
                        profile=prof,
                    ))
                except Exception as e:
                    errors.append({"file": path, "error": str(e)})
            elif ext == ".parquet":
                try:
                    df = pd.read_parquet(path)
                    if df.empty or len(df.columns) < 1:
                        errors.append({"file": path, "error": "Parquet file is empty or has no columns"})
                        continue
                    df = _downcast_numeric(_clean_headers(df))
                    raw_slug = _slugify(stem)
                    slug_counts[raw_slug] = slug_counts.get(raw_slug, 0) + 1
                    slug = raw_slug if slug_counts[raw_slug] == 1 else f"{raw_slug}_{slug_counts[raw_slug]}"
                    prof = profile_table(df, base_name)
                    prof["encoding"] = "parquet"
                    tables.append(LoadedTable(
                        name=base_name,
                        slug=slug,
                        source_path=path,
                        sheet_name=None,
                        df=df,
                        profile=prof,
                    ))
                except Exception as e:
                    errors.append({"file": path, "error": str(e)})
            else:
                errors.append({"file": path, "error": f"Unsupported file extension '{ext}'"})
    finally:
        for td in temp_dirs:
            shutil.rmtree(td, ignore_errors=True)

    if not tables:
        raise ValueError(f"No valid tables could be ingested. Errors: {errors}")

    summary = {
        "files_requested": len(file_paths),
        "tables_loaded": len(tables),
        "total_input_rows": sum(t.profile["rows"] for t in tables),
        "total_input_columns": sum(t.profile["columns"] for t in tables),
        "errors": errors,
        "tables": [
            {
                "name": t.name,
                "slug": t.slug,
                "rows": t.profile["rows"],
                "columns": t.profile["columns"],
                "domain": t.profile["detected_domain"],
                "encoding": t.profile.get("encoding", "unknown"),
                "candidate_keys": t.profile["candidate_keys"][:5],
            }
            for t in tables
        ],
    }
    return tables, summary
