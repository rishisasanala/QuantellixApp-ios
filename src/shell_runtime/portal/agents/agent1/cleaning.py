"""
Leakage-Safe Data Cleaning & Dual-Artifact Preprocessing (SXI-Ready).
Produces:
1. raw_df (unencoded clean copy with protected KPI targets & actionable drivers untouched)
2. sxi_df (preprocessed SXI feature matrix with median/mode imputation, missingness flags,
   and non-target outlier winsorization)
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .config import BOOLEAN_FALSE_VALUES, BOOLEAN_TRUE_VALUES, PROTECTED_KPI_COLUMNS


_SOLUTION_PREFIX_RE = re.compile(r"^(?:e(?:10|[1-9])|f(?:1[0-2]|[1-9])|s(?:10|[1-9])|g(?:10|[1-9]))_")


def _bare_col(col: str) -> str:
    """Return lowercase bare column name without table or solution-code prefix."""
    c = col.split("__")[-1] if "__" in col else col
    cleaned = re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_")
    return _SOLUTION_PREFIX_RE.sub("", cleaned)


_GENERIC_TARGET_RE = re.compile(r"^(?:e(?:10|[1-9])|f(?:1[0-2]|[1-9])|s(?:10|[1-9])|g(?:10|[1-9]))_(?:target|outcome|kpi)$")


def _is_protected(col: str, extra_protected: Optional[Set[str]] = None) -> bool:
    bare = _bare_col(col)
    raw_bare = re.sub(r"[^a-z0-9]+", "_", (col.split("__")[-1] if "__" in col else col).strip().lower()).strip("_")
    if bare in PROTECTED_KPI_COLUMNS or col.lower() in PROTECTED_KPI_COLUMNS or _GENERIC_TARGET_RE.match(raw_bare):
        return True
    if extra_protected and (col in extra_protected or bare in extra_protected):
        return True
    if bare.endswith("_id") or bare == "id" or bare.startswith("_"):
        return True
    return False


def _try_parse_currency_or_pct(series: pd.Series) -> Tuple[pd.Series, bool]:
    """Convert string columns containing $, %, commas into numeric if >=80% parse cleanly."""
    if series.dtype != object:
        return series, False
    non_null = series.dropna().astype(str).str.strip()
    if len(non_null) == 0:
        return series, False
    sample = non_null.head(200)
    # Only attempt if values look like formatted numbers/currency/percentages
    has_marker = sample.str.contains(r"^[\$\€\£\-\+]?\s*[\d,]+(?:\.\d+)?\s*%?$", regex=True).mean()
    if has_marker < 0.80:
        return series, False

    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(r"[\$\€\£,%]", "", regex=True)
        .str.strip()
    )
    cleaned = cleaned.where(series.notna(), other=np.nan)
    numeric = pd.to_numeric(cleaned, errors="coerce")
    success_rate = numeric.notna().sum() / max(1, len(non_null))
    if success_rate >= 0.80:
        return numeric, True
    return series, False


def _try_standardize_boolean(series: pd.Series) -> Tuple[pd.Series, bool]:
    """Standardize binary string columns (Yes/No, Passed/Failed, True/False) to 0/1."""
    if series.dtype != object:
        return series, False
    non_null = series.dropna().astype(str).str.strip().str.lower()
    if len(non_null) == 0:
        return series, False
    uniq = set(non_null.unique())
    if not uniq or len(uniq) > 2:
        return series, False
    if uniq.issubset(BOOLEAN_TRUE_VALUES | BOOLEAN_FALSE_VALUES):
        mapped = series.astype(str).str.strip().str.lower().map(
            lambda v: 1 if v in BOOLEAN_TRUE_VALUES else (0 if v in BOOLEAN_FALSE_VALUES else np.nan)
        )
        mapped = mapped.where(series.notna(), other=np.nan)
        return mapped, True
    return series, False


def _try_parse_dates(df: pd.DataFrame, col: str) -> Tuple[pd.Series, bool, List[str]]:
    """Parse date-like columns into ISO string and extract calendar parts if missing."""
    s = df[col]
    if pd.api.types.is_datetime64_any_dtype(s.dtype):
        dt = pd.to_datetime(s, errors="coerce")
        return dt, True, []
    if s.dtype != object:
        return s, False, []
    col_l = col.lower()
    if not any(tok in col_l for tok in ("date", "timestamp", "time", "created_at", "shipped_at")):
        return s, False, []

    non_null = s.dropna()
    if len(non_null) == 0:
        return s, False, []
    dt = pd.to_datetime(s, errors="coerce", format="mixed")
    success = dt.notna().sum() / max(1, len(non_null))
    if success >= 0.80:
        return dt, True, []
    return s, False, []


_DIRTY_NULL_STRINGS = {"", "-", "--", "---", "n/a", "na", "null", "none", "nan", "nat", "?", "tbd", "unknown"}


def _normalize_dirty_nulls(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Replace placeholder null strings (-, N/A, null, ?, TBD) with np.nan."""
    total_replaced = 0
    for col in df.select_dtypes(include=["object"]).columns:
        if col.startswith("_"):
            continue
        s = df[col]
        lowered = s.astype(str).str.strip().str.lower()
        mask = s.notna() & lowered.isin(_DIRTY_NULL_STRINGS)
        cnt = int(mask.sum())
        if cnt > 0:
            df[col] = s.where(~mask, other=np.nan)
            total_replaced += cnt
    return df, total_replaced


def clean_and_preprocess(
    merged_df: pd.DataFrame,
    extra_protected_cols: Optional[Set[str]] = None,
    on_progress=None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Perform leakage-safe cleaning and produce dual output DataFrames:
    - raw_df: clean unencoded copy with protected KPI targets & drivers untouched
    - sxi_df: SXI-ready feature matrix with imputation, missingness flags, and non-target outlier handling
    """
    extra_protected: Set[str] = {_bare_col(c) for c in (extra_protected_cols or set())}
    df = merged_df.copy()
    df, dirty_nulls_normalized = _normalize_dirty_nulls(df)

    rows_before = int(len(df))
    cols_before = int(len(df.columns))
    missing_before_pct = round(
        (int(df.isna().sum().sum()) / max(1, rows_before * max(1, cols_before))) * 100.0, 2
    )

    # 1. Drop exact duplicate rows (logged)
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # 2. Type normalization (currency/pct, date parsing) on raw_df
    currency_converted: List[str] = []
    dates_parsed: List[str] = []
    calendar_parts_added: List[str] = []
    boolean_standardized: List[str] = []

    existing_lower = {c.lower() for c in df.columns}
    for col in list(df.columns):
        if col.startswith("_"):
            continue
        # Currency / % -> numeric
        conv_s, did_conv = _try_parse_currency_or_pct(df[col])
        if did_conv:
            df[col] = conv_s
            currency_converted.append(col)
            continue

        # Date parsing -> ISO + derived calendar parts (only if non-colliding)
        dt_s, did_dt, _ = _try_parse_dates(df, col)
        if did_dt:
            df[col] = dt_s.dt.strftime("%Y-%m-%d").where(dt_s.notna(), other=np.nan)
            dates_parsed.append(col)
            prefix = col.split("__")[0] + "__" if "__" in col else ""
            for part_name, part_vals in [
                (f"{prefix}year", dt_s.dt.year),
                (f"{prefix}month", dt_s.dt.month),
                (f"{prefix}day", dt_s.dt.day),
                (f"{prefix}weekday", dt_s.dt.weekday),
            ]:
                if part_name.lower() not in existing_lower:
                    df[part_name] = part_vals
                    existing_lower.add(part_name.lower())
                    calendar_parts_added.append(part_name)

    # 3. Drop zero-variance columns (excluding protected KPI/ID columns)
    zero_variance_dropped: List[str] = []
    protected_preserved: List[str] = []
    for col in list(df.columns):
        if col.startswith("_"):
            continue
        is_prot = _is_protected(col, extra_protected)
        if is_prot:
            protected_preserved.append(col)
            continue
        nunique = df[col].nunique(dropna=True)
        if nunique <= 1:
            zero_variance_dropped.append(col)

    if zero_variance_dropped:
        df = df.drop(columns=zero_variance_dropped)

    raw_df = df.copy()
    missing_after_raw_pct = round(
        (int(raw_df.isna().sum().sum()) / max(1, len(raw_df) * max(1, len(raw_df.columns)))) * 100.0, 2
    )

    # 4. Build SXI-ready feature matrix (sxi_df)
    if on_progress:
        on_progress(2)
    sxi_df = raw_df.copy()
    if "_sxi_source_position" not in sxi_df.columns:
        sxi_df["_sxi_source_position"] = np.arange(len(sxi_df), dtype=np.int64)

    missing_flags_added: List[str] = []
    missing_flags_dict: Dict[str, Any] = {}
    imputed_numeric: List[str] = []
    imputed_categorical: List[str] = []
    high_missing_columns: List[str] = []
    outliers_clipped: Dict[str, int] = {}

    for col in list(sxi_df.columns):
        if col.startswith("_"):
            continue
        is_prot = _is_protected(col, extra_protected)

        # Standardize non-protected boolean string columns in SXI matrix
        if not is_prot and sxi_df[col].dtype == object:
            bool_s, did_bool = _try_standardize_boolean(sxi_df[col])
            if did_bool:
                sxi_df[col] = bool_s
                boolean_standardized.append(col)

        # Add missingness indicator for columns with 1%..95% missingness (non-ID)
        na_count = int(sxi_df[col].isna().sum())
        na_ratio = na_count / max(1, len(sxi_df))
        if na_count > 0 and not is_prot and 0.01 <= na_ratio <= 0.95:
            flag_col = f"{col}__is_missing"
            if flag_col not in sxi_df.columns and flag_col not in missing_flags_dict:
                missing_flags_dict[flag_col] = sxi_df[col].isna().astype(np.int8)
                missing_flags_added.append(flag_col)

        # Imputation & outlier handling: NEVER touch protected KPI/ID targets
        if is_prot:
            continue

        # High-missingness guard (> 85% empty): do not fake-fill into a misleading constant
        if na_ratio > 0.85:
            high_missing_columns.append(col)
            continue

        if pd.api.types.is_numeric_dtype(sxi_df[col]):
            # Outlier winsorization (p01 - p99) on non-target numeric features
            non_null = sxi_df[col].dropna()
            if len(non_null) >= 20 and non_null.nunique() > 10:
                q_low = float(non_null.quantile(0.01))
                q_high = float(non_null.quantile(0.99))
                if q_high > q_low:
                    clipped_n = int(((sxi_df[col] < q_low) | (sxi_df[col] > q_high)).sum())
                    if clipped_n > 0:
                        sxi_df[col] = sxi_df[col].clip(lower=q_low, upper=q_high)
                        outliers_clipped[col] = clipped_n
            if na_count > 0:
                med = float(non_null.median()) if len(non_null) > 0 else 0.0
                sxi_df[col] = sxi_df[col].fillna(med)
                imputed_numeric.append(col)
        else:
            if na_count > 0:
                mode_vals = sxi_df[col].mode(dropna=True)
                fill_val = mode_vals.iloc[0] if len(mode_vals) > 0 else "Missing"
                sxi_df[col] = sxi_df[col].fillna(fill_val)
                imputed_categorical.append(col)

    if missing_flags_dict:
        sxi_df = pd.concat([sxi_df, pd.DataFrame(missing_flags_dict, index=sxi_df.index)], axis=1)

    missing_after_sxi_pct = round(
        (int(sxi_df.isna().sum().sum()) / max(1, len(sxi_df) * max(1, len(sxi_df.columns)))) * 100.0, 2
    )

    # Build explicit column_roles map for data_contract.json
    column_roles: Dict[str, str] = {}
    dates_set = set(dates_parsed)
    high_miss_set = set(high_missing_columns)
    for col in sxi_df.columns:
        bare = _bare_col(col)
        if col.startswith("_"):
            column_roles[col] = "internal_lineage"
        elif col.endswith("__is_missing"):
            column_roles[col] = "missing_flag"
        elif bare.endswith("_id") or bare == "id":
            column_roles[col] = "id"
        elif col in high_miss_set:
            column_roles[col] = "high_missing"
        elif _is_protected(col, extra_protected):
            column_roles[col] = "target_kpi"
        elif col in dates_set:
            column_roles[col] = "datetime"
        elif pd.api.types.is_numeric_dtype(sxi_df[col]):
            column_roles[col] = "numeric_feature"
        else:
            column_roles[col] = "categorical_feature"

    cleaning_audit = {
        "rows_before": rows_before,
        "rows_after": int(len(raw_df)),
        "cols_before": cols_before,
        "cols_after_raw": int(len(raw_df.columns)),
        "cols_after_sxi": int(len(sxi_df.columns)),
        "exact_duplicates_removed": dup_count,
        "dirty_nulls_normalized": dirty_nulls_normalized,
        "missingness_before_pct": missing_before_pct,
        "missingness_after_raw_pct": missing_after_raw_pct,
        "missingness_after_sxi_pct": missing_after_sxi_pct,
        "currency_pct_converted": currency_converted,
        "dates_parsed": dates_parsed,
        "calendar_parts_added": calendar_parts_added,
        "boolean_standardized": boolean_standardized,
        "zero_variance_dropped": zero_variance_dropped,
        "high_missing_columns": high_missing_columns,
        "protected_columns_preserved_count": len(protected_preserved),
        "missing_flags_added_count": len(missing_flags_added),
        "imputed_numeric_count": len(imputed_numeric),
        "imputed_categorical_count": len(imputed_categorical),
        "outliers_clipped_columns": len(outliers_clipped),
        "outliers_clipped_sample": dict(list(outliers_clipped.items())[:15]),
        "column_roles": column_roles,
    }

    return raw_df, sxi_df, cleaning_audit
