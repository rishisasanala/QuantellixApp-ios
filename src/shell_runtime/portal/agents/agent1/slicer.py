"""
Production-Safe Module Slicer for Single-File SXI Execution.
Uses _merge_origin + data_contract.json (module_manifest & column_to_modules)
to isolate a single module's clean rows & columns from a disjoint union table
without guessing from target non-nulls.
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def slice_module_for_solution(
    df: pd.DataFrame,
    target_col: str,
    data_contract: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Safely extract the owning module's rows & populated columns for `target_col`.
    Steps:
      1. Resolve owning module slug(s) from data_contract['column_to_modules'].
      2. If _merge_origin is present and target maps to a single owning module,
         filter df where _merge_origin contains that module slug.
      3. Reconcile row count against module_manifest.
      4. Drop rows where target_col is null (logged separately).
      5. Drop columns that are 100% null in the slice (logged separately).
      6. Re-infer integer/float dtypes where CSV union widened ints to floats.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in master dataset.")

    col_to_mods: Dict[str, List[str]] = data_contract.get("column_to_modules", {})
    manifest: List[Dict[str, Any]] = data_contract.get("module_manifest", [])
    manifest_by_slug = {m["slug"]: m for m in manifest}

    owners = col_to_mods.get(target_col, [])
    rows_total = int(len(df))
    cols_total = int(len(df.columns))

    # 1 & 2. Module-explicit slice via _merge_origin
    sliced = df
    sliced_module = "all"
    expected_rows = rows_total
    if "_merge_origin" in df.columns and len(owners) == 1:
        owner = owners[0]
        origin_s = df["_merge_origin"].astype(str)
        mask = origin_s.eq(owner) | origin_s.str.split("+").apply(lambda parts: owner in parts)
        if mask.any():
            sliced = df.loc[mask].copy()
            sliced_module = owner
            if owner in manifest_by_slug:
                expected_rows = int(manifest_by_slug[owner]["rows"])
    elif len(owners) > 1:
        # Target appears in multiple unlinked modules; warn in audit
        sliced_module = "+".join(owners)
        sliced = df.copy()
    else:
        sliced = df.copy()

    rows_after_module_slice = int(len(sliced))

    # 4. Drop null targets (separate, logged step)
    null_targets_dropped = int(sliced[target_col].isna().sum())
    if null_targets_dropped > 0:
        sliced = sliced[sliced[target_col].notna()].copy()
    rows_after_target_dropna = int(len(sliced))

    # 5. Drop all-null columns (structural NaNs from other modules or empty cols)
    all_null_cols = [c for c in sliced.columns if not c.startswith("_") and sliced[c].isna().all()]
    if all_null_cols:
        sliced = sliced.drop(columns=all_null_cols)
    cols_after_slice = int(len(sliced.columns))

    # 6. Restore integer dtypes where float64/float32 only had whole numbers (widened by NaN union)
    for col in sliced.select_dtypes(include=["float32", "float64"]).columns:
        non_na = sliced[col].dropna()
        if len(non_na) > 0 and np.all(np.isfinite(non_na)) and np.all(non_na == np.floor(non_na)):
            if non_na.min() >= np.iinfo(np.int64).min and non_na.max() <= np.iinfo(np.int64).max:
                # Keep nullable Int64 if NaNs remain, else int64
                if sliced[col].isna().any():
                    sliced[col] = sliced[col].astype("Int64")
                else:
                    sliced[col] = sliced[col].astype(np.int64)

    audit = {
        "target_col": target_col,
        "owning_modules": owners,
        "sliced_module": sliced_module,
        "rows_master_total": rows_total,
        "expected_module_rows": expected_rows,
        "rows_after_module_slice": rows_after_module_slice,
        "null_targets_dropped": null_targets_dropped,
        "rows_final": rows_after_target_dropna,
        "cols_master_total": cols_total,
        "all_null_cols_dropped_count": len(all_null_cols),
        "all_null_cols_dropped_sample": all_null_cols[:15],
        "cols_final": cols_after_slice,
    }
    return sliced, audit
