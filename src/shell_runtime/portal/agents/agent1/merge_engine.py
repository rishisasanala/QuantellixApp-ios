"""
Production-Grade Intelligent Lossless Merge Engine.
Handles all 3 enterprise multi-table merge cases:
  Case 1: Merging with Primary Key or Commonality
          - Synonym key discovery (order_id <-> Order ID, 1001 <-> 1001.0)
          - Composite key refinement for N:M keys + deterministic sequence-aligned outer join (no Cartesian explosion)
          - Same-schema vertical stacking (UNION) for split files (e.g. Q1 + Q2) with disjoint keys
  Case 2: Merging without Primary Key
          - Shared Date + Segment commonality lookup/bucket enrichment (N:1 / 1:1)
          - Positional horizontal pairing when row counts match
          - Row-preserving outer append when row counts differ and no commonality exists
  Case 3: Mixed (With & Without Primary Keys)
          - Anchors on the strongest PK table, executes PK/commonality joins first, then keyless joins
Enforces a strict Verification Gate: zero lost columns, zero silent row drops.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .ingestion import LoadedTable, normalize_key_name, resolve_canonical_key_group


def _clean_key_series(s: pd.Series) -> pd.Series:
    """Normalize join key values (trimmed, lowercased, .0 stripped on integer floats) while preserving NaNs."""
    out = s.astype(str).str.strip()
    out = out.str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True)
    is_null = s.isna() | out.str.lower().isin(["", "nan", "none", "nat", "null"])
    out = out.str.lower().where(~is_null, other=np.nan)
    return out


def _classify_cardinality(left_s: pd.Series, right_s: pd.Series) -> str:
    """Classify relationship cardinality between two key series."""
    l_nonnull = left_s.dropna()
    r_nonnull = right_s.dropna()
    l_unique = l_nonnull.nunique() == len(l_nonnull)
    r_unique = r_nonnull.nunique() == len(r_nonnull)
    if l_unique and r_unique:
        return "1:1"
    if l_unique and not r_unique:
        return "1:N"
    if not l_unique and r_unique:
        return "N:1"
    return "N:M"


def _schema_jaccard(left_cols: List[str], right_cols: List[str]) -> float:
    """Compute normalized column-name Jaccard similarity between two tables."""
    l_set = {normalize_key_name(c.split("__")[-1]) for c in left_cols if not c.startswith("_")}
    r_set = {normalize_key_name(c.split("__")[-1]) for c in right_cols if not c.startswith("_")}
    if not l_set or not r_set:
        return 0.0
    return len(l_set & r_set) / len(l_set | r_set)


def score_candidate_join(left: LoadedTable, right_df: pd.DataFrame, right_cols: List[str]) -> Optional[Dict[str, Any]]:
    """
    Score candidate join keys between an incoming LoadedTable (left) and merged_df (right).
    Returns the best join candidate dict or None if no valid key overlap exists.
    """
    best: Optional[Dict[str, Any]] = None
    best_score = -1.0

    left_candidates = left.profile.get("candidate_keys", [])
    if not left_candidates:
        # Only consider non-ID columns as PK if one side has high uniqueness (>= 0.90)
        for c in left.df.columns:
            if c.startswith("_"):
                continue
            c_low = c.lower()
            if any(tok in c_low for tok in ("date", "timestamp", "time", "created_at")):
                continue
            nn = left.df[c].dropna()
            uniq_r = (nn.nunique() / len(nn)) if len(nn) > 0 else 0.0
            if uniq_r >= 0.90:
                left_candidates.append({
                    "column": c,
                    "canonical_group": resolve_canonical_key_group(c) or normalize_key_name(c),
                    "uniqueness_ratio": uniq_r,
                })

    right_norm_map: Dict[str, List[str]] = {}
    for rc in right_cols:
        if rc.startswith("_"):
            continue
        bare_rc = rc.split("__")[-1] if "__" in rc else rc
        grp = resolve_canonical_key_group(bare_rc) or normalize_key_name(bare_rc)
        right_norm_map.setdefault(grp, []).append(rc)

    for cand in left_candidates:
        l_col = cand["column"]
        grp = cand["canonical_group"]
        if grp not in right_norm_map:
            continue

        for r_col in right_norm_map[grp]:
            l_vals = _clean_key_series(left.df[l_col])
            r_vals = _clean_key_series(right_df[r_col])

            l_set = set(l_vals.dropna().unique())
            r_set = set(r_vals.dropna().unique())
            if not l_set or not r_set:
                continue

            overlap = len(l_set & r_set)
            if overlap == 0:
                continue

            overlap_pct = overlap / min(len(l_set), len(r_set))
            if overlap_pct < 0.01:
                continue

            # Notice: score_candidate_join has left=incoming tbl, right=merged_df.
            # Cardinality from merged_df -> incoming tbl:
            cardinality = _classify_cardinality(r_vals, l_vals)
            l_uniq = l_vals.dropna().nunique() / max(1, len(l_vals.dropna()))
            r_uniq = r_vals.dropna().nunique() / max(1, len(r_vals.dropna()))
            pk_bonus = 0.25 if grp in ("order_id", "customer_id", "user_pseudo_id", "shipment_id", "invoice_id") else 0.0
            card_bonus = 0.20 if cardinality in ("1:1", "1:N", "N:1") else 0.0
            score = overlap_pct + 0.5 * (l_uniq + r_uniq) + pk_bonus + card_bonus

            if score > best_score:
                best_score = score
                best = {
                    "left_col": l_col,       # column in incoming tbl.df
                    "right_col": r_col,      # column in merged_df
                    "canonical_group": grp,
                    "overlap_count": overlap,
                    "overlap_pct": round(overlap_pct * 100.0, 2),
                    "cardinality": cardinality,
                    "score": round(score, 4),
                }

    return best


def _find_commonality_bucket_join(
    merged_df: pd.DataFrame,
    incoming_df: pd.DataFrame,
) -> Optional[Dict[str, Any]]:
    """
    For keyless tables, check if they share a Date (+ optional Segment) commonality key
    where incoming_df is unique (N:1 enrichment) or has strong bucket overlap (>= 50%).
    """
    m_cols = {normalize_key_name(c.split("__")[-1]): c for c in merged_df.columns if not c.startswith("_")}
    i_cols = {normalize_key_name(c.split("__")[-1]): c for c in incoming_df.columns if not c.startswith("_")}

    date_candidates = ["date", "order_date", "created_at"]
    seg_candidates = ["store_id", "dc_id", "channel", "category", "city", "country", "brand", "sku_id"]

    m_date_key = next((d for d in date_candidates if d in m_cols), None)
    i_date_key = next((d for d in date_candidates if d in i_cols), None)
    if not m_date_key or not i_date_key:
        return None

    m_date = pd.to_datetime(merged_df[m_cols[m_date_key]], errors="coerce", format="mixed").dt.strftime("%Y-%m-%d")
    i_date = pd.to_datetime(incoming_df[i_cols[i_date_key]], errors="coerce", format="mixed").dt.strftime("%Y-%m-%d")
    if m_date.notna().sum() < 2 or i_date.notna().sum() < 2:
        return None

    # Check (date + segment) first, then (date) alone
    shared_segs = [s for s in seg_candidates if s in m_cols and s in i_cols]
    candidate_combos: List[Tuple[List[str], pd.Series, pd.Series]] = []
    for seg in shared_segs[:3]:
        m_key = m_date.fillna("") + "||" + _clean_key_series(merged_df[m_cols[seg]]).fillna("")
        i_key = i_date.fillna("") + "||" + _clean_key_series(incoming_df[i_cols[seg]]).fillna("")
        candidate_combos.append(([f"{m_date_key}/{i_date_key}" if m_date_key != i_date_key else m_date_key, seg], m_key, i_key))
    candidate_combos.append(([f"{m_date_key}/{i_date_key}" if m_date_key != i_date_key else m_date_key], m_date, i_date))

    for key_names, m_key, i_key in candidate_combos:
        m_valid = set(m_key.dropna().unique()) - {"", "||"}
        i_valid = set(i_key.dropna().unique()) - {"", "||"}
        if not m_valid or not i_valid:
            continue
        overlap = len(m_valid & i_valid)
        overlap_pct = overlap / min(len(m_valid), len(i_valid))
        if overlap_pct < 0.30:
            continue
        i_nonnull = i_key[~i_key.isin(["", "||"]) & i_key.notna()]
        i_is_unique = i_nonnull.nunique() == len(i_nonnull)
        if i_is_unique:
            return {
                "key_names": key_names,
                "m_cols": [m_cols[m_date_key]] + [m_cols[k] for k in key_names[1:]],
                "i_cols": [i_cols[i_date_key]] + [i_cols[k] for k in key_names[1:]],
                "m_series": m_key,
                "i_series": i_key,
                "overlap_pct": round(overlap_pct * 100.0, 2),
                "cardinality": "N:1",
            }

    return None


def _namespace_colliding_columns(
    existing_cols: List[str],
    incoming_df: pd.DataFrame,
    incoming_slug: str,
    skip_cols: Optional[set] = None,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Rename only colliding columns in incoming_df using `<incoming_slug>__<col>`
    so zero columns are overwritten and no `_x`/`_y` suffixes are ever produced.
    """
    skip_cols = skip_cols or set()
    existing_lower = {c.lower() for c in existing_cols}
    existing_exact = set(existing_cols)
    rename_map: Dict[str, str] = {}
    lineage: Dict[str, str] = {}

    for col in incoming_df.columns:
        if col in skip_cols:
            lineage[col] = col
            continue
        if col in existing_exact or col.lower() in existing_lower:
            new_name = f"{incoming_slug}__{col}"
            idx = 2
            while new_name in existing_exact or new_name.lower() in existing_lower:
                new_name = f"{incoming_slug}_{idx}__{col}"
                idx += 1
            rename_map[col] = new_name
            existing_exact.add(new_name)
            existing_lower.add(new_name.lower())
            lineage[col] = new_name
        else:
            existing_exact.add(col)
            existing_lower.add(col.lower())
            lineage[col] = col

    if rename_map:
        incoming_df = incoming_df.rename(columns=rename_map)
    return incoming_df, lineage


def _select_anchor_table(tables: List[LoadedTable]) -> int:
    """Choose the best anchor table: most shared key groups, highest key uniqueness, largest row count."""
    if len(tables) == 1:
        return 0
    best_idx = 0
    best_rank = (-1, -1.0, -1)
    for i, t in enumerate(tables):
        t_groups = {k["canonical_group"] for k in t.profile.get("candidate_keys", [])}
        shared_tables = 0
        for j, other in enumerate(tables):
            if i == j:
                continue
            o_groups = {k["canonical_group"] for k in other.profile.get("candidate_keys", [])}
            if t_groups & o_groups:
                shared_tables += 1
        max_uniq = max((k["uniqueness_ratio"] for k in t.profile.get("candidate_keys", [])), default=0.0)
        rank = (shared_tables, max_uniq, t.profile["rows"])
        if rank > best_rank:
            best_rank = rank
            best_idx = i
    return best_idx


def merge_tables(tables: List[LoadedTable]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Losslessly merge 1..N LoadedTable objects into a single Master DataFrame.
    Covers Case 1 (PK/commonality + same-schema union + safe N:M),
    Case 2 (keyless commonality/positional/append), and Case 3 (mixed).
    """
    if not tables:
        raise ValueError("Cannot merge empty table list.")

    if len(tables) == 1:
        t = tables[0]
        df = t.df.copy()
        df["_merge_origin"] = t.slug
        lineage = {t.name: {c: c for c in t.df.columns}}
        audit = {
            "mode": "single_table",
            "anchor_table": t.name,
            "input_tables": 1,
            "final_rows": int(len(df)),
            "final_columns": int(len(df.columns)),
            "steps": [
                {
                    "table": t.name,
                    "join_type": "Anchor",
                    "join_key": None,
                    "input_rows": t.profile["rows"],
                    "input_cols": t.profile["columns"],
                    "matched_rows": t.profile["rows"],
                    "unmatched_left": 0,
                    "unmatched_right": 0,
                    "match_pct": 100.0,
                }
            ],
            "column_lineage": lineage,
            "verification_gate": {"passed": True, "lost_columns": [], "silent_row_drop": False},
        }
        return df, audit

    anchor_idx = _select_anchor_table(tables)
    anchor = tables[anchor_idx]
    pending = [t for idx, t in enumerate(tables) if idx != anchor_idx]

    merged_df = anchor.df.copy()
    merged_df["_merge_origin"] = anchor.slug
    column_lineage: Dict[str, Dict[str, str]] = {
        anchor.name: {c: c for c in anchor.df.columns}
    }
    steps: List[Dict[str, Any]] = [
        {
            "table": anchor.name,
            "slug": anchor.slug,
            "join_type": "Anchor",
            "join_key": None,
            "cardinality": "1:1",
            "input_rows": anchor.profile["rows"],
            "input_cols": anchor.profile["columns"],
            "matched_rows": anchor.profile["rows"],
            "unmatched_left": 0,
            "unmatched_right": 0,
            "match_pct": 100.0,
            "pairing_note": "Primary anchor table",
        }
    ]

    while pending:
        best_pos = -1
        best_join: Optional[Dict[str, Any]] = None
        for pos, tbl in enumerate(pending):
            cand = score_candidate_join(tbl, merged_df, list(merged_df.columns))
            if cand is not None:
                if best_join is None or cand["score"] > best_join["score"]:
                    best_join = cand
                    best_pos = pos

        if best_join is not None:
            tbl = pending.pop(best_pos)
            l_key = best_join["right_col"]  # column in merged_df
            r_key = best_join["left_col"]   # column in tbl.df
            cardinality = best_join["cardinality"]

            right_df = tbl.df.copy()
            same_key_name = (l_key == r_key)
            skip = {r_key} if same_key_name else set()
            right_df, tbl_lineage = _namespace_colliding_columns(
                list(merged_df.columns), right_df, tbl.slug, skip_cols=skip
            )
            r_key_final = r_key if same_key_name else tbl_lineage[r_key]
            if same_key_name:
                tbl_lineage[r_key] = l_key

            merged_df["_tmp_join_key"] = _clean_key_series(merged_df[l_key])
            right_df["_tmp_join_key"] = _clean_key_series(right_df[r_key_final])

            r_na_mask = right_df["_tmp_join_key"].isna()
            if r_na_mask.any():
                right_df.loc[r_na_mask, "_tmp_join_key"] = [
                    f"__UNMATCHED_R_{tbl.slug}_{i}" for i in range(int(r_na_mask.sum()))
                ]
            l_na_mask = merged_df["_tmp_join_key"].isna()
            if l_na_mask.any():
                merged_df.loc[l_na_mask, "_tmp_join_key"] = [
                    f"__UNMATCHED_L_{i}" for i in range(int(l_na_mask.sum()))
                ]

            right_for_merge = right_df.drop(columns=[r_key_final]) if same_key_name else right_df

            # Guard against N:M Cartesian explosion using within-key occurrence sequence
            if cardinality == "N:M":
                merged_df["_tmp_occ"] = merged_df.groupby("_tmp_join_key").cumcount()
                right_for_merge = right_for_merge.copy()
                right_for_merge["_tmp_occ"] = right_for_merge.groupby("_tmp_join_key").cumcount()
                join_cols = ["_tmp_join_key", "_tmp_occ"]
                join_type_label = "Primary Key (Outer, N:M Sequence-Aligned)"
                note = f"N:M key '{best_join['canonical_group']}' aligned deterministically by within-key occurrence to prevent Cartesian explosion."
            else:
                join_cols = ["_tmp_join_key"]
                join_type_label = "Primary Key (Outer)"
                note = f"Outer join on {best_join['canonical_group']} ({best_join['overlap_pct']}% key overlap)"

            prev_left_len = len(merged_df)
            prev_left_cols = [c for c in merged_df.columns if not c.startswith("_") and c != l_key]
            prev_right_cols = [c for c in right_for_merge.columns if not c.startswith("_")]

            out = pd.merge(
                merged_df,
                right_for_merge,
                on=join_cols,
                how="outer",
                indicator="_merge_ind",
            )

            # Detect 1:N / N:1 row expansion (double-counting risk on repeated parent columns)
            dup_risk_cols: List[str] = []
            if cardinality == "1:N" and len(out) > prev_left_len:
                dup_risk_cols = [
                    c for c in prev_left_cols
                    if not c.lower().endswith("_id")
                ][:20]
            elif cardinality == "N:1" and len(out) > len(tbl.df):
                dup_risk_cols = [
                    c for c in prev_right_cols
                    if c in out.columns and not c.lower().endswith("_id")
                ][:20]

            if same_key_name:
                out[l_key] = out[l_key].where(
                    out[l_key].notna(),
                    out["_tmp_join_key"].where(~out["_tmp_join_key"].astype(str).str.startswith("__UNMATCHED_")),
                )

            matched = int((out["_merge_ind"] == "both").sum())
            left_only = int((out["_merge_ind"] == "left_only").sum())
            right_only = int((out["_merge_ind"] == "right_only").sum())
            denom = max(1, min(len(merged_df), len(tbl.df)))
            match_pct = round(min(100.0, (matched / denom) * 100.0), 2)

            out["_merge_origin"] = np.where(
                out["_merge_ind"] == "both",
                out["_merge_origin"].fillna("") + f"+{tbl.slug}",
                np.where(out["_merge_ind"] == "right_only", tbl.slug, out["_merge_origin"]),
            )

            drop_tmp = [c for c in ("_tmp_join_key", "_tmp_occ", "_merge_ind") if c in out.columns]
            out = out.drop(columns=drop_tmp)
            merged_df = out
            column_lineage[tbl.name] = tbl_lineage

            steps.append({
                "table": tbl.name,
                "slug": tbl.slug,
                "join_type": join_type_label,
                "join_key": f"{l_key} <-> {r_key}",
                "canonical_group": best_join["canonical_group"],
                "cardinality": cardinality,
                "input_rows": tbl.profile["rows"],
                "input_cols": tbl.profile["columns"],
                "matched_rows": matched,
                "unmatched_left": left_only,
                "unmatched_right": right_only,
                "match_pct": match_pct,
                "duplication_risk_columns": dup_risk_cols,
                "pairing_note": note + (
                    f" Warning: {len(dup_risk_cols)} numeric parent column(s) repeated across child rows (avoid naive sum)."
                    if dup_risk_cols else ""
                ),
            })
        else:
            # No PK overlap: check (A) Same-Schema Vertical Union, (B) Date+Segment Commonality, (C) Positional, (D) Row-Preserving Append
            tbl = pending.pop(0)
            jaccard = _schema_jaccard(list(merged_df.columns), list(tbl.df.columns))

            if jaccard >= 0.70:
                # (A) Same-Schema Vertical Union (e.g. Q1 + Q2, or Region A + Region B)
                existing_norm_map = {
                    normalize_key_name(c.split("__")[-1]): c
                    for c in merged_df.columns
                    if not c.startswith("_")
                }
                right_df = tbl.df.copy()
                rename_to_existing: Dict[str, str] = {}
                tbl_lineage: Dict[str, str] = {}
                for col in right_df.columns:
                    norm_c = normalize_key_name(col)
                    if norm_c in existing_norm_map:
                        target_c = existing_norm_map[norm_c]
                        if col != target_c:
                            rename_to_existing[col] = target_c
                        tbl_lineage[col] = target_c
                    else:
                        tbl_lineage[col] = col
                if rename_to_existing:
                    right_df = right_df.rename(columns=rename_to_existing)
                right_df["_merge_origin"] = tbl.slug
                prev_rows = len(merged_df)
                merged_df = pd.concat([merged_df, right_df], axis=0, ignore_index=True, sort=False)
                column_lineage[tbl.name] = tbl_lineage
                steps.append({
                    "table": tbl.name,
                    "slug": tbl.slug,
                    "join_type": "Vertical Union (Same Schema)",
                    "join_key": None,
                    "cardinality": "union",
                    "input_rows": tbl.profile["rows"],
                    "input_cols": tbl.profile["columns"],
                    "matched_rows": 0,
                    "unmatched_left": prev_rows,
                    "unmatched_right": len(right_df),
                    "match_pct": 0.0,
                    "pairing_note": f"Detected {jaccard * 100:.0f}% schema match with disjoint keys; stacked rows vertically.",
                })
                continue

            # (B) Date + Segment Commonality Bucket Enrichment (N:1 lookup)
            bucket = _find_commonality_bucket_join(merged_df, tbl.df)
            if bucket is not None:
                right_df = tbl.df.copy()
                right_df, tbl_lineage = _namespace_colliding_columns(
                    list(merged_df.columns), right_df, tbl.slug
                )
                merged_df["_tmp_bkey"] = bucket["m_series"].where(
                    ~bucket["m_series"].isin(["", "||"]) & bucket["m_series"].notna(), other=np.nan
                )
                right_df["_tmp_bkey"] = bucket["i_series"].where(
                    ~bucket["i_series"].isin(["", "||"]) & bucket["i_series"].notna(), other=np.nan
                )
                r_na = right_df["_tmp_bkey"].isna()
                if r_na.any():
                    right_df.loc[r_na, "_tmp_bkey"] = [f"__UNMATCHED_R_{tbl.slug}_{i}" for i in range(int(r_na.sum()))]
                l_na = merged_df["_tmp_bkey"].isna()
                if l_na.any():
                    merged_df.loc[l_na, "_tmp_bkey"] = [f"__UNMATCHED_L_{i}" for i in range(int(l_na.sum()))]

                out = pd.merge(merged_df, right_df, on="_tmp_bkey", how="outer", indicator="_merge_ind")
                matched = int((out["_merge_ind"] == "both").sum())
                left_only = int((out["_merge_ind"] == "left_only").sum())
                right_only = int((out["_merge_ind"] == "right_only").sum())
                out["_merge_origin"] = np.where(
                    out["_merge_ind"] == "both",
                    out["_merge_origin"].fillna("") + f"+{tbl.slug}",
                    np.where(out["_merge_ind"] == "right_only", tbl.slug, out["_merge_origin"]),
                )
                merged_df = out.drop(columns=["_tmp_bkey", "_merge_ind"])
                column_lineage[tbl.name] = tbl_lineage
                steps.append({
                    "table": tbl.name,
                    "slug": tbl.slug,
                    "join_type": "Commonality Bucket (No PK)",
                    "join_key": " + ".join(bucket["key_names"]),
                    "cardinality": bucket["cardinality"],
                    "input_rows": tbl.profile["rows"],
                    "input_cols": tbl.profile["columns"],
                    "matched_rows": matched,
                    "unmatched_left": left_only,
                    "unmatched_right": right_only,
                    "match_pct": bucket["overlap_pct"],
                    "pairing_note": f"Enriched via shared ({' + '.join(bucket['key_names'])}) commonality ({bucket['overlap_pct']}% overlap).",
                })
                continue

            # (C) Positional Horizontal Pairing or (D) Row-Preserving Append
            right_df = tbl.df.copy()
            right_df, tbl_lineage = _namespace_colliding_columns(
                list(merged_df.columns), right_df, tbl.slug
            )
            if len(right_df) == len(merged_df):
                merged_reset = merged_df.reset_index(drop=True)
                right_reset = right_df.reset_index(drop=True)
                merged_reset["_merge_origin"] = merged_reset["_merge_origin"].astype(str) + f"+{tbl.slug}"
                merged_df = pd.concat([merged_reset, right_reset], axis=1)
                column_lineage[tbl.name] = tbl_lineage
                steps.append({
                    "table": tbl.name,
                    "slug": tbl.slug,
                    "join_type": "Positional Horizontal (No PK)",
                    "join_key": "row_index (1:1 aligned)",
                    "cardinality": "1:1",
                    "input_rows": tbl.profile["rows"],
                    "input_cols": tbl.profile["columns"],
                    "matched_rows": len(right_reset),
                    "unmatched_left": 0,
                    "unmatched_right": 0,
                    "match_pct": 100.0,
                    "pairing_note": f"No shared primary key; exact row count ({len(right_reset):,}) paired horizontally by aligned index.",
                })
            else:
                merged_reset = merged_df.reset_index(drop=True)
                right_reset = right_df.reset_index(drop=True)
                right_reset["_merge_origin"] = tbl.slug
                merged_df = pd.concat([merged_reset, right_reset], axis=0, ignore_index=True, sort=False)
                column_lineage[tbl.name] = tbl_lineage
                steps.append({
                    "table": tbl.name,
                    "slug": tbl.slug,
                    "join_type": "Row-Preserving Append (No PK, Unequal Rows)",
                    "join_key": None,
                    "cardinality": "disjoint",
                    "input_rows": tbl.profile["rows"],
                    "input_cols": tbl.profile["columns"],
                    "matched_rows": 0,
                    "unmatched_left": len(merged_reset),
                    "unmatched_right": len(right_reset),
                    "match_pct": 0.0,
                    "pairing_note": (
                        f"No shared primary key, distinct schemas, and unequal row counts "
                        f"({len(merged_reset):,} vs {len(right_reset):,}); all rows preserved with _merge_origin."
                    ),
                })

    # Verification Gate: assert zero lost columns & zero silent row drops
    merged_col_set = set(merged_df.columns)
    lost_columns: List[str] = []
    for tbl_name, col_map in column_lineage.items():
        for orig_col, final_col in col_map.items():
            if final_col not in merged_col_set:
                lost_columns.append(f"{tbl_name}.{orig_col} -> {final_col}")

    max_input_rows = max(t.profile["rows"] for t in tables)
    silent_row_drop = len(merged_df) < max_input_rows

    gate_passed = (len(lost_columns) == 0) and (not silent_row_drop)
    if not gate_passed:
        raise RuntimeError(
            f"Merge Verification Gate FAILED: lost_columns={lost_columns}, "
            f"final_rows={len(merged_df)} < max_input_rows={max_input_rows}"
        )

    audit = {
        "mode": "multi_table_lossless",
        "anchor_table": anchor.name,
        "input_tables": len(tables),
        "final_rows": int(len(merged_df)),
        "final_columns": int(len(merged_df.columns)),
        "steps": steps,
        "column_lineage": column_lineage,
        "verification_gate": {
            "passed": gate_passed,
            "lost_columns": lost_columns,
            "silent_row_drop": silent_row_drop,
            "max_input_rows": max_input_rows,
        },
    }
    return merged_df, audit
