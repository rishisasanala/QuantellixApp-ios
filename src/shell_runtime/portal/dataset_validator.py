"""
sriya.ai - Production Dataset Compatibility & Schema Validator
Enforces strict contracts between uploaded datasets and SXI decision models.
Prevents silent fallbacks and deceptive dashboards on mismatched data.
"""

import os
import re
from typing import Dict, Any, List, Tuple, Optional, Set
import pandas as pd
import numpy as np


class DatasetIncompatibleError(Exception):
    """Raised when an uploaded dataset lacks the necessary schema/columns for a solution."""
    pass


# Comprehensive Enterprise Synonym & Alias Registry
SYNONYM_REGISTRY: Dict[str, List[str]] = {
    # GA4 & E-Commerce Web Metrics (Get Order G1 - G10)
    "is_buyer": [
        "is_buyer", "converted", "conversion_status", "purchases", "ecommercepurchases",
        "checkouts", "has_purchased", "is_customer", "buyer_flag", "purchase_completed",
        "conversion_flag", "made_purchase"
    ],
    "totalrevenue": [
        "totalrevenue", "purchaserevenue", "grosspurchaserevenue", "itemrevenue",
        "revenue", "sales_revenue", "order_value_total", "total_spend", "gross_sales",
        "net_revenue", "monetary_value"
    ],
    "is_full_price_buyer": [
        "is_full_price_buyer", "full_price_buyer", "no_discount_buyer", "zero_discount_buyer"
    ],
    "is_repeat_buyer": [
        "is_repeat_buyer", "repeat_buyer", "returning_customer", "is_returning_buyer",
        "repurchase_flag", "multi_order_buyer"
    ],
    "is_high_ltv": [
        "is_high_ltv", "high_ltv", "vip_customer", "high_value_customer", "top_tier_buyer"
    ],
    "is_churned": [
        "is_churned", "churn_flag", "churned_user", "inactive_user", "lapsed_customer"
    ],
    "is_low_activity": [
        "is_low_activity", "quiet_user", "inactive_visitor", "dormant_user", "low_engagement"
    ],
    "bouncerate": [
        "bouncerate", "bounce_rate", "bounce_pct", "bounce_percentage", "exit_rate"
    ],
    "engagedsessions": [
        "engagedsessions", "engaged_sessions", "active_sessions", "engagements", "qualified_visits"
    ],
    "addtocarts": [
        "addtocarts", "add_to_cart", "cart_additions", "adds_to_cart", "cart_events"
    ],
    "sessions": [
        "sessions", "visit_count", "session_count", "total_sessions", "visits"
    ],

    # Fulfillment Metrics (F1 - F12)
    "order_acceptance": [
        "s1 order acceptance outcome", "s1_order_acceptance_outcome", "order_acceptance",
        "order_acceptance_outcome", "is_order_accepted", "order_approval", "acceptance_outcome"
    ],
    "order_validation": [
        "s2 order validation outcome", "s2_order_validation_outcome", "order_validation",
        "order_validation_outcome", "is_valid", "validation_status", "validation_outcome"
    ],
    "payment_verification": [
        "s3 payment verification outcome", "s3_payment_verification_outcome", "payment_verification",
        "payment_outcome", "payment_status", "payment_verified", "card_verification"
    ],
    "inventory_allocation": [
        "s4 inventory allocation outcome", "s4_inventory_allocation_outcome", "inventory_allocation",
        "allocation_outcome", "allocation_status", "stock_allocation", "allocated_flag"
    ],
    "inventory_reservation": [
        "s5 inventory reservation outcome", "s5_inventory_reservation_outcome", "inventory_reservation",
        "reservation_outcome", "reservation_status", "stock_reservation", "reserved_flag"
    ],
    "picking_timeliness": [
        "s6a picking outcome", "s6a picking outcome (proxy from s6 warehouse timeliness)",
        "s6 warehouse fulfillment timeliness outcome", "picking_timeliness", "picking_delay",
        "picking_outcome", "pick_timeliness", "pick_status"
    ],
    "packing_timeliness": [
        "s6b packing outcome", "packing_timeliness", "packing_delay", "packing_outcome",
        "pack_timeliness", "pack_status"
    ],
    "quality_inspection": [
        "quality inspection outcome", "quality_inspection", "quality_check", "qc_status",
        "quality_check_outcome", "inspection_outcome", "quality_failure"
    ],
    "dispatch_timeliness": [
        "s7 dispatch timeliness outcome", "dispatch_timeliness", "dispatch_delay",
        "dispatch_status", "dispatch_outcome", "shipment_dispatch_timeliness"
    ],
    "transit_timeliness": [
        "s8 transit timeliness outcome", "transit_timeliness", "transit_delay",
        "transit_status", "transit_outcome", "carrier_transit_timeliness"
    ],
    "eta_accuracy": [
        "s9 eta accuracy outcome", "eta_accuracy", "eta_accuracy_outcome",
        "eta_status", "predicted_vs_planned_eta_delta"
    ],
    "delivery_completion": [
        "s10 delivery completion outcome", "delivery_completion", "delivery_status",
        "delivery_failure", "delivery_outcome", "final_delivery_status"
    ],
    "warehouse_stock_level": [
        "warehouse_stock_level", "stock_level", "inventory_level", "available_inventory",
        "stock_on_hand", "current_stock", "qty_on_hand", "warehouse_inventory"
    ],
    "picker_workload_staffing": [
        "picker_workload_staffing", "picker_workload", "warehouse_staffing", "picker_count"
    ],
    "pack_station_queue_length": [
        "pack_station_queue_length", "pack_queue", "packing_backlog", "station_queue"
    ],

    # FMCG Supply Chain & Procurement Metrics (Execute Order E1 - E10)
    "sales_quantity": [
        "sales_quantity", "sales_demand", "order_demand", "demand_quantity",
        "units_sold", "quantity_sold", "historical_sales"
    ],
    "sales_forecast_error": [
        "sales_forecast_error", "forecast_error", "forecast_variance", "mape",
        "forecast_deviation", "prediction_error"
    ],
    "stock_out_flag": [
        "stock_out_flag", "stockout_flag", "is_stockout", "stockouts", "out_of_stock_flag"
    ],
    "lead_time_days": [
        "lead_time_days", "lead_time", "delivery_lead_time", "supplier_lead_time",
        "procurement_lead_time", "replenishment_time"
    ],
    "margin_leakage": [
        "margin_leakage", "margin_loss", "discount_leakage", "profit_erosion",
        "pricing_loss", "gross_margin_loss"
    ],
    "vendor_defect_rate": [
        "vendor_defect_rate", "defect_rate", "supplier_defect_rate", "incoming_defect_rate",
        "quality_rejection_rate"
    ],
    "purchase_cost": [
        "purchase_cost", "procurement_cost", "unit_purchase_price", "po_cost", "cost_price"
    ],
    "is_reorder_required": [
        "is_reorder_required", "reorder_flag", "reorder_needed", "replenishment_trigger"
    ],
    "is_preferred_supplier": [
        "is_preferred_supplier", "preferred_vendor", "strategic_supplier", "supplier_tier_1"
    ],
    "is_po_compliant": [
        "is_po_compliant", "po_compliance", "po_compliance_flag", "contract_compliance"
    ],

    # Customer Service Metrics (Service Order S1 - S5)
    "is_on_time": [
        "is_on_time", "on_time_flag", "delivered_on_time", "sla_met", "timely_delivery"
    ],
    "fraud_risk_score": [
        "fraud_risk_score", "fraud_score", "risk_score", "fraud_probability", "is_fraud"
    ],
    "support_ticket_created": [
        "support_ticket_created", "ticket_created", "support_ticket", "complaint_raised",
        "cs_ticket_flag", "customer_complaint"
    ],
    "is_returned": [
        "is_returned", "return_flag", "product_returned", "return_status", "has_return"
    ],
    "payment_failed": [
        "payment_failed", "payment_failure", "payment_declined", "failed_payment_flag"
    ]
}


def _normalize_string(s: Any) -> str:
    """Standardizes string by lowercasing and stripping non-alphanumeric chars."""
    if s is None:
        return ""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def find_column_in_df(canonical_key: str, df: pd.DataFrame) -> Optional[str]:
    """
    Finds a matching column in DataFrame using:
    1. Exact name match
    2. Normalized alphanumeric match
    3. Synonym registry lookup
    4. Substring containment match
    """
    df_cols = list(df.columns)
    df_cols_norm = {_normalize_string(c): c for c in df_cols}
    df_cols_lower = {c.lower(): c for c in df_cols}

    # 1. Exact match
    if canonical_key in df.columns:
        return canonical_key

    # 2. Lowercase match
    if canonical_key.lower() in df_cols_lower:
        return df_cols_lower[canonical_key.lower()]

    # 3. Normalized match
    norm_key = _normalize_string(canonical_key)
    if norm_key in df_cols_norm:
        return df_cols_norm[norm_key]

    # 4. Check synonyms
    synonyms = SYNONYM_REGISTRY.get(canonical_key.lower(), [])
    for syn in synonyms:
        if syn in df.columns:
            return syn
        if syn.lower() in df_cols_lower:
            return df_cols_lower[syn.lower()]
        norm_syn = _normalize_string(syn)
        if norm_syn in df_cols_norm:
            return df_cols_norm[norm_syn]

    # 5. Fallback substring containment for high-confidence domain terms
    for norm_c, orig_c in df_cols_norm.items():
        if norm_key and (norm_key in norm_c or norm_c in norm_key):
            if len(norm_key) >= 5:  # Avoid matching tiny 2-3 char words
                return orig_c

    return None


# Stage-specific feature hints for Order Fulfillment (F1 - F12)
STAGE_FEATURE_HINTS: Dict[str, List[str]] = {
    'F1': ['order_value', 'average_order_value', 'customer_order_history', 'payment_method_risk', 'items_per_order', 'days_since_last_order', 'quantity'],
    'F2': ['missing_required_fields', 'address_match_score', 'duplicate_order_signal', 'product_catalog_mismatch', 'customer_verification_flag'],
    'F3': ['fraud_risk_score', 'card_issuer_decline_rate', 'gateway_response_time', 'billing_shipping_mismatch', 'retry_count'],
    'F4': ['warehouse_stock_level', 'distance_to_delivery_zone', 'warehouse_capacity_utilization', 'product_availability_score', 'order_split_likelihood'],
    'F5': ['reservation_hold_duration', 'concurrent_demand_on_product', 'safety_stock_buffer', 'channel_priority', 'expiry_window'],
    'F6': ['picker_workload_staffing', 'quality_check_failure_history', 'pack_station_queue_length', 'item_fragility_handling_class', 'shift_time_of_day'],
    'F7': ['pack_station_queue_length', 'item_fragility_handling_class', 'shipment_weight', 'dock_bay_congestion', 'cutoff_time_compliance'],
    'F8': ['quality_check_failure_history', 'product_ref', 'item_fragility', 'catalog_mismatch_rate', 'product_availability_score'],
    'F9': ['dock_bay_congestion', 'cutoff_time_compliance', 'shipment_weight_volume', 'carrier_capacity_available', 'route_distance_traffic_index'],
    'F10': ['carrier_on_time_history', 'carrier_transit_history', 'route_distance_traffic_index', 'weather_seasonal_disruption', 'hub_transfer_count', 'vehicle_utilization'],
    'F11': ['gps_ping_frequency_gaps', 'predicted_vs_planned_eta_delta', 'route_exception_flags', 'scan_checkpoint_completeness', 'carrier_reporting_latency'],
    'F12': ['address_accuracy_geocoding', 'prior_failed_attempt_history', 'delivery_window_compliance', 'recipient_availability_signal', 'driver_route_density'],
}


def detect_dataset_primary_domain(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Scans the uploaded DataFrame columns to identify which business module(s)
    the dataset legitimately belongs to.
    """
    df_cols_norm = {_normalize_string(c) for c in df.columns}
    
    # Check if dataset is an omni-channel master build
    has_base = any("base__" in c for c in df.columns)
    has_fulfillment = any("fulfillment__" in c for c in df.columns)
    
    # Signature terms per module
    domain_signatures = {
        "Order Fulfillment": {
            "codes": ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12"],
            "keywords": [
                "acceptance", "allocation", "reservation", "picking", "packing",
                "dispatch", "transit", "eta", "delivery", "warehouse", "staffing",
                "queue", "carrier", "cutoff", "inspection", "defect", "latency"
            ]
        },
        "Get Order (E-Commerce Web)": {
            "codes": ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10"],
            "keywords": [
                "buyer", "conversion", "session", "engaged", "bounce", "scroll",
                "cart", "checkout", "keyevent", "pageview", "traffic", "visitor",
                "revenue", "purchaserevenue", "totalrevenue", "discount", "orders"
            ]
        },
        "Execute Order (Demand & Procurement)": {
            "codes": ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11"],
            "keywords": [
                "forecast", "stockout", "leadtime", "leakage", "purchasecost",
                "reorder", "supplier", "vendor", "po_compliance", "stockonhand", "demand",
                "backorder", "went_on_backorder", "national_inv", "in_transit_qty", "min_bank"
            ]
        },
        "Service Order (Customer Care)": {
            "codes": ["S1", "S2", "S3", "S4", "S5"],
            "keywords": [
                "ontime", "fraud", "ticket", "csat", "returned", "paymentfailed",
                "complaint", "escalation", "dispute"
            ]
        }
    }

    scores = {}
    for domain_name, data in domain_signatures.items():
        matched_kw_count = 0
        for kw in data["keywords"]:
            if any(kw in col_norm for col_norm in df_cols_norm):
                matched_kw_count += 1
        scores[domain_name] = matched_kw_count

    active_domains = [d for d, s in scores.items() if s >= 3]
    if (has_base and has_fulfillment) or len(active_domains) >= 3:
        primary_domain = "Omni-Channel Enterprise (All 4 Modules Supported)"
        top_score = 99
    else:
        sorted_domains = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        primary_domain, top_score = sorted_domains[0]
        if top_score == 0:
            primary_domain = "Unknown / Custom Tabular Dataset"

    return {
        "primary_domain": primary_domain,
        "domain_scores": scores,
        "is_confident": top_score >= 2
    }


def validate_solution_compatibility(df: pd.DataFrame, sol_cfg: Dict[str, Any], domain_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Evaluates whether a given solution configuration can be legitimately executed
    on the uploaded DataFrame without relying on synthetic or deceptive fallbacks.
    Uses the SXI engine's canonical resolve_target_column to ensure 100% contract parity.
    Enforces cross-module driver presence to prevent single-column false positive matches.
    """
    code = sol_cfg.get("code", "")
    code_upper = str(code).upper()
    name = sol_cfg.get("name", "")
    target_col = sol_cfg.get("target_column", "")
    actionable_drivers = sol_cfg.get("actionable_drivers", [])
    context_drivers = sol_cfg.get("context_drivers", [])

    if code_upper.startswith("G"):
        sol_module = "Get Order (E-Commerce Web)"
    elif code_upper.startswith("E"):
        sol_module = "Execute Order (Demand & Procurement)"
    elif code_upper.startswith("S"):
        sol_module = "Service Order (Customer Care)"
    elif code_upper.startswith("F"):
        sol_module = "Order Fulfillment"
    else:
        sol_module = "Other"

    # 1. Target column verification using the engine's canonical resolver
    from portal.sxi_engine import resolve_target_column

    resolved_target, y_target = resolve_target_column(df, sol_cfg, allow_synthetic_fallback=False)
    target_found = bool(resolved_target is not None and y_target is not None)
    target_valid = False

    if target_found and y_target is not None and len(y_target) > 0:
        if pd.api.types.is_numeric_dtype(y_target):
            target_valid = bool(y_target.nunique(dropna=True) > 1 and y_target.std() > 0)
        else:
            target_valid = bool(y_target.nunique(dropna=True) > 1)

    # 2. Driver columns verification
    expected_drivers = list(actionable_drivers) + list(context_drivers)
    if code_upper in STAGE_FEATURE_HINTS:
        for h in STAGE_FEATURE_HINTS[code_upper]:
            if h not in expected_drivers:
                expected_drivers.append(h)

    matched_actionable = []
    for d in actionable_drivers:
        f = find_column_in_df(d, df)
        if f and f not in matched_actionable and f != resolved_target:
            matched_actionable.append(f)

    matched_context = []
    for d in context_drivers:
        f = find_column_in_df(d, df)
        if f and f not in matched_context and f != resolved_target:
            matched_context.append(f)

    matched_stage_hints = []
    if code_upper in STAGE_FEATURE_HINTS:
        for d in STAGE_FEATURE_HINTS[code_upper]:
            f = find_column_in_df(d, df)
            if f and f not in matched_stage_hints and f not in matched_actionable and f not in matched_context and f != resolved_target:
                matched_stage_hints.append(f)

    all_matched_drivers = list(set(matched_actionable + matched_context + matched_stage_hints))
    total_expected_drivers = len(expected_drivers)
    total_matched_drivers = len(all_matched_drivers)
    driver_coverage_pct = round((total_matched_drivers / total_expected_drivers) * 100, 1) if total_expected_drivers > 0 else 0.0

    # 3. Domain Context & Overall Compatibility Decision
    if domain_info is None:
        domain_info = detect_dataset_primary_domain(df)
    primary_domain = domain_info.get("primary_domain", "")
    is_omni = (primary_domain == "Omni-Channel Enterprise (All 4 Modules Supported)")

    is_compatible = False
    rejection_reason = ""

    if not target_found:
        is_compatible = False
        rejection_reason = f"Missing required target outcome metric '{target_col}' (or any recognized domain aliases)."
    elif not target_valid:
        is_compatible = False
        rejection_reason = f"Target outcome column '{resolved_target}' contains zero variance or constant values."
    else:
        if is_omni:
            # Omni-channel master build: supports all modules
            if total_matched_drivers >= 1 or len(df.columns) >= 5:
                is_compatible = True
            else:
                is_compatible = False
                rejection_reason = f"Dataset lacks necessary operational drivers (found {total_matched_drivers}/{total_expected_drivers} drivers)."
        else:
            # Domain-specific dataset (e.g., Order Fulfillment)
            dataset_supports_module = (sol_module == primary_domain or domain_info.get("domain_scores", {}).get(sol_module, 0) >= 3)
            if dataset_supports_module:
                if total_matched_drivers >= 1:
                    is_compatible = True
                else:
                    is_compatible = False
                    rejection_reason = f"Dataset lacks necessary operational drivers for {code_upper} (found {total_matched_drivers}/{total_expected_drivers} drivers)."
            else:
                # Cross-module attempt on single-domain dataset (e.g. S2 on an Order Fulfillment dataset)
                if total_matched_drivers >= 3:
                    is_compatible = True
                else:
                    is_compatible = False
                    rejection_reason = f"Dataset belongs to '{primary_domain}', not '{sol_module}'. Cross-module execution requires at least 3 distinct domain drivers (found {total_matched_drivers})."

    return {
        "code": code,
        "name": name,
        "stage": sol_cfg.get("stage", ""),
        "is_compatible": is_compatible,
        "target_found": target_found,
        "target_valid": target_valid,
        "resolved_target": resolved_target,
        "matched_actionable": matched_actionable,
        "matched_context": matched_context,
        "total_matched_drivers": total_matched_drivers,
        "driver_coverage_pct": driver_coverage_pct,
        "rejection_reason": rejection_reason
    }


def audit_selected_solutions(df: pd.DataFrame, solution_cfgs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Performs a comprehensive pre-run audit of user-selected solutions against uploaded dataset.
    Returns categorized lists of compatible and incompatible solutions.
    """
    compatible = []
    incompatible = []

    domain_info = detect_dataset_primary_domain(df)

    for cfg in solution_cfgs:
        res = validate_solution_compatibility(df, cfg, domain_info=domain_info)
        if res["is_compatible"]:
            compatible.append(res)
        else:
            incompatible.append(res)

    return {
        "total_selected": len(solution_cfgs),
        "compatible_count": len(compatible),
        "incompatible_count": len(incompatible),
        "compatible_solutions": compatible,
        "incompatible_solutions": incompatible,
        "all_compatible": len(incompatible) == 0,
        "all_incompatible": len(compatible) == 0,
        "detected_domain": domain_info["primary_domain"],
        "domain_confidence": domain_info["is_confident"]
    }
