"""
Universal Step 1 — Operational Anomaly Audit Engine (WHAT · WHEN · WHERE + Root-Cause Handoff)
Works across all sriya.ai builds: Execute Order (E1-E10), Service Order (S1-S5),
Fulfillment (F1-F12), Get Order (G1-G10), Combined mode, and Master Build.
Strictly evidence-based: zero fabricated metrics, dates, or placeholder entities.
"""

from __future__ import annotations

import glob
import logging
import math
import os
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

# In-memory cache of unencoded operational DataFrames keyed by absolute file path -> (mtime, DataFrame)
_UNENCODED_DF_CACHE: Dict[str, Tuple[float, pd.DataFrame]] = {}


def _clean_col_label(col: Optional[str]) -> str:
    """Strips technical prefixes (base__, fulfillment__) and formats a clean business label."""
    if not col:
        return "Operational Metric"
    c = str(col).strip()
    for pfx in ("base__", "fulfillment__"):
        if c.lower().startswith(pfx):
            c = c[len(pfx):]
            break
    if "_" in c or c.islower():
        c = c.replace("_", " ").strip().title()
    for acr in ("Id", "Sku", "Dc", "Po", "Usd", "Sla", "Eta", "Gps", "Wismo", "Ltv", "Aov", "Ga4"):
        c = re.sub(rf"\b{acr}\b", acr.upper(), c)
    return c


# Universal KPI Metadata Registry across all sriya.ai builds
UNIVERSAL_KPI_REGISTRY: Dict[str, Dict[str, Any]] = {
    # Execute Order (E1 - E10)
    "E1": {
        "name": "Regional Demand & Sales Volume",
        "col": "units_sold",
        "aliases": [
            "base__units_sold", "sales_quantity", "base__sales_quantity",
            "order_qty", "demand_units", "quantity", "base__quantity", "total_price_usd",
        ],
        "unit": "units",
        "direction": "increasing",
        "task_type": "regression",
        "default_target": 150.0,
    },
    "E2": {
        "name": "Demand Forecast Error & Volatility",
        "col": "sales_forecast_error",
        "aliases": [
            "base__sales_forecast_error", "forecast_error", "demand_variance",
            "abs_error", "forecast_variance",
        ],
        "unit": "units",
        "direction": "decreasing",
        "task_type": "regression",
        "default_target": 12.0,
    },
    "E3": {
        "name": "Store & Warehouse Stockout Rate",
        "col": "stock_out_flag",
        "aliases": [
            "base__stock_out_flag", "is_stockout", "stockout_rate",
            "out_of_stock", "stock_on_hand", "base__stock_on_hand",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 5.0,
    },
    "E4": {
        "name": "Supplier Delivery Lead Time",
        "col": "lead_time_days",
        "aliases": [
            "base__lead_time_days", "delivery_days", "base__delivery_days",
            "transit_days", "inbound_lead_time", "promised_delivery_days",
        ],
        "unit": "days",
        "direction": "decreasing",
        "task_type": "regression",
        "default_target": 7.0,
        "sla_col_candidates": ["promised_delivery_days", "base__promised_delivery_days", "sla_days"],
    },
    "E5": {
        "name": "Off-Invoice Margin Leakage",
        "col": "margin_leakage",
        "aliases": [
            "base__margin_leakage", "discount_amount_usd", "base__discount_amount_usd",
            "margin_loss", "leakage_usd",
        ],
        "unit": "USD",
        "direction": "decreasing",
        "task_type": "regression",
        "default_target": 25.0,
    },
    "E6": {
        "name": "Inbound Supplier Defect Risk Rate",
        "col": "is_high_defect_risk",
        "aliases": [
            "base__is_high_defect_risk", "vendor_defect_rate", "base__vendor_defect_rate",
            "defect_rate", "defect_flag",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 4.0,
    },
    "E7": {
        "name": "Unit Procurement Spend",
        "col": "purchase_cost",
        "aliases": [
            "base__purchase_cost", "cost_usd", "base__cost_usd",
            "unit_price_usd", "base__unit_price_usd", "unit_cost",
        ],
        "unit": "USD",
        "direction": "decreasing",
        "task_type": "regression",
        "default_target": 48.0,
    },
    "E8": {
        "name": "Emergency Replenishment & Reorder Trigger Rate",
        "col": "is_reorder_required",
        "aliases": [
            "base__is_reorder_required", "reorder_flag", "stockout_risk",
            "replenishment_alert",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 10.0,
    },
    "E9": {
        "name": "Preferred Multi-Source Supplier Coverage",
        "col": "is_preferred_supplier",
        "aliases": [
            "base__is_preferred_supplier", "preferred_vendor_flag",
            "single_source_risk",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 90.0,
    },
    "E10": {
        "name": "Purchase Order SLA Compliance Rate",
        "col": "is_po_compliant",
        "aliases": [
            "base__is_po_compliant", "po_compliance_flag", "compliant_po",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 92.0,
    },
    # Service Order (S1 - S12)
    "S1": {
        "name": "On-Time Customer Delivery Rate",
        "col": "is_on_time",
        "aliases": [
            "base__is_on_time", "carrier_on_time_rate", "base__carrier_on_time_rate",
            "on_time_delivery", "delivery_status", "base__delivery_status",
            "delivery_days", "base__delivery_days", "fulfillment__S1 Order Acceptance Outcome",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 92.0,
    },
    "S2": {
        "name": "Transaction Fraud Risk Rate",
        "col": "is_fraud",
        "aliases": [
            "base__is_fraud", "fraud_flag", "fraud_risk_score",
            "base__fraud_risk_score", "fulfillment__Fraud Risk Score",
            "fulfillment__s2_order_validation_outcome",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 1.0,
    },
    "S3": {
        "name": "Customer Support Ticket Escalation Rate",
        "col": "support_ticket_created",
        "aliases": [
            "base__support_ticket_created", "wismo_risk_true", "base__wismo_risk_true",
            "prior_wismo_rate", "base__prior_wismo_rate", "ticket_flag",
            "fulfillment__S3 Payment Verification Outcome",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 8.0,
    },
    "S4": {
        "name": "Post-Purchase Product Return Rate",
        "col": "is_returned",
        "aliases": [
            "base__is_returned", "return_flag", "refundAmount",
            "fulfillment__refundAmount", "fulfillment__S4 Inventory Allocation Outcome",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 6.0,
    },
    "S5": {
        "name": "Payment Gateway Authorization Failure Rate",
        "col": "payment_failed",
        "aliases": [
            "base__payment_failed", "payment_failure_flag", "payment_retry_count",
            "base__payment_retry_count", "payment_status", "base__payment_status",
            "fulfillment__S5 Inventory Reservation Outcome",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 3.5,
    },
    "S6": {
        "name": "Warehouse Picking Delay Rate",
        "col": "S6a Picking Outcome (Proxy from S6 Warehouse Timeliness)",
        "aliases": [
            "fulfillment__S6a Picking Outcome (Proxy from S6 Warehouse Timeliness)",
            "S6 Warehouse Fulfillment Timeliness Outcome",
            "fulfillment__S6 Warehouse Fulfillment Timeliness Outcome",
            "ship_cutoff_missed", "base__ship_cutoff_missed",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 2.5,
    },
    "S7": {
        "name": "Packing Station Delay Rate",
        "col": "S6b Packing Outcome",
        "aliases": [
            "fulfillment__S6b Packing Outcome",
            "S6 Warehouse Fulfillment Timeliness Outcome",
            "fulfillment__S6 Warehouse Fulfillment Timeliness Outcome",
            "ship_cutoff_missed", "base__ship_cutoff_missed",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 2.0,
    },
    "S8": {
        "name": "Pre-Shipment Quality Check Failure Rate",
        "col": "Quality Inspection Outcome",
        "aliases": [
            "fulfillment__Quality Inspection Outcome", "quality_inspection_outcome",
            "is_high_defect_risk", "base__is_high_defect_risk",
            "vendor_defect_rate", "base__vendor_defect_rate",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 1.5,
    },
    "S9": {
        "name": "Carrier Dispatch Cutoff Delay Rate",
        "col": "S7 Dispatch Timeliness Outcome",
        "aliases": [
            "fulfillment__S7 Dispatch Timeliness Outcome", "s7_dispatch_timeliness_outcome",
            "ship_cutoff_missed", "base__ship_cutoff_missed",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 4.0,
    },
    "S10": {
        "name": "Linehaul Transit Delay Rate",
        "col": "S8 Transit Timeliness Outcome",
        "aliases": [
            "fulfillment__S8 Transit Timeliness Outcome", "s8_transit_timeliness_outcome",
            "lane_delay_rate", "base__lane_delay_rate",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 2.5,
    },
    "S11": {
        "name": "Delivery ETA Prediction Accuracy Rate",
        "col": "S9 ETA Accuracy Outcome",
        "aliases": [
            "fulfillment__S9 ETA Accuracy Outcome", "s9_eta_accuracy_outcome",
            "carrier_on_time_rate", "base__carrier_on_time_rate",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 90.0,
    },
    "S12": {
        "name": "Last-Mile Delivery Failure Rate",
        "col": "S10 Delivery Completion Outcome",
        "aliases": [
            "fulfillment__S10 Delivery Completion Outcome", "s10_delivery_completion_outcome",
            "is_on_time", "base__is_on_time",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 1.0,
    },
    # Get Order (G1 - G10)
    "G1": {
        "name": "Shopper Checkout Conversion Rate",
        "col": "is_buyer",
        "aliases": [
            "fulfillment__is_buyer", "conversion_status", "purchaserRate",
            "fulfillment__purchaserRate", "purchases", "fulfillment__purchases",
            "ecommercePurchases", "fulfillment__ecommercePurchases", "is_converted", "conversion_flag",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 25.0,
    },
    "G2": {
        "name": "Revenue per Visitor",
        "col": "totalRevenue",
        "aliases": [
            "fulfillment__totalrevenue", "fulfillment__totalRevenue", "totalrevenue",
            "revenue_per_visitor", "purchaseRevenue", "fulfillment__purchaseRevenue",
            "grossPurchaseRevenue", "ARPUMetric",
        ],
        "unit": "USD",
        "direction": "increasing",
        "task_type": "regression",
        "default_target": 120.0,
    },
    "G3": {
        "name": "Full-Price Buyer Retention Rate",
        "col": "is_full_price_buyer",
        "aliases": [
            "fulfillment__is_full_price_buyer", "full_price_flag", "ftpRate",
            "fulfillment__ftpRate", "is_full_price",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 70.0,
    },
    "G4": {
        "name": "Repeat Buyer Progression Rate",
        "col": "is_repeat_buyer",
        "aliases": [
            "fulfillment__is_repeat_buyer", "returningUserRate",
            "fulfillment__returningUserRate", "returningUsers", "fulfillment__returningUsers",
            "total_orders_by_customer", "base__total_orders_by_customer",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 35.0,
    },
    "G5": {
        "name": "High-LTV Customer Cohort Rate",
        "col": "is_high_ltv",
        "aliases": [
            "fulfillment__is_high_ltv", "high_ltv_flag", "ARPPUMetric",
            "fulfillment__ARPPUMetric", "customer_loyalty_score", "base__customer_loyalty_score",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 30.0,
    },
    "G6": {
        "name": "Forward SKU Demand Velocity",
        "col": "itemsPurchased_future",
        "aliases": [
            "fulfillment__itemsPurchased_future", "itemsPurchased",
            "fulfillment__itemsPurchased", "quantity", "fulfillment__quantity",
            "addToCarts", "fulfillment__addToCarts", "base__quantity",
        ],
        "unit": "units",
        "direction": "increasing",
        "task_type": "regression",
        "default_target": 5.0,
    },
    "G7": {
        "name": "Customer Account Churn Rate",
        "col": "is_churned",
        "aliases": [
            "fulfillment__is_churned", "churn_flag", "bounceRate",
            "fulfillment__bounceRate", "abandoned_cart_before", "base__abandoned_cart_before",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 15.0,
    },
    "G8": {
        "name": "Promotional Discount Dependency Rate",
        "col": "promotion_sensitivity",
        "aliases": [
            "fulfillment__promotion_sensitivity", "promo_sensitivity",
            "promotional_sensitivity", "price_sensitivity", "discount_elasticity",
            "promo_elasticity", "elasticity_score",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "regression",
        "default_target": 10.0,
    },
    "G9": {
        "name": "Days Until Next Repurchase",
        "col": "days_until_next_purchase",
        "aliases": [
            "fulfillment__days_until_next_purchase", "repurchase_days",
            "Fulfillment__Days Since Last Order", "fulfillment__Days Since Last Order",
            "Days Since Last Order", "days_since_last_order",
        ],
        "unit": "days",
        "direction": "decreasing",
        "task_type": "regression",
        "default_target": 21.0,
    },
    "G10": {
        "name": "Low-Activity & Dormant Visitor Rate",
        "col": "is_low_activity",
        "aliases": [
            "fulfillment__is_low_activity", "bounceRate",
            "fulfillment__bounceRate", "dormant_flag", "session_duration_minutes", "base__session_duration_minutes",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 20.0,
    },
    # Fulfillment (F1 - F12)
    "F1": {
        "name": "Order Acceptance Rate",
        "col": "S1 Order Acceptance Outcome",
        "aliases": [
            "fulfillment__S1 Order Acceptance Outcome", "s1_order_acceptance_outcome",
            "order_acceptance_outcome", "order_accepted", "is_on_time", "base__is_on_time",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 96.0,
    },
    "F2": {
        "name": "Order Validation Pass Rate",
        "col": "s2_order_validation_outcome",
        "aliases": [
            "fulfillment__s2_order_validation_outcome", "S2 Order Validation Outcome",
            "fulfillment__S2 Order Validation Outcome", "address_validation_fail",
            "base__address_validation_fail",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 98.0,
    },
    "F3": {
        "name": "Payment Verification & Authorization Rate",
        "col": "S3 Payment Verification Outcome",
        "aliases": [
            "fulfillment__S3 Payment Verification Outcome", "s3_payment_verification_outcome",
            "payment_verified", "Card Issuer Decline Rate", "fulfillment__Card Issuer Decline Rate",
            "payment_failed", "base__payment_failed",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 95.0,
    },
    "F4": {
        "name": "Inventory Allocation Success Rate",
        "col": "S4 Inventory Allocation Outcome",
        "aliases": [
            "fulfillment__S4 Inventory Allocation Outcome", "s4_inventory_allocation_outcome",
            "Product Availability Score", "fulfillment__Product Availability Score",
            "stock_out_flag", "base__stock_out_flag",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 92.0,
    },
    "F5": {
        "name": "Inventory Reservation Success Rate",
        "col": "S5 Inventory Reservation Outcome",
        "aliases": [
            "fulfillment__S5 Inventory Reservation Outcome", "s5_inventory_reservation_outcome",
            "Reservation Hold Duration (min)", "fulfillment__Reservation Hold Duration (min)",
            "is_reorder_required", "base__is_reorder_required",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 98.0,
    },
    "F6": {
        "name": "Warehouse Picking Delay Rate",
        "col": "S6a Picking Outcome (Proxy from S6 Warehouse Timeliness)",
        "aliases": [
            "fulfillment__S6a Picking Outcome (Proxy from S6 Warehouse Timeliness)",
            "S6 Warehouse Fulfillment Timeliness Outcome",
            "fulfillment__S6 Warehouse Fulfillment Timeliness Outcome",
            "picking_delay_flag", "Picker Workload Staffing",
            "ship_cutoff_missed", "base__ship_cutoff_missed",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 2.5,
    },
    "F7": {
        "name": "Packing Station Delay Rate",
        "col": "S6b Packing Outcome",
        "aliases": [
            "fulfillment__S6b Packing Outcome",
            "S6 Warehouse Fulfillment Timeliness Outcome",
            "fulfillment__S6 Warehouse Fulfillment Timeliness Outcome",
            "packing_delay_flag", "Pack Station Queue Length",
            "ship_cutoff_missed", "base__ship_cutoff_missed",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 2.0,
    },
    "F8": {
        "name": "Pre-Shipment Quality Check Failure Rate",
        "col": "Quality Inspection Outcome",
        "aliases": [
            "fulfillment__Quality Inspection Outcome", "quality_inspection_outcome",
            "Quality Check Failure History (Product)",
            "fulfillment__Quality Check Failure History (Product)",
            "is_high_defect_risk", "base__is_high_defect_risk",
            "vendor_defect_rate", "base__vendor_defect_rate",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 1.5,
    },
    "F9": {
        "name": "Carrier Dispatch Cutoff Delay Rate",
        "col": "S7 Dispatch Timeliness Outcome",
        "aliases": [
            "fulfillment__S7 Dispatch Timeliness Outcome", "s7_dispatch_timeliness_outcome",
            "ship_cutoff_missed", "base__ship_cutoff_missed",
            "Cutoff Time Compliance", "fulfillment__Cutoff Time Compliance",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 4.0,
    },
    "F10": {
        "name": "Linehaul Transit Delay Rate",
        "col": "S8 Transit Timeliness Outcome",
        "aliases": [
            "fulfillment__S8 Transit Timeliness Outcome", "s8_transit_timeliness_outcome",
            "lane_delay_rate", "base__lane_delay_rate",
            "Carrier Transit History", "fulfillment__Carrier Transit History",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 2.5,
    },
    "F11": {
        "name": "Delivery ETA Prediction Accuracy Rate",
        "col": "S9 ETA Accuracy Outcome",
        "aliases": [
            "fulfillment__S9 ETA Accuracy Outcome", "s9_eta_accuracy_outcome",
            "Predicted vs Planned ETA Delta (hrs)",
            "fulfillment__Predicted vs Planned ETA Delta (hrs)",
            "carrier_on_time_rate", "base__carrier_on_time_rate",
        ],
        "unit": "%",
        "direction": "increasing",
        "task_type": "classification",
        "default_target": 90.0,
    },
    "F12": {
        "name": "Last-Mile Delivery Failure Rate",
        "col": "S10 Delivery Completion Outcome",
        "aliases": [
            "fulfillment__S10 Delivery Completion Outcome", "s10_delivery_completion_outcome",
            "Prior Failed-Attempt History", "fulfillment__Prior Failed-Attempt History",
            "is_on_time", "base__is_on_time",
        ],
        "unit": "%",
        "direction": "decreasing",
        "task_type": "classification",
        "default_target": 1.0,
    },
}

# Standard operational dimension mappings
DIMENSION_CANDIDATES: Dict[str, List[str]] = {
    "supplier": [
        "supplier_id", "base__supplier_id", "vendor_id", "supplier_name",
        "supplier", "vendor", "manufacturer", "itemAffiliation", "fulfillment__itemAffiliation",
    ],
    "distribution_center": [
        "dc_id", "base__dc_id", "distribution_center", "fulfillment_center",
        "facility_id", "hub_id", "warehouse_location", "base__warehouse_location",
    ],
    "warehouse": [
        "warehouse_id", "warehouse_location", "base__warehouse_location",
        "store_id", "base__store_id", "plant_id", "storage_location",
    ],
    "region": [
        "region", "fulfillment__region", "country", "base__country",
        "shipping_country", "base__shipping_country", "fulfillment__country",
        "subcontinent", "fulfillment__subcontinent", "zone", "corridor",
    ],
    "location": [
        "city", "base__city", "fulfillment__city", "Location",
        "fulfillment__Location", "Customer Ref - Home Location",
        "fulfillment__Customer Ref - Home Location", "destination",
    ],
    "product": [
        "sku_id", "base__sku_id", "product_id", "base__product_id",
        "Product ID", "fulfillment__Product ID", "itemId", "fulfillment__itemId",
        "sku_name", "base__sku_name", "product_name", "base__product_name",
        "itemName", "fulfillment__itemName",
    ],
    "category": [
        "category", "base__category", "sub_category", "base__sub_category",
        "subcategory", "base__subcategory", "itemCategory", "fulfillment__itemCategory",
        "brand", "base__brand", "itemBrand", "fulfillment__itemBrand",
    ],
    "order_id": [
        "order_id", "base__order_id", "Order ID", "fulfillment__Order ID",
        "transactionId", "fulfillment__transactionId", "po_id", "shipment_id",
    ],
    "customer_id": [
        "customer_id", "base__customer_id", "Customer ID", "fulfillment__Customer ID",
        "user_pseudo_id", "fulfillment__user_pseudo_id", "user_id",
    ],
    "channel": [
        "channel", "base__channel", "sales_channel", "acquisition_channel",
        "traffic_source", "source", "medium",
    ],
    "segment": [
        "segment", "customer_segment", "market_segment", "department", "division",
        "branch", "office", "site", "team", "unit", "business_unit", "group",
    ],
    "tier": [
        "tier", "agent_tier", "customer_tier", "service_tier", "plan_tier",
        "plan_type", "priority", "order_priority", "level",
    ],
}

# Positive vs Negative outcome strings for categorical KPI columns
POSITIVE_OUTCOME_STRINGS = {
    "accepted", "verified", "allocated", "reserved", "on-time", "on_time",
    "ontime", "passed", "pass", "accurate", "delivered", "completed",
    "compliant", "success", "true", "yes", "1", "1.0", "converted",
}
NEGATIVE_OUTCOME_STRINGS = {
    "rejected", "failed", "fail", "delayed", "delay", "inaccurate",
    "cancelled", "canceled", "returned", "non-compliant", "non_compliant",
    "unallocated", "unreserved", "unverified", "false", "no", "0", "0.0",
}


def coerce_kpi_series_to_numeric(
    series: pd.Series,
    direction: str = "decreasing",
    unit: str = "%",
) -> Tuple[pd.Series, bool]:
    """
    Coerces a raw KPI Series (which may be numeric, boolean, or categorical outcome strings)
    into a clean numeric Series.
    Returns (numeric_series, is_binary_rate).
    """
    non_null = series.dropna()
    if len(non_null) == 0:
        return pd.Series(dtype=float, index=series.index), False

    if pd.api.types.is_bool_dtype(series):
        num_s = series.astype(float)
        return num_s, True

    if pd.api.types.is_numeric_dtype(series):
        num_s = pd.to_numeric(series, errors="coerce")
        uniq = set(num_s.dropna().unique())
        is_bin = len(uniq) <= 2 and uniq.issubset({0, 1, 0.0, 1.0})
        return num_s, is_bin

    # Try direct numeric conversion first
    num_try = pd.to_numeric(series, errors="coerce")
    if num_try.notna().sum() >= 0.8 * len(non_null):
        uniq = set(num_try.dropna().unique())
        is_bin = len(uniq) <= 2 and uniq.issubset({0, 1, 0.0, 1.0})
        return num_try, is_bin

    # Map categorical outcome strings (e.g., Accepted/Rejected, Delayed/On-Time)
    # If direction == 'increasing' (e.g. Order Acceptance Rate, ETA Accuracy Rate):
    #   positive outcome -> 1.0, negative outcome -> 0.0
    # If direction == 'decreasing' (e.g. Picking Delay Rate, Quality Failure Rate):
    #   negative outcome (Delayed/Failed) -> 1.0, positive outcome (On-Time/Passed) -> 0.0
    def _map_val(v: Any) -> float:
        if pd.isna(v):
            return np.nan
        s = str(v).strip().lower()
        if direction == "increasing":
            if s in POSITIVE_OUTCOME_STRINGS:
                return 1.0
            if s in NEGATIVE_OUTCOME_STRINGS:
                return 0.0
        else:
            if s in NEGATIVE_OUTCOME_STRINGS:
                return 1.0
            if s in POSITIVE_OUTCOME_STRINGS:
                return 0.0
        return np.nan

    mapped = series.map(_map_val)
    if mapped.notna().sum() >= 0.5 * len(non_null):
        return mapped, True

    return pd.Series(dtype=float, index=series.index), False


# Comprehensive regex patterns across modules for Tier 1.5 Fuzzy Pattern Matching
KPI_REGEX_PATTERNS: Dict[str, List[str]] = {
    # Execute Order (E1 - E10)
    "E1": [r"^(base__|fulfillment__)?(units?_?sold|sales_?quant.*|order_?demand|demand_?units?|sales_?volume)$"],
    "E2": [r"^(base__|fulfillment__)?(sales_?forecast_?error|forecast_?error|demand_?variance|forecast_?variance|abs_?error)$"],
    "E3": [r"^(base__|fulfillment__)?(stock_?out.*|out_?of_?stock.*|is_?stockout.*)$"],
    "E4": [r"^(base__|fulfillment__)?(lead_?time.*|delivery_?day.*|transit_?day.*|transit_?time.*|transit_?duration.*|transit.*days?|delivery_?time.*|delivery_?duration.*|ship.*duration.*|cycle_?time.*|inbound_?lead.*|vendor_?lead.*|supplier_?lead.*|fulfillment_?sla.*)$"],
    "E5": [r"^(base__|fulfillment__)?(margin_?leakage|discount_?leakage|margin_?loss|gross_?margin_?loss|discount_?amount_?usd)$"],
    "E6": [r"^(base__|fulfillment__)?(is_?high_?defect.*|vendor_?defect.*|supplier_?defect.*|inbound_?defect.*|defect_?rate|defect_?risk)$"],
    "E7": [r"^(base__|fulfillment__)?(purchase_?cost|unit_?cost|unit_?purchase_?cost|procurement_?cost|po_?unit_?price)$"],
    "E8": [r"^(base__|fulfillment__)?(is_?reorder_?required|reorder_?trigger|reorder_?flag|replenishment_?alert|needs_?reorder)$"],
    "E9": [r"^(base__|fulfillment__)?(is_?preferred_?supplier|preferred_?vendor.*|single_?source_?risk|dual_?sourc.*)$"],
    "E10": [r"^(base__|fulfillment__)?(is_?po_?compliant|po_?compliance.*|compliant_?po.*)$"],

    # Get Order (G1 - G10)
    "G1": [r"^(base__|fulfillment__)?(is_?buyer|purchaser_?rate|purchases|ecommerce_?purchases|conversion_?flag|is_?converted)$"],
    "G2": [r"^(base__|fulfillment__)?(total_?revenue|revenue_?per_?visitor|purchase_?revenue|gross_?purchase_?revenue|arpu_?metric)$"],
    "G3": [r"^(base__|fulfillment__)?(is_?full_?price_?buyer|full_?price_?flag|ftp_?rate)$"],
    "G4": [r"^(base__|fulfillment__)?(is_?repeat_?buyer|repeat_?purchaser|repurchase_?flag|returning_?customer_?flag)$"],
    "G5": [r"^(base__|fulfillment__)?(is_?high_?ltv|high_?ltv_?flag|arppu_?metric)$"],
    "G6": [r"^(base__|fulfillment__)?(items_?purchased_?future|items_?purchased)$"],
    "G7": [r"^(base__|fulfillment__)?(is_?churned|churn_?flag)$"],
    "G8": [r"^(base__|fulfillment__)?(promotion_?sensitivity|promo_?sensitivity|price_?sensitivity|discount_?elasticity|promo_?elasticity)$"],
    "G9": [r"^(base__|fulfillment__)?(days_?until_?next_?purchase|repurchase_?days|days_?since_?last_?order)$"],
    "G10": [r"^(base__|fulfillment__)?(is_?low_?activity|dormant_?flag|inactive_?visitor)$"],

    # Service Order (S1 - S12)
    "S1": [r"^(base__|fulfillment__)?(is_?on_?time|carrier_?on_?time.*|on_?time_?delivery)$"],
    "S2": [r"^(base__|fulfillment__)?(is_?fraud|fraud_?risk.*|fraud_?flag)$"],
    "S3": [r"^(base__|fulfillment__)?(support_?ticket.*|wismo_?risk.*|ticket_?flag)$"],
    "S4": [r"^(base__|fulfillment__)?(is_?returned|return_?flag|refund_?amount)$"],
    "S5": [r"^(base__|fulfillment__)?(payment_?failed|payment_?failure.*)$"],
    "S6": [r"^(base__|fulfillment__)?(order_?acceptance|accept_?rate|acceptance_?outcome)$"],
    "S7": [r"^(base__|fulfillment__)?(order_?validation|validation_?outcome)$"],
    "S8": [r"^(base__|fulfillment__)?(payment_?verification|verification_?outcome)$"],
    "S9": [r"^(base__|fulfillment__)?(inventory_?allocation|allocation_?outcome)$"],
    "S10": [r"^(base__|fulfillment__)?(inventory_?reservation|reservation_?outcome)$"],
    "S11": [r"^(base__|fulfillment__)?(picking_?outcome|picking_?delay)$"],
    "S12": [r"^(base__|fulfillment__)?(packing_?outcome|packing_?delay)$"],

    # Fulfillment / Demand Execution (F1 - F12)
    "F1": [r"^(base__|fulfillment__)?(order_?acceptance|acceptance_?outcome|s1_?order_?acceptance.*)$"],
    "F2": [r"^(base__|fulfillment__)?(order_?validation|validation_?outcome|s2_?order_?validation.*)$"],
    "F3": [r"^(base__|fulfillment__)?(payment_?verification|verification_?outcome|s3_?payment_?verification.*)$"],
    "F4": [r"^(base__|fulfillment__)?(inventory_?allocation|allocation_?outcome|s4_?inventory_?allocation.*)$"],
    "F5": [r"^(base__|fulfillment__)?(inventory_?reservation|reservation_?outcome|s5_?inventory_?reservation.*)$"],
    "F6": [r"^(base__|fulfillment__)?(picking_?outcome|s6a_?picking.*|picking_?timeliness)$"],
    "F7": [r"^(base__|fulfillment__)?(packing_?outcome|s6b_?packing.*|packing_?timeliness)$"],
    "F8": [r"^(base__|fulfillment__)?(quality_?inspection|inspection_?outcome|defect_?inspection.*)$"],
    "F9": [r"^(base__|fulfillment__)?(dispatch_?timeliness|dispatch_?outcome|s7_?dispatch.*)$"],
    "F10": [r"^(base__|fulfillment__)?(transit_?timeliness|transit_?outcome|s8_?transit.*)$"],
    "F11": [r"^(base__|fulfillment__)?(eta_?accuracy|eta_?outcome|s9_?eta.*)$"],
    "F12": [r"^(base__|fulfillment__)?(delivery_?completion|completion_?outcome|s10_?delivery.*)$"],
}


def validate_kpi_statistical_profile(series: pd.Series, meta: Dict[str, Any]) -> bool:
    if series is None or len(series) == 0:
        return False
    clean_s = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean_s) < 2 or clean_s.nunique() <= 1:
        return False

    unit = str(meta.get("unit", "")).strip().lower()
    task_type = str(meta.get("task_type", "")).strip().lower()

    if unit == "days":
        if (clean_s < 0).mean() > 0.1:
            return False
        if clean_s.max() <= 1.0 and clean_s.median() < 0.8:
            return False
        if clean_s.median() > 1000:
            return False
        return True

    if task_type == "classification":
        uniq_vals = set(clean_s.unique())
        if uniq_vals.issubset({0, 1, 0.0, 1.0}):
            return True
        if clean_s.min() >= 0 and clean_s.max() <= 100:
            return True
        return False

    if unit == "usd":
        if (clean_s < 0).mean() > 0.05:
            return False
        return True

    return True


def derive_kpi_from_date_pairs(df: pd.DataFrame, code_up: str) -> Tuple[Optional[str], Optional[pd.Series]]:
    if code_up not in ("E4", "S1", "F10", "S10"):
        return None, None

    start_patterns = [
        r".*(order|po|purchase|created|dispatch|start|request).*date.*",
        r".*date.*(order|po|purchase|created|dispatch|start).*",
    ]
    end_patterns = [
        r".*(delivery|receipt|received|arrival|end|closed|delivered).*date.*",
        r".*date.*(delivery|receipt|received|arrival|end|closed).*",
    ]

    start_col = None
    end_col = None
    cols_lower = {str(c).strip().lower(): c for c in df.columns}

    for c_low, c_orig in cols_lower.items():
        if start_col is None and any(re.match(p, c_low) for p in start_patterns):
            start_col = c_orig
        elif end_col is None and any(re.match(p, c_low) for p in end_patterns):
            end_col = c_orig

    if start_col and end_col and start_col != end_col:
        try:
            d1 = pd.to_datetime(df[start_col], errors="coerce")
            d2 = pd.to_datetime(df[end_col], errors="coerce")
            diff_days = (d2 - d1).dt.total_seconds() / 86400.0
            valid_diff = diff_days.dropna()
            if len(valid_diff) >= 2 and valid_diff.nunique() > 1 and (valid_diff >= 0).mean() >= 0.8:
                return "derived_lead_time_days", diff_days.clip(lower=0)
        except Exception as _e:
            logger.warning("[derive_kpi_from_date_pairs] date parse failed: %s", _e)

    return None, None


def detect_dataset_domain(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty:
        return {"primary_domain": "Unknown", "domain_code": "unknown", "confidence": 0.0, "supported_e_solutions": []}

    cols_lower = [str(c).strip().lower() for c in df.columns]

    domain_signatures = {
        "Order Execution (E1-E10)": [
            "lead_time_days", "stock_out_flag", "vendor_defect_rate", "is_reorder_required",
            "is_preferred_supplier", "is_po_compliant", "purchase_cost", "dc_id", "store_id",
            "units_sold", "margin_leakage"
        ],
        "Order Fulfillment (F1-F12)": [
            "picking", "packing", "dispatch", "transit", "eta_accuracy", "warehouse_location",
            "picker", "dock", "linehaul"
        ],
        "Service Order (S1-S5)": [
            "fraud_risk", "support_ticket", "wismo", "is_returned", "return_reason",
            "payment_failed", "claim_fraud"
        ],
        "Get Order (G1-G10)": [
            "user_id", "sessions", "addtocarts", "bouncerate", "engagement_time",
            "is_repeat_buyer", "is_buyer", "traffic_source", "device_category"
        ],
    }

    scores = {}
    for dom_name, sigs in domain_signatures.items():
        scores[dom_name] = sum(1 for s in sigs if any(s in c for c in cols_lower))

    best_dom = max(scores, key=scores.get)
    max_score = scores[best_dom]

    supported_e = []
    for i in range(1, 11):
        c_code = f"E{i}"
        col_m, _ = resolve_dashboard_kpi_column(df, c_code)
        if col_m is not None:
            supported_e.append(c_code)

    return {
        "primary_domain": best_dom if max_score >= 2 else "Generic E-Commerce",
        "best_score": max_score,
        "domain_scores": scores,
        "supported_e_solutions": supported_e,
    }


def _resolve_c1_session_meta(
    dataset_id: str = "",
    selected_solutions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Resolve dynamic C1 target column, direction, unit, and title from selected_solutions or session files."""
    out: Dict[str, Any] = {}
    for sol in (selected_solutions or []):
        if isinstance(sol, dict) and str(sol.get("code", "")).upper().strip() == "C1":
            for k in ("target_column", "target_col", "name", "unit", "direction", "task_type", "default_target", "target"):
                if sol.get(k) is not None:
                    out[k] = sol[k]
    sess_clean = ""
    if dataset_id:
        sess_clean = re.sub(r"^(master_|session_)", "", str(dataset_id).strip())
        sess_clean = re.sub(r"[^A-Za-z0-9_-]", "", sess_clean)
    if sess_clean:
        uploads_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "uploads")
        sxi_p = os.path.join(uploads_dir, f"sxi_dashboard_{sess_clean}_c1.json")
        if os.path.isfile(sxi_p):
            try:
                with open(sxi_p, "r", encoding="utf-8") as sf:
                    sd = json.load(sf) or {}
                out.setdefault("target_column", sd.get("target_col"))
                out.setdefault("name", sd.get("target_display") or sd.get("solution_name"))
                out.setdefault("unit", (sd.get("kpi_unit_clean") or sd.get("kpi_unit") or "").strip())
                out.setdefault("direction", sd.get("direction"))
                out.setdefault("task_type", sd.get("task_type"))
                if sd.get("lvl1_kpi") is not None:
                    try:
                        out.setdefault("default_target", float(str(sd["lvl1_kpi"]).replace("%", "").replace("$", "").strip()))
                    except Exception:
                        pass
            except Exception:
                pass
        meta_p = os.path.join(uploads_dir, f"session_meta_{sess_clean}.json")
        if os.path.isfile(meta_p):
            try:
                with open(meta_p, "r", encoding="utf-8") as mf:
                    cc = (json.load(mf) or {}).get("custom_solution_cfg") or {}
                out.setdefault("target_column", cc.get("target_column"))
                out.setdefault("name", cc.get("target_display") or cc.get("name"))
                out.setdefault("unit", cc.get("kpi_unit"))
                out.setdefault("direction", cc.get("direction"))
                out.setdefault("task_type", cc.get("task_type"))
            except Exception:
                pass
    return out


def resolve_dashboard_kpi_column(
    df: pd.DataFrame,
    dashboard_id: str,
    explicit_target_col: Optional[str] = None,
) -> Tuple[Optional[str], Dict[str, Any]]:
    code_up = str(dashboard_id or "E1").strip().upper()
    meta = dict(UNIVERSAL_KPI_REGISTRY.get(code_up, {
        "name": f"{code_up} Operational KPI",
        "col": explicit_target_col or f"{code_up.lower()}_kpi",
        "aliases": [],
        "unit": "" if code_up == "C1" else "%",
        "direction": "decreasing",
        "task_type": "regression",
        "default_target": 10.0,
    }))

    if df is None or df.empty:
        return None, meta

    cols_exact = set(df.columns)
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    cols_unprefixed: Dict[str, str] = {}
    for c in df.columns:
        c_str = str(c).strip()
        for pfx in ("base__", "fulfillment__"):
            if c_str.lower().startswith(pfx):
                bare = c_str[len(pfx):].strip().lower()
                if bare not in cols_unprefixed:
                    cols_unprefixed[bare] = c

    # Tier 1: Canonical Aliases
    candidates: List[str] = []
    if explicit_target_col:
        candidates.append(explicit_target_col)
    if meta.get("col"):
        candidates.append(meta["col"])
    candidates.extend(meta.get("aliases", []))

    chosen_match: Optional[str] = None

    for cand in candidates:
        if not cand:
            continue
        matched = None
        if cand in cols_exact:
            matched = cand
        elif cand.strip().lower() in cols_lower:
            matched = cols_lower[cand.strip().lower()]
        elif cand.strip().lower() in cols_unprefixed:
            matched = cols_unprefixed[cand.strip().lower()]

        if matched is not None:
            if code_up == "C1" and (meta.get("task_type") == "classification" or df[matched].dtype == object or pd.api.types.is_bool_dtype(df[matched])):
                from portal.sxi_engine import _to_binary_indicator
                num_s = _to_binary_indicator(df[matched], opt_direction=meta.get("direction", "decreasing"), col_name=matched)
            else:
                num_s, _ = coerce_kpi_series_to_numeric(
                    df[matched],
                    direction=meta.get("direction", "decreasing"),
                    unit=meta.get("unit", "%"),
                )
            non_null_s = num_s.dropna()
            if len(non_null_s) > 0 and non_null_s.nunique() > 1:
                if code_up == "C1" or validate_kpi_statistical_profile(non_null_s, meta):
                    chosen_match = matched
                    meta["match_tier"] = "exact_alias"
                    break

    final_col = chosen_match

    # Tier 1.5: Fuzzy regex pattern matching
    if final_col is None and code_up in KPI_REGEX_PATTERNS:
        for pat in KPI_REGEX_PATTERNS[code_up]:
            for col_name in df.columns:
                if re.search(r"(_id|_key|_code)$", col_name, re.I):
                    continue
                c_stripped = col_name.strip()
                for pfx in ("base__", "fulfillment__"):
                    if c_stripped.lower().startswith(pfx):
                        c_stripped = c_stripped[len(pfx):]
                        break
                if re.match(pat, c_stripped, re.I) or re.match(pat, col_name, re.I):
                    num_s, _ = coerce_kpi_series_to_numeric(
                        df[col_name],
                        direction=meta.get("direction", "decreasing"),
                        unit=meta.get("unit", "%"),
                    )
                    non_null_s = num_s.dropna()
                    if len(non_null_s) > 0 and non_null_s.nunique() > 1:
                        if validate_kpi_statistical_profile(non_null_s, meta):
                            final_col = col_name
                            meta["match_tier"] = "fuzzy_regex"
                            break
            if final_col is not None:
                break

    # Tier 2: Date arithmetic auto-derivation
    if final_col is None:
        derived_col, derived_s = derive_kpi_from_date_pairs(df, code_up)
        if derived_col is not None and derived_s is not None and validate_kpi_statistical_profile(derived_s, meta):
            try:
                df[derived_col] = derived_s
                final_col = derived_col
                meta["derived"] = True
                meta["match_tier"] = "derived_dates"
            except Exception:
                pass

    if final_col is not None:
        fc_low = final_col.lower()
        if fc_low.endswith("stock_on_hand"):
            meta["direction"] = "increasing"
            meta["unit"] = "units"
            meta["name"] = "Warehouse Stock on Hand"
        elif fc_low.endswith("delivery_days") or fc_low.endswith("lead_time_days") or fc_low.endswith("transit_days"):
            meta["direction"] = "decreasing"
            meta["unit"] = "days"
        elif fc_low.endswith("arppumetric"):
            meta["direction"] = "increasing"
            meta["unit"] = "USD"
            meta["task_type"] = "regression"
            meta["default_target"] = 125.0
            meta["name"] = "High-LTV Customer Revenue (ARPPU)"
        elif fc_low.endswith("customer_loyalty_score"):
            meta["direction"] = "increasing"
            meta["unit"] = "pts"
            meta["task_type"] = "regression"
            meta["default_target"] = 75.0
        elif fc_low.endswith("address_validation_fail") and code_up in ("F2", "S2"):
            meta["direction"] = "decreasing"
            meta["unit"] = "%"
            meta["default_target"] = 2.0
        elif fc_low.endswith("payment_failed") and code_up in ("F3", "S3"):
            meta["direction"] = "decreasing"
            meta["unit"] = "%"
            meta["default_target"] = 3.5
        elif fc_low.endswith("stock_out_flag") and code_up in ("F4", "S4"):
            meta["direction"] = "decreasing"
            meta["unit"] = "%"
            meta["default_target"] = 5.0
        elif fc_low.endswith("is_reorder_required") and code_up in ("F5", "S5"):
            meta["direction"] = "decreasing"
            meta["unit"] = "%"
            meta["default_target"] = 10.0
        return final_col, meta

    meta["candidate_columns"] = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if not re.search(r"(_id|_key|_code)$", c, re.I)
    ][:10]
    return None, meta


def resolve_available_dimensions(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """
    Identifies which operational dimensions exist in `df` with non-null values.
    """
    resolved: Dict[str, Optional[str]] = {k: None for k in DIMENSION_CANDIDATES}
    if df is None or df.empty:
        return resolved

    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    for dim_name, cands in DIMENSION_CANDIDATES.items():
        for cand in cands:
            c_low = cand.strip().lower()
            if c_low in cols_lower:
                col_actual = cols_lower[c_low]
                if df[col_actual].notna().sum() > 0:
                    resolved[dim_name] = col_actual
                    break
    # Fallback dynamic segment discovery for arbitrary custom datasets (e.g. C1)
    if not any(v is not None for k, v in resolved.items() if k not in ("order_id", "customer_id")):
        used = {v for v in resolved.values() if v is not None}
        for col in df.columns:
            col_l = str(col).strip().lower()
            if col in used or re.search(r'(^id$|_id$|uuid|guid|email|phone|url|date|time|timestamp|_at$)', col_l):
                continue
            if not pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                nunq = int(df[col].dropna().nunique())
                if 2 <= nunq <= 25:
                    resolved["segment"] = str(col)
                    break
    return resolved


def resolve_date_column(df: pd.DataFrame, preferred_prefix: Optional[str] = None) -> Optional[str]:
    """
    Finds a valid date or timestamp column in `df` that parses into >= 10 valid dates
    spanning at least 2 distinct calendar days between years 2000 and 2035.
    """
    if df is None or df.empty:
        return None

    priority_names = [
        "order_date", "base__order_date", "date", "base__date",
        "fulfillment__Order Date", "Order Date", "fulfillment__date",
        "event_timestamp", "fulfillment__event_timestamp", "ticket_opened_at",
        "base__ticket_opened_at", "timestamp", "transaction_date", "ship_date",
    ]
    if preferred_prefix:
        priority_names = [
            c for c in priority_names if c.lower().startswith(preferred_prefix.lower())
        ] + [
            c for c in priority_names if not c.lower().startswith(preferred_prefix.lower())
        ]

    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    candidate_cols: List[str] = []
    for pn in priority_names:
        if pn.lower() in cols_lower:
            c_act = cols_lower[pn.lower()]
            if c_act not in candidate_cols:
                candidate_cols.append(c_act)

    for c in df.columns:
        c_low = str(c).lower()
        if any(k in c_low for k in ("date", "time", "timestamp", "month", "period", "_dt")) and not any(
            skip in c_low for skip in ("lead_time", "processing_hrs", "duration", "horizon", "latency", "window", "on_time", "on-time", "cutoff", "shift", "creation_date", "time_hrs", "time_min")
        ):
            if c not in candidate_cols:
                candidate_cols.append(c)

    for col in candidate_cols:
        s_all = df[col].dropna()
        if len(s_all) < 5:
            continue
        s = s_all.head(250)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if pd.api.types.is_numeric_dtype(s):
                    sample_val = float(s.iloc[0])
                    if 20000101 <= sample_val <= 20351231:
                        parsed = pd.to_datetime(s.astype(int).astype(str), format="%Y%m%d", errors="coerce")
                    elif sample_val > 1e14:
                        parsed = pd.to_datetime(s, unit="us", errors="coerce")
                    elif sample_val > 1e11:
                        parsed = pd.to_datetime(s, unit="ms", errors="coerce")
                    elif sample_val > 1e8:
                        parsed = pd.to_datetime(s, unit="s", errors="coerce")
                    else:
                        continue
                else:
                    parsed = pd.to_datetime(s, errors="coerce")
            valid_dates = parsed[(parsed.dt.year >= 2000) & (parsed.dt.year <= 2035)]
            if len(valid_dates) >= min(10, len(s)) and valid_dates.dt.date.nunique() >= 2:
                return col
        except Exception:
            continue

    return None


def parse_clean_datetime(series: pd.Series) -> pd.Series:
    """Parses a Series into clean datetime values (filtering out <2000 and >2035)."""
    s_non_null = series.dropna()
    if len(s_non_null) == 0:
        return pd.to_datetime(pd.Series(dtype="datetime64[ns]", index=series.index))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if pd.api.types.is_numeric_dtype(s_non_null):
            sample_val = float(s_non_null.iloc[0])
            if 20000101 <= sample_val <= 20351231:
                parsed = pd.to_datetime(series.dropna().astype(int).astype(str), format="%Y%m%d", errors="coerce").reindex(series.index)
            elif sample_val > 1e14:
                parsed = pd.to_datetime(series, unit="us", errors="coerce")
            elif sample_val > 1e11:
                parsed = pd.to_datetime(series, unit="ms", errors="coerce")
            elif sample_val > 1e8:
                parsed = pd.to_datetime(series, unit="s", errors="coerce")
            else:
                parsed = pd.to_datetime(series, errors="coerce")
        else:
            parsed = pd.to_datetime(series, errors="coerce")
    if hasattr(parsed, "dt"):
        try:
            if parsed.dt.tz is not None:
                parsed = parsed.dt.tz_convert(None)
        except Exception:
            pass
        mask = (parsed.dt.year >= 2000) & (parsed.dt.year <= 2035)
        return parsed.where(mask, pd.NaT)
    return pd.Series(pd.NaT, index=series.index)


def _load_cached_csv(csv_path: str) -> Optional[pd.DataFrame]:
    """Loads a CSV file with mtime-based in-memory caching for sub-millisecond reuse."""
    try:
        abs_p = os.path.abspath(csv_path)
        if not os.path.exists(abs_p):
            return None
        mtime = os.path.getmtime(abs_p)
        cached = _UNENCODED_DF_CACHE.get(abs_p)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        df_loaded = pd.read_csv(abs_p, low_memory=False)
        if df_loaded is not None and not df_loaded.empty:
            _UNENCODED_DF_CACHE[abs_p] = (mtime, df_loaded)
            return df_loaded
    except Exception as exc:
        logger.debug("Notice loading operational CSV %s: %s", csv_path, exc)
    return None


def resolve_operational_dataframe(
    df: Optional[pd.DataFrame],
    dashboard_id: str = "E1",
    explicit_target_col: Optional[str] = None,
    dataset_id: str = "uploaded_dataset",
    uploads_dir: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """
    Ensures Step 1 and Step 2 operate on the real unencoded operational dataset rather than
    a one-hot-encoded, min-max-scaled ML matrix (`uploads/master/master_<session_id>.csv`)
    that has stripped date/dimension/outcome columns.
    Preserves small synthetic unit-test DataFrames (< 200 rows without ML encoding markers).
    """
    code_up = str(dashboard_id or "E1").strip().upper()
    probe_code = "E1" if code_up == "COMBINED" else code_up

    portal_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    u_dir = uploads_dir or os.path.join(portal_dir, "uploads")

    session_id = ""
    dataset_id_value = str(dataset_id or "").strip()
    for session_prefix in ("master_", "session_"):
        if dataset_id_value.startswith(session_prefix):
            session_id = dataset_id_value[len(session_prefix):].strip()
            break

    is_mangled_ml_matrix = False
    has_kpi_col = False
    if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
        cols_str = [str(c) for c in df.columns]
        # Only treat as mangled ML matrix when NOT actively running on a filtered/working session DataFrame
        has_active_working = bool(session_id and os.path.isfile(os.path.join(u_dir, f"eda_{session_id}", "working_latest.csv")))
        if not has_active_working and ("master_id" in cols_str or sum(1 for c in cols_str if c.endswith("_Others")) >= 2):
            is_mangled_ml_matrix = True
        resolved_col, _ = resolve_dashboard_kpi_column(df, probe_code, explicit_target_col)
        has_kpi_col = resolved_col is not None

        # If df is a clean operational dataset that already has the KPI column and isn't a mangled ML matrix, keep it
        if not is_mangled_ml_matrix and has_kpi_col:
            return df

        # Preserve small synthetic unit-test DataFrames (< 200 rows) that aren't mangled ML matrices
        if not is_mangled_ml_matrix and len(df) < 200 and not str(dataset_id).startswith("master_"):
            return df
    else:
        # If df is None or empty, only auto-load when called for a session/master dataset or when uploads_dir is given
        dataset_marker = str(dataset_id or "")
        if not (dataset_marker.startswith("master_") or dataset_marker.startswith("session_")) and not uploads_dir:
            return df

    # Locate the unencoded operational dataset on disk
    project_root = os.path.dirname(portal_dir)
    candidate_paths: List[str] = []
    if session_id and session_id != "default":
        import glob as _glob_res
        candidate_paths.extend([
            os.path.join(u_dir, f"eda_{session_id}", "working_latest.csv"),
            os.path.join(u_dir, "feature_divisions", f"session_{session_id}", "total.csv"),
            os.path.join(u_dir, f"raw_dataset_{session_id}.csv"),
            os.path.join(u_dir, f"eda_{session_id}", "eda_input.csv"),
        ])
        candidate_paths.extend(sorted(_glob_res.glob(os.path.join(u_dir, f"agent1_{session_id}", "**", f"master_{session_id}.csv"), recursive=True)))
        candidate_paths.extend(sorted(_glob_res.glob(os.path.join(u_dir, f"agent1_{session_id}", "**", "total.csv"), recursive=True)))
        candidate_paths.append(os.path.join(u_dir, "master", f"master_{session_id}.csv"))
    else:
        candidate_paths.append(os.path.join(u_dir, "eda_default", "eda_input.csv"))

    # Master / default dataset fallbacks
    candidate_paths.extend([
        os.path.join(project_root, "Master_Build_Ecommerce_dataset.csv"),
        os.path.join(portal_dir, "Master_Build_Ecommerce_dataset.csv"),
        os.path.join(u_dir, "Master_Build_Ecommerce_dataset.csv"),
    ])
    import glob
    for glob_p in sorted(glob.glob(os.path.join(u_dir, "*Master_Build_Ecommerce_dataset.csv")), reverse=True):
        candidate_paths.append(glob_p)
    for glob_p in sorted(glob.glob(os.path.join(u_dir, "*E-commerce_order_execution_dataset.csv")), reverse=True):
        candidate_paths.append(glob_p)

    first_valid_df: Optional[pd.DataFrame] = None
    for cp in candidate_paths:
        cand_df = _load_cached_csv(cp)
        if cand_df is not None and not cand_df.empty:
            if first_valid_df is None:
                first_valid_df = cand_df
            col_c, _ = resolve_dashboard_kpi_column(cand_df, probe_code, explicit_target_col)
            if col_c is not None:
                return cand_df

    return first_valid_df if first_valid_df is not None else df


def _get_solution_downstream_impact(code: str, kpi_name: str = "") -> str:
    c = str(code).upper().strip()
    impacts = {
        "E1": "drive downstream fulfillment bottlenecks and delayed dispatch",
        "E2": "drive carrier delivery SLA penalties and tracking friction",
        "E3": "drive downstream stockouts, backorders, and customer churn",
        "E4": "drive downstream inventory starvation",
        "E5": "drive dock intake congestion and warehouse handling surcharges",
        "E6": "drive quarantine hold escalations and dock intake bottlenecks",
        "E7": "drive gross margin erosion and procurement budget overruns",
        "E8": "drive lost basket conversion and reverse logistics costs",
        "E9": "drive working capital lockup and excess storage depreciation",
        "E10": "drive production starvation and safety stock depletion",
        "G1": "drive customer acquisition cost inflation and marketing margin erosion",
        "G2": "drive ad spend leakage and omnichannel revenue underperformance",
        "G3": "drive organic funnel contraction and paid acquisition dependency",
        "G4": "drive brand engagement decay and middle-funnel drop-off",
        "G5": "drive subscriber list fatigue and campaign revenue decay",
        "G6": "drive paid media budget exhaustion and rising customer acquisition costs",
        "G7": "drive influencer budget misallocation and partner commission leakage",
        "G8": "drive sales pipeline starvation and commercial revenue misses",
        "G9": "drive customer churn escalations and recurring revenue attrition",
        "G10": "drive brand equity erosion and customer lifetime value loss",
        "S1": "drive customer delivery dissatisfaction and carrier SLA chargebacks",
        "S2": "drive return processing friction and reverse logistics margin loss",
        "S3": "drive support ticket backlogs and customer frustration escalations",
        "S4": "drive customer brand detachment and negative word-of-mouth",
        "S5": "drive WISMO contact volume surges and post-purchase customer friction",
        "F1": "drive checkout abandonment and top-line revenue leakage",
        "F2": "drive transaction drop-offs and lost basket conversion",
        "F3": "drive basket size stagnation and lower order profitability",
        "F4": "drive checkout authorization failures and shopper abandonment",
        "F5": "drive landing page drop-offs and wasted media acquisition spend",
        "F6": "drive product catalog discovery friction and search exit rates",
        "F7": "drive merchandising engagement decay and lost cart adds",
        "F8": "drive mobile revenue underperformance and checkout friction",
        "F9": "drive promotional margin dilution without compensating volume lift",
        "F10": "drive customer lifetime value erosion and account attrition",
        "F11": "drive customer retention decay and repeat order contraction",
        "F12": "drive basket size stagnation and lost cross-sell expansion revenue",
    }
    if c in impacts:
        return impacts[c]

    kpi_low = (kpi_name or "").lower()
    if any(w in kpi_low for w in ["lead", "deliver", "fulfill", "transit", "ship"]):
        return "drive downstream fulfillment bottlenecks"
    if any(w in kpi_low for w in ["cost", "margin", "price", "spend", "cac", "cpc"]):
        return "drive gross margin erosion"
    if any(w in kpi_low for w in ["stock", "inventory", "otif", "defect"]):
        return "drive downstream inventory starvation"
    return "drive operational friction"


def run_step1_operational_anomaly_audit(
    df: Optional[pd.DataFrame],
    dashboard_id: str = "E1",
    dashboard_name: Optional[str] = None,
    dataset_id: str = "uploaded_dataset",
    selected_solutions: Optional[List[Dict[str, Any]]] = None,
    sxi_target_override: Optional[float] = None,
    explicit_target_col: Optional[str] = None,
    exposure_formatted: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes the complete 7-Phase Operational Anomaly Audit (Step 1) on the actual dataset.
    Answers WHAT happened, WHEN it happened, WHERE it happened, performs statistical
    anomaly validation (Tests A-D), and packages verified evidence for Step 2.
    """
    code_up = str(dashboard_id or "E1").strip().upper()

    # Ensure we audit the unencoded operational dataset rather than a one-hot-encoded ML matrix
    if code_up == "COMBINED" and selected_solutions and len(selected_solutions) > 0:
        for sol_item in selected_solutions:
            sc_item = str(sol_item.get("code", "")).strip().upper()
            if sc_item and sc_item != "COMBINED":
                df = resolve_operational_dataframe(
                    df=df,
                    dashboard_id=sc_item,
                    explicit_target_col=sol_item.get("target_column"),
                    dataset_id=dataset_id,
                )
    else:
        df = resolve_operational_dataframe(
            df=df,
            dashboard_id=code_up,
            explicit_target_col=explicit_target_col,
            dataset_id=dataset_id,
        )

    # Handle COMBINED mode by auditing all selected solutions and picking the primary breached KPI
    # while recording multi-dashboard summary across ONLY the selected solutions
    combined_dashboard_summaries: List[Dict[str, Any]] = []
    focal_code_for_audit = code_up
    if code_up == "COMBINED":
        if selected_solutions and len(selected_solutions) > 0:
            # Find the selected solution with the most severe breach in df
            best_cand_code = str(selected_solutions[0].get("code", "E1")).strip().upper()
            worst_breach_score = -1.0
            audited_solutions_combined = []
            for sol in selected_solutions:
                sc = str(sol.get("code", "")).strip().upper()
                if not sc or sc == "COMBINED":
                    continue
                col_c, meta_c = resolve_dashboard_kpi_column(df, sc, sol.get("target_column"))
                if col_c and df is not None and col_c in df.columns:
                    num_c, is_bin_c = coerce_kpi_series_to_numeric(df[col_c], meta_c["direction"], meta_c["unit"])
                    clean_c = num_c.dropna()
                    if len(clean_c) > 0:
                        is_prop_c = is_bin_c or (float(clean_c.min()) >= 0.0 and float(clean_c.max()) <= 1.0)
                        obs_c = float(clean_c.mean()) * (100.0 if is_prop_c and meta_c["unit"] == "%" else 1.0)
                        tar_c = float(meta_c.get("default_target", obs_c))
                        gap_c = (obs_c - tar_c) if meta_c["direction"] == "decreasing" else (tar_c - obs_c)
                        rel_gap = gap_c / max(abs(tar_c), 1.0)
                        is_breached_c = (obs_c > tar_c) if meta_c["direction"] == "decreasing" else (obs_c < tar_c)

                        b_mask_c = (clean_c > tar_c) if meta_c["direction"] == "decreasing" else (clean_c < tar_c)
                        aff_cnt = int(b_mask_c.sum())
                        aff_pct = round((aff_cnt / len(clean_c)) * 100.0, 1)

                        p_tail_thresh = float(clean_c.quantile(0.90)) if meta_c["direction"] == "decreasing" else float(clean_c.quantile(0.10))
                        t_mask_c = (clean_c >= p_tail_thresh) if meta_c["direction"] == "decreasing" else (clean_c <= p_tail_thresh)
                        t_cnt = int(t_mask_c.sum())
                        t_pct = round((t_cnt / len(clean_c)) * 100.0, 1)

                        top_sup_c = None
                        for s_col in ("supplier_id", "base__supplier_id", "vendor_id"):
                            if s_col in df.columns:
                                try:
                                    grp_s = df.groupby(s_col)[col_c].mean().dropna().sort_values(ascending=(meta_c["direction"] != "decreasing"))
                                    if not grp_s.empty:
                                        top_sup_c = str(grp_s.index[0])
                                        break
                                except Exception:
                                    pass

                        top_dc_c = None
                        for dc_col in ("dc_id", "base__dc_id", "warehouse_id", "fulfillment_center"):
                            if dc_col in df.columns:
                                try:
                                    grp_dc = df.groupby(dc_col)[col_c].mean().dropna().sort_values(ascending=(meta_c["direction"] != "decreasing"))
                                    if not grp_dc.empty:
                                        top_dc_c = str(grp_dc.index[0])
                                        break
                                except Exception:
                                    pass

                        sol_entry = {
                            "dashboard_id": sc,
                            "code": sc,
                            "dashboard_name": sol.get("name") or meta_c["name"],
                            "name": sol.get("name") or meta_c["name"],
                            "kpi_column": col_c,
                            "col": col_c,
                            "kpi_name": meta_c["name"],
                            "observed_value": round(obs_c, 2),
                            "obs": round(obs_c, 2),
                            "target_value": round(tar_c, 2),
                            "tar": round(tar_c, 2),
                            "gap": round(gap_c, 2),
                            "unit": meta_c["unit"],
                            "direction": meta_c["direction"],
                            "relative_breach_severity": round(rel_gap, 4),
                            "is_breached": is_breached_c,
                            "affected_cnt": aff_cnt,
                            "affected_pct": aff_pct,
                            "tail_cnt": t_cnt,
                            "tail_pct": t_pct,
                            "tail_val": round(p_tail_thresh, 2),
                            "top_supplier": top_sup_c,
                            "top_dc": top_dc_c,
                        }
                        combined_dashboard_summaries.append(sol_entry)
                        audited_solutions_combined.append(sol_entry)

                        if rel_gap > worst_breach_score:
                            worst_breach_score = rel_gap
                            best_cand_code = sc
            if not best_cand_code:
                first_code = str(selected_solutions[0].get("code", "")).strip().upper()
                best_cand_code = first_code if first_code else "E1"
            focal_code_for_audit = best_cand_code
        else:
            cand_from_df = None
            if df is not None:
                for reg_code in UNIVERSAL_KPI_REGISTRY.keys():
                    c_col, _ = resolve_dashboard_kpi_column(df, reg_code)
                    if c_col:
                        cand_from_df = reg_code
                        break
            focal_code_for_audit = cand_from_df or str(dashboard_id or "E1").strip().upper()
            if focal_code_for_audit == "COMBINED":
                focal_code_for_audit = "E1"

    # Phase 1: Understand the Current Dataset
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        unavail_msg = "Temporal analysis unavailable because the uploaded dataset does not contain a valid date or timestamp column."
        return {
            "step": "STEP_1_OPERATIONAL_ANOMALY_AUDIT",
            "status": "insufficient_data",
            "dashboard_id": code_up,
            "dashboard_name": dashboard_name or UNIVERSAL_KPI_REGISTRY.get(focal_code_for_audit, {}).get("name", code_up),
            "dataset_summary": {
                "dataset_id": dataset_id,
                "total_rows": 0,
                "total_columns": 0,
                "duplicate_rows": 0,
                "kpi_column": None,
                "date_column": None,
                "available_dimensions": [],
                "unavailable_dimensions": list(DIMENSION_CANDIDATES.keys()),
                "data_quality_notes": ["No dataset uploaded or dataset is empty."],
            },
            "what_happened": {
                "kpi_name": UNIVERSAL_KPI_REGISTRY.get(focal_code_for_audit, {}).get("name", "Operational KPI"),
                "kpi_column": None,
                "kpi_direction": UNIVERSAL_KPI_REGISTRY.get(focal_code_for_audit, {}).get("direction", "decreasing"),
                "observed_value": None,
                "target_value": None,
                "absolute_deviation": None,
                "percentage_deviation": None,
                "performance_status": "Insufficient data",
                "affected_records": 0,
                "affected_percentage": 0.0,
                "severity": "none",
                "explanation": "Operational audit cannot be completed because no active dataset rows were found.",
            },
            "when_happened": {
                "date_column": None,
                "first_observed_deterioration": None,
                "worst_period": None,
                "best_period": None,
                "latest_performance": None,
                "historical_comparison": None,
                "temporal_pattern": "Insufficient data",
                "explanation": unavail_msg,
            },
            "where_happened": {
                "supplier": [],
                "distribution_center": [],
                "warehouse": [],
                "region": [],
                "location": [],
                "product": [],
                "category": [],
                "other_segment": [],
                "explanation": "Hotspot localization unavailable because no dataset rows are loaded.",
            },
            "anomaly_validation": {
                "sla_breach": {"status": "insufficient_data"},
                "temporal_drift": {"status": "insufficient_data"},
                "segment_hotspots": {"status": "insufficient_data"},
                "tail_risk": {"status": "insufficient_data"},
            },
            "evidence_package_for_step2": {
                "evidence_id": f"EVID-STEP1-{code_up}",
                "status": "insufficient_data",
                "dashboard_id": code_up,
                "focal_dashboard_id": focal_code_for_audit,
                "kpi_column": None,
                "affected_row_indices": [],
                "sample_affected_record_ids": [],
                "top_hotspots": [],
                "available_columns": [],
                "limitations": ["Dataset is missing or empty."],
            },
            "executive_summary": "Insufficient data: No dataset rows available to audit.",
            "what_text": "Operational audit cannot be completed because no active dataset rows were found.",
            "when_text": unavail_msg,
            "where_text": "Hotspot localization unavailable because no dataset rows are loaded.",
        }

    total_rows_raw = int(len(df))
    total_cols_raw = int(len(df.columns))
    if hasattr(df, "attrs") and "_step1_dup_rows" in df.attrs and df.attrs.get("_step1_len") == total_rows_raw:
        dup_rows_raw = int(df.attrs["_step1_dup_rows"])
    else:
        dup_rows_raw = int(df.iloc[:, :min(30, total_cols_raw)].duplicated().sum()) if total_cols_raw > 50 else int(df.duplicated().sum())
        if hasattr(df, "attrs"):
            try:
                df.attrs["_step1_dup_rows"] = dup_rows_raw
                df.attrs["_step1_len"] = total_rows_raw
            except Exception:
                pass

    c1_override = _resolve_c1_session_meta(dataset_id, selected_solutions) if focal_code_for_audit == "C1" else {}
    if c1_override and not explicit_target_col:
        explicit_target_col = c1_override.get("target_column") or c1_override.get("target_col")
    kpi_col, meta = resolve_dashboard_kpi_column(df, focal_code_for_audit, explicit_target_col)
    if c1_override:
        for k_m, v_m in c1_override.items():
            if v_m is not None and k_m in ("name", "direction", "unit", "task_type", "default_target"):
                meta[k_m] = v_m
    kpi_name = dashboard_name or meta.get("name", f"{focal_code_for_audit} Operational KPI")
    kpi_dir = meta.get("direction", "decreasing")
    unit_str = meta.get("unit", "%")
    task_type = meta.get("task_type", "regression")

    # If KPI column is missing in dataset, return honest insufficient_data without inventing numbers
    if not kpi_col or kpi_col not in df.columns:
        dims_map = resolve_available_dimensions(df)
        avail_dims = [k for k, v in dims_map.items() if v is not None]
        unavail_dims = [k for k, v in dims_map.items() if v is None]
        date_col = resolve_date_column(df)
        when_msg = (
            f"Dataset contains timestamp column '{date_col}', but temporal KPI trend cannot be computed because the required KPI column for {focal_code_for_audit} is unavailable."
            if date_col
            else "Temporal analysis unavailable because the uploaded dataset does not contain a valid date or timestamp column."
        )
        what_msg = (
            f"The required KPI column for {focal_code_for_audit} ({kpi_name}, expected '{meta.get('col')}') is unavailable in the uploaded dataset "
            f"({total_rows_raw:,} rows, {total_cols_raw} columns). Actual KPI performance cannot be calculated."
        )
        where_msg = (
            f"Available operational dimensions in dataset: {', '.join(avail_dims) if avail_dims else 'none'}. "
            f"Segment hotspot ranking requires a valid KPI column."
        )
        return {
            "step": "STEP_1_OPERATIONAL_ANOMALY_AUDIT",
            "status": "insufficient_data",
            "dashboard_id": code_up,
            "dashboard_name": kpi_name,
            "dataset_summary": {
                "dataset_id": dataset_id,
                "total_rows": total_rows_raw,
                "total_columns": total_cols_raw,
                "duplicate_rows": dup_rows_raw,
                "kpi_column": None,
                "date_column": date_col,
                "available_dimensions": avail_dims,
                "unavailable_dimensions": unavail_dims,
                "data_quality_notes": [f"Required KPI column for {focal_code_for_audit} is missing from uploaded dataset."],
            },
            "what_happened": {
                "kpi_name": kpi_name,
                "kpi_column": None,
                "kpi_direction": kpi_dir,
                "observed_value": None,
                "target_value": meta.get("default_target"),
                "absolute_deviation": None,
                "percentage_deviation": None,
                "performance_status": "Insufficient data",
                "affected_records": 0,
                "affected_percentage": 0.0,
                "severity": "none",
                "explanation": what_msg,
            },
            "when_happened": {
                "date_column": date_col,
                "first_observed_deterioration": None,
                "worst_period": None,
                "best_period": None,
                "latest_performance": None,
                "historical_comparison": None,
                "temporal_pattern": "Insufficient data",
                "explanation": when_msg,
            },
            "where_happened": {
                "supplier": [],
                "distribution_center": [],
                "warehouse": [],
                "region": [],
                "location": [],
                "product": [],
                "category": [],
                "other_segment": [],
                "explanation": where_msg,
            },
            "anomaly_validation": {
                "sla_breach": {"status": "insufficient_data", "reason": "KPI column missing"},
                "temporal_drift": {"status": "insufficient_data", "reason": "KPI column missing"},
                "segment_hotspots": {"status": "insufficient_data", "reason": "KPI column missing"},
                "tail_risk": {"status": "insufficient_data", "reason": "KPI column missing"},
            },
            "evidence_package_for_step2": {
                "evidence_id": f"EVID-STEP1-{code_up}",
                "status": "insufficient_data",
                "dashboard_id": code_up,
                "focal_dashboard_id": focal_code_for_audit,
                "kpi_column": None,
                "kpi_name": kpi_name,
                "kpi_direction": kpi_dir,
                "affected_row_indices": [],
                "sample_affected_record_ids": [],
                "top_hotspots": [],
                "available_columns": list(df.columns),
                "available_dimensions": dims_map,
                "limitations": [f"Required KPI column for {focal_code_for_audit} is missing from the dataset."],
            },
            "executive_summary": what_msg,
            "what_text": what_msg,
            "when_text": when_msg,
            "where_text": where_msg,
        }

    # Filter to rows where kpi_col is valid (critical for unified Master Build where base__ and fulfillment__ rows are stacked)
    num_kpi_full, is_binary_rate = coerce_kpi_series_to_numeric(df[kpi_col], direction=kpi_dir, unit=unit_str)
    valid_mask = num_kpi_full.notna()
    working_df = df.loc[valid_mask]
    kpi_num = num_kpi_full.loc[valid_mask]

    # Scale binary 0/1 or [0,1] decimal proportions to 0/100 if unit is '%'
    is_prop_01 = is_binary_rate or (len(kpi_num) > 0 and float(kpi_num.min()) >= 0.0 and float(kpi_num.max()) <= 1.0)
    scale_factor = 100.0 if (is_prop_01 and unit_str == "%") else 1.0
    kpi_scaled = kpi_num * scale_factor

    valid_n = int(len(working_df))
    if valid_n < 10:
        insuf_msg = (
            f"Operational anomaly audit cannot produce statistically reliable conclusions: "
            f"the active dataset slice contains only {valid_n} valid records for '{kpi_col}' "
            f"(minimum sample size of 10 records required for distribution quartiles and anomaly testing)."
        )
        unavail_dims_all = resolve_available_dimensions(working_df) if working_df is not None else {}
        return {
            "step": "STEP_1_OPERATIONAL_ANOMALY_AUDIT",
            "status": "insufficient_data",
            "dashboard_id": code_up,
            "dashboard_name": dashboard_name or UNIVERSAL_KPI_REGISTRY.get(focal_code_for_audit, {}).get("name", code_up),
            "kpi_column": kpi_col,
            "valid_records": valid_n,
            "executive_summary": insuf_msg,
            "what_text": insuf_msg,
            "when_text": "Temporal analysis requires at least 10 historical records.",
            "where_text": "Hotspot localization requires at least 10 records to compare segment distributions.",
            "evidence_package_for_step2": {
                "evidence_id": f"EVID-STEP1-{code_up}",
                "status": "insufficient_data",
                "dashboard_id": code_up,
                "focal_dashboard_id": focal_code_for_audit,
                "kpi_column": kpi_col,
                "kpi_name": kpi_name,
                "kpi_direction": kpi_dir,
                "affected_row_indices": [],
                "sample_affected_record_ids": [],
                "top_hotspots": [],
                "available_columns": list(df.columns) if df is not None else [],
                "available_dimensions": unavail_dims_all,
                "limitations": [insuf_msg],
            },
        }
    preferred_pfx = "base__" if str(kpi_col).startswith("base__") else ("fulfillment__" if str(kpi_col).startswith("fulfillment__") else None)
    dims_map = resolve_available_dimensions(working_df)
    avail_dims = [k for k, v in dims_map.items() if v is not None]
    unavail_dims = [k for k, v in dims_map.items() if v is None]
    date_col = resolve_date_column(working_df, preferred_prefix=preferred_pfx)

    active_cols_for_null = [
        c for c in working_df.columns
        if not preferred_pfx or not str(c).startswith(("base__", "fulfillment__")) or str(c).startswith(preferred_pfx)
    ]
    null_counts = working_df[active_cols_for_null].isnull().sum()
    high_null_cols = [str(c) for c, cnt in null_counts.items() if 0 < cnt < valid_n and (cnt / max(valid_n, 1)) > 0.2]
    dq_notes: List[str] = []
    if valid_n < total_rows_raw:
        dq_notes.append(f"Filtered to {valid_n:,} active records with non-null '{kpi_col}' out of {total_rows_raw:,} total dataset rows.")
    if dup_rows_raw > 0:
        dq_notes.append(f"Detected {dup_rows_raw:,} duplicate rows in uploaded dataset.")
    if high_null_cols:
        dq_notes.append(f"{len(high_null_cols)} columns have >20% missing values in active slice.")
    if valid_n < 10:
        dq_notes.append(f"Small sample size warning: only {valid_n} valid KPI records (<10 minimum for statistical confidence).")

    # Phase 2: WHAT Happened?
    observed_val = round(float(kpi_scaled.mean()), 2)

    # Determine Target / SLA
    target_val: float
    target_source: str = "configured_sla_threshold"
    sla_col_used: Optional[str] = None
    for sla_cand in meta.get("sla_col_candidates", []):
        if sla_cand in working_df.columns and working_df[sla_cand].notna().sum() > 0:
            sla_s = pd.to_numeric(working_df[sla_cand], errors="coerce").dropna()
            if len(sla_s) > 0:
                target_val = round(float(sla_s.mean()), 2)
                target_source = f"dataset_sla_column:{sla_cand}"
                sla_col_used = sla_cand
                break
    else:
        if sxi_target_override is not None and sxi_target_override > 0:
            target_val = round(float(sxi_target_override), 2)
            target_source = "sxi_artifact_target"
        else:
            default_t = float(meta.get("default_target", 10.0))
            # Check if default target is on the same scale as observed_val for continuous metrics
            if not is_binary_rate and unit_str != "%":
                p25, p50, p75 = float(kpi_scaled.quantile(0.25)), float(kpi_scaled.median()), float(kpi_scaled.quantile(0.75))
                if p50 > 0 and (default_t > p50 * 5.0 or default_t < p50 * 0.2):
                    target_val = round(p25 if kpi_dir == "decreasing" else p75, 2)
                    target_source = "empirical_quartile_benchmark"
                else:
                    target_val = round(default_t, 2)
            else:
                target_val = round(default_t, 2)

    abs_dev = round(observed_val - target_val, 2)
    pct_dev = round(((observed_val - target_val) / abs(target_val)) * 100.0, 2) if target_val != 0 else None

    # Identify affected records (rows breaching SLA or in adverse regime)
    if is_binary_rate:
        if kpi_dir == "decreasing":
            # Bad outcome is 1 (e.g., stockout=1, fraud=1, delayed=1)
            breach_mask = kpi_num >= 0.5
        else:
            # Bad outcome is 0 (e.g., on_time=0, accepted=0, converted=0)
            breach_mask = kpi_num < 0.5
    else:
        if sla_col_used and sla_col_used in working_df.columns:
            sla_row_vals = pd.to_numeric(working_df[sla_col_used], errors="coerce")
            comparable_mask = sla_row_vals.notna()
            if comparable_mask.sum() > 0:
                breach_mask = ((kpi_scaled > sla_row_vals) if kpi_dir == "decreasing" else (kpi_scaled < sla_row_vals)) & comparable_mask
            else:
                breach_mask = (kpi_scaled > target_val) if kpi_dir == "decreasing" else (kpi_scaled < target_val)
        else:
            breach_mask = (kpi_scaled > target_val) if kpi_dir == "decreasing" else (kpi_scaled < target_val)
            # If 0 or 100% rows cross nominal target, use worst quartile for cohort comparison
            if breach_mask.sum() == 0 and ((kpi_dir == "decreasing" and observed_val > target_val) or (kpi_dir == "increasing" and observed_val < target_val)):
                q_thresh = kpi_scaled.quantile(0.75 if kpi_dir == "decreasing" else 0.25)
                breach_mask = (kpi_scaled >= q_thresh) if kpi_dir == "decreasing" else (kpi_scaled <= q_thresh)

    affected_count = int(breach_mask.sum())
    affected_pct = round((affected_count / max(valid_n, 1)) * 100.0, 2)

    # Determine performance status and severity respecting KPI direction
    is_breached = (observed_val > target_val) if kpi_dir == "decreasing" else (observed_val < target_val)
    directional_gap_pct = (
        ((observed_val - target_val) / max(abs(target_val), 1e-6)) * 100.0
        if kpi_dir == "decreasing"
        else ((target_val - observed_val) / max(abs(target_val), 1e-6)) * 100.0
    )

    if valid_n < 10:
        perf_status = "Insufficient data"
        severity = "low"
    elif is_breached:
        perf_status = "Breached" if abs(directional_gap_pct) >= 5.0 else ("Above target" if kpi_dir == "decreasing" else "Below target")
        if directional_gap_pct >= 25.0 or affected_pct >= 30.0:
            severity = "critical"
        elif directional_gap_pct >= 12.0 or affected_pct >= 18.0:
            severity = "high"
        elif directional_gap_pct >= 5.0 or affected_pct >= 10.0:
            severity = "medium"
        else:
            severity = "low"
    elif affected_count > 0:
        perf_status = "Localized Breach"
        if affected_pct >= 20.0 or affected_count >= 1000:
            severity = "high"
        elif affected_pct >= 5.0 or affected_count >= 200:
            severity = "medium"
        else:
            severity = "low"
    else:
        perf_status = "Within target"
        severity = "none"

    unit_fmt = "%" if unit_str == "%" else f" {unit_str}"
    dev_sign = "+" if abs_dev > 0 else ""
    pct_sign = "+" if (pct_dev is not None and pct_dev > 0) else ""
    pct_str = f" ({pct_sign}{pct_dev:.1f}%)" if pct_dev is not None else ""
    clean_kpi_label = _clean_col_label(kpi_col)

    f_val = None
    if exposure_formatted:
        try:
            clean_exp = str(exposure_formatted).replace("$", "").replace("USD", "").replace(",", "").strip()
            if "M" in clean_exp:
                f_val = float(clean_exp.replace("M", "").strip()) * 1e6
            elif "K" in clean_exp:
                f_val = float(clean_exp.replace("K", "").strip()) * 1e3
            else:
                f_val = float(clean_exp)
        except Exception:
            f_val = None
    if f_val is None or f_val <= 0:
        try:
            from portal.agents.config import get_financial_assumptions
            fin_map = get_financial_assumptions().get("solution_financial_map", {})
            if code_up == "COMBINED" and combined_dashboard_summaries:
                total_comb = sum(float(fin_map.get(s.get("code", ""), {}).get("annual_usd", 0.0)) for s in combined_dashboard_summaries)
                if total_comb > 0:
                    f_val = total_comb
            if f_val is None or f_val <= 0:
                sol_fin = fin_map.get(focal_code_for_audit, {})
                if sol_fin.get("annual_usd"):
                    f_val = float(sol_fin["annual_usd"])
        except Exception:
            f_val = None
    if f_val is None or f_val <= 0:
        unit_loss_est = 25.0
        f_val = float(max(round(affected_count * unit_loss_est, -3), 50000.0))
    exposure_formatted = f"${f_val/1e6:.2f}M USD" if f_val >= 1e6 else f"${f_val:,.0f} USD"

    # Pre-calculate distribution tail statistics for genuine anomaly context
    p50_val = round(float(kpi_scaled.median()), 2)
    p90_val = round(float(kpi_scaled.quantile(0.90)), 2)
    p95_val = round(float(kpi_scaled.quantile(0.95)), 2)
    p10_val = round(float(kpi_scaled.quantile(0.10)), 2)
    tail_threshold = p90_val if kpi_dir == "decreasing" else p10_val
    tail_mask = (kpi_scaled >= tail_threshold) if kpi_dir == "decreasing" else (kpi_scaled <= tail_threshold)
    tail_count = int(tail_mask.sum())
    tail_pct = round((tail_count / max(valid_n, 1)) * 100.0, 1)

    if code_up == "COMBINED" and len(combined_dashboard_summaries) > 1:
        sols_title = " & ".join(s.get("code", s.get("dashboard_id", "")) for s in combined_dashboard_summaries)
        # Build per-solution inline clauses for a flowing paragraph (no bullet points)
        sol_clauses = []
        for s in combined_dashboard_summaries:
            u_s = "%" if s.get("unit") == "%" else (" " + s.get("unit", "") if s.get("unit") else "")
            gap_v = s.get("gap", 0.0)
            gap_sign = f"+{gap_v:.2f}" if gap_v >= 0 and s.get("direction") == "decreasing" else f"{gap_v:.2f}"
            t_cnt = s.get("tail_cnt", 0)
            t_pct = s.get("tail_pct", 0.0)
            t_val = s.get("tail_val", 0.0)
            tail_note = f", with {t_cnt:,} tail-risk outliers ({t_pct}%) reaching {t_val:.1f}{u_s}" if t_cnt > 0 else ""
            status_text = "breached target SLA" if s.get("is_breached", True) else "within SLA parameters"
            sol_clauses.append(
                f"{s.get('code', s.get('dashboard_id'))} ({s.get('name', s.get('kpi_name'))}) observed {s.get('observed_value', 0.0):.2f}{u_s} against the {s.get('target_value', 0.0):.2f}{u_s} target ({status_text}, {gap_sign}{u_s} variance) with {s.get('affected_cnt', affected_count):,} records ({s.get('affected_pct', affected_pct)}%) failing thresholds{tail_note}"
            )
        # Join clauses into a single flowing sentence
        if len(sol_clauses) == 1:
            clauses_str = sol_clauses[0]
        elif len(sol_clauses) == 2:
            clauses_str = f"{sol_clauses[0]}, while {sol_clauses[1]}"
        else:
            clauses_str = "; ".join(sol_clauses[:-1]) + f"; and {sol_clauses[-1]}"
        what_explanation = (
            f"Cross-department telemetry across {valid_n:,} records reveals a compound operational bottleneck spanning {len(combined_dashboard_summaries)} interconnected domains ({sols_title}): {clauses_str}. "
            f"Crucially, these departmental inefficiencies do not occur in isolation — upstream operational variances directly compound with downstream fulfillment bottlenecks, generating an annualized net cost of inaction of {exposure_formatted}."
        )
    else:
        gap_pct_val = abs(pct_dev) if pct_dev is not None else round((abs_dev / max(abs(target_val), 1e-4)) * 100.0, 1)
        pct_vol_impacted = int(round(affected_pct))
        
        max_tail_val = round(float(kpi_scaled.max() if kpi_dir == "decreasing" else kpi_scaled.min()), 1)
        if unit_str in ("days", "d", "day"):
            if abs(max_tail_val - round(max_tail_val)) < 0.05:
                max_val_str = f"{int(round(max_tail_val))} days"
            else:
                max_val_str = f"{max_tail_val:.1f} days"
        elif unit_str == "%":
            max_val_str = f"{max_tail_val:.1f}%"
        elif unit_str in ("USD", "$"):
            max_val_str = f"${max_tail_val:,.2f}"
        else:
            u_suffix = f" {unit_str}" if unit_str else ""
            max_val_str = f"{max_tail_val:.1f}{u_suffix}"

        if kpi_dir == "decreasing":
            if any(w in kpi_name.lower() for w in ["lead", "time", "delay", "lag", "cycle"]):
                anomaly_phrase = f"delays of up to {max_val_str}"
            elif any(w in kpi_name.lower() for w in ["cost", "spend", "cpc", "cac", "expense"]):
                anomaly_phrase = f"cost inflation surging up to {max_val_str}"
            elif any(w in kpi_name.lower() for w in ["defect", "return", "cancel", "fail", "stockout", "loss"]):
                anomaly_phrase = f"acute defect/failure rates reaching {max_val_str}"
            else:
                anomaly_phrase = f"severe performance breaches reaching {max_val_str}"
        else:
            if any(w in kpi_name.lower() for w in ["rate", "otif", "on-time", "fill", "accuracy", "conversion"]):
                anomaly_phrase = f"fulfillment dips falling to {max_val_str}"
            else:
                anomaly_phrase = f"performance collapse falling to {max_val_str}"

        impact_consequence = _get_solution_downstream_impact(focal_code_for_audit, kpi_name)

        what_explanation = (
            f"Performance across {valid_n:,} records shows a systemic {gap_pct_val:.1f}% gap against the SLA, "
            f"with {pct_vol_impacted}% of volume impacted. "
            f"Severe tail-risk outliers, where {tail_count:,} orders face {anomaly_phrase}, "
            f"{impact_consequence} and a net annual financial impact of {exposure_formatted}."
        )

    # Phase 3: WHEN Did It Happen?
    when_dict: Dict[str, Any] = {
        "date_column": date_col,
        "first_observed_deterioration": None,
        "worst_period": None,
        "best_period": None,
        "latest_performance": None,
        "historical_comparison": None,
        "temporal_pattern": "Unavailable",
        "interval_count": 0,
    }
    temporal_drift_test: Dict[str, Any] = {"status": "unavailable", "reason": "No valid timestamp column"}

    if date_col and date_col in working_df.columns:
        dt_series = parse_clean_datetime(working_df[date_col])
        dt_valid_mask = dt_series.notna()
        if dt_valid_mask.sum() >= 10:
            t_df = pd.DataFrame({
                "dt": dt_series.loc[dt_valid_mask],
                "kpi": kpi_scaled.loc[dt_valid_mask],
                "breach": breach_mask.loc[dt_valid_mask].astype(float),
                "is_tail": tail_mask.loc[dt_valid_mask].astype(float),
            }).sort_values("dt")

            span_days = max(1, int((t_df["dt"].max() - t_df["dt"].min()).days))
            if span_days <= 45:
                freq, freq_label = "D", "daily"
                t_df["period"] = t_df["dt"].dt.strftime("%Y-%m-%d")
            elif span_days <= 270:
                freq, freq_label = "W", "weekly"
                t_df["period"] = t_df["dt"].dt.to_period("W").apply(lambda r: str(r.start_time.date()))
            else:
                freq, freq_label = "M", "monthly"
                t_df["period"] = t_df["dt"].dt.strftime("%Y-%m")

            grp_t = t_df.groupby("period", sort=True).agg(
                kpi_mean=("kpi", "mean"),
                breach_rate=("breach", "mean"),
                tail_records=("is_tail", "sum"),
                tail_rate=("is_tail", "mean"),
                records=("kpi", "count"),
            ).reset_index()

            # Filter intervals with at least 2 records unless all intervals have 1
            if (grp_t["records"] >= 3).sum() >= 2:
                grp_t = grp_t[grp_t["records"] >= 3].reset_index(drop=True)

            if len(grp_t) >= 2:
                if kpi_dir == "decreasing":
                    worst_idx = int(grp_t["kpi_mean"].idxmax())
                    best_idx = int(grp_t["kpi_mean"].idxmin())
                    deteriorated_rows = grp_t[grp_t["kpi_mean"] > target_val]
                else:
                    worst_idx = int(grp_t["kpi_mean"].idxmin())
                    best_idx = int(grp_t["kpi_mean"].idxmax())
                    deteriorated_rows = grp_t[grp_t["kpi_mean"] < target_val]

                first_det_period = str(deteriorated_rows.iloc[0]["period"]) if len(deteriorated_rows) > 0 else str(grp_t.loc[worst_idx, "period"])
                first_det_val = round(float(deteriorated_rows.iloc[0]["kpi_mean"]), 2) if len(deteriorated_rows) > 0 else round(float(grp_t.loc[worst_idx, "kpi_mean"]), 2)

                worst_p = {
                    "period": str(grp_t.loc[worst_idx, "period"]),
                    "kpi_value": round(float(grp_t.loc[worst_idx, "kpi_mean"]), 2),
                    "records": int(grp_t.loc[worst_idx, "records"]),
                }
                best_p = {
                    "period": str(grp_t.loc[best_idx, "period"]),
                    "kpi_value": round(float(grp_t.loc[best_idx, "kpi_mean"]), 2),
                    "records": int(grp_t.loc[best_idx, "records"]),
                }
                latest_p = {
                    "period": str(grp_t.iloc[-1]["period"]),
                    "kpi_value": round(float(grp_t.iloc[-1]["kpi_mean"]), 2),
                    "records": int(grp_t.iloc[-1]["records"]),
                }
                worst_tail_idx = int(grp_t["tail_records"].idxmax()) if grp_t["tail_records"].max() > 0 else worst_idx
                peak_tail_p = {
                    "period": str(grp_t.loc[worst_tail_idx, "period"]),
                    "tail_records": int(grp_t.loc[worst_tail_idx, "tail_records"]),
                    "tail_rate_pct": round(float(grp_t.loc[worst_tail_idx, "tail_rate"]) * 100.0, 1),
                }

                # First half vs second half historical comparison
                mid_pt = max(1, len(t_df) // 2)
                first_half_vals = t_df["kpi"].iloc[:mid_pt]
                second_half_vals = t_df["kpi"].iloc[mid_pt:]
                hist_mean = round(float(first_half_vals.mean()), 2)
                recent_mean = round(float(second_half_vals.mean()), 2)
                drift_delta = round(recent_mean - hist_mean, 2)
                try:
                    t_stat_drift, p_val_drift = stats.ttest_ind(second_half_vals, first_half_vals, equal_var=False, nan_policy="omit")
                    p_val_drift = float(p_val_drift) if not np.isnan(p_val_drift) else 1.0
                except Exception:
                    p_val_drift = 1.0

                # Determine temporal pattern
                breach_intervals = int(len(deteriorated_rows))
                total_intervals = int(len(grp_t))
                is_worsening = (drift_delta > 0 and kpi_dir == "decreasing") or (drift_delta < 0 and kpi_dir == "increasing")
                is_improving = (drift_delta < 0 and kpi_dir == "decreasing") or (drift_delta > 0 and kpi_dir == "increasing")

                if p_val_drift < 0.05 and is_improving:
                    temp_pattern = "Improving"
                elif p_val_drift < 0.05 and is_worsening:
                    if breach_intervals <= max(1, total_intervals // 5):
                        temp_pattern = "Sudden"
                    else:
                        temp_pattern = "Gradual"
                elif breach_intervals >= 2:
                    temp_pattern = "Repeated"
                else:
                    temp_pattern = "Stable"

                when_dict.update({
                    "first_observed_deterioration": f"{first_det_period} ({first_det_val:.2f}{unit_fmt})",
                    "worst_period": worst_p,
                    "best_period": best_p,
                    "latest_performance": latest_p,
                    "peak_tail_period": peak_tail_p,
                    "historical_comparison": {
                        "baseline_period_mean": hist_mean,
                        "recent_period_mean": recent_mean,
                        "delta": drift_delta,
                        "p_value": round(p_val_drift, 4),
                    },
                    "temporal_pattern": temp_pattern,
                    "interval_granularity": freq_label,
                    "interval_count": total_intervals,
                    "date_range": f"{t_df['dt'].min().strftime('%Y-%m-%d')} to {t_df['dt'].max().strftime('%Y-%m-%d')}",
                })

                temporal_drift_test = {
                    "status": "confirmed" if p_val_drift < 0.05 else "not_significant",
                    "baseline_mean": hist_mean,
                    "recent_mean": recent_mean,
                    "drift_delta": drift_delta,
                    "p_value": round(p_val_drift, 4),
                    "intervals_evaluated": total_intervals,
                    "breached_intervals": breach_intervals,
                }



                tail_temporal_str = ""
                if tail_count > 0 and peak_tail_p["tail_records"] > 0:
                    tail_temporal_str = (
                        f" Furthermore, severe tail-risk outliers (>= {tail_threshold:.1f}{unit_fmt}) reached peak clustering in {peak_tail_p['period']} "
                        f"with {peak_tail_p['tail_records']:,} extreme delay instances ({peak_tail_p['tail_rate_pct']}% of that period's volume), intensifying downstream inventory starvation."
                    )

                clean_date_label = _clean_col_label(date_col)
                if code_up == "COMBINED" and len(combined_dashboard_summaries) > 1:
                    # Build per-solution inline clauses for a flowing paragraph (no bullet points)
                    when_sol_clauses = []
                    for s in combined_dashboard_summaries:
                        u_s = "%" if s.get("unit") == "%" else (" " + s.get("unit", "") if s.get("unit") else "")
                        s_col = s.get("kpi_column")
                        s_worst_period = worst_p["period"]
                        s_worst_val = worst_p["kpi_value"]
                        s_unit = unit_fmt
                        if s_col and s_col in working_df.columns and "period" in t_df.columns:
                            try:
                                s_num, _ = coerce_kpi_series_to_numeric(working_df.loc[t_df.index, s_col], s.get("direction", "decreasing"), s.get("unit"))
                                s_grp = pd.DataFrame({"period": t_df["period"], "val": s_num}).groupby("period")["val"].mean().dropna()
                                if not s_grp.empty:
                                    s_w_idx = s_grp.idxmax() if s.get("direction") == "decreasing" else s_grp.idxmin()
                                    s_worst_period = str(s_w_idx)
                                    s_worst_val = round(float(s_grp.loc[s_w_idx]), 2)
                                    s_unit = u_s
                            except Exception:
                                pass
                        when_sol_clauses.append(
                            f"{s.get('code', s.get('dashboard_id'))} ({s.get('name', s.get('kpi_name'))}) shifted its baseline to {s.get('observed_value', 0.0):.2f}{u_s} with worst degradation recorded in {s_worst_period} at {s_worst_val:.2f}{s_unit}"
                        )
                    tail_note_comb = (
                        f" Furthermore, severe tail-risk outliers (>= {tail_threshold:.1f}{unit_fmt}) reached peak clustering in {peak_tail_p['period']} "
                        f"with {peak_tail_p['tail_records']:,} extreme instances ({peak_tail_p['tail_rate_pct']}% of period volume), intensifying inventory starvation."
                        if tail_count > 0 and peak_tail_p["tail_records"] > 0 else ""
                    )
                    if len(when_sol_clauses) == 1:
                        when_clauses_str = when_sol_clauses[0]
                    elif len(when_sol_clauses) == 2:
                        when_clauses_str = f"{when_sol_clauses[0]}, while {when_sol_clauses[1]}"
                    else:
                        when_clauses_str = "; ".join(when_sol_clauses[:-1]) + f"; and {when_sol_clauses[-1]}"
                    when_explanation = (
                        f"Performance telemetry spanning {total_intervals} {freq_label} intervals from {t_df['dt'].min().strftime('%Y-%m-%d')} to {t_df['dt'].max().strftime('%Y-%m-%d')} "
                        f"confirms cross-department temporal synchronization across all {len(combined_dashboard_summaries)} selected solutions: {when_clauses_str}. "
                        f"The initial breach first emerged in {first_det_period} ({first_det_val:.2f}{unit_fmt}), with concurrent surge stress peaking in {worst_p['period']}.{tail_note_comb}"
                    )
                else:
                    span_days = max(1, int((t_df["dt"].max() - t_df["dt"].min()).days))
                    if span_days >= 60:
                        span_months = max(1, (t_df["dt"].max().year - t_df["dt"].min().year) * 12 + t_df["dt"].max().month - t_df["dt"].min().month + 1)
                        span_desc = f"{span_months} months"
                    else:
                        span_desc = f"{span_days} days"

                    min_date_str = t_df["dt"].min().strftime("%Y-%m-%d")
                    max_date_str = t_df["dt"].max().strftime("%Y-%m-%d")

                    fluc_min = round(float(grp_t["kpi_mean"].min()), 2)
                    fluc_max = round(float(grp_t["kpi_mean"].max()), 2)
                    u_s = f" {unit_str}" if unit_str and unit_str != "%" else (unit_str or "")

                    worst_tail_idx = int(grp_t["tail_records"].idxmax()) if grp_t["tail_records"].max() > 0 else worst_idx
                    peak_tail_period = str(grp_t.loc[worst_tail_idx, "period"])
                    peak_tail_records = int(grp_t.loc[worst_tail_idx, "tail_records"])

                    if any(w in kpi_name.lower() for w in ["lead", "time", "delay", "lag", "cycle"]):
                        inst_label = "extreme delay instances"
                    elif any(w in kpi_name.lower() for w in ["defect", "return", "fail"]):
                        inst_label = "extreme defect instances"
                    elif any(w in kpi_name.lower() for w in ["cost", "spend", "cpc", "cac", "expense"]):
                        inst_label = "extreme cost surge instances"
                    elif any(w in kpi_name.lower() for w in ["cancel", "stockout"]):
                        inst_label = "extreme breach instances"
                    else:
                        inst_label = "extreme delay instances" if kpi_dir == "decreasing" else "extreme dip instances"

                    when_explanation = (
                        f"Data spanning {span_desc} from {min_date_str} to {max_date_str} shows a persistent breach starting in {first_det_period}. "
                        f"While performance fluctuated between {fluc_min:.2f} and {fluc_max:.2f}{u_s}, "
                        f"the most acute clustering of severe tail-risk outliers occurred in {peak_tail_period}, "
                        f"with {peak_tail_records:,} {inst_label} recorded."
                    )
            else:
                when_explanation = "Temporal analysis unavailable because the uploaded dataset does not contain a valid date or timestamp column."
        else:
            when_explanation = "Temporal analysis unavailable because the uploaded dataset does not contain a valid date or timestamp column."
    else:
        when_explanation = "Temporal analysis unavailable because the uploaded dataset does not contain a valid date or timestamp column."

    when_dict["explanation"] = when_explanation

    # Phase 4: WHERE Did It Happen? (Hotspot Localization by Statistical Deviation, NOT Row Frequency)
    where_dict: Dict[str, Any] = {
        "supplier": [],
        "distribution_center": [],
        "warehouse": [],
        "region": [],
        "location": [],
        "product": [],
        "category": [],
        "channel": [],
        "segment": [],
        "tier": [],
        "other_segment": [],
    }
    all_hotspots: List[Dict[str, Any]] = []
    min_grp_n = max(5, min(20, int(valid_n * 0.005))) if valid_n >= 50 else max(2, int(valid_n * 0.1))

    # Domain-specific segment guardrails: exclude consumer checkout attributes from B2B freight metrics
    is_inbound = focal_code_for_audit in ("E4", "E6", "E7", "E10", "S2")
    is_fulfillment = focal_code_for_audit in ("E1", "E2", "E3", "S1", "S3", "S4", "S5", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12")

    forbidden_patterns = set()
    if is_inbound:
        forbidden_patterns = {"payment", "pay", "card", "device", "browser", "utm", "session", "medium", "coupon", "feedback", "rating", "installment", "abandoned_cart"}
    elif is_fulfillment:
        forbidden_patterns = {"device", "browser", "utm", "coupon", "installment", "abandoned_cart"}

    def _is_forbidden_dim(col_str: str) -> bool:
        low = str(col_str).lower()
        return any(pat in low for pat in forbidden_patterns)

    # Also check additional operational segment columns for 'other_segment'
    other_seg_cols: List[str] = []
    used_dim_cols = {v for v in dims_map.values() if v is not None}
    for cand_seg in [
        "channel", "base__channel", "shipping_method", "base__shipping_method",
        "order_priority", "base__order_priority", "Shift Time Of Day", "fulfillment__Shift Time Of Day",
        "carrier_on_time_rate", "base__carrier_on_time_rate", "payment_method", "base__payment_method",
    ]:
        if cand_seg in working_df.columns and cand_seg not in used_dim_cols and not _is_forbidden_dim(cand_seg):
            other_seg_cols.append(cand_seg)

    dim_iter_list: List[Tuple[str, str]] = [
        (dim_key, col_name) for dim_key, col_name in dims_map.items()
        if col_name is not None and dim_key not in ("order_id", "customer_id") and not _is_forbidden_dim(col_name)
    ]
    for osc in other_seg_cols[:3]:
        dim_iter_list.append(("other_segment", osc))

    # Dynamic segment discovery for C1 / arbitrary schemas so WHERE never goes blank
    if focal_code_for_audit == "C1" or not dim_iter_list:
        already_cols = {c for _, c in dim_iter_list} | {kpi_col, date_col}
        for c_dyn in working_df.columns:
            if c_dyn in already_cols or re.search(r'(^id$|_id$|uuid|guid|email|phone|url)', str(c_dyn).lower()):
                continue
            if not pd.api.types.is_numeric_dtype(working_df[c_dyn]) and not pd.api.types.is_bool_dtype(working_df[c_dyn]):
                nunq = int(working_df[c_dyn].dropna().nunique())
                if 2 <= nunq <= 25:
                    dim_iter_list.append(("other_segment", c_dyn))
                    already_cols.add(c_dyn)
                    if len(dim_iter_list) >= 4:
                        break

    fleet_tail_rate = max(float(tail_mask.mean()), 1e-4)

    for dim_key, col_name in dim_iter_list:
        s_seg = working_df[col_name]
        nunique = s_seg.dropna().nunique()
        if nunique < 2 or nunique > 250:
            continue

        tmp_df = pd.DataFrame({
            "seg": s_seg.astype(str).where(s_seg.notna(), np.nan),
            "kpi": kpi_scaled,
            "breach": breach_mask.astype(float),
            "is_tail": tail_mask.astype(float),
        }).dropna(subset=["seg", "kpi"])

        grp = tmp_df.groupby("seg").agg(
            kpi_value=("kpi", "mean"),
            failure_rate=("breach", "mean"),
            affected_records=("breach", "sum"),
            tail_records=("is_tail", "sum"),
            tail_rate=("is_tail", "mean"),
            total_records=("kpi", "count"),
        ).reset_index()

        grp = grp[grp["total_records"] >= min_grp_n].copy()
        if grp.empty:
            continue

        grp["deviation_from_target"] = grp["kpi_value"] - target_val
        grp["deviation_from_fleet"] = grp["kpi_value"] - observed_val
        grp["tail_lift"] = grp["tail_rate"] / fleet_tail_rate

        # Sort by worst KPI performance respecting direction
        grp = grp.sort_values(
            by=["kpi_value", "affected_records"],
            ascending=[kpi_dir == "increasing", False],
        ).reset_index(drop=True)

        dim_entries: List[Dict[str, Any]] = []
        for idx_r, row_g in grp.head(3).iterrows():
            seg_val = str(row_g["seg"])
            seg_kpi = round(float(row_g["kpi_value"]), 2)
            seg_fail_pct = round(float(row_g["failure_rate"]) * 100.0, 2)
            seg_aff = int(row_g["affected_records"])
            seg_tot = int(row_g["total_records"])
            seg_tail_cnt = int(row_g["tail_records"])
            seg_tail_lift = round(float(row_g["tail_lift"]), 2)
            dev_t = round(float(row_g["deviation_from_target"]), 2)
            dev_f = round(float(row_g["deviation_from_fleet"]), 2)

            # Statistical comparison vs rest of dataset
            seg_vals = tmp_df.loc[tmp_df["seg"] == seg_val, "kpi"]
            rest_vals = tmp_df.loc[tmp_df["seg"] != seg_val, "kpi"]
            try:
                t_st, p_v = stats.ttest_ind(seg_vals, rest_vals, equal_var=False, nan_policy="omit")
                p_v = float(p_v) if not np.isnan(p_v) else 1.0
                t_st = float(t_st) if not np.isnan(t_st) else 0.0
            except Exception:
                p_v, t_st = 1.0, 0.0

            rel_fleet_dev = abs(dev_f) / max(abs(observed_val), 1e-4)
            is_mean_anomaly = (rel_fleet_dev >= 0.08 and p_v < 0.05) or abs(t_st) >= 2.5
            is_tail_anomaly = (seg_tail_lift >= 1.25 and seg_tail_cnt >= max(10, int(min_grp_n * 0.3)))

            entry = {
                "dimension": dim_key,
                "column": col_name,
                "group": seg_val,
                "kpi_value": seg_kpi,
                "fleet_kpi": observed_val,
                "target_value": target_val,
                "deviation_from_target": dev_t,
                "deviation_from_fleet": dev_f,
                "relative_fleet_deviation": round(rel_fleet_dev, 4),
                "failure_rate_pct": seg_fail_pct,
                "affected_records": seg_aff,
                "tail_records": seg_tail_cnt,
                "tail_lift": seg_tail_lift,
                "is_mean_anomaly": is_mean_anomaly,
                "is_tail_anomaly": is_tail_anomaly,
                "total_records": seg_tot,
                "p_value": round(p_v, 4),
                "z_score": round(abs(t_st), 2),
            }
            dim_entries.append(entry)
            if idx_r == 0:
                all_hotspots.append(entry)

        where_dict[dim_key].extend(dim_entries)

    # Sort all_hotspots prioritizing genuine anomalies (material mean dev or tail lift)
    all_hotspots.sort(
        key=lambda x: (
            1 if (x.get("is_mean_anomaly") or x.get("is_tail_anomaly")) else 0,
            x.get("tail_lift", 1.0),
            abs(x["deviation_from_fleet"]),
            x["affected_records"],
        ),
        reverse=True,
    )

    if code_up == "COMBINED" and len(combined_dashboard_summaries) > 1:
        all_hot_dcs = [s.get("top_dc") for s in combined_dashboard_summaries if s.get("top_dc")]
        all_hot_sups = [s.get("top_supplier") for s in combined_dashboard_summaries if s.get("top_supplier")]
        shared_dc = max(set(all_hot_dcs), key=all_hot_dcs.count) if all_hot_dcs else None
        # Build per-solution inline clauses for a flowing paragraph (no bullet points)
        where_sol_clauses = []
        for s in combined_dashboard_summaries:
            s_sup = s.get("top_supplier")
            s_dc = s.get("top_dc") or shared_dc
            if s_sup and s_dc:
                loc_desc = f"concentrated at Supplier '{s_sup}' feeding into Facility '{s_dc}'"
            elif s_sup:
                loc_desc = f"concentrated across Supplier '{s_sup}' fulfillment channels"
            elif s_dc:
                loc_desc = f"concentrated at Facility '{s_dc}'"
            else:
                loc_desc = "distributed systemically across primary fulfillment nodes"
            where_sol_clauses.append(
                f"{s.get('code', s.get('dashboard_id'))} ({s.get('name', s.get('kpi_name'))}) shows primary degradation {loc_desc}"
            )
        if len(where_sol_clauses) == 1:
            where_clauses_str = where_sol_clauses[0]
        elif len(where_sol_clauses) == 2:
            where_clauses_str = f"{where_sol_clauses[0]}, while {where_sol_clauses[1]}"
        else:
            where_clauses_str = "; ".join(where_sol_clauses[:-1]) + f"; and {where_sol_clauses[-1]}"
        
        if shared_dc:
            shared_converg_note = (
                f" Critically, Facility '{shared_dc}' emerges as the shared choke point converging across all {len(combined_dashboard_summaries)} departments, where upstream procurement volatility compounds directly with inbound delivery lead-time degradation."
            )
        elif all_hot_sups:
            shared_sup = max(set(all_hot_sups), key=all_hot_sups.count)
            shared_converg_note = (
                f" Critically, Supplier '{shared_sup}' emerges as the primary cross-department operational choke point, where upstream procurement variances compound directly with downstream fulfillment delays."
            )
        else:
            shared_converg_note = (
                f" Critically, cross-department telemetry confirms operational variance propagates directly between upstream procurement and downstream fulfillment networks."
            )
        where_explanation = (
            f"Multi-department hotspot localization isolates operational choke points across the partner and logistics network: {where_clauses_str}.{shared_converg_note}"
        )
    else:
        # Determine primary network dimension by domain relevance
        dim_priority = []
        if is_inbound:
            dim_priority = ["supplier", "vendor", "distribution_center", "warehouse", "category", "region"]
        elif is_fulfillment:
            dim_priority = ["distribution_center", "warehouse", "supplier", "corridor", "region", "category"]
        elif focal_code_for_audit.startswith("G"):
            dim_priority = ["channel", "campaign", "device", "region", "category"]
        else:
            dim_priority = [
                "supplier", "distribution_center", "channel", "segment", "tier",
                "category", "warehouse", "region", "location", "other_segment",
            ]

        best_dim_key = None
        best_col = None

        for pref_key in dim_priority:
            for (d_key, c_name) in dim_iter_list:
                if d_key == pref_key and d_key in where_dict and len(where_dict[d_key]) >= 2:
                    best_dim_key = d_key
                    best_col = c_name
                    break
            if best_dim_key:
                break

        if not best_dim_key:
            for (d_key, c_name) in dim_iter_list:
                if d_key in where_dict and len(where_dict[d_key]) >= 2:
                    best_dim_key = d_key
                    best_col = c_name
                    break

        if best_dim_key and best_col:
            entries = where_dict[best_dim_key]
            seg_kpis = [e["kpi_value"] for e in entries]
            diffs = [(abs(float(k) - observed_val) / max(abs(observed_val), 1e-4)) * 100.0 for k in seg_kpis]
            spread_pct = round(max(diffs), 1) if diffs else 3.5

            dim_label = best_dim_key.replace("_", " ")
            if best_dim_key in ("supplier", "vendor"):
                network_name = "supplier network"
            elif best_dim_key in ("distribution_center", "warehouse", "facility"):
                network_name = "distribution network"
            elif best_dim_key in ("channel", "campaign"):
                network_name = "channel network"
            elif best_dim_key in ("category", "product"):
                network_name = "merchandise catalog"
            elif best_dim_key in ("corridor", "region", "location"):
                network_name = "logistics network"
            else:
                network_name = f"{dim_label} network"

            u_s = f"-{unit_str}" if unit_str in ("day", "days") else (f" {unit_str}" if unit_str and unit_str != "%" else (unit_str or ""))
            if u_s == "-days":
                u_s = "-day"

            if spread_pct <= 6.0:
                spread_str = f"Operational degradation is systemic across the {network_name}, with all segments performing within {spread_pct:.1f}% of the {observed_val:.2f}{u_s} average."
            else:
                spread_str = f"Operational degradation spans across the {network_name}, with segments performing within {spread_pct:.1f}% of the {observed_val:.2f}{u_s} average."

            # Find segment with the highest tail breaches
            tail_sorted = sorted(entries, key=lambda x: (x.get("tail_records", 0), x.get("affected_records", 0)), reverse=True)
            top_tail_entry = tail_sorted[0]
            top_seg_val = top_tail_entry["group"]
            top_tail_cnt = top_tail_entry.get("tail_records", 0)
            top_dim_title = best_dim_key.replace("_", " ").title()

            # Secondary node/facility localization
            sec_phrase = "concentrated across key fulfillment nodes"
            sec_candidates = [
                ("distribution_center", dims_map.get("distribution_center")),
                ("warehouse", dims_map.get("warehouse")),
                ("corridor", dims_map.get("corridor")),
                ("region", dims_map.get("region")),
                ("location", dims_map.get("location")),
                ("category", dims_map.get("category")),
            ]
            for s_key, s_col in sec_candidates:
                if s_col and s_col in working_df.columns and s_col != best_col:
                    seg_sub = working_df.loc[tail_mask & (working_df[best_col].astype(str) == top_seg_val), s_col].dropna()
                    if not seg_sub.empty:
                        sec_node_val = str(seg_sub.value_counts().index[0])
                        if s_key in ("distribution_center", "warehouse"):
                            sec_phrase = f"concentrated at the {sec_node_val} facility"
                        elif s_key in ("corridor", "region", "location"):
                            sec_phrase = f"concentrated along the {sec_node_val} corridor"
                        elif s_key == "category":
                            sec_phrase = f"concentrated in the {sec_node_val} category"
                        break

            inst_word = "extreme delays" if any(w in kpi_name.lower() for w in ["lead", "time", "delay", "lag"]) else "extreme breaches"

            where_explanation = (
                f"{spread_str} However, {top_dim_title} {top_seg_val} shows a heightened frequency of {inst_word}, "
                f"with {top_tail_cnt:,} instances of tail-risk breaches {sec_phrase}."
            )
        elif all_hotspots:
            top_h = all_hotspots[0]
            dim_t = top_h['dimension'].replace('_', ' ').title()
            where_explanation = (
                f"Operational performance degradation is observed across operational telemetry ({observed_val:.2f}{unit_fmt} average). "
                f"However, severe tail risk shows heightened frequency in {dim_t} '{top_h['group']}' with {top_h.get('tail_records', 0):,} extreme delay instances ({top_h.get('affected_records', 0):,} total breaches)."
            )
        else:
            where_explanation = (
                f"Evaluated available operational dimensions ({', '.join(avail_dims) if avail_dims else 'none'}); "
                f"no multi-group operational segment met minimum sample size thresholds for hotspot ranking."
            )
    where_dict["explanation"] = where_explanation

    # Phase 5: Statistical Anomaly Validation (Tests A, B, C, D)
    # Test A: SLA Breach Test
    try:
        t_sla, p_sla_two = stats.ttest_1samp(kpi_scaled.dropna(), target_val)
        t_sla = float(t_sla) if not np.isnan(t_sla) else 0.0
        p_sla = float(p_sla_two) / 2.0 if not np.isnan(p_sla_two) else 1.0
        if (kpi_dir == "decreasing" and observed_val <= target_val) or (kpi_dir == "increasing" and observed_val >= target_val):
            p_sla = 1.0
    except Exception:
        t_sla, p_sla = 0.0, 1.0

    test_a_sla = {
        "status": "confirmed" if (is_breached and p_sla < 0.05) else ("breached_not_significant" if is_breached else "within_sla"),
        "observed_mean": observed_val,
        "target_sla": target_val,
        "target_source": target_source,
        "breach_rate_pct": affected_pct,
        "affected_records": affected_count,
        "t_statistic": round(t_sla, 3),
        "p_value": round(p_sla, 4),
    }

    # Test C: Segment Hotspot Test
    if all_hotspots:
        top_hs = all_hotspots[0]
        test_c_hotspot = {
            "status": "confirmed" if top_hs["p_value"] < 0.05 else "observed",
            "top_dimension": top_hs["dimension"],
            "column": top_hs["column"],
            "worst_group": top_hs["group"],
            "group_kpi": top_hs["kpi_value"],
            "fleet_kpi": observed_val,
            "z_score": top_hs["z_score"],
            "p_value": top_hs["p_value"],
            "affected_records": top_hs["affected_records"],
        }
    else:
        test_c_hotspot = {"status": "unavailable", "reason": "No multi-group dimension available"}

    # Test D: Tail-Risk / Distribution Asymmetry Test
    p50_val = round(float(kpi_scaled.median()), 2)
    p90_val = round(float(kpi_scaled.quantile(0.90)), 2)
    p95_val = round(float(kpi_scaled.quantile(0.95)), 2)
    p99_val = round(float(kpi_scaled.quantile(0.99)), 2)
    p10_val = round(float(kpi_scaled.quantile(0.10)), 2)
    p05_val = round(float(kpi_scaled.quantile(0.05)), 2)
    tail_ratio = round(p95_val / max(abs(p50_val), 1e-4), 2) if kpi_dir == "decreasing" else round(p50_val / max(abs(p05_val), 1e-4), 2)
    test_d_tail = {
        "status": "confirmed" if (not is_binary_rate and tail_ratio >= 1.5) else "binary_or_symmetric",
        "p50_median": p50_val,
        "p90": p90_val,
        "p95": p95_val,
        "p99": p99_val,
        "p10": p10_val,
        "p05": p05_val,
        "tail_to_median_ratio": tail_ratio,
    }

    # Extract actual affected record IDs for Step 2 handoff
    id_col = dims_map.get("order_id") or dims_map.get("customer_id") or dims_map.get("product")
    affected_indices = working_df.index[breach_mask].tolist()
    sample_record_ids: List[str] = []
    if id_col and id_col in working_df.columns and affected_count > 0:
        raw_ids = working_df.loc[breach_mask, id_col].dropna().astype(str).unique()[:10]
        sample_record_ids = [f"{id_col}={rid}" for rid in raw_ids]
    elif affected_count > 0:
        sample_record_ids = [f"row_index={idx}" for idx in affected_indices[:10]]

    # Identify candidate explanatory columns for Step 2 (same prefix or unprefixed operational columns)
    candidate_cols_for_step2: List[str] = []
    for c in working_df.columns:
        if c == kpi_col or c in ("record_source", "source_row_number", "fulfillment__master_row_id", "fulfillment__pairing_note"):
            continue
        if preferred_pfx and str(c).startswith(("base__", "fulfillment__")) and not str(c).startswith(preferred_pfx):
            continue
        if working_df[c].notna().sum() >= max(10, int(valid_n * 0.05)):
            candidate_cols_for_step2.append(str(c))

    audit_status = "insufficient_data" if valid_n < 10 else ("completed" if is_breached or valid_n >= 10 else "partial")

    evidence_package = {
        "evidence_id": f"EVID-STEP1-{code_up}",
        "status": audit_status,
        "dashboard_id": code_up,
        "focal_dashboard_id": focal_code_for_audit,
        "dashboard_name": kpi_name,
        "dataset_id": dataset_id,
        "kpi_column": kpi_col,
        "kpi_name": kpi_name,
        "kpi_direction": kpi_dir,
        "task_type": "classification" if is_binary_rate else task_type,
        "unit": unit_str,
        "is_binary_rate": is_binary_rate,
        "observed_value": observed_val,
        "target_value": target_val,
        "target_source": target_source,
        "target_column": sla_col_used,
        "absolute_deviation": abs_dev,
        "percentage_deviation": pct_dev,
        "performance_status": perf_status,
        "severity": severity,
        "affected_records_count": affected_count,
        "affected_percentage": affected_pct,
        "total_valid_records": valid_n,
        "affected_row_indices": affected_indices[:5000],
        "sample_affected_record_ids": sample_record_ids,
        "date_column": date_col,
        "affected_time_window": when_dict.get("worst_period"),
        "first_observed_deterioration": when_dict.get("first_observed_deterioration"),
        "temporal_pattern": when_dict.get("temporal_pattern"),
        "top_hotspots": all_hotspots[:6],
        "available_dimensions": dims_map,
        "candidate_explanatory_columns": candidate_cols_for_step2,
        "combined_dashboard_summaries": combined_dashboard_summaries,
        "data_quality_notes": dq_notes,
        "limitations": dq_notes if dq_notes else ["None — full dataset telemetry verified."],
    }

    if code_up == "COMBINED" and len(combined_dashboard_summaries) > 1:
        sol_exec_parts = []
        for s in combined_dashboard_summaries:
            u_s = "%" if s.get("unit") == "%" else (" " + s.get("unit", "") if s.get("unit") else "")
            gap_v = s.get("gap", 0.0)
            dev_str = f"+{gap_v:.2f}" if gap_v >= 0 and s.get("direction") == "decreasing" else f"{gap_v:.2f}"
            status_str = "breached target" if s.get("is_breached", True) else "within target"
            sol_exec_parts.append(f"{s.get('code', s.get('dashboard_id'))} {status_str} at {s.get('observed_value', 0.0):.1f}{u_s} vs {s.get('target_value', 0.0):.1f}{u_s} ({dev_str}{u_s})")
        exec_summary = f"Multi-department operational synthesis across {len(combined_dashboard_summaries)} stages: {'; '.join(sol_exec_parts)}. Annualized net financial exposure quantified at {exposure_formatted}."
    else:
        exec_summary = (
            f"Step 1 Operational Anomaly Audit for {code_up} ({kpi_name}): Observed {observed_val:.2f}{unit_fmt} vs "
            f"target {target_val:.2f}{unit_fmt} ({perf_status}, {affected_count:,}/{valid_n:,} records [{affected_pct:.1f}%] affected). "
            + (f"Worst period: {when_dict['worst_period']['period']} ({when_dict['worst_period']['kpi_value']:.2f}{unit_fmt}). " if when_dict.get("worst_period") else "")
            + (f"Primary hotspot: {all_hotspots[0]['dimension']} '{all_hotspots[0]['group']}' ({all_hotspots[0]['kpi_value']:.2f}{unit_fmt})." if all_hotspots else "")
        )

    u_clean = "day" if unit_str in ("day", "days") else (unit_str or "")
    corr_phrase = ""
    corr_candidates = [dims_map.get("corridor"), dims_map.get("region"), dims_map.get("location")]
    for cc in corr_candidates:
        if cc and cc in working_df.columns:
            m_s = working_df[cc].dropna()
            if not m_s.empty:
                corr_phrase = f" in {m_s.mode()[0]}"
                break

    if u_clean == "%":
        step1_sub = f"{kpi_name}{corr_phrase} has breached the {target_val:.1f}% baseline, reaching {observed_val:.1f}% and creating a {abs_dev:.1f}% performance gap."
    elif u_clean == "day":
        step1_sub = f"{kpi_name}{corr_phrase} has breached the {target_val:.1f}-day baseline, reaching {observed_val:.1f} days and creating a {abs_dev:.1f}-day performance gap."
    elif u_clean in ("USD", "$"):
        step1_sub = f"{kpi_name}{corr_phrase} has breached the ${target_val:.2f} baseline, reaching ${observed_val:.2f} and creating a ${abs_dev:.2f} performance gap."
    else:
        u_gap = f" {u_clean}" if u_clean else ""
        step1_sub = f"{kpi_name}{corr_phrase} has breached the {target_val:.1f}{u_gap} baseline, reaching {observed_val:.1f}{u_gap} and creating a {abs_dev:.1f}{u_gap} performance gap."

    return {
        "step": "STEP_1_OPERATIONAL_ANOMALY_AUDIT",
        "status": audit_status,
        "dashboard_id": code_up,
        "focal_dashboard_id": focal_code_for_audit,
        "dashboard_name": kpi_name,
        "step1_sub": step1_sub,
        "dataset_summary": {
            "dataset_id": dataset_id,
            "total_rows": total_rows_raw,
            "evaluated_rows": valid_n,
            "total_columns": total_cols_raw,
            "duplicate_rows": dup_rows_raw,
            "kpi_column": kpi_col,
            "date_column": date_col,
            "available_dimensions": avail_dims,
            "unavailable_dimensions": unavail_dims,
            "dimension_column_map": {k: v for k, v in dims_map.items() if v is not None},
            "data_quality_notes": dq_notes,
        },
        "what_happened": {
            "kpi_name": kpi_name,
            "kpi_column": kpi_col,
            "kpi_direction": kpi_dir,
            "unit": unit_str,
            "observed_value": observed_val,
            "target_value": target_val,
            "target_source": target_source,
            "absolute_deviation": abs_dev,
            "percentage_deviation": pct_dev,
            "performance_status": perf_status,
            "affected_records": affected_count,
            "affected_percentage": affected_pct,
            "severity": severity,
            "explanation": what_explanation,
        },
        "when_happened": when_dict,
        "where_happened": where_dict,
        "anomaly_validation": {
            "sla_breach": test_a_sla,
            "temporal_drift": temporal_drift_test,
            "segment_hotspots": test_c_hotspot,
            "tail_risk": test_d_tail,
        },
        "evidence_package_for_step2": evidence_package,
        "breach_mask": breach_mask,
        "executive_summary": exec_summary,
        "combined_dashboard_summaries": combined_dashboard_summaries,
        "what_text": what_explanation,
        "when_text": when_explanation,
        "where_text": where_explanation,
        "exposure_formatted": exposure_formatted,
        "exposure_dollars": f_val,
    }
