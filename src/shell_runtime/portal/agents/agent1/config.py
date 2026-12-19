"""
Agent 1 Configuration & Canonical Registries.
Standalone configuration for multi-dataset ingestion, lossless merging,
leakage-safe preprocessing, and EDA profiling.
"""

from typing import Dict, List, Set

# Common join-key aliases grouped by canonical key name
JOIN_KEY_SYNONYMS: Dict[str, List[str]] = {
    "order_id": ["order_id", "order id", "orderid", "ord_id", "sales_order_id"],
    "customer_id": ["customer_id", "customer id", "customerid", "cust_id", "client_id"],
    "user_pseudo_id": ["user_pseudo_id", "user_id", "userid", "visitor_id"],
    "product_id": ["product_id", "product id", "productid", "prod_id", "item_id"],
    "sku_id": ["sku_id", "sku id", "skuid", "sku"],
    "supplier_id": ["supplier_id", "supplier id", "vendor_id", "vendor id"],
    "dc_id": ["dc_id", "dc id", "warehouse_id", "fulfillment_center_id", "location_id"],
    "store_id": ["store_id", "store id", "branch_id"],
    "shipment_id": ["shipment_id", "shipment id", "tracking_id"],
    "invoice_id": ["invoice_id", "invoice id"],
}

# Domain detection signatures (column substrings -> domain label)
DOMAIN_SIGNATURES: Dict[str, List[str]] = {
    "Get Order (Acquisition & Traffic)": [
        "user_pseudo_id", "sessioncampaign", "sessionsource", "sessionmedium",
        "sessionprimarychannelgroup", "gclid", "bounce", "landing_page",
    ],
    "Execute Order (Procurement & Supply)": [
        "lead_time_days", "purchase_cost", "supplier_id", "is_po_compliant",
        "stock_out_flag", "margin_leakage", "is_high_defect_risk", "sales_quantity",
    ],
    "Order Fulfillment (Warehouse & Logistics)": [
        "s1 order acceptance", "s2_order_validation", "pick_pack", "carrier",
        "delivery_delay", "otif", "fulfillment", "shipped_date",
    ],
    "Service Order (After-Sales & Support)": [
        "ticket_id", "return_reason", "refund", "sla_breach", "csat",
        "warranty", "service_type", "resolution_time",
    ],
}

# Protected KPI / target / ID columns that must NEVER be dropped as zero-variance,
# imputed with destructive encoding, or clipped as outliers in raw/protected outputs.
PROTECTED_KPI_COLUMNS: Set[str] = {
    # Primary & foreign IDs
    "order_id", "customer_id", "user_pseudo_id", "product_id", "sku_id", "sku",
    "supplier_id", "dc_id", "store_id", "shipment_id", "invoice_id",
    # Execute Order KPIs (E1-E11)
    "went_on_backorder", "backorder_flag", "is_backorder",
    "lead_time_days", "lead_time", "delivery_lead_time", "transit_time",
    "sales_quantity", "order_quantity", "quantity", "units_sold", "demand",
    "purchase_cost", "cost_per_unit", "unit_cost", "total_cost",
    "margin_leakage", "leakage_amount", "discount_leakage",
    "stock_out_flag", "stockout", "is_stockout", "stockout_flag",
    "is_po_compliant", "is_compliant", "po_compliance",
    "is_high_defect_risk", "defect_risk", "defect_flag", "is_defective",
    "is_preferred_supplier", "preferred_supplier",
    "sales_forecast_error", "forecast_error",
    "revenue", "total_revenue", "gross_margin", "net_margin", "profit",
    # Order Fulfillment KPIs (F1-F12)
    "s1_order_acceptance_outcome", "s2_order_validation_outcome",
    "otif_flag", "is_otif", "on_time_delivery", "in_full_delivery",
    "fulfillment_cost", "shipping_cost", "return_rate",
    # Service Order KPIs (S1-S5)
    "sla_breach_flag", "csat_score", "nps_score", "resolution_time_hours",
    "refund_amount", "first_contact_resolution",
    # Get Order KPIs (G1-G10)
    "conversion_flag", "is_converted", "conversions", "session_duration",
    "engagement_time_msec", "purchase_revenue", "bounce_flag",
    "is_buyer", "totalrevenue", "purchaserevenue", "itemrevenue",
    "grosspurchaserevenue", "grossitemrevenue", "is_full_price_buyer",
    "is_repeat_buyer", "is_high_ltv", "itemspurchased_future",
    "is_churned", "promotion_sensitivity", "days_until_next_purchase",
    "is_low_activity", "total_price_usd", "gross_sales", "net_sales",
}

# Segment columns for top-K profiling in EDA
SEGMENT_CANDIDATE_COLUMNS: List[str] = [
    "supplier_id", "dc_id", "store_id", "category", "subcategory", "brand",
    "city", "region", "country", "location", "channel", "sessionprimarychannelgroup",
    "sessionsource", "carrier", "order_status", "payment_method",
]

# Boolean string mappings for standardization
BOOLEAN_TRUE_VALUES: Set[str] = {"true", "yes", "y", "1", "passed", "pass", "compliant", "on_time", "active"}
BOOLEAN_FALSE_VALUES: Set[str] = {"false", "no", "n", "0", "failed", "fail", "non_compliant", "delayed", "inactive"}
