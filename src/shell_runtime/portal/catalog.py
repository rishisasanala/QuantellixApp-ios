"""
Service Order catalog — 5 solutions, $1000 / 1 credit each.

Same marketplace flow as Obtain Order. Targets come from the ecommerce
order-lifecycle dataset (delivery, fraud, tickets, returns, payment failures).
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from portal.pricing import SOLUTION_PRICE_USD as _PACK_PRICE

SOLUTION_PRICE_USD = float(_PACK_PRICE)

UNIFIED_SOLUTIONS: dict[str, dict[str, Any]] = {
    # -------------------------------------------------------------
    # Module 0: Get Order (10 Solutions - G1 to G10)
    # -------------------------------------------------------------
    "conversion": {
        "slug": "conversion",
        "business_id": 101,
        "badge": "G1",
        "display_name": "Conversion",
        "category": "get_order",
        "category_label": "Get Order",
        "dashboards": 4,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "gap22",
        "mode": "dxi_classification",
        "description": (
            "See who is ready to buy — and who still needs a little support.\n"
            "Start here to help more customers say yes with confidence."
        ),
        "recommended_first": True,
        "illustration": "portal/solutions/conversion.png",
        "dashboard_labels": [
            "Executive / Current DXI",
            "Target DXI",
            "Customer Intelligence",
            "Friction vs Traction",
        ],
    },
    "revenue": {
        "slug": "revenue",
        "business_id": 102,
        "badge": "G2",
        "display_name": "Revenue",
        "category": "get_order",
        "category_label": "Get Order",
        "dashboards": 4,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "gap22",
        "mode": "dxi_regression",
        "description": (
            "See what is really driving your revenue — and what is holding it back.\n"
            "Focus on the levers that move money, not just more charts."
        ),
        "illustration": "portal/solutions/revenue.png",
        "dashboard_labels": [
            "Executive / Current DXI",
            "Target DXI",
            "Customer Intelligence",
            "Friction vs Traction",
        ],
    },
    "margin_shield": {
        "slug": "margin_shield",
        "business_id": 103,
        "badge": "G3",
        "display_name": "Skip discounts for loyal buyers",
        "category": "get_order",
        "category_label": "Get Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 1,
        "description": (
            "Find customers who already pay full price so you stop giving away margin.\n"
            "Protect profits while still helping people who truly need a discount."
        ),
        "illustration": "portal/solutions/margin_shield.png",
    },
    "product_evaluation": {
        "slug": "product_evaluation",
        "business_id": 104,
        "badge": "G4",
        "display_name": "Who will buy again",
        "category": "get_order",
        "category_label": "Get Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 2,
        "description": (
            "Rank products by lasting value — not just the first sale.\n"
            "Invest in what people stay for, not only what they click once."
        ),
        "illustration": "portal/solutions/product_evaluation.png",
    },
    "ltv_gateway": {
        "slug": "ltv_gateway",
        "business_id": 105,
        "badge": "G5",
        "display_name": "Best first product to push",
        "category": "get_order",
        "category_label": "Get Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 3,
        "description": (
            "Find the first products that turn new shoppers into long-term customers.\n"
            "Put those gateway items forward from day one."
        ),
        "illustration": "portal/solutions/ltv_gateway.png",
    },
    "supply_chain": {
        "slug": "supply_chain",
        "business_id": 106,
        "badge": "G6",
        "display_name": "Rank what will sell",
        "category": "get_order",
        "category_label": "Get Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 6,
        "description": (
            "Rank what to push with real demand and stock in mind.\n"
            "Sell what you can deliver — fewer broken promises."
        ),
        "illustration": "portal/solutions/supply_chain.png",
    },
    "churn": {
        "slug": "churn",
        "business_id": 107,
        "badge": "G7",
        "display_name": "Win back gone quiet",
        "category": "get_order",
        "category_label": "Get Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 7,
        "description": (
            "See who is drifting away early enough to reach out with care.\n"
            "Save relationships before they quietly disappear."
        ),
        "illustration": "portal/solutions/churn.png",
    },
    "promo_sensitivity": {
        "slug": "promo_sensitivity",
        "business_id": 108,
        "badge": "G8",
        "display_name": "Promo only when it works",
        "category": "get_order",
        "category_label": "Get Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 8,
        "description": (
            "Spend promo budget only where it truly changes behavior.\n"
            "Skip discounts for people who would buy anyway."
        ),
        "illustration": "portal/solutions/promo_sensitivity.png",
    },
    "repurchase": {
        "slug": "repurchase",
        "business_id": 109,
        "badge": "G9",
        "display_name": "Right day to remind",
        "category": "get_order",
        "category_label": "Get Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 4,
        "description": (
            "Learn each product’s natural repurchase rhythm — not a fixed 30-day email.\n"
            "Remind people when they are ready, so it feels helpful."
        ),
        "illustration": "portal/solutions/repurchase.png",
    },
    "keep_active": {
        "slug": "keep_active",
        "business_id": 110,
        "badge": "G10",
        "display_name": "Monitoring visitors activity",
        "category": "get_order",
        "category_label": "Get Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 5,
        "description": (
            "Spot quiet visitors early — before interest fades away.\n"
            "Gently bring people back who already cared enough to visit."
        ),
        "illustration": "portal/solutions/keep_active.png",
    },
    # -------------------------------------------------------------
    # Module 1: Order Execution (10 Solutions - E1 to E10)
    # -------------------------------------------------------------
    "e1": {
        "slug": "e1",
        "business_id": 1,
        "badge": "E1",
        "display_name": "Improve Sales Forecast",
        "category": "order_execution",
        "category_label": "Execute Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "oe",
        "mode": "sxi_ml",
        "illustration": "portal/illustrations/s1_delivery.png",
        "description": "Improve SKU demand forecast accuracy using historical trends, seasonality, and promotional signals.",
    },
    "e2": {
        "slug": "e2",
        "business_id": 2,
        "badge": "E2",
        "display_name": "Minimize Forecast Variance",
        "category": "order_execution",
        "category_label": "Execute Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "oe",
        "mode": "sxi_ml",
        "illustration": "portal/illustrations/s2_fraud.png",
        "description": "Minimize variance between predicted and actual demand to prevent inventory buffers and emergency air freight.",
    },
    "e3": {
        "slug": "e3",
        "business_id": 3,
        "badge": "E3",
        "display_name": "Reduce Stockouts",
        "category": "order_execution",
        "category_label": "Execute Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "oe",
        "mode": "sxi_ml",
        "illustration": "portal/illustrations/s3_csat.png",
        "description": "Identify stockout occurrence patterns to protect revenue across key fulfillment nodes and high-velocity SKUs.",
    },
    "e4": {
        "slug": "e4",
        "business_id": 4,
        "badge": "E4",
        "display_name": "Reduce Lead Time",
        "category": "order_execution",
        "category_label": "Execute Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "oe",
        "mode": "sxi_ml",
        "illustration": "portal/illustrations/s4_returns.png",
        "description": "Compress supplier transit lead times by optimizing routing and prioritizing high-speed fulfillment corridors.",
    },
    "e5": {
        "slug": "e5",
        "business_id": 5,
        "badge": "E5",
        "display_name": "Reduce Margin Leakage",
        "category": "order_execution",
        "category_label": "Execute Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "oe",
        "mode": "sxi_ml",
        "illustration": "portal/illustrations/s5_profit.png",
        "description": "Identify excessive discounting and operational price erosions across customer segments.",
    },
    "e6": {
        "slug": "e6",
        "business_id": 6,
        "badge": "E6",
        "display_name": "Reduce Defect Risk",
        "category": "order_execution",
        "category_label": "Execute Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "oe",
        "mode": "sxi_ml",
        "illustration": "portal/illustrations/s1_delivery.png",
        "description": "Mitigate supplier defect rates and improve inbound quality compliance prior to warehouse receiving.",
    },
    "e7": {
        "slug": "e7",
        "business_id": 7,
        "badge": "E7",
        "display_name": "Reduce Purchase Cost",
        "category": "order_execution",
        "category_label": "Execute Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "oe",
        "mode": "sxi_ml",
        "illustration": "portal/illustrations/s2_fraud.png",
        "description": "Optimize unit purchase cost through volume tiered vendor contracts and procurement batching.",
    },
    "e8": {
        "slug": "e8",
        "business_id": 8,
        "badge": "E8",
        "display_name": "Inventory Reorder Trigger",
        "category": "order_execution",
        "category_label": "Execute Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "oe",
        "mode": "sxi_ml",
        "illustration": "portal/illustrations/s3_csat.png",
        "description": "Calculate dynamic reorder points (ROP) and safety stock levels to prevent stock replenishment gaps.",
    },
    "e9": {
        "slug": "e9",
        "business_id": 9,
        "badge": "E9",
        "display_name": "Single-Source Risk Mitigation",
        "category": "order_execution",
        "category_label": "Execute Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "oe",
        "mode": "sxi_ml",
        "illustration": "portal/illustrations/s4_returns.png",
        "description": "Mitigate vendor supply risk through dual-sourcing allocation and backup supplier reservation.",
    },
    "e10": {
        "slug": "e10",
        "business_id": 10,
        "badge": "E10",
        "display_name": "PO Compliance Assurance",
        "category": "order_execution",
        "category_label": "Execute Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "oe",
        "mode": "sxi_ml",
        "illustration": "portal/illustrations/s5_profit.png",
        "description": "Eliminate unauthorized purchase order discrepancies with automated 3-way matching governance.",
    },
    "e11": {
        "slug": "e11",
        "business_id": 28,
        "badge": "E11",
        "display_name": "Reduce Back Order Risk",
        "category": "order_execution",
        "category_label": "Execute Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "oe",
        "mode": "sxi_ml",
        "illustration": "portal/illustrations/s4_returns.png",
        "description": "Predict SKU-level backorder probability early using inventory, in-transit stock, demand forecasts, and supplier performance.",
    },

    # -------------------------------------------------------------
    # Module 2: Order Fulfillment (12 Solutions - F1 to F12)
    # -------------------------------------------------------------
    "customer-order": {
        "slug": "customer-order",
        "business_id": 11,
        "badge": "F1",
        "display_name": "Customer Order Acceptance",
        "category": "order_fulfillment",
        "category_label": "Order Fulfillment",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "fulfillment",
        "mode": "sxi_passthrough",
        "illustration": "portal/quantellix/stages/s1_customer_order.png",
        "description": "Reduce order failure rate and optimize acceptance through customer history, order value, and payment risk.",
    },
    "order-validation": {
        "slug": "order-validation",
        "business_id": 12,
        "badge": "F2",
        "display_name": "Order Validation",
        "category": "order_fulfillment",
        "category_label": "Order Fulfillment",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "fulfillment",
        "mode": "sxi_passthrough",
        "illustration": "portal/quantellix/stages/s2_order_validation.png",
        "description": "Reduce invalid or incomplete orders using address validation, customer verification, and order completeness.",
    },
    "payment-verification": {
        "slug": "payment-verification",
        "business_id": 13,
        "badge": "F3",
        "display_name": "Payment Verification",
        "category": "order_fulfillment",
        "category_label": "Order Fulfillment",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "fulfillment",
        "mode": "sxi_passthrough",
        "illustration": "portal/quantellix/stages/s3_payment_verification.png",
        "description": "Reduce payment declines and authorization latency through gateway retry optimization.",
    },
    "inventory-allocation": {
        "slug": "inventory-allocation",
        "business_id": 14,
        "badge": "F4",
        "display_name": "Inventory Allocation",
        "category": "order_fulfillment",
        "category_label": "Order Fulfillment",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "fulfillment",
        "mode": "sxi_passthrough",
        "illustration": "portal/quantellix/stages/s4_inventory_allocation.png",
        "description": "Improve inventory allocation outcomes matching available stock to proximity nodes.",
    },
    "inventory-reservation": {
        "slug": "inventory-reservation",
        "business_id": 15,
        "badge": "F5",
        "display_name": "Inventory Reservation",
        "category": "order_fulfillment",
        "category_label": "Order Fulfillment",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "fulfillment",
        "mode": "sxi_passthrough",
        "illustration": "portal/quantellix/stages/s5_inventory_reservation.png",
        "description": "Reduce reservation failures and stock hold timeouts through buffer ratio optimization.",
    },
    "picking": {
        "slug": "picking",
        "business_id": 16,
        "badge": "F6",
        "display_name": "Reduce Picking Delay",
        "category": "order_fulfillment",
        "category_label": "Order Fulfillment",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "fulfillment",
        "mode": "sxi_passthrough",
        "illustration": "portal/quantellix/stages/s6_warehouse_fulfillment.png",
        "description": "Reduce picking delays and warehouse congestion using workload-staffing ratios and wave sequencing.",
    },
    "packing": {
        "slug": "packing",
        "business_id": 17,
        "badge": "F7",
        "display_name": "Reduce Packing Delay",
        "category": "order_fulfillment",
        "category_label": "Order Fulfillment",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "fulfillment",
        "mode": "sxi_passthrough",
        "illustration": "portal/quantellix/stages/s6_warehouse_fulfillment.png",
        "description": "Reduce packing station queues and packaging bottlenecks through weight-volume classification.",
    },
    "quality-check": {
        "slug": "quality-check",
        "business_id": 18,
        "badge": "F8",
        "display_name": "Reduce Quality Failure Rate",
        "category": "order_fulfillment",
        "category_label": "Order Fulfillment",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "fulfillment",
        "mode": "sxi_passthrough",
        "illustration": "portal/quantellix/stages/s6_warehouse_fulfillment.png",
        "description": "Reduce quality inspection failures and defect escapes with automated pre-shipment barcode audits.",
    },
    "dispatch": {
        "slug": "dispatch",
        "business_id": 19,
        "badge": "F9",
        "display_name": "Reduce Dispatch Delay",
        "category": "order_fulfillment",
        "category_label": "Order Fulfillment",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "fulfillment",
        "mode": "sxi_passthrough",
        "illustration": "portal/quantellix/stages/s7_dispatch.png",
        "description": "Reduce dispatch delays and missed carrier cutoffs through dock bay scheduling.",
    },
    "transportation": {
        "slug": "transportation",
        "business_id": 20,
        "badge": "F10",
        "display_name": "Reduce Transit Delay",
        "category": "order_fulfillment",
        "category_label": "Order Fulfillment",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "fulfillment",
        "mode": "sxi_passthrough",
        "illustration": "portal/quantellix/stages/s8_transportation.png",
        "description": "Reduce transit delays and lane exceptions using carrier history and proactive weather rerouting.",
    },
    "logistics-tracking": {
        "slug": "logistics-tracking",
        "business_id": 21,
        "badge": "F11",
        "display_name": "Improve ETA Accuracy",
        "category": "order_fulfillment",
        "category_label": "Order Fulfillment",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "fulfillment",
        "mode": "sxi_passthrough",
        "illustration": "portal/quantellix/stages/s9_logistics_tracking.png",
        "description": "Improve delivery-time estimate accuracy through scan checkpoint completeness and GPS tracking.",
    },
    "last-mile-delivery": {
        "slug": "last-mile-delivery",
        "business_id": 22,
        "badge": "F12",
        "display_name": "Reduce Delivery Failure Rate",
        "category": "order_fulfillment",
        "category_label": "Order Fulfillment",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "fulfillment",
        "mode": "sxi_passthrough",
        "illustration": "portal/quantellix/stages/s10_last_mile_delivery.png",
        "description": "Reduce delivery failures with recipient availability confirmations and address geocoding.",
    },

    # -------------------------------------------------------------
    # Module 3: Service Order (5 Solutions - S1 to S5)
    # -------------------------------------------------------------
    "delivery_performance": {
        "slug": "delivery_performance",
        "business_id": 23,
        "badge": "S1",
        "display_name": "Increase On-Time Orders",
        "category": "order_service",
        "category_label": "Service Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 1,
        "illustration": "portal/illustrations/s1_delivery.png",
        "description": (
            "Maximize on-time delivery rate by flagging delayed shipments early using "
            "carrier method, warehouse nodes, order priority, and timing."
        ),
    },
    "fraud_risk": {
        "slug": "fraud_risk",
        "business_id": 24,
        "badge": "S2",
        "display_name": "Reduce Fraudulent Orders",
        "category": "order_service",
        "category_label": "Service Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 2,
        "illustration": "portal/illustrations/s2_fraud.png",
        "description": (
            "Minimize fraudulent transaction exposure through pre-fulfillment behavioral "
            "telemetry, payment verification, and velocity rules."
        ),
    },
    "support_ticket": {
        "slug": "support_ticket",
        "business_id": 25,
        "badge": "S3",
        "display_name": "Reduce Support Tickets",
        "category": "order_service",
        "category_label": "Service Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 3,
        "illustration": "portal/illustrations/s3_csat.png",
        "description": (
            "Reduce customer support inquiries by identifying high-friction delivery orders "
            "and addressing fulfillment issues before tickets are opened."
        ),
    },
    "return_risk": {
        "slug": "return_risk",
        "business_id": 26,
        "badge": "S4",
        "display_name": "Reduce Product Returns",
        "category": "order_service",
        "category_label": "Service Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 4,
        "illustration": "portal/illustrations/s4_returns.png",
        "description": (
            "Lower customer return rate by flagging high-return merchandise, customer friction "
            "points, and reverse logistics drivers."
        ),
    },
    "payment_failure": {
        "slug": "payment_failure",
        "business_id": 27,
        "badge": "S5",
        "display_name": "Reduce Payment Failures",
        "category": "order_service",
        "category_label": "Service Order",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "v13",
        "mode": "solution_contract",
        "internal_solution_id": 5,
        "illustration": "portal/illustrations/s5_profit.png",
        "description": (
            "Reduce payment gateway failure rate by analyzing payment methods, order value, "
            "and auto-retry rules before authorization attempts."
        ),
    },
    "other_use_cases": {
        "slug": "other_use_cases",
        "business_id": 28,
        "badge": "C1",
        "display_name": "Other Use Cases",
        "category": "other_use_cases",
        "category_label": "Other Use Cases",
        "dashboards": 1,
        "credits": 1,
        "price_usd": SOLUTION_PRICE_USD,
        "pack": "custom",
        "mode": "custom_dynamic",
        "description": (
            "Upload any CSV or Excel dataset, select a target column and Increment/Decrement goal, "
            "and run the full classification or regression SXI pipeline."
        ),
    },
}


def list_solutions() -> list[dict[str, Any]]:
    out = []
    for k in UNIFIED_SOLUTIONS:
        p = deepcopy(UNIFIED_SOLUTIONS[k])
        p["sample_dashboards"] = get_sample_dashboards(k)
        out.append(p)
    return out


def get_solution(slug: str) -> dict[str, Any] | None:
    raw = str(slug or "").strip().lower()
    p = UNIFIED_SOLUTIONS.get(raw)
    if not p and raw == "order_profit":
        p = UNIFIED_SOLUTIONS.get("payment_failure")
    if not p:
        for k, v in UNIFIED_SOLUTIONS.items():
            if v.get("slug") == raw or v.get("badge", "").lower() == raw:
                p = v
                break
    if not p:
        return None
    out = deepcopy(p)
    out["sample_dashboards"] = get_sample_dashboards(out["slug"])
    return out


def solutions_by_category() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for p in list_solutions():
        key = p["category"]
        out.setdefault(key, [])
        out[key].append(p)
    return out


def validate_slugs(slugs: list[str]) -> tuple[list[str], list[str]]:
    valid, invalid = [], []
    for s in slugs:
        s_raw = str(s).strip()
        sol = get_solution(s_raw)
        if sol:
            canonical_slug = sol["slug"]
            if canonical_slug not in valid:
                valid.append(canonical_slug)
        elif s_raw:
            invalid.append(s_raw)
    return valid, invalid


def price_for_slugs(slugs: list[str]) -> dict[str, Any]:
    valid, invalid = validate_slugs(slugs)
    n = len(valid)
    return {
        "slugs": valid,
        "invalid": invalid,
        "count": n,
        "credits_required": n,
        "total_usd": n * SOLUTION_PRICE_USD,
        "unit_price_usd": SOLUTION_PRICE_USD,
    }


def _dxi_sample_set(kind: str) -> list[dict[str, str]]:
    labels = [
        "Executive / Current DXI",
        "Target DXI",
        "Customer Intelligence",
        "Friction vs Traction",
    ]
    return [
        {
            "title": labels[i],
            "static_path": f"portal/samples/dxi/{kind}/db{i + 1}.html",
        }
        for i in range(4)
    ]


def _target_sample(target_n: int, title: str = "Executive Dashboard") -> list[dict[str, str]]:
    return [
        {
            "title": title,
            "static_path": f"portal/samples/targets/target_{target_n}/dashboard.html",
        }
    ]

def _demo_sample(pid: int, title: str) -> list[dict[str, str]]:
    return [
        {
            "title": title,
            "iframe_src": f"/portal/samples/demo/{pid}/",
        }
    ]


SAMPLE_DASHBOARDS_BY_SLUG: dict[str, list[dict[str, str]]] = {
    "revenue": _dxi_sample_set("revenue"),
    "conversion": _dxi_sample_set("conversion"),
    "margin_shield": _target_sample(1, "Executive Dashboard — Full-price buyers"),
    "product_evaluation": _target_sample(2, "Executive Dashboard — Beyond first purchase"),
    "ltv_gateway": _target_sample(3, "Executive Dashboard — LTV gateway SKUs"),
    "supply_chain": _target_sample(4, "Executive Dashboard — Demand ranking"),
    "churn": _target_sample(5, "Executive Dashboard — Churn"),
    "promo_sensitivity": _target_sample(6, "Executive Dashboard — Promo sensitivity"),
    "repurchase": _target_sample(7, "Executive Dashboard — Repurchase timing"),
    "keep_active": _target_sample(8, "Executive Dashboard — Keep users active"),
    "delivery_performance": _demo_sample(1, "Executive Dashboard — Increase On-Time Orders"),
    "fraud_risk": _demo_sample(2, "Executive Dashboard — Reduce Fraudulent Orders"),
    "support_ticket": _demo_sample(3, "Executive Dashboard — Reduce Support Tickets"),
    "return_risk": _demo_sample(4, "Executive Dashboard — Reduce Product Returns"),
    "payment_failure": _demo_sample(5, "Executive Dashboard — Reduce Payment Failures"),
    "order_profit": _demo_sample(5, "Executive Dashboard — Reduce Payment Failures"),
}


def get_sample_dashboards(slug: str) -> list[dict[str, str]]:
    return [deepcopy(x) for x in SAMPLE_DASHBOARDS_BY_SLUG.get(str(slug or "").strip(), [])]
