"""
Credit pack pricing for the portal.

1 credit = 1 solution run ($1 / credit).
99 credits = $99 recharge pack ($99 per dashboard across all 38 solutions in the marketplace).
Credits expire 30 days from purchase.
"""
from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from typing import Any

from django.utils import timezone

CURRENCY_SYMBOL = "$"
CURRENCY_CODE = "usd"
TOTAL_CATALOG_DASHBOARDS = 38
RECHARGE_BUNDLE_INR = Decimal("99.00")
RECHARGE_BUNDLE_USD = RECHARGE_BUNDLE_INR
RECHARGE_BUNDLE_CREDITS = 99
UNIT_CREDIT_PRICE_INR = Decimal("1.00")
SOLUTION_PRICE_USD = Decimal("99.00")
SOLUTION_PRICE_INR = SOLUTION_PRICE_USD
CREDIT_VALIDITY_DAYS = 30
TERMS_VERSION = "2026-03-04"
TERMS_EFFECTIVE_DATE = "4 March 2026"

# Recommended first solution (marketplace / batch UX)
RECOMMENDED_SLUG = "delivery_performance"

CREDIT_PACKS: dict[str, dict[str, Any]] = {
    "99": {
        "sku": "99",
        "qty": 99,
        "discount_pct": Decimal("0"),
        "label": "99 credits ($99)",
        "blurb": "Standard $99 recharge pack — 99 credits ($1.00/credit; $99 per dashboard across all 38 solutions).",
    },
    "198": {
        "sku": "198",
        "qty": 198,
        "discount_pct": Decimal("0"),
        "label": "198 credits ($198)",
        "blurb": "2× $99 recharge pack — 198 solution runs.",
    },
    "297": {
        "sku": "297",
        "qty": 297,
        "discount_pct": Decimal("0"),
        "label": "297 credits ($297)",
        "blurb": "3× $99 recharge pack — 297 solution runs.",
    },
    "495": {
        "sku": "495",
        "qty": 495,
        "discount_pct": Decimal("0"),
        "label": "495 credits ($495)",
        "blurb": "5× $99 recharge pack — 495 solution runs.",
    },
}


def list_packs() -> list[dict[str, Any]]:
    out = []
    for sku in ("99", "198", "297", "495"):
        out.append(pack_quote(sku))
    return out


def pack_quote(sku: str) -> dict[str, Any]:
    base = CREDIT_PACKS.get(str(sku))
    if not base:
        raise KeyError(f"Unknown pack sku: {sku}")
    qty = int(base["qty"])
    discount = Decimal(base["discount_pct"])
    list_usd = UNIT_CREDIT_PRICE_INR * qty
    paid_usd = (list_usd * (Decimal("100") - discount) / Decimal("100")).quantize(Decimal("0.01"))
    return {
        **base,
        "list_usd": list_usd,
        "paid_usd": paid_usd,
        "unit_effective_usd": (paid_usd / qty).quantize(Decimal("0.01")),
        "validity_days": CREDIT_VALIDITY_DAYS,
    }


def suggested_pack_for_credits(needed: int) -> dict[str, Any]:
    """Smallest pack whose qty covers `needed` credits."""
    n = max(1, int(needed or 1))
    for sku in ("99", "198", "297", "495"):
        q = pack_quote(sku)
        if q["qty"] >= n:
            return q
    return pack_quote("99")


def encode_composition(comp: dict[str, int]) -> str:
    """Stable form key, e.g. {'99': 1} -> '99x1'."""
    parts = []
    for sku in ("495", "297", "198", "99"):
        count = int(comp.get(sku) or 0)
        if count > 0:
            parts.append(f"{sku}x{count}")
    return "+".join(parts)


def parse_composition(raw: str) -> dict[str, int]:
    """Parse '3x1+1x1' (or legacy sku-only via callers)."""
    text = (raw or "").strip()
    if not text:
        return {}
    out: dict[str, int] = {}
    for part in text.split("+"):
        part = part.strip()
        if not part:
            continue
        if "x" in part:
            sku, _, count_s = part.partition("x")
            sku = sku.strip()
            if sku not in CREDIT_PACKS:
                continue
            try:
                count = max(0, int(count_s))
            except ValueError:
                continue
            if count:
                out[sku] = out.get(sku, 0) + count
        elif part in CREDIT_PACKS:
            out[part] = out.get(part, 0) + 1
    return out


def composition_label(comp: dict[str, int]) -> str:
    bits: list[str] = []
    for sku in ("495", "297", "198", "99"):
        count = int(comp.get(sku) or 0)
        if count <= 0:
            continue
        bits.append(f"{count}×{sku}" if count > 1 else sku)
    if not bits:
        return "credits"
    if len(bits) == 1 and "×" not in bits[0]:
        return f"{bits[0]} credits"
    return " + ".join(bits) + " credits"


def quote_composition(comp: dict[str, int]) -> dict[str, Any]:
    credits = 0
    list_usd = Decimal("0")
    paid_usd = Decimal("0")
    clean: dict[str, int] = {}
    for sku in ("495", "297", "198", "99"):
        count = int(comp.get(sku) or 0)
        if count <= 0:
            continue
        q = pack_quote(sku)
        clean[sku] = count
        credits += int(q["qty"]) * count
        list_usd += q["list_usd"] * count
        paid_usd += q["paid_usd"] * count
    if not clean:
        raise ValueError("Empty composition")
    return {
        "composition": clean,
        "composition_key": encode_composition(clean),
        "credits": credits,
        "list_usd": list_usd,
        "paid_usd": paid_usd,
        "unit_effective_usd": (paid_usd / credits).quantize(Decimal("0.01")) if credits else paid_usd,
        "label": composition_label(clean),
        "sku": next(iter(clean)) if len(clean) == 1 else "mix",
        "units": 1,
    }


def shortfall_purchase_options(needed: int) -> list[dict[str, Any]]:
    """Best USD recharge packs that cover a shortfall (minimum $99 / 99 credits)."""
    n = max(1, int(needed or 1))
    picked: list[dict[str, Any]] = []
    best_found = False
    for sku in ("99", "198", "297", "495"):
        q = pack_quote(sku)
        quoted = quote_composition({sku: 1})
        leftover = max(0, int(quoted["credits"]) - n)
        covers = int(quoted["credits"]) >= n
        is_best = covers and not best_found
        if is_best:
            best_found = True
        picked.append(
            {
                **quoted,
                "leftover": leftover,
                "exact": leftover == 0 and covers,
                "parts": 1,
                "blurb": q["blurb"],
                "discount_pct": q["discount_pct"],
                "suggested": is_best,
                "covers": covers,
                "unit_effective_usd": q["unit_effective_usd"],
            }
        )
    if not best_found and picked:
        picked[0]["suggested"] = True
    return picked


def credit_expiry_from(now=None):
    now = now or timezone.now()
    return now + timedelta(days=CREDIT_VALIDITY_DAYS)


# Short blurb shown above the acceptance checkbox
TERMS_SUMMARY = (
    f"One Credit = one Solution Run. Credits are valid for {CREDIT_VALIDITY_DAYS} days "
    "from purchase (server time), are non-transferable, and may be used across eligible "
    "Solutions. Restarting or switching Solutions does not extend validity. "
    "Unused Credits expire and are forfeited except where required by law. "
    "We recommend running Delivery Performance (S1) first."
)

# Full Credit Terms & Conditions (shown before payment + on /portal/terms/)
CREDIT_TERMS_HTML = """
<h1>sriya.ai — Credit Terms &amp; Conditions</h1>
<p class="terms-meta"><b>Version:</b> {version}<br/>
<b>Effective Date:</b> {effective}</p>

<p>These Credit Terms &amp; Conditions ("Credit Terms") govern the purchase and use of Credits
on the sriya.ai platform ("Platform").</p>

<p>By purchasing or using Credits, you acknowledge that you have read, understood, and agreed
to these Credit Terms.</p>

<h2>1. Credits</h2>
<p>A Credit entitles the account holder to perform one Solution Run on the sriya.ai Platform.</p>
<p>Each Credit may be used to run any eligible sriya.ai business solution available through the Platform.</p>
<p>Credits are not assigned to a specific Solution and may be used across the available Solutions during their applicable validity period.</p>

<h2>2. Solution Runs</h2>
<p>A Solution Run means one execution of an eligible sriya.ai business solution using one Credit.</p>
<p>One Credit is consumed for each Solution Run.</p>
<p>sriya.ai may make multiple business solutions available through the Platform. The Solutions available to a user may change from time to time.</p>

<h2>3. Credit Validity</h2>
<p>Purchased Credits are valid for {days} days from the date of purchase.</p>
<p>The validity period begins on the date the Credits are purchased and ends at the end of the applicable {days}-day period, based on sriya.ai server time.</p>
<p>Users are responsible for using their Credits before the applicable expiration date.</p>

<h2>4. Expiration of Credits</h2>
<p>Any unused Credits remaining after the applicable validity period will expire.</p>
<p>Expired Credits cannot be used to perform a Solution Run.</p>
<p>The validity period of Credits cannot be extended by restarting a Solution, switching between Solutions, performing a Restart on the Platform, or otherwise using the Platform.</p>
<p>Unused Credits after expiration are forfeited, except where otherwise required by applicable law.</p>

<h2>5. Non-Transferability</h2>
<p>Credits are assigned to the account through which they were purchased.</p>
<p>Credits are non-transferable and may not be sold, assigned, exchanged, shared, or otherwise transferred to another account or person.</p>
<p>Credits may only be used through the account to which they were issued.</p>

<h2>6. Use Across Solutions</h2>
<p>Credits are fungible across the sriya.ai solution catalogue during their validity period.</p>
<p>A Credit may therefore be used for any eligible Solution available through the Platform.</p>
<p>Using a Credit for one Solution does not affect the ability to use the remaining Credits for another eligible Solution during the applicable validity period.</p>

<h2>7. Recommended Solution</h2>
<p>sriya.ai recommends running Delivery Performance (S1) first.</p>
<p>This recommendation is provided for guidance only. Users may choose another eligible Solution available through the Platform.</p>

<h2>8. Restarts and Switching Solutions</h2>
<p>Restarting a Solution, using Restart on the Platform, or switching from one Solution to another does not reset, pause, or extend the validity period of Credits.</p>
<p>The original purchase date remains the basis for determining the expiration of the Credits.</p>

<h2>9. Credit Balance</h2>
<p>The available Credit balance may be displayed through the Platform.</p>
<p>Users are responsible for monitoring their Credit balance and using Credits before they expire.</p>
<p>sriya.ai may provide information through the Platform regarding available Credits and their applicable validity period.</p>

<h2>10. Changes to Available Solutions</h2>
<p>sriya.ai may modify, update, add, or remove Solutions available through the Platform from time to time.</p>
<p>Changes to the available Solutions do not extend or reset the validity period of previously purchased Credits.</p>

<h2>11. Applicable Law</h2>
<p>Nothing in these Credit Terms is intended to exclude or restrict any rights or protections that cannot legally be excluded or restricted under applicable law.</p>
<p>Where applicable law provides additional rights relating to Credits, those rights will continue to apply.</p>

<h2>12. Acceptance of the Credit Terms</h2>
<p>By purchasing or using Credits, you confirm that you have had an opportunity to review these Credit Terms and agree to be bound by them.</p>
<p>If you do not agree to these Credit Terms, you should not purchase or use Credits.</p>
""".format(
    version=TERMS_VERSION,
    effective=TERMS_EFFECTIVE_DATE,
    days=CREDIT_VALIDITY_DAYS,
)


def credit_terms_context() -> dict[str, Any]:
    return {
        "terms_summary": TERMS_SUMMARY,
        "terms_version": TERMS_VERSION,
        "terms_effective_date": TERMS_EFFECTIVE_DATE,
        "credit_terms_html": CREDIT_TERMS_HTML,
        "validity_days": CREDIT_VALIDITY_DAYS,
        "packs": list_packs(),
    }
