"""Access the Sell-2-Ship Final hosted credit ledger."""

import json
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener

from license_login import _NoRedirect, _portal_origin


def _portal_request(path, identity, **payload):
    email, key = identity
    request = Request(
        f"{_portal_origin()}{path}",
        data=json.dumps({"user_email": email, "license_key": key, **payload}).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with build_opener(_NoRedirect).open(request, timeout=35) as response:
            result = json.loads(response.read(262145))
    except HTTPError as error:
        with error:
            if error.code == 403:
                raise ValueError("Your license could not be verified. Sign out and sign in again.") from None
            if error.code == 409:
                raise ValueError("No credits were available when the run finished.") from None
        raise ValueError("The credit service is temporarily unavailable.") from None
    except (OSError, ValueError):
        raise ValueError("Could not confirm credits with Sell-2-Ship. Try again shortly.") from None
    if not isinstance(result, dict) or result.get("ok") is not True:
        raise ValueError("Sell-2-Ship could not confirm the credit balance.")
    return result


def _credits_request(path, identity, **payload):
    result = _portal_request(f"/portal/api/credits/{path}", identity, **payload)
    available = result.get("available")
    if isinstance(available, str) and available.isascii() and available.isdecimal():
        available = int(available)
    if type(available) is not int or available < 0:
        raise ValueError("Sell-2-Ship returned an unexpected credit balance.")
    return {**result, "available": available}


def fetch_credits(identity):
    return _credits_request("", identity)


def fetch_credit_ledger(identity):
    return _credits_request("", identity, include_ledger=True)


def fetch_saved_report(identity, report_ref, section):
    return _portal_request("/portal/api/credits/", identity, report_ref=report_ref, section=section)


def consume_credit(identity, run_id, solution_slug):
    return _credits_request("consume/", identity, run_id=run_id, solution_slug=solution_slug)


def begin_checkout(identity, sku):
    if sku not in {"1", "3", "5", "10"}:
        raise ValueError("Choose a valid credit pack.")
    result = _portal_request("/portal/api/checkout/pack/", identity, sku=sku, agree_terms=True)
    url = result.get("url")
    if not isinstance(url, str):
        raise ValueError("Sell-2-Ship did not return a checkout link.")
    address = urlsplit(url)
    if (address.scheme != "https" or address.hostname != "checkout.stripe.com"
            or address.username or address.password):
        raise ValueError("Sell-2-Ship did not return a secure Stripe Checkout link.")
    return url
