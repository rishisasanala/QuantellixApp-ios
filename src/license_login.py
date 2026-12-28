"""License sign-in using the same verification API as the desktop app."""

import asyncio
from html.parser import HTMLParser
from http.cookiejar import CookieJar
import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPCookieProcessor, HTTPRedirectHandler, Request
from verified_https import verified_opener

import flet as ft

DEFAULT_PORTAL = "https://sell2ship-render.onrender.com"
MAX_RESPONSE = 32768
_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _portal_origin() -> str:
    configured = os.environ.get("SRIYA_LICENSE_PORTAL_URL")
    if configured is None:
        bundled_origin = Path(__file__).parent / "assets" / "license-portal-url.txt"
        configured = bundled_origin.read_text(encoding="utf-8") if bundled_origin.is_file() else DEFAULT_PORTAL
    portal = configured.strip().rstrip("/")
    origin = urlsplit(portal)
    if (origin.scheme != "https" or not origin.hostname or origin.username
            or origin.password or origin.query or origin.fragment or origin.path):
        raise ValueError("The license server URL must be configured as an HTTPS origin.")
    return portal


def verify_license(email: str, key: str) -> None:
    """Raise a user-facing error unless the server verifies the license."""
    if len(email) > 254 or not _EMAIL.fullmatch(email):
        raise ValueError("Enter a valid email address.")
    if not key or len(key) > 128:
        raise ValueError("Enter the license key supplied by SriyaAI.")

    request = Request(
        f"{_portal_origin()}/api/license/verify/",
        data=json.dumps({"user_email": email, "license_key": key}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        try:
            with verified_opener(_NoRedirect).open(request, timeout=90) as response:
                status = response.status
                raw = response.read(MAX_RESPONSE + 1)
        except HTTPError as error:
            with error:
                if error.code == 429:
                    raise ValueError("The license server is busy. Wait a moment and try again.") from None
                if error.code != 400:
                    raise ValueError("The license server is temporarily unavailable. Try again shortly.") from None
                status = error.code
                raw = error.read(MAX_RESPONSE + 1)
    except OSError:
        raise ValueError("Could not reach the license server. Check your connection and try again.") from None
    try:
        result = json.loads(raw) if len(raw) <= MAX_RESPONSE else None
        if not isinstance(result, dict):
            raise ValueError
    except (ValueError, UnicodeError):
        raise ValueError("The license server returned an unexpected response. Try again shortly.") from None

    if status == 200 and result.get("valid") is True:
        return
    messages = {
        "invalid": "Invalid license key. Check the key and try again.",
        "expired": "This license has expired. Contact SriyaAI to renew it.",
        "inactive": "This license is inactive. Contact SriyaAI for help.",
        "email_mismatch": "Use the email address associated with this license.",
    }
    reason = result.get("reason")
    raise ValueError(messages.get(reason if isinstance(reason, str) else "", "Sign-in failed. Check your email and license key."))


class _AccountForm(HTMLParser):
    def __init__(self, html: str):
        super().__init__()
        self.csrf = ""
        self.key = ""
        self.created = False
        self.existing = False
        self._in_key = False
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "input" and attributes.get("name") == "csrfmiddlewaretoken":
            self.csrf = attributes.get("value", "")
        if tag == "code" and attributes.get("id") == "issued-key":
            self._in_key = True

    def handle_endtag(self, tag):
        if tag == "code":
            self._in_key = False

    def handle_data(self, data):
        if self._in_key:
            self.key += data
        self.created |= "Lifetime license created." in data
        self.existing |= "You already have a lifetime license" in data


def create_license(email: str) -> str:
    """Submit the hosted desktop form with its normal CSRF cookie and token."""
    if len(email) > 254 or not _EMAIL.fullmatch(email):
        raise ValueError("Enter a valid email address.")
    portal = _portal_origin()
    url = f"{portal}/portal/open-account/"
    session = verified_opener(HTTPCookieProcessor(CookieJar()), _NoRedirect())

    def read_page(request):
        try:
            with session.open(request, timeout=90) as response:
                content = response.read(262145)
        except OSError:
            raise ValueError("Could not reach the account service. Try again shortly.") from None
        if len(content) > 262144:
            raise ValueError("The account service returned an unexpected response.")
        return _AccountForm(content.decode("utf-8", errors="replace"))

    form = read_page(Request(url))
    if not form.csrf:
        raise ValueError("Could not load the account form. Please try again.")
    response = read_page(Request(
        url,
        data=urlencode({"email": email, "csrfmiddlewaretoken": form.csrf}).encode(),
        headers={"Origin": portal, "Referer": url, "Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    ))
    if response.existing:
        raise ValueError("A license already exists for this email. Sign in using your existing key.")
    key = response.key.strip()
    if not response.created or not re.fullmatch(r"SRAI-[A-Z0-9-]{4,120}", key):
        raise ValueError("The account service did not return a new license. Try again or contact SriyaAI.")
    return key


def license_view(page: ft.Page, on_verified):
    email = ft.TextField(label="Email address", hint_text="you@example.com",
                         keyboard_type=ft.KeyboardType.EMAIL, prefix_icon=ft.Icons.MAIL_OUTLINE,
                         autocorrect=False, border_radius=12, max_length=254,
                         autofill_hints=ft.AutofillHint.USERNAME)
    key = ft.TextField(label="License key", hint_text="SRAI-XXXX-XXXX-XXXX",
                       prefix_icon=ft.Icons.KEY_OUTLINED, password=True, can_reveal_password=True,
                       autocorrect=False, border_radius=12, max_length=128,
                       autofill_hints=ft.AutofillHint.PASSWORD)
    credentials = ft.AutofillGroup(
        content=ft.Column([email, key], spacing=14, horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
        dispose_action=ft.AutofillGroupDisposeAction.CANCEL,
    )
    error = ft.Text(color=ft.Colors.ERROR, size=13, visible=False, selectable=True)
    loading = ft.ProgressBar(visible=False, color="#2563EB")

    async def sign_in(_):
        if submit.disabled:
            return
        submit.disabled = create.disabled = email.disabled = key.disabled = loading.visible = True
        error.visible = False
        submit.content = "Verifying License…"
        page.update()
        try:
            identity = ((email.value or "").strip().lower(), (key.value or "").strip().upper())
            await asyncio.to_thread(verify_license, *identity)
            credentials.dispose_action = ft.AutofillGroupDisposeAction.COMMIT
            page.update()
            await on_verified(identity)
            page.update()
            key.value = ""
            credentials.dispose_action = ft.AutofillGroupDisposeAction.CANCEL
        except ValueError as exc:
            error.value = str(exc)
            error.visible = True
        finally:
            submit.content = "Sign In"
            submit.disabled = create.disabled = email.disabled = key.disabled = loading.visible = False
            page.update()

    submit = ft.Button("Sign In", icon=ft.Icons.ARROW_FORWARD, height=48, on_click=sign_in,
                       style=ft.ButtonStyle(bgcolor="#2563EB", color="#FFFFFF"))
    def open_account(_):
        work_email.value = email.value
        account_error.visible = issued.visible = False
        issued_key.value = ""
        generate.disabled = False
        login_form.visible, account_form.visible = False, True
        page.update()

    create = ft.TextButton("Create Account / Get a License", on_click=open_account)
    key.on_submit = sign_in
    work_email = ft.TextField(label="Work email", hint_text="you@company.com",
                              keyboard_type=ft.KeyboardType.EMAIL, autocorrect=False, max_length=254)
    account_error = ft.Text(color=ft.Colors.ERROR, visible=False)
    account_loading = ft.ProgressBar(visible=False, color="#2563EB")
    issued_key = ft.Text(selectable=True, size=17, weight=ft.FontWeight.BOLD)

    def return_to_login(_):
        email.value = work_email.value
        key.value = issued_key.value or ""
        issued_key.value = ""
        login_form.visible, account_form.visible = True, False
        error.visible = False
        page.update()

    async def copy_key(_):
        if issued_key.value:
            await ft.Clipboard().set(issued_key.value)
            copy.content = "Copied"
            page.update()

    async def issue(_):
        if generate.disabled:
            return
        generate.disabled = back.disabled = work_email.disabled = account_loading.visible = True
        account_error.visible = issued.visible = False
        issued_key.value = ""
        copy.content = "Copy Key"
        page.update()
        try:
            issued_key.value = await asyncio.to_thread(create_license, (work_email.value or "").strip().lower())
            issued.visible = True
        except ValueError as exc:
            account_error.value = str(exc)
            account_error.visible = True
        finally:
            back.disabled = work_email.disabled = account_loading.visible = False
            generate.disabled = issued.visible
            page.update()

    generate = ft.Button("Create Lifetime License", on_click=issue, height=48,
                         style=ft.ButtonStyle(bgcolor="#2563EB", color="#FFFFFF"))
    back = ft.TextButton("Back to Sign In", on_click=return_to_login)
    copy = ft.TextButton("Copy Key", on_click=copy_key)
    issued = ft.Column([
        ft.Text("Your Lifetime Activation Key", weight=ft.FontWeight.BOLD),
        issued_key,
        ft.Text("Save this key with your work email. You’ll need both to sign in.",
                color=ft.Colors.ON_SURFACE_VARIANT),
        copy, ft.Button("Continue to Sign In", on_click=return_to_login),
    ], visible=False, spacing=8)
    account_form = ft.Column([
        ft.Text("Open Your Account", size=25, weight=ft.FontWeight.BOLD),
        ft.Text("Create a free lifetime license with your work email.",
                color=ft.Colors.ON_SURFACE_VARIANT),
        work_email, account_error, account_loading, generate, issued, back,
    ], visible=False, spacing=14, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
    login_form = ft.Column([
        ft.Text("Activate Your License", size=25, weight=ft.FontWeight.BOLD),
        ft.Text("Sign in with the email address and license key registered with SriyaAI.",
                color=ft.Colors.ON_SURFACE_VARIANT, size=14),
        credentials, error, loading, submit, ft.Divider(height=8), create,
    ], spacing=14, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
    card = ft.Container(
        width=440, padding=24, border_radius=20, bgcolor=ft.Colors.SURFACE,
        border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
        content=ft.Column([
            ft.Row([
                ft.Image(src=(Path(__file__).parent / "assets" / "icon.png").read_bytes(),
                         width=42, height=42, semantics_label="SriyaAI"),
                ft.Text("SriyaAI", size=21, weight=ft.FontWeight.BOLD),
            ], spacing=12),
            login_form, account_form,
        ], spacing=14, horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
    )
    return ft.SafeArea(
        content=ft.Container(
            content=ft.Column([card], tight=True, scroll=ft.ScrollMode.AUTO,
                              alignment=ft.MainAxisAlignment.CENTER,
                              horizontal_alignment=ft.CrossAxisAlignment.CENTER),
            alignment=ft.Alignment.CENTER, padding=18, expand=True,
        ),
        expand=True,
    )
