"""Sell 2 Ship for iOS — the team's Sell-2-Ship mobile app on iPhone.

This is QuantellixApp-main/src/main.py, the team's Android app ("QuantellixApp —
Sell-2-Ship Unified Mobile & Desktop Application"), with what iOS needs. As on
Android, it shows the Sell-2-Ship portal of the Sell-2-Ship server, opened in
the portal's app mode (?app_shell=1):
  - License Login & Free Lifetime Account activation (/license/, /portal/open-account/)
  - Solutions Workspace (/portal/workspace/) with Get Order, Execute Order,
    Order Fulfillment, Service Order, and Other Use Cases (C1 dynamic engine)
  - Marketplace (/portal/marketplace/) with G1–G10, E1–E11, F1–F12, S1–S5 cards,
    View Sample Dashboards, credit locking & pack checkout
  - AI Assistant Chatbot (/portal/chatbot) with its "Outputs" drawer (View EDA,
    Master Dataset, Agentic Summary, SXI Dashboards) and the CSV/XLSX file
    picker up to 50 MB
  - My Account & Credits Ledger (/portal/account/, /portal/credits/)
with the same bottom bar (Back, Workspace, Market, Chatbot, Account, Upload,
Server) and the same "Sell 2 Ship Server Connection" screen. Every ML model,
English text and number comes from that server, as on Android and on the
desktop.

What differs from Android is marked "iOS:":
  - the server: in the iOS Simulator, the Mac's own (127.0.0.1:8000);
  - ios_bridge.js runs in every page. It fits the pages to the iPhone screen
    (on a phone, the E2, G3, G6, G7 and C1 dashboards have text past the right
    edge), shows the pages' alert() and confirm() boxes (the iOS web view shows
    none) and hands downloads to the app;
  - downloads (PDF, CSV, Excel) open the iOS share sheet (Save to Files,
    AirDrop, Mail, ...);
  - iPhones have no Back key: the bar's Back button goes back.
The Windows parts of the Android file (the phone-simulator window, starting the
Django server) are not here: an iPhone cannot run the server.
"""
from __future__ import annotations

import asyncio
import base64
from base64 import b64encode
import binascii
import inspect
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from email.message import Message

import flet as ft

try:
    import flet_webview as fwv
except Exception:  # pragma: no cover
    fwv = None

NAVY = "#091428"
BLUE = "#2563EB"

START_PATH = "/portal/"
PREF_KEY = "sell2ship_server_url"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
DOWNLOAD_HINTS = (".pdf", ".xlsx", ".xls", ".csv", ".zip", ".apk", "/download", "sanity-check.xlsx")
# iOS: two more of the server's file links (solution PDF, DXI segment CSV).
IOS_DOWNLOAD_HINTS = DOWNLOAD_HINTS + ("/api/solution/pdf/", "/segment-download/")

# iOS: the servers tried on first start, as Android tries its
# ANDROID_CANDIDATE_URLS (PC on Wi-Fi, then 10.0.2.2 for the Android Emulator).
PC_WIFI_URL = "http://192.168.1.4:8000"  # Host PC/Mac on Wi-Fi LAN
SIMULATOR_URL = "http://127.0.0.1:8000"  # iOS Simulator -> this Mac
SERVER_PORT = 8000

QUICK_ROUTES = (
    ("Workspace", ft.Icons.DASHBOARD_ROUNDED, "/portal/workspace/"),
    ("Market", ft.Icons.STOREFRONT_ROUNDED, "/portal/marketplace/?filter=all"),
    ("Chatbot", ft.Icons.SMART_TOY_ROUNDED, "/portal/chatbot"),
    ("Account", ft.Icons.PERSON_ROUNDED, "/portal/account/"),
)

# iOS: the script that runs in every page (see the top of ios_bridge.js). It
# talks to the app through console messages that start with BRIDGE_TAG.
BRIDGE_TAG = "__S2S_IOS__:"
BRIDGE_JS = Path(__file__).with_name("ios_bridge.js").read_text(encoding="utf-8")
# As on Android: the Chatbot's attach button opens the app's file picker.
PICKER_READY_JS = "window.__S2S_NATIVE_PICKER_READY__ = true;"
# iOS: a page asked for before the web view has started its first one would be
# replaced by that first one. Seconds to wait for it:
FIRST_PAGE_WAIT = 5.0
# Seconds to wait for the saved server address at start.
PREFS_WAIT = 5.0

MIME_EXTENSIONS = {
    "application/pdf": ".pdf",
    "text/csv": ".csv",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.ms-excel": ".xls",
    "application/zip": ".zip",
}


def _server_reachable(base_url: str, timeout: float = 1.5) -> bool:
    if not base_url:
        return False
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/favicon.ico", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status < 500
    except urllib.error.HTTPError as exc:
        return exc.code < 500
    except Exception:
        return False


def is_simulator() -> bool:
    """iOS: True in the iOS Simulator, where the Mac's server is at 127.0.0.1."""
    if os.environ.get("SIMULATOR_UDID") or os.environ.get("SIMULATOR_DEVICE_NAME"):
        return True
    if "iphonesimulator" in str(getattr(sys.implementation, "_multiarch", "")):
        return True
    ios_ver = getattr(platform, "ios_ver", None)
    if ios_ver is not None:
        try:
            return bool(ios_ver().is_simulator)
        except Exception:
            return False
    return False


def normalize_url(raw: str | None, fallback: str = "") -> str:
    """The server's address: scheme, host and port.

    iOS: "192.168.1.20" becomes "http://192.168.1.20:8000" (the server's port,
    where Android would try port 80), and a pasted page address such as
    "http://192.168.1.20:8000/portal/" keeps only "http://192.168.1.20:8000".
    """
    raw = (raw or "").strip()
    if not raw:
        return fallback
    typed_scheme = "://" in raw
    if not typed_scheme:
        raw = "http://" + raw
    parts = urllib.parse.urlsplit(raw)
    host = parts.hostname or ""
    if not host:
        return fallback
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"  # IPv6
    try:
        port = parts.port
    except ValueError:
        port = None
    if port is None and not typed_scheme:
        port = SERVER_PORT
    netloc = host + (f":{port}" if port else "")
    return f"{parts.scheme.lower()}://{netloc}"


def default_base_url() -> str:
    configured = normalize_url(os.environ.get("SELL2SHIP_URL"))
    if configured:
        return configured
    # iOS: the Simulator runs on the Mac with the server (Android: 10.0.2.2).
    return SIMULATOR_URL if is_simulator() else PC_WIFI_URL


def server_candidates(saved: str = "") -> list[str]:
    """iOS: the addresses tried at start, in order, each once."""
    found = []
    for base in (
        normalize_url(os.environ.get("SELL2SHIP_URL")),
        normalize_url(saved),
        SIMULATOR_URL if is_simulator() else "",
        PC_WIFI_URL,
    ):
        if base and base not in found:
            found.append(base)
    return found


def _probe_best_ios_url(candidates: list[str]) -> str:
    """The first address where a Sell-2-Ship server answers, else ""."""
    for candidate in candidates:
        if _server_reachable(candidate, timeout=1.5):
            return candidate
    return ""


def page_url(base: str, path: str | None = None) -> str:
    """A portal page, opened in the portal's app mode (?app_shell=1) as on Android."""
    target_path = path or START_PATH
    if target_path.startswith(("http://", "https://")):
        full = target_path
    else:
        full = base.rstrip("/") + "/" + target_path.lstrip("/")
    if "app_shell=1" in full:
        return full
    return full + ("&" if "?" in full else "?") + "app_shell=1"


def is_download(url: str) -> bool:
    lowered = url.lower().split("?")[0]
    return any(hint in lowered for hint in IOS_DOWNLOAD_HINTS)


def parse_bridge_message(text: str | None) -> dict | None:
    """iOS: a message from ios_bridge.js, or None for any other console line."""
    text = str(text or "")
    at = text.find(BRIDGE_TAG)
    if at < 0:
        return None
    try:
        msg = json.loads(text[at + len(BRIDGE_TAG):])
    except ValueError:
        return None
    return msg if isinstance(msg, dict) and msg.get("t") else None


def file_name_for(url: str, disposition: str | None = None, mime: str | None = None, hint: str | None = None) -> str:
    """iOS: the file name the server gave (Content-Disposition), else one from the link."""
    name = ""
    if disposition:
        msg = Message()
        msg["content-disposition"] = disposition
        name = msg.get_filename() or ""
    if not name and hint:
        name = hint
    if not name:
        name = urllib.parse.unquote(urllib.parse.urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1])
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", Path(name).name).strip(" .") or "download"
    ext = MIME_EXTENSIONS.get((mime or "").split(";")[0].strip().lower())
    if ext and not name.lower().endswith(ext) and "." not in name:
        name += ext
    return name


class NeedsLogin(Exception):
    """iOS: the server answered with a page (the licence login) instead of a file."""


def fetch_file(url: str, timeout: float = 600.0) -> tuple[bytes, str, str]:
    """iOS: download a portal file. Its link carries the session id, so no login is needed."""
    req = urllib.request.Request(url, headers={"User-Agent": "Sell2Ship-iOS"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        mime = (resp.headers.get("Content-Type") or "application/octet-stream").split(";")[0].strip()
        disposition = resp.headers.get("Content-Disposition")
        data = resp.read()
        final_url = resp.geturl()
    if mime == "text/html" and not disposition:
        raise NeedsLogin(final_url)
    return data, file_name_for(url, disposition, mime), mime


class FileAssembler:
    """iOS: puts together a file that ios_bridge.js sends in base64 pieces."""

    def __init__(self) -> None:
        self.files: dict[str, dict] = {}

    def add(self, msg: dict) -> tuple[str, str, bytes] | None:
        kind = msg.get("t")
        fid = str(msg.get("id") or "")
        if kind == "file":
            self.files[fid] = {
                "name": str(msg.get("name") or ""),
                "mime": str(msg.get("mime") or ""),
                "parts": max(1, int(msg.get("parts") or 1)),
                "data": {},
            }
            return None
        if kind != "part" or fid not in self.files:
            return None
        entry = self.files[fid]
        entry["data"][int(msg.get("i") or 0)] = str(msg.get("d") or "")
        if len(entry["data"]) < entry["parts"]:
            return None
        del self.files[fid]
        b64 = "".join(entry["data"][i] for i in range(entry["parts"]))
        try:
            data = base64.b64decode(b64, validate=False)
        except (binascii.Error, ValueError):
            return None
        mime = entry["mime"] or "application/octet-stream"
        return file_name_for("", None, mime, entry["name"] or "download"), mime, data


async def _maybe_await(value):
    return await value if inspect.isawaitable(value) else value


def _log(line: str) -> None:
    """With SELL2SHIP_LOG=1 (the CI checks), note what the app did."""
    if os.environ.get("SELL2SHIP_LOG") != "1":
        return
    try:
        path = Path.home() / "Library" / "Caches" / "sell2ship-ios.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%H:%M:%S')} {line}\n")
    except Exception:
        pass


def _ci_upload_bytes() -> bytes:
    """CI only: a dataset of several pieces for the upload check (SELL2SHIP_TEST_UPLOAD=1)."""
    rows = "".join(f"USR_{i:06d},{3 + i % 7},{120 + i * 3},{i % 4},mobile,{(i * 7.31) % 400:.2f}\n" for i in range(12000))
    return ("user_id,total_sessions,engagement_time,add_to_carts,device,revenue\n" + rows).encode()


def _supports_flet_webview(page: ft.Page) -> bool:
    if fwv is None:
        return False
    if page.web:
        return True
    return page.platform in (
        ft.PagePlatform.ANDROID,
        ft.PagePlatform.IOS,
        ft.PagePlatform.MACOS,
    )


def main(page: ft.Page):
    page.title = "Sell 2 Ship"
    page.padding = 0
    page.spacing = 0
    page.bgcolor = NAVY
    page.theme_mode = ft.ThemeMode.LIGHT

    fallback_url = default_base_url()
    state = {
        "base": fallback_url,
        "path": START_PATH,
        "loaded": False,
        "picking": False,
        # iOS:
        "url": "",  # the page the web view shows
        "checking": False,
        "progress_step": 0,
        "last_download": ("", 0.0),
    }

    picker = ft.FilePicker()
    prefs = None
    try:
        prefs = ft.SharedPreferences()
    except Exception:
        prefs = None
    # iOS: the share sheet for downloads; Safari and Mail for other sites.
    share = ft.Share()
    launcher = ft.UrlLauncher()
    assembler = FileAssembler()
    first_page = asyncio.Event()  # iOS: the web view has started its first page
    page_ready = asyncio.Event()  # the page asked for has loaded

    def build_url(path: str | None = None) -> str:
        return page_url(state["base"], path or state["path"] or START_PATH)

    if not _supports_flet_webview(page):
        page.add(
            ft.SafeArea(
                expand=True,
                content=ft.Container(
                    expand=True,
                    bgcolor=NAVY,
                    padding=24,
                    content=ft.Column(
                        [
                            ft.Icon(ft.Icons.PHONE_IPHONE_ROUNDED, color="#38BDF8", size=52),
                            ft.Text("Sell 2 Ship • Quantellix Mobile", size=22, weight=ft.FontWeight.BOLD, color="#FFFFFF"),
                            ft.Text(
                                "This app runs on an iPhone or in the iOS Simulator. On a computer, "
                                "open the Sell-2-Ship portal in a browser.",
                                color="#CBD5E1",
                                size=13,
                            ),
                        ],
                        spacing=16,
                        alignment=ft.MainAxisAlignment.CENTER,
                    ),
                ),
            )
        )
        return

    progress = ft.ProgressBar(color="#38BDF8", bgcolor=NAVY, visible=not page.web, height=3)

    def show_page_alert(e) -> None:
        # iOS: the web view shows no alert() box, and ios_bridge.js draws one
        # only once it is in the page. A page's alert() before that (its first
        # seconds on a slow phone) comes here instead: the same box, natively.
        message = str(getattr(e, "message", "") or "")
        _log(f"ALERT {message}")
        box = ft.AlertDialog(
            modal=True,
            bgcolor="#FFFFFF",
            shape=ft.RoundedRectangleBorder(radius=14),
            content=ft.Text(message, size=16, color="#0F172A", text_align=ft.TextAlign.CENTER, selectable=True),
            actions=[
                ft.TextButton(
                    "OK",
                    style=ft.ButtonStyle(color="#2563EB", text_style=ft.TextStyle(size=16, weight=ft.FontWeight.W_600)),
                    on_click=lambda _: page.pop_dialog(),
                )
            ],
            actions_alignment=ft.MainAxisAlignment.CENTER,
        )
        page.show_dialog(box)

    def notify(text: str, seconds: float = 4) -> None:
        page.show_dialog(
            ft.SnackBar(
                ft.Text(text, color="#FFFFFF"),
                bgcolor="#1E293B",
                duration=ft.Duration(seconds=seconds),
                behavior=ft.SnackBarBehavior.FLOATING,
            )
        )

    async def inject() -> None:
        """iOS: run ios_bridge.js in the page (again: it then only refits the page)."""
        if web is None or page.web or not state["url"].startswith(("http://", "https://")):
            return
        try:
            await web.run_javascript(BRIDGE_JS + "\n" + PICKER_READY_JS)
        except Exception:
            pass

    # ---- iOS: downloads go to the share sheet ---------------------------------
    async def share_file(name: str, mime: str, data: bytes) -> None:
        _log(f"FILE {name} {len(data)} bytes {mime}")
        try:
            await share.share_files([ft.ShareFile.from_bytes(data, mime_type=mime, name=name)])
            _log(f"SHARED {name}")
            return
        except Exception as exc:  # no share sheet: save the file instead
            _log(f"SHARE failed {exc!r}")
        try:
            await picker.save_file(file_name=name, src_bytes=data)
            _log(f"SAVED {name}")
        except Exception as exc:
            notify(f"Could not save {name}: {exc}")

    async def download(url: str, hint: str = "", opened: bool = False) -> None:
        # opened: the web view opened this address itself (not a tapped link).
        last_url, last_time = state["last_download"]
        if url == last_url and time.monotonic() - last_time < 3:
            return  # the same tap reported twice
        state["last_download"] = (url, time.monotonic())
        label = file_name_for(url, None, None, hint)
        notify(f"Preparing {label}…", seconds=3)
        _log(f"DOWNLOAD {url}")
        try:
            data, name, mime = await asyncio.to_thread(fetch_file, url)
        except NeedsLogin:
            if opened:
                # A page whose address only looks like a file's: it stays on screen.
                _log(f"PAGE {url}")
                return
            # The page fetches it with its login and sends it in pieces.
            await web.run_javascript(f"window.__s2sIosSendBytes({json.dumps(url)}, {json.dumps(hint)});")
            return
        except Exception as exc:
            _log(f"DOWNLOAD failed {exc!r}")
            notify(f"Could not download {label}. Is the Sell-2-Ship server still running?")
            return
        await share_file(name, mime, data)

    async def on_bridge(msg: dict) -> None:
        kind = msg.get("t")
        if kind == "ready":
            _log(f"READY {msg.get('url', '')}")
        elif kind == "download":
            page.run_task(download, str(msg.get("url") or ""), str(msg.get("name") or ""))
        elif kind in ("file", "part"):
            done = assembler.add(msg)
            if done:
                name, mime, data = done
                await share_file(name, mime, data)
        elif kind == "fail":
            notify("Could not download the file.")
        elif kind == "print":
            notify("Printing is not available in the app. Use the page's Download PDF button.")
        elif kind == "open":
            url = str(msg.get("url") or "")
            if url:
                try:
                    await launcher.launch_url(url, mode=ft.LaunchMode.EXTERNAL_APPLICATION)
                except Exception as exc:
                    notify(f"Could not open {url}: {exc}")

    # ---- datasets: the Chatbot's attach button and Upload in the bar ----------
    async def inject_dataset(fname: str, raw_bytes: bytes) -> None:
        """Stream a CSV/Excel file into the Chatbot's file input, as on Android."""
        ext = fname.lower().rsplit(".", 1)[-1] if "." in fname else "csv"
        mime = (
            "text/csv"
            if ext == "csv"
            else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        progress.visible = True
        page.update()
        encoded = await asyncio.to_thread(lambda: b64encode(raw_bytes).decode("ascii"))
        await web.run_javascript(f"window.__s2sBeginFile({json.dumps(fname)}, {json.dumps(mime)});")
        chunk_size = 384 * 1024
        for idx in range(0, len(encoded), chunk_size):
            piece = encoded[idx : idx + chunk_size]
            await web.run_javascript(f"window.__s2sAppendChunk({json.dumps(piece)});")
        await web.run_javascript("window.__s2sCommitFile();")
        _log(f"UPLOADED {fname} {len(raw_bytes)} bytes")

    async def pick_and_inject_dataset(_=None):
        """Open the iOS file picker and stream the CSV/Excel file into the Chatbot."""
        if page.web or state["picking"]:
            return
        state["picking"] = True
        try:
            files = await picker.pick_files(
                file_type=ft.FilePickerFileType.CUSTOM,
                allowed_extensions=["csv", "xlsx", "xls"],
                with_data=True,
            )
            if not files:
                return
            item = files[0]
            raw_bytes = item.bytes
            if raw_bytes is None and item.path:
                raw_bytes = await asyncio.to_thread(Path(item.path).read_bytes)
            if not raw_bytes:
                return
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                await web.run_javascript("alert('Maximum allowed upload size is 50 MB.');")
                return
            # iOS: Upload in the bar opens the Chatbot first if another page is shown.
            if "/portal/chatbot" not in state["url"]:
                page_ready.clear()
                await navigate_to("/portal/chatbot")
                try:
                    await asyncio.wait_for(page_ready.wait(), timeout=30)
                except asyncio.TimeoutError:
                    pass
            await inject_dataset(Path(item.name or "dataset.csv").name, raw_bytes)
        except Exception as exc:
            _log(f"UPLOAD failed {exc!r}")
            notify(f"Could not attach the file: {exc}")
        finally:
            state["picking"] = False
            progress.visible = False
            page.update()

    # ---- web view events ---------------------------------------------------------
    async def on_started(e):
        state["url"] = str(e.data or "")
        state["progress_step"] = 0
        first_page.set()
        progress.visible = True
        page.update()

    async def on_progress(e):
        # iOS: fit the page while it loads, not only at the end.
        try:
            value = int(e.data)
        except (TypeError, ValueError):
            return
        step = value // 30
        if step > state["progress_step"]:
            state["progress_step"] = step
            await inject()

    async def on_ended(e):
        state["url"] = str(e.data or state["url"])
        if state["url"].startswith(("http://", "https://")):
            state["loaded"] = True
        progress.visible = False
        page.update()
        await inject()
        page_ready.set()
        if os.environ.get("SELL2SHIP_TEST_UPLOAD") == "1" and "/upload-test/" in state["url"]:
            page.run_task(inject_dataset, "ci_upload.csv", _ci_upload_bytes())

    async def on_error(e):
        # iOS: a cancelled or replaced load also reports an error. Only a server
        # that does not answer is shown.
        first_page.set()
        if state["checking"]:
            return
        state["checking"] = True
        try:
            ok = await asyncio.to_thread(_server_reachable, state["base"], 3.0)
        finally:
            state["checking"] = False
        if not ok:
            show_error(f"Could not reach the Sell-2-Ship server at {state['base']}.")

    async def on_nav(e):
        url = str(getattr(e, "data", "") or "")
        if not url:
            return
        state["url"] = url
        if is_download(url):
            # iOS: downloads go to the share sheet (Android: launch_url).
            page.run_task(download, url, "", True)
            return
        await inject()

    async def on_console(e):
        msg_text = str(getattr(e, "message", "") or getattr(e, "data", "") or "")
        msg = parse_bridge_message(msg_text)
        if msg is not None:
            await on_bridge(msg)
        elif "__S2S_PICK_FILE__" in msg_text:
            await pick_and_inject_dataset()

    # iOS: the web view is made once the server is known, with that page as its
    # first: a page asked for before the web view's first one would be lost.
    web = None
    web_slot = ft.Container(expand=True, bgcolor=NAVY)

    def make_web(target: str) -> None:
        nonlocal web
        web = fwv.WebView(
            url=target,
            expand=True,
            bgcolor="#F8FAFC",
            on_page_started=None if page.web else on_started,
            on_progress=None if page.web else on_progress,
            on_page_ended=None if page.web else on_ended,
            on_web_resource_error=None if page.web else on_error,
            on_url_change=None if page.web else on_nav,
            on_console_message=None if page.web else on_console,
            on_javascript_alert_dialog=None if page.web else show_page_alert,
        )
        web_slot.content = web

    url_field = ft.TextField(
        label="Sell-2-Ship Server URL",
        value=state["base"],
        keyboard_type=ft.KeyboardType.URL,
        color="#FFFFFF",
        label_style=ft.TextStyle(color="#C8D3E6"),
        # iOS: no autocorrect or suggestions in an address.
        autocorrect=False,
        enable_suggestions=False,
        on_submit=lambda _: page.run_task(connect),
    )
    error_text = ft.Text("", color="#FFB4A9", size=13, selectable=True)

    async def open_page(path: str) -> None:
        target = build_url(path)
        error_view.visible = False
        progress.visible = not page.web
        if web is None:
            make_web(target)
            state["url"] = target
            page.update()
            _log(f"OPEN {target}")
            return
        page.update()
        if page.web:
            web.url = target
            page.update()
            return
        if not first_page.is_set():
            try:
                await asyncio.wait_for(first_page.wait(), timeout=FIRST_PAGE_WAIT)
            except asyncio.TimeoutError:
                pass
        error = None
        for _attempt in range(3):
            try:
                await _maybe_await(web.load_request(target))
                state["url"] = target
                return
            except Exception as exc:
                error = exc
                await asyncio.sleep(0.5)
        _log(f"LOAD failed {error!r}")
        show_error(f"Could not open {target}: {error}")

    async def navigate_to(path: str):
        state["path"] = path
        await open_page(path)

    async def connect(_=None):
        base = normalize_url(url_field.value, fallback=fallback_url)
        url_field.value = base
        # iOS: check that the server answers, and say what to check if not.
        error_text.value = f"Connecting to {base}…"
        page.update()
        if not await asyncio.to_thread(_server_reachable, base, 6.0):
            error_text.value = (
                f"No Sell-2-Ship server answered at {base}. Check that the server is running, that this "
                "iPhone is on the same Wi-Fi as the computer, and that Sell 2 Ship may use the local "
                "network (Settings > Privacy & Security > Local Network)."
            )
            error_view.visible = True
            page.update()
            return
        error_text.value = ""
        state["base"] = base
        state["loaded"] = False
        if prefs is not None:
            try:
                await _maybe_await(prefs.set(PREF_KEY, base))
            except Exception:
                pass
        _log(f"CONNECTED {base}")
        await open_page(state["path"])

    def set_preset(preset_url: str):
        async def _handler(_):
            url_field.value = preset_url
            page.update()
            await connect()
        return _handler

    def toggle_server_dialog(_=None):
        # iOS: the web view stays under this screen (a hidden web view is not
        # built, and cannot load pages).
        if error_view.visible and web is not None and state["loaded"]:
            error_view.visible = False
        else:
            url_field.value = state["base"]
            error_view.visible = True
        page.update()

    error_view = ft.Container(
        visible=False,
        expand=True,
        bgcolor=NAVY,
        padding=24,
        content=ft.Column(
            [
                ft.Icon(ft.Icons.SETTINGS_ETHERNET_ROUNDED, color="#38BDF8", size=46),
                ft.Text("Sell 2 Ship Server Connection", size=21, weight=ft.FontWeight.BOLD, color="#FFFFFF"),
                ft.Text(
                    # iOS: the server may run on a Mac (run_server_mac.sh), and
                    # the Simulator reaches it at 127.0.0.1.
                    "Ensure your Sell-2-Ship server is running on your PC (run_quantellix_app.bat) "
                    "or Mac (run_server_mac.sh) and your iPhone is on the same Wi-Fi network, "
                    "or enter your hosted HTTPS URL.",
                    color="#CBD5E1",
                    size=13,
                ),
                error_text,
                url_field,
                ft.Row(
                    [
                        ft.FilledButton("Connect", icon=ft.Icons.LINK, on_click=connect),
                        ft.OutlinedButton("PC Wi-Fi (192.168.1.4)", on_click=set_preset(PC_WIFI_URL)),
                        # iOS: the Simulator (Android: "Emulator (10.0.2.2)").
                        ft.OutlinedButton("Simulator (127.0.0.1)", on_click=set_preset(SIMULATOR_URL)),
                    ],
                    wrap=True,
                    spacing=8,
                    run_spacing=8,
                ),
            ],
            spacing=14,
            scroll=ft.ScrollMode.AUTO,
            alignment=ft.MainAxisAlignment.CENTER,
        ),
    )

    def show_error(message: str):
        progress.visible = False
        error_text.value = message
        url_field.value = state["base"]
        error_view.visible = True
        page.update()

    async def go_back_click(_=None):
        # iOS: Back also closes the server screen.
        if error_view.visible and web is not None and state["loaded"]:
            toggle_server_dialog()
            return
        if not page.web and web is not None:
            try:
                if await _maybe_await(web.can_go_back()):
                    await _maybe_await(web.go_back())
                    return
            except Exception:
                pass
        await navigate_to("/portal/workspace/")

    def make_nav_handler(route_path: str):
        async def _handler(_):
            await navigate_to(route_path)
        return _handler

    def bar_button(content, on_click, tooltip: str, share: int = 3):
        # iOS: each button takes a fixed share of the bar (a labelled one a
        # little more), so all seven fit on the narrowest iPhones (375 pt) too.
        return ft.Container(
            content=content,
            expand=share,
            alignment=ft.Alignment.CENTER,
            padding=ft.Padding.symmetric(vertical=6),
            border_radius=10,
            ink=True,
            on_click=on_click,
            tooltip=tooltip,
        )

    bottom_controls = [
        bar_button(ft.Icon(ft.Icons.ARROW_BACK_IOS_NEW_ROUNDED, color="#CBD5E1", size=18), go_back_click, "Back"),
        *[
            bar_button(
                ft.Column(
                    [
                        ft.Icon(icon, size=18, color="#38BDF8"),
                        ft.Text(label, size=10, color="#E2E8F0", weight=ft.FontWeight.W_600, no_wrap=True),
                    ],
                    spacing=1,
                    tight=True,
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                make_nav_handler(route_path),
                label,
                share=4,
            )
            for label, icon, route_path in QUICK_ROUTES
        ],
    ]
    if not page.web:
        bottom_controls.append(
            bar_button(
                ft.Icon(ft.Icons.UPLOAD_FILE_ROUNDED, color="#34D399", size=19),
                pick_and_inject_dataset,
                "Upload CSV/Excel Dataset",
            )
        )
    bottom_controls.append(
        bar_button(ft.Icon(ft.Icons.TUNE_ROUNDED, color="#94A3B8", size=18), toggle_server_dialog, "Server URL")
    )

    bottom_bar = ft.Container(
        bgcolor=NAVY,
        border=ft.Border(top=ft.BorderSide(1, "#1E293B")),
        padding=ft.Padding.symmetric(horizontal=2, vertical=3),
        content=ft.Row(
            bottom_controls,
            alignment=ft.MainAxisAlignment.SPACE_AROUND,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=0,
        ),
    )

    page.add(
        ft.SafeArea(
            expand=True,
            content=ft.Container(
                expand=True,
                bgcolor=NAVY,
                content=ft.Column(
                    [
                        progress,
                        ft.Stack([web_slot, error_view], expand=True),
                        bottom_bar,
                    ],
                    spacing=0,
                    expand=True,
                ),
            ),
        )
    )

    async def boot():
        _log(f"START simulator={is_simulator()}")
        saved = ""
        if prefs is not None:
            try:
                saved = normalize_url(await asyncio.wait_for(_maybe_await(prefs.get(PREF_KEY)), timeout=PREFS_WAIT))
            except Exception:
                saved = ""
        candidates = server_candidates(saved)
        chosen = await asyncio.to_thread(_probe_best_ios_url, candidates)
        if chosen:
            state["base"] = chosen
            url_field.value = chosen
            _log(f"CONNECTED {chosen}")
            # SELL2SHIP_START_PATH: the CI checks open other pages first.
            await navigate_to(os.environ.get("SELL2SHIP_START_PATH") or START_PATH)
            return
        state["base"] = candidates[0]
        show_error(f"Could not reach the Sell-2-Ship server at {candidates[0]}.")
        _log("CONNECT screen")

    page.run_task(boot)


if __name__ == "__main__":
    ft.run(main)
