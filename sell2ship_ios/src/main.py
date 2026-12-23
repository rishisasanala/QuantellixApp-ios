"""Sell 2 Ship for iOS.

The iPhone version of the Sell-2-Ship (Quantellix) desktop app. Like the team's
Android app (QuantellixApp-main/src/main.py), it shows the Sell-2-Ship portal of
the Sell-2-Ship server that runs on a computer: licence login, Solutions
Workspace, Marketplace (G1-G10, E1-E11, F1-F12, S1-S5), the AI Assistant
Chatbot with its Outputs (EDA, Master Dataset, Agentic Summary, SXI
Dashboards) and My Account. Every model, text and number comes from that
server, so they are the same as in the desktop version.

What iOS needs on top of that (here and in ios_bridge.js):
  * the server address: in the iOS Simulator the Mac itself (127.0.0.1:8000),
    on an iPhone the computer's Wi-Fi address; it is kept for the next start;
  * pages fitted to the phone screen (ios_bridge.js);
  * datasets picked with the iOS file picker: the page's own attach button,
    or Upload in the bottom bar as on Android;
  * downloads (PDF, CSV, Excel) handed to the iOS share sheet;
  * links to other sites and mail opened outside the app.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import inspect
import json
import os
import platform
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from email.message import Message
from pathlib import Path

import flet as ft

try:
    import flet_webview as fwv
except Exception:  # pragma: no cover - only when flet-webview is missing
    fwv = None

NAVY = "#091428"
BLUE = "#2563EB"
SKY = "#38BDF8"

START_PATH = "/portal/"
PREF_KEY = "sell2ship_server_url"
SIMULATOR_URL = "http://127.0.0.1:8000"
SERVER_PORT = 8000
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # the portal accepts up to 50 MB
# When the app starts, the web view opens its own blank first page; a page
# asked for before that would be replaced by it. Seconds to wait for it:
FIRST_PAGE_WAIT = 5.0
# A page that has not started to load after this many seconds (the web view
# still shows its blank first page) is asked for again, twice at most.
LOAD_CHECK_AFTER = 4.0
BRIDGE_TAG = "__S2S_IOS__:"
BRIDGE_JS = Path(__file__).with_name("ios_bridge.js").read_text(encoding="utf-8")

# Same bottom bar as the Android app.
QUICK_ROUTES = (
    ("Workspace", ft.Icons.DASHBOARD_ROUNDED, "/portal/workspace/"),
    ("Market", ft.Icons.STOREFRONT_ROUNDED, "/portal/marketplace/?filter=all"),
    ("Chatbot", ft.Icons.SMART_TOY_ROUNDED, "/portal/chatbot"),
    ("Account", ft.Icons.PERSON_ROUNDED, "/portal/account/"),
)

MIME_EXTENSIONS = {
    "application/pdf": ".pdf",
    "text/csv": ".csv",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.ms-excel": ".xls",
    "application/zip": ".zip",
}


# ---------------------------------------------------------------- helpers ----


def is_simulator() -> bool:
    """True in the iOS Simulator, where the Mac's server is at 127.0.0.1."""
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


def normalize_url(raw: str | None) -> str:
    """The server's base address: scheme, host and port, nothing more.

    "192.168.1.20" becomes "http://192.168.1.20:8000" (the server's port);
    a pasted page address such as "http://192.168.1.20:8000/portal/" keeps
    only "http://192.168.1.20:8000".
    """
    raw = (raw or "").strip()
    if not raw:
        return ""
    typed_scheme = "://" in raw
    if not typed_scheme:
        raw = "http://" + raw
    parts = urllib.parse.urlsplit(raw)
    host = parts.hostname or ""
    if not host:
        return ""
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
    return SIMULATOR_URL if is_simulator() else ""


def build_url(base: str, path: str | None = None) -> str:
    """A portal page, marked as opened in the app (as the Android app does)."""
    target = path or START_PATH
    if target.startswith(("http://", "https://")):
        full = target
    else:
        full = base.rstrip("/") + "/" + target.lstrip("/")
    if "app_shell=1" in full:
        return full
    return full + ("&" if "?" in full else "?") + "app_shell=1"


def server_reachable(base: str, timeout: float = 3.0) -> bool:
    if not base:
        return False
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/favicon.ico", timeout=timeout) as resp:
            return resp.status < 500
    except urllib.error.HTTPError as exc:
        return exc.code < 500
    except Exception:
        return False


def parse_bridge_message(text: str | None) -> dict | None:
    """A message from ios_bridge.js, or None for any other console line."""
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
    """The file name the server gave (Content-Disposition), else one from the link."""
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
    """The server answered with a page (the licence login) instead of a file."""


def fetch_file(url: str, timeout: float = 600.0) -> tuple[bytes, str, str]:
    """Download a portal file. Its link carries the session id, so no login is needed."""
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
    """Puts together a file that ios_bridge.js sends in base64 pieces."""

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


# -------------------------------------------------------------------- app ----


def main(page: ft.Page):
    page.title = "Sell 2 Ship"
    page.padding = 0
    page.spacing = 0
    page.bgcolor = NAVY
    page.theme_mode = ft.ThemeMode.LIGHT

    if fwv is None or page.web or page.platform not in (ft.PagePlatform.IOS, ft.PagePlatform.ANDROID, ft.PagePlatform.MACOS):
        page.add(
            ft.SafeArea(
                expand=True,
                content=ft.Container(
                    expand=True,
                    padding=24,
                    content=ft.Column(
                        [
                            ft.Icon(ft.Icons.PHONE_IPHONE_ROUNDED, color=SKY, size=52),
                            ft.Text("Sell 2 Ship for iOS", size=22, weight=ft.FontWeight.BOLD, color="#FFFFFF"),
                            ft.Text(
                                "This app runs on an iPhone or in the iOS Simulator. "
                                "On a computer, open the Sell-2-Ship portal in a browser.",
                                size=14,
                                color="#CBD5E1",
                            ),
                        ],
                        spacing=14,
                        alignment=ft.MainAxisAlignment.CENTER,
                    ),
                ),
            )
        )
        return

    state = {
        "base": default_base_url(),
        "url": "",
        "loaded": False,
        "picking": False,
        "checking": False,
        "progress_step": 0,
        "wanted": "",  # the page the app last asked for
        "web_url": "",  # the page the web view last reported
    }
    page_ready = asyncio.Event()
    web_ready = asyncio.Event()  # the web view has opened its first page
    assembler = FileAssembler()

    picker = ft.FilePicker()
    share = ft.Share()
    launcher = ft.UrlLauncher()
    try:
        prefs = ft.SharedPreferences()
    except Exception:
        prefs = None

    progress = ft.ProgressBar(color=SKY, bgcolor=NAVY, height=3, visible=False)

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
        if not state["url"].startswith(("http://", "https://")):
            return  # the web view's blank first page
        try:
            await web.run_javascript(BRIDGE_JS)
        except Exception:
            pass

    # ---- downloads --------------------------------------------------------
    async def share_file(name: str, mime: str, data: bytes) -> None:
        _log(f"FILE {name} {len(data)} bytes {mime}")
        try:
            await share.share_files([ft.ShareFile.from_bytes(data, mime_type=mime, name=name)])
            _log(f"SHARED {name}")
            return
        except Exception as exc:  # the share sheet is unavailable: save instead
            _log(f"SHARE failed {exc!r}")
        try:
            await picker.save_file(file_name=name, src_bytes=data)
            _log(f"SAVED {name}")
        except Exception as exc:
            notify(f"Could not save {name}: {exc}")

    async def download(url: str, hint: str = "") -> None:
        label = file_name_for(url, None, None, hint)
        notify(f"Preparing {label}…", seconds=3)
        _log(f"DOWNLOAD {url}")
        try:
            data, name, mime = await asyncio.to_thread(fetch_file, url)
        except NeedsLogin:
            # Let the page fetch it with its login; it sends the file in pieces.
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

    # ---- datasets (Upload in the bottom bar, as on Android) ----------------
    async def pick_and_inject_dataset(_=None) -> None:
        """Pick a CSV or Excel file and attach it in the Chatbot.

        The Chatbot's own attach button also opens the iOS file picker; this is
        the same Upload button as in the Android app.
        """
        if state["picking"]:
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
            raw = item.bytes
            if raw is None and item.path:
                raw = await asyncio.to_thread(Path(item.path).read_bytes)
            if not raw:
                return
            if len(raw) > MAX_UPLOAD_BYTES:
                notify("Maximum allowed upload size is 50 MB.")
                return
            if "/chatbot" not in state["url"]:
                page_ready.clear()
                await navigate_to("/portal/chatbot")
                try:
                    await asyncio.wait_for(page_ready.wait(), timeout=30)
                except asyncio.TimeoutError:
                    pass
            name = Path(item.name or "dataset.csv").name
            ext = name.lower().rsplit(".", 1)[-1] if "." in name else "csv"
            mime = {
                "csv": "text/csv",
                "xls": "application/vnd.ms-excel",
            }.get(ext, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            progress.visible = True
            page.update()
            encoded = await asyncio.to_thread(lambda: base64.b64encode(raw).decode("ascii"))
            await web.run_javascript(f"window.__s2sBeginFile({json.dumps(name)}, {json.dumps(mime)});")
            step = 384 * 1024
            for at in range(0, len(encoded), step):
                await web.run_javascript(f"window.__s2sAppendChunk({json.dumps(encoded[at:at + step])});")
            await web.run_javascript("window.__s2sCommitFile();")
            _log(f"UPLOADED {name} {len(raw)} bytes")
        except Exception as exc:
            notify(f"Could not attach the file: {exc}")
        finally:
            state["picking"] = False
            progress.visible = False
            page.update()

    # ---- web view events ----------------------------------------------------
    def web_reports(url) -> None:
        state["web_url"] = str(url or "")
        web_ready.set()

    async def on_started(e) -> None:
        web_reports(e.data)
        state["url"] = str(e.data or "")
        state["progress_step"] = 0
        progress.visible = True
        page.update()

    async def on_progress(e) -> None:
        try:
            value = int(e.data)
        except (TypeError, ValueError):
            return
        # Fit the page to the phone while it loads, not only at the end.
        step = value // 30
        if step > state["progress_step"]:
            state["progress_step"] = step
            await inject()

    async def on_ended(e) -> None:
        web_reports(e.data)
        state["url"] = str(e.data or state["url"])
        if state["url"].startswith(("http://", "https://")):
            state["loaded"] = True
        progress.visible = False
        page.update()
        await inject()
        page_ready.set()

    async def on_url_change(e) -> None:
        web_reports(e.data)
        state["url"] = str(e.data or state["url"])
        await inject()

    async def on_error(e) -> None:
        # A cancelled or replaced load also reports an error: only a server
        # that cannot be reached is a problem.
        web_ready.set()
        if state["checking"]:
            return
        state["checking"] = True
        try:
            ok = await asyncio.to_thread(server_reachable, state["base"])
        finally:
            state["checking"] = False
        if not ok:
            show_connect(f"Could not reach the Sell-2-Ship server at {state['base'] or 'the address'}.")

    async def on_console(e) -> None:
        text = str(getattr(e, "message", "") or getattr(e, "data", "") or "")
        msg = parse_bridge_message(text)
        if msg is not None:
            await on_bridge(msg)
        elif "__S2S_PICK_FILE__" in text:
            await pick_and_inject_dataset()

    # Always built (Flet does not build hidden controls, and a web view that is
    # not built cannot load pages): the connection screen covers it instead.
    web = fwv.WebView(
        url="about:blank",
        expand=True,
        bgcolor="#F8FAFC",
        on_page_started=on_started,
        on_progress=on_progress,
        on_page_ended=on_ended,
        on_url_change=on_url_change,
        on_web_resource_error=on_error,
        on_console_message=on_console,
    )

    # ---- connection screen --------------------------------------------------
    url_field = ft.TextField(
        label="Sell-2-Ship server address",
        hint_text="http://192.168.1.20:8000",
        value=state["base"],
        keyboard_type=ft.KeyboardType.URL,
        autocorrect=False,
        enable_suggestions=False,
        color="#FFFFFF",
        border_color="#475569",
        focused_border_color=SKY,
        label_style=ft.TextStyle(color="#C8D3E6"),
        hint_style=ft.TextStyle(color="#64748B"),
        on_submit=lambda _: page.run_task(connect),
    )
    connect_error = ft.Text("", color="#FFB4A9", size=13, selectable=True)
    connect_busy = ft.ProgressRing(width=18, height=18, stroke_width=2, color=SKY, visible=False)

    async def load(path: str | None = None) -> None:
        target = build_url(state["base"], path)
        state["url"] = target
        state["wanted"] = target
        connect_view.visible = False
        page.update()
        # The web view opens its own blank first page when the app starts. A
        # page asked for before that would be replaced by it, so wait for it.
        if not web_ready.is_set():
            try:
                await asyncio.wait_for(web_ready.wait(), timeout=FIRST_PAGE_WAIT)
            except asyncio.TimeoutError:
                pass
        # Right after the app starts, the web view may not be ready for its
        # first page yet: give it a moment instead of reporting an error.
        for attempt in range(6):
            try:
                await web.load_request(target)
                page.run_task(check_started, target)
                return
            except Exception as exc:
                error = exc
                await asyncio.sleep(0.5)
        _log(f"LOAD failed {error!r}")
        show_connect(f"Could not open {target}: {error}")

    async def check_started(target: str) -> None:
        # Still on the web view's blank first page: ask for the page again.
        for _ in range(2):
            await asyncio.sleep(LOAD_CHECK_AFTER)
            if state["wanted"] != target or connect_view.visible:
                return  # another page was asked for, or the server is gone
            if state["web_url"].startswith(("http://", "https://")):
                return
            _log(f"LOAD again {target} (the web view shows {state['web_url'] or 'nothing'})")
            try:
                await web.load_request(target)
            except Exception:
                pass

    async def navigate_to(path: str) -> None:
        if not state["base"]:
            show_connect("")
            return
        await load(path)

    async def connect(_=None) -> None:
        base = normalize_url(url_field.value)
        if not base:
            connect_error.value = "Type the address that run_server_mac.sh shows, for example http://192.168.1.20:8000"
            page.update()
            return
        url_field.value = base
        connect_error.value = ""
        connect_busy.visible = True
        page.update()
        ok = await asyncio.to_thread(server_reachable, base, 6.0)
        connect_busy.visible = False
        if not ok:
            connect_error.value = (
                f"No Sell-2-Ship server answered at {base}. Check that the server is running, "
                "that this iPhone is on the same Wi-Fi as the computer, and that Sell 2 Ship may "
                "use the local network (Settings > Privacy & Security > Local Network)."
            )
            page.update()
            return
        state["base"] = base
        if prefs is not None:
            try:
                await _maybe_await(prefs.set(PREF_KEY, base))
            except Exception:
                pass
        _log(f"CONNECTED {base}")
        await load(os.environ.get("SELL2SHIP_START_PATH") or START_PATH)

    def use_this_mac(_=None) -> None:
        url_field.value = SIMULATOR_URL
        page.run_task(connect)

    connect_view = ft.Container(
        visible=False,
        expand=True,
        bgcolor=NAVY,
        padding=ft.Padding.symmetric(horizontal=22, vertical=18),
        content=ft.Column(
            [
                ft.Row(
                    [
                        ft.Image(src="icon.png", width=46, height=46, border_radius=10),
                        ft.Text("Sell 2 Ship", size=24, weight=ft.FontWeight.BOLD, color="#FFFFFF"),
                    ],
                    spacing=12,
                ),
                ft.Text("Connect to the Sell-2-Ship server", size=18, weight=ft.FontWeight.W_600, color="#FFFFFF"),
                ft.Text(
                    "Sell 2 Ship runs on your computer, as in the desktop version: the models, "
                    "dashboards and numbers come from there.",
                    size=14,
                    color="#CBD5E1",
                ),
                ft.Text(
                    "1. On the Mac, start the server: ./run_server_mac.sh\n"
                    "2. It shows the address for iPhones, such as http://192.168.1.20:8000\n"
                    "3. Type it here. The iPhone must be on the same Wi-Fi.",
                    size=13,
                    color="#94A3B8",
                ),
                url_field,
                connect_error,
                ft.Row(
                    [
                        ft.FilledButton(
                            "Connect",
                            icon=ft.Icons.LINK_ROUNDED,
                            on_click=connect,
                            style=ft.ButtonStyle(bgcolor=BLUE, color="#FFFFFF"),
                        ),
                        ft.OutlinedButton(
                            "This Mac (Simulator)",
                            on_click=use_this_mac,
                            style=ft.ButtonStyle(color="#FFFFFF"),
                        ),
                        connect_busy,
                    ],
                    wrap=True,
                    spacing=10,
                    run_spacing=10,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
            ],
            spacing=14,
            scroll=ft.ScrollMode.AUTO,
        ),
    )

    def show_connect(message: str) -> None:
        progress.visible = False
        connect_error.value = message
        url_field.value = state["base"] or url_field.value
        connect_view.visible = True
        page.update()

    def toggle_server(_=None) -> None:
        if connect_view.visible and state["loaded"] and state["base"]:
            connect_view.visible = False
            page.update()
        else:
            show_connect("")

    # ---- bottom bar (as on Android) -------------------------------------
    async def go_back(_=None) -> None:
        if connect_view.visible and state["loaded"]:
            toggle_server()
            return
        try:
            if await _maybe_await(web.can_go_back()):
                await _maybe_await(web.go_back())
                return
        except Exception:
            pass
        await navigate_to("/portal/workspace/")

    def route_handler(path: str):
        async def handler(_):
            await navigate_to(path)

        return handler

    def bar_item(content, on_click, tooltip: str):
        return ft.Container(
            content=content,
            expand=True,
            alignment=ft.Alignment.CENTER,
            padding=ft.Padding.symmetric(vertical=6),
            border_radius=10,
            ink=True,
            on_click=on_click,
            tooltip=tooltip,
        )

    def icon_only(icon, color: str):
        return ft.Icon(icon, size=20, color=color)

    def labelled(icon, label: str):
        return ft.Column(
            [
                ft.Icon(icon, size=19, color=SKY),
                ft.Text(label, size=10, color="#E2E8F0", weight=ft.FontWeight.W_600, no_wrap=True),
            ],
            spacing=1,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        )

    bottom_bar = ft.Container(
        bgcolor=NAVY,
        border=ft.Border(top=ft.BorderSide(1, "#1E293B")),
        padding=ft.Padding.symmetric(horizontal=4, vertical=2),
        content=ft.Row(
            [
                bar_item(icon_only(ft.Icons.ARROW_BACK_IOS_NEW_ROUNDED, "#CBD5E1"), go_back, "Back"),
                *[bar_item(labelled(icon, label), route_handler(path), label) for label, icon, path in QUICK_ROUTES],
                bar_item(icon_only(ft.Icons.UPLOAD_FILE_ROUNDED, "#34D399"), pick_and_inject_dataset, "Upload CSV/Excel dataset"),
                bar_item(icon_only(ft.Icons.TUNE_ROUNDED, "#94A3B8"), toggle_server, "Server address"),
            ],
            spacing=0,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
    )

    page.add(
        ft.SafeArea(
            expand=True,
            content=ft.Column(
                [
                    progress,
                    ft.Stack([web, connect_view], expand=True),
                    bottom_bar,
                ],
                spacing=0,
                expand=True,
            ),
        )
    )

    async def boot() -> None:
        _log(f"START simulator={is_simulator()}")
        candidates = []
        configured = normalize_url(os.environ.get("SELL2SHIP_URL"))
        if configured:
            candidates.append(configured)
        if prefs is not None:
            try:
                saved = normalize_url(await _maybe_await(prefs.get(PREF_KEY)))
            except Exception:
                saved = ""
            if saved:
                candidates.append(saved)
        if is_simulator():
            candidates.append(SIMULATOR_URL)
        seen = []
        for base in candidates:
            if base in seen:
                continue
            seen.append(base)
            if await asyncio.to_thread(server_reachable, base):
                state["base"] = base
                url_field.value = base
                _log(f"CONNECTED {base}")
                await load(os.environ.get("SELL2SHIP_START_PATH") or START_PATH)
                return
        state["base"] = seen[0] if seen else ""
        if seen:
            show_connect(f"No Sell-2-Ship server answered at {seen[0]} yet.")
        else:
            show_connect("")
        _log("CONNECT screen")

    page.run_task(boot)


if __name__ == "__main__":
    ft.run(main)
