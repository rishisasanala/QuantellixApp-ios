"""Tests for Sell 2 Ship for iOS.

Run from the repository root:
    PYTHONPATH=sell2ship_ios/src python -m unittest discover -s sell2ship_ios/tests
"""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import http.server
import json
import os
import re
import socket
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import AsyncMock, Mock, patch

import flet as ft
import flet_webview as fwv

import main

SRC = Path(main.__file__).resolve().parent
BRIDGE = (SRC / "ios_bridge.js").read_text(encoding="utf-8")

# From the team's Android app (QuantellixApp-main/src/main.py): the iOS app
# shows the same pages, bar and connection screen.
ANDROID_ROUTES = (
    ("Workspace", ft.Icons.DASHBOARD_ROUNDED, "/portal/workspace/"),
    ("Market", ft.Icons.STOREFRONT_ROUNDED, "/portal/marketplace/?filter=all"),
    ("Chatbot", ft.Icons.SMART_TOY_ROUNDED, "/portal/chatbot"),
    ("Account", ft.Icons.PERSON_ROUNDED, "/portal/account/"),
)
ANDROID_DOWNLOAD_HINTS = (".pdf", ".xlsx", ".xls", ".csv", ".zip", ".apk", "/download", "sanity-check.xlsx")
ANDROID_CONNECTION_TEXTS = ("Sell 2 Ship Server Connection",)

CSV = b"user_id,revenue\nUSR_0001,97.9\n"
PDF = b"%PDF-1.4\n% test\n"


class FakePortal(http.server.BaseHTTPRequestHandler):
    """Just enough of the Sell-2-Ship server for the app's own requests."""

    def do_GET(self):  # noqa: N802 - http.server API
        path = self.path.split("?")[0]
        if path == "/favicon.ico":
            self._send(200, b"\x00", "image/x-icon")
        elif path == "/api/master/download/abc":
            self._send(200, CSV, "text/csv", 'attachment; filename="master_dataset.csv"')
        elif path == "/portal/api/solution/pdf/abc/":
            self._send(200, PDF, "application/pdf", "attachment; filename*=UTF-8''sriya.ai_C1_abc.pdf")
        elif path == "/portal/account/":
            self.send_response(302)
            self.send_header("Location", "/license/")
            self.end_headers()
        elif path == "/download-help/":
            self._send(200, b"<html><body>Help</body></html>", "text/html; charset=utf-8")
        elif path == "/license/":
            self._send(200, b"<html><body>Licence</body></html>", "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def _send(self, code, body, ctype, disposition=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerCase(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakePortal)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()


# ------------------------------------------------------------- helpers ----


class HelperTests(ServerCase):
    def test_same_pages_and_downloads_as_android(self):
        self.assertEqual(main.QUICK_ROUTES, ANDROID_ROUTES)
        self.assertEqual(main.START_PATH, "/portal/")
        self.assertEqual(main.PREF_KEY, "sell2ship_server_url")
        self.assertEqual(main.MAX_UPLOAD_BYTES, 50 * 1024 * 1024)
        self.assertEqual(main.DOWNLOAD_HINTS, ANDROID_DOWNLOAD_HINTS)
        self.assertEqual(main.PC_WIFI_URL, "http://192.168.1.4:8000")

    def test_server_address_is_scheme_host_and_port(self):
        self.assertEqual(main.normalize_url("192.168.1.20"), "http://192.168.1.20:8000")
        self.assertEqual(main.normalize_url(" 192.168.1.20:8001 "), "http://192.168.1.20:8001")
        self.assertEqual(main.normalize_url("http://192.168.1.20:8000/portal/workspace/"), "http://192.168.1.20:8000")
        self.assertEqual(main.normalize_url("Office-MacBook.local"), "http://office-macbook.local:8000")
        self.assertEqual(main.normalize_url("https://sell2ship.example.com/portal/"), "https://sell2ship.example.com")
        self.assertEqual(main.normalize_url("http://127.0.0.1"), "http://127.0.0.1")
        self.assertEqual(main.normalize_url(""), "")
        self.assertEqual(main.normalize_url("", fallback="http://f:8000"), "http://f:8000")
        self.assertEqual(main.normalize_url("http://"), "")

    def test_pages_open_in_the_portals_app_mode(self):
        self.assertEqual(main.page_url("http://h:8000", None), "http://h:8000/portal/?app_shell=1")
        self.assertEqual(
            main.page_url("http://h:8000/", "/portal/marketplace/?filter=all"),
            "http://h:8000/portal/marketplace/?filter=all&app_shell=1",
        )
        self.assertEqual(main.page_url("http://h:8000", "/x/?app_shell=1"), "http://h:8000/x/?app_shell=1")

    def test_simulator_uses_the_mac(self):
        with patch.dict(os.environ, {"SIMULATOR_UDID": "ABC"}, clear=False):
            os.environ.pop("SELL2SHIP_URL", None)
            self.assertTrue(main.is_simulator())
            self.assertEqual(main.default_base_url(), "http://127.0.0.1:8000")
            self.assertEqual(main.server_candidates(), ["http://127.0.0.1:8000", "http://192.168.1.4:8000"])
            self.assertEqual(
                main.server_candidates("10.0.0.9:8000"),
                ["http://10.0.0.9:8000", "http://127.0.0.1:8000", "http://192.168.1.4:8000"],
            )
        with patch.dict(os.environ, {"SELL2SHIP_URL": "10.0.0.5", "SIMULATOR_UDID": "", "SIMULATOR_DEVICE_NAME": ""}):
            self.assertEqual(main.default_base_url(), "http://10.0.0.5:8000")

    def test_iphone_tries_the_pc_on_wifi(self):
        with patch.dict(os.environ, {"SELL2SHIP_URL": "", "SIMULATOR_UDID": "", "SIMULATOR_DEVICE_NAME": ""}), \
                patch.object(main, "is_simulator", return_value=False):
            self.assertEqual(main.default_base_url(), "http://192.168.1.4:8000")
            self.assertEqual(main.server_candidates(), ["http://192.168.1.4:8000"])

    def test_first_server_that_answers(self):
        dead = f"http://127.0.0.1:{free_port()}"
        self.assertEqual(main._probe_best_ios_url([dead, self.base]), self.base)
        self.assertEqual(main._probe_best_ios_url([dead]), "")

    def test_downloads_are_recognised(self):
        for url in (
            "http://h/api/master/download/abc",
            "http://h/portal/api/eda/download-pdf/abc",
            "http://h/portal/agent-action-console/abc/sanity-check.xlsx?focal=c1",
            "http://h/portal/api/solution/pdf/abc/?solution=c1",
            "http://h/portal/api/dxi/segment-download/abc/?segment=x",
            "http://h/agent2/report/summary/3/download/",
        ):
            self.assertTrue(main.is_download(url), url)
        for url in (
            "http://h/portal/dashboard/abc?solution=c1",
            "http://h/portal/chatbot?app_shell=1",
            "http://h/api/eda/view/abc",
            "http://h/portal/agentic-summary/abc/",
        ):
            self.assertFalse(main.is_download(url), url)

    def test_bridge_messages(self):
        self.assertEqual(main.parse_bridge_message('__S2S_IOS__:{"t":"open","url":"mailto:a@b.c"}'), {"t": "open", "url": "mailto:a@b.c"})
        self.assertEqual(main.parse_bridge_message('log: __S2S_IOS__:{"t":"ready"}')["t"], "ready")
        self.assertIsNone(main.parse_bridge_message("__S2S_IOS__:{not json"))
        self.assertIsNone(main.parse_bridge_message('__S2S_IOS__:{"x":1}'))
        self.assertIsNone(main.parse_bridge_message("__S2S_PICK_FILE__"))
        self.assertIsNone(main.parse_bridge_message(None))

    def test_file_names(self):
        self.assertEqual(main.file_name_for("http://h/api/x", 'attachment; filename="master_dataset.csv"'), "master_dataset.csv")
        self.assertEqual(main.file_name_for("http://h/api/x", "attachment; filename*=UTF-8''EDA%20Report.pdf"), "EDA Report.pdf")
        self.assertEqual(main.file_name_for("http://h/a/sanity-check.xlsx?focal=c1"), "sanity-check.xlsx")
        self.assertEqual(main.file_name_for("http://h/api/eda/download-pdf/abc", None, "application/pdf"), "abc.pdf")
        self.assertEqual(main.file_name_for("", None, "text/csv", "../../etc/pass:wd"), "pass_wd.csv")

    def test_pieces_from_the_page_make_the_file(self):
        data = os.urandom(10_000)
        b64 = base64.b64encode(data).decode()
        parts = [b64[i:i + 2600] for i in range(0, len(b64), 2600)]
        asm = main.FileAssembler()
        self.assertIsNone(asm.add({"t": "file", "id": "d1", "name": "made.bin", "mime": "", "parts": len(parts)}))
        order = list(range(len(parts)))[::-1]  # out of order on purpose
        results = [asm.add({"t": "part", "id": "d1", "i": i, "d": parts[i]}) for i in order]
        self.assertTrue(all(r is None for r in results[:-1]))
        self.assertEqual(results[-1], ("made.bin", "application/octet-stream", data))
        self.assertIsNone(asm.add({"t": "part", "id": "unknown", "i": 0, "d": "AA=="}))

    def test_downloads_need_no_login(self):
        data, name, mime = main.fetch_file(self.base + "/api/master/download/abc")
        self.assertEqual((data, name, mime), (CSV, "master_dataset.csv", "text/csv"))
        data, name, mime = main.fetch_file(self.base + "/portal/api/solution/pdf/abc/?solution=c1")
        self.assertEqual((data[:4], name, mime), (b"%PDF", "sriya.ai_C1_abc.pdf", "application/pdf"))
        with self.assertRaises(main.NeedsLogin):
            main.fetch_file(self.base + "/portal/account/")

    def test_server_check(self):
        self.assertTrue(main._server_reachable(self.base))
        self.assertFalse(main._server_reachable(f"http://127.0.0.1:{free_port()}", timeout=1))
        self.assertFalse(main._server_reachable(""))

    def test_ci_dataset_is_several_pieces(self):
        data = main._ci_upload_bytes()
        self.assertTrue(data.startswith(b"user_id,"))
        self.assertGreater(len(base64.b64encode(data)), 384 * 1024)


class BridgeScriptTests(TestCase):
    """ios_bridge.js; how it behaves in the real pages was checked in WebKit at iPhone sizes."""

    def test_speaks_the_apps_language(self):
        self.assertIn(f'var TAG = "{main.BRIDGE_TAG}";', BRIDGE)
        chunk = int(re.search(r"var CHUNK = (\d+);", BRIDGE).group(1))
        # The iOS web view cuts console messages at 3000 characters.
        overhead = len(main.BRIDGE_TAG + json.dumps({"t": "part", "id": "d999", "i": 99999, "d": ""}))
        self.assertLessEqual(chunk + overhead, 3000)

    def test_installs_once_and_refits_after(self):
        self.assertIn("if (W.__S2S_IOS__) {", BRIDGE)
        for name in ("__s2sIosRefit", "__s2sIosDownload", "__s2sIosSendBytes"):
            self.assertIn(f"W.{name} = function", BRIDGE)
        self.assertEqual(main.BRIDGE_JS, BRIDGE)

    def test_phone_layout(self):
        self.assertIn('meta.content = "width=device-width, initial-scale=1"', BRIDGE)
        self.assertIn("-webkit-text-size-adjust:100%", BRIDGE)
        # Rows of cards wider than the phone (E2 "Current vs Target Forecast
        # Variance") wrap; grids too wide become one column.
        self.assertIn('setImp(parent, "flex-wrap", "wrap")', BRIDGE)
        self.assertIn('"grid-template-columns", "minmax(0, 1fr)"', BRIDGE)
        # Long headings ("Top 3 Decision Nodes — Key Insights & Recommendations"
        # on G6, G7, C1) and table values (G3 Short/Mid/Long Term) wrap.
        self.assertIn('setImp(e, "overflow-wrap", "anywhere")', BRIDGE)
        self.assertIn('e.classList.add("s2s-ios-tight")', BRIDGE)

    def test_shows_the_pages_dialogs(self):
        # The iOS web view shows no alert() and answers confirm() with Cancel,
        # so "Start New / Restart" and Sign out would do nothing.
        self.assertIn("W.alert = function", BRIDGE)
        self.assertIn("W.confirm = function", BRIDGE)
        self.assertIn("attachShadow", BRIDGE)
        # Exit App stops the server on the computer: asked first.
        self.assertIn("/^\\/exit-app\\/?$/", BRIDGE)

    def test_fits_the_frames_of_the_sample_dashboards(self):
        self.assertIn("function makeFitter(W, D)", BRIDGE)
        self.assertIn("fitFrames(D, 1)", BRIDGE)
        self.assertIn("frame.contentDocument", BRIDGE)
        self.assertIn('fd.documentElement.style.overflow !== "hidden"', BRIDGE)
        self.assertIn('cs.textOverflow === "ellipsis"', BRIDGE)

    def test_stacked_blocks_take_their_contents_height(self):
        self.assertIn("function standsEmpty(el, cs, r)", BRIDGE)
        self.assertIn('ps.flexDirection.indexOf("column") !== 0', BRIDGE)
        self.assertIn('if (empty) return setImp(e, "flex-basis", "auto");', BRIDGE)

    def test_downloads_match_the_portals_links(self):
        hints = re.search(r"var DOWNLOAD_HINTS = \[(.*?)\];", BRIDGE).group(1)
        for hint in ("/download", "/api/solution/pdf/", "/segment-download/", "sanity-check.xlsx", ".pdf", ".csv", ".xlsx"):
            self.assertIn(json.dumps(hint), hints)


# ------------------------------------------------------------------ app ----


def children(control):
    if not dataclasses.is_dataclass(control):
        return []
    found = []
    for field in dataclasses.fields(control):
        if field.name.startswith("_") or field.name in {"parent", "page"}:
            continue
        value = getattr(control, field.name, None)
        items = value if isinstance(value, list) else [value]
        found.extend(item for item in items if isinstance(item, ft.BaseControl))
    return found


def walk(control):
    yield control
    for child in children(control):
        yield from walk(child)


def texts(control):
    return [c.value for c in walk(control) if isinstance(c, ft.Text) and isinstance(c.value, str)]


class App:
    """main.main() on a stand-in iPhone page, with the iOS services recorded."""

    def __init__(self, env=None, saved=None):
        self.page = Mock(spec=ft.Page)
        self.page.platform = ft.PagePlatform.IOS
        self.page.web = False
        self.page.width, self.page.height = 390, 844
        self.tasks = []
        self.page.run_task = self._run_task
        self.picker = Mock()
        self.picker.pick_files = AsyncMock(return_value=[])
        self.picker.save_file = AsyncMock(return_value="/saved")
        self.share = Mock()
        self.share.share_files = AsyncMock()
        self.launcher = Mock()
        self.launcher.launch_url = AsyncMock()
        self.prefs = Mock()
        self.prefs.get = AsyncMock(return_value=saved)
        self.prefs.set = AsyncMock(return_value=True)
        self.web = None
        real_web_view = fwv.WebView

        def make_web_view(*args, **kwargs):
            # The real control, with its calls to the iPhone recorded.
            self.web = real_web_view(*args, **kwargs)
            self.web.load_request = AsyncMock(side_effect=self.web_opens)
            self.web.run_javascript = AsyncMock()
            self.web.can_go_back = AsyncMock(return_value=False)
            self.web.go_back = AsyncMock()
            return self.web

        env = {"SELL2SHIP_URL": "", "SIMULATOR_UDID": "", "SIMULATOR_DEVICE_NAME": "", "SELL2SHIP_TEST_UPLOAD": "", **(env or {})}
        nobody = f"http://127.0.0.1:{free_port()}"
        self._patches = [
            patch.dict(os.environ, env),
            # Never the real network: no server answers at these.
            patch.object(main, "PC_WIFI_URL", nobody),
            patch.object(main, "SIMULATOR_URL", nobody),
            patch.object(main, "FIRST_PAGE_WAIT", 0.05),
            patch.object(main, "PREFS_WAIT", 0.2),
            patch.object(main.fwv, "WebView", side_effect=make_web_view),
        ]
        for p in self._patches:
            p.start()
        with patch.object(main.ft, "FilePicker", return_value=self.picker), \
                patch.object(main.ft, "Share", return_value=self.share), \
                patch.object(main.ft, "UrlLauncher", return_value=self.launcher), \
                patch.object(main.ft, "SharedPreferences", return_value=self.prefs):
            main.main(self.page)
        self.root = self.page.add.call_args.args[0]
        stack = next(c for c in walk(self.root) if isinstance(c, ft.Stack))
        self.web_slot, self.error_view = stack.controls

    def close(self):
        for p in reversed(self._patches):
            p.stop()

    async def web_opens(self, url, *args, **kwargs):
        # As the web view does: it reports the page it starts to load.
        await self.web.on_page_started(SimpleNamespace(data=url))

    def _run_task(self, func, *args):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.tasks.append((func, args))
            return None
        task = loop.create_task(func(*args))
        self.tasks.append(task)
        return task

    async def run_pending(self):
        while True:
            pending = [t for t in self.tasks if isinstance(t, tuple)]
            for item in pending:
                self.tasks.remove(item)
                await item[0](*item[1])
            running = [t for t in self.tasks if isinstance(t, asyncio.Task) and not t.done()]
            if not pending and not running:
                return
            if running:
                await asyncio.gather(*running)

    def bar(self):
        return self.root.content.content.controls[-1].content.controls

    def bar_item(self, tooltip):
        return next(i for i in self.bar() if i.tooltip == tooltip)

    def loaded_urls(self):
        return [c.args[0] for c in self.web.load_request.call_args_list]

    def scripts(self):
        return [c.args[0] for c in self.web.run_javascript.call_args_list]

    async def page_loads(self, url):
        await self.web.on_page_started(SimpleNamespace(data=url))
        await self.web.on_page_ended(SimpleNamespace(data=url))


class AppTests(ServerCase):
    def app(self, saved=None, **env):
        app = App(env, saved=saved)
        self.addCleanup(app.close)
        return app

    def portal(self, path="/portal/"):
        return main.page_url(self.base, path)

    def test_same_bottom_bar_as_android(self):
        app = self.app()
        tooltips = [item.tooltip for item in app.bar()]
        self.assertEqual(
            tooltips,
            ["Back", *[label for label, _, _ in ANDROID_ROUTES], "Upload CSV/Excel Dataset", "Server URL"],
        )
        for item, (label, icon, _) in zip(app.bar()[1:5], ANDROID_ROUTES):
            self.assertEqual(texts(item), [label])
            self.assertEqual(next(c for c in walk(item) if isinstance(c, ft.Icon)).icon, icon)
        icons = [next(c for c in walk(i) if isinstance(c, ft.Icon)) for i in app.bar()]
        self.assertEqual(
            [(i.icon, i.color) for i in icons[:1] + icons[5:]],
            [
                (ft.Icons.ARROW_BACK_IOS_NEW_ROUNDED, "#CBD5E1"),
                (ft.Icons.UPLOAD_FILE_ROUNDED, "#34D399"),
                (ft.Icons.TUNE_ROUNDED, "#94A3B8"),
            ],
        )
        # iOS: each takes an equal share, so all seven fit on a 375-pt iPhone.
        self.assertEqual([item.expand for item in app.bar()], [3, 4, 4, 4, 4, 3, 3])

    def test_same_connection_screen_as_android(self):
        app = self.app()
        shown = texts(app.error_view)
        for text in ANDROID_CONNECTION_TEXTS:
            self.assertIn(text, shown)
        field = next(c for c in walk(app.error_view) if isinstance(c, ft.TextField))
        self.assertEqual(field.label, "Sell-2-Ship Server URL")
        buttons = [c.content for c in walk(app.error_view) if isinstance(c, (ft.FilledButton, ft.OutlinedButton))]
        self.assertEqual(buttons, ["Connect", "PC Wi-Fi (192.168.1.4)", "Simulator (127.0.0.1)"])

    def test_opens_the_portal_of_the_server(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            # The first page is the web view's own first page: nothing to replace it.
            self.assertEqual(app.web.url, self.portal())
            self.assertIs(app.web_slot.content, app.web)
            self.assertEqual(app.loaded_urls(), [])
            self.assertFalse(app.error_view.visible)
            await app.page_loads(self.portal())
            for label, _, path in ANDROID_ROUTES:
                await app.bar_item(label).on_click(None)
                self.assertEqual(app.loaded_urls()[-1], self.portal(path))

        asyncio.run(scenario())

    def test_saved_address_is_used_at_start(self):
        app = self.app(saved=self.base.replace("http://", ""))

        async def scenario():
            await app.run_pending()
            self.assertEqual(app.web.url, self.portal())

        asyncio.run(scenario())

    def test_start_when_the_saved_address_cannot_be_read(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def never(*args):
            await asyncio.sleep(30)

        app.prefs.get.side_effect = never

        async def scenario():
            await asyncio.wait_for(app.run_pending(), 10)
            self.assertEqual(app.web.url, self.portal())

        asyncio.run(scenario())

    def test_page_asked_for_before_the_first_one_waits(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            with patch.object(main, "FIRST_PAGE_WAIT", 30.0):
                tap = asyncio.ensure_future(app.bar_item("Market").on_click(None))
                await asyncio.sleep(0.2)
                self.assertEqual(app.loaded_urls(), [])  # the first page has not started yet
                await app.web.on_page_started(SimpleNamespace(data=self.portal()))
                await asyncio.wait_for(tap, 5)
            self.assertEqual(app.loaded_urls(), [self.portal("/portal/marketplace/?filter=all")])

        asyncio.run(scenario())

    def test_load_is_tried_again_when_the_web_view_is_busy(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            await app.page_loads(self.portal())
            calls = []

            async def busy_once(url, *args, **kwargs):
                calls.append(url)
                if len(calls) == 1:
                    raise RuntimeError("busy")
                await app.web_opens(url)

            app.web.load_request.side_effect = busy_once
            await app.bar_item("Chatbot").on_click(None)
            self.assertEqual(calls, [self.portal("/portal/chatbot")] * 2)
            self.assertFalse(app.error_view.visible)

        asyncio.run(scenario())

    def test_shows_the_connection_screen_when_no_server_answers(self):
        app = self.app(SELL2SHIP_URL=f"http://127.0.0.1:{free_port()}")

        async def scenario():
            await app.run_pending()
            self.assertIsNone(app.web)
            self.assertTrue(app.error_view.visible)
            shown = " ".join(texts(app.error_view))
            self.assertIn("Sell 2 Ship Server Connection", shown)
            self.assertIn("run_quantellix_app.bat", shown)
            self.assertIn("run_server_mac.sh", shown)
            self.assertIn("same Wi-Fi", shown)
            self.assertIn("Could not reach the Sell-2-Ship server", shown)

        asyncio.run(scenario())

    def test_connect_keeps_the_address(self):
        app = self.app()

        async def scenario():
            await app.run_pending()
            self.assertTrue(app.error_view.visible)  # not a simulator, nothing saved
            field = next(c for c in walk(app.error_view) if isinstance(c, ft.TextField))
            field.value = self.base.replace("http://", "") + "/portal/"
            button = next(c for c in walk(app.error_view) if isinstance(c, ft.FilledButton))
            await button.on_click(None)
            app.prefs.set.assert_awaited_with(main.PREF_KEY, self.base)
            self.assertEqual(app.web.url, self.portal())
            self.assertFalse(app.error_view.visible)
            # Connecting again, with the web view there: the page is asked for.
            await app.page_loads(self.portal())
            await button.on_click(None)
            self.assertEqual(app.loaded_urls(), [self.portal()])

        asyncio.run(scenario())

    def test_connect_says_what_to_check(self):
        app = self.app()

        async def scenario():
            await app.run_pending()
            field = next(c for c in walk(app.error_view) if isinstance(c, ft.TextField))
            field.value = f"127.0.0.1:{free_port()}"
            button = next(c for c in walk(app.error_view) if isinstance(c, ft.FilledButton))
            await button.on_click(None)
            self.assertTrue(app.error_view.visible)
            self.assertIn("Local Network", " ".join(texts(app.error_view)))
            app.prefs.set.assert_not_awaited()

        asyncio.run(scenario())

    def test_server_button_shows_and_hides_the_connection_screen(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            await app.page_loads(self.portal())
            server = app.bar_item("Server URL")
            server.on_click(None)
            self.assertTrue(app.error_view.visible)
            self.assertTrue(app.web_slot.content.visible)  # iOS: the web view stays
            server.on_click(None)
            self.assertFalse(app.error_view.visible)
            server.on_click(None)
            await app.bar_item("Back").on_click(None)  # Back closes it too
            self.assertFalse(app.error_view.visible)

        asyncio.run(scenario())

    def test_every_page_is_fitted_to_the_phone(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            await app.web.on_page_started(SimpleNamespace(data=self.base + "/portal/"))
            for value in (10, 35, 40, 70, 100):
                await app.web.on_progress(SimpleNamespace(data=value))
            await app.web.on_page_ended(SimpleNamespace(data=self.base + "/portal/"))
            # at 30%, 60%, 90% and when the page has loaded; the Chatbot's
            # attach button opens the app's file picker, as on Android.
            expected = main.BRIDGE_JS + "\n" + main.PICKER_READY_JS
            self.assertEqual(app.scripts().count(expected), 4)
            self.assertEqual(main.PICKER_READY_JS, "window.__S2S_NATIVE_PICKER_READY__ = true;")

        asyncio.run(scenario())

    def test_download_goes_to_the_share_sheet(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            msg = {"t": "download", "url": self.base + "/api/master/download/abc", "name": "master_dataset.csv"}
            await app.web.on_console_message(SimpleNamespace(message=main.BRIDGE_TAG + json.dumps(msg)))
            await app.run_pending()
            files = app.share.share_files.await_args.args[0]
            self.assertEqual([(f.name, f.mime_type, f.data) for f in files], [("master_dataset.csv", "text/csv", CSV)])

        asyncio.run(scenario())

    def test_page_that_opens_a_download_goes_to_the_share_sheet(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            url = self.base + "/portal/api/solution/pdf/abc/?solution=c1"
            await app.web.on_url_change(SimpleNamespace(data=url))
            await app.web.on_url_change(SimpleNamespace(data=url))  # reported twice: one share sheet
            await app.run_pending()
            app.share.share_files.assert_awaited_once()
            self.assertEqual(app.share.share_files.await_args.args[0][0].name, "sriya.ai_C1_abc.pdf")

        asyncio.run(scenario())

    def test_download_needing_login_is_read_by_the_page(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            msg = {"t": "download", "url": self.base + "/portal/account/", "name": ""}
            await app.web.on_console_message(SimpleNamespace(message=main.BRIDGE_TAG + json.dumps(msg)))
            await app.run_pending()
            self.assertIn(f'window.__s2sIosSendBytes("{self.base}/portal/account/", "");', app.scripts())
            app.share.share_files.assert_not_awaited()

        asyncio.run(scenario())

    def test_page_whose_address_looks_like_a_download_stays_a_page(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            url = self.base + "/download-help/"
            self.assertTrue(main.is_download(url))
            await app.web.on_url_change(SimpleNamespace(data=url))
            await app.run_pending()
            self.assertFalse([s for s in app.scripts() if "__s2sIosSendBytes" in s])
            app.share.share_files.assert_not_awaited()

        asyncio.run(scenario())

    def test_alert_before_the_ios_script_is_in_is_shown_by_the_app(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            app.page.show_dialog.reset_mock()
            app.web.on_javascript_alert_dialog(
                SimpleNamespace(message="File uploaded successfully!", url=self.base + "/portal/"))
            box = app.page.show_dialog.call_args.args[0]
            self.assertIsInstance(box, ft.AlertDialog)
            self.assertTrue(box.modal)
            self.assertEqual(box.content.value, "File uploaded successfully!")
            self.assertEqual([b.content for b in box.actions], ["OK"])
            box.actions[0].on_click(None)
            app.page.pop_dialog.assert_called_once()

        asyncio.run(scenario())

    def test_file_made_in_the_page_is_shared(self):
        app = self.app(SELL2SHIP_URL=self.base)
        b64 = base64.b64encode(b"a,b\n1,2\n").decode()

        async def scenario():
            await app.run_pending()
            for msg in ({"t": "file", "id": "d1", "name": "made.csv", "mime": "text/csv", "parts": 2},
                        {"t": "part", "id": "d1", "i": 1, "d": b64[4:]},
                        {"t": "part", "id": "d1", "i": 0, "d": b64[:4]}):
                await app.web.on_console_message(SimpleNamespace(message=main.BRIDGE_TAG + json.dumps(msg)))
            files = app.share.share_files.await_args.args[0]
            self.assertEqual((files[0].name, files[0].data), ("made.csv", b"a,b\n1,2\n"))

        asyncio.run(scenario())

    def test_save_when_the_share_sheet_fails(self):
        app = self.app(SELL2SHIP_URL=self.base)
        app.share.share_files.side_effect = RuntimeError("no share sheet")

        async def scenario():
            await app.run_pending()
            msg = {"t": "download", "url": self.base + "/portal/api/solution/pdf/abc/?solution=c1"}
            await app.web.on_console_message(SimpleNamespace(message=main.BRIDGE_TAG + json.dumps(msg)))
            await app.run_pending()
            app.picker.save_file.assert_awaited_once_with(file_name="sriya.ai_C1_abc.pdf", src_bytes=PDF)

        asyncio.run(scenario())

    def test_other_sites_open_outside_the_app(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            msg = {"t": "open", "url": "mailto:support@example.com"}
            await app.web.on_console_message(SimpleNamespace(message=main.BRIDGE_TAG + json.dumps(msg)))
            app.launcher.launch_url.assert_awaited_once_with("mailto:support@example.com", mode=ft.LaunchMode.EXTERNAL_APPLICATION)

        asyncio.run(scenario())

    def upload_scripts(self, app):
        return [s for s in app.scripts() if s.startswith("window.__s2s")]

    def assert_uploaded(self, app, name, mime, data):
        calls = self.upload_scripts(app)
        self.assertEqual(calls[0], f"window.__s2sBeginFile({json.dumps(name)}, {json.dumps(mime)});")
        self.assertEqual(calls[-1], "window.__s2sCommitFile();")
        pieces = [json.loads(s[len("window.__s2sAppendChunk("):-2]) for s in calls[1:-1]]
        self.assertTrue(all(len(p) <= 384 * 1024 for p in pieces))
        self.assertEqual(base64.b64decode("".join(pieces)), data)
        return pieces

    def test_attach_button_in_the_chatbot_opens_the_file_picker(self):
        app = self.app(SELL2SHIP_URL=self.base)
        data = b"user_id,revenue\n" + b"U,1\n" * 120_000  # several pieces
        app.picker.pick_files.return_value = [ft.FilePickerFile(id=0, name="sales.csv", size=len(data), path=None, bytes=data)]

        async def scenario():
            await app.run_pending()
            await app.page_loads(self.portal("/portal/chatbot"))
            await app.web.on_console_message(SimpleNamespace(message="__S2S_PICK_FILE__"))
            kwargs = app.picker.pick_files.await_args.kwargs
            self.assertEqual(kwargs["allowed_extensions"], ["csv", "xlsx", "xls"])
            self.assertTrue(kwargs["with_data"])
            pieces = self.assert_uploaded(app, "sales.csv", "text/csv", data)
            self.assertGreater(len(pieces), 1)

        asyncio.run(scenario())

    def test_upload_in_the_bar_opens_the_chatbot_first(self):
        app = self.app(SELL2SHIP_URL=self.base)
        data = b"PK\x03\x04" + os.urandom(2000)
        app.picker.pick_files.return_value = [ft.FilePickerFile(id=0, name="sales.xlsx", size=len(data), path=None, bytes=data)]

        async def scenario():
            await app.run_pending()
            await app.page_loads(self.portal("/portal/workspace/"))
            task = asyncio.create_task(app.bar_item("Upload CSV/Excel Dataset").on_click(None))
            chatbot = self.portal("/portal/chatbot")
            for _ in range(200):  # up to 10 s on a busy machine
                if app.loaded_urls() and app.loaded_urls()[-1] == chatbot:
                    break
                await asyncio.sleep(0.05)
            self.assertEqual(app.loaded_urls()[-1], chatbot)
            self.assertFalse(task.done())  # waiting for the Chatbot page to load
            await app.web.on_page_ended(SimpleNamespace(data=chatbot))
            await task
            self.assert_uploaded(app, "sales.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", data)

        asyncio.run(scenario())

    def test_upload_over_50_mb_is_refused(self):
        app = self.app(SELL2SHIP_URL=self.base)
        big = Mock(spec=ft.FilePickerFile)
        big.name, big.path, big.bytes = "big.csv", None, b"x" * (main.MAX_UPLOAD_BYTES + 1)
        app.picker.pick_files.return_value = [big]

        async def scenario():
            await app.run_pending()
            await app.bar_item("Upload CSV/Excel Dataset").on_click(None)
            self.assertFalse(self.upload_scripts(app))
            # As on Android; the iOS script shows the page's alert().
            self.assertIn("alert('Maximum allowed upload size is 50 MB.');", app.scripts())

        asyncio.run(scenario())

    def test_ci_upload_check(self):
        app = self.app(SELL2SHIP_URL=self.base, SELL2SHIP_TEST_UPLOAD="1")

        async def scenario():
            await app.run_pending()
            await app.page_loads(self.base + "/portal/chatbot?app_shell=1")
            await app.run_pending()
            self.assertFalse(self.upload_scripts(app))  # only on the CI upload page
            await app.page_loads(self.base + "/upload-test/?app_shell=1")
            await app.run_pending()
            self.assert_uploaded(app, "ci_upload.csv", "text/csv", main._ci_upload_bytes())

        asyncio.run(scenario())

    def test_back_goes_back_or_to_the_workspace(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            await app.page_loads(self.portal())
            back = app.bar_item("Back")
            app.web.can_go_back.return_value = True
            await back.on_click(None)
            app.web.go_back.assert_awaited_once()
            app.web.can_go_back.return_value = False
            await back.on_click(None)
            self.assertEqual(app.loaded_urls()[-1], self.portal("/portal/workspace/"))

        asyncio.run(scenario())

    def test_lost_server_shows_the_connection_screen(self):
        app = self.app(SELL2SHIP_URL=self.base)

        async def scenario():
            await app.run_pending()
            await app.web.on_web_resource_error(SimpleNamespace(data="cancelled"))
            self.assertFalse(app.error_view.visible)  # the server still answers
            with patch.object(main, "_server_reachable", return_value=False):
                await app.web.on_web_resource_error(SimpleNamespace(data="Could not connect to the server."))
            self.assertTrue(app.error_view.visible)
            self.assertIn(f"Could not reach the Sell-2-Ship server at {self.base}.", texts(app.error_view))

        asyncio.run(scenario())
