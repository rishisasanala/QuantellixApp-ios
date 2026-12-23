"""Tests for the iOS app (src/main_ios.py, src/presentation_ios.py).

They check the iOS workflows end to end and that every result tab shows the
same values and text as the Android app.
"""
import ast
import asyncio
import dataclasses
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import AsyncMock, Mock, patch

import flet as ft

import main_ios
import presentation
import presentation_ios
from analysis import CATALOGUE, TABS, run_other, run_sell
from sample_data import delivery_sample

SHELL = os.environ.get("SRIYA_TEST_SHELL") == "1"


def build(platform=ft.PagePlatform.IOS, cache_dir=None, module=main_ios):
    page = Mock(spec=ft.Page)
    page.platform = platform
    page.web = False
    page.width, page.height = 390, 844
    page.views = [Mock()]
    storage = Mock()
    storage.get_application_cache_directory = AsyncMock(return_value=str(cache_dir or "."))
    with patch.object(module.ft, "StoragePaths", return_value=storage), \
            patch.object(module.ft, "HapticFeedback", return_value=Mock()):
        module.main(page)
    workspace = page.add.call_args.args[0].content.content
    return page, workspace


def children(control):
    """Every control nested in a control's fields (content, controls, title, spans, ...)."""
    if not dataclasses.is_dataclass(control):
        return []
    found = []
    for field in dataclasses.fields(control):
        if field.name.startswith("_") or field.name in {"parent", "page"}:
            continue
        value = getattr(control, field.name, None)
        items = value if isinstance(value, list) else [value]
        found.extend(item for item in items if isinstance(item, (ft.Control, ft.TextSpan)))
    return found


def walk(control):
    yield control
    for child in children(control):
        yield from walk(child)


def find(root, predicate):
    return [control for control in walk(root) if predicate(control)]


def shown_text(control):
    """Every string a user can read in a rendered view, in order."""
    strings = []
    for item in walk(control):
        if isinstance(item, (ft.Text, ft.TextSpan)) and isinstance(item.value if isinstance(item, ft.Text) else item.text, str):
            value = item.value if isinstance(item, ft.Text) else item.text
            if value:
                strings.append(value)
        elif isinstance(item, (ft.Button, ft.TextButton, ft.OutlinedButton, ft.CupertinoFilledButton)) \
                and isinstance(item.content, str):
            strings.append(item.content)
    return strings


def labelled(root, kind, value):
    return next(c for c in walk(root) if isinstance(c, kind) and c.content == value)


class IOSAppTests(TestCase):
    def test_home_offers_both_workflows(self):
        _, workspace = build()
        rows = find(workspace, lambda c: isinstance(c, ft.Container) and c.data in {"Sell 2 Ship", "Other"})
        self.assertEqual([row.data for row in rows], ["Sell 2 Ship", "Other"])
        self.assertTrue(all(row.on_click for row in rows))
        self.assertEqual(len(CATALOGUE), 38)

    def test_adaptive_controls_enabled(self):
        page, _ = build()
        self.assertTrue(page.adaptive)

    def test_primary_actions_are_filled_ios_buttons(self):
        _, workspace = build()
        filled = {c.content for c in find(workspace, lambda c: isinstance(c, ft.CupertinoFilledButton))}
        self.assertEqual(filled, {"Choose file", "Run analysis", "Remove"})

    def test_no_key_screen_as_on_android(self):
        """Like Android, the key is read in the background; nothing on screen asks for it."""
        for key in ("sk-demo_" + "a" * 40, ""):
            with self.subTest(key_set=bool(key)), TemporaryDirectory() as cache, \
                    patch.dict("os.environ", {"SRIYA_PROVIDER_API_KEY": key, "SRIYA_UI_SCENE": ""}):
                page, workspace = build(cache_dir=cache)
                asyncio.run(page.run_task.call_args.args[0]())  # load_connection
                words = shown_text(workspace)
                for hidden in ("Connect", "Agent on", "Agent connection"):
                    self.assertNotIn(hidden, words)
                self.assertFalse(any(isinstance(c, ft.AlertDialog) for c in walk(workspace)))
                page.show_dialog.assert_not_called()

    def test_home_and_form_text_matches_android(self):
        android_page, android = build(platform=ft.PagePlatform.ANDROID, module=__import__("main"))
        _, ios = build()
        for name in ("Sell 2 Ship", "Other"):
            with self.subTest(workflow=name):
                for workspace in (android, ios):
                    target = find(workspace, lambda c: c.data == name and getattr(c, "on_click", None))[0]
                    target.on_click(SimpleNamespace(control=target))
                timeline_a, timeline_i = android.controls[1], ios.controls[1]
                # Title, subtitle, form heading and field labels are Android's wording.
                for text_value in shown_text(timeline_a.controls[0]) + [timeline_a.controls[1].value]:
                    self.assertIn(text_value, shown_text(timeline_i))
                for label in ("Upload Your File", "CSV or Excel · Up to 50 MB · Fewer than 20,000 rows",
                              "Choose file", "Try with sample data", "Run analysis"):
                    self.assertIn(label, shown_text(timeline_a))
                    self.assertIn(label, shown_text(timeline_i))
                for workspace in (android, ios):
                    back = find(workspace, lambda c: getattr(c, "on_click", None)
                                and getattr(c.on_click, "__name__", "") == "previous")[0]
                    back.on_click(None)

    def assert_layout_scrolls(self, workspace):
        """In the scrolling page, nothing may expand vertically: Flutter cannot give it a
        height, and the whole page collapses (seen on the simulator as overlapping text)."""
        timeline = workspace.controls[1]
        for column in find(timeline, lambda c: isinstance(c, ft.Column)):
            for child in column.controls:
                self.assertFalse(getattr(child, "expand", False),
                                 f"{type(child).__name__} expands inside a scrolling Column")

    def test_screens_have_a_valid_scrolling_layout(self):
        for name in ("Sell 2 Ship", "Other"):
            with self.subTest(workflow=name):
                _, workspace = build()
                self.assert_layout_scrolls(workspace)
                row = find(workspace, lambda c: isinstance(c, ft.Container) and c.data == name)[0]
                row.on_click(SimpleNamespace(control=row))
                self.assert_layout_scrolls(workspace)

    @skipUnless(SHELL, "requires the bundled shell")
    def test_every_result_tab_shows_android_values_and_text(self):
        frame = delivery_sample()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            frame.to_csv(path, index=False)
            runs = {"Sell 2 Ship E4": (run_sell(path, "E4"), "E4"),
                    "Other lead_time_days": (run_other(path, "lead_time_days", "Decrease"), "C1")}
        for run_name, (result, code) in runs.items():
            for tab in TABS:
                with self.subTest(run=run_name, tab=tab):
                    android = shown_text(presentation.result_view(tab, result[tab], solution_code=code))
                    ios = shown_text(presentation_ios.result_view(tab, result[tab], solution_code=code))
                    self.assertTrue(android)
                    self.assertEqual(ios, android)

    @skipUnless(SHELL, "requires the bundled shell")
    def test_sell_2_ship_flow_end_to_end(self):
        """Sell 2 Ship, as on Android: sample data, then module, solution and Run; then every tab."""
        with patch.dict("os.environ", {"SRIYA_PROVIDER_API_KEY": ""}):
            page, workspace = build()
        sell = find(workspace, lambda c: isinstance(c, ft.Container) and c.data == "Sell 2 Ship")[0]
        sell.on_click(SimpleNamespace(control=sell))
        asyncio.run(labelled(workspace, ft.TextButton, "Try with sample data").on_click(None))

        timeline = workspace.controls[1]
        output = timeline.controls[-1]
        self.assertFalse(output.controls)  # sample data no longer starts the analysis
        run = labelled(workspace, ft.CupertinoFilledButton, "Run analysis")
        self.assertTrue(run.disabled)  # no solution chosen yet
        stage = find(workspace, lambda c: isinstance(c, ft.Dropdown) and c.label == "Choose A Module")[0]
        stage.value = next(row["category_label"] for row in CATALOGUE if row["badge"] == "E4")
        stage.on_select(SimpleNamespace(control=stage))
        solution = find(workspace, lambda c: isinstance(c, ft.Dropdown) and c.hint_text == "Select A Solution")[0]
        solution.value = "E4"
        solution.on_select(SimpleNamespace(control=solution))
        self.assertFalse(run.disabled)
        asyncio.run(run.on_click(None))
        shown = shown_text(timeline)
        for done in ("Data Cleaning is Completed", "E4(Reduce Delivery Lead Time) is Completed",
                     "Agentic Summary is Completed"):
            self.assertIn(done, shown)
        self.assertTrue(output.controls, timeline.controls[-2].value)  # status explains a failure
        tabs = output.controls[1].controls
        self.assertEqual([tab.content.value for tab in tabs], list(TABS))
        self.assert_layout_scrolls(workspace)
        # scroll_to only finds controls keyed with ft.ScrollKey (a plain string never scrolls)
        self.assertIsInstance(output.controls[0].key, ft.ScrollKey)
        body = output.controls[-1]
        for index, tab in enumerate(tabs):
            with self.subTest(tab=TABS[index]):
                tab.on_click(None)
                self.assertEqual(tab.content.color, "#FFFFFF")  # selected style
                self.assertIsInstance(body.controls[0], ft.Container)

        # Export as PDF builds the PDF from Android's views, as Android does, so the
        # PDF has exactly Android's content.
        self.assertIs(main_ios.report_view, presentation.result_view)
        exported = []
        real_pdf = main_ios.dashboard_pdf

        def capture(views):
            exported.append(views)
            return real_pdf(views)

        for index, expected in ((0, ["EDA"]), (TABS.index("Agentic Summary"), ["Agentic Summary"]),
                                (TABS.index("Score"), [tab for tab in TABS if tab != "Agentic Summary"])):
            tabs[index].on_click(None)
            exported.clear()
            with patch.object(main_ios, "dashboard_pdf", side_effect=capture):
                asyncio.run(labelled(workspace, ft.CupertinoFilledButton, "Export as PDF").on_click(None))
            with self.subTest(pdf=TABS[index]):
                self.assertEqual(list(exported[0]), expected)
                self.assertTrue(real_pdf(exported[0]).startswith(b"%PDF"))

    @skipUnless(SHELL, "requires the bundled shell")
    def test_other_flow_with_target_menu(self):
        """Other: the same searchable target menu as Android, then Increase, which runs the analysis."""
        def open_other(workspace):
            other = find(workspace, lambda c: c.data == "Other" and getattr(c, "on_click", None))[0]
            other.on_click(SimpleNamespace(control=other))
            asyncio.run(labelled(workspace, (ft.TextButton, ft.Button, ft.OutlinedButton),
                                 "Try with sample data").on_click(None))
            return find(workspace, lambda c: isinstance(c, ft.Dropdown) and c.label == "Target Column")[0]

        with patch.dict("os.environ", {"SRIYA_PROVIDER_API_KEY": ""}):
            _, android = build(platform=ft.PagePlatform.ANDROID, module=__import__("main"))
            page, workspace = build()
        menu_a, menu = open_other(android), open_other(workspace)
        # Same columns, same order, same "column · Regression/Classification" captions as Android.
        self.assertTrue(menu.options)
        self.assertEqual([(o.key, o.text) for o in menu.options], [(o.key, o.text) for o in menu_a.options])
        self.assertIn("Choose Your Target", shown_text(workspace.controls[1]))

        name = "lead_time_days"
        for dropdown in (menu_a, menu):
            dropdown.value = name
            dropdown.on_select(SimpleNamespace(control=dropdown))
        caption = next(c for c in find(workspace, lambda c: isinstance(c, ft.Text))
                       if c.value and c.value.endswith("Choose an optimization goal."))
        self.assertIn(caption.value, shown_text(android.controls[1]))
        self.assertEqual(menu.value, name)

        increase = next(c for c in find(workspace, lambda c: isinstance(c, ft.Container) and c.on_click)
                        if c.data == "Increase")
        asyncio.run(increase.on_click(SimpleNamespace(control=increase)))

        output = workspace.controls[1].controls[-1]
        self.assertTrue(output.controls, workspace.controls[1].controls[-2].value)
        self.assertEqual([t.content.value for t in output.controls[1].controls], list(TABS))


class SameWordingAndIconsAsAndroidTests(TestCase):
    """Every English string and icon in the Android files is also used by the iOS files."""

    SRC = Path(__file__).resolve().parents[1] / "src"

    def read(self, name):
        return (self.SRC / name).read_text(encoding="utf-8")

    def test_icons(self):
        for android, ios in (("main.py", "main_ios.py"), ("presentation.py", "presentation_ios.py")):
            used = set(re.findall(r"ft\.Icons\.\w+", self.read(ios)))
            if android == "presentation.py":
                used |= set(re.findall(r"ft\.Icons\.\w+", self.read("main_ios.py")))
            missing = set(re.findall(r"ft\.Icons\.\w+", self.read(android))) - used
            self.assertFalse(missing, f"{android} icons missing from iOS")

    def test_text(self):
        def strings(name):
            out = set()
            for node in ast.walk(ast.parse(self.read(name))):
                if isinstance(node, ast.JoinedStr):
                    value = "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    value = node.value
                else:
                    continue
                if " " in value.strip() and re.search(r"[A-Za-z]{3}", value) and "\n" not in value:
                    out.add(value.strip())
            return out

        # presentation_ios.py imports TAB_DESCRIPTIONS and label() from presentation.py itself.
        missing = strings("main.py") - strings("main_ios.py")
        self.assertFalse(missing, "Android text missing from main_ios.py")
