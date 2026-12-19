"""Tests for the iOS entry point (src/main_ios.py) and its design (presentation_ios.py)."""
import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import AsyncMock, Mock, patch

import flet as ft

import main_ios
from analysis import TABS


def build(platform=ft.PagePlatform.IOS, cache_dir=None):
    page = Mock(spec=ft.Page)
    page.platform = platform
    page.web = False
    page.width, page.height = 390, 844
    storage = Mock()
    storage.get_application_cache_directory = AsyncMock(return_value=str(cache_dir or "."))
    with patch.object(main_ios.ft, "StoragePaths", return_value=storage), \
            patch.object(main_ios.ft, "HapticFeedback", return_value=Mock()):
        main_ios.main(page)
    workspace = page.add.call_args.args[0].content.content
    return page, workspace


def walk(control):
    """Yield a control and everything inside it."""
    yield control
    children = []
    for name in ("content", "controls"):
        value = getattr(control, name, None)
        if isinstance(value, ft.Control):
            children.append(value)
        elif isinstance(value, list):
            children.extend(item for item in value if isinstance(item, ft.Control))
    for child in children:
        yield from walk(child)


def find(root, predicate):
    return [control for control in walk(root) if predicate(control)]


def labelled(root, kind, value):
    return next(c for c in walk(root) if isinstance(c, kind) and c.content == value)


class IOSAppTests(TestCase):
    def test_home_offers_both_workflows(self):
        _, workspace = build()
        rows = find(workspace, lambda c: isinstance(c, ft.Container) and c.data in {"Sell 2 Ship", "Other/s"})
        self.assertEqual([row.data for row in rows], ["Sell 2 Ship", "Other/s"])
        self.assertTrue(all(row.on_click for row in rows))
        self.assertEqual(len(main_ios.CATALOGUE), 37)

    def test_adaptive_controls_enabled(self):
        page, _ = build()
        self.assertTrue(page.adaptive)

    def test_primary_actions_are_filled_ios_buttons(self):
        _, workspace = build()
        filled = {c.content for c in find(workspace, lambda c: isinstance(c, ft.CupertinoFilledButton))}
        self.assertEqual(filled, {"Choose CSV or XLSX", "Run analysis"})

    def test_preloaded_key_hides_connect_badge(self):
        for key, visible in (("sk-demo_" + "a" * 40, False), ("", True)):
            with self.subTest(preloaded=bool(key)), TemporaryDirectory() as cache, \
                    patch.dict("os.environ", {"SRIYA_PROVIDER_API_KEY": key}):
                page, workspace = build(cache_dir=cache)
                badge = workspace.controls[0].content.controls[2]
                self.assertFalse(badge.visible)  # hidden until the key source is known
                asyncio.run(page.run_task.call_args.args[0]())  # load_connection
                self.assertEqual(badge.visible, visible)

    def test_connection_saves_key_outside_backups_and_removes_it(self):
        with TemporaryDirectory() as cache, patch.dict("os.environ", {"SRIYA_PROVIDER_API_KEY": ""}):
            page, workspace = build(cache_dir=cache)
            badge = workspace.controls[0].content.controls[2]
            badge.on_click(None)
            dialog = page.show_dialog.call_args.args[0]
            field = dialog.content.controls[1]
            remove, _, save = dialog.actions

            field.value = "not a key!"
            asyncio.run(save.on_click(None))
            self.assertFalse((Path(cache) / "sriya-provider-key").exists())
            self.assertTrue(dialog.content.controls[2].value)

            field.value = "sk-test_" + "a" * 40
            asyncio.run(save.on_click(None))
            saved = Path(cache) / "sriya-provider-key"
            self.assertEqual(saved.read_text(encoding="utf-8"), "sk-test_" + "a" * 40)
            self.assertEqual(badge.content.controls[1].value, "Agent on")

            asyncio.run(remove.on_click(None))
            self.assertFalse(saved.exists())
            self.assertEqual(badge.content.controls[1].value, "Connect")

    @skipUnless(os.environ.get("SRIYA_TEST_SHELL") == "1", "requires the bundled shell")
    def test_sell_2_ship_flow_end_to_end(self):
        """Drive the redesigned screens like a user: workflow, sample data, run, every tab."""
        with patch.dict("os.environ", {"SRIYA_PROVIDER_API_KEY": ""}):
            page, workspace = build()
        sell = find(workspace, lambda c: isinstance(c, ft.Container) and c.data == "Sell 2 Ship")[0]
        sell.on_click(SimpleNamespace(control=sell))
        labelled(workspace, ft.TextButton, "Try sample data").on_click(None)
        run = labelled(workspace, ft.CupertinoFilledButton, "Run analysis")
        self.assertFalse(run.disabled)
        asyncio.run(run.on_click(None))

        timeline = workspace.controls[1]
        output = timeline.controls[-1]
        self.assertTrue(output.controls, timeline.controls[-2].value)  # status explains a failure
        tabs = output.controls[1].controls
        self.assertEqual([tab.content.value for tab in tabs], list(TABS))
        body = output.controls[-1]
        for index, tab in enumerate(tabs):
            with self.subTest(tab=TABS[index]):
                tab.on_click(None)
                self.assertEqual(tab.content.color, "#FFFFFF")  # selected style
                self.assertIsInstance(body.controls[0], ft.Container)

    @skipUnless(os.environ.get("SRIYA_TEST_SHELL") == "1", "requires the bundled shell")
    def test_other_flow_with_suggestion_chips(self):
        """Other/s: pick a suggested target chip, then the Increase chip, which runs the analysis."""
        with patch.dict("os.environ", {"SRIYA_PROVIDER_API_KEY": ""}):
            page, workspace = build()
        other = find(workspace, lambda c: isinstance(c, ft.Container) and c.data == "Other/s")[0]
        other.on_click(SimpleNamespace(control=other))
        labelled(workspace, ft.TextButton, "Try sample data").on_click(None)

        def chips():
            return find(workspace, lambda c: isinstance(c, ft.Container) and isinstance(c.data, str)
                        and c.data not in {"Sell 2 Ship", "Other/s"} and c.on_click)

        target_chip = chips()[0]
        target_chip.on_click(SimpleNamespace(control=target_chip))
        increase = next(c for c in chips() if c.data == "Increase")
        asyncio.run(increase.on_click(SimpleNamespace(control=increase)))

        output = workspace.controls[1].controls[-1]
        self.assertTrue(output.controls, workspace.controls[1].controls[-2].value)
        self.assertEqual([t.content.value for t in output.controls[1].controls], list(TABS))
