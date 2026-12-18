"""Tests for the iOS entry point (src/main_ios.py)."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import AsyncMock, Mock, patch

import flet as ft

import main_ios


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


class IOSAppTests(TestCase):
    def test_home_matches_android(self):
        _, workspace = build()
        cards = workspace.controls[1].controls[2].controls
        self.assertEqual([card.content.controls[-1].content for card in cards], ["Sell 2 Ship", "Other/s"])
        self.assertEqual(len(main_ios.CATALOGUE), 37)

    def test_adaptive_controls_enabled(self):
        page, _ = build()
        self.assertTrue(page.adaptive)

    def test_primary_actions_are_filled_ios_buttons(self):
        _, workspace = build()
        timeline = workspace.controls[1]
        cards = timeline.controls[2].controls
        for card in cards:
            self.assertIsInstance(card.content.controls[-1], ft.CupertinoFilledButton)
        form_panel = timeline.controls[3].controls[1].content
        filled = [c for c in form_panel.controls if isinstance(c, ft.CupertinoFilledButton)]
        self.assertEqual([button.content for button in filled], ["Run analysis"])
        upload_row = form_panel.controls[3].content.controls[1]
        self.assertIsInstance(upload_row.controls[0], ft.CupertinoFilledButton)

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
