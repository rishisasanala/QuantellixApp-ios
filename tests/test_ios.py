"""Tests for the iOS app (src/main_ios.py, src/presentation_ios.py).

They check the iOS workflows end to end and that every result tab shows the
same values and text as the Android app.

They never call the live SriyaAI services: every network call is blocked, and
the sign-in and credit replies are fakes, so no license is created, no credit
is spent and Stripe is never opened.
"""
import ast
import asyncio
import dataclasses
import json
import os
import re
from datetime import date, datetime, time, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import AsyncMock, Mock, patch

import flet as ft

import credits
import license_login
import main_ios
import presentation
import presentation_ios
from analysis import CATALOGUE, TABS, run_other, run_sell
from sample_data import delivery_sample

SHELL = os.environ.get("SRIYA_TEST_SHELL") == "1"
TIMELINE = 2  # workspace: brand, credit bar, timeline, account screens, chat bar
EMAIL, KEY = "tester@example.com", "SRAI-TEST-1234-ABCD"
NO_NETWORK = []
TEMP_FOLDERS = []


def setUpModule():
    # Any request to the license or credit service fails the test.
    for module in (credits, license_login):  # both open connections through verified_https
        guard = patch.object(module, "verified_opener", side_effect=AssertionError("network call in a test"))
        guard.start()
        NO_NETWORK.append(guard)


def tearDownModule():
    for guard in NO_NETWORK:
        guard.stop()
    for folder in TEMP_FOLDERS:
        folder.cleanup()


def build(platform=ft.PagePlatform.IOS, cache_dir=None, module=main_ios, folder=None):
    """Start the app on a fake page. Its private files go to a temporary folder."""
    page = Mock(spec=ft.Page)
    page.platform = platform
    page.web = False
    page.width, page.height = 390, 844
    page.views = [Mock()]
    if folder is None:
        TEMP_FOLDERS.append(TemporaryDirectory(ignore_cleanup_errors=True))
        folder = TEMP_FOLDERS[-1].name
    page.folder = Path(folder)
    storage = Mock()
    storage.get_application_cache_directory = AsyncMock(return_value=str(cache_dir or page.folder / "cache"))
    storage.get_application_support_directory = AsyncMock(return_value=str(page.folder / "support"))
    with patch.object(module.ft, "StoragePaths", return_value=storage), \
            patch.object(module.ft, "HapticFeedback", return_value=Mock()):
        module.main(page)
    workspace = page.add.call_args.args[0].content.content
    return page, workspace


def scheduled(page, name):
    """The last task the app handed to page.run_task with this name."""
    return next(call.args for call in reversed(page.run_task.call_args_list)
                if getattr(call.args[0], "__name__", "") == name)


def run_scheduled(page, name):
    function, *args = scheduled(page, name)
    asyncio.run(function(*args))


def login_screen(page):
    return page.add.call_args.args[1]


def sign_in(page, email=EMAIL, key=KEY):
    """Sign in on the app's sign-in screen, with the license check faked."""
    screen = login_screen(page)
    field = lambda label: next(c for c in walk(screen) if isinstance(c, ft.TextField) and c.label == label)
    field("Email address").value = email
    field("License key").value = key
    button = next(c for c in walk(screen) if isinstance(c, ft.Button) and c.content == "Sign In")
    with patch.object(license_login, "verify_license") as verify:
        asyncio.run(button.on_click(None))
    return verify


def balance(available):
    return {"ok": True, "available": available}


LEDGER = {
    "ok": True, "available": 4, "used_total": 1,
    "lots": [{"pack_qty": 5, "remaining": 4, "purchased_at": "2026-12-01T10:00:00+00:00",
              "expires_at": "2026-12-31T10:00:00+00:00"}],
    "used": [{"run_id": "r1", "solution_name": "reduce_delivery_lead_time", "solution_code": "E4",
              "consumed_at": "2026-12-02T09:30:00+00:00", "report_ref": "ref-1"}],
}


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
        elif isinstance(item, (ft.Checkbox, ft.Radio)) and isinstance(item.label, str) and item.label:
            strings.append(item.label)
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
        filled = {c.content if isinstance(c.content, str) else c.content.value
                  for c in find(workspace, lambda c: isinstance(c, ft.CupertinoFilledButton))}
        self.assertEqual(filled, {"Choose file", "Run analysis", "Remove", "Sign Out"})
        # Like Android's final version, My Account in the header is a text link.
        self.assertTrue(any(isinstance(c, ft.TextButton) and c.content == "My Account" for c in walk(workspace)))

    def test_no_key_screen_as_on_android(self):
        """Like Android, the key is read in the background; nothing on screen asks for it."""
        for key in ("sk-demo_" + "a" * 40, ""):
            with self.subTest(key_set=bool(key)), TemporaryDirectory() as cache, \
                    patch.dict("os.environ", {"SRIYA_PROVIDER_API_KEY": key, "SRIYA_UI_SCENE": ""}):
                page, workspace = build(cache_dir=cache)
                sign_in(page)
                run_scheduled(page, "load_connection")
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
                timeline_a, timeline_i = android.controls[TIMELINE], ios.controls[TIMELINE]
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
        timeline = workspace.controls[TIMELINE]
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
        sign_in(page)
        sell = find(workspace, lambda c: isinstance(c, ft.Container) and c.data == "Sell 2 Ship")[0]
        sell.on_click(SimpleNamespace(control=sell))
        asyncio.run(labelled(workspace, ft.TextButton, "Try with sample data").on_click(None))

        timeline = workspace.controls[TIMELINE]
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
        with patch.object(main_ios, "fetch_credits", return_value=balance(3)) as fetch, \
                patch.object(main_ios, "consume_credit", return_value=balance(2)) as consume:
            asyncio.run(run.on_click(None))
        shown = shown_text(timeline)
        for done in ("Data Cleaning is Completed", "E4(Reduce Delivery Lead Time) is Completed",
                     "Agentic Summary is Completed",
                     "Your analysis has been completed. Review the results or ask for an explanation of any finding"):
            self.assertIn(done, shown)
        self.assertTrue(output.controls, timeline.controls[-2].value)  # status explains a failure
        # As on Android: the balance is checked first, then one credit is spent for the run.
        fetch.assert_called_once_with((EMAIL, KEY))
        consume.assert_called_once()
        identity, run_id, slug = consume.call_args.args
        self.assertEqual((identity, slug), ((EMAIL, KEY), "reduce_delivery_lead_time"))
        self.assertIn("Credits: 2 remaining", shown_text(workspace.controls[1]))
        # ...and the report is kept on the phone for My Account.
        saved = page.folder / "support" / "sriyaai" / "reports" / sha256(EMAIL.encode()).hexdigest() / f"{run_id}.json"
        self.assertEqual(json.loads(saved.read_text(encoding="utf-8"))["code"], "E4")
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
            android_page, android = build(platform=ft.PagePlatform.ANDROID, module=__import__("main"))
            page, workspace = build()
        sign_in(android_page)
        sign_in(page)
        menu_a, menu = open_other(android), open_other(workspace)
        # Same columns, same order, same "column · Regression/Classification" captions as Android.
        self.assertTrue(menu.options)
        self.assertEqual([(o.key, o.text) for o in menu.options], [(o.key, o.text) for o in menu_a.options])
        self.assertIn("Choose Your Target", shown_text(workspace.controls[TIMELINE]))
        self.assertIn("1 credit per successful analysis", shown_text(workspace.controls[TIMELINE]))

        name = "lead_time_days"
        for dropdown in (menu_a, menu):
            dropdown.value = name
            dropdown.on_select(SimpleNamespace(control=dropdown))
        caption = next(c for c in find(workspace, lambda c: isinstance(c, ft.Text))
                       if c.value and c.value.endswith("Choose an optimization goal."))
        self.assertIn(caption.value, shown_text(android.controls[TIMELINE]))
        self.assertEqual(menu.value, name)

        increase = next(c for c in find(workspace, lambda c: isinstance(c, ft.Container) and c.on_click)
                        if c.data == "Increase")
        with patch.object(main_ios, "fetch_credits", return_value=balance(1)), \
                patch.object(main_ios, "consume_credit", return_value=balance(0)) as consume:
            asyncio.run(increase.on_click(SimpleNamespace(control=increase)))
        # The custom target is solution C1, named as on Android.
        self.assertIn("C1(Improving lead_time_days) is Completed", shown_text(workspace.controls[TIMELINE]))
        consume.assert_called_once()

        output = workspace.controls[TIMELINE].controls[-1]
        self.assertTrue(output.controls, workspace.controls[TIMELINE].controls[-2].value)
        self.assertEqual([t.content.value for t in output.controls[1].controls], list(TABS))


class SignInAndCreditsTests(TestCase):
    """The license sign-in, credits and account screens added to Android, on iOS."""

    def both(self):
        android = build(platform=ft.PagePlatform.ANDROID, module=__import__("main"))
        ios = build()
        return android, ios

    def test_opens_on_androids_sign_in_screen(self):
        (android_page, _), (page, _) = self.both()
        for each in (android_page, page):
            run_scheduled(each, "restore_sign_in")  # nothing saved yet
        app, login = page.add.call_args.args
        self.assertTrue(login.visible)
        self.assertFalse(app.visible)
        # The same screen as Android, word for word, in Android's colors with Material fields.
        self.assertEqual(shown_text(login), shown_text(login_screen(android_page)))
        for words in ("Activate Your License",
                      "Sign in with the email address and license key registered with SriyaAI.",
                      "Sign In", "Create Account / Get a License", "Open Your Account",
                      "Create a free lifetime license with your work email.", "Create Lifetime License",
                      "Your Lifetime Activation Key",
                      "Save this key with your work email. You’ll need both to sign in.",
                      "Copy Key", "Continue to Sign In", "Back to Sign In"):
            self.assertIn(words, shown_text(login))
        self.assertFalse(login.content.adaptive)
        self.assertEqual(login.theme.color_scheme.primary, "#2563EB")
        labels = [c.label for c in walk(login) if isinstance(c, ft.TextField)]
        self.assertEqual(labels, ["Email address", "License key", "Work email"])

    def test_wrong_license_shows_the_servers_message(self):
        page, _ = build()
        screen = login_screen(page)
        for field in (c for c in walk(screen) if isinstance(c, ft.TextField)):
            field.value = "x"
        button = next(c for c in walk(screen) if isinstance(c, ft.Button) and c.content == "Sign In")
        asyncio.run(button.on_click(None))  # "x" is not an email: rejected before any request
        self.assertIn("Enter a valid email address.", shown_text(screen))
        self.assertFalse(page.add.call_args.args[0].visible)

    def test_sign_in_is_remembered_until_sign_out(self):
        page, workspace = build()
        verify = sign_in(page)
        verify.assert_called_once_with(EMAIL, KEY)
        app, login = page.add.call_args.args
        self.assertTrue(app.visible)
        self.assertFalse(login.visible)
        # As on Android, the sign-in is kept in the app's private folder (iOS: Application Support).
        session = page.folder / "support" / "sriyaai" / "verified-license.json"
        self.assertEqual(json.loads(session.read_text(encoding="utf-8")), [EMAIL, KEY])

        again, _ = build(folder=page.folder)
        run_scheduled(again, "restore_sign_in")
        self.assertTrue(again.add.call_args.args[0].visible)
        self.assertFalse(again.add.call_args.args[1].visible)

        sign_out = next(c for c in walk(workspace) if isinstance(c, ft.CupertinoFilledButton)
                        and getattr(c.content, "value", None) == "Sign Out")
        self.assertEqual(sign_out.bgcolor, "#B91C1C")  # Android's red
        asyncio.run(sign_out.on_click(SimpleNamespace(control=sign_out)))
        self.assertFalse(session.exists())
        self.assertFalse(app.visible)
        self.assertTrue(login.visible)

    def test_no_credit_means_no_analysis(self):
        page, workspace = build()
        sign_in(page)
        sell = find(workspace, lambda c: isinstance(c, ft.Container) and c.data == "Sell 2 Ship")[0]
        sell.on_click(SimpleNamespace(control=sell))
        asyncio.run(labelled(workspace, ft.TextButton, "Try with sample data").on_click(None))
        stage = find(workspace, lambda c: isinstance(c, ft.Dropdown) and c.label == "Choose A Module")[0]
        stage.value = next(row["category_label"] for row in CATALOGUE if row["badge"] == "E4")
        stage.on_select(SimpleNamespace(control=stage))
        solution = find(workspace, lambda c: isinstance(c, ft.Dropdown) and c.hint_text == "Select A Solution")[0]
        # Each solution in the menu, and the Solution heading, carry Android's "1 credit" badge.
        self.assertTrue(all("1 credit" in shown_text(option.content) for option in solution.options))
        solution.value = "E4"
        solution.on_select(SimpleNamespace(control=solution))
        with patch.object(main_ios, "fetch_credits", return_value=balance(0)), \
                patch.object(main_ios, "consume_credit") as consume, \
                patch.object(main_ios, "run_sell") as engine:
            asyncio.run(labelled(workspace, ft.CupertinoFilledButton, "Run analysis").on_click(None))
        engine.assert_not_called()
        consume.assert_not_called()
        self.assertIn("You need one available credit to run this analysis.", shown_text(workspace.controls[TIMELINE]))
        self.assertIn("Credits: 0 remaining", shown_text(workspace.controls[1]))

    def test_saved_run_opens_with_androids_header_and_tabs(self):
        """View Solution opens one saved run: a header, the result tabs, then the tab body."""
        archive = {"solution_code": "E4", "report": {
            "solution_name": "reduce_delivery_lead_time", "target_display": "Lead Time", "kpi_unit": "days",
            "direction": "Decrease", "baseline_kpi": 10.6, "optimized_kpi": 8.5,
            "metrics": {"mae": 1.2, "rmse": 1.6, "r2": 0.81}, "task_type": "regression",
            "recommended_action": {"action": "Shift volume to Partner B"},
        }}
        (android_page, android), (page, ios) = self.both()
        shown = {}
        for each_page, workspace, module in ((android_page, android, __import__("main")), (page, ios, main_ios)):
            sign_in(each_page)

            def tap(choose, saved=archive):
                fetch = patch.object(module, "fetch_saved_report",
                                     **({"side_effect": saved} if isinstance(saved, Exception) else {"return_value": saved}))
                with patch.object(module, "fetch_credits", return_value=balance(4)), \
                        patch.object(module, "fetch_credit_ledger", return_value=json.loads(json.dumps(LEDGER))), fetch:
                    control = next(c for c in walk(workspace) if getattr(c, "on_click", None) and choose(c))
                    asyncio.run(control.on_click(SimpleNamespace(control=control)))
                return shown_text(workspace.controls[3])

            def text_is(word):
                return lambda c: word in (getattr(c, "content", None), getattr(getattr(c, "content", None), "value", None))

            tap(text_is("My Account"))
            report = tap(text_is("View Solution"))
            chips = [c.label.value for c in walk(workspace.controls[3]) if isinstance(c, ft.Chip)]
            failed = tap(lambda c: getattr(c.on_click, "__name__", "") == "account_back") and \
                tap(text_is("View Solution"), ValueError("This archived section is no longer available on Sell-2-Ship."))
            back = tap(lambda c: getattr(c.on_click, "__name__", "") == "account_back")
            shown[module.__name__] = (report, chips, failed, back)
        self.assertEqual(shown["main_ios"][:3], shown["main"][:3])
        report, chips, failed, back = shown["main_ios"]
        self.assertEqual(report[:2], ["E4 · Reduce Delivery Lead Time", report[1]])
        self.assertEqual(chips, list(main_ios.TABS))
        self.assertNotIn("Agentic Action Console", report)
        self.assertIn("This archived section is no longer available on Sell-2-Ship.", failed)
        self.assertIn("Try Again", failed)
        self.assertIn("Your Dashboards (History)", back)  # Back returns to My Account

    def test_history_date_filter_and_titles_match_android(self):
        """From / To filter the history, as on Android; Clear Filter shows every run again."""
        (android_page, android), (page, ios) = self.both()
        shown = {}
        for each_page, workspace, module in ((android_page, android, __import__("main")), (page, ios, main_ios)):
            sign_in(each_page)

            def tap(choose):
                with patch.object(module, "fetch_credits", return_value=balance(4)), \
                        patch.object(module, "fetch_credit_ledger", return_value=json.loads(json.dumps(LEDGER))), \
                        patch.object(module, "fetch_saved_report", side_effect=ValueError("offline")):
                    control = next(c for c in walk(workspace) if getattr(c, "on_click", None) and choose(c))
                    result = control.on_click(SimpleNamespace(control=control))
                    if asyncio.iscoroutine(result):
                        asyncio.run(result)
                return shown_text(workspace.controls[3])

            def text_is(word):
                return lambda c: word in (getattr(c, "content", None), getattr(getattr(c, "content", None), "value", None))

            tap(text_is("My Account"))
            tap(text_is("From"))
            picker = each_page.show_dialog.call_args.args[0]
            self.assertIsInstance(picker, ft.DatePicker)
            # The picker reports the tapped day as local midnight in UTC (in India: 18:30 the
            # day before). The filter must still use 3 Dec. The only run is on 2 Dec.
            picker.value = datetime.combine(date(2026, 12, 3), time.min).astimezone(timezone.utc)
            picker.on_change(SimpleNamespace(control=picker))
            after = shown_text(workspace.controls[3])
            cleared = tap(text_is("Clear Filter"))
            shown[module.__name__] = (after, cleared)
        self.assertEqual(shown["main_ios"], shown["main"])
        after, cleared = shown["main_ios"]
        self.assertIn("From · 03 Dec 2026", after)
        self.assertIn("No runs in this date range.", after)
        self.assertNotIn("View Solution", after)
        self.assertIn("View Solution", cleared)
        self.assertIn("From", cleared)

    def test_picked_day_matches_android(self):
        android = __import__("main")
        for day in (date(2026, 12, 3), date(2026, 1, 1), date(2026, 12, 31)):
            sent = datetime.combine(day, time.min).astimezone(timezone.utc)
            self.assertEqual(main_ios.picked_day(sent), day)
            self.assertEqual(main_ios.picked_day(sent), android.picked_day(sent))

    def test_metric_tiles_never_overflow(self):
        """As on Android: no fixed tile height and the whole value at 15 pt, so tiles grow."""
        long_value = "Reducing Scheduled Shipping Days"
        grid = presentation_ios.metric_grid({"solution": long_value,
                                             "target": "Scheduled_shipping_days", "rows": 240})
        android = presentation.metric_grid({"solution": long_value,
                                            "target": "Scheduled_shipping_days", "rows": 240})
        for tile, twin in zip(grid.controls, android.controls):
            self.assertIsNone(tile.height)
            self.assertEqual(tile.height, twin.height)
            value = tile.content.controls[2]
            android_value = twin.content.controls[1]
            self.assertEqual((value.size, value.max_lines), (android_value.size, android_value.max_lines))
            self.assertEqual(value.value, android_value.value)
        self.assertIn(long_value, shown_text(grid))

    def test_score_labels_match_android(self):
        payloads = {
            "G1": {"target": "Gross margin (gross_margin_pct)", "current_sxi": 61.2, "target_sxi": 74.5,
                   "Current Gross margin (gross_margin_pct)": "12.5",
                   "Target Gross margin (gross_margin_pct)": "18", "r2": 0.81},
            "G2": {"target": "net_price", "current_sxi": 55, "target_sxi": 70,
                   "Current net_price": "42.10", "Target net_price": "n/a"},
            "C1": {"target": "Scheduled_shipping_days", "current_sxi": 40, "target_sxi": 52,
                   "Current Scheduled_shipping_days": 4.2, "Target Scheduled_shipping_days": 3.1},
        }
        for code, payload in payloads.items():
            with self.subTest(code=code):
                ios_words = shown_text(presentation_ios.result_view("Score", dict(payload), solution_code=code))
                android_words = shown_text(presentation.result_view("Score", dict(payload), solution_code=code))
                for word in android_words:
                    if word != "Score":
                        self.assertIn(word, ios_words)
        g1 = shown_text(presentation_ios.result_view("Score", dict(payloads["G1"]), solution_code="G1"))
        for word in ("Current DXI", "Target DXI", "Current Gross Margin Pct", "12.5%", "18%"):
            self.assertIn(word, g1)
        g2 = shown_text(presentation_ios.result_view("Score", dict(payloads["G2"]), solution_code="G2"))
        for word in ("Current Net Price", "$42.10", "N/A"):
            self.assertIn(word, g2)

    def test_feature_importance_has_no_bars(self):
        view = presentation_ios.result_view("Decision Tree", {
            "png": "", "features": [("Base List Price", 48.3), ("Base Sku Name", 7.4)]})
        self.assertFalse(any(isinstance(c, ft.ProgressBar) for c in walk(view)))
        words = shown_text(view)
        for word in ("Feature Importance - Top 5 Drivers", "Base List Price", "48.3%", "Base Sku Name", "7.4%"):
            self.assertIn(word, words)

    def test_run_titles_match_android(self):
        android = __import__("main")
        for args in (("C1", "Other use cases", "Decrease", "lead_time_days"),
                     ("C1", "improve on time rate"), ("C1", "Other use cases"),
                     ("E4", "reduce_delivery_lead_time", "Decrease", "x")):
            with self.subTest(args=args):
                self.assertEqual(main_ios.history_solution_title(*args), android.history_solution_title(*args))
        self.assertEqual(main_ios.history_solution_title("C1", "Other use cases", "Decrease", "lead_time_days"),
                         "Reducing lead time days")
        self.assertEqual(main_ios.history_solution_title("C1", "Other use cases"), "Target unavailable")
        report = {"solution_name": "Other use cases", "baseline_kpi": 10, "optimized_kpi": 8, "target_display": "Lead Time"}
        self.assertEqual(main_ios.archived_solution_title("C1", report), "Reducing Lead Time")

    def test_account_screens_match_android(self):
        (android_page, android), (page, ios) = self.both()
        for each_page, workspace, module in ((android_page, android, __import__("main")), (page, ios, main_ios)):
            sign_in(each_page)
            with patch.object(module, "fetch_credits", return_value=balance(4)):
                run_scheduled(each_page, "refresh_credits")
        self.assertEqual(shown_text(ios.controls[1]), shown_text(android.controls[1]))
        self.assertIn("Credits: 4 remaining", shown_text(ios.controls[1]))
        # My Account sits in the header next to Sign Out, as on Android.
        for workspace in (android, ios):
            self.assertEqual([w for w in shown_text(workspace.controls[0]) if w in {"My Account", "Sign Out"}],
                             ["My Account", "Sign Out"])
        self.assertNotIn("My Account", shown_text(ios.controls[1]))

        def press(workspace, module, choose):
            """Tap a control on the account screens, with the credit service faked."""
            with patch.object(module, "fetch_credits", return_value=balance(4)), \
                    patch.object(module, "fetch_credit_ledger", return_value=json.loads(json.dumps(LEDGER))):
                control = next(c for c in walk(workspace) if getattr(c, "on_click", None) and choose(c))
                asyncio.run(control.on_click(SimpleNamespace(control=control)))
            return shown_text(workspace.controls[3])

        def open_section(workspace, module, button_text=None):
            if button_text is None:
                return press(workspace, module, lambda c: "My Account" in (
                    getattr(c, "content", None), getattr(getattr(c, "content", None), "value", None)))
            on_account_screen = {id(c) for c in walk(workspace.controls[3])}
            return press(workspace, module, lambda c: id(c) in on_account_screen
                         and getattr(c, "content", None) == button_text)

        def back(workspace, module):
            press(workspace, module, lambda c: getattr(c.on_click, "__name__", "") == "account_back")

        expected = {
            None: ["My Account", "Go to Workspace", "Buy Credits", "Credit Ledger", "Login Email", EMAIL,
                   "License Key", "•••• ABCD", "Available Credits", "4", "Earliest Credit Expiry", "2026-12-31",
                   "Your Dashboards (History)", "1 credits used", "From", "To", "Clear Filter",
                   "View Solution"],
            "Credit Ledger": ["Credit Ledger", "4 Available Credits", "By Purchase / Expiry",
                              "Pack of 5 · 4 Remaining", "Purchased: 2026-12-01", "Expires: 2026-12-31",
                              "Used Credits"],
            "Buy Credits": ["Buy Credits", "One credit per solution. Packs expire after 30 days.",
                            "Choose A Credit Pack", "1 credit", "$1,000.00", "One solution run",
                            "10 credits", "$850.00 per credit", "Save 15%",
                            "3 credits · $2,850.00 USD",  # the 3-pack is selected first, as on Android
                            "Credit Terms & Conditions", "Read Credit Terms", "I agree to the Credit Terms",
                            "Continue to Stripe"],
        }
        for section, words in expected.items():
            with self.subTest(section=section or "My Account"):
                android_text = open_section(android, __import__("main"), section)
                ios_text = open_section(ios, main_ios, section)
                self.assertEqual(ios_text, android_text)
                for word in words:
                    self.assertIn(word, ios_text)
                if section is None:  # one button per saved run now; its tabs hold the console
                    self.assertNotIn("Agentic Action Console", ios_text)
                if section == "Buy Credits":
                    stripe = labelled(ios, ft.CupertinoFilledButton, "Continue to Stripe")
                    self.assertTrue(stripe.disabled)  # until the terms are accepted, as on Android
                    terms = next(c for c in walk(ios.controls[3]) if getattr(c, "content", None) == "Read Credit Terms")
                    self.assertEqual(terms.url, "https://sell2ship-render.onrender.com/portal/terms/")  # Android's server
                if section is not None:  # Back returns to My Account
                    back(ios, main_ios)
                    back(android, __import__("main"))
                    self.assertIn("Your Dashboards (History)", shown_text(ios.controls[3]))

        # Go to Workspace returns to the analysis screen.
        open_section(ios, main_ios)
        labelled(ios, ft.CupertinoFilledButton, "Go to Workspace").on_click(None)
        self.assertTrue(ios.controls[TIMELINE].visible)
        self.assertFalse(ios.controls[3].visible)

    def test_ci_scenes_never_reach_the_live_services(self):
        originals = (main_ios.fetch_credits, main_ios.fetch_credit_ledger, main_ios.consume_credit,
                     main_ios.fetch_saved_report)
        try:
            main_ios.use_ci_credits()
            self.assertEqual(main_ios.fetch_credits(None)["available"], 5)
            self.assertEqual(main_ios.consume_credit(None, "run", "slug")["available"], 4)
            ledger = main_ios.fetch_credit_ledger(None)
            self.assertEqual(ledger["used_total"], 1)
            self.assertEqual(ledger["lots"][0]["remaining"], 4)
            with self.assertRaises(ValueError):  # archived reports and title lookups stay offline
                main_ios.fetch_saved_report(None, "ref", "report", timeout=18)
        finally:
            (main_ios.fetch_credits, main_ios.fetch_credit_ledger, main_ios.consume_credit,
             main_ios.fetch_saved_report) = originals
        # A scene launch skips the saved sign-in and never shows a real account.
        with patch.dict("os.environ", {"SRIYA_UI_SCENE": "login"}):
            page, _ = build()
        names = [getattr(call.args[0], "__name__", "") for call in page.run_task.call_args_list]
        self.assertNotIn("restore_sign_in", names)
        self.assertIn("show_scene", names)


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
