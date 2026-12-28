from datetime import date, datetime, time, timezone
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time as clock
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import flet as ft
import pandas as pd

from analysis import MAX_BYTES, TABS, read_dataset, run_other, run_sell
from main import CATALOGUE, main, picked_day
from sample_data import delivery_sample
from presentation import result_view


class AppTests(TestCase):
    def test_picked_day_keeps_the_local_calendar_day(self):
        self.addCleanup(clock.tzset)
        for zone in ("Asia/Kolkata", "America/New_York", "UTC"):
            with self.subTest(zone=zone), patch.dict(os.environ, TZ=zone):
                clock.tzset()
                sent = datetime.combine(date(2026, 12, 28), time.min).astimezone(timezone.utc)
                self.assertEqual(picked_day(sent), date(2026, 12, 28))

    def test_home_choices_and_catalogue(self):
        page = Mock(spec=ft.Page)
        main(page)
        home = page.add.call_args.args[0].content.content
        self.assertEqual(
            [card.content.controls[-1].content for card in home.controls[2].controls[2].controls],
            ["Sell 2 Ship", "Other"],
        )
        self.assertEqual(len(CATALOGUE), 38)

    @skipUnless(os.environ.get("SRIYA_TEST_SHELL") == "1", "requires the bundled shell")
    def test_c1_regression_and_classification(self):
        frame = delivery_sample()
        frame["is_high_delay"] = (frame["lead_time_days"] > 10).map({True: "Yes", False: "No"})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "custom.csv"
            for target, expected in (("lead_time_days", "regression"), ("is_high_delay", "classification")):
                with self.subTest(task=expected):
                    frame.drop(columns="is_high_delay" if expected == "regression" else "lead_time_days").to_csv(path, index=False)
                    result = run_other(path, target, "Decrease")
                    self.assertEqual(tuple(result), TABS)
                    self.assertEqual(result["Score"]["task_type"], expected)
                    self.assertTrue(result["Predictions"]["rows"])
                    self.assertTrue(result["Correlation Chart"]["png"])
                    self.assertTrue(result["Decision Tree"]["png"])
                    self.assertTrue(result["EDA"]["charts"])
                    for tab, payload in result.items():
                        self.assertIsInstance(result_view(tab, payload), ft.Container)

    def test_read_csv_and_xlsx(self):
        frame = pd.DataFrame({"units": [1, 2], "cost": [4, 8]})
        with TemporaryDirectory() as directory:
            csv = Path(directory) / "fixture.csv"
            excel = Path(directory) / "fixture.xlsx"
            frame.to_csv(csv, index=False)
            frame.to_excel(excel, index=False)
            pd.testing.assert_frame_equal(read_dataset(csv), frame, check_dtype=False)
            pd.testing.assert_frame_equal(read_dataset(excel), frame, check_dtype=False)

    def test_desktop_csv_encoding_and_delimiter(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            for encoding, separator in (("cp1252", ";"), ("utf-16", "\t"), ("utf-32", ",")):
                with self.subTest(encoding=encoding):
                    path.write_bytes(f"City{separator}Sales\nCafé{separator}12\nZürich{separator}25\n".encode(encoding))
                    self.assertEqual(read_dataset(path)["City"].tolist(), ["Café", "Zürich"])

    def test_50_mb_upload_boundary(self):
        limit = 50 * 1024 * 1024
        self.assertEqual(MAX_BYTES, limit)
        expected = pd.DataFrame({"units": [1], "cost": [4]})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "boundary.csv"
            from types import SimpleNamespace
            from analysis import _load_shell

            _load_shell()
            with path.open("wb") as output, patch(
                "portal.agents.agent1.ingestion.ingest_files",
                return_value=([SimpleNamespace(df=expected)], {}),
            ) as ingest:
                output.truncate(limit)
                pd.testing.assert_frame_equal(read_dataset(path), expected)
                output.truncate(limit + 1)
                with self.assertRaisesRegex(ValueError, "50 MB"):
                    read_dataset(path)
                ingest.assert_called_once()

    @skipUnless(os.environ.get("SRIYA_TEST_SHELL") == "1", "requires an isolated shell checkout")
    def test_existing_e4_pipeline(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic-e4.csv"
            delivery_sample().to_csv(path, index=False)
            result = run_sell(path, "E4")
        self.assertEqual(tuple(result), TABS)
        self.assertTrue(result["Predictions"]["metrics"])
        console = result["Agentic Summary"]
        self.assertEqual(tuple(console), ("Deep Search", "Interpret", "Reason", "Explore"))
        self.assertTrue(console["Interpret"])
        self.assertEqual(tuple(console["Deep Search"]), ("What", "When", "Where"))
        self.assertNotIn("Validation status", console["Explore"])
