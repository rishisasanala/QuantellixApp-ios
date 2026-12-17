import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import flet as ft
import pandas as pd

from analysis import MAX_BYTES, TABS, read_dataset, run_other, run_sell
from main import CATALOGUE, main
from sample_data import delivery_sample
from presentation import result_view


class AppTests(TestCase):
    def test_home_choices_and_catalogue(self):
        page = Mock(spec=ft.Page)
        main(page)
        home = page.add.call_args.args[0].content.content
        self.assertEqual(
            [card.content.controls[-1].content for card in home.controls[1].controls[2].controls],
            ["Sell 2 Ship", "Other/s"],
        )
        self.assertEqual(len(CATALOGUE), 37)

    @skipUnless(os.environ.get("SRIYA_TEST_SHELL") == "1", "requires the bundled shell")
    def test_c1_regression_and_classification(self):
        frame = delivery_sample()
        frame["is_high_delay"] = (frame["lead_time_days"] > 10).astype(int)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "custom.csv"
            for target, expected in (("lead_time_days", "regression"), ("is_high_delay", "classification")):
                with self.subTest(task=expected):
                    frame.drop(columns="is_high_delay" if expected == "regression" else "lead_time_days").to_csv(path, index=False)
                    result = run_other(path, target, "Decrease")
                    self.assertEqual(tuple(result), TABS)
                    self.assertEqual(result["Score"]["task_type"], expected)
                    self.assertTrue(result["Predictions"]["rows"])
                    self.assertTrue(result["Correlate"]["png"])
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
            pd.testing.assert_frame_equal(read_dataset(csv), frame)
            pd.testing.assert_frame_equal(read_dataset(excel), frame)

    def test_50_mb_upload_boundary(self):
        limit = 50 * 1024 * 1024
        self.assertEqual(MAX_BYTES, limit)
        expected = pd.DataFrame({"units": [1], "cost": [4]})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "boundary.csv"
            with path.open("wb") as output, patch("analysis.pd.read_csv", return_value=expected) as parse:
                output.truncate(limit)
                pd.testing.assert_frame_equal(read_dataset(path), expected)
                parse.assert_called_once()
                output.truncate(limit + 1)
                with self.assertRaisesRegex(ValueError, "50 MB"):
                    read_dataset(path)
                parse.assert_called_once()

    @skipUnless(os.environ.get("SRIYA_TEST_SHELL") == "1", "requires an isolated shell checkout")
    def test_existing_e4_pipeline(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic-e4.csv"
            delivery_sample().to_csv(path, index=False)
            result = run_sell(path, "E4")
        self.assertEqual(tuple(result), TABS)
        self.assertTrue(result["Predictions"]["metrics"])
        self.assertTrue(result["Agentic"]["anomaly_audit"])
        self.assertTrue(result["Agentic"]["drivers"])
        self.assertTrue(result["Agentic"]["scenarios"])
        self.assertIn("overall_status", result["Agentic"]["qa"])
