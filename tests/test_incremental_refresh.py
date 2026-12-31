import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/pipeline"))
import pull_data as pull
import generate_predictions as predictions
import season_schedule as calendar


class IncrementalRefreshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_parquet(ROOT / "data/raw/results_2026.parquet")
        cls.calendar = calendar.normalize(pd.read_csv(ROOT / "data/season_schedules/2026.csv"))
        # Fixture round has valid race/qualifying IDs and statuses but no need
        # for actual R23 data to run tests in a fresh checkout.
        cls.missing = cls.raw.loc[cls.raw["round"].eq(21)].copy()
        cls.missing["round"] = 23
        cls.raw_before = cls.raw.loc[cls.raw["round"].ne(23)].copy()
        cls.calendar27 = calendar.normalize(pd.read_csv(ROOT / "data/season_schedules/2027.csv"))

    def test_fetch_only_missing_round_and_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results_2026.parquet"
            self.raw_before.to_parquet(path, index=False)
            with patch.object(pull, "RAW_DIR", Path(temp)), patch.object(
                pull, "pull_season", return_value=self.missing
            ) as fetch:
                self.assertTrue(pull.update_season(2026, self.calendar, "2026-12-31T09:00:00Z"))
                self.assertEqual(fetch.call_args.args[1]["RoundNumber"].tolist(), [23])
                self.assertFalse(pull.update_season(2026, self.calendar, "2026-12-31T09:00:00Z"))
                self.assertEqual(fetch.call_count, 1)
            updated = pd.read_parquet(path)
            pd.testing.assert_frame_equal(updated.loc[updated["round"].ne(23)].reset_index(drop=True), self.raw_before.reset_index(drop=True), check_dtype=False)
            self.assertEqual(pull.complete_rounds(updated), set(range(1, 24)))

    def test_partial_data_preserves_existing_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results_2026.parquet"
            self.raw_before.to_parquet(path, index=False)
            before = path.read_bytes()
            with patch.object(pull, "RAW_DIR", Path(temp)), patch.object(
                pull, "pull_season", return_value=self.missing.iloc[:-1]
            ):
                with self.assertRaisesRegex(RuntimeError, "incomplete results"):
                    pull.update_season(2026, self.calendar, "2026-12-31T09:00:00Z")
            self.assertEqual(path.read_bytes(), before)

    def test_offseason_has_no_ingestion_or_rebuild(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(pull, "RAW_DIR", Path(temp)), patch.object(
                pull, "PROCESSED_DIR", Path(temp)
            ), patch.object(pull, "pull_season") as fetch:
                self.assertFalse(pull.update_season(2027, self.calendar27, "2027-01-07T09:00:00Z"))
                self.assertFalse(pull.workflow_needed(False, self.calendar27, "2027-01-07T09:00:00Z"))
                self.assertTrue(pull.workflow_needed(False, self.calendar27, "2027-03-11T09:00:00Z"))
                fetch.assert_not_called()
                self.assertFalse((Path(temp) / "results_2027.parquet").exists())

    def test_opener_uses_2027_grid_and_calendar_fallback(self):
        with patch.object(calendar.fastf1, "get_event_schedule", return_value=pd.DataFrame()):
            schedule = calendar.get_schedule(2027)
        self.assertEqual(len(schedule), 24)
        self.assertEqual(schedule["EventFormat"].eq("sprint").sum(), 10)
        got = predictions.find_next_race(self.raw_before, "2027-03-11T09:00:00Z", schedule)
        self.assertEqual((got["season"], got["round"], got["circuit_key"], got["is_sprint_weekend"]), (2027, 1, "sakhir", True))
        grid = predictions.current_grid(self.raw_before, 2027)
        self.assertEqual(grid["driver"].nunique(), 22)
        self.assertEqual(grid["team"].nunique(), 11)
        self.assertIsNone(predictions.find_next_race(self.raw_before, "2027-03-13T17:00:00Z", schedule))


if __name__ == "__main__":
    unittest.main()
