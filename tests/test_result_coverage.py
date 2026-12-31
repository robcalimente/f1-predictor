import sys
import unittest
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
from result_coverage import missing_completed_races, official_qatar_backfill
from build_features import build_race_level

OFFICIAL = ROOT / "data" / "official_results" / "qatar_2026.csv"
AS_OF = "2026-12-04T17:45:00Z"
SCHEDULE = pd.DataFrame([
    {"RoundNumber": 21, "EventName": "Las Vegas Grand Prix", "EventFormat": "conventional",
     "Session5": "Race", "Session5DateUtc": "2026-11-22T04:00:00Z"},
    {"RoundNumber": 22, "EventName": "Qatar Grand Prix", "EventFormat": "conventional",
     "Session5": "Race", "Session5DateUtc": "2026-11-29T16:00:00Z"},
    {"RoundNumber": 23, "EventName": "Abu Dhabi Grand Prix", "EventFormat": "conventional",
     "Session5": "Race", "Session5DateUtc": "2026-12-06T13:00:00Z"},
])


class ResultCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = pd.read_parquet(ROOT / "data" / "raw" / "results_2026.parquet")
        # Reproduce the failure even after a corrected raw snapshot is committed.
        cls.raw = raw.loc[~((raw["round"] == 22) & (raw["session"] == "race")) & raw["round"].ne(23)].copy()

    def test_qualifying_only_fails_coverage(self):
        self.assertEqual(missing_completed_races(self.raw, SCHEDULE, AS_OF), ["R22 Qatar Grand Prix"])

    def test_official_backfill_preserves_grain_and_advances_coverage(self):
        fixed = official_qatar_backfill(self.raw, OFFICIAL)
        qatar = fixed.loc[fixed["round"].eq(22) & fixed["session"].eq("race")]
        self.assertEqual(qatar["driver"].nunique(), len(qatar))
        self.assertEqual(len(qatar), 22)
        self.assertEqual(qatar["points"].sum(), 101)
        self.assertEqual(qatar["finish_position"].isna().sum(), 3)
        self.assertEqual(qatar.loc[qatar["finish_position"].eq(1), "driver"].tolist(), ["ANT"])
        self.assertEqual(missing_completed_races(fixed, SCHEDULE, AS_OF), [])
        self.assertEqual(missing_completed_races(fixed, SCHEDULE, "2026-12-07T09:00:00Z"),
                         ["R23 Abu Dhabi Grand Prix"])
        features = build_race_level(fixed)
        self.assertEqual(features.loc[features["round"].eq(22), "driver"].nunique(), 22)
        pd.testing.assert_frame_equal(official_qatar_backfill(fixed, OFFICIAL), fixed)

    def test_placeholder_rows_do_not_count(self):
        placeholder = self.raw.copy()
        mask = placeholder["round"].eq(22)
        placeholder.loc[mask, "session"] = "race"
        placeholder.loc[mask, "finish_position"] = float("nan")
        self.assertEqual(missing_completed_races(placeholder, SCHEDULE, AS_OF), ["R22 Qatar Grand Prix"])
