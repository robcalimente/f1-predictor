import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
import build_dashboard as dashboard
import generate_predictions as predictions

SCHEDULE = pd.DataFrame([
    (0, "Pre-season testing", "testing"),
    (22, "Qatar Grand Prix", "conventional"),
    (23, "Abu Dhabi Grand Prix", "conventional"),
    (24, "Cancelled race", "cancelled"),
], columns=["RoundNumber", "EventName", "EventFormat"])
FEATURES = pd.DataFrame([
    (2026, 22, "Qatar Grand Prix", "lusail", "VER", "Max Verstappen"),
    (2026, 23, "Abu Dhabi Grand Prix", "yas_marina", "VER", "Max Verstappen"),
], columns=["season", "round", "event_name", "circuit_key", "driver", "driver_full_name"])
FORECAST = pd.DataFrame([{
    "season": 2026, "round": 23, "event_name": "Abu Dhabi Grand Prix",
    "circuit_key": "yas_marina", "archetype": "medium_hybrid",
    "driver_full_name": "Max Verstappen", "team": "Red Bull Racing",
    "predicted_finish_position_rank": 1, "predicted_quali_rank": 2,
    "predicted_points": 17.5, "predicted_team_points": 25.0,
}])
WALK_FORWARD = pd.DataFrame([
    (2026, 23, "VER", "Red Bull Racing", "medium_hybrid", "finish_position", 2, 3),
], columns=["season", "round", "driver", "team", "archetype", "target", "actual", "prediction"])


class SeasonEndTests(unittest.TestCase):
    def test_normal_forecast_then_complete_season(self):
        with patch.object(predictions.fastf1.Cache, "enable_cache"), patch.object(
            predictions.fastf1, "get_event_schedule", return_value=SCHEDULE
        ), patch.object(predictions, "event_to_circuit_key", return_value="yas_marina"):
            self.assertEqual(predictions.find_next_race(FEATURES.iloc[:1])["round"], 23)
            self.assertIsNone(predictions.find_next_race(FEATURES))

    def test_unavailable_schedule_is_not_completion(self):
        with patch.object(predictions.fastf1.Cache, "enable_cache"), patch.object(
            predictions.fastf1, "get_event_schedule", return_value=SCHEDULE.iloc[:0]
        ):
            with self.assertRaisesRegex(RuntimeError, "No race schedule returned"):
                predictions.find_next_race(FEATURES)

    def test_completed_entry_point_archives_unchanged_and_is_idempotent(self):
        saved_bytes = b"pre-race forecast fixture; do not regenerate"
        with tempfile.TemporaryDirectory() as parent:
            directory = Path(parent)
            current = directory / "next_race_predictions.parquet"
            archived = directory / "last_pre_race_predictions.parquet"
            current.write_bytes(saved_bytes)
            with patch.object(predictions, "PROCESSED_DIR", directory), patch.object(
                predictions.pd, "read_parquet", return_value=FEATURES
            ), patch.object(predictions.fastf1.Cache, "enable_cache"), patch.object(
                predictions.fastf1, "get_event_schedule", return_value=SCHEDULE
            ):
                predictions.main()
                predictions.main()
            self.assertFalse(current.exists())
            self.assertEqual(archived.read_bytes(), saved_bytes)

    def test_dashboard_entry_point_shows_results_first_and_labels_archive(self):
        with tempfile.TemporaryDirectory() as parent:
            directory = Path(parent)
            (directory / "last_pre_race_predictions.parquet").touch()
            (directory / "eval_metrics.json").write_text("{}")
            data = {
                "last_pre_race_predictions.parquet": FORECAST,
                "walk_forward_predictions.parquet": WALK_FORWARD,
                "features.parquet": FEATURES,
            }
            with patch.object(dashboard, "PROCESSED_DIR", directory), patch.object(
                dashboard, "DOCS_DIR", directory / "docs"
            ), patch.object(dashboard.pd, "read_parquet", side_effect=lambda file: data[file.name]), patch.object(
                dashboard, "scatter_figure", return_value=Mock(to_html=Mock(return_value="<div>Plotly fixture</div>"))
            ):
                dashboard.main()
            index = (directory / "docs" / "index.html").read_text()
            self.assertNotIn("<h2>Next race</h2>", index)
            self.assertIn("No upcoming race forecast", index)
            self.assertIn("2026 R23 — Abu Dhabi Grand Prix", index)
            self.assertLess(index.index("Race-by-race history"), index.index("Model track record"))
            self.assertLess(index.index("Race-by-race history"), index.index("Archived pre-race forecast"))
            self.assertIn("not the walk-forward estimates", index)
            self.assertIn("Max Verstappen", index)

    def test_upcoming_page_still_renders_live_forecast(self):
        self.assertIn("<h2>Next race</h2>", dashboard.forecast_html(FORECAST, {}))
        self.assertEqual(dashboard.forecast_html(pd.DataFrame(), {}, archived=True), "")


if __name__ == "__main__":
    unittest.main()
