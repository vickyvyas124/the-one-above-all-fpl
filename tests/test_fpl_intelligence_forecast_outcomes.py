from __future__ import annotations

import math
import unittest

from fpl_intelligence.forecast_outcomes import find_forecast_outcome


class ForecastOutcomeLinkTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = {
            "season": "2026/2027", "gameweek": 9, "player_id": 501,
            "model_version": "v3.0", "forecast_created_utc": "2026-10-24T10:00:00+00:00",
            "projection_model": 5.2, "actual_points": 0,
        }
        self.key = {
            "season": "2026/2027", "gameweek": 9, "fpl_player_id": 501,
            "model_version": "v3.0", "deadline_utc": "2026-10-24T16:00:00+00:00",
        }

    def test_matches_exact_snapshot_and_keeps_zero_actual_as_real_outcome(self):
        result = find_forecast_outcome([self.snapshot], **self.key)
        self.assertEqual(result.status, "OUTCOME_RECORDED")
        self.assertEqual(result.forecast_points, 5.2)
        self.assertEqual(result.actual_points, 0.0)

    def test_missing_outcome_stays_pending_without_zero_filling(self):
        row = {**self.snapshot, "actual_points": math.nan}
        result = find_forecast_outcome([row], **self.key)
        self.assertEqual(result.status, "AWAITING_OUTCOME")
        self.assertIsNone(result.actual_points)

    def test_exact_key_must_be_unique_and_pre_deadline(self):
        self.assertEqual(find_forecast_outcome([], **self.key).status, "NO_MATCHING_SNAPSHOT")
        self.assertEqual(
            find_forecast_outcome([self.snapshot, dict(self.snapshot)], **self.key).status,
            "AMBIGUOUS_SNAPSHOT",
        )
        late = {**self.snapshot, "forecast_created_utc": "2026-10-24T16:00:01+00:00"}
        self.assertEqual(find_forecast_outcome([late], **self.key).status, "SNAPSHOT_NOT_PREDEADLINE")
        at_deadline = {**self.snapshot, "forecast_created_utc": self.key["deadline_utc"]}
        self.assertEqual(find_forecast_outcome([at_deadline], **self.key).status, "SNAPSHOT_NOT_PREDEADLINE")

    def test_invalid_prediction_or_outcome_is_not_reported_as_a_result(self):
        invalid_forecast = {**self.snapshot, "projection_model": "unknown"}
        invalid_actual = {**self.snapshot, "actual_points": float("inf")}
        self.assertEqual(find_forecast_outcome([invalid_forecast], **self.key).status, "INVALID_FORECAST")
        self.assertEqual(find_forecast_outcome([invalid_actual], **self.key).status, "INVALID_OUTCOME")

    def test_bad_ids_or_deadline_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "positive exact integer"):
            find_forecast_outcome([self.snapshot], **{**self.key, "fpl_player_id": True})
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            find_forecast_outcome([self.snapshot], **{**self.key, "deadline_utc": "2026-10-24T16:00:00"})


if __name__ == "__main__":
    unittest.main()
