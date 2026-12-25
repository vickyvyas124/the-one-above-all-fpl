import unittest
from datetime import datetime, timezone

from fpl_squad_freshness import (
    FPL_HAS_NOT_PUBLISHED_CHANGE,
    MANAGER_CONFIRMED_PROVISIONAL,
    MANUAL_CONFIRMATION_NEEDED,
    OFFICIAL_PICKS_VERIFIED,
    RECONSTRUCTED_FROM_PUBLIC_TRANSFERS,
    choose_squad_status,
    manager_refresh_interval,
    should_refresh,
    squad_diff,
)


class SquadFreshnessTests(unittest.TestCase):
    def test_refresh_decision_handles_early_timer_tick_without_skipping_a_cycle(self):
        self.assertFalse(should_refresh(10_000, None, 600))
        self.assertFalse(should_refresh(10_594, 10_000, 600, tolerance_seconds=5))
        self.assertTrue(should_refresh(10_595, 10_000, 600, tolerance_seconds=5))
        self.assertFalse(should_refresh(10_000, 10_100, 600))
        self.assertFalse(should_refresh(float("nan"), 10_000, 600))

    def test_refresh_interval_tightens_only_inside_one_day_before_deadline(self):
        now = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)
        self.assertEqual(manager_refresh_interval("2026-12-27T11:59:00Z", now), 600)
        self.assertEqual(manager_refresh_interval("2026-12-27T12:00:00Z", now), 600)
        self.assertEqual(manager_refresh_interval("2026-12-27T12:00:01Z", now), 3600)
        self.assertEqual(manager_refresh_interval("not-a-date", now), 3600)
        self.assertEqual(manager_refresh_interval(None, now), 3600)

    def test_each_public_squad_state_has_a_safe_next_action(self):
        scenarios = (
            ({"target_verified": True, "transfers_reconstructed": False,
              "needs_confirmation": False, "user_reported_change": False,
              "public_target_transfer_seen": False}, OFFICIAL_PICKS_VERIFIED),
            ({"target_verified": False, "transfers_reconstructed": True,
              "needs_confirmation": False, "user_reported_change": False,
              "public_target_transfer_seen": True}, RECONSTRUCTED_FROM_PUBLIC_TRANSFERS),
            ({"target_verified": False, "transfers_reconstructed": False,
              "needs_confirmation": True, "user_reported_change": False,
              "public_target_transfer_seen": False}, MANUAL_CONFIRMATION_NEEDED),
            ({"target_verified": False, "transfers_reconstructed": False,
              "needs_confirmation": True, "user_reported_change": True,
              "public_target_transfer_seen": False}, FPL_HAS_NOT_PUBLISHED_CHANGE),
            ({"target_verified": False, "transfers_reconstructed": False,
              "needs_confirmation": True, "user_reported_change": False,
              "public_target_transfer_seen": False, "manual_roster_confirmed": True},
             MANAGER_CONFIRMED_PROVISIONAL),
        )
        for inputs, expected in scenarios:
            with self.subTest(expected=expected):
                state, next_action = choose_squad_status(**inputs)
                self.assertEqual(state, expected)
                self.assertTrue(next_action)

    def test_diff_names_only_actual_changes_and_handles_first_snapshot(self):
        names = {1: "Raya", 2: "Hall", 3: "Barry"}
        self.assertEqual(squad_diff(None, [1, 2], names),
                         "No earlier squad snapshot in this dashboard session.")
        self.assertIn("No squad changes", squad_diff([1, 2], [2, 1], names))
        self.assertEqual(squad_diff([1, 2], [2, 3], names), "+Barry · −Raya")
        self.assertEqual(squad_diff([1], [2]), "+FPL ID 2 · −FPL ID 1")


if __name__ == "__main__":
    unittest.main()
