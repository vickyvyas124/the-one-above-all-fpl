from __future__ import annotations

import unittest

from fpl_intelligence.validation_io import (
    ValidationImportError,
    parse_walk_forward_csv,
    walk_forward_csv_template,
)


HEADER = (
    "season,gameweek,fpl_player_id,deadline_utc,feature_available_at_utc,"
    "candidate_trained_through_utc,baseline_points,candidate_points,actual_points,"
    "actual_available_at_utc,candidate_version,candidate_artifact_sha256,"
    "official_ep_next,ep_next_available_at_utc"
)
VALID_ROW = (
    "2025-26,2,17,2025-08-23T10:00:00Z,2025-08-23T09:00:00Z,"
    "2025-08-20T00:00:00Z,4.5,5.2,8,2025-08-24T20:00:00Z,candidate-1,"
    f"{'a' * 64},4.8,2025-08-23T09:00:00Z"
)


class ValidationImportTests(unittest.TestCase):
    def test_template_has_headers_and_no_sample_rows(self):
        payload = walk_forward_csv_template().decode("utf-8")
        self.assertEqual(payload.splitlines(), [HEADER])
        self.assertEqual(parse_walk_forward_csv(payload), ())

    def test_valid_row_is_parsed_without_filling_optional_values(self):
        row = parse_walk_forward_csv(f"{HEADER}\n{VALID_ROW}\n".encode("utf-8"))[0]
        self.assertEqual(row.season, "2025-26")
        self.assertEqual(row.gameweek, 2)
        self.assertEqual(row.fpl_player_id, 17)
        self.assertEqual(row.candidate_points, 5.2)
        self.assertEqual(row.official_ep_next, 4.8)

    def test_optional_ep_next_can_remain_unknown(self):
        row = parse_walk_forward_csv(f"{HEADER}\n{VALID_ROW.rsplit(',', 2)[0]},,\n")[0]
        self.assertIsNone(row.official_ep_next)
        self.assertIsNone(row.ep_next_available_at_utc)

    def test_missing_or_unknown_columns_fail_closed(self):
        with self.assertRaisesRegex(ValidationImportError, "missing required columns"):
            parse_walk_forward_csv("season,gameweek\n2025-26,2\n")
        with self.assertRaisesRegex(ValidationImportError, "unsupported columns"):
            parse_walk_forward_csv(f"{HEADER},guessed_field\n{VALID_ROW},x\n")

    def test_duplicate_header_missing_values_and_bad_numbers_are_rejected(self):
        duplicate = HEADER.replace("gameweek", "season", 1)
        with self.assertRaisesRegex(ValidationImportError, "duplicate column"):
            parse_walk_forward_csv(f"{duplicate}\n{VALID_ROW}\n")
        missing_value = VALID_ROW.replace(",5.2,", ",,", 1)
        with self.assertRaisesRegex(ValidationImportError, "candidate_points is required"):
            parse_walk_forward_csv(f"{HEADER}\n{missing_value}\n")
        bad_integer = VALID_ROW.replace("2025-26,2,17,", "2025-26,2.0,17,", 1)
        with self.assertRaisesRegex(ValidationImportError, "gameweek must be an integer"):
            parse_walk_forward_csv(f"{HEADER}\n{bad_integer}\n")

    def test_upload_limits_and_encoding_are_checked(self):
        with self.assertRaisesRegex(ValidationImportError, "5 MB limit"):
            parse_walk_forward_csv(b"x" * (5 * 1024 * 1024 + 1))
        with self.assertRaisesRegex(ValidationImportError, "UTF-8"):
            parse_walk_forward_csv(b"\xff")


if __name__ == "__main__":
    unittest.main()
