from __future__ import annotations

import unittest

from fpl_intelligence.identity import (
    FPLCatalogPlayer,
    parse_fpl_catalog_csv,
    suggest_mapping_candidates,
    validate_fpl_player_id_for_season,
)


class FPLIdentityTests(unittest.TestCase):
    def test_catalogue_parser_requires_explicit_exact_ids_and_unique_rows(self):
        players = parse_fpl_catalog_csv(
            "fpl_player_id,player_name,club,position\n"
            "501,Alex Example,Example FC,Forward\n"
        )
        self.assertEqual(players, (FPLCatalogPlayer(501, "Alex Example", "Example FC", "Forward"),))
        with self.assertRaisesRegex(ValueError, "duplicate FPL player ID"):
            parse_fpl_catalog_csv(
                "fpl_player_id,player_name,club\n501,Alex Example,Example FC\n501,Alex Example,Example FC\n"
            )
        with self.assertRaisesRegex(ValueError, "positive whole-number"):
            parse_fpl_catalog_csv("fpl_player_id,player_name,club\n501.5,Alex Example,Example FC\n")
        oversized = "fpl_player_id,player_name,club\n" + "".join(
            f"{player_id},Player {player_id},Example FC\n" for player_id in range(1, 1002)
        )
        with self.assertRaisesRegex(ValueError, "1000-player safety limit"):
            parse_fpl_catalog_csv(oversized)

    def test_season_validation_requires_exact_catalogue_season_and_member_id(self):
        players = (FPLCatalogPlayer(501, "Alex Example", "Example FC"),)
        self.assertTrue(validate_fpl_player_id_for_season("2024/2025", 501, "2024/2025", players))
        self.assertFalse(validate_fpl_player_id_for_season("2025/2026", 501, "2024/2025", players))
        self.assertFalse(validate_fpl_player_id_for_season("2024/2025", 502, "2024/2025", players))
        self.assertFalse(validate_fpl_player_id_for_season("2024/2025", True, "2024/2025", players))

    def test_name_club_suggestions_are_advisory_candidates_only(self):
        candidates = suggest_mapping_candidates(
            "Alex Example", "Example FC", "Forward",
            (FPLCatalogPlayer(501, "Alex Example", "Example FC", "Forward"),
             FPLCatalogPlayer(502, "Morgan Field", "Other FC", "Midfielder")),
        )
        self.assertEqual(candidates[0][0].fpl_player_id, 501)
        self.assertIn("exact name", candidates[0][2])
        self.assertIn("same club", candidates[0][2])
        self.assertEqual(len(candidates), 1)


if __name__ == "__main__":
    unittest.main()
