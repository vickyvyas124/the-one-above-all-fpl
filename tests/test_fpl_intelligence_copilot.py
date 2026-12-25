from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fpl_intelligence.contract import CONTRACT_VERSION, EvidenceQuality, PlayerMatchObservation
from fpl_intelligence.copilot import (
    evaluate_user_observation,
    combine_assessments,
    list_evaluations,
    list_manager_reported_outcomes,
    list_source_reviews,
    list_verified_mappings,
    list_verified_player_catalogs,
    load_verified_player_catalog,
    record_verified_player_catalog,
    list_user_observations,
    record_user_observation,
    record_manager_reported_outcome,
    record_source_review,
    record_user_assessment,
    record_verified_mapping,
    resolve_verified_mapping,
)
from fpl_intelligence.identity import FPLCatalogPlayer


def observation(*, source_id="statsbomb_open_data", source_player_id="101", season="2024/2025",
                shots=2, missing=(), fixture="9001", match_date="2099-08-16",
                retrieved_at="2099-08-17T00:00:00Z"):
    return PlayerMatchObservation(
        schema_version=CONTRACT_VERSION, source_id=source_id, source_player_id=source_player_id,
        fpl_player_id=None, season=season, gameweek=None, competition_round="1",
        fixture_id=fixture, match_date=match_date, player_name="Source Name",
        club="Club", opponent="Opponent", position="Forward", minutes=90,
        started=True, substitute=False, shots=shots, shots_on_target=1, xg=0.3, xa=0.1,
        key_passes=0, chances_created=0, touches_attacking_area=1, touches_in_box=1,
        progressive_carries=None, progressive_passes=None, defensive_actions=0,
        role_segments=(), source_timestamp=f"{match_date}T22:00:00Z",
        retrieved_at_utc=retrieved_at, source_url="https://example.test/source",
        raw_bundle_sha256="a" * 64, completeness=EvidenceQuality.HIGH,
        missing_fields=tuple(missing),
    )


class FootballIntelligenceCopilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        record_verified_player_catalog(
            self.root, season="2024/2025",
            players=(FPLCatalogPlayer(501, "Human Confirmed Player", "Club", "Forward"),
                     FPLCatalogPlayer(502, "Another Player", "Other Club", "Midfielder")),
            source_url="https://example.test/season-catalog.csv",
            source_note="Synthetic test catalogue", verified_by="manager",
            evidence="Test fixture only", confirmed=True,
        )

    def tearDown(self):
        self.temp.cleanup()

    def mapping(self, *, season="2024/2025", fpl_id=501):
        return record_verified_mapping(
            self.root, source_id="statsbomb_open_data", season=season,
            source_player_id="101", fpl_player_id=fpl_id,
            source_player_name="Source Name", fpl_player_name="Human Confirmed Player",
            verified_by="manager", evidence="Manually checked official player identity",
            confirmed=True,
        )

    def note(self, **kwargs):
        return record_user_observation(
            self.root, text="I expect at least two shots in the target match.",
            author="manager", season="2024/2025", fpl_player_id=501,
            metric="shots", operator="at_least", threshold=2,
            target_fixture_id="9001", source_id="statsbomb_open_data",
            source_player_id="101", **kwargs,
        )

    def older_note(self):
        self.mapping()
        with patch("fpl_intelligence.copilot._utc_now", return_value="2024-01-01T12:00:00+00:00"):
            return self.note()

    def test_source_linked_observation_keeps_provenance_and_unverified_status(self):
        note_id = record_user_observation(
            self.root, text="Club update says the midfielder is doubtful; verify before using.",
            author="manager", season="2026/2027", source_name="Example Club",
            source_url="https://club.example/news/player-update",
            source_published_at="2026-12-25T18:30:00+01:00",
        )
        note = next(item for item in list_user_observations(self.root)
                    if item.get("source_evidence", {}).get("source_url"))
        self.assertTrue((self.root / "copilot" / "notes" / f"{note_id}.json").is_file())
        self.assertEqual(note["classification"], "SOURCE_LINKED_UNVERIFIED")
        self.assertEqual(note["source_evidence"]["source_name"], "Example Club")
        self.assertEqual(note["source_evidence"]["published_at_utc"], "2026-12-25T17:30:00+00:00")
        self.assertEqual(note["source_evidence"]["status"], "LINKED_UNVERIFIED")
        self.assertIsNone(note["claim"])

    def test_source_linked_observation_rejects_unsafe_or_unverifiable_links(self):
        for source_url in ("http://club.example/news", "https://user:pass@club.example/news"):
            with self.subTest(source_url=source_url):
                with self.assertRaisesRegex(ValueError, "HTTPS URL"):
                    record_user_observation(
                        self.root, text="A reported update.", author="manager", season="2026/2027",
                        source_name="Example Club", source_url=source_url,
                    )
        with self.assertRaisesRegex(ValueError, "include its timezone"):
            record_user_observation(
                self.root, text="A reported update.", author="manager", season="2026/2027",
                source_name="Example Club", source_url="https://club.example/news",
                source_published_at="2026-12-25T18:30:00",
            )

    def test_source_reviews_are_append_only_and_do_not_change_note_verification(self):
        note_id = record_user_observation(
            self.root, text="Club update reports a player is doubtful.", author="manager",
            season="2026/2027", source_name="Example Club",
            source_url="https://club.example/news/player-update",
        )
        first_id = record_source_review(
            self.root, note_id=note_id, status="SUPPORTS_SUMMARY", reviewer="Manager",
            evidence_note="The club statement uses the same availability wording.",
        )
        second_id = record_source_review(
            self.root, note_id=note_id, status="UNCERTAIN", reviewer="Manager",
            evidence_note="The statement does not say whether the player will miss the match.",
        )
        reviews = list_source_reviews(self.root, note_id=note_id)
        self.assertEqual(len(reviews), 2)
        self.assertEqual({review["status"] for review in reviews}, {"SUPPORTS_SUMMARY", "UNCERTAIN"})
        self.assertEqual({review["evidence_type"] for review in reviews}, {"HUMAN_REVIEW"})
        self.assertEqual(len({first_id, second_id}), 2)
        stored_note = next(item for item in list_user_observations(self.root)
                           if item.get("source_evidence", {}).get("source_url"))
        self.assertEqual(stored_note["classification"], "SOURCE_LINKED_UNVERIFIED")
        self.assertEqual(stored_note["source_evidence"]["status"], "LINKED_UNVERIFIED")

    def test_source_review_rejects_notes_without_sources_and_missing_evidence(self):
        regular_note_id = record_user_observation(
            self.root, text="A private opinion.", author="manager", season="2026/2027",
        )
        with self.assertRaisesRegex(ValueError, "linked source evidence"):
            record_source_review(
                self.root, note_id=regular_note_id, status="UNCERTAIN", reviewer="Manager",
                evidence_note="Checked.",
            )
        source_note_id = record_user_observation(
            self.root, text="A reported update.", author="manager", season="2026/2027",
            source_name="Example Club", source_url="https://club.example/news",
        )
        with self.assertRaisesRegex(ValueError, "Choose SUPPORTS_SUMMARY"):
            record_source_review(
                self.root, note_id=source_note_id, status="APPROVED", reviewer="Manager",
                evidence_note="Checked.",
            )
        with self.assertRaisesRegex(ValueError, "Describe what you checked"):
            record_source_review(
                self.root, note_id=source_note_id, status="UNCERTAIN", reviewer="Manager",
                evidence_note="  ",
            )

    def test_mapping_requires_explicit_confirmation_and_is_season_scoped(self):
        with self.assertRaisesRegex(ValueError, "explicitly confirmed"):
            record_verified_mapping(
                self.root, source_id="statsbomb_open_data", season="2024/2025",
                source_player_id="101", fpl_player_id=501, source_player_name="A",
                fpl_player_name="B", verified_by="manager", evidence="manual check", confirmed=False,
            )
        self.mapping()
        mappings = list_verified_mappings(self.root)
        self.assertEqual(len(mappings), 1)
        self.assertEqual(mappings[0]["source_player_id"], "101")
        self.assertEqual(resolve_verified_mapping(
            self.root, source_id="statsbomb_open_data", season="2024/2025", source_player_id="101"), 501)
        self.assertIsNone(resolve_verified_mapping(
            self.root, source_id="statsbomb_open_data", season="2025/2026", source_player_id="101"))
        with self.assertRaisesRegex(ValueError, "Conflicting mapping"):
            self.mapping(fpl_id=502)
        with self.assertRaisesRegex(ValueError, "different source identity"):
            record_verified_mapping(
                self.root, source_id="statsbomb_open_data", season="2024/2025",
                source_player_id="202", fpl_player_id=501, source_player_name="Other Source Name",
                fpl_player_name="Human Confirmed Player", verified_by="manager",
                evidence="Manually checked official player identity", confirmed=True,
            )

    def test_mapping_rejects_ids_missing_from_exact_season_catalogue(self):
        with self.assertRaisesRegex(ValueError, "exact season"):
            record_verified_mapping(
                self.root, source_id="statsbomb_open_data", season="2024/2025",
                source_player_id="101", fpl_player_id=999, source_player_name="Source Name",
                fpl_player_name="Unknown", verified_by="manager", evidence="Checked", confirmed=True,
            )
        self.assertIsNone(resolve_verified_mapping(
            self.root, source_id="statsbomb_open_data", season="2025/2026", source_player_id="101"))

    def test_catalogue_requires_confirmation_and_is_stored_with_provenance(self):
        with self.assertRaisesRegex(ValueError, "explicitly confirmed"):
            record_verified_player_catalog(
                self.root, season="2025/2026", players=(FPLCatalogPlayer(601, "Player", "Club"),),
                source_url="https://example.test/catalog.csv", source_note="Source export",
                verified_by="manager", evidence="Checked", confirmed=False,
            )
        catalog = load_verified_player_catalog(self.root, "2024/2025")
        self.assertEqual(catalog["season"], "2024/2025")
        self.assertEqual({row.fpl_player_id for row in catalog["players"]}, {501, 502})
        self.assertEqual(list_verified_player_catalogs(self.root)[0]["player_count"], 2)
        self.assertIsNone(load_verified_player_catalog(self.root, "2025/2026"))

    def test_verified_registry_mapping_is_applied_to_observations(self):
        from fpl_intelligence.copilot import apply_verified_mappings

        self.mapping()
        rows = apply_verified_mappings(self.root, [observation()])
        self.assertEqual(rows[0].fpl_player_id, 501)
        unregistered = apply_verified_mappings(
            self.root, [replace(observation(source_player_id="202"), fpl_player_id=999)]
        )
        self.assertIsNone(unregistered[0].fpl_player_id)

    def test_registry_mapping_is_provider_neutral(self):
        from fpl_intelligence.copilot import apply_verified_mappings

        record_verified_mapping(
            self.root, source_id="openplay_open_data", season="2024/2025",
            source_player_id="openplay-77", fpl_player_id=501,
            source_player_name="Source Name", fpl_player_name="Human Confirmed Player",
            verified_by="manager", evidence="Provider ID checked", confirmed=True,
        )
        rows = apply_verified_mappings(self.root, [
            observation(source_id="openplay_open_data", source_player_id="openplay-77")
        ])
        self.assertEqual(rows[0].fpl_player_id, 501)

    def test_structured_note_requires_verified_mapping_and_exact_source_identity(self):
        with self.assertRaisesRegex(ValueError, "matching verified season-specific player mapping"):
            self.note()
        self.mapping()
        note_id = self.note()
        result = evaluate_user_observation(
            self.root, note_id, [observation(source_player_id="202")],
        )
        self.assertEqual(result["verdict"], "INSUFFICIENT_DATA")
        self.assertEqual(result["channel"], "AI_RULE_BASED")
        self.assertEqual(len(list_user_observations(self.root)), 1)
        self.assertEqual(len(list_evaluations(self.root)), 1)

    def test_structured_claim_can_store_exact_prediction_snapshot_key(self):
        self.mapping()
        note_id = record_user_observation(
            self.root, text="At least two shots in the target match.", author="manager",
            season="2024/2025", fpl_player_id=501, metric="shots", operator="at_least",
            threshold=2, target_fixture_id="9001", source_id="statsbomb_open_data",
            source_player_id="101", target_gameweek=9, model_version="v3.0",
        )
        note = next(item for item in list_user_observations(self.root) if item.get("claim"))
        self.assertTrue((self.root / "copilot" / "notes" / f"{note_id}.json").is_file())
        self.assertEqual(note["claim"]["target_gameweek"], 9)
        self.assertEqual(note["claim"]["model_version"], "v3.0")

    def test_rule_verdicts_use_only_exact_verified_season_mapping(self):
        self.mapping()
        note_id = self.note()
        agreed = evaluate_user_observation(self.root, note_id, [observation(shots=3)])
        self.assertEqual(agreed["verdict"], "AGREE")
        disagreed = evaluate_user_observation(self.root, note_id, [observation(shots=1)])
        self.assertEqual(disagreed["verdict"], "DISAGREE")
        partial = evaluate_user_observation(self.root, note_id, [
            observation(shots=3), observation(shots=None, missing=("shots",)),
        ])
        self.assertEqual(partial["verdict"], "PARTIALLY_AGREE")
        wrong_fixture = evaluate_user_observation(self.root, note_id, [observation(fixture="9002")])
        self.assertEqual(wrong_fixture["verdict"], "INSUFFICIENT_DATA")
        wrong_season = evaluate_user_observation(self.root, note_id, [observation(season="2023/2024")])
        self.assertEqual(wrong_season["verdict"], "INSUFFICIENT_DATA")

    def test_pre_note_or_same_day_fixture_data_cannot_score_a_forecast(self):
        self.mapping()
        note_id = self.note()
        for row in (
            observation(match_date="2025-08-16", retrieved_at="2025-08-17T00:00:00Z"),
            observation(match_date=datetime.now(timezone.utc).date().isoformat(),
                        retrieved_at="2099-08-17T00:00:00Z"),
        ):
            result = evaluate_user_observation(self.root, note_id, [row])
            self.assertEqual(result["verdict"], "INSUFFICIENT_DATA")
            self.assertIn("pre-note or same-day", result["reason"])

    def test_unknown_metric_does_not_become_zero_or_a_false_disagreement(self):
        self.mapping()
        note_id = self.note()
        result = evaluate_user_observation(
            self.root, note_id, [replace(observation(shots=None), missing_fields=("shots",))],
        )
        self.assertEqual(result["verdict"], "INSUFFICIENT_DATA")
        self.assertIsNone(result["evidence"][0]["value"])

    def test_unstructured_notes_are_stored_but_not_claimed_as_evaluated(self):
        note_id = record_user_observation(
            self.root, text="Looks more advanced today", author="manager", season="2024/2025",
        )
        result = evaluate_user_observation(self.root, note_id, [observation()])
        self.assertEqual(result["verdict"], "INSUFFICIENT_DATA")
        self.assertIsNone(list_user_observations(self.root)[0]["claim"])

    def test_manager_reported_outcome_is_explicitly_unverified_and_can_start_ledger(self):
        note_id = self.older_note()
        outcome_id = record_manager_reported_outcome(
            self.root, note_id=note_id, value=3, match_date="2024-01-02",
            reported_by="manager", evidence_note="Watched the match and counted shots",
        )
        result = evaluate_user_observation(self.root, note_id, [])
        self.assertEqual(result["verdict"], "AGREE")
        self.assertEqual(result["evidence"][0]["evidence_type"], "MANAGER_REPORTED_UNVERIFIED")
        self.assertEqual(result["evidence"][0]["value"], 3)
        self.assertEqual(len(outcome_id), 64)
        self.assertEqual(list_manager_reported_outcomes(self.root)[0]["note_id"], note_id)

    def test_manager_reported_outcome_requires_post_note_date_and_preserves_conflicts(self):
        note_id = self.older_note()
        with self.assertRaisesRegex(ValueError, "after the observation"):
            record_manager_reported_outcome(
                self.root, note_id=note_id, value=3,
                match_date="2024-01-01",
                reported_by="manager", evidence_note="checked",
            )
        record_manager_reported_outcome(
            self.root, note_id=note_id, value=3, match_date="2024-01-02",
            reported_by="manager", evidence_note="checked",
        )
        with self.assertRaisesRegex(ValueError, "already exists"):
            record_manager_reported_outcome(
                self.root, note_id=note_id, value=1, match_date="2024-01-02",
                reported_by="manager", evidence_note="different check",
            )
        with self.assertRaisesRegex(ValueError, "future match"):
            record_manager_reported_outcome(
                self.root, note_id=note_id, value=1,
                match_date=(datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat(),
                reported_by="manager", evidence_note="future date check",
            )

    def test_provider_evidence_takes_precedence_over_manager_report(self):
        self.mapping()
        note_id = self.older_note()
        record_manager_reported_outcome(
            self.root, note_id=note_id, value=1, match_date="2024-01-02",
            reported_by="manager", evidence_note="checked",
        )
        result = evaluate_user_observation(self.root, note_id, [observation(shots=3)])
        self.assertEqual(result["verdict"], "AGREE")
        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(result["evidence"][0]["evidence_sha256"], "a" * 64)

    def test_structured_claim_requires_one_target_fixture(self):
        self.mapping()
        with self.assertRaisesRegex(ValueError, "target one exact source fixture"):
            record_user_observation(
                self.root, text="At least two shots", author="manager", season="2024/2025",
                fpl_player_id=501, metric="shots", operator="at_least", threshold=2,
                source_id="statsbomb_open_data", source_player_id="101",
            )

    def test_user_ai_and_combined_assessments_remain_separate_and_traceable(self):
        self.mapping()
        note_id = self.note()
        user_id = record_user_assessment(self.root, note_id=note_id, verdict="AGREE")
        ai_result = evaluate_user_observation(self.root, note_id, [])
        combined = combine_assessments(
            self.root, note_id=note_id, user_verdict="AGREE", ai_verdict="INSUFFICIENT_DATA",
            user_assessment_id=user_id, ai_assessment_id=ai_result["evaluation_id"],
        )
        self.assertEqual(combined["channel"], "COMBINED")
        self.assertEqual(combined["user_verdict"], "AGREE")
        self.assertEqual(combined["ai_verdict"], "INSUFFICIENT_DATA")
        self.assertEqual(combined["ai_assessment_id"], ai_result["evaluation_id"])
        self.assertEqual(combined["verdict"], "INSUFFICIENT_DATA")
        channels = {row["channel"] for row in list_evaluations(self.root)}
        self.assertEqual(channels, {"USER", "AI_RULE_BASED", "COMBINED"})


if __name__ == "__main__":
    unittest.main()
