from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from fpl_intelligence.contract import CollectionStatus
from fpl_intelligence.copilot import record_verified_mapping, record_verified_player_catalog
from fpl_intelligence.dashboard import load_dashboard_snapshot
from fpl_intelligence.identity import FPLCatalogPlayer
from fpl_intelligence.ingest import collect_match
from fpl_intelligence.sources.base import MatchBundle, RawDocument
from fpl_intelligence.sources.statsbomb_open_data import (
    SourceDataError,
    StatsBombOpenDataAdapter,
)
from fpl_intelligence.storage import list_fixture_revisions, persist_bundle


MATCHES = [{
    "match_id": 9001,
    "match_status": "available",
    "match_date": "2025-01-01",
    "match_week": 19,
    "season": {"season_name": "2024/2025"},
    "home_team": {"home_team_id": 10, "home_team_name": "Home FC"},
    "away_team": {"away_team_id": 20, "away_team_name": "Away FC"},
    "last_updated": "2025-01-02T00:00:00Z",
}]
EVENTS = [
    {
        "id": "shot-1", "type": {"name": "Shot"}, "player": {"id": 101, "name": "Player One"},
        "minute": 20, "second": 0, "location": [110, 40],
        "shot": {"statsbomb_xg": 0.4, "outcome": {"name": "Goal"}},
    },
    {
        "id": "pass-1", "type": {"name": "Pass"}, "player": {"id": 102, "name": "Player Two"},
        "minute": 19, "second": 0, "location": [90, 40],
        "pass": {"shot_assist": True, "goal_assist": True, "assisted_shot_id": "shot-1"},
    },
]
LINEUPS = [
    {"team_id": 10, "lineup": [
        {"player_id": 101, "player_name": "Player One", "positions": [{
            "position": "Forward", "position_id": 23, "from": "00:00", "to": "90:00",
            "start_reason": "Starting XI", "end_reason": "Final Whistle",
        }]},
        {"player_id": 102, "player_name": "Player Two", "positions": [{
            "position": "Midfielder", "position_id": 15, "from": "00:00", "to": "90:00",
            "start_reason": "Starting XI", "end_reason": "Final Whistle",
        }]},
    ]},
    {"team_id": 20, "lineup": [
        {"player_id": 201, "player_name": "Player Three", "positions": [{
            "position": "Goalkeeper", "position_id": 1, "from": "00:00", "to": "90:00",
            "start_reason": "Starting XI", "end_reason": "Final Whistle",
        }]},
    ]},
]


class FakeResponse:
    def __init__(self, payload):
        self.status_code = 200
        self.content = json.dumps(payload).encode("utf-8")

    def raise_for_status(self):
        return None


class FakeSession:
    def __init__(self, *, events=EVENTS, lineups=LINEUPS, matches=MATCHES):
        self.payloads = {
            "matches/1/2.json": matches,
            "events/9001.json": events,
            "lineups/9001.json": lineups,
        }

    def get(self, url, **kwargs):
        path = url.split("/data/", 1)[-1]
        if path not in self.payloads or self.payloads[path] is None:
            response = FakeResponse({})
            response.status_code = 404
            return response
        return FakeResponse(self.payloads[path])


def adapter_for(**kwargs):
    return StatsBombOpenDataAdapter(
        session=FakeSession(**kwargs), base_url="https://example.test/data",
        player_id_map={"101": 501},
    )


class FootballIntelligencePhase1Tests(unittest.TestCase):
    def test_provider_neutral_bundle_uses_shared_ingestion_and_storage(self):
        body = b'{"match_id": 7}'
        document = RawDocument(
            url="https://provider.example/matches/7", body=body,
            payload={"match_id": 7}, retrieved_at_utc="2025-01-01T00:00:00Z",
            source_timestamp=None, sha256=hashlib.sha256(body).hexdigest(),
        )
        bundle = MatchBundle(
            source_id="test_provider", competition_id=1, season_id=2025, match_id=7,
            match={"match_status": "completed"}, events=(), lineups=(),
            documents={"match": document}, source_timestamp=None,
        )

        class TestProviderAdapter:
            def fetch_match_bundle(self, competition_id, season_id, match_id):
                self.asserted_ids = (competition_id, season_id, match_id)
                return bundle

            def normalize_match(self, match_bundle):
                if match_bundle is not bundle:
                    raise AssertionError("The shared bundle was not passed to normalization.")
                return ()

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            result = collect_match(
                TestProviderAdapter(), directory,
                competition_id=1, season_id=2025, match_id=7,
            )

        self.assertEqual(result.status, CollectionStatus.DATA_COLLECTED)
        self.assertEqual(result.observations, 0)
        self.assertIsNotNone(result.manifest_path)

    def test_direct_adapter_mapping_rejects_non_exact_fpl_ids(self):
        for invalid_id in (0, -1, 501.5, True):
            with self.subTest(invalid_id=invalid_id):
                with self.assertRaisesRegex(ValueError, "positive exact FPL IDs"):
                    StatsBombOpenDataAdapter(player_id_map={"101": invalid_id})

    def test_match_catalogue_lists_exact_source_ids_and_status(self):
        catalogue = adapter_for().fetch_match_catalogue(1, 2)
        self.assertEqual(len(catalogue), 1)
        self.assertEqual(catalogue[0]["match_id"], 9001)
        self.assertEqual(catalogue[0]["match_status"], "available")
        self.assertEqual(catalogue[0]["home_team"], "Home FC")
        self.assertEqual(catalogue[0]["away_team"], "Away FC")

    def test_match_catalogue_rejects_duplicate_ids_and_unknown_status(self):
        with self.assertRaisesRegex(SourceDataError, "duplicated in the catalogue"):
            adapter_for(matches=MATCHES + [dict(MATCHES[0])]).fetch_match_catalogue(1, 2)
        unknown = dict(MATCHES[0])
        unknown["match_status"] = "mystery"
        with self.assertRaisesRegex(SourceDataError, "unknown or missing completion status"):
            adapter_for(matches=[unknown]).fetch_match_catalogue(1, 2)
        malformed_date = dict(MATCHES[0])
        malformed_date["match_date"] = "2025-13-40"
        with self.assertRaisesRegex(SourceDataError, "malformed match date"):
            adapter_for(matches=[malformed_date]).fetch_match_catalogue(1, 2)

    def test_normalizes_measured_metrics_and_keeps_fpl_gameweek_unknown(self):
        adapter = adapter_for()
        bundle = adapter.fetch_match_bundle(1, 2, 9001)
        observations = adapter.normalize_match(bundle)
        by_source_id = {row.source_player_id: row for row in observations}

        shooter = by_source_id["101"]
        self.assertEqual(shooter.fpl_player_id, 501)
        self.assertIsNone(shooter.gameweek)
        self.assertEqual(shooter.xg, 0.4)
        self.assertEqual(shooter.shots_on_target, 1)
        self.assertEqual(shooter.minutes, 90)
        self.assertEqual(shooter.club, "Home FC")
        self.assertEqual(shooter.opponent, "Away FC")
        self.assertIsNone(shooter.progressive_carries)
        self.assertIn("progressive_carries", shooter.missing_fields)

        assister = by_source_id["102"]
        self.assertEqual(assister.key_passes, 1)
        self.assertEqual(assister.chances_created, 1)
        self.assertEqual(assister.xa, 0.4)

    def test_missing_event_payload_is_incomplete_and_not_zero_filled(self):
        adapter = StatsBombOpenDataAdapter(
            session=FakeSession(events=None), base_url="https://example.test/data",
        )
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            result = collect_match(adapter, directory, competition_id=1, season_id=2, match_id=9001)
            self.assertEqual(result.status, CollectionStatus.DATA_INCOMPLETE)
            self.assertEqual(result.observations, 0)

    def test_ingestion_uses_verified_registry_and_exact_season_catalogue(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            first_result = collect_match(
                adapter_for(), directory, competition_id=1, season_id=2, match_id=9001,
            )
            first_manifest = json.loads(Path(first_result.manifest_path).read_text(encoding="utf-8"))
            with gzip.open(Path(directory) / first_manifest["observations_path"], "rt", encoding="utf-8") as stream:
                first_rows = [json.loads(line) for line in stream if line.strip()]
            self.assertTrue(all(row["fpl_player_id"] is None for row in first_rows))
            record_verified_player_catalog(
                directory, season="2024/2025",
                players=(FPLCatalogPlayer(501, "Player One", "Home FC", "Forward"),),
                source_url="https://example.test/catalog.csv", source_note="Synthetic test catalogue",
                verified_by="test reviewer", evidence="Test-only source confirmation", confirmed=True,
            )
            record_verified_mapping(
                directory, source_id="statsbomb_open_data", season="2024/2025",
                source_player_id="101", fpl_player_id=501, source_player_name="Player One",
                fpl_player_name="Player One", verified_by="test reviewer",
                evidence="Test-only exact identity confirmation", confirmed=True,
            )
            result = collect_match(adapter_for(), directory, competition_id=1, season_id=2, match_id=9001)
            manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
            self.assertNotEqual(first_manifest["revision_id"], manifest["revision_id"])
            payload_path = Path(directory) / manifest["observations_path"]
            with gzip.open(payload_path, "rt", encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
            by_source = {row["source_player_id"]: row for row in rows}
            self.assertEqual(by_source["101"]["fpl_player_id"], 501)
            self.assertIsNone(by_source["102"]["fpl_player_id"])
            self.assertTrue(any("without a verified" in item for item in manifest["warnings"]))
            snapshot = load_dashboard_snapshot(directory)
            latest_by_source = {row.source_player_id: row for row in snapshot.observations}
            self.assertEqual(latest_by_source["101"].fpl_player_id, 501)

    def test_ingestion_drops_unregistered_adapter_id(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            result = collect_match(adapter_for(), directory, competition_id=1, season_id=2, match_id=9001)
            manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
            with gzip.open(Path(directory) / manifest["observations_path"], "rt", encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
            self.assertTrue(all(row["fpl_player_id"] is None for row in rows))

    def test_duplicate_event_id_fails_closed(self):
        events = EVENTS + [dict(EVENTS[0])]
        adapter = adapter_for(events=events)
        bundle = adapter.fetch_match_bundle(1, 2, 9001)
        with self.assertRaisesRegex(SourceDataError, "event ID is duplicated"):
            adapter.normalize_match(bundle)

    def test_duplicate_season_match_id_fails_closed(self):
        adapter = adapter_for(matches=MATCHES + [dict(MATCHES[0])])
        with self.assertRaisesRegex(SourceDataError, "is duplicated"):
            adapter.fetch_match_bundle(1, 2, 9001)

    def test_unknown_match_status_is_not_treated_as_unplayed(self):
        match = dict(MATCHES[0])
        match.pop("match_status")
        adapter = adapter_for(matches=[match])
        with self.assertRaisesRegex(SourceDataError, "unknown or missing completion status"):
            adapter.fetch_match_bundle(1, 2, 9001)

    def test_same_bundle_persists_as_same_immutable_revision(self):
        adapter = adapter_for()
        bundle = adapter.fetch_match_bundle(1, 2, 9001)
        observations = adapter.normalize_match(bundle)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            # Persist the exact same snapshot twice to assert content-addressed idempotence.
            second = persist_bundle(
                directory, bundle, observations, status=CollectionStatus.DATA_INCOMPLETE.value,
            )
            first = persist_bundle(
                directory, bundle, observations, status=CollectionStatus.DATA_INCOMPLETE.value,
            )
            self.assertFalse(second["duplicate"])
            self.assertTrue(first["duplicate"])
            revisions = list_fixture_revisions(
                directory, competition_id=1, season_id=2, fixture_id=9001,
            )
            self.assertEqual(len(revisions), 1)
            manifest = revisions[0]
            raw_path = Path(directory) / manifest["raw_documents"]["events"]["store_path"]
            self.assertEqual(json.loads(gzip.decompress(raw_path.read_bytes())), EVENTS)


if __name__ == "__main__":
    unittest.main()
