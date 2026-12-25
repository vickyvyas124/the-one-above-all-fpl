"""Private, append-only observation notes and deterministic evidence verdicts.

This module is deliberately separate from the production FPL model. It does
not infer identity from names, fetch FPL data, or alter a forecast.
"""
from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable, Mapping
from urllib.parse import urlparse

from .contract import PlayerMatchObservation
from .identity import FPLCatalogPlayer, catalog_players_from_records, validate_fpl_player_id_for_season


METRICS = frozenset({
    "minutes", "shots", "shots_on_target", "xg", "xa", "key_passes",
    "chances_created", "touches_attacking_area", "touches_in_box",
    "progressive_carries", "progressive_passes", "defensive_actions",
})
OPERATORS = frozenset({"at_least", "at_most", "greater_than", "less_than", "equals"})
_VERDICTS = frozenset({"AGREE", "PARTIALLY_AGREE", "DISAGREE", "INSUFFICIENT_DATA"})
_SOURCE_REVIEW_STATUSES = frozenset({"SUPPORTS_SUMMARY", "CONTRADICTS_SUMMARY", "UNCERTAIN"})


class CopilotStoreError(RuntimeError):
    """A note or identity record could not be safely read or written."""


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _record_id(value: object) -> str:
    return hashlib.sha256(_canonical(value) + b"\n").hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_record(root: str | Path, collection: str, record: Mapping[str, Any]) -> str:
    """Persist one content-addressed record without ever replacing an existing record."""
    if re.fullmatch(r"[a-z_]+", collection) is None:
        raise CopilotStoreError("Invalid record collection.")
    body = _canonical(dict(record)) + b"\n"
    record_id = hashlib.sha256(body).hexdigest()
    directory = Path(root).expanduser().resolve() / "copilot" / collection
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{record_id}.json"
    if path.exists():
        if path.read_bytes() != body:
            raise CopilotStoreError("A content-addressed record path contains different data.")
        return record_id
    descriptor, temp_name = tempfile.mkstemp(prefix=".record-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.rename(temp_name, path)
        except FileExistsError:
            if path.read_bytes() != body:
                raise CopilotStoreError("Concurrent writer created a conflicting record.")
    except OSError as exc:
        raise CopilotStoreError(f"Could not persist {collection} record: {exc}") from exc
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
    return record_id


def _read_records(root: str | Path, collection: str) -> list[dict[str, Any]]:
    directory = Path(root).expanduser().resolve() / "copilot" / collection
    if not directory.exists():
        return []
    records = []
    for path in sorted(directory.glob("*.json")):
        try:
            body = path.read_bytes()
            if hashlib.sha256(body).hexdigest() != path.stem:
                raise ValueError("record hash mismatch")
            record = json.loads(body)
            if not isinstance(record, dict):
                raise ValueError("record is not an object")
            records.append(record)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise CopilotStoreError(f"Invalid immutable {collection} record {path.name}: {exc}") from exc
    return records


def record_verified_player_catalog(
    root: str | Path, *, season: str, players: Iterable[FPLCatalogPlayer],
    source_url: str, source_note: str, verified_by: str, evidence: str,
    confirmed: bool,
) -> str:
    """Store a human-attested season catalogue; no data is fetched or inferred here."""
    if confirmed is not True:
        raise ValueError("The player catalogue must be explicitly confirmed by a human reviewer.")
    values = (season, source_url, source_note, verified_by, evidence)
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("Season, catalogue source, reviewer, and verification evidence are required.")
    parsed_url = urlparse(source_url.strip())
    if parsed_url.scheme != "https" or not parsed_url.netloc:
        raise ValueError("Catalogue source must be an HTTPS URL.")
    season = season.strip()
    normalized = catalog_players_from_records({
        "fpl_player_id": player.fpl_player_id,
        "player_name": player.player_name,
        "club": player.club,
        "position": player.position,
    } for player in players)
    if not normalized:
        raise ValueError("The verified season catalogue must contain at least one player.")
    record = {
        "schema_version": "1.0", "season": season,
        "source_url": source_url.strip(), "source_note": source_note.strip(),
        "verified_by": verified_by.strip(), "verification_evidence": evidence.strip(),
        "verified_at_utc": _utc_now(), "status": "VERIFIED",
        "players": [{
            "fpl_player_id": item.fpl_player_id, "player_name": item.player_name,
            "club": item.club, "position": item.position,
        } for item in normalized],
    }
    for existing in _read_records(root, "player_catalogs"):
        if (existing.get("season") == season
                and existing.get("players") == record["players"]
                and existing.get("source_url") == record["source_url"]):
            return _record_id(existing)
    return _write_record(root, "player_catalogs", record)


def load_verified_player_catalog(root: str | Path, season: str) -> dict[str, Any] | None:
    """Return the latest human-verified catalogue for one exact season, if unambiguous."""
    candidates = [item for item in _read_records(root, "player_catalogs")
                  if item.get("season") == season and item.get("status") == "VERIFIED"]
    if not candidates:
        return None
    candidates.sort(key=lambda item: (str(item.get("verified_at_utc") or ""), _record_id(item)))
    latest_time = candidates[-1].get("verified_at_utc")
    latest = [item for item in candidates if item.get("verified_at_utc") == latest_time]
    catalog_signatures = set()
    for item in latest:
        players = catalog_players_from_records(item.get("players", []))
        canonical_players = [{
            "fpl_player_id": row.fpl_player_id, "player_name": row.player_name,
            "club": row.club, "position": row.position,
        } for row in sorted(players, key=lambda player: player.fpl_player_id)]
        catalog_signatures.add(_record_id(canonical_players))
    if len(catalog_signatures) != 1:
        return None
    selected = latest[-1]
    players = catalog_players_from_records(selected.get("players", []))
    return {"catalog_id": _record_id(selected), **selected, "players": players}


def list_verified_player_catalogs(root: str | Path) -> list[dict[str, Any]]:
    """List verified season catalogues without exposing their full player rows."""
    seasons = sorted({str(item.get("season")) for item in _read_records(root, "player_catalogs")
                      if item.get("status") == "VERIFIED" and isinstance(item.get("season"), str)})
    summaries = []
    for season in seasons:
        catalog = load_verified_player_catalog(root, season)
        if catalog is not None:
            summaries.append({
                "catalog_id": catalog["catalog_id"], "season": season,
                "player_count": len(catalog["players"]), "source_url": catalog["source_url"],
                "verified_by": catalog["verified_by"], "verified_at_utc": catalog["verified_at_utc"],
            })
    return summaries


def record_verified_mapping(
    root: str | Path, *, source_id: str, season: str, source_player_id: str,
    fpl_player_id: int, source_player_name: str, fpl_player_name: str,
    verified_by: str, evidence: str, confirmed: bool,
) -> str:
    """Record an explicitly human-verified, season-specific identity link.

    Names are retained for audit display only; they are never used to resolve a
    mapping. Conflicting mappings make the identity unresolved until corrected.
    """
    if confirmed is not True:
        raise ValueError("The mapping must be explicitly confirmed by a human reviewer.")
    strings = (source_id, season, source_player_id, source_player_name, fpl_player_name,
               verified_by, evidence)
    if any(not isinstance(value, str) or not value.strip() for value in strings):
        raise ValueError("Mapping source, season, names, reviewer, and verification evidence are required.")
    if type(fpl_player_id) is not int or fpl_player_id < 1:
        raise ValueError("A positive exact FPL player ID is required.")
    source_id, season, source_player_id = source_id.strip(), season.strip(), source_player_id.strip()
    catalog = load_verified_player_catalog(root, season)
    if catalog is None or not validate_fpl_player_id_for_season(
            season, fpl_player_id, catalog["season"], catalog["players"]):
        raise ValueError("FPL player ID is not present in an unambiguous verified catalogue for this exact season.")
    source_player_name, fpl_player_name = source_player_name.strip(), fpl_player_name.strip()
    verified_by, evidence = verified_by.strip(), evidence.strip()
    key = (source_id, season, source_player_id)
    for existing in _read_records(root, "mappings"):
        if (existing.get("source_id"), existing.get("season"), existing.get("fpl_player_id")) == (
            source_id, season, fpl_player_id,
        ) and existing.get("source_player_id") != source_player_id:
            raise ValueError("FPL player already has a different source identity in this season; mapping rejected.")
        if (existing.get("source_id"), existing.get("season"), existing.get("source_player_id")) == key:
            if (existing.get("fpl_player_id") == fpl_player_id
                    and existing.get("source_player_name") == source_player_name
                    and existing.get("fpl_player_name") == fpl_player_name):
                return _record_id(existing)
            raise ValueError("Conflicting mapping or identity evidence already exists; this identity remains unresolved.")
    record = {
        "schema_version": "1.0", "source_id": source_id, "season": season,
        "source_player_id": source_player_id, "fpl_player_id": fpl_player_id,
        "source_player_name": source_player_name, "fpl_player_name": fpl_player_name,
        "verified_by": verified_by, "verification_evidence": evidence,
        "verified_at_utc": _utc_now(), "status": "VERIFIED",
    }
    return _write_record(root, "mappings", record)


def resolve_verified_mapping(root: str | Path, *, source_id: str, season: str,
                             source_player_id: str) -> int | None:
    matches = [item for item in _read_records(root, "mappings") if
               item.get("source_id") == source_id and item.get("season") == season and
               item.get("source_player_id") == str(source_player_id) and item.get("status") == "VERIFIED"]
    ids = {item.get("fpl_player_id") for item in matches}
    if len(ids) != 1:
        return None
    fpl_player_id = next(iter(ids))
    catalog = load_verified_player_catalog(root, season)
    if catalog is None or not validate_fpl_player_id_for_season(
            season, fpl_player_id, catalog["season"], catalog["players"]):
        return None
    return fpl_player_id


def list_verified_mappings(root: str | Path) -> list[dict[str, Any]]:
    """List exact, human-confirmed source identities for guided claim entry."""
    mappings = []
    for item in _read_records(root, "mappings"):
        if item.get("status") == "VERIFIED":
            if resolve_verified_mapping(
                    root, source_id=str(item.get("source_id") or ""),
                    season=str(item.get("season") or ""),
                    source_player_id=str(item.get("source_player_id") or "")) != item.get("fpl_player_id"):
                continue
            mappings.append({"mapping_id": _record_id(item), **item})
    return sorted(mappings, key=lambda item: (
        item.get("season", ""), item.get("source_player_name", ""),
        item.get("source_player_id", ""), item.get("source_id", ""),
    ))


def apply_verified_mappings(
    root: str | Path, observations: Iterable[PlayerMatchObservation],
) -> tuple[PlayerMatchObservation, ...]:
    """Attach only exact-season registry mappings; strip unregistered adapter IDs."""
    normalized = []
    for observation in observations:
        fpl_player_id = resolve_verified_mapping(
            root, source_id=observation.source_id, season=observation.season,
            source_player_id=observation.source_player_id,
        )
        if fpl_player_id is not None and observation.fpl_player_id not in (None, fpl_player_id):
            raise CopilotStoreError("Adapter identity conflicts with the verified season-specific mapping.")
        normalized.append(replace(observation, fpl_player_id=fpl_player_id))
    return tuple(normalized)


def record_user_observation(
    root: str | Path, *, text: str, author: str, season: str,
    fpl_player_id: int | None = None, metric: str | None = None,
    operator: str | None = None, threshold: float | None = None,
    target_fixture_id: str | None = None, source_id: str | None = None,
    source_player_id: str | None = None, source_name: str | None = None,
    source_url: str | None = None, source_published_at: str | None = None,
    target_gameweek: int | None = None, model_version: str | None = None,
) -> str:
    """Save a human observation and optional source reference immutably.

    A linked source is evidence for later review, not an independently verified
    fact. Only the URL and reviewer-provided metadata are stored; article text
    is not fetched or copied by this function.
    """
    if not isinstance(text, str) or not text.strip() or not isinstance(author, str) or not author.strip():
        raise ValueError("Observation text and author are required.")
    if not isinstance(season, str) or not season.strip():
        raise ValueError("Season is required; use an explicit source season label.")
    source_evidence = None
    if source_url is not None or source_name is not None or source_published_at is not None:
        if not isinstance(source_name, str) or not source_name.strip():
            raise ValueError("A source name is required when attaching source evidence.")
        if not isinstance(source_url, str) or not source_url.strip():
            raise ValueError("A source URL is required when attaching source evidence.")
        parsed_url = urlparse(source_url.strip())
        if (parsed_url.scheme != "https" or not parsed_url.hostname
                or parsed_url.username is not None or parsed_url.password is not None):
            raise ValueError("Source evidence must use an HTTPS URL without embedded credentials.")
        normalized_published_at = None
        if source_published_at is not None and not isinstance(source_published_at, str):
            raise ValueError("Source publication time must be ISO 8601 text with a timezone.")
        if source_published_at is not None and source_published_at.strip():
            try:
                parsed_published_at = datetime.fromisoformat(
                    source_published_at.strip().replace("Z", "+00:00")
                )
            except ValueError as exc:
                raise ValueError("Source publication time must be ISO 8601 with a timezone.") from exc
            if parsed_published_at.tzinfo is None or parsed_published_at.utcoffset() is None:
                raise ValueError("Source publication time must include its timezone.")
            normalized_published_at = parsed_published_at.astimezone(timezone.utc).isoformat(timespec="seconds")
        source_evidence = {
            "source_name": source_name.strip(),
            "source_url": source_url.strip(),
            "published_at_utc": normalized_published_at,
            "status": "LINKED_UNVERIFIED",
        }
    structured = any(value is not None for value in (
        metric, operator, threshold, fpl_player_id, target_fixture_id, source_id,
        source_player_id, target_gameweek, model_version,
    ))
    claim = None
    if structured:
        if type(fpl_player_id) is not int or fpl_player_id < 1:
            raise ValueError("A structured claim requires an exact positive FPL player ID.")
        if metric not in METRICS or operator not in OPERATORS:
            raise ValueError("Choose a supported measured metric and comparison operator.")
        if not isinstance(target_fixture_id, str) or not target_fixture_id.strip():
            raise ValueError("A structured claim must target one exact source fixture ID.")
        if (not isinstance(source_id, str) or not source_id.strip()
                or not isinstance(source_player_id, str) or not source_player_id.strip()):
            raise ValueError("A structured claim requires one exact source player identity.")
        if target_gameweek is not None and (type(target_gameweek) is not int or not 1 <= target_gameweek <= 38):
            raise ValueError("Target Gameweek must be an exact integer from 1 to 38.")
        if target_gameweek is not None and (not isinstance(model_version, str) or not model_version.strip()):
            raise ValueError("A prediction-linked claim requires its exact model version.")
        if model_version is not None and (not isinstance(model_version, str) or not model_version.strip()):
            raise ValueError("Model version must be nonblank text.")
        if resolve_verified_mapping(
            root, source_id=source_id.strip(), season=season.strip(),
            source_player_id=source_player_id.strip(),
        ) != fpl_player_id:
            raise ValueError("A structured claim requires the matching verified season-specific player mapping.")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or threshold < 0:
            raise ValueError("Claim threshold must be a finite nonnegative number.")
        if not math.isfinite(float(threshold)):
            raise ValueError("Claim threshold must be finite.")
        claim = {"fpl_player_id": fpl_player_id, "metric": metric,
                 "operator": operator, "threshold": float(threshold),
                 "target_fixture_id": target_fixture_id.strip(),
                 "source_id": source_id.strip(),
                 "source_player_id": source_player_id.strip(),
                 "target_gameweek": target_gameweek,
                 "model_version": model_version.strip() if model_version else None}
    record = {
        "schema_version": "1.0", "created_at_utc": _utc_now(), "author": author.strip(),
        "text": text.strip(), "season": season.strip(), "claim": claim,
        "classification": "SOURCE_LINKED_UNVERIFIED" if source_evidence else "USER_OPINION",
        "source_evidence": source_evidence,
    }
    return _write_record(root, "notes", record)


def _matches(value: float, operator: str, threshold: float) -> bool:
    return {
        "at_least": value >= threshold, "at_most": value <= threshold,
        "greater_than": value > threshold, "less_than": value < threshold,
        "equals": value == threshold,
    }[operator]


def record_manager_reported_outcome(
    root: str | Path, *, note_id: str, value: float, match_date: str,
    reported_by: str, evidence_note: str,
) -> str:
    """Store one explicitly manager-reported result for a structured claim.

    This is a local observation, not an official or independently verified
    statistic. It is kept separate from provider-derived match evidence.
    """
    notes = {_record_id(item): item for item in _read_records(root, "notes")}
    note = notes.get(note_id)
    if note is None:
        raise ValueError("Observation note was not found in the local immutable store.")
    claim = note.get("claim")
    if not isinstance(claim, dict):
        raise ValueError("A manager-reported outcome requires a structured claim.")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
        raise ValueError("Outcome value must be a finite, nonnegative number.")
    try:
        parsed_match_date = datetime.strptime(match_date, "%Y-%m-%d").date()
        note_time = datetime.fromisoformat(str(note["created_at_utc"]).replace("Z", "+00:00"))
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError("Outcome match date or note timestamp is invalid.") from exc
    if parsed_match_date <= note_time.date():
        raise ValueError("Outcome must be for a match after the observation was recorded.")
    if parsed_match_date > datetime.now(timezone.utc).date():
        raise ValueError("A future match cannot be recorded as an outcome.")
    if not isinstance(reported_by, str) or not reported_by.strip():
        raise ValueError("Outcome reporter is required.")
    if not isinstance(evidence_note, str) or not evidence_note.strip():
        raise ValueError("Describe how the outcome was observed or checked.")
    record = {
        "schema_version": "1.0", "note_id": note_id,
        "season": note["season"], "target_fixture_id": claim["target_fixture_id"],
        "fpl_player_id": claim["fpl_player_id"], "metric": claim["metric"],
        "value": float(value), "match_date": parsed_match_date.isoformat(),
        "reported_by": reported_by.strip(), "evidence_note": evidence_note.strip(),
        "evidence_type": "MANAGER_REPORTED_UNVERIFIED", "captured_at_utc": _utc_now(),
    }
    existing = [item for item in _read_records(root, "manual_outcomes") if item.get("note_id") == note_id]
    if existing:
        current = existing[0]
        comparable = {key: item for key, item in record.items() if key != "captured_at_utc"}
        prior = {key: item for key, item in current.items() if key != "captured_at_utc"}
        if comparable == prior:
            return _record_id(current)
        raise ValueError("A different manager-reported outcome already exists for this claim; it was preserved.")
    return _write_record(root, "manual_outcomes", record)


def evaluate_user_observation(
    root: str | Path, note_id: str, observations: Iterable[PlayerMatchObservation],
) -> dict[str, Any]:
    """Evaluate a structured user claim against exact-season verified source evidence."""
    notes = {_record_id(item): item for item in _read_records(root, "notes")}
    note = notes.get(note_id)
    if note is None:
        raise ValueError("Observation note was not found in the local immutable store.")
    claim = note.get("claim")
    verdict = "INSUFFICIENT_DATA"
    checked: list[dict[str, Any]] = []
    skipped_pre_note = False
    if isinstance(claim, dict):
        note_time = datetime.fromisoformat(str(note["created_at_utc"]).replace("Z", "+00:00"))
        for row in observations:
            if (row.season != note["season"] or row.source_id == ""
                    or row.fixture_id != claim.get("target_fixture_id")
                    or (claim.get("source_id") and row.source_id != claim["source_id"])
                    or (claim.get("source_player_id")
                        and row.source_player_id != claim["source_player_id"])):
                continue
            mapped = resolve_verified_mapping(
                root, source_id=row.source_id, season=row.season,
                source_player_id=row.source_player_id,
            )
            if mapped != claim["fpl_player_id"]:
                continue
            try:
                match_day = datetime.fromisoformat(row.match_date).date()
                retrieved_at = datetime.fromisoformat(row.retrieved_at_utc.replace("Z", "+00:00"))
            except (TypeError, ValueError):
                continue
            if retrieved_at.tzinfo is None:
                continue
            if match_day <= note_time.date() or retrieved_at <= note_time:
                skipped_pre_note = True
                continue
            measured = getattr(row, claim["metric"], None)
            if measured is None:
                checked.append({"fixture_id": row.fixture_id, "value": None,
                                "evidence_sha256": row.raw_bundle_sha256})
            else:
                checked.append({"fixture_id": row.fixture_id, "value": float(measured),
                                "match_date": row.match_date,
                                "retrieved_at_utc": row.retrieved_at_utc,
                                "matches": _matches(float(measured), claim["operator"], claim["threshold"]),
                                "evidence_sha256": row.raw_bundle_sha256})
        source_known = [item for item in checked if item["value"] is not None]
        # A manual report is a useful way to start a private learning ledger
        # when no compatible source row exists, but it must never masquerade
        # as provider evidence or double-count a provider result.
        if not source_known:
            manual_outcomes = [item for item in _read_records(root, "manual_outcomes")
                               if item.get("note_id") == note_id]
            if manual_outcomes:
                checked = []
            for item in manual_outcomes:
                checked.append({
                    "fixture_id": item["target_fixture_id"], "value": item["value"],
                    "match_date": item["match_date"], "reported_by": item["reported_by"],
                    "evidence_note": item["evidence_note"],
                    "evidence_type": item["evidence_type"],
                    "matches": _matches(float(item["value"]), claim["operator"], claim["threshold"]),
                })
        known = [item for item in checked if item["value"] is not None]
        outcomes = [item["matches"] for item in known]
        if outcomes and len(outcomes) == len(checked) and all(outcomes):
            verdict = "AGREE"
        elif outcomes and len(outcomes) == len(checked) and not any(outcomes):
            verdict = "DISAGREE"
        elif outcomes:
            verdict = "PARTIALLY_AGREE"
    result = {
        "schema_version": "1.0", "note_id": note_id, "evaluated_at_utc": _utc_now(),
        "channel": "AI_RULE_BASED", "verdict": verdict,
        "evidence": checked, "evidence_count": len(checked),
        "reason": (
            "Deterministic comparison against exact target-fixture evidence. Check each evidence_type; manager-reported values are not independently verified."
            if checked else
            "Only pre-note or same-day target-fixture data is present; it cannot score this forecast."
            if skipped_pre_note else
            "No post-note evidence matched the target fixture and an explicitly verified season-specific player mapping."
        ),
    }
    result_id = _write_record(root, "evaluations", result)
    return {"evaluation_id": result_id, **result}


def list_user_observations(root: str | Path) -> list[dict[str, Any]]:
    return _read_records(root, "notes")


def list_source_reviews(root: str | Path, *, note_id: str | None = None) -> list[dict[str, Any]]:
    """List append-only human reviews of source-linked notes."""
    reviews = _read_records(root, "source_reviews")
    if note_id is not None:
        reviews = [item for item in reviews if item.get("note_id") == note_id]
    return reviews


def record_source_review(
    root: str | Path, *, note_id: str, status: str, reviewer: str, evidence_note: str,
) -> str:
    """Append a human review without changing the source note or FPL engine."""
    notes = {_record_id(item): item for item in _read_records(root, "notes")}
    note = notes.get(note_id)
    if note is None:
        raise ValueError("Observation note was not found in the local immutable store.")
    if not isinstance(note.get("source_evidence"), dict):
        raise ValueError("A source review requires a note with linked source evidence.")
    if not isinstance(status, str) or status not in _SOURCE_REVIEW_STATUSES:
        raise ValueError("Choose SUPPORTS_SUMMARY, CONTRADICTS_SUMMARY, or UNCERTAIN.")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Reviewer name is required.")
    if not isinstance(evidence_note, str) or not evidence_note.strip():
        raise ValueError("Describe what you checked before recording a source review.")
    return _write_record(root, "source_reviews", {
        "schema_version": "1.0", "note_id": note_id,
        "reviewed_at_utc": _utc_now(), "reviewer": reviewer.strip(),
        "status": status, "evidence_note": evidence_note.strip(),
        "evidence_type": "HUMAN_REVIEW",
    })


def list_evaluations(root: str | Path) -> list[dict[str, Any]]:
    return _read_records(root, "evaluations")


def list_manager_reported_outcomes(root: str | Path) -> list[dict[str, Any]]:
    """List private manager-reported outcomes without treating them as verified data."""
    return _read_records(root, "manual_outcomes")


def record_user_assessment(root: str | Path, *, note_id: str, verdict: str) -> str:
    """Append the manager's own evidence assessment, separate from the rule verdict."""
    if verdict not in _VERDICTS:
        raise ValueError("Unsupported USER assessment.")
    notes = {_record_id(item) for item in _read_records(root, "notes")}
    if note_id not in notes:
        raise ValueError("Observation note was not found in the local immutable store.")
    return _write_record(root, "evaluations", {
        "schema_version": "1.0", "note_id": note_id, "evaluated_at_utc": _utc_now(),
        "channel": "USER", "verdict": verdict, "evidence": [],
        "reason": "Manager-entered assessment; kept separate from source-derived verdicts.",
    })


def combine_assessments(root: str | Path, *, note_id: str, user_verdict: str,
                        ai_verdict: str, user_assessment_id: str,
                        ai_assessment_id: str) -> dict[str, Any]:
    """Append a transparent combined assessment; disagreement never hides either input."""
    if user_verdict not in _VERDICTS or ai_verdict not in _VERDICTS:
        raise ValueError("Unsupported USER or AI assessment.")
    notes = {_record_id(item) for item in _read_records(root, "notes")}
    if note_id not in notes:
        raise ValueError("Observation note was not found in the local immutable store.")
    evaluations = {_record_id(item): item for item in _read_records(root, "evaluations")}
    user_record, ai_record = evaluations.get(user_assessment_id), evaluations.get(ai_assessment_id)
    if (user_record is None or user_record.get("note_id") != note_id or user_record.get("channel") != "USER"
            or user_record.get("verdict") != user_verdict):
        raise ValueError("USER assessment reference does not match the submitted assessment.")
    if (ai_record is None or ai_record.get("note_id") != note_id or ai_record.get("channel") != "AI_RULE_BASED"
            or ai_record.get("verdict") != ai_verdict):
        raise ValueError("AI assessment reference does not match the submitted assessment.")
    if user_verdict == "INSUFFICIENT_DATA" or ai_verdict == "INSUFFICIENT_DATA":
        combined = "INSUFFICIENT_DATA"
    elif user_verdict == ai_verdict:
        combined = user_verdict
    else:
        combined = "PARTIALLY_AGREE"
    record = {
        "schema_version": "1.0", "note_id": note_id, "evaluated_at_utc": _utc_now(),
        "channel": "COMBINED", "verdict": combined,
        "user_verdict": user_verdict, "ai_verdict": ai_verdict,
        "user_assessment_id": user_assessment_id, "ai_assessment_id": ai_assessment_id,
        "reason": "Combined result preserves the independent USER and AI_RULE_BASED assessments.",
    }
    record_id = _write_record(root, "evaluations", record)
    return {"evaluation_id": record_id, **record}
