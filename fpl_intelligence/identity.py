"""Season-scoped FPL identity catalog parsing and non-binding suggestions."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from difflib import SequenceMatcher
from io import StringIO
import re
from typing import Iterable, Mapping

MAX_FPL_CATALOG_PLAYERS = 1000


@dataclass(frozen=True)
class FPLCatalogPlayer:
    fpl_player_id: int
    player_name: str
    club: str
    position: str | None = None


def parse_fpl_catalog_csv(text: str) -> tuple[FPLCatalogPlayer, ...]:
    """Parse a small, user-provided season catalogue; IDs are never inferred from names."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The FPL season catalogue CSV is empty.")
    if len(text.encode("utf-8")) > 2_000_000:
        raise ValueError("Season catalogue CSV exceeds the 2 MB limit.")
    reader = csv.DictReader(StringIO(text))
    required = {"fpl_player_id", "player_name", "club"}
    headers = set(reader.fieldnames or ())
    if not required.issubset(headers):
        raise ValueError("Catalogue CSV requires fpl_player_id,player_name,club headers.")
    players: list[FPLCatalogPlayer] = []
    seen: set[int] = set()
    for line_number, row in enumerate(reader, start=2):
        raw_id = (row.get("fpl_player_id") or "").strip()
        if re.fullmatch(r"[1-9][0-9]*", raw_id) is None:
            raise ValueError(f"Catalogue row {line_number} needs a positive whole-number FPL ID.")
        player_id = int(raw_id)
        if player_id in seen:
            raise ValueError(f"Catalogue contains duplicate FPL player ID {player_id}.")
        name = (row.get("player_name") or "").strip()
        club = (row.get("club") or "").strip()
        position = (row.get("position") or "").strip() or None
        if not name or not club:
            raise ValueError(f"Catalogue row {line_number} needs a player name and club for review.")
        players.append(FPLCatalogPlayer(player_id, name, club, position))
        seen.add(player_id)
        if len(players) > MAX_FPL_CATALOG_PLAYERS:
            raise ValueError(f"Season catalogue exceeds the {MAX_FPL_CATALOG_PLAYERS}-player safety limit.")
    if not players:
        raise ValueError("The FPL season catalogue contains no player rows.")
    return tuple(players)


def validate_fpl_player_id_for_season(
    season: str, fpl_player_id: int, catalog_season: str,
    players: Iterable[FPLCatalogPlayer],
) -> bool:
    """Return true only for an exact positive ID present in the exact-season catalogue."""
    if not isinstance(season, str) or not season.strip() or season != catalog_season:
        return False
    if type(fpl_player_id) is not int or fpl_player_id < 1:
        return False
    return any(type(player.fpl_player_id) is int and player.fpl_player_id == fpl_player_id
               for player in players)


def suggest_mapping_candidates(
    source_player_name: str, source_club: str, source_position: str | None,
    players: Iterable[FPLCatalogPlayer], *, limit: int = 5,
) -> tuple[tuple[FPLCatalogPlayer, float, tuple[str, ...]], ...]:
    """Rank display-only candidates; callers must require an explicit human selection."""
    if limit < 1:
        return ()
    source_name = _normalise(source_player_name)
    source_team = _normalise(source_club)
    source_role = _normalise(source_position or "")
    if not source_name:
        return ()
    results = []
    for player in players:
        target_name = _normalise(player.player_name)
        if not target_name:
            continue
        similarity = SequenceMatcher(None, source_name, target_name).ratio()
        team_match = bool(source_team) and source_team == _normalise(player.club)
        role_match = bool(source_role) and source_role == _normalise(player.position or "")
        if similarity < 0.72 and not (similarity >= 0.58 and team_match):
            continue
        reasons = []
        if source_name == target_name:
            reasons.append("exact name")
        elif similarity >= 0.72:
            reasons.append("similar name")
        if team_match:
            reasons.append("same club")
        if role_match:
            reasons.append("same position")
        score = similarity + (0.12 if team_match else 0.0) + (0.04 if role_match else 0.0)
        results.append((player, min(score, 1.16), tuple(reasons)))
    results.sort(key=lambda item: (-item[1], item[0].fpl_player_id))
    return tuple(results[:limit])


def catalog_players_from_records(records: Iterable[Mapping[str, object]]) -> tuple[FPLCatalogPlayer, ...]:
    """Validate persisted catalogue rows without coercing IDs or guessing identity."""
    players = []
    seen = set()
    for record in records:
        player_id = record.get("fpl_player_id")
        name = record.get("player_name")
        club = record.get("club")
        position = record.get("position")
        if type(player_id) is not int or player_id < 1:
            raise ValueError("Persisted FPL catalogue contains an invalid player ID.")
        if player_id in seen:
            raise ValueError("Persisted FPL catalogue contains a duplicate player ID.")
        if not isinstance(name, str) or not name.strip() or not isinstance(club, str) or not club.strip():
            raise ValueError("Persisted FPL catalogue contains a missing player name or club.")
        if position is not None and not isinstance(position, str):
            raise ValueError("Persisted FPL catalogue contains an invalid position.")
        players.append(FPLCatalogPlayer(player_id, name.strip(), club.strip(), position.strip() if position else None))
        seen.add(player_id)
        if len(players) > MAX_FPL_CATALOG_PLAYERS:
            raise ValueError(f"Persisted FPL catalogue exceeds the {MAX_FPL_CATALOG_PLAYERS}-player safety limit.")
    return tuple(players)


def _normalise(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (value or "").casefold()))
