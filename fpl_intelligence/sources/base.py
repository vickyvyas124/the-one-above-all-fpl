"""Provider-neutral types shared by football data-source adapters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


class SourceDataError(RuntimeError):
    """A provider response could not be safely parsed or validated."""


@dataclass(frozen=True)
class RawDocument:
    """One retained source response with retrieval and content provenance."""

    url: str
    body: bytes
    payload: Any
    retrieved_at_utc: str
    source_timestamp: str | None
    sha256: str


@dataclass(frozen=True)
class MatchBundle:
    """Raw source material for one match, ready for shared ingestion/storage."""

    source_id: str
    competition_id: int
    season_id: int
    match_id: int
    match: Mapping[str, Any] | None
    events: tuple[Mapping[str, Any], ...] | None
    lineups: tuple[Mapping[str, Any], ...] | None
    documents: Mapping[str, RawDocument]
    source_timestamp: str | None
