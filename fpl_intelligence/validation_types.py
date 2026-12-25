"""Data contracts shared by the Phase 5 evaluator and its CSV adapter."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class WalkForwardForecast:
    season: str
    gameweek: int
    fpl_player_id: int
    deadline_utc: str
    feature_available_at_utc: str
    candidate_trained_through_utc: str
    baseline_points: float
    candidate_points: float
    actual_points: float
    actual_available_at_utc: str
    candidate_version: str
    candidate_artifact_sha256: str
    official_ep_next: float | None = None
    ep_next_available_at_utc: str | None = None


@dataclass(frozen=True)
class ValidationPolicy:
    minimum_seasons: int = 2
    minimum_gameweeks_per_season: int = 6
    minimum_players_per_gameweek: int = 20
    minimum_improved_gameweek_share: float = 2 / 3

    def __post_init__(self) -> None:
        if self.minimum_seasons < 2:
            raise ValueError("Walk-forward review requires at least two seasons.")
        if self.minimum_gameweeks_per_season < 1 or self.minimum_players_per_gameweek < 3:
            raise ValueError("Validation coverage thresholds are too small.")
        if not math.isfinite(self.minimum_improved_gameweek_share) or not (
            0.5 < self.minimum_improved_gameweek_share <= 1.0
        ):
            raise ValueError("Improved-Gameweek share must be greater than one half and at most one.")


@dataclass(frozen=True)
class WalkForwardReport:
    status: str
    candidate_version: str | None
    candidate_artifact_sha256: str | None
    season_count: int
    gameweek_count: int
    player_gameweek_rows: int
    baseline_metrics: dict[str, float | int | None] | None
    candidate_metrics: dict[str, float | int | None] | None
    official_ep_next_metrics: dict[str, float | int | None] | None
    per_season: tuple[dict[str, object], ...]
    per_gameweek: tuple[dict[str, object], ...]
    gate_reasons: tuple[str, ...]
    promotion_allowed: bool = False
