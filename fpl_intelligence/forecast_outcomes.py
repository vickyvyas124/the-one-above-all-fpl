"""Read-only links from exact Co-Pilot claims to saved FPL forecast outcomes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Iterable, Mapping


@dataclass(frozen=True)
class ForecastOutcomeLink:
    status: str
    season: str
    gameweek: int
    fpl_player_id: int
    model_version: str
    forecast_created_utc: str | None = None
    deadline_utc: str | None = None
    forecast_points: float | None = None
    actual_points: float | None = None


def _whole_number(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        result = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if result.tzinfo is None or result.utcoffset() is None:
        return None
    return result.astimezone(timezone.utc)


def _finite_nonnegative(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) and result >= 0 else None


def find_forecast_outcome(
    rows: Iterable[Mapping[str, object]], *, season: str, gameweek: int,
    fpl_player_id: int, model_version: str, deadline_utc: str,
) -> ForecastOutcomeLink:
    """Match one exact snapshot key and reject post-deadline or ambiguous rows.

    Rows are read from the existing frozen forecast log. This function never
    fetches data, writes the log, or affects production FPL recommendations.
    """
    if not isinstance(season, str) or not season.strip():
        raise ValueError("An exact forecast season is required.")
    if type(gameweek) is not int or not 1 <= gameweek <= 38:
        raise ValueError("Gameweek must be an exact integer from 1 to 38.")
    if type(fpl_player_id) is not int or fpl_player_id < 1:
        raise ValueError("FPL player ID must be a positive exact integer.")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("An exact forecast model version is required.")
    deadline = _timestamp(deadline_utc)
    if deadline is None:
        raise ValueError("Forecast deadline must be a timezone-aware ISO 8601 timestamp.")
    expected = ForecastOutcomeLink(
        status="NO_MATCHING_SNAPSHOT", season=season.strip(), gameweek=gameweek,
        fpl_player_id=fpl_player_id, model_version=model_version.strip(),
        deadline_utc=deadline.isoformat(),
    )
    matches = [row for row in rows if (
        str(row.get("season", "")).strip() == season.strip()
        and _whole_number(row.get("gameweek")) == gameweek
        and _whole_number(row.get("player_id")) == fpl_player_id
        and str(row.get("model_version", "")).strip() == model_version.strip()
    )]
    if not matches:
        return expected
    if len(matches) != 1:
        return ForecastOutcomeLink(**{**expected.__dict__, "status": "AMBIGUOUS_SNAPSHOT"})

    row = matches[0]
    created = _timestamp(row.get("forecast_created_utc"))
    if created is None or created >= deadline:
        return ForecastOutcomeLink(
            **{**expected.__dict__, "status": "SNAPSHOT_NOT_PREDEADLINE",
               "forecast_created_utc": str(row.get("forecast_created_utc") or "") or None}
        )
    forecast_points = _finite_nonnegative(row.get("projection_model"))
    if forecast_points is None:
        return ForecastOutcomeLink(
            **{**expected.__dict__, "status": "INVALID_FORECAST",
               "forecast_created_utc": created.isoformat()}
        )
    raw_actual = row.get("actual_points")
    actual_missing = (raw_actual is None or isinstance(raw_actual, str) and not raw_actual.strip()
                      or isinstance(raw_actual, float) and math.isnan(raw_actual))
    actual_points = None if actual_missing else _finite_nonnegative(raw_actual)
    if not actual_missing and actual_points is None:
        return ForecastOutcomeLink(
            **{**expected.__dict__, "status": "INVALID_OUTCOME",
               "forecast_created_utc": created.isoformat(), "forecast_points": forecast_points}
        )
    return ForecastOutcomeLink(
        status="OUTCOME_RECORDED" if actual_points is not None else "AWAITING_OUTCOME",
        season=season.strip(), gameweek=gameweek, fpl_player_id=fpl_player_id,
        model_version=model_version.strip(), forecast_created_utc=created.isoformat(),
        deadline_utc=deadline.isoformat(), forecast_points=forecast_points,
        actual_points=actual_points,
    )
