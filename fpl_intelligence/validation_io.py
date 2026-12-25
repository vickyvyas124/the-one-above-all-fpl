"""Strict CSV import helpers for the Phase 5 walk-forward evaluator.

Input is supplied by the user. This module does not fetch or construct FPL
forecasts, outcomes, identity links, or candidate model data.
"""
from __future__ import annotations

import csv
import io

from .validation_types import WalkForwardForecast


REQUIRED_COLUMNS = (
    "season", "gameweek", "fpl_player_id", "deadline_utc",
    "feature_available_at_utc", "candidate_trained_through_utc",
    "baseline_points", "candidate_points", "actual_points",
    "actual_available_at_utc", "candidate_version", "candidate_artifact_sha256",
)
OPTIONAL_COLUMNS = ("official_ep_next", "ep_next_available_at_utc")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_ROWS = 50_000


class ValidationImportError(ValueError):
    """A user-provided Phase 5 CSV is malformed or exceeds safe limits."""


def walk_forward_csv_template() -> bytes:
    """Return an empty CSV header for user-provided candidate evaluations."""
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\n").writerow((*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS))
    return stream.getvalue().encode("utf-8")


def _required(row: dict[str, str | None], field: str, row_number: int) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValidationImportError(f"Row {row_number}: {field} is required.")
    return value.strip()


def _integer(row: dict[str, str | None], field: str, row_number: int) -> int:
    value = _required(row, field, row_number)
    try:
        return int(value)
    except ValueError as exc:
        raise ValidationImportError(f"Row {row_number}: {field} must be an integer.") from exc


def _number(row: dict[str, str | None], field: str, row_number: int,
            *, optional: bool = False) -> float | None:
    value = row.get(field)
    if optional and (value is None or not value.strip()):
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValidationImportError(f"Row {row_number}: {field} is required.")
    try:
        return float(value.strip())
    except ValueError as exc:
        raise ValidationImportError(f"Row {row_number}: {field} must be numeric.") from exc


def parse_walk_forward_csv(payload: bytes | str) -> tuple[WalkForwardForecast, ...]:
    """Parse strict, user-supplied forecast/outcome rows without filling gaps."""
    if isinstance(payload, bytes):
        if len(payload) > MAX_UPLOAD_BYTES:
            raise ValidationImportError("CSV upload exceeds the 5 MB limit.")
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValidationImportError("CSV must be UTF-8 encoded.") from exc
    elif isinstance(payload, str):
        if len(payload.encode("utf-8")) > MAX_UPLOAD_BYTES:
            raise ValidationImportError("CSV upload exceeds the 5 MB limit.")
        text = payload.lstrip("\ufeff")
    else:
        raise ValidationImportError("CSV content must be bytes or text.")

    try:
        reader = csv.DictReader(io.StringIO(text, newline=""))
        columns = reader.fieldnames
        if columns is None:
            raise ValidationImportError("CSV header is missing.")
        if len(columns) != len(set(columns)):
            raise ValidationImportError("CSV contains duplicate column names.")
        missing = [name for name in REQUIRED_COLUMNS if name not in columns]
        unknown = [name for name in columns if name not in (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS)]
        if missing:
            raise ValidationImportError(f"CSV is missing required columns: {', '.join(missing)}.")
        if unknown:
            raise ValidationImportError(f"CSV contains unsupported columns: {', '.join(unknown)}.")

        rows: list[WalkForwardForecast] = []
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValidationImportError(f"Row {row_number}: more values than header columns.")
            if len(rows) >= MAX_ROWS:
                raise ValidationImportError(f"CSV exceeds the {MAX_ROWS:,}-row limit.")
            ep_next = _number(row, "official_ep_next", row_number, optional=True)
            ep_timestamp = row.get("ep_next_available_at_utc")
            if isinstance(ep_timestamp, str):
                ep_timestamp = ep_timestamp.strip() or None
            rows.append(WalkForwardForecast(
                season=_required(row, "season", row_number),
                gameweek=_integer(row, "gameweek", row_number),
                fpl_player_id=_integer(row, "fpl_player_id", row_number),
                deadline_utc=_required(row, "deadline_utc", row_number),
                feature_available_at_utc=_required(row, "feature_available_at_utc", row_number),
                candidate_trained_through_utc=_required(row, "candidate_trained_through_utc", row_number),
                baseline_points=_number(row, "baseline_points", row_number),
                candidate_points=_number(row, "candidate_points", row_number),
                actual_points=_number(row, "actual_points", row_number),
                actual_available_at_utc=_required(row, "actual_available_at_utc", row_number),
                candidate_version=_required(row, "candidate_version", row_number),
                candidate_artifact_sha256=_required(row, "candidate_artifact_sha256", row_number),
                official_ep_next=ep_next,
                ep_next_available_at_utc=ep_timestamp,
            ))
        return tuple(rows)
    except csv.Error as exc:
        raise ValidationImportError(f"CSV could not be parsed: {exc}") from exc
