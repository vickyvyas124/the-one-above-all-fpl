"""Pure helpers for transparent public squad freshness and refresh cadence."""

from __future__ import annotations

from datetime import datetime, timezone
import math


OFFICIAL_PICKS_VERIFIED = "OFFICIAL PICKS VERIFIED"
RECONSTRUCTED_FROM_PUBLIC_TRANSFERS = "RECONSTRUCTED FROM PUBLIC TRANSFERS"
MANUAL_CONFIRMATION_NEEDED = "MANUAL CONFIRMATION NEEDED"
FPL_HAS_NOT_PUBLISHED_CHANGE = "FPL HAS NOT PUBLISHED YOUR CHANGE"
MANAGER_CONFIRMED_PROVISIONAL = "MANAGER-CONFIRMED ROSTER · PROVISIONAL"


def should_refresh(now: float, last_refresh: float | None, interval_seconds: int,
                   tolerance_seconds: int = 5) -> bool:
    """Avoid losing a scheduled refresh when a timer fires a few ms early."""
    if last_refresh is None:
        return False
    values = (now, last_refresh, interval_seconds, tolerance_seconds)
    if any(isinstance(value, bool) for value in values):
        return False
    try:
        now_value = float(now)
        last_value = float(last_refresh)
        interval = float(interval_seconds)
        tolerance = float(tolerance_seconds)
    except (TypeError, ValueError, OverflowError):
        return False
    if not all(math.isfinite(value) for value in (now_value, last_value, interval, tolerance)):
        return False
    if interval <= 0 or tolerance < 0:
        return False
    return now_value - last_value >= max(0.0, interval - tolerance)


def manager_refresh_interval(deadline_utc: str | None, now: datetime | None = None) -> int:
    """Use ten-minute refreshes in the final day, hourly at other times."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        return 3600
    if not isinstance(deadline_utc, str) or not deadline_utc.strip():
        return 3600
    try:
        deadline = datetime.fromisoformat(deadline_utc.strip().replace("Z", "+00:00"))
    except ValueError:
        return 3600
    if deadline.tzinfo is None or deadline.utcoffset() is None:
        return 3600
    seconds_to_deadline = (deadline.astimezone(timezone.utc) - now.astimezone(timezone.utc)).total_seconds()
    return 600 if 0 < seconds_to_deadline <= 24 * 3600 else 3600


def choose_squad_status(*, target_verified: bool, transfers_reconstructed: bool,
                        needs_confirmation: bool, user_reported_change: bool,
                        public_target_transfer_seen: bool, manual_roster_confirmed: bool = False) -> tuple[str, str]:
    """Return a plain status and next action without changing recommendation gates."""
    if target_verified:
        return OFFICIAL_PICKS_VERIFIED, "FPL has published and validated the current Gameweek picks."
    if user_reported_change and not public_target_transfer_seen:
        return FPL_HAS_NOT_PUBLISHED_CHANGE, (
            "No matching current-Gameweek public transfer is visible yet. Check again later, "
            "or correct and confirm your roster manually."
        )
    if manual_roster_confirmed:
        return MANAGER_CONFIRMED_PROVISIONAL, (
            "Your roster is manager-confirmed for this session. Recheck it when current "
            "Gameweek picks are published."
        )
    if transfers_reconstructed and not needs_confirmation:
        return RECONSTRUCTED_FROM_PUBLIC_TRANSFERS, (
            "Review the listed public transfers. Current Gameweek picks are not published yet."
        )
    return MANUAL_CONFIRMATION_NEEDED, (
        "Public data cannot verify the current roster. Confirm or correct all transfers and "
        "chip changes before using squad recommendations."
    )


def squad_diff(previous_ids, current_ids, player_names: dict[int, str] | None = None) -> str:
    """Describe additions/removals between two observed roster snapshots."""
    if not isinstance(current_ids, (list, tuple, set)):
        return "Current squad unavailable; no comparison can be made."
    if not isinstance(previous_ids, (list, tuple, set)):
        return "No earlier squad snapshot in this dashboard session."
    previous = {int(player_id) for player_id in previous_ids}
    current = {int(player_id) for player_id in current_ids}
    incoming = sorted(current - previous)
    outgoing = sorted(previous - current)
    if not incoming and not outgoing:
        return "No squad changes observed since the previous check in this session."
    names = player_names or {}

    def label(player_id: int) -> str:
        name = str(names.get(player_id, "")).strip()
        return name or f"FPL ID {player_id}"

    changes = []
    if incoming:
        changes.append("+" + ", ".join(label(player_id) for player_id in incoming))
    if outgoing:
        changes.append("−" + ", ".join(label(player_id) for player_id in outgoing))
    return " · ".join(changes)
