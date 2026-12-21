"""P42 event-window gate: decide whether a cadence tick should refresh.

A companion to :mod:`drivers.check_artifact_delta`, with the roles
reversed: this driver owns the ``event_window`` section of
``automation.json`` and reads the committed ``predictions.json``
tolerantly (a missing/invalid artifact is a *skip reason*, never a
traceback). It is the pure decision half of the two-stage workflow — the
``gate`` job runs it every 30 minutes (cron ``13,43 * * * *``), and only
when it prints ``run`` does the full ``refresh`` job start.

Decision rules (D6), evaluated in order; the first match wins:

1.  Config ``event_window.enabled`` is false -> skip, reason "disabled"
    (mode ``none``).
2.  The artifact is missing, empty, invalid JSON, has a non-object root,
    or lacks a ``fixtures`` list -> skip, with the reason (mode
    ``none``). The weekly run bootstraps/repairs the artifact.
3.  Backoff (mode ``backoff``): a failure stamp whose ``started_at``
    parses backs off while its age is under ``blocked_backoff_hours``
    (6 h) for a pipeline exit 5 (vlr.gg block) or under
    ``failure_backoff_minutes`` (60 min) for any other failure.
4.  Event active (D3), checking artifact fixtures in order, then
    forecast-log entries in file order. The event is active when a
    fixture with a parseable ``scheduled_at`` and a ``match_id`` not in
    the artifact's ``results`` lies in
    ``[now - active_tail_hours, now + active_lead_hours)`` (E1), or a
    forecast-log entry with a parseable ``scheduled_at`` lies in
    ``[now - active_tail_hours, now]`` and its ``match_id`` has no
    result (E2). When a TBD sidecar entry has
    ``now < scheduled_at <= now + tbd_horizon_hours`` (D4), the mode is
    ``tbd`` with ``tbd_min_gap_minutes``; otherwise ``active`` with
    ``active_min_gap_minutes``. This decision is final: when inside the
    gap it skips with the "<mode> cadence" reason and never falls
    through to the lead window.
5.  Lead window (mode ``lead``): ``S = window_start(now,
    cron_interval_hours)``. If ``last_success`` (the later of the
    artifact's ``generated_at`` and a success stamp's ``started_at``) is
    ``>= S`` -> skip "already refreshed this window"; otherwise a
    fixture in ``[S + lead_hours, S + lead_hours +
    cron_interval_hours)`` -> run "fixture in window".
6.  Otherwise -> skip "no fixture in window", plus a count of
    unparseable ``scheduled_at`` values when any (mode ``none``).

Malformed TBD sidecar or forecast-log input is skipped leniently and
adds a short note to the reason; a missing file is silent.

Exit codes: 0 for any decision (run or skip), 1 for a configuration
error (message on stderr), 2 for a usage error. The driver imports only
the standard library so the ``gate`` job needs no ``pip install``.

The configuration lives in the repo-root ``automation.json`` alongside
``artifact_delta``. ``S`` is ``now`` floored to a multiple of
``cron_interval_hours`` in UTC for the legacy lead window only, and the
runner clock (or ``--now``, for tests) is authoritative.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_DEFAULT_ARTIFACT_PATH = "data/v1/predictions.json"
_DEFAULT_CONFIG_PATH = "automation.json"

_OK_EXIT = 0
_CONFIG_ERROR_EXIT = 1
_USAGE_EXIT = 2

# The shipped defaults (documented in README §14.8).
_DEFAULT_CRON_INTERVAL_HOURS = 6
_DEFAULT_LEAD_HOURS = 6
_DEFAULT_ACTIVE_LEAD_HOURS = 2
_DEFAULT_ACTIVE_TAIL_HOURS = 8
_DEFAULT_ACTIVE_MIN_GAP_MINUTES = 45
_DEFAULT_TBD_HORIZON_HOURS = 12
_DEFAULT_TBD_MIN_GAP_MINUTES = 20
_DEFAULT_FAILURE_BACKOFF_MINUTES = 60
_DEFAULT_BLOCKED_BACKOFF_HOURS = 6

# The only interval values that tile a 24-hour day (D9).
_ALLOWED_INTERVALS = {1, 2, 3, 4, 6, 8, 12}
_MAX_LEAD_HOURS = 48

_EVENT_WINDOW_KEYS = {
    "enabled",
    "cron_interval_hours",
    "lead_hours",
    "active_lead_hours",
    "active_tail_hours",
    "active_min_gap_minutes",
    "tbd_horizon_hours",
    "tbd_min_gap_minutes",
    "failure_backoff_minutes",
    "blocked_backoff_hours",
}

_INT_RANGES = {
    "active_lead_hours": (
        _DEFAULT_ACTIVE_LEAD_HOURS, 0, 24,
    ),
    "active_tail_hours": (
        _DEFAULT_ACTIVE_TAIL_HOURS, 1, 24,
    ),
    "active_min_gap_minutes": (
        _DEFAULT_ACTIVE_MIN_GAP_MINUTES, 1, 180,
    ),
    "tbd_horizon_hours": (
        _DEFAULT_TBD_HORIZON_HOURS, 1, 24,
    ),
    "tbd_min_gap_minutes": (
        _DEFAULT_TBD_MIN_GAP_MINUTES, 1, 60,
    ),
    "failure_backoff_minutes": (
        _DEFAULT_FAILURE_BACKOFF_MINUTES, 0, 720,
    ),
    "blocked_backoff_hours": (
        _DEFAULT_BLOCKED_BACKOFF_HOURS, 0, 48,
    ),
}


def _sanitize_reason(text: str) -> str:
    """Collapse a reason string to one line and a bounded length.

    Collapses every whitespace run (including ``\r``/``\n``) to a single
    space and truncates to 300 characters, so the reason is always a
    legal single-line ``$GITHUB_OUTPUT`` value and a tidy summary line.
    Copied from :func:`drivers.check_artifact_delta._sanitize_reason` so
    this driver stays stdlib-only and import-light.

    Args:
        text: The raw reason string.

    Returns:
        The sanitised one-line reason, at most 300 characters.
    """
    return " ".join(text.split())[:300]


def parse_utc_naive(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp into an aware UTC :class:`datetime`.

    The wire contract ships offset-less strings meant as UTC, so an
    offset-less value is read as UTC (never the runner's local time); a
    value with an explicit ``Z``/``z`` or ``±HH:MM`` offset is converted
    to UTC. This is the Python mirror of the frontend's
    ``parseNaiveUtc``.

    Args:
        value: The raw timestamp (normally a string; other types are
            treated as unparseable rather than raising).

    Returns:
        The parsed aware-UTC :class:`datetime.datetime`, or ``None`` for
        empty, non-string, or otherwise unparseable input.

    Raises:
        Nothing; invalid input yields ``None`` so callers degrade to a
        skip/count rather than an exception.
    """
    if not isinstance(value, str):
        return None
    trimmed = value.strip()
    if not trimmed:
        return None
    candidate = trimmed
    if candidate.endswith(("Z", "z")):
        candidate = candidate[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)  # noqa: UP017
    else:
        parsed = parsed.astimezone(timezone.utc)  # noqa: UP017
    return parsed


def window_start(now: datetime, interval_hours: int) -> datetime:
    """Floor ``now`` to the start of its UTC window of ``interval_hours``.

    ``S`` is the whole-hour boundary ``00/06/12/18`` for the shipped
    interval of 6 (D1). Flooring to the hour boundary means a delayed
    start (under one interval) still lands in the intended window.

    Args:
        now: The runner's clock (any timezone; converted to UTC).
        interval_hours: The window width in whole hours.

    Returns:
        An aware-UTC :class:`datetime.datetime` at the window start
        (minutes/seconds/microseconds zeroed).

    Raises:
        Nothing for the validated positive integer intervals.
    """
    now_utc = now.astimezone(timezone.utc)  # noqa: UP017
    hour = (now_utc.hour // interval_hours) * interval_hours
    return now_utc.replace(hour=hour, minute=0, second=0, microsecond=0)


def _format_wire_ts(value: datetime) -> str:
    """Format an aware datetime as a naive-UTC second-precision string.

    Args:
        value: The parsed aware :class:`datetime.datetime`.

    Returns:
        A naive-UTC ISO-8601 string with second precision, matching the
        wire format used by ``predictions.json`` and the sidecar.

    Raises:
        Nothing for a valid aware datetime.
    """
    return (
        value.astimezone(timezone.utc)  # noqa: UP017
        .replace(tzinfo=None)
        .isoformat(timespec="seconds")
    )


def load_tbd_fixtures(
    path: str,
) -> tuple[list[tuple[str, datetime]], str | None]:
    """Load the timestamp-free TBD sidecar tolerantly.

    A missing file is normal before the first refresh and yields an
    empty list with no note. Empty, unreadable, invalid JSON, an
    unsupported schema version or a wrong root shape yields an empty
    list and a short note. Malformed entries inside a valid list are
    skipped and counted in the note; valid entries are de-duplicated by
    ``match_id`` (first wins) and sorted by ``(scheduled_at,
    match_id)``.

    Args:
        path: Path to the ``tbd_fixtures.json`` sidecar.

    Returns:
        A ``(entries, note)`` tuple where ``entries`` is a list of
        ``(match_id, scheduled_at)`` pairs with aware-UTC datetimes and
        ``note`` is ``None`` or a short one-line note string.

    Raises:
        Nothing; every read/parse/shape failure becomes an empty list
        and a note.
    """
    sidecar = Path(path)
    if not sidecar.exists():
        return [], None
    try:
        text = sidecar.read_text(encoding="utf-8")
    except OSError as exc:
        return [], f"tbd sidecar ignored: unreadable ({exc})"
    if not text.strip():
        return [], "tbd sidecar ignored: empty"
    try:
        data = json.loads(text)
    except ValueError:
        return [], "tbd sidecar ignored: not valid JSON"
    if not isinstance(data, dict):
        return [], "tbd sidecar ignored: root is not an object"
    if data.get("schema_version") != 1:
        return [], "tbd sidecar ignored: unsupported schema_version"
    entries = data.get("tbd_fixtures")
    if not isinstance(entries, list):
        return [], "tbd sidecar ignored: no tbd_fixtures list"
    loaded: list[tuple[str, datetime]] = []
    seen: set[str] = set()
    malformed = 0
    for entry in entries:
        if not isinstance(entry, dict):
            malformed += 1
            continue
        match_id = entry.get("match_id")
        scheduled = parse_utc_naive(entry.get("scheduled_at"))
        if (
            not isinstance(match_id, str)
            or not match_id
            or scheduled is None
        ):
            malformed += 1
            continue
        if match_id in seen:
            continue
        seen.add(match_id)
        loaded.append((match_id, scheduled))
    loaded.sort(key=lambda item: (item[1], item[0]))
    note = None
    if malformed:
        note = f"tbd sidecar: {malformed} malformed entries skipped"
    return loaded, note


def load_forecast_entries(
    path: str,
) -> tuple[list[tuple[str, datetime]], str | None]:
    """Load the committed forecast log tolerantly.

    A missing file is normal before the first refresh and yields an
    empty list with no note. Each non-empty line is parsed as a JSON
    object; a line that is not JSON, not an object, lacks a string
    ``match_id`` or has an unparseable ``scheduled_at`` is counted as
    malformed and skipped. Valid entries are returned in file order.

    Args:
        path: Path to ``forecast_log.jsonl``.

    Returns:
        A ``(entries, note)`` tuple where ``entries`` is a list of
        ``(match_id, scheduled_at)`` pairs with aware-UTC datetimes and
        ``note`` is ``None`` or ``"forecast log: <N> malformed lines
        skipped"``.

    Raises:
        Nothing; every read/parse/shape failure is counted or becomes a
        note.
    """
    log_path = Path(path)
    if not log_path.exists():
        return [], None
    try:
        text = log_path.read_text(encoding="utf-8")
    except OSError as exc:
        return [], f"forecast log ignored: unreadable ({exc})"
    loaded: list[tuple[str, datetime]] = []
    malformed = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            malformed += 1
            continue
        if not isinstance(obj, dict):
            malformed += 1
            continue
        match_id = obj.get("match_id")
        scheduled = parse_utc_naive(obj.get("scheduled_at"))
        if (
            not isinstance(match_id, str)
            or not match_id
            or scheduled is None
        ):
            malformed += 1
            continue
        loaded.append((match_id, scheduled))
    note = None
    if malformed:
        note = f"forecast log: {malformed} malformed lines skipped"
    return loaded, note


def load_stamp(path: str) -> dict | None:
    """Load the Actions-cache refresh stamp tolerantly (D7).

    A missing, empty, unreadable, invalid or non-object stamp yields
    ``None`` (fail-open: the caller falls back to ``generated_at``). A
    valid object returns a normalised dict; an unknown ``outcome`` is
    treated as ``None`` and an unparseable ``started_at`` as ``None``.

    Args:
        path: Path to ``.refresh-stamp/last_attempt.json``.

    Returns:
        ``None`` when the stamp is absent or unusable, otherwise a dict
        with keys ``started_at`` (aware-UTC ``datetime | None``),
        ``outcome`` (``"success"``, ``"failure"`` or ``None``) and
        ``pipeline_rc`` (``str``, empty when absent).

    Raises:
        Nothing; every read/parse/shape failure becomes ``None`` or a
        normalised value.
    """
    stamp_path = Path(path)
    if not stamp_path.exists():
        return None
    try:
        text = stamp_path.read_text(encoding="utf-8")
        if not text.strip():
            return None
        data = json.loads(text)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    outcome = data.get("outcome")
    if outcome not in ("success", "failure"):
        outcome = None
    started_at = parse_utc_naive(data.get("started_at"))
    raw_rc = data.get("pipeline_rc")
    if isinstance(raw_rc, str):
        pipeline_rc = raw_rc
    elif isinstance(raw_rc, int) and not isinstance(raw_rc, bool):
        pipeline_rc = str(raw_rc)
    else:
        pipeline_rc = ""
    return {
        "started_at": started_at,
        "outcome": outcome,
        "pipeline_rc": pipeline_rc,
    }


def _results_ids(artifact: dict) -> set[str]:
    """Extract the string match ids from an artifact's results list.

    Args:
        artifact: The parsed predictions.json dict.

    Returns:
        A set of string ``match_id`` values from ``artifact["results"]``;
        non-list results and non-string ids are ignored.

    Raises:
        Nothing.
    """
    results = artifact.get("results")
    if not isinstance(results, list):
        return set()
    ids: set[str] = set()
    for result in results:
        if not isinstance(result, dict):
            continue
        match_id = result.get("match_id")
        if isinstance(match_id, str):
            ids.add(match_id)
    return ids


def _is_bool(value: Any) -> bool:
    """Return whether ``value`` is exactly a ``bool``.

    Args:
        value: The value to test.

    Returns:
        ``True`` for ``bool``, otherwise ``False``.
    """
    return isinstance(value, bool)


def _validated_int(
    section: dict, key: str, default: int, low: int, high: int
) -> int:
    """Validate one optional integer config key against an inclusive range.

    Args:
        section: The parsed ``event_window`` JSON object.
        key: The config key to read (missing takes ``default``).
        default: The value used when ``key`` is absent.
        low: The inclusive minimum allowed value.
        high: The inclusive maximum allowed value.

    Returns:
        The validated integer value.

    Raises:
        ValueError: If the value is not an ``int``, is a ``bool``, or
            falls outside ``[low, high]``.
    """
    value = section.get(key, default)
    if not isinstance(value, int) or _is_bool(value):
        raise ValueError(f"{key} must be an int, got {value!r}")
    if not low <= value <= high:
        raise ValueError(f"{key} must be in [{low}, {high}], got {value}")
    return value


def load_config(path: str) -> dict:
    """Load and strictly validate the ``event_window`` config (P25/P42).

    Reads ``path``, parses it as JSON, then validates the top-level
    ``event_window`` section so a malformed config fails the run loudly
    (exit 1) instead of silently mis-gating. The unrelated
    ``artifact_delta`` and ``map_pool_drift`` top-level sections are
    accepted but not validated here —
    :mod:`drivers.check_artifact_delta` and
    :mod:`drivers.check_map_pool_drift` own them. Missing optional keys
    take their shipped defaults; unknown keys are rejected.
    ``cron_interval_hours`` now names only the legacy lead-window width
    (the cron itself ticks every 30 minutes).

    Args:
        path: Path to the automation config JSON file.

    Returns:
        A dict with the ten validated keys: ``enabled`` (``bool``),
        ``cron_interval_hours`` (``int``), ``lead_hours`` (``int``),
        ``active_lead_hours``, ``active_tail_hours``,
        ``active_min_gap_minutes``, ``tbd_horizon_hours``,
        ``tbd_min_gap_minutes``, ``failure_backoff_minutes`` and
        ``blocked_backoff_hours`` (all ``int``).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        json.JSONDecodeError: If ``path`` is not valid JSON.
        TypeError: If the root or the ``event_window`` section is not a
            JSON object.
        ValueError: On any other validation failure — an unknown
            top-level or ``event_window`` key, a non-bool ``enabled``, a
            non-int (or bool) ``cron_interval_hours``/``lead_hours``, an
            interval not in :data:`_ALLOWED_INTERVALS`, a lead outside
            ``[0, 48]``, any of the seven P42 keys outside its allowed
            range or not an int (or is a bool), or
            ``tbd_min_gap_minutes > active_min_gap_minutes``.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(
            f"automation config root must be an object, got "
            f"{type(raw).__name__}"
        )
    unknown_top = set(raw) - {
        "artifact_delta", "event_window", "map_pool_drift",
    }
    if unknown_top:
        raise ValueError(
            f"unknown top-level config key(s): {sorted(unknown_top)}"
        )
    section = raw.get("event_window")
    if not isinstance(section, dict):
        raise TypeError("'event_window' must be an object")
    unknown_keys = set(section) - _EVENT_WINDOW_KEYS
    if unknown_keys:
        raise ValueError(
            f"unknown event_window config key(s): {sorted(unknown_keys)}"
        )

    enabled = section.get("enabled", True)
    if not _is_bool(enabled):
        raise ValueError(f"enabled must be a bool, got {enabled!r}")

    interval = section.get(
        "cron_interval_hours", _DEFAULT_CRON_INTERVAL_HOURS
    )
    if not isinstance(interval, int) or _is_bool(interval):
        raise ValueError(
            f"cron_interval_hours must be an int, got {interval!r}"
        )
    if interval not in _ALLOWED_INTERVALS:
        raise ValueError(
            f"cron_interval_hours must divide 24 "
            f"({sorted(_ALLOWED_INTERVALS)}), got {interval}"
        )

    lead = section.get("lead_hours", _DEFAULT_LEAD_HOURS)
    if not isinstance(lead, int) or _is_bool(lead):
        raise ValueError(f"lead_hours must be an int, got {lead!r}")
    if not 0 <= lead <= _MAX_LEAD_HOURS:
        raise ValueError(
            f"lead_hours must be in [0, {_MAX_LEAD_HOURS}], got {lead}"
        )

    result = {
        "enabled": enabled,
        "cron_interval_hours": interval,
        "lead_hours": lead,
    }
    for key, (default, low, high) in _INT_RANGES.items():
        result[key] = _validated_int(section, key, default, low, high)
    if result["tbd_min_gap_minutes"] > result["active_min_gap_minutes"]:
        raise ValueError(
            "tbd_min_gap_minutes must be <= active_min_gap_minutes, got "
            f"{result['tbd_min_gap_minutes']} > "
            f"{result['active_min_gap_minutes']}"
        )
    return result


def load_artifact(path: str) -> dict | str:
    """Load the committed predictions.json tolerantly (D1 rule 2).

    Returns the parsed artifact dict when it is a JSON object with a
    ``fixtures`` list, or a one-line skip reason string otherwise — never
    raising — because the gate must decide "skip" on an unreadable
    artifact, not crash.

    Args:
        path: Path to the committed predictions.json file.

    Returns:
        The parsed artifact dict, or a skip-reason string (missing,
        empty, unreadable, invalid JSON, non-object root, or no
        ``fixtures`` list).

    Raises:
        Nothing; every read/parse/shape failure becomes a reason string.
    """
    artifact_path = Path(path)
    if not artifact_path.exists():
        return "artifact missing"
    try:
        text = artifact_path.read_text(encoding="utf-8")
    except OSError as exc:
        return f"artifact unreadable: {exc}"
    if not text.strip():
        return "artifact empty"
    try:
        data = json.loads(text)
    except ValueError as exc:
        return f"artifact not valid JSON: {exc}"
    if not isinstance(data, dict):
        return f"artifact root is not an object, got {type(data).__name__}"
    if not isinstance(data.get("fixtures"), list):
        return "artifact has no fixtures list"
    return data


def decide(
    config: dict,
    artifact: dict | str,
    now: datetime,
    *,
    tbd_fixtures=(),
    forecast_entries=(),
    stamp=None,
) -> tuple[bool, str, str]:
    """Decide run/skip/mode under D6's rules, in order.

    ``artifact`` is either the parsed artifact dict (from
    :func:`load_artifact`) or a pre-computed skip reason string (D6
    rule 2). The rules are evaluated top to bottom and the first match
    wins. The active/TBD decision is final: it never falls through to
    the lead window when inside its minimum gap.

    Args:
        config: The normalised config dict from :func:`load_config`.
        artifact: The parsed artifact dict, or a skip-reason string.
        now: The runner's clock (aware, any timezone).
        tbd_fixtures: Pairs ``(match_id, scheduled_at)`` from
            :func:`load_tbd_fixtures`; malformed or non-pair entries are
            ignored.
        forecast_entries: Pairs ``(match_id, scheduled_at)`` from
            :func:`load_forecast_entries`, in file order.
        stamp: The normalised dict from :func:`load_stamp`, or ``None``
            when no stamp is available.

    Returns:
        A ``(run, reason, mode)`` tuple: ``run`` is ``True`` only when a
        refresh should run; ``reason`` is a one-line description; and
        ``mode`` is one of ``"backoff"``, ``"tbd"``, ``"active"``,
        ``"lead"`` or ``"none"``.

    Raises:
        Nothing; total over valid config and the dict/str artifact union.
    """
    if not config["enabled"]:
        return (False, "disabled", "none")

    if isinstance(artifact, str):
        return (False, artifact, "none")

    now_utc = now.astimezone(timezone.utc)  # noqa: UP017

    if isinstance(stamp, dict) and stamp.get("outcome") == "failure":
        started = stamp.get("started_at")
        if started is not None:
            age = now_utc - started.astimezone(timezone.utc)  # noqa: UP017
            pipeline_rc = stamp.get("pipeline_rc") or ""
            if pipeline_rc == "5":
                limit = timedelta(
                    hours=config["blocked_backoff_hours"]
                )
                if age < limit:
                    hours = age.total_seconds() / 3600
                    reason = (
                        "backoff: last attempt was blocked by vlr.gg "
                        f"(exit 5) {hours:.1f}h ago"
                    )
                    return (False, reason, "backoff")
            else:
                limit = timedelta(
                    minutes=config["failure_backoff_minutes"]
                )
                if age < limit:
                    minutes = int(age.total_seconds() // 60)
                    reason = (
                        "backoff: last attempt failed "
                        f"{minutes} min ago"
                    )
                    return (False, reason, "backoff")

    generated = parse_utc_naive(artifact.get("generated_at"))
    last_success = generated
    if isinstance(stamp, dict) and stamp.get("outcome") == "success":
        stamp_started = stamp.get("started_at")
        if stamp_started is not None and (
            last_success is None or stamp_started > last_success
        ):
            last_success = stamp_started

    tail_lo = now_utc - timedelta(hours=config["active_tail_hours"])
    lead_hi = now_utc + timedelta(hours=config["active_lead_hours"])
    results_ids = _results_ids(artifact)
    active_match = None
    for fixture in artifact.get("fixtures", []):
        if not isinstance(fixture, dict):
            continue
        match_id = fixture.get("match_id")
        scheduled = parse_utc_naive(fixture.get("scheduled_at"))
        if not isinstance(match_id, str) or scheduled is None:
            continue
        if match_id in results_ids:
            continue
        if tail_lo <= scheduled < lead_hi:
            active_match = (match_id, scheduled)
            break
    if active_match is None:
        for match_id, scheduled in forecast_entries:
            if not isinstance(match_id, str) or scheduled is None:
                continue
            if match_id in results_ids:
                continue
            if tail_lo <= scheduled <= now_utc:
                active_match = (match_id, scheduled)
                break

    if active_match is not None:
        horizon_hi = now_utc + timedelta(hours=config["tbd_horizon_hours"])
        tbd_match = None
        for match_id, scheduled in tbd_fixtures:
            if not isinstance(match_id, str) or scheduled is None:
                continue
            if now_utc < scheduled <= horizon_hi:
                tbd_match = (match_id, scheduled)
                break
        if tbd_match is not None:
            mode = "tbd"
            gap = config["tbd_min_gap_minutes"]
            run_reason = (
                f"same-day TBD fixture {tbd_match[0]} at "
                f"{_format_wire_ts(tbd_match[1])}; event active "
                f"(match {active_match[0]} at "
                f"{_format_wire_ts(active_match[1])})"
            )
        else:
            mode = "active"
            gap = config["active_min_gap_minutes"]
            run_reason = (
                f"event active (match {active_match[0]} at "
                f"{_format_wire_ts(active_match[1])})"
            )
        if last_success is None or (
            now_utc - last_success >= timedelta(minutes=gap)
        ):
            return (True, run_reason, mode)
        minutes = int((now_utc - last_success).total_seconds() // 60)
        skip_reason = (
            f"{mode} cadence: refreshed {minutes} min ago "
            f"(min gap {gap})"
        )
        return (False, skip_reason, mode)

    interval = config["cron_interval_hours"]
    lead = config["lead_hours"]
    start = window_start(now, interval)
    if last_success is not None and last_success >= start:
        return (False, "already refreshed this window", "lead")

    window_lo = start + timedelta(hours=lead)
    window_hi = start + timedelta(hours=lead + interval)
    ignored = 0
    for fixture in artifact.get("fixtures", []):
        scheduled = parse_utc_naive(
            fixture.get("scheduled_at")
            if isinstance(fixture, dict)
            else None
        )
        if scheduled is None:
            ignored += 1
            continue
        if window_lo <= scheduled < window_hi:
            return (True, "fixture in window", "lead")

    reason = "no fixture in window"
    if ignored:
        reason += f" ({ignored} unparseable scheduled_at)"
    return (False, reason, "none")


def _parse_now_arg(value: str) -> datetime:
    """Parse a ``--now`` value, raising an argparse usage error on bad input.

    Argparse ``type=`` callables that raise
    :class:`argparse.ArgumentTypeError` make a bad value a usage error
    (exit 2), matching the driver's contract for a malformed ``--now``.

    Args:
        value: The ``--now`` string to parse.

    Returns:
        The parsed aware-UTC :class:`datetime.datetime`.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a parseable
            ISO-8601 timestamp.
    """
    parsed = parse_utc_naive(value)
    if parsed is None:
        raise argparse.ArgumentTypeError(
            f"invalid --now value {value!r}: expected an ISO-8601 timestamp"
        )
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the check_event_window.py command line.

    Args:
        argv: The argument list to parse; ``None`` uses ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``artifact`` (``str``), ``config``
        (``str``), ``now`` (``datetime | None``), ``summary``
        (``str | None``), ``github_output`` (``str | None``),
        ``tbd_fixtures`` (``str``), ``forecast_log`` (``str``) and
        ``stamp`` (``str | None``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behaviour,
            which exits 2 for a usage error).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Decide whether a 30-minute event-window cadence tick should "
            "run the refresh pipeline, under decision D6's rules, "
            "printing one run/skip line and optionally appending "
            "GitHub-output and summary lines."
        )
    )
    parser.add_argument(
        "--artifact",
        default=_DEFAULT_ARTIFACT_PATH,
        help="path to the committed predictions.json "
        f"(default: {_DEFAULT_ARTIFACT_PATH})",
    )
    parser.add_argument(
        "--config",
        default=_DEFAULT_CONFIG_PATH,
        help=f"path to the automation config JSON "
        f"(default: {_DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--now",
        type=_parse_now_arg,
        default=None,
        help="the runner clock as an ISO-8601 timestamp (tests only; "
        "default: the actual UTC time at run time)",
    )
    parser.add_argument(
        "--summary",
        default=None,
        help="optional file to append the single run/skip line to "
        "(the $GITHUB_STEP_SUMMARY contract)",
    )
    parser.add_argument(
        "--github-output",
        default=None,
        help="optional file to append run=, reason= and mode= lines to "
        "(the $GITHUB_OUTPUT contract)",
    )
    parser.add_argument(
        "--tbd-fixtures",
        default="data/v1/tbd_fixtures.json",
        help="path to the timestamp-free TBD sidecar "
        "(default: data/v1/tbd_fixtures.json)",
    )
    parser.add_argument(
        "--forecast-log",
        default="data/v1/forecast_log.jsonl",
        help="path to the committed forecast log "
        "(default: data/v1/forecast_log.jsonl)",
    )
    parser.add_argument(
        "--stamp",
        default=None,
        help="optional path to the Actions-cache refresh stamp; omitted "
        "means no stamp is read",
    )
    return parser.parse_args(argv)


def _append_text(path: str, text: str) -> None:
    """Append ``text`` to ``path`` (the GITHUB_OUTPUT/SUMMARY contract).

    Args:
        path: The file path to append to (created if missing).
        text: The text to append.

    Returns:
        None.

    Raises:
        OSError: If the file cannot be opened for append.
    """
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(text)


def main(argv: list[str] | None = None) -> int:
    """Run the event-window gate and return its exit code.

    Loads the config (exit 1 on error), loads the artifact, TBD
    sidecar and forecast log tolerantly, loads the optional stamp,
    decides run/skip/mode, appends any loader notes to the reason,
    prints one ``event-window: run|skip — reason [mode]`` line on
    stdout, appends the same line to ``--summary`` and
    ``run=``/``reason=``/``mode=`` lines to ``--github-output`` when
    asked, and returns 0/1/2 per the module docstring.

    Args:
        argv: The argument list; ``None`` uses ``sys.argv[1:]``.

    Returns:
        ``0`` for any run/skip decision, ``1`` for a configuration
        error, ``2`` for a usage error.

    Raises:
        OSError: Propagated from :func:`_append_text` when the
            ``--summary`` or ``--github-output`` file cannot be opened
            for append.
    """
    args = parse_args(argv)

    try:
        config = load_config(args.config)
    except (OSError, ValueError, TypeError) as exc:
        print(
            f"event-window: ERROR — invalid config: {exc}",
            file=sys.stderr,
        )
        return _CONFIG_ERROR_EXIT

    now = (
        args.now
        if args.now is not None
        else datetime.now(timezone.utc)  # noqa: UP017 — 3.10 parity
    )

    artifact = load_artifact(args.artifact)
    tbd_fixtures, tbd_note = load_tbd_fixtures(args.tbd_fixtures)
    forecast_entries, forecast_note = load_forecast_entries(
        args.forecast_log
    )
    stamp = load_stamp(args.stamp) if args.stamp is not None else None
    run, reason, mode = decide(
        config,
        artifact,
        now,
        tbd_fixtures=tbd_fixtures,
        forecast_entries=forecast_entries,
        stamp=stamp,
    )
    for note in (tbd_note, forecast_note):
        if note:
            reason += f" ({note})"
    reason = _sanitize_reason(reason)

    decision = "run" if run else "skip"
    line = f"event-window: {decision} — {reason} [{mode}]"
    print(line)

    if args.summary:
        _append_text(args.summary, line + "\n")
    if args.github_output:
        _append_text(
            args.github_output,
            f"run={'true' if run else 'false'}\n"
            f"reason={reason}\nmode={mode}\n",
        )

    return _OK_EXIT


if __name__ == "__main__":
    sys.exit(main())
