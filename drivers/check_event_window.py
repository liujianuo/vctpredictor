"""P25 event-window gate: decide whether the six-hourly cron should refresh.

A companion to :mod:`drivers.check_artifact_delta`, with the roles
reversed: this driver owns the ``event_window`` section of
``automation.json`` and reads the committed ``predictions.json`` only
tolerantly (a missing/invalid artifact is a *skip reason*, never a
traceback). It is the pure decision half of the two-stage workflow — the
``gate`` job runs it every six hours, and only when it prints ``run``
does the full ``refresh`` job start.

Decision rules (D1), evaluated in order; the first match wins:

1.  Config ``event_window.enabled`` is false → skip, reason "disabled".
2.  The committed artifact is missing, empty, not valid JSON, has a
    non-object root, or lacks a ``fixtures`` list → skip, with the
    reason. The weekly run bootstraps/repairs the artifact; the gate
    never acts on an artifact it cannot read.
3.  ``generated_at`` parses as UTC and is ``>= S`` (the window start) →
    skip, reason "already refreshed this window". An unparseable
    ``generated_at`` does *not* skip, because a refresh repairs it.
4.  At least one fixture has a parseable ``scheduled_at`` in
    ``[S + lead, S + lead + interval)`` → run. Otherwise → skip, reason
    "no fixture in window" (plus the count of unparseable
    ``scheduled_at`` values, when any).

Exit codes: 0 for any decision (run or skip), 1 for a configuration
error (message on stderr), 2 for a usage error. The driver imports only
the standard library so the ``gate`` job needs no ``pip install``.

The configuration lives in the repo-root ``automation.json`` alongside
``artifact_delta``. ``S`` is ``now`` floored to a multiple of
``cron_interval_hours`` in UTC, and the runner clock (or ``--now``, for
tests) is authoritative.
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
) -> tuple[bool, str]:
    """Decide run/skip under D1's four rules, in order.

    ``artifact`` is either the parsed artifact dict (from
    :func:`load_artifact`) or a pre-computed skip reason string (D1 rule
    2). The rules are evaluated top to bottom and the first match wins.

    Args:
        config: The normalised config dict from :func:`load_config`.
        artifact: The parsed artifact dict, or a skip-reason string.
        now: The runner's clock (aware, any timezone).

    Returns:
        A ``(run, reason)`` tuple: ``run`` is ``True`` only for D1 rule
        4's in-window match; ``reason`` is a one-line description.

    Raises:
        Nothing; total over valid config and the dict/str artifact union.
    """
    if not config["enabled"]:
        return (False, "disabled")

    if isinstance(artifact, str):
        return (False, artifact)

    interval = config["cron_interval_hours"]
    lead = config["lead_hours"]
    start = window_start(now, interval)

    generated = parse_utc_naive(artifact.get("generated_at"))
    if generated is not None and generated >= start:
        return (False, "already refreshed this window")

    window_lo = start + timedelta(hours=lead)
    window_hi = start + timedelta(hours=lead + interval)
    ignored = 0
    for fixture in artifact.get("fixtures", []):
        scheduled = parse_utc_naive(
            fixture.get("scheduled_at") if isinstance(fixture, dict) else None
        )
        if scheduled is None:
            ignored += 1
            continue
        if window_lo <= scheduled < window_hi:
            return (True, "fixture in window")

    reason = "no fixture in window"
    if ignored:
        reason += f" ({ignored} unparseable scheduled_at)"
    return (False, reason)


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
        (``str | None``) and ``github_output`` (``str | None``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behaviour,
            which exits 2 for a usage error).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Decide whether the six-hourly event-window cron should run "
            "the refresh pipeline, under decision D1's rules, printing "
            "one run/skip line and optionally appending GitHub-output "
            "and summary lines."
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
        help="optional file to append run= and reason= lines to "
        "(the $GITHUB_OUTPUT contract)",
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

    Loads the config (exit 1 on error), loads the artifact tolerantly,
    decides run/skip, prints one ``event-window: run|skip — reason`` line
    on stdout, appends the same line to ``--summary`` and
    ``run=``/``reason=`` lines to ``--github-output`` when asked, and
    returns 0/1/2 per the module docstring.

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
    run, reason = decide(config, artifact, now)
    reason = _sanitize_reason(reason)

    decision = "run" if run else "skip"
    line = f"event-window: {decision} — {reason}"
    print(line)

    if args.summary:
        _append_text(args.summary, line + "\n")
    if args.github_output:
        _append_text(
            args.github_output,
            f"run={'true' if run else 'false'}\nreason={reason}\n",
        )

    return _OK_EXIT


if __name__ == "__main__":
    sys.exit(main())
