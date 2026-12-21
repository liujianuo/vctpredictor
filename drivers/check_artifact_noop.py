"""P42 artifact no-op gate: skip volatile-only predictions commits.

Compares the freshly exported site artifact with the previously
committed one and decides whether a commit is warranted. A refresh run
that changes only the volatile fields — top-level ``generated_at`` and,
when ``home`` is an object, ``home.window_start`` and
``home.window_end`` — is skipped so the bot makes far fewer commits
(fewer Vercel deploys, fewer non-fast-forward rejections).

Decision rules (D8), evaluated in order; the first match wins:

1.  Current missing, unreadable, invalid JSON or non-object -> commit
    (reason "current artifact unreadable").
2.  Previous missing, empty, unreadable, invalid JSON or non-object ->
    commit (reason "no previous artifact").
3.  Deep copies with the volatile paths removed differ -> commit
    (reason "content changed").
4.  Either ``generated_at`` is unparseable, or
    ``current.generated_at - previous.generated_at`` is at least the
    heartbeat (default 24 h) -> commit (reason "heartbeat: <N>h since
    the committed artifact", or an unparseable-generated_at reason).
5.  Otherwise -> skip (reason "only generated_at/home window moved").

The driver prints one line ``artifact-noop: commit|skip — reason`` and
writes ``commit=true|false`` and ``reason=`` to ``--github-output`` when
asked. Exit codes: 0 for any decision (commit or skip), 2 for a usage
error. It imports only the standard library so the refresh job needs no
extra dependencies beyond the Python setup it already performs.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_OK_EXIT = 0

_DEFAULT_HEARTBEAT_HOURS = 24.0


def _sanitize_reason(text: str) -> str:
    """Collapse a reason string to one line and a bounded length.

    Collapses every whitespace run (including ``\\r``/``\\n``) to a single
    space and truncates to 300 characters, so the reason is always a
    legal single-line ``$GITHUB_OUTPUT`` value and a tidy summary line.
    Copied from :func:`drivers.check_event_window._sanitize_reason` so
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
    to UTC. Copied locally from :mod:`drivers.check_event_window` so the
    driver has no driver-to-driver import.

    Args:
        value: The raw timestamp (normally a string; other types are
            treated as unparseable rather than raising).

    Returns:
        The parsed aware-UTC :class:`datetime.datetime`, or ``None`` for
        empty, non-string, or otherwise unparseable input.

    Raises:
        Nothing; invalid input yields ``None``.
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


def _format_hours(hours: float) -> str:
    """Format an elapsed-hours number compactly for the heartbeat reason.

    Args:
        hours: Elapsed hours (non-negative in normal use).

    Returns:
        An integer string when ``hours`` is within ``1e-9`` of a whole
        number (e.g. ``"24"``), otherwise one decimal place (e.g.
        ``"25.5"``).

    Raises:
        Nothing; pure formatting.
    """
    rounded = round(hours)
    if abs(hours - rounded) < 1e-9:
        return str(int(rounded))
    return f"{hours:.1f}"


def _load_object(path: str) -> dict | None:
    """Load a JSON object tolerantly, returning ``None`` on any failure.

    Reads ``path`` as UTF-8 text and parses it as JSON; a missing,
    unreadable, empty, invalid-JSON or non-object file returns ``None``
    instead of raising so the driver can treat it as unreadable.

    Args:
        path: Path to the JSON artifact file.

    Returns:
        The parsed dict when the file is readable valid JSON with an
        object root, otherwise ``None``.

    Raises:
        Nothing; every read/parse/shape failure becomes ``None``.
    """
    artifact_path = Path(path)
    if not artifact_path.exists():
        return None
    try:
        text = artifact_path.read_text(encoding="utf-8")
    except OSError:
        return None
    if not text.strip():
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    return data


def _without_volatile_fields(artifact: dict) -> dict:
    """Return a deep copy of an artifact with volatile paths removed.

    Removes top-level ``generated_at`` and, when ``home`` is an object,
    ``home.window_start`` and ``home.window_end``. The input is never
    mutated.

    Args:
        artifact: The parsed predictions.json object.

    Returns:
        A deep-copied dict with the volatile keys removed.

    Raises:
        Nothing for a valid dict artifact.
    """
    clone = copy.deepcopy(artifact)
    clone.pop("generated_at", None)
    home = clone.get("home")
    if isinstance(home, dict):
        home.pop("window_start", None)
        home.pop("window_end", None)
    return clone


def decide(
    previous: dict | None,
    current: dict | None,
    *,
    heartbeat_hours: float = _DEFAULT_HEARTBEAT_HOURS,
) -> tuple[bool, str]:
    """Decide commit/skip under D8's five rules, in order.

    Args:
        previous: The previously committed artifact dict, or ``None``
            when it is missing/unreadable/invalid.
        current: The freshly exported artifact dict, or ``None`` when it
            is missing/unreadable/invalid.
        heartbeat_hours: The maximum age gap between the two artifacts'
            ``generated_at`` values before a volatile-only change is
            still committed (default 24).

    Returns:
        A ``(commit, reason)`` tuple: ``commit`` is ``True`` when the
        artifact should be committed, and ``reason`` is the one-line
        description of the matching rule.

    Raises:
        Nothing; total over the dict/None inputs and any finite
        ``heartbeat_hours``.
    """
    if current is None:
        return (True, "current artifact unreadable")
    if previous is None:
        return (True, "no previous artifact")
    if _without_volatile_fields(previous) != _without_volatile_fields(
        current
    ):
        return (True, "content changed")

    previous_generated = parse_utc_naive(previous.get("generated_at"))
    current_generated = parse_utc_naive(current.get("generated_at"))
    if previous_generated is None or current_generated is None:
        return (True, "heartbeat: generated_at unparseable")

    elapsed = current_generated - previous_generated
    if elapsed >= timedelta(hours=heartbeat_hours):
        hours = elapsed.total_seconds() / 3600
        reason = (
            f"heartbeat: {_format_hours(hours)}h since the committed "
            "artifact"
        )
        return (True, reason)
    return (False, "only generated_at/home window moved")


def _parse_heartbeat(value: str) -> float:
    """Parse and validate a ``--heartbeat-hours`` argument.

    Args:
        value: The raw command-line string.

    Returns:
        A finite non-negative heartbeat in hours.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a finite number
            of at least 0.
    """
    try:
        hours = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"invalid heartbeat {value!r}: expected a number >= 0"
        ) from exc
    if not math.isfinite(hours) or hours < 0:
        raise argparse.ArgumentTypeError(
            f"invalid heartbeat {value!r}: expected a finite number >= 0"
        )
    return hours


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the check_artifact_noop.py command line.

    Args:
        argv: The argument list to parse; ``None`` uses ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``previous`` (``str``),
        ``current`` (``str``), ``heartbeat_hours`` (``float``),
        ``summary`` (``str | None``) and ``github_output``
        (``str | None``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behaviour,
            exiting 2 for a usage error).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Decide whether a refreshed predictions.json should be "
            "committed, skipping volatile-only generated_at/home-window "
            "changes unless the heartbeat elapsed."
        )
    )
    parser.add_argument(
        "--previous",
        required=True,
        help="path to the previously committed predictions.json",
    )
    parser.add_argument(
        "--current",
        required=True,
        help="path to the freshly generated predictions.json",
    )
    parser.add_argument(
        "--heartbeat-hours",
        type=_parse_heartbeat,
        default=_DEFAULT_HEARTBEAT_HOURS,
        help=(
            "maximum volatile-only age gap before committing "
            f"(default: {_DEFAULT_HEARTBEAT_HOURS:g})"
        ),
    )
    parser.add_argument(
        "--summary",
        default=None,
        help="optional file to append the single decision line to "
        "(the $GITHUB_STEP_SUMMARY contract)",
    )
    parser.add_argument(
        "--github-output",
        default=None,
        help="optional file to append commit= and reason= lines to "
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
    """Run the artifact no-op gate and return its exit code.

    Loads both artifacts tolerantly, decides commit/skip, prints one
    ``artifact-noop: commit|skip — reason`` line on stdout, appends the
    same line to ``--summary`` and ``commit=``/``reason=`` lines to
    ``--github-output`` when asked, and returns 0.

    Args:
        argv: The argument list; ``None`` uses ``sys.argv[1:]``.

    Returns:
        ``0`` for any commit/skip decision.

    Raises:
        SystemExit: On a usage error (argparse exits 2).
        OSError: Propagated from :func:`_append_text` when the
            ``--summary`` or ``--github-output`` file cannot be opened
            for append.
    """
    args = parse_args(argv)
    previous = _load_object(args.previous)
    current = _load_object(args.current)
    commit, reason = decide(
        previous, current, heartbeat_hours=args.heartbeat_hours
    )
    reason = _sanitize_reason(reason)

    decision = "commit" if commit else "skip"
    line = f"artifact-noop: {decision} — {reason}"
    print(line)

    if args.summary:
        _append_text(args.summary, line + "\n")
    if args.github_output:
        _append_text(
            args.github_output,
            f"commit={'true' if commit else 'false'}\n"
            f"reason={reason}\n",
        )

    return _OK_EXIT


if __name__ == "__main__":
    sys.exit(main())
