"""D6 artifact delta gate (P23): sanity-check a fresh predictions.json.

Compares the freshly exported ``<output-dir>/<version>/predictions.json``
against the previously committed copy (``--previous``) and classifies
the change into one of six statuses — ``PASS``, ``SKIP``, ``RESET``,
``QUIET``, ``ALERT`` or ``FAIL`` — under the rules of decision D6. It is
a *gate*, not a writer: it never mutates the artifact; it only reads
it, prints one ``artifact-delta: <STATUS> — <reason>`` line on stdout,
optionally appends a markdown block to a ``--summary`` file (the
``$GITHUB_STEP_SUMMARY`` contract) and ``status=``/``reason=`` lines to
a ``--github-output`` file (the ``$GITHUB_OUTPUT`` contract), and exits
0/1/2 so the workflow can decide whether to commit and/or notify.

Rule order (D6), evaluated top to bottom; the first match wins:

1.  New artifact invalid (schema validation raises, or any team id is
    empty/whitespace-only) → ``FAIL``.
2.  No previous committed artifact (``--previous`` empty/absent, or the
    file missing/empty, or present-but-unparseable/schema-invalid) →
    ``SKIP`` (the unparseable/invalid case logs a loud warning — a
    broken committed copy is not this run's fault).
3.  ``--baseline-reset`` → ``RESET``.
4.  ``new_n == 0 and old_n > 0``: inside an off-season window →
    ``QUIET``; otherwise with ``--tracked-events/--registry-version``
    and no ongoing selected event → ``QUIET``; otherwise → ``ALERT``.
5.  ``new_n == 0 and old_n == 0`` → ``PASS``.
6.  ``old_n == 0 and new_n > 0`` → ``PASS`` (season resumed; no ratio).
7.  Count margin: ``delta = |new_n - old_n|`` and
    ``delta > max(min_count_change_abs, max_count_change_fraction *
    old_n)`` → ``FAIL``.
8.  Team set: ``jaccard(old_teams, new_teams) < min_team_jaccard`` →
    ``FAIL``.
9.  Otherwise → ``PASS``.

Exit codes: 0 for ``PASS``/``SKIP``/``RESET``/``QUIET``/``ALERT``, 1 for
``FAIL``, and 2 for a usage, configuration or unreadable-new-artifact
error.

The configuration lives in a repo-root ``automation.json`` (D5),
separate from the prediction ``config.json`` so it can never perturb
``utils.config`` or anything hashed off it. The driver imports only
``presentation.contract`` (drivers sit above presentation) plus the
standard library — never ``features/`` or ``models/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from jsonschema.exceptions import ValidationError

from drivers import event_registry as er
from presentation.contract import validate_artifact

logger = logging.getLogger(__name__)

_DEFAULT_VERSION = "v1"
_DEFAULT_OUTPUT_DIR = "data"
_DEFAULT_CONFIG_PATH = "automation.json"

# Statuses that mean "the artifact is sane enough to commit / continue".
_OK_EXIT = 0
_FAIL_EXIT = 1
_ERROR_EXIT = 2

_ARTIFACT_FILENAME = "predictions.json"
_PROVENANCE_FILENAME = "model_provenance.json"

# D6's pre-run defaults (documented in README §14.8). Chosen before any
# real run, from EMEA's week-to-week cadence reasoning.
_DEFAULT_MAX_COUNT_CHANGE_FRACTION = 0.6
_DEFAULT_MIN_COUNT_CHANGE_ABS = 4
_DEFAULT_MIN_TEAM_JACCARD = 0.2


def _parse_date(value: str, field: str) -> date:
    """Parse a strict ``YYYY-MM-DD`` string into a :class:`date`.

    Args:
        value: The date string to parse.
        field: A human label for the value, embedded in the error so a
            bad date names the config key it came from.

    Returns:
        The parsed :class:`datetime.date`.

    Raises:
        ValueError: If ``value`` is not a valid ISO-8601 calendar date.
    """
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid date for {field}: {value!r}") from exc


def _is_number(value: Any) -> bool:
    """Return whether ``value`` is an int or float (and not a bool).

    Args:
        value: The value to test.

    Returns:
        ``True`` for ``int``/``float`` (excluding ``bool``, which is an
        ``int`` subclass), otherwise ``False``.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_fraction(value: Any, field: str) -> float:
    """Validate that ``value`` is a number in ``[0, 1]`` and return it.

    Args:
        value: The value to validate.
        field: A human label for the value, embedded in any error.

    Returns:
        ``value`` as a ``float`` when it is a number in ``[0, 1]``.

    Raises:
        ValueError: If ``value`` is not a number or is outside ``[0, 1]``.
    """
    if not _is_number(value) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{field} must be a number in [0, 1], got {value!r}")
    return float(value)


def load_config(path: str) -> dict:
    """Load and strictly validate the D5 ``automation.json`` config.

    Reads ``path``, parses it as JSON, then validates every field so a
    malformed config fails the run loudly (exit 2) instead of silently
    choosing a wrong margin. The returned dict is normalised: fraction
    values become ``float`` and off-season window ``start``/``end``
    strings become :class:`datetime.date` objects.

    Args:
        path: Path to the automation config JSON file.

    Returns:
        A dict with keys ``max_count_change_fraction`` (``float``),
        ``min_count_change_abs`` (``int``/``float``, >= 0),
        ``min_team_jaccard`` (``float``), ``off_season_windows`` (a
        list of ``{"start": date, "end": date}`` dicts) and
        ``compare_common_events`` (``bool``). The unrelated
        ``event_window`` (P25) and ``map_pool_drift`` (P38) top-level
        sections are accepted but not validated here —
        :mod:`drivers.check_event_window` and
        :mod:`drivers.check_map_pool_drift` own them.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        json.JSONDecodeError: If ``path`` is not valid JSON.
        TypeError: If the root, the ``artifact_delta`` section, an
            ``off_season_windows`` entry or ``compare_common_events`` is
            not the right JSON type.
        ValueError: On any semantic violation — an unknown top-level or
            ``artifact_delta`` key, a fraction outside ``[0, 1]``, a
            negative ``min_count_change_abs``, an unknown window key, a
            bad date, or ``start > end``.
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
    section = raw.get("artifact_delta")
    if not isinstance(section, dict):
        raise TypeError("'artifact_delta' must be an object")
    unknown_keys = set(section) - {
        "max_count_change_fraction",
        "min_count_change_abs",
        "min_team_jaccard",
        "off_season_windows",
        "compare_common_events",
    }
    if unknown_keys:
        raise ValueError(
            f"unknown artifact_delta config key(s): {sorted(unknown_keys)}"
        )

    fraction = _check_fraction(
        section.get(
            "max_count_change_fraction", _DEFAULT_MAX_COUNT_CHANGE_FRACTION
        ),
        "max_count_change_fraction",
    )
    min_abs = section.get(
        "min_count_change_abs", _DEFAULT_MIN_COUNT_CHANGE_ABS
    )
    if not _is_number(min_abs) or float(min_abs) < 0:
        raise ValueError(
            f"min_count_change_abs must be a non-negative number, got "
            f"{min_abs!r}"
        )
    jaccard = _check_fraction(
        section.get("min_team_jaccard", _DEFAULT_MIN_TEAM_JACCARD),
        "min_team_jaccard",
    )

    compare_common = section.get("compare_common_events", False)
    if not isinstance(compare_common, bool):
        raise TypeError(
            "compare_common_events must be a bool, got "
            f"{compare_common!r}"
        )

    windows_raw = section.get("off_season_windows", [])
    if not isinstance(windows_raw, list):
        raise TypeError("off_season_windows must be a list")
    windows: list[dict] = []
    for i, window in enumerate(windows_raw):
        if not isinstance(window, dict):
            raise TypeError(
                f"off_season_windows[{i}] must be an object"
            )
        unknown_window = set(window) - {"start", "end"}
        if unknown_window:
            raise ValueError(
                f"off_season_windows[{i}] has unknown key(s): "
                f"{sorted(unknown_window)}"
            )
        start = _parse_date(
            window.get("start", ""), f"off_season_windows[{i}].start"
        )
        end = _parse_date(
            window.get("end", ""), f"off_season_windows[{i}].end"
        )
        if start > end:
            raise ValueError(
                f"off_season_windows[{i}].start {start.isoformat()} is "
                f"after its end {end.isoformat()}"
            )
        windows.append({"start": start, "end": end})

    return {
        "max_count_change_fraction": fraction,
        "min_count_change_abs": min_abs,
        "min_team_jaccard": jaccard,
        "off_season_windows": windows,
        "compare_common_events": compare_common,
    }


def _read_artifact(path: Path) -> dict:
    """Read and parse a predictions.json artifact (strict, new side).

    Args:
        path: Path to the new artifact file.

    Returns:
        The parsed artifact as a dict.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        OSError: If ``path`` exists but cannot be read.
        json.JSONDecodeError: If the file is not valid JSON.
        TypeError: If the parsed JSON root is not an object.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(
            f"artifact root must be an object, got {type(data).__name__}"
        )
    return data


def load_previous(path: str) -> dict | None:
    """Load the previous committed artifact, tolerantly (D6 rule 2).

    Returns ``None`` when there is no usable previous artifact: an
    empty ``path``, a missing or empty file (silent — the caller's
    ``SKIP`` reason explains it), or a present-but-unparseable or
    schema-invalid file (logged as a warning, since a broken committed
    copy is not this run's fault and failing would wedge the job).

    Args:
        path: Path to the previous artifact (``""`` means none).

    Returns:
        The parsed and schema-valid previous artifact dict, or ``None``
        when absent/unusable.

    Raises:
        Nothing; all read/parse/validation failures are converted to a
        warning plus ``None``.
    """
    if not path:
        return None
    prev_path = Path(path)
    if not prev_path.exists():
        return None
    try:
        text = prev_path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning(
            "cannot read previous artifact %s: %s; treating as absent",
            prev_path,
            exc,
        )
        return None
    if not text.strip():
        return None
    try:
        data = json.loads(text)
    except ValueError as exc:
        logger.warning(
            "previous artifact %s is not valid JSON: %s; treating as absent",
            prev_path,
            exc,
        )
        return None
    if not isinstance(data, dict):
        logger.warning(
            "previous artifact %s root is not an object; treating as absent",
            prev_path,
        )
        return None
    try:
        validate_artifact(data)
    except Exception as exc:  # noqa: BLE001 — any failure = invalid copy
        logger.warning(
            "previous artifact %s fails schema validation: %s; "
            "treating as absent",
            prev_path,
            exc,
        )
        return None
    return data


def _validation_error_reason(exc: BaseException) -> str:
    """Render a validation exception as a concise one-line reason.

    ``str(jsonschema.ValidationError)`` embeds the whole sub-schema and
    the offending instance, which can be hundreds of lines and contains
    scraped strings — too big for a step-output value and a potential
    key-injection source. This helper reduces it to the exception's own
    human ``message`` plus its JSON path, or the first line of
    ``str(exc)`` for anything else.

    Args:
        exc: The exception raised by
            :func:`presentation.contract.validate_artifact`.

    Returns:
        A single-line string of the form ``schema validation failed:
        <message> (at <json_path>)`` (the ``(at ...)`` part is omitted
        when there is no path).
    """
    if isinstance(exc, ValidationError):
        detail = exc.message
        if exc.json_path:
            detail = f"{detail} (at {exc.json_path})"
        return f"schema validation failed: {detail}"
    return f"schema validation failed: {str(exc).splitlines()[0]}"


def _sanitize_reason(text: str) -> str:
    """Collapse a reason string to one line and a bounded length.

    Collapses every whitespace run (including ``\r``/``\n``) to a single
    space and truncates to 300 characters, so the reason is always a
    legal single-line ``$GITHUB_OUTPUT`` value and a tidy summary line.

    Args:
        text: The raw reason string.

    Returns:
        The sanitised one-line reason, at most 300 characters.
    """
    return " ".join(text.split())[:300]


def _invalid_new_reason(new: dict) -> str | None:
    """Return why the new artifact is invalid, or ``None`` if valid.

    Implements D6 rule 1: schema validation via
    :func:`presentation.contract.validate_artifact`, plus the
    schema-blind empty-id case (the schema types ``id`` as a string
    with no ``minLength``, so an empty or whitespace-only team id would
    pass schema validation but is still a broken artifact).

    Args:
        new: The parsed new artifact dict.

    Returns:
        A concise one-line reason string when the artifact is invalid,
        otherwise ``None``. Schema failures are rendered via
        :func:`_validation_error_reason` so the full sub-schema/instance
        dump never reaches a sink.
    """
    try:
        validate_artifact(new)
    except Exception as exc:  # noqa: BLE001 — any validation failure = invalid
        return _validation_error_reason(exc)
    for fixture in new.get("fixtures", []):
        for team_key in ("team_a", "team_b"):
            team = fixture.get(team_key)
            team_id = team.get("id") if isinstance(team, dict) else None
            if not isinstance(team_id, str) or not team_id.strip():
                return (
                    f"fixture {fixture.get('match_id')!r} has an empty "
                    f"{team_key}.id"
                )
    return None


def team_ids(artifact: dict) -> set[str]:
    """Collect the set of team ids present in an artifact.

    Args:
        artifact: A schema-valid artifact dict.

    Returns:
        The set of ``team_a.id`` and ``team_b.id`` strings across every
        fixture. Duplicates collapse into a single element.
    """
    ids: set[str] = set()
    for fixture in artifact.get("fixtures", []):
        for team_key in ("team_a", "team_b"):
            team = fixture.get(team_key)
            if isinstance(team, dict) and "id" in team:
                ids.add(team["id"])
    return ids


def jaccard(a: set[str], b: set[str]) -> float:
    """Return the Jaccard similarity of two sets (``|a ∩ b| / |a ∪ b|``).

    Args:
        a: The first set.
        b: The second set.

    Returns:
        The Jaccard similarity in ``[0, 1]``. Both-empty is ``1.0`` by
        convention (the only case where the union would be empty).
    """
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def in_off_season(today: date, windows: list[dict]) -> bool:
    """Return whether ``today`` falls inside any off-season window.

    Args:
        today: The run date to test.
        windows: A list of ``{"start": date, "end": date}`` dicts.

    Returns:
        ``True`` when ``start <= today <= end`` for at least one window
        (both edges inclusive, per D5).
    """
    return any(window["start"] <= today <= window["end"] for window in windows)


def _event_set(artifact: dict) -> set[str]:
    """Return the set of fixture event names in an artifact.

    Args:
        artifact: A schema-valid artifact dict.

    Returns:
        The set of string ``event`` values across all fixtures.
    """
    return {
        fixture.get("event")
        for fixture in artifact.get("fixtures", [])
        if isinstance(fixture.get("event"), str)
    }


def _restrict_to_events(artifact: dict, events: set[str]) -> dict:
    """Return a shallow artifact copy keeping only ``events`` fixtures.

    Args:
        artifact: The artifact dict to restrict.
        events: The event names to keep.

    Returns:
        A new dict with the same keys and only fixtures whose ``event``
        is in ``events`` (the input artifact is not mutated).
    """
    restricted = dict(artifact)
    restricted["fixtures"] = [
        fixture
        for fixture in artifact.get("fixtures", [])
        if fixture.get("event") in events
    ]
    return restricted


def _format_event_set(events: set[str]) -> str:
    """Format an event-name set for a one-line reason string.

    Args:
        events: The event names to format.

    Returns:
        The sorted names joined by ``", "``, or ``"(none)"`` when empty.
    """
    if not events:
        return "(none)"
    return ", ".join(sorted(events))


def classify(
    new: dict,
    previous: dict | None,
    config: dict,
    baseline_reset: bool,
    today: date,
) -> tuple[str, str, dict]:
    """Classify the old→new artifact delta under D6's rule order.

    Args:
        new: The parsed new artifact dict (schema-valid and empty-id
            free — checked by rule 1 inside this function).
        previous: The parsed previous artifact dict, or ``None`` when
            there is no usable previous artifact.
        config: The normalised config dict from :func:`load_config`.
            When ``compare_common_events`` is true and both artifacts
            are non-empty, count and Jaccard rules run on the fixtures
            of events present in both artifacts.
        baseline_reset: Whether ``--baseline-reset`` was given.
        today: The run date, used only for off-season evaluation.

    Returns:
        A ``(status, reason, details)`` tuple where ``status`` is one
        of ``"PASS"``/``"SKIP"``/``"RESET"``/``"QUIET"``/``"ALERT"``/
        ``"FAIL"``, ``reason`` is a one-line human description, and
        ``details`` is a dict with ``old_n``, ``new_n`` and ``jaccard``
        (``float | None`` — set only when the team-set rule runs).
    """
    details: dict = {"old_n": 0, "new_n": 0, "jaccard": None}

    invalid_reason = _invalid_new_reason(new)
    if invalid_reason is not None:
        details["new_n"] = len(new.get("fixtures", []))
        return "FAIL", f"new artifact invalid: {invalid_reason}", details

    old_n = len(previous["fixtures"]) if previous is not None else 0
    new_n = len(new.get("fixtures", []))
    details["old_n"] = old_n
    details["new_n"] = new_n

    if previous is None:
        return (
            "SKIP",
            "no previous committed artifact; baseline established",
            details,
        )
    if baseline_reset:
        return "RESET", f"baseline reset accepted ({old_n} → {new_n})", details
    if new_n == 0 and old_n > 0:
        if in_off_season(today, config["off_season_windows"]):
            return (
                "QUIET",
                f"zero fixtures inside an off-season window (was {old_n})",
                details,
            )
        return (
            "ALERT",
            f"zero fixtures outside any off-season window (was {old_n})",
            details,
        )
    if new_n == 0 and old_n == 0:
        return "PASS", "no fixtures before or after", details
    if old_n == 0 and new_n > 0:
        return "PASS", f"season resumed (0 → {new_n} fixtures)", details

    prefix = ""
    compared_new = new
    compared_previous = previous
    if config.get("compare_common_events", False):
        old_events = _event_set(previous)
        new_events = _event_set(new)
        common = old_events & new_events
        if not common:
            return (
                "PASS",
                (
                    f"event set changed ({_format_event_set(old_events)}"
                    f" → {_format_event_set(new_events)})"
                ),
                details,
            )
        compared_previous = _restrict_to_events(previous, common)
        compared_new = _restrict_to_events(new, common)
        prefix = "common events: "

    base_n = len(compared_previous.get("fixtures", []))
    compared_n = len(compared_new.get("fixtures", []))
    margin = max(
        config["min_count_change_abs"],
        config["max_count_change_fraction"] * base_n,
    )
    delta = abs(compared_n - base_n)
    if delta > margin:
        return (
            "FAIL",
            (
                f"{prefix}fixture count changed by {delta} "
                f"({base_n} → {compared_n}) beyond margin {margin:g}"
            ),
            details,
        )

    old_teams = team_ids(compared_previous)
    new_teams = team_ids(compared_new)
    similarity = jaccard(old_teams, new_teams)
    details["jaccard"] = similarity
    if similarity < config["min_team_jaccard"]:
        return (
            "FAIL",
            (
                f"{prefix}team set Jaccard {similarity:.3f} below "
                f"minimum {config['min_team_jaccard']:g}"
            ),
            details,
        )

    return (
        "PASS",
        (
            f"{prefix}within margins (delta {delta}, "
            f"Jaccard {similarity:.3f})"
        ),
        details,
    )


def fitted_age_line(provenance_path: Path, today: date) -> str:
    """Render the fitted-artifact age line from ``model_provenance.json``.

    Reads the provenance sidecar written by the trainers and reports
    ``trained_at``, the first 12 hex chars of ``git_sha`` and the whole
    number of days between ``trained_at`` and ``today``. This is the
    decision-F cadence signal: it tells the reviewer how old the fitted
    artifacts behind the fresh export are.

    Args:
        provenance_path: Path to ``model_provenance.json``.
        today: The reference date for the age calculation.

    Returns:
        A single line like ``Fitted artifacts: trained 2026-09-05, git
        a7dedddcf3ad, age 10 days``, or
        ``Fitted artifacts: UNSTAMPED (no model_provenance.json)`` when
        the file is missing, unreadable, not valid JSON, or lacks a
        parseable ``trained_at``.
    """
    try:
        data = json.loads(provenance_path.read_text(encoding="utf-8"))
        trained_at = data["trained_at"]
        trained_date = datetime.fromisoformat(trained_at).date()
    except (OSError, ValueError, KeyError, TypeError):
        return "Fitted artifacts: UNSTAMPED (no model_provenance.json)"
    git_sha = data.get("git_sha")
    git_short = (
        git_sha[:12] if isinstance(git_sha, str) and git_sha else "unknown"
    )
    age = (today - trained_date).days
    return (
        f"Fitted artifacts: trained {trained_date.isoformat()}, "
        f"git {git_short}, age {age} days"
    )


def render_summary(
    status: str, reason: str, details: dict, age_line: str
) -> str:
    """Render the markdown summary block appended to ``--summary``.

    Args:
        status: The delta status (e.g. ``"PASS"``).
        reason: The one-line reason for the status.
        details: The ``classify`` details dict (``old_n``, ``new_n``,
            ``jaccard``).
        age_line: The fitted-artifact age line from
            :func:`fitted_age_line`.

    Returns:
        A markdown block (with a trailing blank line) covering the
        status, reason, both fixture counts, the Jaccard similarity
        (when computed) and the age line.
    """
    lines = [
        "## Artifact delta",
        "",
        f"- **Status:** {status}",
        f"- **Reason:** {reason}",
        f"- **Fixtures:** {details['old_n']} → {details['new_n']}",
    ]
    if details.get("jaccard") is not None:
        lines.append(f"- **Team Jaccard:** {details['jaccard']:.3f}")
    lines.append(f"- {age_line}")
    lines.append("")
    return "\n".join(lines)


def _append_text(path: str, text: str) -> None:
    """Append ``text`` to ``path`` (the GITHUB_STEP_SUMMARY/OUTPUT contract).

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


def _parse_today_arg(value: str) -> date:
    """Parse a ``--today`` value, raising an argparse usage error on bad input.

    Argparse ``type=`` callables that raise
    :class:`argparse.ArgumentTypeError` make a bad value a usage error
    (exit 2), which is what the driver's contract promises for a
    malformed ``--today`` — not a Python traceback.

    Args:
        value: The ``--today`` string to parse.

    Returns:
        The parsed :class:`datetime.date`.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a valid
            ISO-8601 ``YYYY-MM-DD`` date.
    """
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid --today value {value!r}: expected YYYY-MM-DD"
        ) from exc


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the check_artifact_delta.py command line.

    Args:
        argv: The argument list to parse; ``None`` uses ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (``str``),
        ``output_dir`` (``str``), ``provenance_version`` (``str | None``;
        ``None`` means ``version``), ``previous`` (``str``), ``config``
        (``str``), ``baseline_reset`` (``bool``), ``today``
        (``date | None``), ``summary`` (``str | None``),
        ``github_output`` (``str | None``), ``tracked_events``
        (``str | None``), ``registry_version`` (``str | None``) and
        ``event_policy`` (``str | None``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behaviour,
            which exits 2 for a usage error).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Compare the fresh <output-dir>/<version>/predictions.json "
            "against a previously committed copy and classify the delta "
            "under decision D6's rules, printing one status line and "
            "optionally appending a markdown summary and GitHub-output "
            "lines."
        )
    )
    parser.add_argument(
        "--version",
        default=_DEFAULT_VERSION,
        help="input subdirectory name under --output-dir (default: v1)",
    )
    parser.add_argument(
        "--output-dir",
        default=_DEFAULT_OUTPUT_DIR,
        help="parent directory the version subdirectory lives under "
        "(default: data)",
    )
    parser.add_argument(
        "--provenance-version",
        default=None,
        help=(
            "dataset version subdirectory supplying model_provenance.json "
            "for the age line; defaults to --version"
        ),
    )
    parser.add_argument(
        "--previous",
        default="",
        help="path to the previously committed predictions.json "
        "(empty string means none; default: none)",
    )
    parser.add_argument(
        "--config",
        default=_DEFAULT_CONFIG_PATH,
        help="path to the automation config JSON (default: automation.json)",
    )
    parser.add_argument(
        "--baseline-reset",
        action="store_true",
        help="accept any delta as the new baseline (D6 rule 3)",
    )
    parser.add_argument(
        "--today",
        type=_parse_today_arg,
        default=None,
        help="reference date for off-season evaluation and the fitted-"
        "artifact age (YYYY-MM-DD; default: the UTC date at run time)",
    )
    parser.add_argument(
        "--tracked-events",
        default=None,
        help=(
            "tracked-events registry path used to tell no-ongoing-event "
            "gaps apart from real fixture drops; requires "
            "--registry-version"
        ),
    )
    parser.add_argument(
        "--registry-version",
        default=None,
        help=(
            "event_discovery policy version key selecting tracked events; "
            "requires --tracked-events"
        ),
    )
    parser.add_argument(
        "--event-policy",
        default=None,
        help=(
            "event discovery policy JSON used with --tracked-events "
            "(default: event_discovery.json)"
        ),
    )
    parser.add_argument(
        "--summary",
        default=None,
        help="optional file to append a markdown summary block to "
        "(the $GITHUB_STEP_SUMMARY contract)",
    )
    parser.add_argument(
        "--github-output",
        default=None,
        help="optional file to append status= and reason= lines to "
        "(the $GITHUB_OUTPUT contract)",
    )
    args = parser.parse_args(argv)
    if (
        args.tracked_events is not None
        or args.registry_version is not None
        or args.event_policy is not None
    ) and not (
        args.tracked_events is not None
        and args.registry_version is not None
    ):
        parser.error(
            "--tracked-events and --registry-version must be given "
            "together (with optional --event-policy)"
        )
    return args


def _no_ongoing_event(
    registry_path: str, policy_path: str, version: str
) -> bool:
    """Return whether no selected tracked event is ongoing.

    Args:
        registry_path: Path to the tracked-events registry JSON.
        policy_path: Path to the event discovery policy JSON.
        version: The policy version key used to select events.

    Returns:
        ``True`` when none of the selected events has status
        ``"ongoing"``.

    Raises:
        er.EventRegistryError: If the registry or policy is invalid or
            the version is unknown (propagated from
            :mod:`drivers.event_registry`).
    """
    policy = er.load_policy(policy_path)
    registry = er.load_registry(registry_path)
    selected = er.select_events(registry, policy, version)
    return not any(event.status == "ongoing" for event in selected)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the artifact delta gate and return its exit code.

    Loads the config (exit 2 on error), reads the new artifact (exit 2
    on missing/unparseable), loads the previous artifact tolerantly,
    classifies the delta, and when a drop to zero would ALERT with
    ``--tracked-events/--registry-version`` it loads the registry
    (invalid registry exits 2) and turns the status to QUIET when no
    selected event is ongoing. It prints one ``artifact-delta:`` status
    line on stdout, appends the summary/age line (provenance from
    ``--provenance-version``) and GitHub-output lines when asked, and
    returns 0/1/2 per the module docstring.

    Args:
        argv: The argument list; ``None`` uses ``sys.argv[1:]``.

    Returns:
        ``0`` for ``PASS``/``SKIP``/``RESET``/``QUIET``/``ALERT``, ``1``
        for ``FAIL``, ``2`` for a usage/config/unreadable-new-artifact
        error.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s: %(message)s"
    )

    # `timezone.utc` (not the 3.11+ `UTC` alias) keeps Python 3.10 parity
    # with ci.yml / refresh.yml; ruff's UP017 disagrees, so it is suppressed.
    today = (
        args.today
        if args.today
        else datetime.now(timezone.utc).date()  # noqa: UP017
    )

    try:
        config = load_config(args.config)
    except (OSError, ValueError, TypeError) as exc:
        print(
            f"artifact-delta: ERROR — invalid config: {exc}",
            file=sys.stderr,
        )
        return _ERROR_EXIT

    new_path = Path(args.output_dir) / args.version / _ARTIFACT_FILENAME
    try:
        new = _read_artifact(new_path)
    except (OSError, ValueError, TypeError) as exc:
        print(
            f"artifact-delta: ERROR — cannot read new artifact "
            f"{new_path}: {exc}",
            file=sys.stderr,
        )
        return _ERROR_EXIT

    previous = load_previous(args.previous)
    status, reason, details = classify(
        new, previous, config, args.baseline_reset, today
    )
    if (
        status == "ALERT"
        and details["new_n"] == 0
        and details["old_n"] > 0
        and args.tracked_events is not None
    ):
        policy_path = (
            args.event_policy
            if args.event_policy is not None
            else str(er.DEFAULT_POLICY_PATH)
        )
        try:
            quiet = _no_ongoing_event(
                args.tracked_events, policy_path, args.registry_version
            )
        except er.EventRegistryError as exc:
            print(
                f"artifact-delta: ERROR — invalid config: {exc}",
                file=sys.stderr,
            )
            return _ERROR_EXIT
        if quiet:
            status = "QUIET"
            reason = (
                "zero fixtures with no ongoing tracked event "
                f"(was {details['old_n']})"
            )
    reason = _sanitize_reason(reason)

    print(f"artifact-delta: {status} — {reason}")

    provenance_version = (
        args.provenance_version
        if args.provenance_version is not None
        else args.version
    )
    provenance_path = (
        Path(args.output_dir) / provenance_version / _PROVENANCE_FILENAME
    )
    age_line = fitted_age_line(provenance_path, today)

    if args.summary:
        _append_text(
            args.summary, render_summary(status, reason, details, age_line)
        )
    if args.github_output:
        _append_text(
            args.github_output,
            f"status={status.lower()}\nreason={reason}\n",
        )

    if status == "FAIL":
        return _FAIL_EXIT
    return _OK_EXIT


if __name__ == "__main__":
    sys.exit(main())
