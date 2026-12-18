"""Pure forecast-log logic for freezing live predictions at export time (P30).

The append-only forecast log, ``data/<version>/forecast_log.jsonl``,
holds one JSON object per line; each line is a frozen copy of an
exported fixture's prediction together with the provenance needed to
render "what we predicted" later (P33/P34). This module is deliberately
*driver-free*: every function is pure over dicts/lists/strings, so
``drivers/append_forecast_log.py`` (the CLI that writes the log) and the
future result-block readers reuse the same entry-building, hashing,
reading and live-forecast-selection logic without any ``drivers/``
import (module-boundary rule: ``presentation/`` may import only
``utils/`` and the standard library; this module needs only the
standard library).

Entry shape (D3). One JSON object per line, written with
``json.dumps(entry, sort_keys=True, ensure_ascii=False)`` so the on-disk
key order is alphabetical. The eleven keys are, as a set,
:data:`REQUIRED_KEYS`:

- ``match_id`` — the fixture's match id (str);
- ``logged_at`` — the artifact's ``generated_at``, verbatim (str);
- ``scheduled_at`` — the fixture's scheduled start, verbatim (str);
- ``event`` — the fixture's event string (str);
- ``team_a_id`` / ``team_b_id`` — ``fixture["team_a"]["id"]`` /
  ``fixture["team_b"]["id"]`` (str);
- ``model_version`` / ``dataset_version`` — the artifact top-level
  provenance strings;
- ``content_hash`` — SHA-256 over the canonical JSON of ``fixture`` +
  ``model_version`` + ``dataset_version`` (D4; ``logged_at`` excluded);
- ``fixture`` — the full contract ``Fixture`` object exactly as
  exported, so the frozen forecast needs no recomputation;
- ``log_schema`` — the int constant :data:`FORECAST_LOG_SCHEMA` (``1``).

Timestamps are single ISO-8601 strings, not table columns, so they are
parsed with :func:`datetime.datetime.fromisoformat` directly (the
``utils.asof`` table-column convention does not apply). Naive values
only; a timezone-aware or unparseable timestamp raises ``ValueError``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

# The forecast-log format version. Kept as an int inside every entry so
# a future format can evolve without breaking old readers.
FORECAST_LOG_SCHEMA = 1

# The exact D3 key set an entry must carry — no missing keys and no
# extra keys. ``sorted(REQUIRED_KEYS)`` is the on-disk alphabetical
# order produced by ``sort_keys=True``.
REQUIRED_KEYS = frozenset({
    "match_id",
    "logged_at",
    "scheduled_at",
    "event",
    "team_a_id",
    "team_b_id",
    "model_version",
    "dataset_version",
    "content_hash",
    "fixture",
    "log_schema",
})


def content_hash(
    fixture: dict, model_version: str, dataset_version: str
) -> str:
    """Return the SHA-256 content hash of a frozen forecast (D4).

    Hashes the canonical JSON of ``{"fixture": ..., "model_version":
    ..., "dataset_version": ...}`` using ``sort_keys=True``,
    ``separators=(",", ":")`` and ``ensure_ascii=False``, so the hash is
    stable across Python dict key order and changes whenever any
    probability or provenance field changes. ``logged_at`` is deliberately
    *not* an input, so an unchanged forecast hashes the same on every
    run and is deduplicated by :func:`select_new_entries`.

    Args:
        fixture: The exported contract ``Fixture`` dict to freeze.
        model_version: The artifact's ``model_version`` string.
        dataset_version: The artifact's ``dataset_version`` string.

    Returns:
        The lowercase hexadecimal SHA-256 digest string.

    Raises:
        TypeError: If ``fixture`` is not JSON-serializable (propagated
            from :func:`json.dumps`).
    """
    canonical = json.dumps(
        {
            "fixture": fixture,
            "model_version": model_version,
            "dataset_version": dataset_version,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_entry(artifact: dict, fixture: dict) -> dict:
    """Build one forecast-log entry for a fixture (D3).

    Reads ``generated_at`` / ``model_version`` / ``dataset_version`` off
    the artifact and assembles the eleven D3 keys from the fixture. The
    returned dict is JSON-native (no dataclasses), ready for one-line
    serialization by the driver.

    Args:
        artifact: The validated presentation ``Artifact`` dict (must
            carry ``generated_at``, ``model_version`` and
            ``dataset_version``).
        fixture: One exported contract ``Fixture`` dict from
            ``artifact["fixtures"]`` (must carry ``match_id``,
            ``scheduled_at``, ``event``, ``team_a`` and ``team_b``).

    Returns:
        A dict with exactly the :data:`REQUIRED_KEYS` keys, including
        ``"content_hash"`` and ``"log_schema"``.

    Raises:
        KeyError: If ``artifact`` or ``fixture`` lacks a required key
            (propagated unchanged; the driver validates the artifact
            before calling, so this is a programming error).
    """
    model_version = artifact["model_version"]
    dataset_version = artifact["dataset_version"]
    return {
        "match_id": fixture["match_id"],
        "logged_at": artifact["generated_at"],
        "scheduled_at": fixture["scheduled_at"],
        "event": fixture["event"],
        "team_a_id": fixture["team_a"]["id"],
        "team_b_id": fixture["team_b"]["id"],
        "model_version": model_version,
        "dataset_version": dataset_version,
        "content_hash": content_hash(fixture, model_version, dataset_version),
        "fixture": fixture,
        "log_schema": FORECAST_LOG_SCHEMA,
    }


def _parse_naive_datetime(value: str, field: str) -> datetime:
    """Parse an ISO-8601 string as a timezone-naive datetime.

    Timestamps in the forecast log must be naive UTC strings (the
    contract rule); a timezone-aware value is rejected rather than
    silently compared, because mixing naive and aware datetimes raises
    ``TypeError`` at comparison time instead of producing a clear error.

    Args:
        value: The ISO-8601 timestamp string to parse.
        field: The human-readable field name used in error messages
            (e.g. ``"generated_at"``, ``"scheduled_at"``,
            ``"logged_at"``).

    Returns:
        The parsed naive :class:`datetime.datetime`.

    Raises:
        ValueError: If ``value`` is not a valid ISO-8601 datetime or is
            timezone-aware.
    """
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"{field} {value!r} is not a valid ISO-8601 datetime: {exc}"
        ) from exc
    if parsed.tzinfo is not None:
        raise ValueError(
            f"{field} {value!r} is timezone-aware; a naive UTC datetime "
            "is required"
        )
    return parsed


def parse_log_lines(lines: Iterable[str]) -> list[dict]:
    """Strictly parse and validate forecast-log lines (D6).

    Each line must be one JSON object carrying exactly the
    :data:`REQUIRED_KEYS` keys, have ``log_schema`` equal to
    :data:`FORECAST_LOG_SCHEMA`, and have a ``content_hash`` that
    matches the value recomputed from its ``fixture`` /
    ``model_version`` / ``dataset_version``. A blank line is an error,
    except that a single trailing newline at end-of-file is fine (it is
    the terminator of the last line, not a blank line). Validation is
    fail-fast: the first malformed line raises.

    Args:
        lines: An iterable of line strings. Each element may optionally
            end in ``"\\n"`` (or ``"\\r\\n"``), which is stripped before
            parsing — so both ``["{...}"]`` and ``["{...}\\n"]`` are
            accepted. Blank elements are rejected with their 1-based
            line number.

    Returns:
        A list of parsed entry dicts, in input order.

    Raises:
        ValueError: On the first blank line, non-object JSON line,
            missing/extra key, wrong ``log_schema``, or mismatched
            ``content_hash`` — always naming the 1-based line number.
    """
    entries = []
    for line_number, raw in enumerate(lines, start=1):
        line = raw
        if line.endswith("\n"):
            line = line[:-1].removesuffix("\r")
        if line.strip() == "":
            raise ValueError(f"forecast log line {line_number} is blank")
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"forecast log line {line_number} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(entry, dict):
            raise ValueError(  # noqa: TRY004
                f"forecast log line {line_number} is not a JSON object"
            )
        missing = [key for key in REQUIRED_KEYS if key not in entry]
        extra = [key for key in entry if key not in REQUIRED_KEYS]
        if missing or extra:
            raise ValueError(
                f"forecast log line {line_number} has keys "
                f"{sorted(entry)}; expected exactly {sorted(REQUIRED_KEYS)}"
            )
        if entry["log_schema"] != FORECAST_LOG_SCHEMA:
            raise ValueError(
                f"forecast log line {line_number} has log_schema "
                f"{entry['log_schema']!r}; expected {FORECAST_LOG_SCHEMA}"
            )
        expected_hash = content_hash(
            entry["fixture"],
            entry["model_version"],
            entry["dataset_version"],
        )
        if entry["content_hash"] != expected_hash:
            raise ValueError(
                f"forecast log line {line_number} content_hash "
                f"{entry['content_hash']!r} does not match recomputed "
                f"{expected_hash!r}"
            )
        entries.append(entry)
    return entries


def read_log(path) -> list[dict]:
    """Read and validate a forecast log from disk (D6).

    Returns an empty list when the file does not exist or is empty (the
    off-season / first-run state); otherwise reads it as UTF-8, drops a
    single trailing ``"\\n"`` (the last line's terminator, so it is not
    treated as a blank line), and splits on ``"\\n"`` only before
    validating every line via :func:`parse_log_lines`. Splitting on
    ``"\\n"`` only — never :meth:`str.splitlines` — matters because
    entries are written with ``ensure_ascii=False``, so characters such
    as U+2028/U+2029/U+0085 that :meth:`str.splitlines` treats as line
    boundaries stay inside one physical line. The file is never repaired
    — any malformed line raises.

    Args:
        path: The forecast-log file path (path-like).

    Returns:
        The parsed list of entry dicts, or ``[]`` when ``path`` does
        not exist or is empty.

    Raises:
        ValueError: On the first malformed line (see
            :func:`parse_log_lines`).
        OSError: If the file exists but cannot be read.
        UnicodeDecodeError: If the file is not valid UTF-8 (propagated
            from :func:`pathlib.Path.read_text`).
    """
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    if text == "":
        return []
    text = text.removesuffix("\n")
    return parse_log_lines(text.split("\n"))


def latest_entry_by_match(entries) -> dict[str, dict]:
    """Index the latest (last-on-disk) entry per ``match_id``.

    Entries are append-only and ordered, so the last line for a match is
    that match's most recent logged forecast; this mapping is the dedupe
    reference used by :func:`select_new_entries`.

    Args:
        entries: The list of parsed log entries, in file order.

    Returns:
        A dict mapping each ``match_id`` to its last entry in ``entries``.

    Raises:
        Nothing.
    """
    latest: dict[str, dict] = {}
    for entry in entries:
        latest[entry["match_id"]] = entry
    return latest


def select_new_entries(
    artifact: dict, existing: list[dict]
) -> tuple[list[dict], dict]:
    """Choose which fixtures to append to the log (D4/D5).

    Iterates the artifact's fixtures in exported order and, for each:
    skips (counting ``skipped_started``) any fixture whose parsed
    ``scheduled_at <= generated_at``; then skips (counting ``unchanged``)
    any fixture whose most recent existing entry has the same
    ``content_hash``; otherwise builds and keeps the entry (counting
    ``appended``). Dedupe is per-match against the *latest* entry only,
    so a forecast sequence A -> B -> A logs three entries.

    Args:
        artifact: The validated presentation ``Artifact`` dict (must
            carry ``generated_at`` and ``fixtures``).
        existing: The parsed list of already-logged entries, in file
            order (from :func:`read_log`).

    Returns:
        A ``(to_append, counts)`` tuple where ``to_append`` is the list
        of new entry dicts in artifact fixture order, and ``counts`` is
        ``{"appended": int, "unchanged": int, "skipped_started": int}``.

    Raises:
        ValueError: If ``generated_at`` or any fixture's
            ``scheduled_at`` is unparseable or timezone-aware (from
            :func:`_parse_naive_datetime`).
        KeyError: If the artifact or a fixture lacks a required key
            (propagated from :func:`build_entry`).
    """
    generated_at = _parse_naive_datetime(
        artifact["generated_at"], "generated_at"
    )
    latest = latest_entry_by_match(existing)
    to_append: list[dict] = []
    counts = {"appended": 0, "unchanged": 0, "skipped_started": 0}
    for fixture in artifact["fixtures"]:
        scheduled_at = _parse_naive_datetime(
            fixture["scheduled_at"], "scheduled_at"
        )
        if scheduled_at <= generated_at:
            counts["skipped_started"] += 1
            continue
        entry = build_entry(artifact, fixture)
        previous = latest.get(fixture["match_id"])
        if (
            previous is not None
            and previous["content_hash"] == entry["content_hash"]
        ):
            counts["unchanged"] += 1
            continue
        to_append.append(entry)
        counts["appended"] += 1
    return to_append, counts


def live_forecast_for(entries, match_id) -> dict | None:
    """Return a match's live forecast from parsed log entries (D9).

    The live forecast is the entry with the greatest ``logged_at`` among
    entries for ``match_id`` whose ``logged_at < scheduled_at``; an
    entry logged at or after ``scheduled_at`` is not a pre-match forecast
    and is ignored. Comparisons use parsed naive datetimes, never
    strings. On an exact ``logged_at`` tie the later line (higher index)
    wins, matching append-only file order.

    Args:
        entries: The parsed list of log entries, in file order.
        match_id: The match id to look up.

    Returns:
        The winning entry dict, or ``None`` when no entry for
        ``match_id`` is logged strictly before its ``scheduled_at``.

    Raises:
        ValueError: If any considered entry's ``logged_at`` or
            ``scheduled_at`` is unparseable or timezone-aware (from
            :func:`_parse_naive_datetime`).
    """
    best: dict | None = None
    best_logged_at: datetime | None = None
    for entry in entries:
        if entry["match_id"] != match_id:
            continue
        logged_at = _parse_naive_datetime(entry["logged_at"], "logged_at")
        scheduled_at = _parse_naive_datetime(
            entry["scheduled_at"], "scheduled_at"
        )
        if logged_at >= scheduled_at:
            continue
        if best_logged_at is None or logged_at >= best_logged_at:
            best = entry
            best_logged_at = logged_at
    return best


def forecast_provenance(entry: dict) -> dict:
    """Derive a forecast entry's provenance fields (P33/D3).

    For today's ``log_schema == 1`` entries (all live), every forecast
    is live and its cutoff is its ``logged_at`` instant. P32 extends
    this helper (and the log format, likely ``log_schema`` 2) with
    explicit ``forecast_kind`` / ``cutoff`` keys and retrospective
    entries; any other schema is rejected here until then.

    Args:
        entry: One parsed forecast-log entry dict (must carry
            ``log_schema``, and ``logged_at`` for schema 1).

    Returns:
        A dict ``{"forecast_kind": "live", "cutoff": entry["logged_at"]}``
        for ``log_schema == 1``.

    Raises:
        ValueError: If ``entry``'s ``log_schema`` is anything other
            than ``1``.
    """
    schema = entry.get("log_schema")
    if schema != 1:
        raise ValueError(
            f"unsupported forecast log_schema {schema!r}; "
            "forecast_provenance understands schema 1 only"
        )
    return {"forecast_kind": "live", "cutoff": entry["logged_at"]}


def result_forecast_for(
    entries, match_id
) -> tuple[dict | None, str | None]:
    """Select a completed match's forecast from parsed log entries (D4).

    Returns ``(entry, None)`` when :func:`live_forecast_for` finds a
    pre-match live entry for ``match_id``; otherwise
    ``(None, reason)`` where ``reason`` is ``"no_logged_forecast"`` when
    the log has no entry for the match at all, and
    ``"no_pre_match_forecast"`` when entries exist but all were logged
    at or after ``scheduled_at``. P32 extends this with a retrospective
    fallback; the docstring records that plan so the reason vocabulary
    is not silently changed.

    Note (P33 review): :func:`live_forecast_for` gates on the entry's
    own frozen ``scheduled_at``, not on the actual match date in
    ``matches``. If a match is played earlier than the listing said
    (rescheduled forward), an entry logged after the real start but
    before the stale ``scheduled_at`` still counts as pre-match. This is
    pre-existing P30 semantics; P32/P34 should decide whether to also
    require ``logged_at < matches.date`` when the date has time-of-day
    precision.

    Args:
        entries: The parsed list of log entries, in file order.
        match_id: The match id to look up.

    Returns:
        A ``(entry, None)`` tuple with the chosen entry dict, or a
        ``(None, reason)`` tuple with one of the two reason strings
        above.

    Raises:
        ValueError: If any considered entry's ``logged_at`` or
            ``scheduled_at`` is unparseable or timezone-aware
            (propagated from :func:`live_forecast_for`).
    """
    match_entries = [e for e in entries if e["match_id"] == match_id]
    if not match_entries:
        return None, "no_logged_forecast"
    live = live_forecast_for(entries, match_id)
    if live is None:
        return None, "no_pre_match_forecast"
    return live, None
