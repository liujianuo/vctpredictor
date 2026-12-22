"""Pin the M54 evidence in the tracked forecast log.

Replays the schema-1 live entries of ``data/v1/forecast_log.jsonl`` in
file order and asserts that tolerant dedupe
(:func:`presentation.forecast_log.forecast_equivalent`) flags exactly
the twelve ``2026-12-21T23:49:49`` noise duplicates and nothing else —
no ``2026-12-21T23:04:35`` (task-134 regen) or ``2026-12-22T01:57:05``
(intervals appeared) entry. The set is stable because, after the M54
fix, the live driver can never append an equivalent entry.
"""

from pathlib import Path

import pytest

from presentation.forecast_log import forecast_equivalent, read_log

REPO_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = REPO_ROOT / "data" / "v1" / "forecast_log.jsonl"

NOISE_MATCH_IDS = (
    "800951",
    "800952",
    "800953",
    "800954",
    "801905",
    "801906",
    "801907",
    "801908",
    "801939",
    "801940",
    "801941",
    "801942",
)
NOISE_LOGGED_AT = "2026-12-21T23:49:49"


def _live_noise_duplicates(entries):
    """Collect the live entries equivalent to their predecessor.

    Replays the schema-1 entries in file order, keeping the latest live
    entry per match id, and records every entry for which
    :func:`forecast_equivalent` says it repeats that latest entry.
    Schema-2 retrospective entries are skipped (tolerant dedupe is for
    live entries only).

    Args:
        entries: The parsed forecast-log entries, in file order.

    Returns:
        A set of ``(match_id, logged_at)`` pairs for every schema-1
        entry that is equivalent to the match's previous live entry.

    Raises:
        KeyError: If an entry lacks a key ``forecast_equivalent`` reads
            (propagated unchanged).
    """
    latest = {}
    duplicates = set()
    for entry in entries:
        if entry["log_schema"] != 1:
            continue
        match_id = entry["match_id"]
        previous = latest.get(match_id)
        if previous is not None and forecast_equivalent(previous, entry):
            duplicates.add((match_id, entry["logged_at"]))
        latest[match_id] = entry
    return duplicates


def test_forecast_log_flags_exactly_the_twelve_noise_entries():
    # M54 evidence: the tracked live log's only equivalent-to-predecessor
    # entries are the twelve 2026-12-21T23:49:49 noise duplicates.
    if not LOG_PATH.exists():
        pytest.skip(f"forecast log missing: {LOG_PATH}")
    entries = read_log(LOG_PATH)
    duplicates = _live_noise_duplicates(entries)
    expected = {(match_id, NOISE_LOGGED_AT) for match_id in NOISE_MATCH_IDS}
    assert duplicates == expected
    assert ("800951", "2026-12-21T23:04:35") not in duplicates
    assert ("800951", "2026-12-22T01:57:05") not in duplicates
