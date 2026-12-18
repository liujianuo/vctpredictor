"""Tests for the pure forecast-log logic (P30, presentation/forecast_log).

Pure, synthetic tests: no ``data/`` files, no real fixtures, no network.
Each test builds minimal valid-shaped fixture/artifact/entry dicts with
the local helpers below.
"""

import json

import pytest

from presentation.forecast_log import (
    FORECAST_LOG_SCHEMA,
    REQUIRED_KEYS,
    build_entry,
    content_hash,
    forecast_provenance,
    latest_entry_by_match,
    live_forecast_for,
    parse_log_lines,
    read_log,
    result_forecast_for,
    select_new_entries,
)


def _fixture(match_id, scheduled_at, p_a_wins_series=0.6):
    """Build a minimal valid-shaped fixture dict for forecast-log tests.

    Contains exactly the fields ``build_entry``/``select_new_entries``
    consume (``match_id``, ``scheduled_at``, ``event``, ``team_a``,
    ``team_b``) plus a mutable ``overall.p_a_wins_series`` so a test can
    change the forecast and observe a different ``content_hash``.

    Args:
        match_id: The fixture match id string.
        scheduled_at: The ISO-8601 scheduled start string.
        p_a_wins_series: The series-win probability to embed.

    Returns:
        A dict with the fields described above.

    Raises:
        Nothing.
    """
    return {
        "match_id": match_id,
        "event": "Test Event",
        "scheduled_at": scheduled_at,
        "team_a": {"id": match_id + "_a", "name": "Team A"},
        "team_b": {"id": match_id + "_b", "name": "Team B"},
        "overall": {"p_a_wins_series": p_a_wins_series},
    }


def _artifact(fixtures, generated_at="2026-01-01T00:00:00"):
    """Build a minimal artifact-shaped dict for forecast-log tests.

    Carries the four top-level keys ``build_entry``/``select_new_entries``
    read (``generated_at``, ``model_version``, ``dataset_version``,
    ``fixtures``).

    Args:
        fixtures: The list of fixture dicts.
        generated_at: The artifact's generated-at ISO-8601 string.

    Returns:
        A dict with the fields described above.

    Raises:
        Nothing.
    """
    return {
        "generated_at": generated_at,
        "model_version": "test-model",
        "dataset_version": "v1",
        "fixtures": fixtures,
    }


def _entry(
    match_id="m1",
    logged_at="2026-01-01T10:00:00",
    scheduled_at="2026-01-01T12:00:00",
    content_hash="h",
):
    """Build a minimal forecast-log entry dict for live-forecast tests.

    Contains the three keys :func:`live_forecast_for` reads
    (``match_id``, ``logged_at``, ``scheduled_at``) plus a
    ``content_hash`` marker so tests can distinguish two otherwise-equal
    entries.

    Args:
        match_id: The entry's match id.
        logged_at: The ISO-8601 logged-at string.
        scheduled_at: The ISO-8601 scheduled-at string.
        content_hash: A distinguishing marker string.

    Returns:
        A dict with the fields described above.

    Raises:
        Nothing.
    """
    return {
        "match_id": match_id,
        "logged_at": logged_at,
        "scheduled_at": scheduled_at,
        "content_hash": content_hash,
    }


def test_content_hash_stable_and_sensitive():
    # content_hash is key-order independent, changes with the forecast,
    # and does not include logged_at (which build_entry reads from
    # generated_at).
    fixture = _fixture("m1", "2026-01-02T00:00:00", 0.6)
    reordered = {
        "overall": fixture["overall"],
        "match_id": fixture["match_id"],
        "team_b": fixture["team_b"],
        "team_a": fixture["team_a"],
        "event": fixture["event"],
        "scheduled_at": fixture["scheduled_at"],
    }
    assert content_hash(fixture, "m", "v1") == content_hash(
        reordered, "m", "v1"
    )

    changed = _fixture("m1", "2026-01-02T00:00:00", 0.7)
    assert content_hash(fixture, "m", "v1") != content_hash(changed, "m", "v1")

    entry_a = build_entry(_artifact([fixture], "2026-01-01T00:00:00"), fixture)
    entry_b = build_entry(_artifact([fixture], "2026-01-01T01:00:00"), fixture)
    assert entry_a["content_hash"] == entry_b["content_hash"]


def test_build_entry_has_exact_d3_keys_and_schema():
    # build_entry produces exactly the D3 key set with log_schema 1 and
    # the provenance/fixture fields copied through verbatim.
    fixture = _fixture("m1", "2026-01-02T00:00:00")
    artifact = _artifact([fixture], "2026-01-01T00:00:00")
    entry = build_entry(artifact, fixture)
    assert set(entry.keys()) == set(REQUIRED_KEYS)
    assert entry["log_schema"] == FORECAST_LOG_SCHEMA == 1
    assert entry["match_id"] == "m1"
    assert entry["scheduled_at"] == "2026-01-02T00:00:00"
    assert entry["event"] == "Test Event"
    assert entry["team_a_id"] == "m1_a"
    assert entry["team_b_id"] == "m1_b"
    assert entry["model_version"] == "test-model"
    assert entry["dataset_version"] == "v1"
    assert entry["logged_at"] == "2026-01-01T00:00:00"
    assert entry["fixture"] == fixture


def test_select_new_entries_first_and_second_run():
    # First run appends everything; an identical rerun appends nothing.
    fixtures = [
        _fixture("m1", "2026-01-02T00:00:00", 0.5),
        _fixture("m2", "2026-01-03T00:00:00", 0.6),
    ]
    artifact = _artifact(fixtures)
    to_append, counts = select_new_entries(artifact, [])
    assert len(to_append) == 2
    assert counts == {"appended": 2, "unchanged": 0, "skipped_started": 0}

    to_append, counts = select_new_entries(artifact, to_append)
    assert to_append == []
    assert counts == {"appended": 0, "unchanged": 2, "skipped_started": 0}


def test_select_new_entries_changed_forecast_appends_one():
    # Only the changed fixture appends; the unchanged one dedupes.
    fixtures = [
        _fixture("m1", "2026-01-02T00:00:00", 0.5),
        _fixture("m2", "2026-01-03T00:00:00", 0.6),
    ]
    first, _ = select_new_entries(_artifact(fixtures), [])

    changed = [
        _fixture("m1", "2026-01-02T00:00:00", 0.8),
        _fixture("m2", "2026-01-03T00:00:00", 0.6),
    ]
    to_append, counts = select_new_entries(_artifact(changed), first)
    assert [entry["match_id"] for entry in to_append] == ["m1"]
    assert counts == {"appended": 1, "unchanged": 1, "skipped_started": 0}


def test_select_new_entries_a_b_a_logs_three_entries():
    # Dedupe is against the latest entry only, so A -> B -> A logs three.
    fixture_a = _fixture("m1", "2026-01-02T00:00:00", 0.5)
    fixture_b = _fixture("m1", "2026-01-02T00:00:00", 0.7)
    first, _ = select_new_entries(_artifact([fixture_a]), [])
    second, _ = select_new_entries(_artifact([fixture_b]), first)
    third, counts = select_new_entries(_artifact([fixture_a]), first + second)
    assert len(first) == len(second) == len(third) == 1
    assert counts == {"appended": 1, "unchanged": 0, "skipped_started": 0}


def test_select_new_entries_skips_started_fixtures():
    # A fixture scheduled at or before generated_at is never logged.
    generated_at = "2026-01-01T00:00:00"
    fixtures = [
        _fixture("past", "2025-12-31T00:00:00"),
        _fixture("exact", "2026-01-01T00:00:00"),
        _fixture("future", "2026-01-02T00:00:00"),
    ]
    to_append, counts = select_new_entries(
        _artifact(fixtures, generated_at), []
    )
    assert [entry["match_id"] for entry in to_append] == ["future"]
    assert counts == {"appended": 1, "unchanged": 0, "skipped_started": 2}


def test_select_new_entries_zero_fixtures():
    # An off-season artifact appends nothing and reports all-zero counts.
    to_append, counts = select_new_entries(_artifact([]), [])
    assert to_append == []
    assert counts == {"appended": 0, "unchanged": 0, "skipped_started": 0}


def test_parse_log_lines_accepts_valid_entry_and_trailing_newline():
    # A valid line (with or without a trailing newline) parses back to the
    # original entry dict.
    entry = build_entry(
        _artifact([_fixture("m1", "2026-01-02T00:00:00")]),
        _fixture("m1", "2026-01-02T00:00:00"),
    )
    line = json.dumps(entry, sort_keys=True, ensure_ascii=False)
    assert parse_log_lines([line]) == [entry]
    assert parse_log_lines([line + "\n"]) == [entry]


def test_parse_log_lines_errors_name_line_number():
    # Each malformed-line case raises ValueError naming the 1-based line.
    entry = build_entry(
        _artifact([_fixture("m1", "2026-01-02T00:00:00")]),
        _fixture("m1", "2026-01-02T00:00:00"),
    )

    with pytest.raises(ValueError, match="line 1"):
        parse_log_lines(["{not json"])

    missing = dict(entry)
    del missing["log_schema"]
    with pytest.raises(ValueError, match="line 1"):
        parse_log_lines([json.dumps(missing, sort_keys=True)])

    wrong_schema = dict(entry)
    wrong_schema["log_schema"] = 2
    with pytest.raises(ValueError, match="line 1"):
        parse_log_lines([json.dumps(wrong_schema, sort_keys=True)])

    tampered = dict(entry)
    tampered["content_hash"] = "deadbeef"
    with pytest.raises(ValueError, match="line 1"):
        parse_log_lines([json.dumps(tampered, sort_keys=True)])


def test_parse_log_lines_blank_line_is_error():
    # A blank line (even a whitespace-only one) is an error naming its
    # position; a single trailing newline at EOF is fine.
    entry = build_entry(
        _artifact([_fixture("m1", "2026-01-02T00:00:00")]),
        _fixture("m1", "2026-01-02T00:00:00"),
    )
    line = json.dumps(entry, sort_keys=True, ensure_ascii=False)
    with pytest.raises(ValueError, match="line 1"):
        parse_log_lines(["", line])
    with pytest.raises(ValueError, match="line 2"):
        parse_log_lines([line, "   "])


def test_read_log_missing_file_returns_empty(tmp_path):
    # A missing log is the first-run/off-season state, not an error.
    assert read_log(tmp_path / "nope.jsonl") == []


def test_latest_entry_by_match_keeps_last_line():
    # The last line per match_id wins (append-only order).
    entries = [
        _entry("m1", content_hash="first"),
        _entry("m1", content_hash="second"),
    ]
    assert latest_entry_by_match(entries) == {"m1": entries[1]}


def test_live_forecast_for_picks_latest_before_start():
    # The latest entry strictly before scheduled_at is the live forecast.
    entries = [
        _entry("m1", logged_at="2026-01-01T10:00:00", content_hash="early"),
        _entry("m1", logged_at="2026-01-01T11:00:00", content_hash="late"),
    ]
    assert live_forecast_for(entries, "m1") == entries[1]


def test_live_forecast_for_ignores_at_or_after_start():
    # An entry logged at/after scheduled_at is not a pre-match forecast.
    entries = [
        _entry("m1", logged_at="2026-01-01T12:00:00", content_hash="at"),
        _entry("m1", logged_at="2026-01-01T13:00:00", content_hash="after"),
    ]
    assert live_forecast_for(entries, "m1") is None

    entries = [
        _entry("m1", logged_at="2026-01-01T10:00:00", content_hash="before"),
        _entry("m1", logged_at="2026-01-01T12:00:00", content_hash="at"),
    ]
    assert live_forecast_for(entries, "m1") == entries[0]


def test_live_forecast_for_unknown_match_returns_none():
    # No matching entry -> None.
    assert live_forecast_for([_entry("m1")], "unknown") is None


def test_live_forecast_for_tie_later_line_wins():
    # On an exact logged_at tie the later line wins.
    entries = [
        _entry("m1", logged_at="2026-01-01T10:00:00", content_hash="first"),
        _entry("m1", logged_at="2026-01-01T10:00:00", content_hash="second"),
    ]
    assert live_forecast_for(entries, "m1") == entries[1]


def test_timezone_aware_or_unparseable_timestamps_raise():
    # Timezone-aware and unparseable timestamps are rejected loudly.
    tz_generated = _artifact(
        [_fixture("m1", "2026-01-02T00:00:00")],
        "2026-01-01T00:00:00+00:00",
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        select_new_entries(tz_generated, [])

    tz_scheduled = _artifact([_fixture("m1", "2026-01-02T00:00:00+00:00")])
    with pytest.raises(ValueError, match="timezone-aware"):
        select_new_entries(tz_scheduled, [])

    bad_scheduled = _artifact([_fixture("m1", "not-a-date")])
    with pytest.raises(ValueError, match="not a valid ISO-8601"):
        select_new_entries(bad_scheduled, [])

    tz_logged = [_entry("m1", logged_at="2026-01-01T10:00:00+00:00")]
    with pytest.raises(ValueError, match="timezone-aware"):
        live_forecast_for(tz_logged, "m1")

    tz_scheduled_entry = [
        _entry("m1", scheduled_at="2026-01-01T12:00:00+00:00")
    ]
    with pytest.raises(ValueError, match="timezone-aware"):
        live_forecast_for(tz_scheduled_entry, "m1")


def test_forecast_provenance_live_for_schema_1():
    # Schema-1 entries are live and their cutoff is logged_at.
    entry = {
        "log_schema": 1,
        "logged_at": "2026-01-01T10:00:00",
    }
    assert forecast_provenance(entry) == {
        "forecast_kind": "live",
        "cutoff": "2026-01-01T10:00:00",
    }


def test_forecast_provenance_rejects_unknown_schema():
    # Any schema other than 1 is unsupported (P32 extends this).
    with pytest.raises(ValueError, match="log_schema"):
        forecast_provenance(
            {"log_schema": 2, "logged_at": "2026-01-01T10:00:00"}
        )


def test_result_forecast_for_no_entries():
    # No entry for the match at all -> no_logged_forecast.
    entries = [_entry("other")]
    assert result_forecast_for(entries, "m1") == (
        None,
        "no_logged_forecast",
    )


def test_result_forecast_for_only_post_start_entries():
    # Entries exist but were all logged at or after scheduled_at ->
    # no_pre_match_forecast.
    entries = [
        _entry(
            "m1",
            logged_at="2026-01-01T12:00:00",
            scheduled_at="2026-01-01T12:00:00",
        )
    ]
    assert result_forecast_for(entries, "m1") == (
        None,
        "no_pre_match_forecast",
    )


def test_result_forecast_for_returns_latest_pre_match():
    # Among pre-match entries the latest logged_at wins, with no reason.
    early = _entry(
        "m1",
        logged_at="2026-01-01T09:00:00",
        content_hash="early",
    )
    late = _entry(
        "m1",
        logged_at="2026-01-01T11:00:00",
        content_hash="late",
    )
    entry, reason = result_forecast_for([early, late], "m1")
    assert entry is late
    assert reason is None
