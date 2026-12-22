"""Tests for the pure forecast-log logic (P30, presentation/forecast_log).

Pure, synthetic tests: no ``data/`` files, no real fixtures, no network.
Each test builds minimal valid-shaped fixture/artifact/entry dicts with
the local helpers below.
"""

import hashlib
import json

import pytest

from presentation.forecast_log import (
    FORECAST_LOG_SCHEMA,
    REQUIRED_KEYS,
    REQUIRED_KEYS_V2,
    _values_equivalent,
    build_entry,
    build_retrospective_entry,
    content_hash,
    forecast_equivalent,
    forecast_provenance,
    freeze_fixture,
    latest_entry_by_match,
    live_forecast_for,
    parse_log_lines,
    read_log,
    result_forecast_for,
    retrospective_match_ids,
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
        "log_schema": 1,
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
    wrong_schema["log_schema"] = 3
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
    # Any schema outside (1, 2) is unsupported.
    with pytest.raises(ValueError, match="log_schema"):
        forecast_provenance(
            {"log_schema": 3, "logged_at": "2026-01-01T10:00:00"}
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


def _retro_entry(
    match_id="m1",
    *,
    cutoff="2026-01-01T00:00:00",
    scheduled_at="2026-01-01T12:00:00",
    provenance=None,
    model_version="retro-m",
    p_a_wins_series=0.6,
):
    """Build a valid schema-2 retrospective entry for tests.

    Args:
        match_id: The fixture match id.
        cutoff: The entry's cutoff ISO string.
        scheduled_at: The fixture's scheduled-at ISO string.
        provenance: Optional provenance dict (defaults to a minimal
            dict with a single ``train_before`` key).
        model_version: The entry's model version string.
        p_a_wins_series: The fixture's series-win probability.

    Returns:
        The schema-2 entry dict built via
        :func:`build_retrospective_entry`.

    Raises:
        ValueError: If the cutoff/timestamps are invalid (propagated).
    """
    if provenance is None:
        provenance = {"train_before": cutoff[:10]}
    fixture = _fixture(match_id, scheduled_at, p_a_wins_series)
    return build_retrospective_entry(
        fixture,
        logged_at="2026-12-18T12:00:00",
        model_version=model_version,
        dataset_version="v1",
        cutoff=cutoff,
        provenance=provenance,
    )


def test_content_hash_extra_none_is_legacy_hash():
    # content_hash with extra=None is byte-identical to the old canonical
    # JSON form rebuilt here from scratch.
    fixture = _fixture("m1", "2026-01-02T00:00:00", 0.6)
    legacy = json.dumps(
        {
            "fixture": fixture,
            "model_version": "m",
            "dataset_version": "v1",
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    expected = hashlib.sha256(legacy.encode("utf-8")).hexdigest()
    assert content_hash(fixture, "m", "v1") == expected
    assert content_hash(fixture, "m", "v1", None) == expected


def test_content_hash_extra_collision_raises():
    # An extra key colliding with a canonical key raises ValueError.
    fixture = _fixture("m1", "2026-01-02T00:00:00")
    with pytest.raises(ValueError, match="collide"):
        content_hash(
            fixture, "m", "v1", extra={"fixture": fixture}
        )


def test_build_retrospective_entry_shape_and_hash():
    # A retrospective entry has exactly the 14 schema-2 keys, log_schema
    # 2, forecast_kind retrospective, and a matching content hash.
    entry = _retro_entry()
    assert set(entry) == set(REQUIRED_KEYS_V2)
    assert entry["log_schema"] == 2
    assert entry["forecast_kind"] == "retrospective"
    assert entry["cutoff"] == "2026-01-01T00:00:00"
    assert entry["provenance"] == {"train_before": "2026-01-01"}
    expected = content_hash(
        entry["fixture"],
        entry["model_version"],
        entry["dataset_version"],
        extra={
            "forecast_kind": entry["forecast_kind"],
            "cutoff": entry["cutoff"],
            "provenance": entry["provenance"],
        },
    )
    assert entry["content_hash"] == expected


def test_build_retrospective_entry_rejects_cutoff_not_before_scheduled():
    # cutoff >= scheduled_at is rejected.
    with pytest.raises(ValueError, match="strictly before"):
        _retro_entry(
            cutoff="2026-01-01T12:00:00",
            scheduled_at="2026-01-01T12:00:00",
        )
    with pytest.raises(ValueError, match="strictly before"):
        _retro_entry(
            cutoff="2026-01-01T13:00:00",
            scheduled_at="2026-01-01T12:00:00",
        )


def test_build_retrospective_entry_rejects_aware_cutoff():
    # A timezone-aware cutoff is rejected.
    with pytest.raises(ValueError, match="timezone-aware"):
        _retro_entry(cutoff="2026-01-01T00:00:00+00:00")


def test_build_retrospective_entry_rejects_non_dict_provenance():
    # A non-dict provenance is a TypeError.
    with pytest.raises(TypeError, match="provenance must be a dict"):
        _retro_entry(provenance=["not", "a", "dict"])


def test_parse_log_lines_accepts_mixed_schema_1_and_2():
    # A log with a schema-1 live entry and a schema-2 retrospective entry
    # parses in order.
    live_fixture = _fixture("m1", "2026-01-02T00:00:00")
    live = build_entry(_artifact([live_fixture]), live_fixture)
    retro = _retro_entry("m2")
    lines = [
        json.dumps(e, sort_keys=True, ensure_ascii=False)
        for e in (live, retro)
    ]
    assert parse_log_lines(lines) == [live, retro]


def test_parse_log_lines_schema2_missing_key_raises():
    # A schema-2 line missing one of its extra keys is rejected.
    entry = _retro_entry()
    del entry["provenance"]
    with pytest.raises(ValueError, match="line 1"):
        parse_log_lines([json.dumps(entry, sort_keys=True)])


def test_parse_log_lines_schema2_bad_kind_raises():
    # A schema-2 line whose forecast_kind is not in FORECAST_KINDS fails.
    entry = _retro_entry()
    entry["forecast_kind"] = "prematch"
    with pytest.raises(ValueError, match="forecast_kind"):
        parse_log_lines([json.dumps(entry, sort_keys=True)])


def test_parse_log_lines_schema2_tampered_provenance_raises():
    # Tampering with any hashed schema-2 field breaks content_hash.
    entry = _retro_entry()
    entry["provenance"] = {"train_before": "1999-01-01"}
    with pytest.raises(ValueError, match="content_hash"):
        parse_log_lines([json.dumps(entry, sort_keys=True)])


def test_forecast_provenance_schema2():
    # Schema-2 provenance returns its explicit forecast_kind and cutoff.
    entry = _retro_entry()
    assert forecast_provenance(entry) == {
        "forecast_kind": "retrospective",
        "cutoff": "2026-01-01T00:00:00",
    }


def test_live_forecast_for_ignores_retrospective():
    # A retrospective entry is never selected as a live forecast even
    # though its logged_at is before scheduled_at.
    entry = _retro_entry()
    assert live_forecast_for([entry], "m1") is None


def test_result_forecast_for_retrospective_fallback():
    # With no live entry, a retrospective entry with cutoff before
    # scheduled_at is selected with no reason.
    entry = _retro_entry()
    assert result_forecast_for([entry], "m1") == (entry, None)

    late = _retro_entry()
    late["scheduled_at"] = "2026-01-01T00:00:00"
    assert result_forecast_for([late], "m1") == (
        None,
        "no_pre_match_forecast",
    )


def test_result_forecast_for_live_beats_retrospective():
    # A live pre-match forecast wins over any retrospective entry.
    live = _entry("m1", logged_at="2026-01-01T10:00:00")
    retro = _retro_entry()
    assert result_forecast_for([retro, live], "m1") == (live, None)


def test_result_forecast_for_latest_retrospective_wins():
    # On a tie for last-in-file position the last retrospective entry for
    # the match with a valid pre-match cutoff wins.
    first = _retro_entry(provenance={"train_before": "first"})
    second = _retro_entry(provenance={"train_before": "second"})
    assert result_forecast_for([first, second], "m1") == (second, None)


def test_retrospective_match_ids():
    # Only schema-2 retrospective entries contribute their match ids.
    retro = _retro_entry("m2")
    live_fixture = _fixture("m1", "2026-01-02T00:00:00")
    live = build_entry(_artifact([live_fixture]), live_fixture)
    assert retrospective_match_ids([live, retro]) == {"m2"}


def test_select_new_entries_dedupes_against_live_only():
    # A retrospective entry with the same content hash does not suppress
    # a live append for the same match.
    fixture = _fixture("m1", "2026-01-02T00:00:00", 0.6)
    artifact = _artifact([fixture], "2026-01-01T00:00:00")
    live = build_entry(artifact, fixture)
    retro = build_retrospective_entry(
        fixture,
        logged_at="2026-12-18T12:00:00",
        model_version="retro-m",
        dataset_version="v1",
        cutoff="2026-01-01T00:00:00",
        provenance={"train_before": "2026-01-01"},
    )
    to_append, counts = select_new_entries(artifact, [live, retro])
    # The live entry's hash matches, so it dedupes; the retrospective
    # entry did not interfere with the live reference.
    assert to_append == []
    assert counts["unchanged"] == 1
    to_append, counts = select_new_entries(artifact, [retro])
    assert len(to_append) == 1
    assert to_append[0]["log_schema"] == 1
    assert counts["appended"] == 1


def _identity_fixture(match_id="m1", scheduled_at="2026-01-02T00:00:00"):
    """Build a forecast-log fixture whose teams carry identity fields.

    Args:
        match_id: The fixture match id string.
        scheduled_at: The ISO-8601 scheduled start string.

    Returns:
        A fixture dict identical to :func:`_fixture` except team_a and
        team_b carry non-null tag/logo/color identity fields.

    Raises:
        Nothing.
    """
    fixture = _fixture(match_id, scheduled_at)
    fixture["team_a"].update(
        {
            "tag": "TA",
            "logo": "/logos/1.png",
            "color": {"light": "#e0202a", "dark": "#ff6b6b"},
        }
    )
    fixture["team_b"].update(
        {
            "tag": "TB",
            "logo": None,
            "color": {"light": "#1e78c8", "dark": "#5fa8e0"},
        }
    )
    return fixture


def test_freeze_fixture_strips_identity_without_mutating_input():
    # freeze_fixture returns a new fixture whose teams are exactly
    # {id, name}; the original fixture is untouched.
    fixture = _identity_fixture()
    original = json.loads(json.dumps(fixture))
    frozen = freeze_fixture(fixture)
    assert frozen["team_a"] == {"id": "m1_a", "name": "Team A"}
    assert frozen["team_b"] == {"id": "m1_b", "name": "Team B"}
    assert frozen is not fixture
    assert fixture == original


def test_build_entry_identity_fixture_matches_two_key_hash_and_shape():
    # A fixture with identity fields hashes and stores exactly like the
    # same fixture with two-key teams (live entries, D8).
    plain = _fixture("m1", "2026-01-02T00:00:00")
    branded = _identity_fixture("m1", "2026-01-02T00:00:00")
    artifact = _artifact([plain], "2026-01-01T00:00:00")
    plain_entry = build_entry(artifact, plain)
    branded_entry = build_entry(artifact, branded)
    assert branded_entry["content_hash"] == plain_entry["content_hash"]
    assert branded_entry["fixture"] == plain_entry["fixture"]
    assert branded_entry["fixture"]["team_a"] == {
        "id": "m1_a",
        "name": "Team A",
    }


def test_build_retrospective_entry_identity_fixture_matches_hash():
    # Retrospective entries also strip identity before hashing/storing.
    plain = _fixture("m1", "2026-01-02T00:00:00")
    branded = _identity_fixture("m1", "2026-01-02T00:00:00")
    kwargs = {
        "logged_at": "2026-12-18T12:00:00",
        "model_version": "retro-m",
        "dataset_version": "v1",
        "cutoff": "2026-01-01T00:00:00",
        "provenance": {"train_before": "2026-01-01"},
    }
    plain_entry = build_retrospective_entry(plain, **kwargs)
    branded_entry = build_retrospective_entry(branded, **kwargs)
    assert branded_entry["content_hash"] == plain_entry["content_hash"]
    assert branded_entry["fixture"] == plain_entry["fixture"]


def test_stripped_entries_pass_parse_and_read_log(tmp_path):
    # Entries built from identity-carrying fixtures still satisfy the
    # strict log parser and read_log round-trip.
    artifact = _artifact(
        [_identity_fixture("m1", "2026-01-02T00:00:00")],
        "2026-01-01T00:00:00",
    )
    entry = build_entry(artifact, _identity_fixture())
    line = json.dumps(entry, sort_keys=True, ensure_ascii=False)
    parsed = parse_log_lines([line])
    assert parsed == [entry]
    log_path = tmp_path / "forecast_log.jsonl"
    log_path.write_text(line + "\n", encoding="utf-8")
    assert read_log(log_path) == [entry]


def _display_field_fixture(match_id="m1", scheduled_at="2026-01-02T00:00:00"):
    """Build a v6 fixture carrying event/home display fields and identity.

    Args:
        match_id: The fixture match id string.
        scheduled_at: The ISO-8601 scheduled start string.

    Returns:
        A fixture dict with team identity plus ``event_id``,
        ``event_key`` and ``in_home_window``.

    Raises:
        Nothing.
    """
    fixture = _identity_fixture(match_id, scheduled_at)
    fixture["event_id"] = 2766
    fixture["event_key"] = "2766"
    fixture["in_home_window"] = True
    return fixture


def test_freeze_fixture_strips_display_only_event_home_fields():
    # A v6 fixture with event_id/event_key/in_home_window and team
    # identity freezes to the same v4-shaped fixture as the bare
    # fixture, and the input is not mutated.
    bare = _fixture("m1", "2026-01-02T00:00:00")
    decorated = _display_field_fixture("m1", "2026-01-02T00:00:00")
    original = json.loads(json.dumps(decorated))
    frozen = freeze_fixture(decorated)
    assert frozen == bare
    assert "event_id" not in frozen
    assert "event_key" not in frozen
    assert "in_home_window" not in frozen
    assert decorated == original


def test_build_entry_display_fields_match_bare_v4_hash_and_shape():
    # Live entries built from a v6 decorated fixture hash and store
    # exactly like the bare v4-shaped fixture.
    bare = _fixture("m1", "2026-01-02T00:00:00")
    decorated = _display_field_fixture("m1", "2026-01-02T00:00:00")
    artifact = _artifact([bare], "2026-01-01T00:00:00")
    bare_entry = build_entry(artifact, bare)
    decorated_entry = build_entry(artifact, decorated)
    assert decorated_entry["content_hash"] == bare_entry["content_hash"]
    assert decorated_entry["fixture"] == bare_entry["fixture"]


def test_build_retrospective_entry_display_fields_match_bare_v4_hash():
    # Retrospective entries also strip the display-only event/home
    # fields before hashing and storing.
    bare = _fixture("m1", "2026-01-02T00:00:00")
    decorated = _display_field_fixture("m1", "2026-01-02T00:00:00")
    kwargs = {
        "logged_at": "2026-12-18T12:00:00",
        "model_version": "retro-m",
        "dataset_version": "v1",
        "cutoff": "2026-01-01T00:00:00",
        "provenance": {"train_before": "2026-01-01"},
    }
    bare_entry = build_retrospective_entry(bare, **kwargs)
    decorated_entry = build_retrospective_entry(decorated, **kwargs)
    assert decorated_entry["content_hash"] == bare_entry["content_hash"]
    assert decorated_entry["fixture"] == bare_entry["fixture"]


def _v7_display_fixture(match_id="m1",
                        scheduled_at="2026-01-02T00:00:00"):
    """Build a v7 fixture carrying both new display keys and identity.

    Args:
        match_id: The fixture match id string.
        scheduled_at: The ISO-8601 scheduled start string.

    Returns:
        A v6-decorated fixture plus ``data_backing`` and
        ``veto_impact``.

    Raises:
        Nothing.
    """
    fixture = _display_field_fixture(match_id, scheduled_at)
    fixture["data_backing"] = {
        "level": "solid",
        "team_a": {"matches": 25, "maps": 30, "cold_start": False},
        "team_b": {"matches": 25, "maps": 35, "cold_start": False},
        "cold_start": False,
    }
    fixture["veto_impact"] = "moderate"
    return fixture


def test_freeze_fixture_strips_v7_display_keys_without_mutating():
    # A v7 fixture freezes to the same bare fixture; both display keys
    # are stripped and the input is untouched.
    bare = _fixture("m1", "2026-01-02T00:00:00")
    decorated = _v7_display_fixture("m1", "2026-01-02T00:00:00")
    original = json.loads(json.dumps(decorated))
    frozen = freeze_fixture(decorated)
    assert frozen == bare
    assert "data_backing" not in frozen
    assert "veto_impact" not in frozen
    assert decorated == original


def test_build_entry_v7_display_fields_match_bare_hash_and_shape():
    # Live entries built from a v7 fixture hash and store exactly like
    # the bare fixture.
    bare = _fixture("m1", "2026-01-02T00:00:00")
    decorated = _v7_display_fixture("m1", "2026-01-02T00:00:00")
    artifact = _artifact([bare], "2026-01-01T00:00:00")
    bare_entry = build_entry(artifact, bare)
    decorated_entry = build_entry(artifact, decorated)
    assert decorated_entry["content_hash"] == bare_entry["content_hash"]
    assert decorated_entry["fixture"] == bare_entry["fixture"]


def test_build_retrospective_entry_v7_display_fields_match_bare_hash():
    # Retrospective entries strip both v7 display keys too.
    bare = _fixture("m1", "2026-01-02T00:00:00")
    decorated = _v7_display_fixture("m1", "2026-01-02T00:00:00")
    kwargs = {
        "logged_at": "2026-12-18T12:00:00",
        "model_version": "retro-m",
        "dataset_version": "v1",
        "cutoff": "2026-01-01T00:00:00",
        "provenance": {"train_before": "2026-01-01"},
    }
    bare_entry = build_retrospective_entry(bare, **kwargs)
    decorated_entry = build_retrospective_entry(decorated, **kwargs)
    assert decorated_entry["content_hash"] == bare_entry["content_hash"]
    assert decorated_entry["fixture"] == bare_entry["fixture"]


def _entry_for(
    fixture,
    model_version="test-model",
    dataset_version="v1",
    generated_at="2026-01-01T00:00:00",
):
    """Build a live forecast-log entry for one fixture dict.

    Args:
        fixture: The fixture dict to freeze into an entry.
        model_version: The artifact model version string.
        dataset_version: The artifact dataset version string.
        generated_at: The artifact generated-at ISO-8601 string.

    Returns:
        The schema-1 entry dict produced by :func:`build_entry`.

    Raises:
        KeyError: If the fixture or artifact lacks a required key
            (propagated from :func:`build_entry`).
    """
    artifact = _artifact([fixture], generated_at)
    artifact["model_version"] = model_version
    artifact["dataset_version"] = dataset_version
    return build_entry(artifact, fixture)


def test_select_new_entries_ignores_float_noise():
    # M54 5a: float noise within 1e-9 in a top-level probability, a
    # nested list value and a tiny value counts as unchanged.
    old = _fixture("m1", "2026-01-02T00:00:00", 0.6)
    old["interval"] = [0.6, 0.7]
    old["tiny"] = 1e-20
    existing = [_entry_for(old)]
    new = _fixture("m1", "2026-01-02T00:00:00", 0.6 + 2e-16)
    new["interval"] = [0.6 + 2e-16, 0.7 - 2e-16]
    new["tiny"] = 9.2e-21
    to_append, counts = select_new_entries(_artifact([new]), existing)
    assert to_append == []
    assert counts == {"appended": 0, "unchanged": 1, "skipped_started": 0}


def test_select_new_entries_real_change_and_tolerance_boundary():
    # M54 5b: a 1e-6 change appends; 2e-9 (above 1e-9) appends; 5e-10
    # (within the 1e-9 tolerance) is unchanged.
    base = _fixture("m1", "2026-01-02T00:00:00", 0.6)
    existing = [_entry_for(base)]
    for delta, expected in ((1e-6, 1), (2e-9, 1), (5e-10, 0)):
        changed = _fixture("m1", "2026-01-02T00:00:00", 0.6 + delta)
        to_append, counts = select_new_entries(
            _artifact([changed]), existing
        )
        assert len(to_append) == expected, delta
        assert counts["appended"] == expected, delta


def test_select_new_entries_anchor_does_not_creep():
    # M54 5c: a sub-tolerance change is unchanged so the log anchor stays
    # at p; a 1.2e-9 change against that same anchor appends.
    base = _fixture("m1", "2026-01-02T00:00:00", 0.6)
    existing = [_entry_for(base)]
    near = _fixture("m1", "2026-01-02T00:00:00", 0.6 + 6e-10)
    to_append, counts = select_new_entries(_artifact([near]), existing)
    assert to_append == []
    assert counts["unchanged"] == 1
    far = _fixture("m1", "2026-01-02T00:00:00", 0.6 + 1.2e-9)
    to_append, counts = select_new_entries(_artifact([far]), existing)
    assert len(to_append) == 1
    assert counts["appended"] == 1


def test_select_new_entries_structural_changes_append():
    # M54 5d: null -> list, list length change, added key, changed
    # string and changed int all append despite identical numbers.
    cases = [
        ({"interval": None}, {"interval": [0.4, 0.6]}),
        ({"masses": [0.5, 0.5]}, {"masses": [0.5, 0.3, 0.2]}),
        ({}, {"extra": 1}),
        ({"narrative": "a"}, {"narrative": "b"}),
        ({"n_games_backing": 3}, {"n_games_backing": 4}),
    ]
    for old_fields, new_fields in cases:
        old = _fixture("m1", "2026-01-02T00:00:00", 0.6)
        old.update(old_fields)
        new = _fixture("m1", "2026-01-02T00:00:00", 0.6)
        new.update(new_fields)
        to_append, counts = select_new_entries(
            _artifact([new]), [_entry_for(old)]
        )
        assert len(to_append) == 1, new_fields
        assert counts["appended"] == 1


def test_select_new_entries_version_change_appends_with_same_fixture():
    # M54 5e: identical fixture numbers but a different model_version or
    # dataset_version always append.
    fixture = _fixture("m1", "2026-01-02T00:00:00", 0.6)
    existing = [_entry_for(fixture)]
    for field in ("model_version", "dataset_version"):
        artifact = _artifact([fixture])
        artifact[field] = "changed"
        to_append, counts = select_new_entries(artifact, existing)
        assert len(to_append) == 1, field
        assert counts["appended"] == 1


def test_values_equivalent_unit_cases():
    # M54 5f: bool vs int, int vs float, NaN, inf, None, str and the
    # relative-tolerance branch behave exactly as D2 specifies.
    nan = float("nan")
    assert _values_equivalent(True, 1) is False
    assert _values_equivalent(1, 1.0) is True
    assert _values_equivalent(nan, nan) is True
    assert _values_equivalent(float("inf"), float("inf")) is True
    assert _values_equivalent(float("inf"), float("-inf")) is False
    assert _values_equivalent(None, 0.0) is False
    assert _values_equivalent("a", "a") is True
    assert _values_equivalent(1000.0, 1000.0 + 5e-7) is True
    assert _values_equivalent(1000.0, 1000.01) is False


def test_forecast_equivalent_unit_cases():
    # M54 5f: the content_hash fast path and the model/dataset version
    # checks short-circuit as D4 specifies; a tampered hash on an
    # identical fixture still compares equivalent via the fallback.
    fixture = _fixture("m1", "2026-01-02T00:00:00", 0.6)
    entry = _entry_for(fixture)
    assert forecast_equivalent(entry, _entry_for(fixture)) is True
    tampered = dict(entry)
    tampered["content_hash"] = "deadbeef"
    assert forecast_equivalent(entry, tampered) is True
    other_model = _entry_for(fixture, model_version="other-model")
    assert forecast_equivalent(entry, other_model) is False
    other_data = _entry_for(fixture, dataset_version="v2")
    assert forecast_equivalent(entry, other_data) is False


def test_append_preserves_full_float_precision_and_hash():
    # M54 5g: an appended entry stores the exported float bit-for-bit
    # and hashes the exact frozen fixture.
    exact = 0.1 + 0.2
    fixture = _fixture("m1", "2026-01-02T00:00:00", exact)
    assert fixture["overall"]["p_a_wins_series"] == 0.30000000000000004
    to_append, _ = select_new_entries(_artifact([fixture]), [])
    assert len(to_append) == 1
    entry = to_append[0]
    stored = entry["fixture"]["overall"]["p_a_wins_series"]
    assert stored == exact
    assert entry["content_hash"] == content_hash(
        freeze_fixture(fixture), "test-model", "v1"
    )
