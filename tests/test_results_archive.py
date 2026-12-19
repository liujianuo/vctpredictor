"""Tests for the committed results archive module (P32, results_archive)."""

import json

import numpy as np
import pandas as pd
import pytest

from presentation import results_archive as ra


def _matches_df():
    """Build a synthetic two-match completed matches table.

    Returns:
        A DataFrame with both :data:`ra.MATCH_COLUMNS` plus an extra
        column the archive does not store.

    Raises:
        Nothing.
    """
    return pd.DataFrame(
        [
            {
                "match_id": 200,
                "event_name": "Valorant Champions 2026",
                "date": "2026-09-25T05:00:00",
                "team1_id": 2,
                "team1_name": "Team Two",
                "team2_id": 3,
                "team2_name": "Team Three",
                "team1_score": 2,
                "team2_score": 1,
                "best_of": "Bo3",
                "status": "completed",
                "url": "https://example.invalid/200",
            },
            {
                "match_id": 100,
                "event_name": "Valorant Champions 2026",
                "date": "2026-09-24T05:00:00",
                "team1_id": 1,
                "team1_name": "Team One",
                "team2_id": 2,
                "team2_name": "Team Two",
                "team1_score": 2,
                "team2_score": 0,
                "best_of": "Bo3",
                "status": "completed",
                "url": "https://example.invalid/100",
            },
        ]
    )


def _maps_df():
    """Build a synthetic three-row maps table.

    Returns:
        A DataFrame with the archived map columns.

    Raises:
        Nothing.
    """
    return pd.DataFrame(
        [
            {
                "match_id": 200,
                "map_index": 1,
                "map_name": "Haven",
                "team1_score": 13,
                "team2_score": 9,
                "duration": 2100,
            },
            {
                "match_id": 100,
                "map_index": 0,
                "map_name": "Ascent",
                "team1_score": 13,
                "team2_score": 7,
                "duration": 1900,
            },
            {
                "match_id": 100,
                "map_index": 1,
                "map_name": "Haven",
                "team1_score": 13,
                "team2_score": 11,
                "duration": 2200,
            },
        ]
    )


def _veto_df():
    """Build a synthetic veto-actions table.

    Returns:
        A DataFrame with the veto columns.

    Raises:
        Nothing.
    """
    return pd.DataFrame(
        [
            {
                "match_id": 100,
                "step_index": 0,
                "team": "ONE",
                "action": "ban",
                "map_name": "Split",
            },
            {
                "match_id": 100,
                "step_index": 1,
                "team": "TWO",
                "action": "ban",
                "map_name": "Lotus",
            },
            {
                "match_id": 200,
                "step_index": 0,
                "team": "TWO",
                "action": "ban",
                "map_name": "Split",
            },
            {
                "match_id": 200,
                "step_index": 1,
                "team": "THREE",
                "action": "ban",
                "map_name": "Lotus",
            },
        ]
    )


def _abbrev():
    """Build the per-match veto tag maps for the synthetic matches.

    Returns:
        A dict mapping match ids to tag -> team id dicts.

    Raises:
        Nothing.
    """
    return {
        "100": {"ONE": "1", "TWO": "2"},
        "200": {"TWO": "2", "THREE": "3"},
    }


def _source():
    """Build a synthetic archive source provenance dict.

    Returns:
        A source dict with a version, event names and table hashes.

    Raises:
        Nothing.
    """
    return {
        "version": "world2026",
        "event_names": ["Valorant Champions 2026"],
        "tables_sha256": {
            "matches.parquet": "m",
            "maps.parquet": "p",
            "veto_actions.parquet": "v",
        },
    }


def _payload():
    """Build a valid archive payload over the synthetic tables.

    Returns:
        The payload dict.

    Raises:
        ValueError: If the synthetic tables violate the builder rules.

    """
    return ra.build_archive_payload(
        _matches_df(),
        _maps_df(),
        _veto_df(),
        _abbrev(),
        match_ids=["100", "200"],
        source=_source(),
        no_forecast_notes={"200": "not yet run"},
    )


def test_build_and_parse_roundtrip():
    # A built payload parses back to DataFrames with sorted rows and the
    # mappings intact.
    payload = _payload()
    archive = ra.parse_archive(json.loads(ra.serialize_archive(payload)))
    assert archive.match_ids == ["100", "200"]
    assert len(archive.maps_df) == 3
    assert len(archive.veto_df) == 4
    assert list(archive.matches_df["match_id"]) == ["100", "200"]
    assert list(archive.maps_df["map_name"]) == [
        "Ascent",
        "Haven",
        "Haven",
    ]
    assert list(archive.veto_df["match_id"]) == ["100", "100", "200", "200"]
    assert archive.abbreviation_to_id == _abbrev()
    assert archive.no_forecast_notes == {"200": "not yet run"}
    assert archive.source == _source()


def test_serialize_is_deterministic():
    # Shuffled input rows produce identical serialized text.
    shuffled_matches = _matches_df().iloc[::-1].reset_index(drop=True)
    shuffled_maps = _maps_df().iloc[::-1].reset_index(drop=True)
    shuffled_veto = _veto_df().iloc[::-1].reset_index(drop=True)
    first = ra.build_archive_payload(
        _matches_df(),
        _maps_df(),
        _veto_df(),
        _abbrev(),
        match_ids=["200", "100"],
        source=_source(),
        no_forecast_notes={"200": "not yet run"},
    )
    second = ra.build_archive_payload(
        shuffled_matches,
        shuffled_maps,
        shuffled_veto,
        _abbrev(),
        match_ids=["100", "200"],
        source=_source(),
        no_forecast_notes={"200": "not yet run"},
    )
    assert ra.serialize_archive(first) == ra.serialize_archive(second)


def test_nan_and_numpy_values_become_json_native():
    # NaN and numpy scalars convert to plain JSON-native values.
    matches = _matches_df()
    maps = _maps_df()
    maps["duration"] = [np.int64(10), np.nan, 30.5]
    maps["map_name"] = [
        np.str_("Haven"),
        "Ascent",
        "Haven",
    ]
    payload = ra.build_archive_payload(
        matches,
        maps,
        _veto_df(),
        _abbrev(),
        match_ids=["100", "200"],
        source=_source(),
        no_forecast_notes={},
    )
    text = ra.serialize_archive(payload)
    assert "NaN" not in text
    assert any(
        row["duration"] is None for row in payload["maps"]
    )
    assert any(
        row["duration"] == 10 for row in payload["maps"]
    )
    assert all(
        type(row["duration"]) in (int, float, type(None))
        for row in payload["maps"]
    )
    json.loads(text)


# Optional series_stage is emitted when present in the source table.
def test_archive_emits_series_stage_when_present():
    matches = _matches_df()
    matches["series_stage"] = [
        "Playoffs: Lower Final",
        "Playoffs: Grand Final",
    ]
    payload = ra.build_archive_payload(
        matches,
        _maps_df(),
        _veto_df(),
        _abbrev(),
        match_ids=["100", "200"],
        source=_source(),
        no_forecast_notes={},
    )
    rows = {row["match_id"]: row for row in payload["matches"]}
    assert rows["100"]["series_stage"] == "Playoffs: Grand Final"
    assert rows["200"]["series_stage"] == "Playoffs: Lower Final"
    parsed = ra.parse_archive(json.loads(ra.serialize_archive(payload)))
    assert list(parsed.matches_df["series_stage"]) == [
        "Playoffs: Grand Final",
        "Playoffs: Lower Final",
    ]


# Absent series_stage is omitted from the payload entirely.
def test_archive_omits_series_stage_when_absent():
    payload = _payload()
    assert all("series_stage" not in row for row in payload["matches"])
    assert "series_stage" not in ra.serialize_archive(payload)


# Parsing a payload without series_stage fills the column with None.
def test_parse_archive_without_series_stage_fills_none():
    payload = _payload()
    archive = ra.parse_archive(json.loads(ra.serialize_archive(payload)))
    assert "series_stage" in archive.matches_df.columns
    assert archive.matches_df["series_stage"].isna().all()


# The committed archive carries a string series_stage on every match row.
def test_committed_archive_has_series_stage_on_every_match():
    archive = ra.read_archive("data/v1/results_archive.json")
    assert archive is not None
    stages = archive.matches_df.set_index("match_id")["series_stage"]
    assert len(stages) == 34
    assert all(isinstance(value, str) for value in stages)
    assert stages.loc["754737"] == "Playoffs: Grand Final"


# A non-string, non-null series_stage is rejected on parse.
def test_parse_archive_rejects_non_str_series_stage():
    payload = _payload()
    payload["matches"][0]["series_stage"] = 5
    with pytest.raises(ValueError, match="series_stage"):
        ra.parse_archive(payload)


def test_parse_rejects_wrong_schema():
    # archive_schema must be 1.
    payload = _payload()
    payload["archive_schema"] = 2
    with pytest.raises(ValueError, match="archive_schema"):
        ra.parse_archive(payload)


def test_parse_rejects_extra_key():
    # The top-level key set must be exact.
    payload = _payload()
    payload["extra"] = 1
    with pytest.raises(ValueError, match="expected exactly"):
        ra.parse_archive(payload)


def test_parse_rejects_duplicate_match_id():
    # Duplicate match ids are rejected.
    payload = _payload()
    payload["matches"].append(dict(payload["matches"][0]))
    with pytest.raises(ValueError, match="duplicate match_id"):
        ra.parse_archive(payload)


def test_parse_rejects_orphan_map_row():
    # A map row for an unarchived match is rejected.
    payload = _payload()
    payload["maps"].append(
        {
            "match_id": "999",
            "map_index": 0,
            "map_name": "Ascent",
            "team1_score": 13,
            "team2_score": 1,
        }
    )
    with pytest.raises(ValueError, match="unarchived"):
        ra.parse_archive(payload)


def test_parse_rejects_foreign_abbreviation_id():
    # An abbreviation map resolving outside the match's teams is rejected.
    payload = _payload()
    payload["abbreviation_to_id"]["100"] = {"ONE": "1", "TWO": "9"}
    with pytest.raises(ValueError, match="abbreviation_to_id"):
        ra.parse_archive(payload)


def test_parse_rejects_non_completed_status():
    # Only completed matches may be archived.
    payload = _payload()
    payload["matches"][0]["status"] = "ongoing"
    with pytest.raises(ValueError, match="completed"):
        ra.parse_archive(payload)


def test_parse_rejects_unknown_note_id():
    # A no-forecast note for an unarchived match id is rejected.
    payload = _payload()
    payload["no_forecast_notes"]["999"] = "oops"
    with pytest.raises(ValueError, match="no_forecast_notes"):
        ra.parse_archive(payload)


def test_build_rejects_missing_match_id():
    # Requesting an id absent from matches_df raises ValueError.
    with pytest.raises(ValueError, match="missing from matches_df"):
        ra.build_archive_payload(
            _matches_df(),
            _maps_df(),
            _veto_df(),
            _abbrev(),
            match_ids=["100", "999"],
            source=_source(),
            no_forecast_notes={},
        )


def test_read_archive_absent_returns_none(tmp_path):
    # A missing archive file is the pre-P32 state, not an error.
    assert ra.read_archive(tmp_path / "missing.json") is None
