"""Tests for the P18 scraped-fixture default in the export driver.

Covers, in plan order: the resolver-swap end-to-end run (a past fixture
is still dropped, an exact-as-of fixture kept, the Bo5 flag still
applies and a team missing from the name map is forecast cold-start
with its scraped name under the task 124 default policy), the explicit
``--fixtures``
override winning over the default path, the missing-default
``FileNotFoundError`` hint naming ``drivers.scrape_fixtures``, the
missing-explicit raise with no hint, the ``scraped_at`` INFO log in
:func:`drivers.export_predictions.read_fixtures`, the
:func:`drivers.export_predictions.default_fixtures_path` resolution
rule, and the off-season ``"fixtures": []`` state flowing through the
swap.

**Deliberate choice (item 6).** Every test writes the default-path file
through the real :func:`drivers.scrape_fixtures.write_fixtures_file`
from a real :class:`scraper.upcoming.UpcomingRun` of real
:class:`scraper.upcoming.UpcomingFixture` objects, so the swap is
exercised against P17's actual serializer rather than hand-written
dicts. No network and no ``slow`` marker: the ``Predictor`` and
``evaluate.load_matches_table`` are stubbed with the shared builders in
``tests/_presentation_fixture_builders.py``, exactly as in
``tests/test_export_predictions.py``.
"""

import json
import logging
from datetime import datetime
from functools import partial
from pathlib import Path

import pytest

from drivers import export_predictions as ep
from drivers import scrape_fixtures as sf
from presentation import contract
from scraper import upcoming
from tests._presentation_fixture_builders import (
    _load_matches_table_stub,
    _make_result,
    _make_series,
    _stub_matches_df,
    _StubPredictor,
    _write_json,
)

# One fixed as-of date: the exact-as-of fixture below matches it and the
# past fixture falls strictly before it (D9).
AS_OF = "2026-09-13T10:00:00"


def _upcoming_fixture(match_id, scheduled_at, best_of, team_a_id, team_b_id):
    """Build one real :class:`scraper.upcoming.UpcomingFixture`.

    Args:
        match_id: The fixture's match id.
        scheduled_at: The naive-UTC scheduled-at ISO string.
        best_of: The series format (``"Bo3"``/``"Bo5"``).
        team_a_id: Team A's id.
        team_b_id: Team B's id.

    Returns:
        A frozen :class:`scraper.upcoming.UpcomingFixture` with the
        given fields and derived display-name/url extras.

    Raises:
        Nothing; pure construction.
    """
    return upcoming.UpcomingFixture(
        match_id=match_id,
        event="VCT 2026: EMEA Stage 2",
        scheduled_at=scheduled_at,
        best_of=best_of,
        team_a_id=team_a_id,
        team_b_id=team_b_id,
        team_a_name=f"Team {team_a_id}",
        team_b_name=f"Team {team_b_id}",
        url=f"https://www.vlr.gg/{match_id}/match",
    )


def _write_scraped_file(
    tmp_path, fixtures, *, scraped_at="2026-09-13T09:00:00",
    event_urls=("https://www.vlr.gg/event/matches/1",),
):
    """Write P17's real serializer output to the default path.

    Args:
        tmp_path: The pytest tmp dir (the ``--output-dir``).
        fixtures: The iterable of :class:`scraper.upcoming.UpcomingFixture`
            objects to serialize.
        scraped_at: The top-level ``scraped_at`` string to record.
        event_urls: The ``source_event_urls`` list to record.

    Returns:
        The written file :class:`pathlib.Path`.

    Raises:
        OSError: Propagated from
            :func:`drivers.scrape_fixtures.write_fixtures_file` on a
            write failure.
    """
    run = upcoming.UpcomingRun(fixtures=list(fixtures))
    path = tmp_path / "v1" / sf.UPCOMING_FIXTURES_FILENAME
    sf.write_fixtures_file(path, run, scraped_at, event_urls)
    return path


def _install_stubs(monkeypatch, stub, matches_df=None):
    """Patch the matches-table loader and ``Predictor`` constructor.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        stub: The ``_StubPredictor`` standing in for
            ``drivers.predict.Predictor``.
        matches_df: An optional custom matches DataFrame; defaults to
            :func:`_stub_matches_df`.

    Returns:
        Nothing; patches ``ep.evaluate.load_matches_table`` and
        ``ep.predict.Predictor``.

    Raises:
        Nothing.
    """
    if matches_df is None:
        matches_df = _stub_matches_df()
    monkeypatch.setattr(
        ep.evaluate,
        "load_matches_table",
        partial(_load_matches_table_stub, matches_df),
    )
    monkeypatch.setattr(ep.predict, "Predictor", stub)


# --------------------------------------------------------------------------
# Resolver-swap end to end (roadmap-mandated)
# --------------------------------------------------------------------------


def test_resolver_swap_end_to_end(tmp_path, monkeypatch, caplog):
    # A P17-serialized file read from the default path keeps the
    # past-drop, the exact-as-of keep, the Bo5 flag, and cold-starts
    # the unknown team with its scraped name (task 124 D2), logging
    # dropped_past=1 failed=0 cold_start=1 excluded_unknown_team=0.
    fixtures = [
        _upcoming_fixture("past", "2026-09-12T10:00:00", "Bo3", "P1", "P2"),
        _upcoming_fixture("exact", "2026-09-13T10:00:00", "Bo3", "A", "B"),
        _upcoming_fixture("bo3", "2026-09-14T10:00:00", "Bo3", "A", "B"),
        _upcoming_fixture("bo5", "2026-09-15T10:00:00", "Bo5", "A", "B"),
        _upcoming_fixture("unknown", "2026-09-16T10:00:00", "Bo3", "Z", "A"),
    ]
    _write_scraped_file(tmp_path, fixtures)
    result_bo3 = _make_result()
    result_bo5 = _make_result(series=_make_series([0.1] * 6, 5))
    stub = _StubPredictor(results=[result_bo3, result_bo3, result_bo5])
    _install_stubs(monkeypatch, stub)
    caplog.set_level(logging.INFO)
    ep.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--tracked-events",
            str(tmp_path / "no_such_tracked_events.json"),
            "--as-of-date", AS_OF,
            "--branding-overrides",
            str(tmp_path / "no_such_overrides.json"),
            "--logo-root",
            str(tmp_path / "no_such_logo_root"),
        ]
    )

    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert contract.validate_artifact(artifact) is None
    match_ids = [fixture["match_id"] for fixture in artifact["fixtures"]]
    assert "past" not in match_ids
    assert "exact" in match_ids
    assert "bo3" in match_ids
    assert "bo5" in match_ids
    assert "unknown" in match_ids
    by_id = {fixture["match_id"]: fixture for fixture in artifact["fixtures"]}
    assert by_id["bo5"]["bo5_unvalidated"] is True
    assert by_id["bo3"]["bo5_unvalidated"] is False
    assert by_id["unknown"]["team_a"] == {
        "id": "Z",
        "name": "Team Z",
        "tag": None,
        "logo": None,
        "color": {"light": "#7a7a7a", "dark": "#7a7a7a"},
    }

    # Exactly four predict calls — the three known fixtures plus the
    # cold-started unknown-team fixture; the past record is dropped.
    assert len(stub.calls) == 4
    called_pairs = {(team_a, team_b) for team_a, team_b, *_ in stub.calls}
    assert ("Z", "A") in called_pairs
    for team_a, team_b in called_pairs:
        assert team_a in {"A", "B", "Z"}
        assert team_b in {"A", "B", "Z"}
    assert not any(
        record.levelno == logging.ERROR
        and "Z" in record.getMessage()
        for record in caplog.records
    )
    assert "dropped_past=1" in caplog.text
    assert "failed=0" in caplog.text
    assert "cold_start=1 excluded_unknown_team=0" in caplog.text


# --------------------------------------------------------------------------
# Explicit override / missing files
# --------------------------------------------------------------------------


def test_explicit_fixtures_flag_wins(tmp_path, monkeypatch):
    # With both a default-path file and an explicit file present, only
    # the explicit file's fixtures are exported.
    _write_scraped_file(
        tmp_path,
        [_upcoming_fixture("default", "2026-09-14T10:00:00", "Bo3", "A", "B")],
    )
    explicit = tmp_path / "explicit.json"
    _write_json(
        explicit,
        {
            "fixtures": [
                {
                    "match_id": "explicit",
                    "event": "VCT 2026: EMEA Stage 2",
                    "scheduled_at": "2026-09-14T10:00:00",
                    "best_of": "Bo3",
                    "team_a_id": "A",
                    "team_b_id": "B",
                }
            ]
        },
    )
    stub = _StubPredictor(results=[_make_result()])
    _install_stubs(monkeypatch, stub)
    ep.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--tracked-events",
            str(tmp_path / "no_such_tracked_events.json"),
            "--as-of-date", AS_OF,
            "--fixtures", str(explicit),
            "--branding-overrides",
            str(tmp_path / "no_such_overrides.json"),
            "--logo-root",
            str(tmp_path / "no_such_logo_root"),
        ]
    )
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert [fixture["match_id"] for fixture in artifact["fixtures"]] == [
        "explicit"
    ]


def test_missing_default_file_hints_and_raises(tmp_path, monkeypatch, caplog):
    # No default file and no --fixtures: FileNotFoundError with an ERROR
    # hint naming drivers.scrape_fixtures and the resolved path; the
    # Predictor is never constructed and nothing is written.
    stub = _StubPredictor(results=[_make_result()])
    _install_stubs(monkeypatch, stub)
    caplog.set_level(logging.ERROR)
    with pytest.raises(FileNotFoundError):
        ep.main(
            [
                "--output-dir", str(tmp_path),
                "--version", "v1",
                "--tracked-events",
                str(tmp_path / "no_such_tracked_events.json"),
                "--as-of-date", AS_OF,
                "--branding-overrides",
                str(tmp_path / "no_such_overrides.json"),
                "--logo-root",
                str(tmp_path / "no_such_logo_root"),
            ]
        )
    assert "drivers.scrape_fixtures" in caplog.text
    assert str(tmp_path / "v1" / "upcoming_fixtures.json") in caplog.text
    assert stub.construction_kwargs == []
    assert not (tmp_path / "v1" / "predictions.json").exists()


def test_missing_explicit_file_raises_without_hint(
    tmp_path, monkeypatch, caplog
):
    # A nonexistent explicit --fixtures raises FileNotFoundError with no
    # scrape_fixtures hint.
    stub = _StubPredictor(results=[_make_result()])
    _install_stubs(monkeypatch, stub)
    caplog.set_level(logging.ERROR)
    with pytest.raises(FileNotFoundError):
        ep.main(
            [
                "--output-dir", str(tmp_path),
                "--version", "v1",
                "--tracked-events",
                str(tmp_path / "no_such_tracked_events.json"),
                "--as-of-date", AS_OF,
                "--fixtures", str(tmp_path / "nope.json"),
                "--branding-overrides",
                str(tmp_path / "no_such_overrides.json"),
                "--logo-root",
                str(tmp_path / "no_such_logo_root"),
            ]
        )
    assert "drivers.scrape_fixtures" not in caplog.text


# --------------------------------------------------------------------------
# scraped_at logging (D28)
# --------------------------------------------------------------------------


def test_read_fixtures_logs_scraped_at_once(tmp_path, caplog):
    # A non-empty string scraped_at is logged exactly once at INFO.
    path = _write_scraped_file(
        tmp_path,
        [_upcoming_fixture("1", "2026-09-14T10:00:00", "Bo3", "A", "B")],
    )
    caplog.set_level(logging.INFO)
    ep.read_fixtures(path, datetime.fromisoformat(AS_OF))
    matches = [
        record for record in caplog.records if "scraped_at=" in record.message
    ]
    assert len(matches) == 1
    assert "2026-09-13T09:00:00" in matches[0].message


def test_read_fixtures_no_scraped_at_key_logs_nothing(tmp_path, caplog):
    # A file without the scraped_at key logs no scraped_at line.
    path = tmp_path / "fixtures.json"
    _write_json(path, {"fixtures": []})
    caplog.set_level(logging.INFO)
    ep.read_fixtures(path, datetime.fromisoformat(AS_OF))
    assert not any(
        "scraped_at=" in record.message for record in caplog.records
    )


def test_read_fixtures_non_string_scraped_at_logs_nothing(tmp_path, caplog):
    # A non-string scraped_at is ignored, never fatal.
    path = tmp_path / "fixtures.json"
    _write_json(path, {"fixtures": [], "scraped_at": 5})
    caplog.set_level(logging.INFO)
    specs, stats = ep.read_fixtures(path, datetime.fromisoformat(AS_OF))
    assert specs == []
    assert stats.n_records == 0
    assert not any(
        "scraped_at=" in record.message for record in caplog.records
    )


# --------------------------------------------------------------------------
# default_fixtures_path / off-season
# --------------------------------------------------------------------------


def test_default_fixtures_path_resolution():
    # The shared rule returns <dir>/<version>/upcoming_fixtures.json.
    path = ep.default_fixtures_path("d", "v9")
    assert path == Path("d") / "v9" / "upcoming_fixtures.json"
    assert path.name == sf.UPCOMING_FIXTURES_FILENAME


def test_off_season_default_path_writes_empty_artifact(tmp_path, monkeypatch):
    # An empty scraped file read from the default path writes a valid
    # artifact with "fixtures": [] (decision H's off-season state).
    _write_scraped_file(tmp_path, [])
    stub = _StubPredictor(results=[])
    _install_stubs(monkeypatch, stub)
    ep.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--tracked-events",
            str(tmp_path / "no_such_tracked_events.json"),
            "--as-of-date", AS_OF,
            "--branding-overrides",
            str(tmp_path / "no_such_overrides.json"),
            "--logo-root",
            str(tmp_path / "no_such_logo_root"),
        ]
    )
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert artifact["fixtures"] == []
    assert contract.validate_artifact(artifact) is None
