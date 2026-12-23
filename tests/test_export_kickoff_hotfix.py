"""Tests for the task 124 Kickoff 2027 live-export hotfix.

Covers the pending-row side-name fix (D1), the cold-start/exclude
unknown-team policies (D2/D3), the all-unknown scraper guard (D4), the
zero-forecast path (D3/F4), the scraper-name extras (F3) and one slow
real-world cold-start smoke test.

The recorded fixture JSON mirrors GitHub run 50633126520. The log names
only the unknown ids 23069, 7967, 4572 and 14461; known ids K1/K2 and
every display name are reconstructed placeholders (also stated in the
fixture's ``_note`` key, which ``read_fixtures`` tolerates).
"""

import json
import logging
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd
import pytest

from drivers import check_artifact_delta, predict
from drivers import export_predictions as ep
from features import _shared
from models.greedy_veto_simulator import SimulatedVetoAction
from presentation import contract
from tests._presentation_fixture_builders import (
    _load_matches_table_stub,
    _make_actions,
    _make_result,
    _StubPredictor,
    _write_json,
)
from utils.config import load_config

RECORDED_FIXTURES = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "kickoff_2027_emea_upcoming.json"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
_REAL_DATA_DIR = REPO_ROOT / "data"
PREVIOUS_ARTIFACT = (
    REPO_ROOT / "tests" / "fixtures" / "presentation" / "dev_artifact.json"
)
AS_OF = "2026-12-20T13:47:55"
EVENT = "VCT 2027: EMEA Kickoff"


def _kickoff_matches_df():
    """Build a matches frame containing the known fixture team ids.

    Returns:
        A two-row ``pandas.DataFrame`` mapping ``2593``/``397`` and
        ``K1``/``K2`` to ``"Known <id>"`` names, with no row for the
        unknown ids ``23069``, ``7967``, ``4572`` or ``14461``.

    Raises:
        Nothing.
    """
    return pd.DataFrame(
        {
            "match_id": ["1001", "1002"],
            "event_name": ["Stub Event", "Stub Event"],
            "status": ["completed", "completed"],
            "date": ["2026-01-01", "2026-01-02"],
            "team1_id": ["2593", "K1"],
            "team1_name": ["Known 2593", "Known K1"],
            "team2_id": ["397", "K2"],
            "team2_name": ["Known 397", "Known K2"],
            "team1_score": [2, 2],
            "team2_score": [0, 0],
            "best_of": ["Bo3", "Bo3"],
        }
    )


def _install_stubs(monkeypatch, stub, matches_df=None):
    """Patch the matches-table loader and ``Predictor`` constructor.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        stub: The ``_StubPredictor`` standing in for
            ``drivers.predict.Predictor``.
        matches_df: An optional custom matches DataFrame; defaults to
            :func:`_kickoff_matches_df`.

    Returns:
        Nothing; patches ``ep.evaluate.load_matches_table`` and
        ``ep.predict.Predictor``.

    Raises:
        Nothing.
    """
    if matches_df is None:
        matches_df = _kickoff_matches_df()
    monkeypatch.setattr(
        ep.evaluate,
        "load_matches_table",
        partial(_load_matches_table_stub, matches_df),
    )
    monkeypatch.setattr(ep.predict, "Predictor", stub)


def _team_result(team_a, team_b):
    """Build a stub prediction result whose veto names both teams.

    Args:
        team_a: Team A's stable id, substituted for the placeholder
            ``"A"`` in :func:`_make_actions`.
        team_b: Team B's stable id, substituted for the placeholder
            ``"B"`` in :func:`_make_actions`.

    Returns:
        A synthetic :class:`drivers.predict.PredictionResult` whose
        predicted-veto actions name ``team_a``/``team_b`` (and ``None``
        on the decider), so ``reshape_fixture_core`` can resolve every
        veto team id from the fixture's names map.

    Raises:
        Nothing.
    """
    team_map = {"A": team_a, "B": team_b}
    actions = tuple(
        SimulatedVetoAction(
            action.step_index,
            None if action.team is None else team_map[action.team],
            action.action,
            action.map_name,
        )
        for action in _make_actions()
    )
    return _make_result(predicted_veto=actions)


def _load_recorded():
    """Load a fresh copy of the recorded Kickoff fixtures JSON object.

    Returns:
        The parsed top-level dict from
        ``tests/fixtures/kickoff_2027_emea_upcoming.json``.

    Raises:
        FileNotFoundError: If the recorded fixture file is missing.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    return json.loads(RECORDED_FIXTURES.read_text(encoding="utf-8"))


def _record(match_id, team_a_id, team_b_id, team_a_name, team_b_name):
    """Build one valid fixture record for the guard tests.

    Args:
        match_id: The fixture's match id.
        team_a_id: Team A's stable id.
        team_b_id: Team B's stable id.
        team_a_name: Team A's scraped display name.
        team_b_name: Team B's scraped display name.

    Returns:
        A dict with the six required D2 keys plus the scraped names and
        a source URL, scheduled after :data:`AS_OF`.

    Raises:
        Nothing.
    """
    return {
        "match_id": match_id,
        "event": EVENT,
        "scheduled_at": "2026-12-20T14:00:00",
        "best_of": "Bo3",
        "team_a_id": team_a_id,
        "team_b_id": team_b_id,
        "team_a_name": team_a_name,
        "team_b_name": team_b_name,
        "url": f"https://www.vlr.gg/{match_id}/match",
    }


def _summary_messages(caplog):
    """Return the export summary log lines captured by ``caplog``.

    Args:
        caplog: The pytest caplog fixture.

    Returns:
        A list of captured message strings starting with ``"exported "``.

    Raises:
        Nothing.
    """
    return [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("exported ")
    ]


def _write_registry(tmp_path, statuses):
    """Write a minimal tracked-events registry for the delta gate.

    Args:
        tmp_path: The pytest temporary directory.
        statuses: One event status string per synthetic EMEA 2027 event.

    Returns:
        The path to the written ``tracked.json`` registry.

    Raises:
        OSError: If the file cannot be written.
    """
    registry = {
        "schema_version": 1,
        "events": [
            {
                "id": 100 + index,
                "slug": f"event-{100 + index}",
                "name": f"Event {100 + index}",
                "region": "emea",
                "kind": "regional",
                "season": 2027,
                "status": status,
                "source": "discovered",
            }
            for index, status in enumerate(statuses)
        ],
    }
    path = tmp_path / "tracked.json"
    path.write_text(
        json.dumps(registry) + "\n", encoding="utf-8"
    )
    return path


def _real_world_available():
    """Report whether the real world tables and models exist.

    Resolves the data directory from ``REPO_ROOT`` so the check and
    the smoke test agree from any working directory.

    Returns:
        ``True`` iff the six materialised world parquet tables and the
        four fitted ``*_model.json`` artifacts exist under
        ``<repo>/data/world``.

    Raises:
        Nothing.
    """
    tables = (
        "matches",
        "maps",
        "labels",
        "splits",
        "player_map_stats",
        "team_identities",
    )
    models = (
        "ordinal_logit_model",
        "temperature_scaling_model",
        "conditional_logit_ban_model",
        "conditional_logit_pick_model",
    )
    return all(
        (_REAL_DATA_DIR / "world" / f"{name}.parquet").exists()
        for name in tables
    ) and all(
        (_REAL_DATA_DIR / "world" / f"{name}.json").exists()
        for name in models
    )


def test_pending_row_names_avoid_name_collision_on_object_dtype():
    # D1 regression: pandas 2 keeps None in object name columns, so the
    # pending row must carry distinct non-null pending:<id> names or
    # _build_match_name_lookup raises. Both dtypes must behave alike and
    # the original frame must not be mutated.
    for frame in (
        _kickoff_matches_df().astype(object),
        _kickoff_matches_df(),
    ):
        before = frame.copy(deep=True)
        out = predict._matches_with_pending_fixture(
            frame, "2593", "397", "Bo3", AS_OF, EVENT
        )
        assert out is not frame
        pending = out[out["match_id"].str.startswith("pending:")]
        assert len(pending) == 1
        row = pending.iloc[0]
        assert row["team1_name"] == "pending:2593"
        assert row["team2_name"] == "pending:397"
        lookup = _shared._build_match_name_lookup(out)
        assert lookup[row["match_id"]] == (
            "pending:2593",
            "pending:397",
        )
        pd.testing.assert_frame_equal(frame, before)


def test_cold_start_exports_recorded_kickoff_fixtures(
    tmp_path, monkeypatch, caplog
):
    # D2 end to end: all four recorded fixtures export, unknown ids use
    # their scraped names and known ids use matches-table names.
    stub = _StubPredictor(
        results=[
            _team_result("23069", "K1"),
            _team_result("7967", "4572"),
            _team_result("14461", "K2"),
            _team_result("2593", "397"),
        ]
    )
    _install_stubs(monkeypatch, stub)
    caplog.set_level(logging.INFO)
    code = ep.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--tracked-events",
            str(tmp_path / "no_such_tracked_events.json"),
            "--fixtures", str(RECORDED_FIXTURES),
            "--as-of-date", AS_OF,
            "--branding-overrides",
            str(tmp_path / "no_such_overrides.json"),
            "--logo-root",
            str(tmp_path / "no_such_logo_root"),
        ]
    )
    assert code == 0
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert contract.validate_artifact(artifact) is None
    assert [f["match_id"] for f in artifact["fixtures"]] == [
        "801905",
        "801906",
        "801907",
        "801908",
    ]
    by_id = {f["match_id"]: f for f in artifact["fixtures"]}
    assert by_id["801905"]["team_a"] == {
        "id": "23069",
        "name": "New Team 23069",
        "tag": None,
        "logo": None,
        "color": {"light": "#7a7a7a", "dark": "#7a7a7a"},
    }
    assert by_id["801905"]["team_b"] == {
        "id": "K1",
        "name": "Known K1",
        "tag": None,
        "logo": None,
        "color": {"light": "#2e2e2e", "dark": "#d4d4d4"},
    }
    assert by_id["801906"]["team_a"] == {
        "id": "7967",
        "name": "New Team 7967",
        "tag": None,
        "logo": None,
        "color": {"light": "#7a7a7a", "dark": "#7a7a7a"},
    }
    assert by_id["801906"]["team_b"] == {
        "id": "4572",
        "name": "New Team 4572",
        "tag": None,
        "logo": None,
        "color": {"light": "#2e2e2e", "dark": "#d4d4d4"},
    }
    assert by_id["801907"]["team_a"] == {
        "id": "14461",
        "name": "New Team 14461",
        "tag": None,
        "logo": None,
        "color": {"light": "#7a7a7a", "dark": "#7a7a7a"},
    }
    assert by_id["801907"]["team_b"] == {
        "id": "K2",
        "name": "Known K2",
        "tag": None,
        "logo": None,
        "color": {"light": "#2e2e2e", "dark": "#d4d4d4"},
    }
    assert by_id["801908"]["team_a"] == {
        "id": "2593",
        "name": "Known 2593",
        "tag": None,
        "logo": None,
        "color": {"light": "#7a7a7a", "dark": "#7a7a7a"},
    }
    assert by_id["801908"]["team_b"] == {
        "id": "397",
        "name": "Known 397",
        "tag": None,
        "logo": None,
        "color": {"light": "#2e2e2e", "dark": "#d4d4d4"},
    }
    assert len(stub.calls) == 4
    assert any(
        "forecasting cold-start" in record.getMessage()
        for record in caplog.records
    )
    summaries = _summary_messages(caplog)
    assert len(summaries) == 1
    assert "failed=0" in summaries[0]
    assert summaries[0].endswith(
        "cold_start=3 excluded_unknown_team=0 branded_teams=0 "
        "neutral_teams=8 colour_clashes=4 events=1 "
        "events_current=1 events_upcoming=0 events_completed=0 "
        "events_unresolved=1 home_mode=window home_fixtures=4 "
        "backing_solid=0 backing_limited=0 backing_no_history=0 "
        "backing_null=4 veto_low=0 veto_moderate=0 veto_high=4 "
        "pre_debut_continue=0 pre_debut_new=0 cold_start_priors=0"
    )


def test_exclude_policy_drops_unknown_team_fixtures(
    tmp_path, monkeypatch, caplog
):
    # D3: --unknown-team-policy exclude drops the three unknown-team
    # fixtures as non-failures, leaving only 801908.
    stub = _StubPredictor(results=[_team_result("2593", "397")])
    _install_stubs(monkeypatch, stub)
    caplog.set_level(logging.INFO)
    code = ep.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--tracked-events",
            str(tmp_path / "no_such_tracked_events.json"),
            "--fixtures", str(RECORDED_FIXTURES),
            "--as-of-date", AS_OF,
            "--unknown-team-policy", "exclude",
            "--branding-overrides",
            str(tmp_path / "no_such_overrides.json"),
            "--logo-root",
            str(tmp_path / "no_such_logo_root"),
        ]
    )
    assert code == 0
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert [f["match_id"] for f in artifact["fixtures"]] == ["801908"]
    assert artifact["fixtures"][0]["team_a"] == {
        "id": "2593",
        "name": "Known 2593",
        "tag": None,
        "logo": None,
        "color": {"light": "#7a7a7a", "dark": "#7a7a7a"},
    }
    assert artifact["fixtures"][0]["team_b"] == {
        "id": "397",
        "name": "Known 397",
        "tag": None,
        "logo": None,
        "color": {"light": "#2e2e2e", "dark": "#d4d4d4"},
    }
    assert len(stub.calls) == 1
    assert any(
        "excluded: unknown_team" in record.getMessage()
        for record in caplog.records
    )
    summaries = _summary_messages(caplog)
    assert len(summaries) == 1
    assert "failed=0" in summaries[0]
    assert summaries[0].endswith(
        "cold_start=0 excluded_unknown_team=3 branded_teams=0 "
        "neutral_teams=2 colour_clashes=1 events=1 "
        "events_current=1 events_upcoming=0 events_completed=0 "
        "events_unresolved=1 home_mode=window home_fixtures=1 "
        "backing_solid=0 backing_limited=0 backing_no_history=0 "
        "backing_null=1 veto_low=0 veto_moderate=0 veto_high=1 "
        "pre_debut_continue=0 pre_debut_new=0 cold_start_priors=0"
    )


def test_exclude_all_unknown_writes_empty_artifact_and_delta_quiet(
    tmp_path, monkeypatch, capsys
):
    # D3/F4: when every fixture is excluded, the export writes a valid
    # fixtures: [] artifact and exits 0; the delta gate then reports
    # QUIET given a previous artifact and no ongoing tracked event.
    data = _load_recorded()
    fixtures_path = tmp_path / "unknown_only.json"
    _write_json(
        fixtures_path, {"fixtures": data["fixtures"][:3]}
    )
    stub = _StubPredictor(results=[])
    _install_stubs(monkeypatch, stub)
    code = ep.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--tracked-events",
            str(tmp_path / "no_such_tracked_events.json"),
            "--fixtures", str(fixtures_path),
            "--as-of-date", AS_OF,
            "--unknown-team-policy", "exclude",
            "--branding-overrides",
            str(tmp_path / "no_such_overrides.json"),
            "--logo-root",
            str(tmp_path / "no_such_logo_root"),
        ]
    )
    assert code == 0
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert artifact["fixtures"] == []
    assert contract.validate_artifact(artifact) is None
    assert stub.calls == []

    registry_path = _write_registry(
        tmp_path, ["completed", "upcoming"]
    )
    delta_code = check_artifact_delta.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--previous", str(PREVIOUS_ARTIFACT),
            "--config", str(REPO_ROOT / "automation.json"),
            "--today", "2026-12-21",
            "--tracked-events", str(registry_path),
            "--registry-version", "v1",
            "--event-policy", str(REPO_ROOT / "event_discovery.json"),
        ]
    )
    captured = capsys.readouterr()
    assert delta_code == 0
    assert "artifact-delta: QUIET" in captured.out


def test_unknown_without_scraped_name_still_fails(
    tmp_path, monkeypatch, caplog
):
    # D2: an unknown id with no scraped name stays an
    # UnknownTeamError failure under cold_start; the other three export.
    data = _load_recorded()
    del data["fixtures"][0]["team_a_name"]
    fixtures_path = tmp_path / "fixtures.json"
    _write_json(fixtures_path, data)
    stub = _StubPredictor(
        results=[
            _team_result("7967", "4572"),
            _team_result("14461", "K2"),
            _team_result("2593", "397"),
        ]
    )
    _install_stubs(monkeypatch, stub)
    caplog.set_level(logging.INFO)
    code = ep.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--tracked-events",
            str(tmp_path / "no_such_tracked_events.json"),
            "--fixtures", str(fixtures_path),
            "--as-of-date", AS_OF,
            "--branding-overrides",
            str(tmp_path / "no_such_overrides.json"),
            "--logo-root",
            str(tmp_path / "no_such_logo_root"),
        ]
    )
    assert code == 0
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert [f["match_id"] for f in artifact["fixtures"]] == [
        "801906",
        "801907",
        "801908",
    ]
    assert any(
        record.levelno == logging.ERROR
        and "801905" in record.getMessage()
        and "23069" in record.getMessage()
        for record in caplog.records
    )
    summaries = _summary_messages(caplog)
    assert len(summaries) == 1
    assert "failed=1" in summaries[0]
    assert summaries[0].endswith(
        "cold_start=2 excluded_unknown_team=0 branded_teams=0 "
        "neutral_teams=6 colour_clashes=3 events=1 "
        "events_current=1 events_upcoming=0 events_completed=0 "
        "events_unresolved=1 home_mode=window home_fixtures=3 "
        "backing_solid=0 backing_limited=0 backing_no_history=0 "
        "backing_null=3 veto_low=0 veto_moderate=0 veto_high=3 "
        "pre_debut_continue=0 pre_debut_new=0 cold_start_priors=0"
    )


def test_all_unknown_guard_aborts_both_policies(
    tmp_path, monkeypatch
):
    # D4: four distinct unknown ids and no known id aborts before the
    # predictor is built under both policies, writing nothing.
    records = [
        _record("9001", "U1", "U2", "New U1", "New U2"),
        _record("9002", "U3", "U4", "New U3", "New U4"),
    ]
    for policy in ("cold_start", "exclude"):
        case_dir = tmp_path / policy
        case_dir.mkdir()
        fixtures_path = case_dir / "fixtures.json"
        _write_json(fixtures_path, {"fixtures": records})
        stub = _StubPredictor(results=[_make_result()])
        _install_stubs(monkeypatch, stub)
        with pytest.raises(
            ep.ExportAbortedError,
            match="likely a scraper team-id parse bug",
        ):
            ep.main(
                [
                    "--output-dir", str(case_dir),
                    "--version", "v1",
                    "--tracked-events",
                    str(tmp_path / "no_such_tracked_events.json"),
                    "--fixtures", str(fixtures_path),
                    "--as-of-date", AS_OF,
                    "--unknown-team-policy", policy,
                    "--branding-overrides",
                    str(tmp_path / "no_such_overrides.json"),
                    "--logo-root",
                    str(tmp_path / "no_such_logo_root"),
                ]
            )
        assert not (case_dir / "v1" / "predictions.json").exists()
        assert stub.construction_kwargs == []


def test_all_unknown_guard_needs_four_distinct_ids(
    tmp_path, monkeypatch, caplog
):
    # D4 boundary: one fixture with two unknown ids does not trip the
    # guard and exports cold-start.
    fixtures_path = tmp_path / "fixtures.json"
    _write_json(
        fixtures_path,
        {
            "fixtures": [
                _record("9001", "V1", "V2", "New V1", "New V2")
            ]
        },
    )
    stub = _StubPredictor(results=[_team_result("V1", "V2")])
    _install_stubs(monkeypatch, stub)
    caplog.set_level(logging.INFO)
    code = ep.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--tracked-events",
            str(tmp_path / "no_such_tracked_events.json"),
            "--fixtures", str(fixtures_path),
            "--as-of-date", AS_OF,
            "--branding-overrides",
            str(tmp_path / "no_such_overrides.json"),
            "--logo-root",
            str(tmp_path / "no_such_logo_root"),
        ]
    )
    assert code == 0
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert [f["match_id"] for f in artifact["fixtures"]] == ["9001"]
    fixture = artifact["fixtures"][0]
    assert fixture["team_a"] == {
        "id": "V1",
        "name": "New V1",
        "tag": None,
        "logo": None,
        "color": {"light": "#7a7a7a", "dark": "#7a7a7a"},
    }
    assert fixture["team_b"] == {
        "id": "V2",
        "name": "New V2",
        "tag": None,
        "logo": None,
        "color": {"light": "#2e2e2e", "dark": "#d4d4d4"},
    }
    summaries = _summary_messages(caplog)
    assert summaries[0].endswith(
        "cold_start=1 excluded_unknown_team=0 branded_teams=0 "
        "neutral_teams=2 colour_clashes=1 events=1 "
        "events_current=1 events_upcoming=0 events_completed=0 "
        "events_unresolved=1 home_mode=window home_fixtures=1 "
        "backing_solid=0 backing_limited=0 backing_no_history=0 "
        "backing_null=1 veto_low=0 veto_moderate=0 veto_high=1 "
        "pre_debut_continue=0 pre_debut_new=0 cold_start_priors=0"
    )


def test_parse_fixture_record_soft_scraped_names():
    # F3/plan#2: non-string, blank or missing scraped names become
    # None and never make the record invalid; strings are stripped.
    base = {
        "match_id": "1",
        "event": EVENT,
        "scheduled_at": "2026-12-20T14:00:00",
        "best_of": "Bo3",
        "team_a_id": "A",
        "team_b_id": "B",
        "team_a_name": 123,
        "team_b_name": "   ",
    }
    spec = ep.parse_fixture_record(base)
    assert spec.team_a_name is None
    assert spec.team_b_name is None

    good = dict(base)
    good["team_a_name"] = "  New Team  "
    good["team_b_name"] = ["not", "a", "string"]
    spec = ep.parse_fixture_record(good)
    assert spec.team_a_name == "New Team"
    assert spec.team_b_name is None


@pytest.mark.slow
@pytest.mark.skipif(
    not _real_world_available(),
    reason="data/world tables and the four fitted *_model.json "
    "artifacts not present",
)
def test_real_world_cold_start_predicts_unseen_team():
    # D2 real-data smoke: the world predictor cold-starts an unseen
    # team id natively and returns a full four-outcome Bo3 series.
    predictor = predict.Predictor(_REAL_DATA_DIR, "world")
    result = predictor.predict(
        "23069",
        "2593",
        "Bo3",
        None,
        "2026-12-20",
        event_name="VCT 2027: EMEA Kickoff",
    )
    assert isinstance(result, predict.PredictionResult)
    assert len(result.series.probabilities) == 4


@pytest.mark.slow
@pytest.mark.skipif(
    not _real_world_available(),
    reason="data/world tables and the four fitted *_model.json "
    "artifacts not present",
)
def test_real_world_kickoff_vetoes_on_pearl_pool():
    # Task 134 D2 real-data check: a Kickoff fixture scheduled
    # 2027-01-14 exported with as_of 2026-12-21 (still in the 2026-abyss
    # era) vetoes over the 2027-kickoff-pearl pool.
    predictor = predict.Predictor(_REAL_DATA_DIR, "world")
    data = _load_recorded()
    record = dict(data["fixtures"][0])
    record["scheduled_at"] = "2027-01-14T11:00:00"
    spec = ep.parse_fixture_record(record)
    fixtures, failures, _present = ep.export_fixtures(
        predictor,
        [spec],
        {},
        as_of_iso="2026-12-21T12:00:00",
        top_n=10,
    )
    assert failures == 0
    assert len(fixtures) == 1
    fixture = fixtures[0]
    pool = list(
        load_config().era_as_of(datetime(2027, 1, 14)).map_pool
    )
    greedy = fixture["overall"]["greedy_veto"]
    greedy_maps = {action["map_name"] for action in greedy}
    assert greedy_maps == set(pool)
    assert "Pearl" in greedy_maps
    for ranked in fixture["top_vetos"]:
        ranked_maps = {
            action["map_name"] for action in ranked["actions"]
        }
        assert ranked_maps <= set(pool)
    veto_json = json.dumps(
        {
            "overall": fixture["overall"],
            "top_vetos": fixture["top_vetos"],
            "map_leverage": fixture["map_leverage"],
        }
    )
    assert "Sunset" not in veto_json
