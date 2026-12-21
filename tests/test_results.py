"""Tests for the P33 pure result-block builder (presentation.results).

Fast synthetic tests with in-memory DataFrames; no real data files,
no network.
"""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from drivers import labels
from presentation import (
    contract,
    forecast_log,
    reshape,
    results,
    results_archive,
)
from utils import asof, series_paths
from utils.config import ConfigError

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _match_row(
    match_id="m1",
    *,
    event_name="Example Event",
    date="2026-04-02T11:00:00",
    scheduled_at_iso="2026-04-02T11:00:00",
    team1_id="A",
    team2_id="B",
    team1_score=2,
    team2_score=1,
    best_of="Bo3",
    status="completed",
):
    """Build a synthetic matches row dict.

    Args:
        match_id: The match id.
        event_name: The event name.
        date: The raw date column value.
        scheduled_at_iso: The precomputed ISO timestamp passed to the
            builder.
        team1_id: The first team id.
        team2_id: The second team id.
        team1_score: Maps won by team1.
        team2_score: Maps won by team2.
        best_of: The series format string.
        status: The match status.

    Returns:
        A dict carrying the match columns used by the builder.

    Raises:
        Nothing.
    """
    return {
        "match_id": match_id,
        "event_name": event_name,
        "date": date,
        "scheduled_at_iso": scheduled_at_iso,
        "team1_id": team1_id,
        "team2_id": team2_id,
        "team1_score": team1_score,
        "team2_score": team2_score,
        "best_of": best_of,
        "status": status,
    }


def _maps_df(rows):
    """Build a maps-table DataFrame from row tuples.

    Args:
        rows: An iterable of ``(map_index, map_name, team1_score,
            team2_score)`` tuples.

    Returns:
        A DataFrame with the maps-table result columns.

    Raises:
        Nothing.
    """
    return pd.DataFrame(
        list(rows),
        columns=["map_index", "map_name", "team1_score", "team2_score"],
    )


def _veto_df(rows):
    """Build a veto-table DataFrame from row tuples.

    Args:
        rows: An iterable of ``(step_index, team, action, map_name)``
            tuples.

    Returns:
        A DataFrame with the veto-table result columns.

    Raises:
        Nothing.
    """
    return pd.DataFrame(
        list(rows),
        columns=["step_index", "team", "action", "map_name"],
    )


def _team_names():
    """Return the synthetic team-id -> display-name map.

    Returns:
        A dict mapping ``"A"`` and ``"B"`` to their display names.

    Raises:
        Nothing.
    """
    return {"A": "Team A", "B": "Team B", "C": "Team C"}


def _predicted_action(step_index, team, action, map_name):
    """Build one predicted wire ``VetoAction`` dict.

    Args:
        step_index: The 0-based step.
        team: The acting team id, or ``None`` for a decider.
        action: The action string.
        map_name: The map name.

    Returns:
        A ``VetoAction``-shaped dict.

    Raises:
        Nothing.
    """
    return {
        "step_index": step_index,
        "team": team,
        "team_name": None if team is None else f"Team {team}",
        "action": action,
        "map_name": map_name,
    }


def _actual_action(step_index, team, action, map_name, tag=None):
    """Build one actual ``ResultVetoAction``-shaped dict.

    Args:
        step_index: The 0-based step.
        team: The resolved team id or ``None``.
        action: The action string.
        map_name: The map name.
        tag: The raw tag or ``None``.

    Returns:
        A ``ResultVetoAction``-shaped dict.

    Raises:
        Nothing.
    """
    return {
        "step_index": step_index,
        "action": action,
        "map_name": map_name,
        "team": team,
        "team_name": None if team is None else f"Team {team}",
        "team_tag": tag,
    }


def _per_map_entry(
    map_name,
    probabilities=(0.5, 0.1, 0.1, 0.3),
    p_a_wins_map=0.6,
):
    """Build a full wire ``PerMap`` dict.

    Args:
        map_name: The map name.
        probabilities: The four outcome probabilities.
        p_a_wins_map: The derived A-win probability.

    Returns:
        A ``PerMap`` dict.

    Raises:
        Nothing.
    """
    return {
        "map_name": map_name,
        "probabilities": list(probabilities),
        "interval_low": None,
        "interval_high": None,
        "n_games_backing": 0,
        "p_a_wins_map": p_a_wins_map,
        "p_overtime": 0.2,
    }


def _ranked_entry(
    rank,
    actions,
    per_map=(),
    series_probabilities=(0.4, 0.3, 0.2, 0.1),
    p_a_wins_series=0.6,
):
    """Build a full wire ``RankedVeto`` dict.

    Args:
        rank: 1-based rank.
        actions: The predicted action dicts.
        per_map: The entry's per-map predictions.
        series_probabilities: The scoreline probabilities.
        p_a_wins_series: The series win probability.

    Returns:
        A ``RankedVeto`` dict.

    Raises:
        Nothing.
    """
    return {
        "rank": rank,
        "veto_probability": 0.5,
        "actions": list(actions),
        "per_map": list(per_map),
        "series_probabilities": list(series_probabilities),
        "p_a_wins_series": p_a_wins_series,
        "favorite_flips": False,
    }


def _wire_fixture(
    match_id="m1",
    *,
    team_a_id="A",
    team_b_id="B",
    best_of="Bo3",
    scheduled_at="2026-04-02T11:00:00",
    p_a_wins_series=0.7,
    per_map=(),
    top_vetos=(),
    greedy_veto=(),
    outcome_order=None,
    series_probabilities=None,
):
    """Build a full schema-valid wire ``Fixture`` dict.

    Args:
        match_id: The fixture match id.
        team_a_id: Team A's id.
        team_b_id: Team B's id.
        best_of: The series format string.
        scheduled_at: The scheduled-at ISO string.
        p_a_wins_series: The overall A-win probability.
        per_map: The overall per-map entries.
        top_vetos: The ranked veto list.
        greedy_veto: The greedy veto action list.
        outcome_order: An explicit outcome order overriding the
            canonical one (used for mismatch tests).
        series_probabilities: An explicit scoreline probability list
            overriding the default length-correct one.

    Returns:
        A ``Fixture`` dict valid against the wire schema.

    Raises:
        Nothing.
    """
    best_of_int = {"Bo1": 1, "Bo3": 3, "Bo5": 5}[best_of]
    length = best_of_int + 1
    if outcome_order is None:
        outcome_order = [
            [a, b]
            for a, b in series_paths.series_outcome_order(best_of_int)
        ]
    if series_probabilities is None:
        series_probabilities = [1.0 / length] * length
    return {
        "match_id": match_id,
        "event": "Example Event",
        "scheduled_at": scheduled_at,
        "best_of": best_of,
        "best_of_int": best_of_int,
        "bo5_unvalidated": best_of_int == 5,
        "team_a": {"id": team_a_id, "name": f"Team {team_a_id}"},
        "team_b": {"id": team_b_id, "name": f"Team {team_b_id}"},
        "outcome_order": outcome_order,
        "scoreline_labels": [
            f"{a}-{b}" for a, b in outcome_order
        ],
        "status": "upcoming",
        "overall": {
            "series_probabilities": list(series_probabilities),
            "p_a_wins_series": p_a_wins_series,
            "veto_sensitivity": {
                "unweighted_band_low": [0.1] * length,
                "unweighted_band_high": [0.3] * length,
                "band_widths": [0.2] * length,
                "mean_band_width": 0.2,
                "weighted_mean": [0.2] * length,
                "weighted_variance": [0.01] * length,
            },
            "per_map": list(per_map),
            "greedy_veto": list(greedy_veto),
            "greedy_rank": None,
        },
        "top_vetos": list(top_vetos),
        "coverage_mass": 0.0,
        "map_leverage": [],
        "narrative": "",
    }


def _log_entry(
    fixture,
    *,
    logged_at="2026-04-02T09:00:00",
    model_version="entry-model",
    dataset_version="v1",
):
    """Build a realistic forecast-log entry for a frozen fixture.

    Args:
        fixture: The frozen wire ``Fixture`` dict.
        logged_at: The artifact generated_at / logged_at string.
        model_version: The entry's model version.
        dataset_version: The entry's dataset version.

    Returns:
        A forecast-log entry dict built with
        :func:`presentation.forecast_log.build_entry`.

    Raises:
        Nothing.
    """
    artifact = {
        "generated_at": logged_at,
        "model_version": model_version,
        "dataset_version": dataset_version,
    }
    return forecast_log.build_entry(artifact, fixture)


def _compare_forecast(
    *,
    p_a_wins_series=0.7,
    series_probabilities=(0.4, 0.3, 0.2, 0.1),
    per_map=(),
    greedy_veto=(),
    top_vetos=(),
):
    """Build the minimal forecast subset ``compare`` consumes.

    Args:
        p_a_wins_series: The overall A-win probability.
        series_probabilities: The scoreline probabilities.
        per_map: The overall per-map entries.
        greedy_veto: The greedy veto action list.
        top_vetos: The ranked veto entries.

    Returns:
        A dict with ``overall`` and ``top_vetos`` keys.

    Raises:
        Nothing.
    """
    return {
        "overall": {
            "series_probabilities": list(series_probabilities),
            "p_a_wins_series": p_a_wins_series,
            "per_map": list(per_map),
            "greedy_veto": list(greedy_veto),
        },
        "top_vetos": list(top_vetos),
    }


def _actual_result(
    *,
    maps=(),
    veto=None,
    series_score=(2, 1),
    winner="a",
):
    """Build the minimal result subset ``compare`` consumes.

    Args:
        maps: The result map dicts.
        veto: The actual veto list or ``None``.
        series_score: The two-element series score.
        winner: The actual winner string or ``None``.

    Returns:
        A dict with the result fields ``compare`` reads.

    Raises:
        Nothing.
    """
    return {
        "series_score": list(series_score),
        "winner": winner,
        "veto": veto,
        "maps": list(maps),
    }


def _actual_map(
    map_index=0,
    map_name="Ascent",
    winner="a",
    outcome_index=0,
):
    """Build the minimal result-map subset ``compare`` consumes.

    Args:
        map_index: The map index.
        map_name: The map name.
        winner: ``"a"`` or ``"b"``.
        outcome_index: The 0-based outcome label index.

    Returns:
        A dict with the map fields ``compare`` reads.

    Raises:
        Nothing.
    """
    return {
        "map_index": map_index,
        "map_name": map_name,
        "winner": winner,
        "outcome_index": outcome_index,
    }


def _scope_file(tmp_path, payload):
    """Write a config JSON file and return its path.

    Args:
        tmp_path: The pytest tmp directory.
        payload: The object to write as JSON.

    Returns:
        The written config path.

    Raises:
        OSError: If the file cannot be written.
    """
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Constants and config scope
# --------------------------------------------------------------------------


def test_outcome_labels_match_drivers_labels():
    # Drift guard: results.OUTCOME_LABELS equals the driver's constant.
    assert results.OUTCOME_LABELS == labels.OUTCOME_LABELS


def test_load_results_scope_valid(tmp_path):
    # A valid section returns its event_names as a tuple; an empty
    # list is allowed.
    path = _scope_file(
        tmp_path,
        {"results_scope": {"event_names": ["Alpha", "Beta"]}},
    )
    assert results.load_results_scope(path) == ("Alpha", "Beta")
    empty = _scope_file(
        tmp_path, {"results_scope": {"event_names": []}}
    )
    assert results.load_results_scope(empty) == ()


def test_load_results_scope_missing_section_raises(tmp_path):
    # A config with no results_scope object raises ConfigError naming
    # the key.
    path = _scope_file(tmp_path, {"region": "emea"})
    with pytest.raises(ConfigError, match="results_scope"):
        results.load_results_scope(path)


def test_load_results_scope_extra_key_raises(tmp_path):
    # Extra keys in the section are rejected.
    path = _scope_file(
        tmp_path,
        {
            "results_scope": {
                "event_names": [],
                "extra": True,
            }
        },
    )
    with pytest.raises(ConfigError, match="results_scope"):
        results.load_results_scope(path)


def test_load_results_scope_bad_value_raises(tmp_path):
    # A non-list, non-string or empty-string event_names entry raises.
    for bad in ("not-a-list", [1], [""], ["  "]):
        path = _scope_file(
            tmp_path, {"results_scope": {"event_names": bad}}
        )
        with pytest.raises(ConfigError, match="results_scope"):
            results.load_results_scope(path)


# --------------------------------------------------------------------------
# Scope selection
# --------------------------------------------------------------------------


def test_select_includes_logged_and_scoped_event():
    # A completed match is selected when logged OR its event is scoped.
    matches_df = pd.DataFrame(
        [
            _match_row("m1", event_name="Other"),
            _match_row("m2", event_name="Scoped Event"),
            _match_row("m3", event_name="Other"),
        ]
    )
    entries = [{"match_id": "m1"}]
    assert results.select_result_match_ids(
        matches_df, entries, ("Scoped Event",)
    ) == ["m1", "m2"]


def test_select_excludes_non_completed_status():
    # A non-completed row is excluded even if logged or scoped.
    matches_df = pd.DataFrame(
        [
            _match_row("m1", status="upcoming"),
            _match_row("m2", status="completed"),
        ]
    )
    entries = [{"match_id": "m1"}]
    assert results.select_result_match_ids(
        matches_df, entries, ("Example Event",)
    ) == ["m2"]


def test_select_excludes_unlogged_out_of_scope():
    # Nothing logged and event out of scope -> excluded.
    matches_df = pd.DataFrame([_match_row("m1", event_name="Other")])
    assert results.select_result_match_ids(
        matches_df, [], ("Scoped Event",)
    ) == []


# --------------------------------------------------------------------------
# Veto tag resolution
# --------------------------------------------------------------------------


def test_resolve_veto_tags_both_known():
    # Both tags mapping into the match's two teams resolve directly.
    veto_rows = _veto_df([(0, "TA", "ban", "Ascent")])
    assert results.resolve_veto_tags(
        veto_rows, "1", "2", {"TA": "1", "TB": "2"}
    ) == {"TA": "1"}


def test_resolve_veto_tags_one_known_deduces_other():
    # Exactly two tags, one resolved -> the other is deduced to the
    # remaining team id.
    veto_rows = _veto_df(
        [(0, "TA", "ban", "Ascent"), (1, "TB", "ban", "Haven")]
    )
    assert results.resolve_veto_tags(
        veto_rows, "1", "2", {"TA": "1"}
    ) == {"TA": "1", "TB": "2"}


def test_resolve_veto_tags_unknown_left_null():
    # Unknown tags stay unresolved (absent from the mapping).
    veto_rows = _veto_df(
        [
            (0, "X1", "ban", "Ascent"),
            (1, "X2", "ban", "Haven"),
            (2, "X3", "ban", "Lotus"),
        ]
    )
    assert results.resolve_veto_tags(
        veto_rows, "1", "2", {"X1": "999"}
    ) == {}


def test_resolve_veto_tags_ignores_mapping_to_foreign_team():
    # A tag mapped to a team id outside this match is ignored, and with
    # three tags no deduction runs.
    veto_rows = _veto_df(
        [
            (0, "TA", "ban", "Ascent"),
            (1, "TB", "ban", "Haven"),
            (2, "TC", "ban", "Lotus"),
        ]
    )
    assert results.resolve_veto_tags(
        veto_rows, "1", "2", {"TA": "999", "TB": "2"}
    ) == {"TB": "2"}


# --------------------------------------------------------------------------
# Result block
# --------------------------------------------------------------------------


def test_result_block_regulation_and_ot_labels():
    # Regulation and OT labels on both sides follow the min>=12 rule.
    maps_rows = _maps_df(
        [
            (0, "Ascent", 13, 5),
            (1, "Haven", 14, 12),
            (2, "Lotus", 12, 14),
            (3, "Split", 5, 13),
        ]
    )
    result = results.build_result_block(
        _match_row(team1_score=2, team2_score=2),
        maps_rows,
        _veto_df([]),
        "A",
        _team_names(),
        {},
    )
    labels_by_index = [
        (m["outcome_label"], m["outcome_index"], m["overtime"])
        for m in result["maps"]
    ]
    assert labels_by_index == [
        ("A-regulation", 0, False),
        ("A-OT", 1, True),
        ("B-OT", 2, True),
        ("B-regulation", 3, False),
    ]


def test_result_block_orientation_flip():
    # Orientating A to team2 swaps scores, winner and labels.
    maps_rows = _maps_df([(0, "Ascent", 13, 5)])
    result = results.build_result_block(
        _match_row(team1_score=2, team2_score=1),
        maps_rows,
        _veto_df([]),
        "B",
        _team_names(),
        {},
    )
    assert result["series_score"] == [1, 2]
    assert result["winner"] == "b"
    map_row = result["maps"][0]
    assert map_row["a_score"] == 5
    assert map_row["b_score"] == 13
    assert map_row["winner"] == "b"
    assert map_row["outcome_label"] == "B-regulation"
    assert map_row["outcome_index"] == 3


def test_result_block_forfeit_no_maps():
    # No map rows: maps [], maps_complete false, winner from series
    # score, veto null.
    result = results.build_result_block(
        _match_row(team1_score=2, team2_score=0),
        _maps_df([]),
        _veto_df([]),
        "A",
        _team_names(),
        {},
    )
    assert result["maps"] == []
    assert result["maps_complete"] is False
    assert result["winner"] == "a"
    assert result["veto"] is None


def test_result_block_skips_tied_map_row():
    # A tied (unplayed/placeholder) map row is skipped, not emitted.
    maps_rows = _maps_df(
        [(0, "Ascent", 13, 5), (1, "Haven", 10, 10)]
    )
    result = results.build_result_block(
        _match_row(team1_score=1, team2_score=0),
        maps_rows,
        _veto_df([]),
        "A",
        _team_names(),
        {},
    )
    assert [m["map_index"] for m in result["maps"]] == [0]
    assert result["maps_complete"] is True


def test_result_block_malformed_veto_is_null():
    # A step-index gap or an unknown action makes the whole veto null.
    gap_rows = _veto_df(
        [(0, "TA", "ban", "Ascent"), (2, "TB", "ban", "Haven")]
    )
    gap_result = results.build_result_block(
        _match_row(),
        _maps_df([]),
        gap_rows,
        "A",
        _team_names(),
        {"TA": "A", "TB": "B"},
    )
    assert gap_result["veto"] is None
    bad_action_rows = _veto_df(
        [(0, "TA", "ban", "Ascent"), (1, "TB", "skip", "Haven")]
    )
    bad_result = results.build_result_block(
        _match_row(),
        _maps_df([]),
        bad_action_rows,
        "A",
        _team_names(),
        {"TA": "A", "TB": "B"},
    )
    assert bad_result["veto"] is None


def test_result_block_decider_has_null_team_and_tag():
    # A decider step carries null team/team_name/team_tag even if the
    # row has a tag; a ban step resolves through the abbreviation map.
    veto_rows = _veto_df(
        [
            (0, "TA", "ban", "Ascent"),
            (1, "TB", "decider", "Haven"),
        ]
    )
    result = results.build_result_block(
        _match_row(),
        _maps_df([]),
        veto_rows,
        "A",
        _team_names(),
        {"TA": "A"},
    )
    assert result["veto"][0]["team"] == "A"
    assert result["veto"][0]["team_name"] == "Team A"
    assert result["veto"][0]["team_tag"] == "TA"
    decider = result["veto"][1]
    assert decider["action"] == "decider"
    assert decider["team"] is None
    assert decider["team_name"] is None
    assert decider["team_tag"] is None


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------


def test_compare_winner_and_series_score():
    # Winner, series-score and actual-score comparison scalars.
    forecast = _compare_forecast(
        p_a_wins_series=0.7,
        series_probabilities=(0.4, 0.3, 0.2, 0.1),
    )
    result = _actual_result(series_score=(2, 1), winner="a")
    comparison = results.compare(
        forecast, result, [[2, 0], [2, 1], [1, 2], [0, 2]]
    )
    assert comparison["predicted_winner"] == "a"
    assert comparison["p_actual_winner"] == 0.7
    assert comparison["correct_winner"] is True
    assert comparison["predicted_series_score"] == [2, 0]
    score_index = comparison["predicted_score_index"]
    assert score_index == 0
    assert [[2, 0], [2, 1], [1, 2], [0, 2]][score_index] == (
        comparison["predicted_series_score"]
    )
    assert comparison["actual_score_index"] == 1
    assert comparison["p_actual_series_score"] == 0.3
    assert comparison["series_score_correct"] is False


def test_compare_predicted_score_index_first_max_on_tie():
    # On a tie for the largest series probability, the first maximum
    # is chosen as predicted_score_index.
    order = [[2, 0], [2, 1], [1, 2], [0, 2]]
    forecast = _compare_forecast(
        series_probabilities=(0.1, 0.4, 0.4, 0.1),
    )
    result = _actual_result(series_score=(2, 1), winner="a")
    comparison = results.compare(forecast, result, order)
    assert comparison["predicted_score_index"] == 1
    assert comparison["predicted_series_score"] == [2, 1]
    assert order[comparison["predicted_score_index"]] == (
        comparison["predicted_series_score"]
    )


def test_compare_series_score_not_in_outcome_order_is_null():
    # A 1-0 forfeit is not in the Bo3 outcome order -> null scalars.
    forecast = _compare_forecast()
    result = _actual_result(series_score=(1, 0), winner="a")
    comparison = results.compare(
        forecast, result, [[2, 0], [2, 1], [1, 2], [0, 2]]
    )
    assert comparison["actual_score_index"] is None
    assert comparison["p_actual_series_score"] is None
    assert comparison["series_score_correct"] is None


def test_compare_predicted_winner_tie_is_null():
    # An exact 0.5 series probability has no predicted winner and a
    # null correct_winner, while p_actual_winner stays 0.5.
    forecast = _compare_forecast(p_a_wins_series=0.5)
    result = _actual_result(series_score=(2, 0), winner="a")
    comparison = results.compare(
        forecast, result, [[2, 0], [2, 1], [1, 2], [0, 2]]
    )
    assert comparison["predicted_winner"] is None
    assert comparison["correct_winner"] is None
    assert comparison["p_actual_winner"] == 0.5


def test_compare_veto_step_matches_and_rank():
    # The reference is top_vetos[0]; step matches compare action, map
    # and team; actual_veto_rank finds the matching top_vetos entry.
    top0 = _ranked_entry(
        1,
        [
            _predicted_action(0, "A", "ban", "Ascent"),
            _predicted_action(1, None, "decider", "Bind"),
        ],
    )
    top1 = _ranked_entry(
        2,
        [
            _predicted_action(0, "A", "ban", "Ascent"),
            _predicted_action(1, None, "decider", "Haven"),
        ],
    )
    forecast = _compare_forecast(top_vetos=[top0, top1])
    actual_veto = [
        _actual_action(0, "A", "ban", "ascent", "TA"),
        _actual_action(1, None, "decider", "Haven"),
    ]
    result = _actual_result(veto=actual_veto)
    comparison = results.compare(
        forecast, result, [[2, 0], [2, 1], [1, 2], [0, 2]]
    )
    assert comparison["veto_reference"] == "top_veto"
    assert comparison["veto_step_matches"] == [True, False]
    assert comparison["veto_steps_matched"] == 1
    assert comparison["actual_veto_rank"] == 2


def test_compare_veto_unresolved_team_matches_on_action_and_map():
    # An actual step with team None matches on action and normalized map
    # regardless of the predicted step's team.
    top0 = _ranked_entry(
        1,
        [_predicted_action(0, "A", "ban", "Ascent")],
    )
    forecast = _compare_forecast(top_vetos=[top0])
    actual_veto = [_actual_action(0, None, "ban", "  ascent ", "XX")]
    result = _actual_result(veto=actual_veto)
    comparison = results.compare(
        forecast, result, [[2, 0], [2, 1], [1, 2], [0, 2]]
    )
    assert comparison["veto_step_matches"] == [True]
    assert comparison["veto_steps_matched"] == 1
    assert comparison["actual_veto_rank"] == 1


def test_compare_veto_falls_back_to_greedy_when_no_top_vetos():
    # With no top_vetos, the greedy veto is the reference and the rank
    # is null.
    greedy = [_predicted_action(0, "A", "ban", "Ascent")]
    forecast = _compare_forecast(
        greedy_veto=greedy, top_vetos=[]
    )
    actual_veto = [_actual_action(0, "A", "ban", "Ascent", "TA")]
    result = _actual_result(veto=actual_veto)
    comparison = results.compare(
        forecast, result, [[2, 0], [2, 1], [1, 2], [0, 2]]
    )
    assert comparison["veto_reference"] == "greedy"
    assert comparison["veto_step_matches"] == [True]
    assert comparison["actual_veto_rank"] is None


def test_align_reference_veto_swaps_reversed_stages():
    # A predicted A B ... against actual B A ... swaps all three
    # stages; aligned steps are shallow copies and inputs are untouched.
    reference = [
        _predicted_action(i, "A" if i % 2 == 0 else "B", action, f"M{i}")
        for i, action in enumerate(
            ("ban", "ban", "pick", "pick", "ban", "ban", "decider")
        )
    ]
    reference[6]["team"] = None
    actual = [
        _actual_action(
            i,
            None if i == 6 else ("B" if i % 2 == 0 else "A"),
            action,
            f"M{i}",
        )
        for i, action in enumerate(
            ("ban", "ban", "pick", "pick", "ban", "ban", "decider")
        )
    ]
    reference_before = copy.deepcopy(reference)
    actual_before = copy.deepcopy(actual)
    aligned, swapped = results.align_reference_veto(reference, actual)
    assert swapped == [True, True, True, True, True, True, False]
    assert aligned[0] is not reference[1]
    assert aligned[0] == reference[1]
    assert aligned[1] == reference[0]
    assert aligned[6] == reference[6]
    assert reference == reference_before
    assert actual == actual_before


def test_align_reference_veto_never_swaps_same_team_stage():
    # A stage where one team acts twice is never swapped (GF pattern),
    # including an old A B prediction against an actual A A stage.
    actions = ("ban", "ban", "pick", "pick", "ban", "ban", "decider")
    gf_teams = ["A", "A", "A", "B", "A", "B"]
    actual = [
        _actual_action(
            i, None if i == 6 else gf_teams[i], actions[i], f"M{i}"
        )
        for i in range(7)
    ]
    gf_pred = [
        _predicted_action(
            i, None if i == 6 else gf_teams[i], actions[i], f"M{i}"
        )
        for i in range(7)
    ]
    _, swapped = results.align_reference_veto(gf_pred, actual)
    assert swapped == [False] * 7
    old_pred_teams = ["A", "B", "A", "B", "A", "B"]
    old_pred = [
        _predicted_action(
            i,
            None if i == 6 else old_pred_teams[i],
            actions[i],
            f"M{i}",
        )
        for i in range(7)
    ]
    _, swapped = results.align_reference_veto(old_pred, actual)
    assert swapped == [False] * 7
    pred_aa = [
        _predicted_action(0, "A", "ban", "Ascent"),
        _predicted_action(1, "A", "ban", "Haven"),
    ]
    actual_ba = [
        _actual_action(0, "B", "ban", "Ascent"),
        _actual_action(1, "A", "ban", "Haven"),
    ]
    _, swapped = results.align_reference_veto(pred_aa, actual_ba)
    assert swapped == [False, False]


def test_align_reference_veto_skips_unresolved_actual_team():
    # An actual stage with an unresolved team is never swapped.
    reference = [
        _predicted_action(0, "A", "ban", "Ascent"),
        _predicted_action(1, "B", "ban", "Haven"),
    ]
    actual = [
        _actual_action(0, "B", "ban", "Ascent"),
        _actual_action(1, None, "ban", "Haven"),
    ]
    _, swapped = results.align_reference_veto(reference, actual)
    assert swapped == [False, False]


def test_align_reference_veto_decider_pair_not_a_stage():
    # A two-step [ban, decider] sequence is not a stage.
    reference = [
        _predicted_action(0, "A", "ban", "Ascent"),
        _predicted_action(1, "B", "decider", "Bind"),
    ]
    actual = [
        _actual_action(0, "B", "ban", "Ascent"),
        _actual_action(1, "A", "decider", "Bind"),
    ]
    _, swapped = results.align_reference_veto(reference, actual)
    assert swapped == [False, False]


def test_compare_veto_counts_matches_on_aligned_rows():
    # After the stage swap both rows match on team + action + map.
    reference = [
        _predicted_action(0, "A", "ban", "Ascent"),
        _predicted_action(1, "B", "ban", "Haven"),
    ]
    top0 = _ranked_entry(1, reference)
    forecast = _compare_forecast(top_vetos=[top0])
    actual_veto = [
        _actual_action(0, "B", "ban", "Haven"),
        _actual_action(1, "A", "ban", "Ascent"),
    ]
    result = _actual_result(veto=actual_veto)
    comparison = results.compare(
        forecast, result, [[2, 0], [2, 1], [1, 2], [0, 2]]
    )
    assert comparison["veto_step_swapped"] == [True, True]
    assert comparison["veto_aligned_actions"][0] == reference[1]
    assert comparison["veto_aligned_actions"][1] == reference[0]
    assert comparison["veto_step_matches"] == [True, True]
    assert comparison["veto_steps_matched"] == 2


def test_compare_veto_rank_uses_aligned_entries():
    # top_vetos[1] equals the actual veto only up to within-stage order,
    # so after stage alignment the actual_veto_rank is 2.
    top0 = _ranked_entry(
        1,
        [
            _predicted_action(0, "A", "ban", "Bind"),
            _predicted_action(1, "B", "ban", "Split"),
        ],
    )
    top1 = _ranked_entry(
        2,
        [
            _predicted_action(0, "A", "ban", "Ascent"),
            _predicted_action(1, "B", "ban", "Haven"),
        ],
    )
    forecast = _compare_forecast(top_vetos=[top0, top1])
    actual_veto = [
        _actual_action(0, "B", "ban", "Haven"),
        _actual_action(1, "A", "ban", "Ascent"),
    ]
    result = _actual_result(veto=actual_veto)
    comparison = results.compare(
        forecast, result, [[2, 0], [2, 1], [1, 2], [0, 2]]
    )
    assert comparison["actual_veto_rank"] == 2


def test_compare_null_veto_has_null_alignment():
    # A null actual veto leaves both new alignment fields null.
    forecast = _compare_forecast()
    result = _actual_result(veto=None)
    comparison = results.compare(
        forecast, result, [[2, 0], [2, 1], [1, 2], [0, 2]]
    )
    assert comparison["veto_aligned_actions"] is None
    assert comparison["veto_step_swapped"] is None


def test_compare_map_lookup_greedy_then_top_veto_then_null():
    # Per-map probabilities look in overall.per_map first, then in each
    # top_vetos entry's per_map in rank order, else null fields; a
    # 0.5 p_a_wins_map yields a null map_winner_correct.
    greedy_per_map = [
        _per_map_entry(
            "Ascent", (0.5, 0.1, 0.1, 0.3), p_a_wins_map=0.6
        ),
        _per_map_entry(
            "Haven", (0.2, 0.2, 0.3, 0.3), p_a_wins_map=0.5
        ),
    ]
    top_entry = _ranked_entry(
        1,
        [_predicted_action(0, "A", "ban", "Bind")],
        per_map=[
            _per_map_entry(
                "Lotus", (0.2, 0.1, 0.1, 0.6), p_a_wins_map=0.3
            )
        ],
    )
    top_with_haven = _ranked_entry(
        2,
        [_predicted_action(0, "A", "ban", "Bind")],
        per_map=[
            _per_map_entry(
                "Haven", (0.2, 0.1, 0.1, 0.6), p_a_wins_map=0.3
            )
        ],
    )
    forecast = _compare_forecast(
        per_map=greedy_per_map,
        top_vetos=[top_entry, top_with_haven],
    )
    result = _actual_result(
        maps=[
            _actual_map(0, "Ascent", "a", 0),
            _actual_map(1, "Haven", "b", 2),
            _actual_map(2, "Lotus", "b", 3),
            _actual_map(3, "Split", "a", 0),
        ]
    )
    comparison = results.compare(
        forecast, result, [[2, 0], [2, 1], [1, 2], [0, 2]]
    )
    maps = comparison["maps"]
    ascent = greedy_per_map[0]
    haven = greedy_per_map[1]
    lotus = top_entry["per_map"][0]
    assert maps[0]["forecast_source"] == "greedy"
    assert maps[0]["p_actual_outcome"] == 0.5
    assert maps[0]["p_actual_map_winner"] == 0.6
    assert maps[0]["map_winner_correct"] is True
    assert maps[0]["probabilities"] == ascent["probabilities"]
    assert maps[0]["p_a_wins_map"] == ascent["p_a_wins_map"]
    assert maps[0]["n_games_backing"] == ascent["n_games_backing"]
    assert maps[1]["forecast_source"] == "greedy"
    assert maps[1]["p_actual_outcome"] == 0.3
    assert maps[1]["p_actual_map_winner"] == 0.5
    assert maps[1]["map_winner_correct"] is None
    assert maps[1]["probabilities"] == haven["probabilities"]
    assert maps[1]["p_a_wins_map"] == haven["p_a_wins_map"]
    assert maps[1]["n_games_backing"] == haven["n_games_backing"]
    assert maps[2]["forecast_source"] == "top_veto"
    assert maps[2]["p_actual_outcome"] == 0.6
    assert maps[2]["p_actual_map_winner"] == 0.7
    assert maps[2]["map_winner_correct"] is True
    assert maps[2]["probabilities"] == lotus["probabilities"]
    assert maps[2]["p_a_wins_map"] == lotus["p_a_wins_map"]
    assert maps[2]["n_games_backing"] == lotus["n_games_backing"]
    assert maps[3]["forecast_source"] is None
    assert maps[3]["p_actual_outcome"] is None
    assert maps[3]["p_actual_map_winner"] is None
    assert maps[3]["map_winner_correct"] is None
    assert maps[3]["probabilities"] is None
    assert maps[3]["p_a_wins_map"] is None
    assert maps[3]["n_games_backing"] is None
    assert comparison["n_maps_compared"] == 2
    assert comparison["n_map_winners_correct"] == 2


# --------------------------------------------------------------------------
# Completed-fixture assembly
# --------------------------------------------------------------------------


def test_completed_fixture_live_forecast():
    # Provenance fields come from the entry: forecast_kind live,
    # cutoff == logged_at, model_version from the entry (not any
    # artifact-level value), and scheduled_at is the actual match date.
    fixture = _wire_fixture(
        "m1", per_map=[_per_map_entry("Ascent")]
    )
    entry = _log_entry(
        fixture,
        logged_at="2026-04-02T09:00:00",
        model_version="entry-model",
    )
    record = results.build_completed_fixture(
        _match_row(
            "m1", scheduled_at_iso="2026-04-02T12:30:00"
        ),
        _maps_df([]),
        _veto_df([]),
        [entry],
        _team_names(),
        {},
    )
    assert record["status"] == "completed"
    assert record["scheduled_at"] == "2026-04-02T12:30:00"
    assert record["no_forecast_reason"] is None
    forecast = record["forecast"]
    assert forecast is not None
    assert forecast["forecast_kind"] == "live"
    assert forecast["cutoff"] == "2026-04-02T09:00:00"
    assert forecast["logged_at"] == "2026-04-02T09:00:00"
    assert forecast["model_version"] == "entry-model"
    assert forecast["dataset_version"] == "v1"
    assert "outcome_order" not in forecast
    assert record["comparison"] is not None


def test_completed_fixture_no_logged_forecast():
    # No log entry: forecast and comparison null, reason set.
    record = results.build_completed_fixture(
        _match_row("m1"),
        _maps_df([]),
        _veto_df([]),
        [],
        _team_names(),
        {},
    )
    assert record["forecast"] is None
    assert record["comparison"] is None
    assert record["no_forecast_reason"] == "no_logged_forecast"
    assert record["status"] == "completed"


def test_completed_fixture_post_start_only_is_no_pre_match_forecast():
    # Entries exist but are logged at/after the fixture's scheduled_at.
    fixture = _wire_fixture(
        "m1", scheduled_at="2026-04-02T09:00:00"
    )
    entry = _log_entry(fixture, logged_at="2026-04-02T10:00:00")
    record = results.build_completed_fixture(
        _match_row("m1"),
        _maps_df([]),
        _veto_df([]),
        [entry],
        _team_names(),
        {},
    )
    assert record["forecast"] is None
    assert record["comparison"] is None
    assert record["no_forecast_reason"] == "no_pre_match_forecast"
    assert record["no_forecast_reason"] in results.NO_FORECAST_REASONS


def test_completed_fixture_teams_mismatch_reason():
    # The forecast's team-id set differs from the match's two teams.
    fixture = _wire_fixture("m1", team_a_id="A", team_b_id="B")
    entry = _log_entry(fixture)
    record = results.build_completed_fixture(
        _match_row("m1", team1_id="A", team2_id="C"),
        _maps_df([]),
        _veto_df([]),
        [entry],
        _team_names(),
        {},
    )
    assert record["forecast"] is None
    assert record["comparison"] is None
    assert record["no_forecast_reason"] == "forecast_teams_mismatch"
    assert record["team_a"] == {
        "id": "A",
        "name": "Team A",
        "tag": None,
        "logo": None,
        "color": None,
    }
    assert record["team_b"] == {
        "id": "C",
        "name": "Team C",
        "tag": None,
        "logo": None,
        "color": None,
    }


def test_completed_fixture_best_of_mismatch_reason():
    # The forecast's best_of differs from the match's best_of.
    fixture = _wire_fixture("m1", best_of="Bo3")
    entry = _log_entry(fixture)
    record = results.build_completed_fixture(
        _match_row("m1", best_of="Bo5", team1_score=3, team2_score=1),
        _maps_df([]),
        _veto_df([]),
        [entry],
        _team_names(),
        {},
    )
    assert record["forecast"] is None
    assert record["comparison"] is None
    assert record["no_forecast_reason"] == "forecast_best_of_mismatch"
    assert record["best_of"] == "Bo5"
    assert record["best_of_int"] == 5
    assert len(record["outcome_order"]) == 6


def test_completed_fixture_force_no_forecast_reason():
    # force_no_forecast_reason skips the forecast entirely even when a
    # valid pre-match entry exists.
    fixture = _wire_fixture("m1")
    entry = _log_entry(fixture)
    record = results.build_completed_fixture(
        _match_row("m1"),
        _maps_df([]),
        _veto_df([]),
        [entry],
        _team_names(),
        {},
        force_no_forecast_reason="forecast_invalid",
    )
    assert record["forecast"] is None
    assert record["comparison"] is None
    assert record["no_forecast_reason"] == "forecast_invalid"


def test_completed_fixture_validates_against_schema():
    # Both a forecast-carrying and a no-forecast completed record pass
    # validate_completed_fixture against the wire schema.
    sequence = (
        "ban",
        "ban",
        "pick",
        "pick",
        "ban",
        "ban",
        "decider",
    )
    veto_maps = (
        "Ascent",
        "Haven",
        "Lotus",
        "Split",
        "Summit",
        "Abyss",
        "Sunset",
    )
    seven = [
        _predicted_action(
            index,
            None if action == "decider" else (
                "A" if index % 2 == 0 else "B"
            ),
            action,
            veto_maps[index],
        )
        for index, action in enumerate(sequence)
    ]
    fixture = _wire_fixture(
        "m1",
        per_map=[
            _per_map_entry(
                "Ascent", (0.5, 0.1, 0.1, 0.3), p_a_wins_map=0.6
            )
        ],
        top_vetos=[
            _ranked_entry(
                1,
                seven,
                per_map=[
                    _per_map_entry(
                        "Ascent",
                        (0.5, 0.1, 0.1, 0.3),
                        p_a_wins_map=0.6,
                    )
                ],
            )
        ],
        greedy_veto=seven,
    )
    entry = _log_entry(fixture)
    maps_rows = _maps_df([(0, "Ascent", 13, 5)])
    veto_rows = _veto_df([(0, "TA", "ban", "Ascent")])
    live = results.build_completed_fixture(
        _match_row("m1", team1_score=2, team2_score=0),
        maps_rows,
        veto_rows,
        [entry],
        _team_names(),
        {"TA": "A"},
    )
    assert contract.validate_completed_fixture(live) is None
    empty = results.build_completed_fixture(
        _match_row("m2", team1_score=2, team2_score=0),
        maps_rows,
        veto_rows,
        [],
        _team_names(),
        {"TA": "A"},
    )
    assert contract.validate_completed_fixture(empty) is None


def test_sort_results_newest_first_tiebreak_match_id():
    # Newest parsed scheduled_at first; equal timestamps break by
    # match_id descending.
    records = [
        {"match_id": "a", "scheduled_at": "2026-01-01T00:00:00"},
        {"match_id": "b", "scheduled_at": "2026-01-02T00:00:00"},
        {"match_id": "c", "scheduled_at": "2026-01-02T00:00:00"},
        {"match_id": "d", "scheduled_at": "2026-01-03T00:00:00"},
    ]
    ordered = results.sort_results(records)
    assert [r["match_id"] for r in ordered] == ["d", "c", "b", "a"]

def _committed_record(match_id):
    """Build one completed record for a committed real-data match.

    Reads only the committed ``data/v1/results_archive.json`` and
    ``data/v1/forecast_log.jsonl`` (skipping the test when either file
    is missing) and runs
    :func:`presentation.results.build_completed_fixture` with the
    archive's matches row, maps and veto slices, the forecast-log
    entries, the archive's team-name map and abbreviation map.
    ``scheduled_at_iso`` is derived from the archive ``date`` column
    the same way :mod:`drivers.export_predictions` derives it.

    Args:
        match_id: The match id string to build.

    Returns:
        The ``CompletedFixture`` dict for ``match_id``.

    Raises:
        pytest.skip.Exception: If either committed data file is
            missing.
        KeyError: If the archive has no matches row for ``match_id``.
        ValueError: If the date column cannot be parsed (propagated
            from :func:`utils.asof.parse_date_column`).
        presentation.results.ForecastInvalidError: If the match's
            forecast is unusable.
    """
    data_dir = Path(__file__).resolve().parents[1] / "data" / "v1"
    archive_path = data_dir / "results_archive.json"
    log_path = data_dir / "forecast_log.jsonl"
    if not archive_path.exists() or not log_path.exists():
        pytest.skip("committed results archive or forecast log missing")
    archive = results_archive.read_archive(archive_path)
    entries = forecast_log.read_log(log_path)
    matches_df = archive.matches_df
    match_key = str(match_id)
    mask = matches_df["match_id"].astype(str) == match_key
    if not mask.any():
        raise KeyError(match_id)
    row = matches_df[mask].iloc[0].to_dict()
    parsed = asof.parse_date_column(matches_df.loc[mask, "date"])
    row["scheduled_at_iso"] = parsed.iloc[0].isoformat(
        timespec="seconds"
    )
    maps_df = archive.maps_df
    maps_slice = (
        maps_df[maps_df["match_id"].astype(str) == match_key]
        if len(maps_df) > 0 and "match_id" in maps_df.columns
        else maps_df.iloc[0:0]
    )
    veto_df = archive.veto_df
    veto_slice = (
        veto_df[veto_df["match_id"].astype(str) == match_key]
        if len(veto_df) > 0 and "match_id" in veto_df.columns
        else veto_df.iloc[0:0]
    )
    return results.build_completed_fixture(
        row,
        maps_slice,
        veto_slice,
        entries,
        reshape.build_team_name_map(archive.matches_df),
        archive.abbreviation_to_id.get(match_key, {}),
    )


# 754741 (G2 v T1) has all three stages reversed and 3 aligned matches.
def test_real_754741_reversed_stages_are_swapped():
    record = _committed_record("754741")
    comparison = record["comparison"]
    assert comparison["veto_step_swapped"] == [
        True,
        True,
        True,
        True,
        True,
        True,
        False,
    ]
    aligned = comparison["veto_aligned_actions"]
    actual_veto = record["result"]["veto"]
    for i in range(6):
        assert aligned[i]["team"] == actual_veto[i]["team"]
    assert comparison["veto_step_matches"] == [
        True,
        False,
        True,
        True,
        False,
        False,
        False,
    ]
    assert comparison["veto_steps_matched"] == 3
    assert (
        aligned[0]["team"],
        aligned[0]["action"],
        aligned[0]["map_name"],
    ) == ("14", "ban", "Split")
    assert (
        aligned[1]["team"],
        aligned[1]["action"],
        aligned[1]["map_name"],
    ) == ("11058", "ban", "Haven")

# 754737 (Grand Final) has a same-team stage and is never swapped.
def test_real_754737_grand_final_stage_not_swapped():
    record = _committed_record("754737")
    comparison = record["comparison"]
    assert comparison["veto_step_swapped"] == [False] * 7
    forecast = record["forecast"]
    aligned = comparison["veto_aligned_actions"]
    assert aligned == forecast["top_vetos"][0]["actions"]
    assert [step["team"] for step in aligned[:6]] == [
        "6961",
        "6961",
        "6961",
        "2059",
        "6961",
        "2059",
    ]
    assert aligned[6]["team"] is None
    actual_veto = record["result"]["veto"]
    for i in range(6):
        assert aligned[i]["team"] == actual_veto[i]["team"]
