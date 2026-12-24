"""Synthetic fast tests for M43.5b era/stint map-scope shrinkage."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from features import map_win_rate
from features.map_win_rate import MapScopePolicy
from utils import config as config_mod
from utils.config import Config, ConfigError, Era


def _cfg() -> Config:
    """Build a four-era in-memory config with a stint break for map X.

    Args:
        Nothing.

    Returns:
        A :class:`utils.config.Config` with eras covering 2023-01-01 to
        2023-05-01; map X is in pools 0, 1 and 3 but not 2.

    Raises:
        Nothing.
    """
    eras = (
        Era(
            name="e0",
            start=date(2023, 1, 1),
            end=date(2023, 2, 1),
            map_pool=("X", "Y"),
        ),
        Era(
            name="e1",
            start=date(2023, 2, 1),
            end=date(2023, 3, 1),
            map_pool=("X", "Y"),
        ),
        Era(
            name="e2",
            start=date(2023, 3, 1),
            end=date(2023, 4, 1),
            map_pool=("Y",),
        ),
        Era(
            name="e3",
            start=date(2023, 4, 1),
            end=date(2023, 5, 1),
            map_pool=("X", "Y"),
        ),
    )
    return Config(
        region="emea",
        eras=eras,
        active_era=eras[-1],
        event_urls=(
            "https://www.vlr.gg/event/matches/1/synthetic/",
        ),
    )


def _tables(events):
    """Build matches and maps tables from compact synthetic event tuples.

    Args:
        events: Sequence of ``(match_id, date, team1, team2, map_name,
            team1_score, team2_score)`` tuples.

    Returns:
        A ``(matches_df, maps_df)`` pair with completed matches and
        finished maps (winner derived from the scores).

    Raises:
        Nothing.
    """
    match_rows = []
    map_rows = []
    for match_id, match_date, team1, team2, map_name, t1, t2 in events:
        winner = team1 if t1 > t2 else team2
        match_rows.append(
            {
                "match_id": match_id,
                "date": match_date,
                "team1_id": team1,
                "team2_id": team2,
                "status": "completed",
            }
        )
        map_rows.append(
            {
                "match_id": match_id,
                "map_index": 0,
                "map_name": map_name,
                "team1_score": t1,
                "team2_score": t2,
                "winner": winner,
            }
        )
    return (
        pd.DataFrame(match_rows),
        pd.DataFrame(map_rows),
    )


def _rows(items):
    """Build a feature-row table for the batched scoped estimator.

    Args:
        items: Sequence of ``(team1, team2, map_name, date)`` tuples.

    Returns:
        A DataFrame with ``team1_id``, ``team2_id``, ``map_name`` and
        ``date`` columns.

    Raises:
        Nothing.
    """
    return pd.DataFrame(
        [
            {
                "team1_id": t1,
                "team2_id": t2,
                "map_name": map_name,
                "date": match_date,
            }
            for t1, t2, map_name, match_date in items
        ]
    )


def _hand_tables():
    """Build the hand-computed single-row fixture.

    Args:
        Nothing.

    Returns:
        A ``(matches_df, maps_df)`` pair with team T events across the
        four eras and map Y events that make T's overall prior 0.5.

    Raises:
        Nothing.
    """
    return _tables(
        [
            ("h1", "2023-01-15T12:00:00", "T", "O", "X", 13, 8),
            ("h2", "2023-01-20T12:00:00", "T", "O", "Y", 8, 13),
            ("h3", "2023-02-10T12:00:00", "O", "T", "X", 13, 9),
            ("h4", "2023-04-10T12:00:00", "T", "O", "X", 13, 7),
        ]
    )


def _parity_fixture():
    """Build the multi-team fixture for parity/identity/edge tests.

    Args:
        Nothing.

    Returns:
        A ``(matches_df, maps_df, rows_df)`` triple containing same-day
        events, an equal-date query, an out-of-pool event, an
        out-of-pool query and zero-history sides.

    Raises:
        Nothing.
    """
    events = [
        ("m01", "2023-01-10T10:00:00", "A", "B", "X", 13, 8),
        ("m02", "2023-01-10T10:00:00", "C", "A", "Y", 5, 13),
        ("m03", "2023-01-20T10:00:00", "A", "C", "X", 13, 11),
        ("m04", "2023-02-10T10:00:00", "B", "A", "X", 13, 9),
        ("m05", "2023-02-10T10:00:00", "C", "B", "Y", 13, 4),
        ("m06", "2023-03-15T10:00:00", "A", "C", "X", 13, 7),
        ("m07", "2023-03-15T10:00:00", "B", "C", "Y", 9, 13),
        ("m08", "2023-04-05T10:00:00", "A", "B", "X", 13, 6),
        ("m09", "2023-04-06T10:00:00", "C", "A", "Y", 13, 10),
        ("m10", "2023-04-07T10:00:00", "B", "A", "X", 13, 12),
    ]
    matches, maps = _tables(events)
    rows = _rows(
        [
            ("A", "B", "X", "2023-01-10T10:00:00"),
            ("A", "C", "X", "2023-01-20T10:00:00"),
            ("B", "A", "X", "2023-02-15T10:00:00"),
            ("A", "B", "X", "2023-03-20T10:00:00"),
            ("A", "B", "X", "2023-04-15T10:00:00"),
            ("C", "NEW", "Y", "2023-04-15T10:00:00"),
            ("A", "C", "X", "2023-04-20T10:00:00"),
        ]
    )
    return matches, maps, rows


def test_policy_validation_rejects_bad_inputs():
    # Bad scopes/discounts and non-policy objects raise ValueError.
    for scope in ("", "season", 1, None):
        with pytest.raises(ValueError):
            MapScopePolicy(scope, 0.5)
    for discount in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            MapScopePolicy("era", discount)
    assert MapScopePolicy("era", 0).discount == 0.0
    assert MapScopePolicy("stint", 1).discount == 1.0
    assert map_win_rate._validate_map_scope_policy(None) is None
    for bad in ("era", 1, {"scope": "era"}):
        with pytest.raises(ValueError):
            map_win_rate._validate_map_scope_policy(bad)


def test_hand_computed_era_and_stint_estimates():
    # Era and stint scopes weight era-3 events 1 and era-0/1 events
    # lambda; an era-1 query sees era-0 as same-stint but other-era.
    matches, maps = _hand_tables()
    cfg = _cfg()
    k = 10.0
    for scope in ("era", "stint"):
        for lam in (0.0, 0.5):
            policy = MapScopePolicy(scope, lam)
            got = map_win_rate.team_map_win_rate_scoped(
                "T",
                "X",
                "2023-04-15T12:00:00",
                matches,
                maps,
                k,
                policy,
                cfg=cfg,
            )
            assert got.same_games == 1
            assert got.same_wins == 1
            assert got.other_games == 2
            assert got.other_wins == 1
            assert got.prior == 0.5
            assert got.weight_sum == 1 + lam * 2
            assert got.weighted_wins == 1 + lam * 1
            alpha = got.weighted_wins + k * 0.5
            beta = (
                got.weight_sum - got.weighted_wins
            ) + k * (1.0 - 0.5)
            assert got.mean == alpha / (alpha + beta)
    era_q1 = map_win_rate.team_map_win_rate_scoped(
        "T",
        "X",
        "2023-02-05T12:00:00",
        matches,
        maps,
        k,
        MapScopePolicy("era", 0.5),
        cfg=cfg,
    )
    assert (era_q1.same_games, era_q1.same_wins) == (0, 0)
    assert (era_q1.other_games, era_q1.other_wins) == (1, 1)
    assert era_q1.prior == 0.5
    assert era_q1.mean == 5.5 / 10.5
    stint_q1 = map_win_rate.team_map_win_rate_scoped(
        "T",
        "X",
        "2023-02-05T12:00:00",
        matches,
        maps,
        k,
        MapScopePolicy("stint", 0.5),
        cfg=cfg,
    )
    assert (stint_q1.same_games, stint_q1.same_wins) == (1, 1)
    assert (stint_q1.other_games, stint_q1.other_wins) == (0, 0)
    assert stint_q1.mean == 6.0 / 11.0


def test_lambda_zero_without_same_scope_equals_prior():
    # lambda 0 with no same-scope games gives mean == prior exactly.
    matches, maps = _tables(
        [
            ("z1", "2023-01-15T12:00:00", "T", "O", "X", 13, 8),
            ("z2", "2023-01-20T12:00:00", "T", "O", "Y", 8, 13),
        ]
    )
    cfg = _cfg()
    for scope in ("era", "stint"):
        got = map_win_rate.team_map_win_rate_scoped(
            "T",
            "X",
            "2023-04-15T12:00:00",
            matches,
            maps,
            10.0,
            MapScopePolicy(scope, 0.0),
            cfg=cfg,
        )
        assert got.same_games == 0
        assert got.mean == got.prior
        assert got.mean == 0.5


def test_identity_lambda_one_matches_legacy_paths_bit_exactly():
    # MapScopePolicy(scope, 1.0) is bit-identical to the None path,
    # single-row and batched.
    matches, maps, rows = _parity_fixture()
    cfg = _cfg()
    k = map_win_rate.DEFAULT_K
    for row in rows.itertuples(index=False):
        legacy_a = map_win_rate.team_map_win_rate(
            row.team1_id,
            row.map_name,
            row.date,
            matches,
            maps,
            k,
        ).mean
        legacy_b = map_win_rate.team_map_win_rate(
            row.team2_id,
            row.map_name,
            row.date,
            matches,
            maps,
            k,
        ).mean
        legacy_diff = legacy_a - legacy_b
        for scope in ("era", "stint"):
            got_a = map_win_rate.team_map_win_rate_scoped(
                row.team1_id,
                row.map_name,
                row.date,
                matches,
                maps,
                k,
                MapScopePolicy(scope, 1.0),
                cfg=cfg,
            ).mean
            got_b = map_win_rate.team_map_win_rate_scoped(
                row.team2_id,
                row.map_name,
                row.date,
                matches,
                maps,
                k,
                MapScopePolicy(scope, 1.0),
                cfg=cfg,
            ).mean
            assert np.float64(got_a).tobytes() == (
                np.float64(legacy_a).tobytes()
            )
            assert np.float64(got_a - got_b).tobytes() == (
                np.float64(legacy_diff).tobytes()
            )
    legacy_batch = map_win_rate.batched_map_win_rate_diff(
        rows, matches, maps, k=k
    )
    for scope in ("era", "stint"):
        got = map_win_rate.batched_scoped_map_win_rate_diff(
            rows,
            matches,
            maps,
            MapScopePolicy(scope, 1.0),
            k=k,
            cfg=cfg,
        )
        assert got.tobytes() == legacy_batch.tobytes()


def test_batched_and_single_row_parity_all_grid_policies():
    # All 8 grid policies match bit-for-bit across same-day, equal-date,
    # out-of-pool event/query and zero-history cases.
    matches, maps, rows = _parity_fixture()
    cfg = _cfg()
    k = map_win_rate.DEFAULT_K
    grid = (
        MapScopePolicy("era", 0.0),
        MapScopePolicy("era", 0.25),
        MapScopePolicy("era", 0.5),
        MapScopePolicy("era", 0.75),
        MapScopePolicy("stint", 0.0),
        MapScopePolicy("stint", 0.25),
        MapScopePolicy("stint", 0.5),
        MapScopePolicy("stint", 0.75),
    )
    for policy in grid:
        batched = map_win_rate.batched_scoped_map_win_rate_diff(
            rows,
            matches,
            maps,
            policy,
            k=k,
            cfg=cfg,
        )
        expected = []
        for row in rows.itertuples(index=False):
            a = map_win_rate.team_map_win_rate_scoped(
                row.team1_id,
                row.map_name,
                row.date,
                matches,
                maps,
                k,
                policy,
                cfg=cfg,
            ).mean
            b = map_win_rate.team_map_win_rate_scoped(
                row.team2_id,
                row.map_name,
                row.date,
                matches,
                maps,
                k,
                policy,
                cfg=cfg,
            ).mean
            expected.append(a - b)
        expected_arr = np.asarray(expected, dtype=float)
        assert batched.tobytes() == expected_arr.tobytes()


def test_uncovered_event_and_query_dates_raise_config_error():
    # A query or event date outside every era raises ConfigError in
    # both the single-row and batched paths.
    cfg = _cfg()
    policy = MapScopePolicy("era", 0.5)
    matches, maps = _tables(
        [
            ("in1", "2023-01-15T12:00:00", "T", "O", "X", 13, 8),
        ]
    )
    outside_rows = _rows(
        [("T", "O", "X", "2023-06-01T12:00:00")]
    )
    with pytest.raises(ConfigError):
        map_win_rate.team_map_win_rate_scoped(
            "T", "X", "2023-06-01T12:00:00",
            matches, maps, 10.0, policy, cfg=cfg,
        )
    with pytest.raises(ConfigError):
        map_win_rate.batched_scoped_map_win_rate_diff(
            outside_rows, matches, maps, policy, k=10.0, cfg=cfg
        )
    bad_matches, bad_maps = _tables(
        [
            ("out1", "2022-12-15T12:00:00", "T", "O", "X", 13, 8),
            ("in1", "2023-01-15T12:00:00", "T", "O", "X", 8, 13),
        ]
    )
    inside_rows = _rows(
        [("T", "O", "X", "2023-04-15T12:00:00")]
    )
    with pytest.raises(ConfigError):
        map_win_rate.team_map_win_rate_scoped(
            "T", "X", "2023-04-15T12:00:00",
            bad_matches, bad_maps, 10.0, policy, cfg=cfg,
        )
    with pytest.raises(ConfigError):
        map_win_rate.batched_scoped_map_win_rate_diff(
            inside_rows, bad_matches, bad_maps, policy,
            k=10.0, cfg=cfg,
        )


def test_later_dated_event_never_changes_estimates():
    # Appending a strictly-later event leaves both paths unchanged.
    matches, maps, _rows_df = _parity_fixture()
    cfg = _cfg()
    policy = MapScopePolicy("stint", 0.5)
    query_rows = _rows(
        [("A", "B", "X", "2023-04-20T10:00:00")]
    )
    before_single = map_win_rate.team_map_win_rate_scoped(
        "A",
        "X",
        "2023-04-20T10:00:00",
        matches,
        maps,
        10.0,
        policy,
        cfg=cfg,
    )
    before_batch = map_win_rate.batched_scoped_map_win_rate_diff(
        query_rows, matches, maps, policy, k=10.0, cfg=cfg
    )
    future_matches, future_maps = _tables(
        [("f1", "2023-04-25T10:00:00", "A", "B", "X", 13, 0)]
    )
    appended_matches = pd.concat(
        [matches, future_matches], ignore_index=True
    )
    appended_maps = pd.concat([maps, future_maps], ignore_index=True)
    after_single = map_win_rate.team_map_win_rate_scoped(
        "A",
        "X",
        "2023-04-20T10:00:00",
        appended_matches,
        appended_maps,
        10.0,
        policy,
        cfg=cfg,
    )
    after_batch = map_win_rate.batched_scoped_map_win_rate_diff(
        query_rows,
        appended_matches,
        appended_maps,
        policy,
        k=10.0,
        cfg=cfg,
    )
    assert after_single == before_single
    assert after_batch.tobytes() == before_batch.tobytes()


def test_policy_none_and_invalid_k_rejected():
    # Both scoped entry points reject policy=None and an invalid k.
    matches, maps, rows = _parity_fixture()
    cfg = _cfg()
    with pytest.raises(ValueError):
        map_win_rate.team_map_win_rate_scoped(
            "A", "X", "2023-04-15T10:00:00",
            matches, maps, 10.0, None, cfg=cfg,
        )
    with pytest.raises(ValueError):
        map_win_rate.batched_scoped_map_win_rate_diff(
            rows, matches, maps, None, k=10.0, cfg=cfg
        )
    with pytest.raises(ValueError):
        map_win_rate.batched_scoped_map_win_rate_diff(
            rows,
            matches,
            maps,
            MapScopePolicy("era", 0.5),
            k=0.0,
            cfg=cfg,
        )


def test_stint_ids_detect_the_break():
    # stint ids: X is 0 in eras 0/1, absent in 2, 3 in era 3.
    stints = map_win_rate._stint_ids(_cfg())
    assert stints["X"] == (0, 0, None, 3)
    assert stints["Y"] == (0, 0, 0, 0)


def test_default_config_load_failure_is_not_used_when_cfg_given():
    # Passing cfg avoids loading the tracked config.json; normalize_map
    # still rejects a non-string map name.
    matches, maps, _rows_df = _parity_fixture()
    with pytest.raises(ConfigError):
        map_win_rate.team_map_win_rate_scoped(
            "A",
            123,
            "2023-04-15T10:00:00",
            matches,
            maps,
            10.0,
            MapScopePolicy("era", 0.5),
            cfg=_cfg(),
        )
    assert config_mod.normalize_map_name(" x ") == "X"
