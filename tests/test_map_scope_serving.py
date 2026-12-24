"""Synthetic serving-parity tests for M45 map-scope policies.

Exercises the single-row serving path
(:func:`models._shared.build_region_feature_vector` /
:func:`models._shared.build_feature_vector` with ``map_scope_policy``)
against the batched matrix
(:func:`models._shared.build_region_feature_matrix`), requiring
bit-for-bit equality for every row and policy. No ``data/`` reads and
no network: the league is built in memory and every date lies inside
the tracked ``config.json`` era windows, spanning the 2026-07-15 and
2026-08-17 boundaries (and the Abyss leave/re-enter boundary).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features import map_win_rate
from features.map_win_rate import MapScopePolicy
from models import _shared

_HALF_COLS = {
    "team1_first_half_rounds": 0.0,
    "team1_second_half_rounds": 0.0,
    "team2_first_half_rounds": 0.0,
    "team2_second_half_rounds": 0.0,
}

_SPEC = _shared.M48_FEATURE_SPECS["m48_sep_wide"]


def _match(match_id, date, t1, t2, map_name):
    """Build one synthetic match/map/pms triple for the league.

    Args:
        match_id: The unique match id string.
        date: The naive UTC ISO-8601 match date string.
        t1: Team1's stable id.
        t2: Team2's stable id.
        map_name: The finished map's title-cased name.

    Returns:
        A ``(match_row, map_row, pms_rows, feature_row)`` tuple with
        internally valid round detail (13-8 regulation) and mirrored
        first-blood counts so every feature-module invariant holds.

    Raises:
        Nothing.
    """
    names = {"A": "Alpha", "B": "Beta", "C": "Gamma", "D": "Delta",
             "E": "Epsilon", "F": "Zeta"}
    match_row = {
        "match_id": match_id,
        "date": date,
        "team1_id": t1,
        "team2_id": t2,
        "team1_name": names[t1],
        "team2_name": names[t2],
        "event_name": "VCT 2026: EMEA Stage 1",
        "status": "completed",
    }
    map_row = {
        "match_id": match_id,
        "map_index": 0,
        "map_name": map_name,
        "team1_score": 13,
        "team2_score": 8,
        "winner": names[t1],
        "team1_atk_rounds": 7,
        "team1_def_rounds": 6,
        "team2_atk_rounds": 3,
        "team2_def_rounds": 5,
    }
    map_row.update(_HALF_COLS)
    pms_rows = [
        {
            "match_id": match_id,
            "map_index": 0,
            "player_name": f"p1_{match_id}",
            "team_name": names[t1],
            "rating": 1.0,
            "acs": 200.0,
            "first_kills": 11,
            "first_deaths": 10,
        },
        {
            "match_id": match_id,
            "map_index": 0,
            "player_name": f"p2_{match_id}",
            "team_name": names[t2],
            "rating": 1.0,
            "acs": 200.0,
            "first_kills": 10,
            "first_deaths": 11,
        },
    ]
    feature_row = {
        "team1_id": t1,
        "team2_id": t2,
        "map_name": map_name,
        "date": date,
        "match_id": match_id,
    }
    return match_row, map_row, pms_rows, feature_row


def _league():
    """Build a six-team league across the tracked 2026 era boundaries.

    Dates span 2026-03-01 (``2026-s1-pre``) through 2026-09-01
    (``2026-abyss``), covering the 2026-07-15 and 2026-08-17 era
    starts. Maps repeat within and across eras; Abyss is present on
    2026-03-01/05, absent through 2026-08-16 and re-enters on
    2026-08-17, so ``era`` and ``stint`` scopes differ.

    Args:
        Nothing.

    Returns:
        A ``(rows_df, matches_df, maps_df, player_map_stats_df)``
        tuple with one feature row per match.

    Raises:
        Nothing.
    """
    schedule = [
        ("m01", "2026-03-01T10:00:00", "A", "B", "Abyss"),
        ("m02", "2026-03-05T10:00:00", "C", "D", "Abyss"),
        ("m03", "2026-04-02T10:00:00", "A", "C", "Bind"),
        ("m04", "2026-05-05T10:00:00", "B", "D", "Breeze"),
        ("m05", "2026-06-05T10:00:00", "E", "F", "Ascent"),
        ("m06", "2026-07-15T10:00:00", "A", "B", "Breeze"),
        ("m07", "2026-07-20T10:00:00", "C", "E", "Haven"),
        ("m08", "2026-07-25T10:00:00", "D", "F", "Lotus"),
        ("m09", "2026-08-01T10:00:00", "A", "D", "Breeze"),
        ("m10", "2026-08-10T10:00:00", "B", "E", "Split"),
        ("m11", "2026-08-17T10:00:00", "C", "F", "Abyss"),
        ("m12", "2026-08-20T10:00:00", "A", "E", "Abyss"),
        ("m13", "2026-08-25T10:00:00", "B", "C", "Ascent"),
        ("m14", "2026-09-01T10:00:00", "D", "E", "Haven"),
    ]
    match_rows = []
    map_rows = []
    pms_rows = []
    feature_rows = []
    for match_id, date, t1, t2, map_name in schedule:
        m, mp, pms, fr = _match(match_id, date, t1, t2, map_name)
        match_rows.append(m)
        map_rows.append(mp)
        pms_rows.extend(pms)
        feature_rows.append(fr)
    matches_df = pd.DataFrame(
        match_rows,
        columns=[
            "match_id", "date", "team1_id", "team2_id", "team1_name",
            "team2_name", "event_name", "status",
        ],
    )
    maps_df = pd.DataFrame(
        map_rows,
        columns=[
            "match_id", "map_index", "map_name", "team1_score",
            "team2_score", "winner", "team1_first_half_rounds",
            "team1_second_half_rounds", "team1_atk_rounds",
            "team1_def_rounds", "team2_first_half_rounds",
            "team2_second_half_rounds", "team2_atk_rounds",
            "team2_def_rounds",
        ],
    )
    pms_df = pd.DataFrame(
        pms_rows,
        columns=[
            "match_id", "map_index", "player_name", "team_name",
            "rating", "acs", "first_kills", "first_deaths",
        ],
    )
    rows_df = pd.DataFrame(
        feature_rows,
        columns=[
            "team1_id", "team2_id", "map_name", "date", "match_id",
        ],
    )
    return rows_df, matches_df, maps_df, pms_df


# For each policy, every row's single-row region vector equals the
# batched scoped matrix row bit for bit, with and without priors.
@pytest.mark.parametrize(
    "policy",
    [
        MapScopePolicy("era", 0.0),
        MapScopePolicy("era", 0.5),
        MapScopePolicy("stint", 0.0),
    ],
)
@pytest.mark.parametrize(
    "initial_ratings",
    [None, {"A": 1650.0, "D": 1450.0, "F": 1550.0}],
)
def test_serving_vector_matches_batched_matrix_bit_for_bit(
    policy, initial_ratings
):
    rows_df, matches_df, maps_df, pms_df = _league()
    batched = _shared.build_region_feature_matrix(
        rows_df,
        matches_df,
        maps_df,
        pms_df,
        _SPEC,
        initial_ratings=initial_ratings,
        map_scope_policy=policy,
    )
    assert batched.shape == (len(rows_df), 14)
    for idx, row in rows_df.iterrows():
        vec = _shared.build_region_feature_vector(
            row["team1_id"],
            row["team2_id"],
            row["map_name"],
            row["date"],
            matches_df,
            maps_df,
            pms_df,
            _SPEC,
            initial_ratings=initial_ratings,
            map_scope_policy=policy,
        )
        assert np.array_equal(vec, batched[idx]), (idx, vec, batched[idx])
        assert vec.tobytes() == batched[idx].tobytes()


# None kwarg gives bytes identical to omitting it and to the batched
# None matrix; and the bare feature-vector builder matches its matrix.
def test_none_policy_unchanged_and_batched_parity():
    rows_df, matches_df, maps_df, pms_df = _league()
    batched = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, _SPEC
    )
    for idx, row in rows_df.iterrows():
        omitted = _shared.build_region_feature_vector(
            row["team1_id"],
            row["team2_id"],
            row["map_name"],
            row["date"],
            matches_df,
            maps_df,
            pms_df,
            _SPEC,
        )
        explicit = _shared.build_region_feature_vector(
            row["team1_id"],
            row["team2_id"],
            row["map_name"],
            row["date"],
            matches_df,
            maps_df,
            pms_df,
            _SPEC,
            map_scope_policy=None,
        )
        assert omitted.tobytes() == explicit.tobytes()
        assert omitted.tobytes() == batched[idx].tobytes()
        assert np.array_equal(omitted, batched[idx])


# Inside one cache scope scoped and unscoped calls differ only in
# element 0, and a second scoped call is a cache hit.
def test_scoped_cache_shares_live_vector_and_hits(monkeypatch):
    rows_df, matches_df, maps_df, pms_df = _league()
    row = rows_df.iloc[10]
    calls = []
    original = map_win_rate.team_map_win_rate_scoped

    def spy(*args, **kwargs):
        """Record each scoped estimator call, then delegate.

        Args:
            *args: Positional arguments forwarded unchanged.
            **kwargs: Keyword arguments forwarded unchanged.

        Returns:
            The wrapped estimator's result.

        Raises:
            Propagated from the wrapped estimator.
        """
        calls.append(args[:2])
        return original(*args, **kwargs)

    monkeypatch.setattr(
        map_win_rate, "team_map_win_rate_scoped", spy
    )
    policy = MapScopePolicy("era", 0.0)
    with _shared.feature_vector_cache_scope():
        unscoped = _shared.build_region_feature_vector(
            row["team1_id"],
            row["team2_id"],
            row["map_name"],
            row["date"],
            matches_df,
            maps_df,
            pms_df,
            _SPEC,
        )
        first = _shared.build_region_feature_vector(
            row["team1_id"],
            row["team2_id"],
            row["map_name"],
            row["date"],
            matches_df,
            maps_df,
            pms_df,
            _SPEC,
            map_scope_policy=policy,
        )
        after_first = len(calls)
        second = _shared.build_region_feature_vector(
            row["team1_id"],
            row["team2_id"],
            row["map_name"],
            row["date"],
            matches_df,
            maps_df,
            pms_df,
            _SPEC,
            map_scope_policy=policy,
        )
    assert after_first == 2
    assert len(calls) == after_first
    assert np.array_equal(first, second)
    assert np.array_equal(first[1:], unscoped[1:])
    assert first[0] != unscoped[0]


# Non-policy values raise ValueError in both builders.
def test_non_policy_values_rejected():
    rows_df, matches_df, maps_df, pms_df = _league()
    row = rows_df.iloc[0]
    with pytest.raises(ValueError, match="map_scope_policy"):
        _shared.build_region_feature_vector(
            row["team1_id"],
            row["team2_id"],
            row["map_name"],
            row["date"],
            matches_df,
            maps_df,
            pms_df,
            _SPEC,
            map_scope_policy="era:0",
        )
    with pytest.raises(ValueError, match="map_scope_policy"):
        _shared.build_feature_vector(
            row["team1_id"],
            row["team2_id"],
            row["map_name"],
            row["date"],
            matches_df,
            maps_df,
            pms_df,
            map_scope_policy={"scope": "era", "discount": 0.0},
        )


# A new-era first-date row with no same-era history has column 0 equal
# to prior_a - prior_b under lambda=0.
def test_new_era_first_date_lambda_zero_equals_prior_difference():
    rows_df, matches_df, maps_df, pms_df = _league()
    row = rows_df.iloc[10]
    assert row["date"].startswith("2026-08-17")
    vec = _shared.build_region_feature_vector(
        row["team1_id"],
        row["team2_id"],
        row["map_name"],
        row["date"],
        matches_df,
        maps_df,
        pms_df,
        _SPEC,
        map_scope_policy=MapScopePolicy("era", 0.0),
    )
    prior_a = map_win_rate.team_overall_win_rate(
        row["team1_id"], row["date"], matches_df, maps_df
    ).rate
    prior_b = map_win_rate.team_overall_win_rate(
        row["team2_id"], row["date"], matches_df, maps_df
    ).rate
    assert vec[0] == prior_a - prior_b
    scoped_a = map_win_rate.team_map_win_rate_scoped(
        row["team1_id"],
        row["map_name"],
        row["date"],
        matches_df,
        maps_df,
        map_win_rate.DEFAULT_K,
        MapScopePolicy("era", 0.0),
    )
    scoped_b = map_win_rate.team_map_win_rate_scoped(
        row["team2_id"],
        row["map_name"],
        row["date"],
        matches_df,
        maps_df,
        map_win_rate.DEFAULT_K,
        MapScopePolicy("era", 0.0),
    )
    assert scoped_a.same_games == 0
    assert scoped_b.same_games == 0
    assert vec[0] == scoped_a.mean - scoped_b.mean
