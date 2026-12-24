"""Synthetic tests for M46b churn-scaled Elo regression (task 154)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from features import elo, roster_churn
from features.roster_churn import ChurnEloPolicy, RosterChurnPolicy
from models import _shared


def _build_league():
    """Build a synthetic multi-season, multi-region league.

    Args:
        Nothing.

    Returns:
        A ``(matches_df, maps_df, pms_df, rows_df)`` tuple with three
        seasons (2022-2024), two league regions, six continued identity
        keys, a new identity, retained-4/3/5 boundaries, an override
        stand-in opener, a same-timestamp pair, an opener with no
        finished maps and cross-region matches after an opener.

    Raises:
        Nothing.
    """
    matches = []
    maps = []
    pms = []

    def add(
        mid,
        date,
        season,
        t1,
        t2,
        r1,
        r2,
        region="emea",
        finished=True,
    ):
        """Append one match and its first-map player rows.

        Args:
            mid: Match id.
            date: ISO timestamp string.
            season: Int season.
            t1: Team 1 identity key (also its display name).
            t2: Team 2 identity key (also its display name).
            r1: Team 1's five player ids.
            r2: Team 2's five player ids.
            region: Match region label.
            finished: Whether the map has a non-null winner.

        Returns:
            Nothing (mutates the enclosing lists).

        Raises:
            Nothing.
        """
        matches.append(
            {
                "match_id": mid,
                "date": date,
                "season": season,
                "status": "completed",
                "team1_id": t1,
                "team2_id": t2,
                "team1_name": t1,
                "team2_name": t2,
                "region": region,
            }
        )
        if finished:
            maps.append(
                {
                    "match_id": mid,
                    "map_index": 0,
                    "map_name": "Haven",
                    "team1_score": 13,
                    "team2_score": 8,
                    "winner": "team1",
                }
            )
        else:
            maps.append(
                {
                    "match_id": mid,
                    "map_index": 0,
                    "map_name": "Haven",
                    "team1_score": None,
                    "team2_score": None,
                    "winner": None,
                }
            )
        for team, roster in ((t1, r1), (t2, r2)):
            for player_id in roster:
                pms.append(
                    {
                        "match_id": mid,
                        "map_index": 0,
                        "player_id": player_id,
                        "team_name": team,
                    }
                )

    opp = ["o1", "o2", "o3", "o4", "o5"]
    a5 = ["a1", "a2", "a3", "a4", "a5"]
    a4 = ["a1", "a2", "a3", "a4", "a6"]
    a3 = ["a1", "a2", "a3", "a9", "a10"]
    q5 = ["q1", "q2", "q3", "q4", "q5"]
    q3 = ["q1", "q2", "q3", "q7", "q8"]
    c5 = ["c1", "c2", "c3", "c4", "c5"]
    k5 = ["k1", "k2", "k3", "k4", "k5"]
    kstand = ["s1", "s2", "s3", "s4", "s5"]
    ts5 = ["t1", "t2", "t3", "t4", "t5"]
    ts4 = ["t1", "t2", "t3", "t4", "t6"]
    n5 = ["n1", "n2", "n3", "n4", "n5"]
    n4 = ["n1", "n2", "n3", "n4", "n6"]
    w5 = ["w1", "w2", "w3", "w4", "w5"]
    u5 = ["u1", "u2", "u3", "u4", "u5"]
    v5 = ["v1", "v2", "v3", "v4", "v5"]

    add("m22_t4", "2022-05-01T10:00:00", 2022, "T4", "OPP_A",
        a5, opp)
    add("m22_t3", "2022-05-02T10:00:00", 2022, "T3", "OPP_A",
        q5, opp)
    add("m22_t5", "2022-05-03T10:00:00", 2022, "T5", "OPP_A",
        c5, opp)
    add("m22_tst", "2022-05-04T10:00:00", 2022, "TST", "OPP_A",
        k5, opp)
    add("m22_tsame", "2022-05-05T10:00:00", 2022, "TSAME",
        "OPP_A", ts5, opp)
    add("m22_topnull", "2022-05-06T10:00:00", 2022,
        "TOPENER_NULL", "OPP_A", n5, opp)
    add("m22_tam", "2022-05-07T10:00:00", 2022, "TAM", "TAM2",
        u5, v5, region="americas")

    add("m23_t4_opener", "2023-02-01T10:00:00", 2023, "T4",
        "OPP_A", a4, opp)
    add("m23_t4_later", "2023-03-01T10:00:00", 2023, "T4",
        "OPP_A", a4, opp)
    add("m23_t3_opener", "2023-02-02T10:00:00", 2023, "T3",
        "OPP_A", q3, opp)
    add("m23_t5_opener", "2023-02-03T10:00:00", 2023, "T5",
        "OPP_A", c5, opp)
    add("m23_tst_opener", "2023-02-04T10:00:00", 2023, "TST",
        "OPP_A", kstand, opp)
    add("m23_tsame_a", "2023-02-05T10:00:00", 2023, "TSAME",
        "OPP_A", ts4, opp)
    add("m23_tsame_b", "2023-02-05T10:00:00", 2023, "TSAME",
        "OPP_A", ts4, opp)
    add("m23_topnull_opener", "2023-02-06T10:00:00", 2023,
        "TOPENER_NULL", "OPP_A", n4, opp, finished=False)
    add("m23_topnull_later", "2023-04-01T10:00:00", 2023,
        "TOPENER_NULL", "OPP_A", n4, opp)
    add("m23_tnew_opener", "2023-02-07T10:00:00", 2023, "TNEW",
        "OPP_A", w5, opp)
    add("m23_t4_cross1", "2023-05-01T10:00:00", 2023, "T4", "TAM",
        a4, u5, region="international")
    add("m23_t4_cross2", "2023-06-01T10:00:00", 2023, "T4", "TAM",
        a4, u5, region="international")
    add("m23_tam_league", "2023-05-02T10:00:00", 2023, "TAM",
        "TAM2", u5, v5, region="americas")

    add("m24_t4_opener", "2024-02-01T10:00:00", 2024, "T4",
        "OPP_A", a3, opp)
    add("m24_t3_opener", "2024-02-02T10:00:00", 2024, "T3",
        "OPP_A", q3, opp)
    add("m24_t5_opener", "2024-02-03T10:00:00", 2024, "T5",
        "OPP_A", c5, opp)

    matches_df = pd.DataFrame(matches)
    maps_df = pd.DataFrame(maps)
    pms_df = pd.DataFrame(pms)
    rows_df = matches_df[
        ["team1_id", "team2_id", "date", "match_id"]
    ].copy()
    rows_df["map_name"] = "Haven"
    return matches_df, maps_df, pms_df, rows_df


def _overrides():
    """Return the TST opener override (retained-4 regular roster).

    Args:
        Nothing.

    Returns:
        A tuple with one ``(match_id, side, players)`` override.

    Raises:
        Nothing.
    """
    return (
        (
            "m23_tst_opener",
            1,
            ("k1", "k2", "k3", "k4", "k6"),
        ),
    )


def _events(overrides=None):
    """Build the synthetic league's opener churn events.

    Args:
        overrides: Roster override tuple; ``None`` uses ``_overrides``.

    Returns:
        The ``season_opener_churn_events`` tuple for the fixture.

    Raises:
        Nothing (feature errors propagate).
    """
    matches_df, _maps_df, pms_df, _rows_df = _build_league()
    if overrides is None:
        overrides = _overrides()
    return roster_churn.season_opener_churn_events(
        matches_df, pms_df, overrides
    )


def _event_for(events, team_id, match_id):
    """Return one team/match event tuple or ``None``.

    Args:
        events: Event tuples from ``season_opener_churn_events``.
        team_id: Identity key to match.
        match_id: Opener match id to match.

    Returns:
        The matching 4-tuple, or ``None`` when absent.

    Raises:
        Nothing.
    """
    for event in events:
        if event[0] == team_id and event[1] == match_id:
            return event
    return None


def _date_for(matches_df, match_id):
    """Return one match's date string.

    Args:
        matches_df: The synthetic matches table.
        match_id: Match id to look up.

    Returns:
        The ISO date string.

    Raises:
        ValueError: If the match id is absent.
    """
    selected = matches_df.loc[
        matches_df["match_id"] == match_id, "date"
    ]
    if selected.empty:
        raise ValueError(f"unknown match_id {match_id!r}")
    return str(selected.iloc[0])


def test_churn_regression_and_policy_validation():
    # Invalid rhos, event fields and duplicates raise ValueError;
    # unsorted events normalise to a sorted tuple of tuples; both
    # validators reject non-policy values.
    for bad_rho in (
        0.0,
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        True,
        "0.5",
    ):
        with pytest.raises(ValueError):
            elo.ChurnRegression(bad_rho, ())
        with pytest.raises(ValueError):
            ChurnEloPolicy(bad_rho)
    good_events = (
        ("B", "m2", 20, 0.5),
        ("A", "m1", 10, 0.0),
        ("A", "m0", 5, 1.0),
    )
    churn = elo.ChurnRegression(0.5, good_events)
    assert churn.rho == 0.5
    assert isinstance(churn.events, tuple)
    assert churn.events == (
        ("A", "m0", 5, 1.0),
        ("A", "m1", 10, 0.0),
        ("B", "m2", 20, 0.5),
    )
    assert all(isinstance(event, tuple) for event in churn.events)
    assert isinstance(churn.events[0][2], int)
    assert isinstance(churn.events[0][3], float)
    bad_events = (
        (("", "m1", 1, 0.5),),
        (("A", "", 1, 0.5),),
        (("A", "m1", 1.5, 0.5),),
        (("A", "m1", True, 0.5),),
        (("A", "m1", 1, -0.1),),
        (("A", "m1", 1, 1.1),),
        (("A", "m1", 1, float("nan")),),
        (("A", "m1", 1, True),),
        (("A", "m1", 1, 0.5), ("A", "m1", 2, 0.25)),
    )
    for events in bad_events:
        with pytest.raises(ValueError):
            elo.ChurnRegression(0.5, events)
    assert elo._validate_churn_regression(None) is None
    assert elo._validate_churn_regression(churn) is churn
    with pytest.raises(ValueError):
        elo._validate_churn_regression({"rho": 0.5})
    policy = ChurnEloPolicy(0.5, _overrides())
    assert policy.rho == 0.5
    assert policy.roster_overrides == (
        ("m23_tst_opener", 1, ("k1", "k2", "k3", "k4", "k6")),
    )
    assert roster_churn._validate_churn_elo_policy(None) is None
    assert roster_churn._validate_churn_elo_policy(policy) is policy
    with pytest.raises(ValueError):
        roster_churn._validate_churn_elo_policy("bad")


def test_events_match_team_offseason_churn_and_override():
    # Every emitted event equals the single-row D7 churn and opener
    # bit-exact; new identities have no event; the override changes
    # TST from 1.0 to the retained-4 churn.
    matches_df, maps_df, pms_df, rows_df = _build_league()
    overrides = _overrides()
    events = roster_churn.season_opener_churn_events(
        matches_df, pms_df, overrides
    )
    assert events == tuple(
        sorted(events, key=lambda item: (item[0], item[2], item[1]))
    )
    assert _event_for(events, "TNEW", "m23_tnew_opener") is None
    assert all(event[0] != "TNEW" for event in events)
    for team_id, match_id, date_ns, churn_value in events:
        single = roster_churn.team_offseason_churn(
            team_id,
            match_id,
            _date_for(matches_df, match_id),
            matches_df,
            pms_df,
            RosterChurnPolicy(math.inf, roster_overrides=overrides),
        )
        assert single.churn == churn_value
        assert single.opener_match_id == match_id
        assert isinstance(date_ns, int)
    t5_event = _event_for(events, "T5", "m23_t5_opener")
    assert t5_event is not None and t5_event[3] == 0.0
    tst_event = _event_for(events, "TST", "m23_tst_opener")
    assert tst_event is not None
    assert tst_event[3] == 1.0 - 4.0 / 6.0
    plain = roster_churn.season_opener_churn_events(
        matches_df, pms_df, ()
    )
    plain_tst = _event_for(plain, "TST", "m23_tst_opener")
    assert plain_tst is not None and plain_tst[3] == 1.0
    assert len(rows_df) == len(matches_df)
    assert len(maps_df) == len(matches_df)


def test_hand_computed_opener_and_first_map_update():
    # The T3 opener has churn 4/7: the single-row opener rating equals
    # r - rho*(4/7)*(r-1500) exactly, and the first-map ledger rating
    # equals _update_pair applied to that regressed rating.
    matches_df, maps_df, _pms_df, _rows_df = _build_league()
    events = _events()
    churn = elo.ChurnRegression(0.5, events)
    event = _event_for(events, "T3", "m23_t3_opener")
    assert event is not None
    assert event[3] == 4.0 / 7.0
    date = _date_for(matches_df, "m23_t3_opener")
    none_diff = elo.elo_differential(
        "T3", "OPP_A", date, matches_df, maps_df
    )
    got = elo.elo_differential(
        "T3",
        "OPP_A",
        date,
        matches_df,
        maps_df,
        churn_regression=churn,
        match_id="m23_t3_opener",
    )
    r = none_diff.rating_a
    expected = r - 0.5 * (4.0 / 7.0) * (r - 1500.0)
    assert got.rating_a == expected
    ratings_before, _applied = (
        elo._replay_ratings_and_churn_as_of(
            date,
            matches_df,
            maps_df,
            elo.DEFAULT_K,
            elo.INITIAL_RATING,
            initial_ratings=None,
            churn=churn,
        )
    )
    opp_before = ratings_before["OPP_A"]
    expected_a, _expected_b = elo._update_pair(
        expected, opp_before, True, elo.DEFAULT_K
    )
    ledger = elo._replay_full_ledger(
        matches_df,
        maps_df,
        elo.DEFAULT_K,
        elo.INITIAL_RATING,
        churn_regression=churn,
    )
    selected = ledger.loc[
        (ledger["team_id"] == "T3")
        & (ledger["match_id"] == "m23_t3_opener")
        & (ledger["map_index"] == 0)
    ]
    assert len(selected) == 1
    assert float(selected["rating"].iloc[0]) == expected_a


def test_visibility_own_match_timestamp_and_later_rows():
    # Opener own rows see the regression; a same-timestamp sibling and
    # an earlier moment on the opener date do not; every later row
    # includes the event exactly once (not twice).
    matches_df, maps_df, _pms_df, _rows_df = _build_league()
    events = _events()
    churn = elo.ChurnRegression(0.5, events)

    t3_date = _date_for(matches_df, "m23_t3_opener")
    t3_none = elo.elo_differential(
        "T3", "OPP_A", t3_date, matches_df, maps_df
    )
    t3_got = elo.elo_differential(
        "T3",
        "OPP_A",
        t3_date,
        matches_df,
        maps_df,
        churn_regression=churn,
        match_id="m23_t3_opener",
    )
    t3_event = _event_for(events, "T3", "m23_t3_opener")
    assert t3_event is not None
    assert t3_got.rating_a == elo._churn_regress(
        t3_none.rating_a, 0.5, t3_event[3], 1500.0
    )

    tsame_date = _date_for(matches_df, "m23_tsame_a")
    tsame_none = elo.elo_differential(
        "TSAME", "OPP_A", tsame_date, matches_df, maps_df
    )
    own = elo.elo_differential(
        "TSAME",
        "OPP_A",
        tsame_date,
        matches_df,
        maps_df,
        churn_regression=churn,
        match_id="m23_tsame_a",
    )
    sibling = elo.elo_differential(
        "TSAME",
        "OPP_A",
        tsame_date,
        matches_df,
        maps_df,
        churn_regression=churn,
        match_id="m23_tsame_b",
    )
    tsame_event = _event_for(events, "TSAME", "m23_tsame_a")
    assert tsame_event is not None
    assert own.rating_a == elo._churn_regress(
        tsame_none.rating_a, 0.5, tsame_event[3], 1500.0
    )
    assert sibling.rating_a == tsame_none.rating_a

    earlier_date = "2023-02-02T09:00:00"
    earlier_none = elo.elo_differential(
        "T3", "OPP_A", earlier_date, matches_df, maps_df
    )
    earlier = elo.elo_differential(
        "T3",
        "OPP_A",
        earlier_date,
        matches_df,
        maps_df,
        churn_regression=churn,
        match_id="not_the_opener",
    )
    assert earlier.rating_a == earlier_none.rating_a

    later_date = _date_for(matches_df, "m23_t4_later")
    later = elo.elo_differential(
        "T4",
        "OPP_A",
        later_date,
        matches_df,
        maps_df,
        churn_regression=churn,
        match_id="m23_t4_later",
    )
    ratings_before, applied = (
        elo._replay_ratings_and_churn_as_of(
            later_date,
            matches_df,
            maps_df,
            elo.DEFAULT_K,
            elo.INITIAL_RATING,
            initial_ratings=None,
            churn=churn,
        )
    )
    assert applied["T4"] >= 1
    assert later.rating_a == ratings_before["T4"]
    t4_event = _event_for(events, "T4", "m23_t4_opener")
    assert t4_event is not None
    assert later.rating_a != elo._churn_regress(
        ratings_before["T4"], 0.5, t4_event[3], 1500.0
    )


def test_event_without_finished_maps_fires_before_next_map():
    # An opener with zero finished maps fires before the team's next
    # map and is also applied at query time between the two dates.
    matches_df, maps_df, _pms_df, _rows_df = _build_league()
    events = _events()
    churn = elo.ChurnRegression(0.5, events)
    opener_date = _date_for(matches_df, "m23_topnull_opener")
    later_date = _date_for(matches_df, "m23_topnull_later")
    event = _event_for(events, "TOPENER_NULL", "m23_topnull_opener")
    assert event is not None
    none_opener = elo.elo_differential(
        "TOPENER_NULL", "OPP_A", opener_date, matches_df, maps_df
    )
    expected_regressed = elo._churn_regress(
        none_opener.rating_a, 0.5, event[3], 1500.0
    )
    on_opener = elo.elo_differential(
        "TOPENER_NULL",
        "OPP_A",
        opener_date,
        matches_df,
        maps_df,
        churn_regression=churn,
        match_id="m23_topnull_opener",
    )
    assert on_opener.rating_a == expected_regressed
    between_date = "2023-03-01T10:00:00"
    between_none = elo.elo_differential(
        "TOPENER_NULL", "OPP_A", between_date, matches_df, maps_df
    )
    assert between_none.rating_a == none_opener.rating_a
    between = elo.elo_differential(
        "TOPENER_NULL",
        "OPP_A",
        between_date,
        matches_df,
        maps_df,
        churn_regression=churn,
        match_id="query_between",
    )
    assert between.rating_a == expected_regressed
    ratings_before_later, applied_later = (
        elo._replay_ratings_and_churn_as_of(
            later_date,
            matches_df,
            maps_df,
            elo.DEFAULT_K,
            elo.INITIAL_RATING,
            initial_ratings=None,
            churn=churn,
        )
    )
    assert ratings_before_later["TOPENER_NULL"] == (
        none_opener.rating_a
    )
    assert applied_later.get("TOPENER_NULL", 0) == 0
    expected_after, _expected_b = elo._update_pair(
        expected_regressed,
        ratings_before_later["OPP_A"],
        True,
        elo.DEFAULT_K,
    )
    ledger = elo._replay_full_ledger(
        matches_df,
        maps_df,
        elo.DEFAULT_K,
        elo.INITIAL_RATING,
        churn_regression=churn,
    )
    selected = ledger.loc[
        (ledger["team_id"] == "TOPENER_NULL")
        & (ledger["match_id"] == "m23_topnull_later")
        & (ledger["map_index"] == 0)
    ]
    assert len(selected) == 1
    assert float(selected["rating"].iloc[0]) == expected_after


def test_zero_churn_and_empty_events_byte_identical():
    # Churn-0 events and empty events give byte-identical Elo and
    # region-strength columns to churn_regression=None.
    matches_df, maps_df, _pms_df, rows_df = _build_league()
    events = _events()
    zero_events = tuple(
        (team, mid, date_ns, 0.0)
        for team, mid, date_ns, _churn in events
    )
    for churn in (
        elo.ChurnRegression(0.5, ()),
        elo.ChurnRegression(0.5, zero_events),
    ):
        base_elo = elo.batched_elo_differential(
            rows_df, matches_df, maps_df
        )
        got_elo = elo.batched_elo_differential(
            rows_df, matches_df, maps_df, churn_regression=churn
        )
        assert got_elo.tobytes() == base_elo.tobytes()
        base_region = elo.batched_region_strength_diff(
            rows_df, matches_df, maps_df
        )
        got_region = elo.batched_region_strength_diff(
            rows_df, matches_df, maps_df, churn_regression=churn
        )
        assert got_region.tobytes() == base_region.tobytes()


def test_batched_matches_single_row_bit_exactly():
    # Batched and single-row churn-Elo results are bit-identical on every
    # league row for all grid rhos, with and without initial_ratings.
    matches_df, maps_df, _pms_df, rows_df = _build_league()
    events = _events()
    for rho in (0.25, 0.5, 1.0):
        churn = elo.ChurnRegression(rho, events)
        for initial_ratings in (
            None,
            {"T4": 1600.0, "T3": 1400.0, "TAM": 1550.0},
        ):
            batched = elo.batched_elo_differential(
                rows_df,
                matches_df,
                maps_df,
                initial_ratings=initial_ratings,
                churn_regression=churn,
            )
            expected = np.asarray(
                [
                    elo.elo_differential(
                        row.team1_id,
                        row.team2_id,
                        row.date,
                        matches_df,
                        maps_df,
                        initial_ratings=initial_ratings,
                        churn_regression=churn,
                        match_id=row.match_id,
                    ).differential
                    for row in rows_df.itertuples(index=False)
                ],
                dtype=float,
            )
            assert batched.tobytes() == expected.tobytes()


def test_region_strength_threading_and_cross_table():
    # Under churn, region strength differs on a cross-region row after
    # an opener, and the cross table's d equals batched_elo_differential
    # with churn bit-exact.
    matches_df, maps_df, _pms_df, rows_df = _build_league()
    events = _events()
    churn = elo.ChurnRegression(0.5, events)
    base = elo.batched_region_strength_diff(
        rows_df, matches_df, maps_df
    )
    got = elo.batched_region_strength_diff(
        rows_df, matches_df, maps_df, churn_regression=churn
    )
    cross_mask = elo.cross_region_pair_mask(rows_df, matches_df)
    assert np.any(got != base)
    assert np.all((got != base) <= cross_mask)
    regions = elo.team_league_regions(matches_df)
    cross_none = elo._cross_region_maps(
        matches_df,
        maps_df,
        regions,
        elo.DEFAULT_K,
        elo.INITIAL_RATING,
    )
    cross = elo._cross_region_maps(
        matches_df,
        maps_df,
        regions,
        elo.DEFAULT_K,
        elo.INITIAL_RATING,
        churn_regression=churn,
    )
    assert not cross.empty
    assert cross["d"].to_numpy().tobytes() != (
        cross_none["d"].to_numpy().tobytes()
    )
    lookup = matches_df.set_index("match_id")[
        ["team1_id", "team2_id"]
    ]
    work = cross.copy()
    work["team1_id"] = work["match_id"].map(lookup["team1_id"])
    work["team2_id"] = work["match_id"].map(lookup["team2_id"])
    recomputed = elo.batched_elo_differential(
        work, matches_df, maps_df, churn_regression=churn
    )
    assert cross["d"].to_numpy().tobytes() == recomputed.tobytes()


def test_leakage_appending_later_matches():
    # Appending a later season (including its opener) leaves every
    # earlier row's churn-Elo value byte-identical.
    matches_df, maps_df, pms_df, rows_df = _build_league()
    events = _events()
    churn = elo.ChurnRegression(0.5, events)
    before = elo.batched_elo_differential(
        rows_df, matches_df, maps_df, churn_regression=churn
    )
    extra_match = pd.DataFrame(
        [
            {
                "match_id": "m25_t4_opener",
                "date": "2025-02-01T10:00:00",
                "season": 2025,
                "status": "completed",
                "team1_id": "T4",
                "team2_id": "OPP_A",
                "team1_name": "T4",
                "team2_name": "OPP_A",
                "region": "emea",
            }
        ]
    )
    extra_map = pd.DataFrame(
        [
            {
                "match_id": "m25_t4_opener",
                "map_index": 0,
                "map_name": "Haven",
                "team1_score": 13,
                "team2_score": 8,
                "winner": "team1",
            }
        ]
    )
    roster_a = ["a1", "a2", "a3", "a4", "a5"]
    roster_opp = ["o1", "o2", "o3", "o4", "o5"]
    extra_pms_rows = []
    for team, roster in (("T4", roster_a), ("OPP_A", roster_opp)):
        for player_id in roster:
            extra_pms_rows.append(
                {
                    "match_id": "m25_t4_opener",
                    "map_index": 0,
                    "player_id": player_id,
                    "team_name": team,
                }
            )
    aug_matches = pd.concat(
        [matches_df, extra_match], ignore_index=True
    )
    aug_maps = pd.concat(
        [maps_df, extra_map], ignore_index=True
    )
    aug_pms = pd.concat(
        [pms_df, pd.DataFrame(extra_pms_rows)], ignore_index=True
    )
    aug_events = roster_churn.season_opener_churn_events(
        aug_matches, aug_pms, _overrides()
    )
    aug_churn = elo.ChurnRegression(0.5, aug_events)
    after = elo.batched_elo_differential(
        rows_df, aug_matches, aug_maps, churn_regression=aug_churn
    )
    assert after.tobytes() == before.tobytes()
    assert len(aug_events) > len(events)


def test_errors_combination_prior_sd_and_match_id():
    # Churn + SeasonPolicy raises in every Elo entry point and both
    # feature builders; nonzero region prior SD raises; single-row
    # churn needs match_id; batched churn needs a match_id column.
    matches_df, maps_df, _pms_df, rows_df = _build_league()
    events = _events()
    churn = elo.ChurnRegression(0.5, events)
    policy = elo.SeasonPolicy(regress_fraction=0.1)
    date = _date_for(matches_df, "m23_t3_opener")
    with pytest.raises(ValueError):
        elo.elo_differential(
            "T3",
            "OPP_A",
            date,
            matches_df,
            maps_df,
            season_policy=policy,
            churn_regression=churn,
            match_id="m23_t3_opener",
        )
    with pytest.raises(ValueError):
        elo.batched_elo_differential(
            rows_df,
            matches_df,
            maps_df,
            season_policy=policy,
            churn_regression=churn,
        )
    with pytest.raises(ValueError):
        elo.batched_region_strength_diff(
            rows_df,
            matches_df,
            maps_df,
            season_policy=policy,
            churn_regression=churn,
        )
    minimal_rows = pd.DataFrame(
        [
            {
                "team1_id": "T3",
                "team2_id": "OPP_A",
                "map_name": "Haven",
                "date": date,
                "match_id": "m23_t3_opener",
            }
        ]
    )
    empty_matches = matches_df.iloc[0:0]
    empty_maps = maps_df.iloc[0:0]
    empty_pms = _build_league()[2].iloc[0:0]
    churn_policy = ChurnEloPolicy(0.5)
    with pytest.raises(ValueError):
        _shared.build_feature_matrix(
            minimal_rows,
            empty_matches,
            empty_maps,
            empty_pms,
            region_offset_prior_sd=0.0,
            season_policy=policy,
            churn_elo_policy=churn_policy,
        )
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    with pytest.raises(ValueError):
        _shared.build_region_feature_matrix(
            minimal_rows,
            empty_matches,
            empty_maps,
            empty_pms,
            spec,
            season_policy=policy,
            churn_elo_policy=churn_policy,
        )
    with pytest.raises(ValueError):
        _shared.build_feature_matrix(
            minimal_rows,
            empty_matches,
            empty_maps,
            empty_pms,
            region_offset_prior_sd=50.0,
            churn_elo_policy=churn_policy,
        )
    both_spec = _shared.M48_FEATURE_SPECS["m48_both"]
    with pytest.raises(ValueError):
        _shared.build_region_feature_matrix(
            minimal_rows,
            empty_matches,
            empty_maps,
            empty_pms,
            both_spec,
            churn_elo_policy=churn_policy,
        )
    with pytest.raises(ValueError):
        elo.elo_differential(
            "T3",
            "OPP_A",
            date,
            matches_df,
            maps_df,
            churn_regression=churn,
        )
    with pytest.raises(KeyError):
        elo.batched_elo_differential(
            rows_df.drop(columns=["match_id"]),
            matches_df,
            maps_df,
            churn_regression=churn,
        )
