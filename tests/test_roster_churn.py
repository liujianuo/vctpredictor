"""Synthetic tests for features.roster_churn (M46a, task 152)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from features import roster_churn


def _league():
    """Build an in-memory multi-season league for churn tests.

    Args:
        Nothing.

    Returns:
        A ``(matches_df, pms_df)`` tuple with three season columns
        (2023-2025), at least eight identity keys, retained-5/4/3
        boundaries, an incomplete lineup, a same-day pair, a mid-season
        change in the preceding season, and a stand-in opener for the
        override tests.

    Raises:
        Nothing.
    """
    opp = ["o1", "o2", "o3", "o4", "o5"]
    matches = []
    pms = []

    def add(
        mid,
        date,
        season,
        t1,
        t2,
        r1,
        r2,
        status="completed",
    ):
        """Append one match and its first-map player rows.

        Args:
            mid: Match id.
            date: ISO date string.
            season: Int season.
            t1: Team1 id and display name.
            t2: Team2 id and display name.
            r1: Team1 roster player ids.
            r2: Team2 roster player ids.
            status: Match status (default ``"completed"``).

        Returns:
            Nothing (mutates the enclosing lists).

        Raises:
            Nothing.
        """
        matches.append(
            {
                "match_id": mid,
                "date": date,
                "status": status,
                "season": season,
                "team1_id": t1,
                "team2_id": t2,
                "team1_name": t1,
                "team2_name": t2,
            }
        )
        for team_name, roster in ((t1, r1), (t2, r2)):
            for player_id in roster:
                pms.append(
                    {
                        "match_id": mid,
                        "map_index": 0,
                        "player_id": player_id,
                        "team_name": team_name,
                    }
                )

    a5 = ["a1", "a2", "a3", "a4", "a5"]
    a4r = ["a1", "a2", "a3", "a4", "a6"]
    a3r = ["a1", "a2", "a3", "a7", "a8"]
    q5 = ["q1", "q2", "q3", "q4", "q5"]
    qmid = ["q1", "q2", "q3", "y1", "y2"]
    q25 = ["q1", "q2", "q3", "y1", "z1"]
    c5 = ["c1", "c2", "c3", "c4", "c5"]
    d5 = ["d1", "d2", "d3", "d4", "d5"]
    dmid = ["d1", "d2", "d3", "x1", "x2"]
    d25 = ["d1", "d2", "d3", "x1", "z1"]
    e5 = ["e1", "e2", "e3", "e4", "e5"]
    reg = ["k1", "k2", "k3", "k4", "k5"]
    standin = ["s1", "s2", "s3", "s4", "s5"]
    p5 = ["p1", "p2", "p3", "p4", "p5"]

    add("m23_k4", "2023-05-01", 2023, "K4", "OPP", a5, opp)
    add("m23_k3", "2023-05-02", 2023, "K3", "OPP", q5, opp)
    add("m23_k5", "2023-05-03", 2023, "K5", "OPP", c5, opp)
    add("m23_kmid", "2023-05-04", 2023, "KMID", "OPP", d5, opp)
    add("m23_kinc", "2023-05-05", 2023, "KINC", "OPP", e5, opp)
    add("m23_kov", "2023-05-06", 2023, "KOV", "OPP", reg, opp)
    add("m23_kday", "2023-05-07", 2023, "KDAY", "OPP", p5, opp)

    add("m24_k4_opener", "2024-02-01", 2024, "K4", "OPP", a4r, opp)
    add("m24_k4_later", "2024-03-02", 2024, "K4", "OPP", a4r, opp)
    add("m24_k3_opener", "2024-02-10", 2024, "K3", "OPP", q5, opp)
    add("m24_k3_mid", "2024-06-01", 2024, "K3", "OPP", qmid, opp)
    add("m24_k5_opener", "2024-02-15", 2024, "K5", "OPP", c5, opp)
    add("m24_k5_same_a", "2024-05-01", 2024, "K5", "OPP", c5, opp)
    add("m24_k5_same_b", "2024-05-01", 2024, "K5", "OPP", c5, opp)
    add("m24_kmid_opener", "2024-02-20", 2024, "KMID", "OPP", d5, opp)
    add("m24_kmid_mid", "2024-06-05", 2024, "KMID", "OPP", dmid, opp)
    add(
        "m24_kinc_incomplete",
        "2024-02-25",
        2024,
        "KINC",
        "OPP",
        ["e1", "e2", "e3", "e4"],
        opp,
    )
    add("m24_kinc_complete", "2024-03-10", 2024, "KINC", "OPP", e5, opp)
    add("m24_kov_opener", "2024-02-28", 2024, "KOV", "OPP", reg, opp)
    add("m24_kday_opener", "2024-02-05", 2024, "KDAY", "OPP", p5, opp)

    add("m25_k4_opener", "2025-02-01", 2025, "K4", "OPP", a3r, opp)
    add("m25_k3_opener", "2025-02-01", 2025, "K3", "OPP", q25, opp)
    add("m25_k5_opener", "2025-02-01", 2025, "K5", "OPP", c5, opp)
    add(
        "m25_kmid_opener", "2025-02-15", 2025, "KMID", "OPP", d25, opp
    )
    add("m25_knew_opener", "2025-02-01", 2025, "KNEW", "OPP", p5, opp)
    add(
        "m25_kov_opener",
        "2025-02-20",
        2025,
        "OPP",
        "KOV",
        opp,
        standin,
    )
    add("m25_kday_a", "2025-02-01", 2025, "KDAY", "OPP", p5, opp)
    add(
        "m25_kday_b",
        "2025-02-01",
        2025,
        "KDAY",
        "OPP",
        ["p1", "p2", "p3", "p4", "p6"],
        opp,
    )
    matches_df = pd.DataFrame(matches)
    pms_df = pd.DataFrame(pms)
    return matches_df, pms_df


def _rows_for(matches_df):
    """Build a row table with one row per completed match.

    Args:
        matches_df: The synthetic matches table.

    Returns:
        A DataFrame with ``team1_id``, ``team2_id``, ``match_id`` and
        ``date`` columns.

    Raises:
        Nothing.
    """
    completed = matches_df[matches_df["status"] == "completed"]
    return completed[
        ["team1_id", "team2_id", "match_id", "date"]
    ].reset_index(drop=True)


def _date_for(matches_df, match_id):
    """Return one match's ISO date string.

    Args:
        matches_df: The synthetic matches table.
        match_id: The match id to look up.

    Returns:
        The ISO date string for that match.

    Raises:
        ValueError: If the match id is absent.
    """
    selected = matches_df.loc[
        matches_df["match_id"] == match_id, "date"
    ]
    if selected.empty:
        raise ValueError(f"unknown match_id {match_id!r}")
    return str(selected.iloc[0])


def _override_tuple(players=("k1", "k2", "k3", "k6", "k7")):
    """Return the standard KOV opener override triple.

    Args:
        players: The five override player ids.

    Returns:
        A ``(match_id, side, players)`` triple for KOV's side 2.

    Raises:
        Nothing.
    """
    return ("m25_kov_opener", 2, tuple(players))


def test_policy_validation_and_override_normalisation():
    # Bad half-lives, strict_opener types, overrides and a non-policy
    # all raise ValueError; mapping and triple inputs normalise the same.
    for bad_h in (0.0, -1.0, float("nan"), True, "30"):
        with pytest.raises(ValueError):
            roster_churn.RosterChurnPolicy(bad_h)
    for bad_strict in (1, 0, "yes", None):
        with pytest.raises(ValueError):
            roster_churn.RosterChurnPolicy(30.0, strict_opener=bad_strict)
    assert (
        roster_churn.RosterChurnPolicy(math.inf).half_life_days
        == math.inf
    )
    players = ["p1", "p2", "p3", "p4", "p5"]
    bad_overrides = (
        (("m1", 1, players[:4]),),
        (("m1", 1, ["p1", "p2", "p3", "p4", "p4"]),),
        (("m1", 3, players),),
        (("", 1, players),),
        (("m1", 1, players), ("m1", 1, players)),
        (("m1", True, players),),
    )
    for overrides in bad_overrides:
        with pytest.raises(ValueError):
            roster_churn.RosterChurnPolicy(30.0, roster_overrides=overrides)
    for bad in ({"m": 1}, "not-a-policy"):
        with pytest.raises(ValueError):
            roster_churn._validate_roster_churn_policy(bad)
    assert roster_churn._validate_roster_churn_policy(None) is None
    mapping = {
        ("m2", 2): ["b1", "b2", "b3", "b4", "b5"],
        ("m1", 1): ["a5", "a1", "a2", "a3", "a4"],
    }
    triples = (
        ("m1", 1, ("a1", "a2", "a3", "a4", "a5")),
        ("m2", 2, ("b1", "b2", "b3", "b4", "b5")),
    )
    p_map = roster_churn.RosterChurnPolicy(
        30.0, roster_overrides=mapping
    )
    p_trip = roster_churn.RosterChurnPolicy(
        30.0, roster_overrides=triples
    )
    assert p_map.roster_overrides == p_trip.roster_overrides
    assert p_map.roster_overrides[0][0] == "m1"


def test_hand_computed_churn_values_and_decay():
    # Retained-4 gives 1 - 4/6; at 30 days with h=30 it halves; h=inf
    # never decays; retained-3 gives 1 - 3/7; retained-5 gives zero;
    # the opener row has days 0 and multiplier 1.
    matches_df, pms_df = _league()
    opener_date = _date_for(matches_df, "m24_k4_opener")
    later_date = _date_for(matches_df, "m24_k4_later")
    p30 = roster_churn.RosterChurnPolicy(30.0)
    p_inf = roster_churn.RosterChurnPolicy(math.inf)
    opener = roster_churn.team_offseason_churn(
        "K4", "m24_k4_opener", opener_date,
        matches_df, pms_df, p30,
    )
    churn4 = 1.0 - 4.0 / 6.0
    assert opener.churn == churn4
    assert opener.days_since_opener == 0
    assert opener.multiplier == 1.0
    assert opener.value == churn4
    later30 = roster_churn.team_offseason_churn(
        "K4", "m24_k4_later", later_date,
        matches_df, pms_df, p30,
    )
    assert later30.days_since_opener == 30
    assert later30.multiplier == 0.5
    assert later30.value == churn4 * 0.5
    later_inf = roster_churn.team_offseason_churn(
        "K4", "m24_k4_later", later_date,
        matches_df, pms_df, p_inf,
    )
    assert later_inf.churn == churn4
    assert later_inf.multiplier == 1.0
    assert later_inf.value == churn4
    retained3 = roster_churn.team_offseason_churn(
        "K4", "m25_k4_opener", _date_for(matches_df, "m25_k4_opener"),
        matches_df, pms_df, p30,
    )
    assert retained3.churn == 1.0 - 3.0 / 7.0
    retained5 = roster_churn.team_offseason_churn(
        "K5", "m25_k5_opener", _date_for(matches_df, "m25_k5_opener"),
        matches_df, pms_df, p30,
    )
    assert retained5.churn == 0.0
    assert retained5.value == 0.0


def test_missing_prev_or_new_identity_is_zero():
    # A first-season row and a brand-new identity have churn None and
    # value 0.0.
    matches_df, pms_df = _league()
    policy = roster_churn.RosterChurnPolicy(30.0)
    first = roster_churn.team_offseason_churn(
        "K4", "m23_k4", _date_for(matches_df, "m23_k4"),
        matches_df, pms_df, policy,
    )
    assert first.churn is None
    assert first.value == 0.0
    new = roster_churn.team_offseason_churn(
        "KNEW", "m25_knew_opener",
        _date_for(matches_df, "m25_knew_opener"),
        matches_df, pms_df, policy,
    )
    assert new.churn is None
    assert new.prev_match_id is None
    assert new.value == 0.0


def test_strict_opener_excludes_own_match():
    # With strict_opener the opener row is 0.0; the next match decays
    # from the opener's date.
    matches_df, pms_df = _league()
    policy = roster_churn.RosterChurnPolicy(
        30.0, strict_opener=True
    )
    opener = roster_churn.team_offseason_churn(
        "K4", "m24_k4_opener",
        _date_for(matches_df, "m24_k4_opener"),
        matches_df, pms_df, policy,
    )
    assert opener.churn is None
    assert opener.value == 0.0
    later = roster_churn.team_offseason_churn(
        "K4", "m24_k4_later",
        _date_for(matches_df, "m24_k4_later"),
        matches_df, pms_df, policy,
    )
    assert later.churn == 1.0 - 4.0 / 6.0
    assert later.days_since_opener == 30
    assert later.value == (1.0 - 4.0 / 6.0) * 0.5


def test_override_replaces_standin_and_ignores_unknown():
    # Without the override the stand-in five gives churn 1.0; with it
    # the regular roster gives retained-3 churn; an unknown-match
    # override is ignored.
    matches_df, pms_df = _league()
    date = _date_for(matches_df, "m25_kov_opener")
    plain_policy = roster_churn.RosterChurnPolicy(math.inf)
    plain = roster_churn.team_offseason_churn(
        "KOV", "m25_kov_opener", date, matches_df, pms_df, plain_policy
    )
    assert plain.churn == 1.0
    assert plain.value == 1.0
    override_policy = roster_churn.RosterChurnPolicy(
        math.inf, roster_overrides=(_override_tuple(),)
    )
    with_override = roster_churn.team_offseason_churn(
        "KOV", "m25_kov_opener", date, matches_df, pms_df,
        override_policy,
    )
    assert with_override.churn == 1.0 - 3.0 / 7.0
    entries_plain = roster_churn.side_roster_entries(
        matches_df, pms_df
    )
    entries_over = roster_churn.side_roster_entries(
        matches_df, pms_df, (_override_tuple(),)
    )
    opener_plain = entries_plain[
        (entries_plain["match_id"] == "m25_kov_opener")
        & (entries_plain["side"] == 2)
    ]
    opener_over = entries_over[
        (entries_over["match_id"] == "m25_kov_opener")
        & (entries_over["side"] == 2)
    ]
    assert set(opener_plain.iloc[0]["roster"]) == {
        "s1", "s2", "s3", "s4", "s5"
    }
    assert set(opener_over.iloc[0]["roster"]) == set(
        _override_tuple()[2]
    )
    unknown_policy = roster_churn.RosterChurnPolicy(
        math.inf,
        roster_overrides=(
            ("no_such_match", 1, ("z1", "z2", "z3", "z4", "z5")),
        ),
    )
    entries_unknown = roster_churn.side_roster_entries(
        matches_df, pms_df, unknown_policy.roster_overrides
    )
    assert entries_unknown.equals(entries_plain)


def test_incomplete_lineup_no_entry_and_no_future_opener():
    # An incomplete opener contributes no entry; the complete match
    # becomes the opener, and a later match never opens an earlier row.
    matches_df, pms_df = _league()
    policy = roster_churn.RosterChurnPolicy(30.0)
    entries = roster_churn.side_roster_entries(matches_df, pms_df)
    incomplete = entries[
        (entries["match_id"] == "m24_kinc_incomplete")
        & (entries["team_id"] == "KINC")
    ]
    assert incomplete.empty
    earlier = roster_churn.team_offseason_churn(
        "KINC", "m24_kinc_incomplete",
        _date_for(matches_df, "m24_kinc_incomplete"),
        matches_df, pms_df, policy,
    )
    assert earlier.churn is None
    assert earlier.opener_match_id is None
    assert earlier.value == 0.0
    complete = roster_churn.team_offseason_churn(
        "KINC", "m24_kinc_complete",
        _date_for(matches_df, "m24_kinc_complete"),
        matches_df, pms_df, policy,
    )
    assert complete.opener_match_id == "m24_kinc_complete"
    assert complete.days_since_opener == 0
    assert complete.churn == 0.0


def test_prev_uses_latest_entry_of_previous_season():
    # With S-2 and S-1 present, prev is S-1's last entry even when S-1
    # had a mid-season roster change.
    matches_df, pms_df = _league()
    policy = roster_churn.RosterChurnPolicy(30.0)
    k3 = roster_churn.team_offseason_churn(
        "K3", "m25_k3_opener",
        _date_for(matches_df, "m25_k3_opener"),
        matches_df, pms_df, policy,
    )
    assert k3.prev_match_id == "m24_k3_mid"
    assert k3.churn == 1.0 - 4.0 / 6.0
    assert k3.churn != 1.0 - 3.0 / 7.0
    kmid = roster_churn.team_offseason_churn(
        "KMID", "m25_kmid_opener",
        _date_for(matches_df, "m25_kmid_opener"),
        matches_df, pms_df, policy,
    )
    assert kmid.prev_match_id == "m24_kmid_mid"
    assert kmid.churn == 1.0 - 4.0 / 6.0


def test_same_day_pair_uses_own_match_opener():
    # Same-day entries are ordered by match_id, and the other same-day
    # match is not strictly earlier, so each row's opener is itself.
    matches_df, pms_df = _league()
    policy = roster_churn.RosterChurnPolicy(math.inf)
    row_a = roster_churn.team_offseason_churn(
        "KDAY", "m25_kday_a", _date_for(matches_df, "m25_kday_a"),
        matches_df, pms_df, policy,
    )
    row_b = roster_churn.team_offseason_churn(
        "KDAY", "m25_kday_b", _date_for(matches_df, "m25_kday_b"),
        matches_df, pms_df, policy,
    )
    assert row_a.opener_match_id == "m25_kday_a"
    assert row_a.churn == 0.0
    assert row_b.opener_match_id == "m25_kday_b"
    assert row_b.churn == 1.0 - 4.0 / 6.0


def test_leakage_appending_later_matches_changes_no_earlier_row():
    # Appending future matches (any season) leaves earlier rows' values
    # byte-identical.
    matches_df, pms_df = _league()
    rows_df = _rows_for(matches_df)
    policy = roster_churn.RosterChurnPolicy(30.0)
    before = roster_churn.batched_offseason_churn_diff(
        rows_df, matches_df, pms_df, policy
    )
    extra_match = pd.DataFrame(
        [
            {
                "match_id": "m26_future",
                "date": "2026-02-01",
                "status": "completed",
                "season": 2026,
                "team1_id": "K4",
                "team2_id": "OPP",
                "team1_name": "K4",
                "team2_name": "OPP",
            }
        ]
    )
    extra_pms = pd.DataFrame(
        [
            {
                "match_id": "m26_future",
                "map_index": 0,
                "player_id": player_id,
                "team_name": "K4",
            }
            for player_id in ("z1", "z2", "z3", "z4", "z5")
        ]
        + [
            {
                "match_id": "m26_future",
                "map_index": 0,
                "player_id": player_id,
                "team_name": "OPP",
            }
            for player_id in ("o1", "o2", "o3", "o4", "o5")
        ]
    )
    extended_matches = pd.concat(
        [matches_df, extra_match], ignore_index=True
    )
    extended_pms = pd.concat(
        [pms_df, extra_pms], ignore_index=True
    )
    after = roster_churn.batched_offseason_churn_diff(
        rows_df, extended_matches, extended_pms, policy
    )
    assert after.tobytes() == before.tobytes()


@pytest.mark.parametrize("strict", [False, True])
def test_batched_matches_single_row_bit_exactly(strict):
    # All five pre-registered half-lives, both strict_opener values,
    # every league row: batched diff equals single-row A minus B bytes.
    matches_df, pms_df = _league()
    rows_df = _rows_for(matches_df)
    for half_life in (14.0, 30.0, 60.0, 120.0, math.inf):
        policy = roster_churn.RosterChurnPolicy(
            half_life, strict_opener=strict
        )
        batched = roster_churn.batched_offseason_churn_diff(
            rows_df, matches_df, pms_df, policy
        )
        expected = []
        for row in rows_df.itertuples(index=False):
            a = roster_churn.team_offseason_churn(
                row.team1_id, row.match_id, row.date,
                matches_df, pms_df, policy,
            ).value
            b = roster_churn.team_offseason_churn(
                row.team2_id, row.match_id, row.date,
                matches_df, pms_df, policy,
            ).value
            expected.append(a - b)
        expected_arr = np.asarray(expected, dtype=float)
        assert batched.tobytes() == expected_arr.tobytes()


def test_errors_missing_match_missing_season_and_null_season():
    # A missing row match_id raises ValueError; a missing season column
    # raises KeyError; a null season on a completed match raises
    # ValueError.
    matches_df, pms_df = _league()
    rows_df = _rows_for(matches_df)
    policy = roster_churn.RosterChurnPolicy(30.0)
    bad_rows = rows_df.copy()
    bad_rows.loc[0, "match_id"] = "missing_match"
    with pytest.raises(ValueError):
        roster_churn.batched_offseason_churn_diff(
            bad_rows, matches_df, pms_df, policy
        )
    no_season = matches_df.drop(columns=["season"])
    with pytest.raises(KeyError):
        roster_churn.side_roster_entries(no_season, pms_df)
    with pytest.raises(KeyError):
        roster_churn.batched_offseason_churn_diff(
            rows_df, no_season, pms_df, policy
        )
    null_season = matches_df.copy()
    null_season.loc[
        null_season["match_id"] == "m24_k4_opener", "season"
    ] = np.nan
    with pytest.raises(ValueError):
        roster_churn.side_roster_entries(null_season, pms_df)
    with pytest.raises(ValueError):
        roster_churn.team_offseason_churn(
            "K4", "m24_k4_opener",
            _date_for(matches_df, "m24_k4_opener"),
            null_season, pms_df, policy,
        )
    with pytest.raises(ValueError):
        roster_churn.team_offseason_churn(
            "K4", "m24_k4_opener", "2024-02-01",
            matches_df, pms_df, None,
        )


def test_churn_elo_events_sorted_churn_zero_and_missing_season():
    # Events sort by (team, date_ns, match_id), include churn-0 events
    # for retained-5 identities, omit new identities, and propagate the
    # KeyError when the season column is missing.
    matches_df, pms_df = _league()
    events = roster_churn.season_opener_churn_events(
        matches_df, pms_df
    )
    assert events == tuple(
        sorted(events, key=lambda item: (item[0], item[2], item[1]))
    )
    assert all(
        isinstance(event[0], str)
        and isinstance(event[1], str)
        and isinstance(event[2], int)
        and isinstance(event[3], float)
        for event in events
    )
    k5_events = [event for event in events if event[0] == "K5"]
    assert k5_events
    assert all(event[3] == 0.0 for event in k5_events)
    assert all(event[0] != "KNEW" for event in events)
    with pytest.raises(KeyError):
        roster_churn.season_opener_churn_events(
            matches_df.drop(columns=["season"]), pms_df
        )
