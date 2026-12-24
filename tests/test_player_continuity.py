"""Synthetic tests for the M46.5 player-continuity form (task 155).

Builds an in-memory multi-season league (no ``data/`` reads) with a
stable five-player team, a transferring player, a rebuilt roster that is
a new identity with all players known, a new identity with some unknown
rookies, an all-rookie identity, a stand-in match, a player with null
``rating`` (and another with a null ``acs``) on some maps,
same-timestamp matches, a match whose first map has no player rows, and
a row table whose orientation is swapped relative to ``matches_df``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features import player_form
from features.player_form import (
    DEFAULT_DECAY_RATE,
    DEFAULT_FORM_WINDOW,
    PlayerContinuityPolicy,
)

_TEAM_NAMES = {
    "A": "Alpha",
    "B": "Bravo",
    "C": "Charlie",
    "D": "Delta",
    "E": "Echo",
    "F": "Foxtrot",
    "G": "Golf",
    "H": "Hotel",
    "I": "India",
    "J": "Juliet",
}
_MATCH_COLS = [
    "match_id",
    "date",
    "team1_id",
    "team2_id",
    "team1_name",
    "team2_name",
    "status",
    "season",
]
_MAP_COLS = ["match_id", "map_index", "map_name", "winner"]
_PMS_COLS = [
    "match_id",
    "map_index",
    "player_id",
    "player_name",
    "team_name",
    "acs",
    "rating",
]
_ROW_COLS = [
    "team1_id",
    "team2_id",
    "map_name",
    "date",
    "match_id",
]

_A5 = ["a1", "a2", "a3", "a4", "a5"]
_B5 = ["b1", "b2", "b3", "b4", "b5"]
_C23 = ["c1", "c2", "c3", "c4", "x1"]
_C24 = ["c1", "c2", "c3", "c4", "c5"]
_D23 = ["d1", "d2", "d3", "d4", "d5"]
_D24 = ["d1", "d2", "d3", "d4", "x1"]
_E5 = ["e1", "e2", "e3", "e4", "e5"]
_E_STANDIN = ["e1", "e2", "e3", "e4", "s9"]
_F5 = ["f1", "f2", "f3", "f4", "f5"]
_F_STANDIN = ["f1", "f2", "f3", "f4", "s9"]
_G5 = ["f1", "f2", "f3", "c1", "c2"]
_H5 = ["h_rook1", "h_rook2", "f4", "f5", "e2"]
_I5 = ["i1", "i2", "i3", "i4", "i5"]
_J5 = ["j1", "j2", "j3", "j4", "j5"]
_J_NEW = ["j1", "j2", "j3", "j4", "j6"]
_B_MULTI = ["b1", "b2", "b3", "b4", "b7"]
_D_MULTI = ["d1", "d2", "d3", "d4", "d6"]


def _player_stat(player_id, salt=0.0):
    """Return deterministic ``(acs, rating)`` values for one player id.

    Args:
        player_id: Player id string.
        salt: Extra shift added to both stats.

    Returns:
        An ``(acs, rating)`` tuple of floats.

    Raises:
        Nothing.
    """
    num = sum(ord(char) for char in str(player_id))
    acs = 150.0 + float(num % 97) + float(salt)
    rating = 0.85 + float(num % 41) / 100.0 + float(salt) / 1000.0
    return acs, rating


def _roster_rows(
    match_id, map_index, team_name, player_ids, overrides=None
):
    """Build the ``player_map_stats`` rows for one side of one map.

    Args:
        match_id: The match id.
        map_index: The map index.
        team_name: The side's display name.
        player_ids: The side's lineup (player id strings).
        overrides: Optional ``{player_id: (acs, rating)}`` mapping; a
            ``None`` stat becomes a null cell.

    Returns:
        A list of pms row dicts.

    Raises:
        Nothing.
    """
    over = overrides or {}
    rows = []
    for player_id in player_ids:
        if player_id in over:
            acs, rating = over[player_id]
        else:
            acs, rating = _player_stat(player_id)
        rows.append(
            {
                "match_id": match_id,
                "map_index": int(map_index),
                "player_id": player_id,
                "player_name": f"name_{player_id}",
                "team_name": team_name,
                "acs": acs,
                "rating": rating,
            }
        )
    return rows


def _build_league():
    """Build the multi-season synthetic league for the M46.5 tests.

    Args:
        Nothing.

    Returns:
        A ``(rows_df, matches_df, maps_df, pms_df)`` 4-tuple.

    Raises:
        Nothing.
    """
    matches = []
    maps = []
    pms = []
    rows = []

    def add_match(
        match_id,
        date,
        season,
        team1,
        team2,
        map_specs,
        row_swapped=False,
    ):
        """Append one completed match with maps, pms and feature rows.

        Args:
            match_id: The match id.
            date: The ISO date string.
            season: The integer season.
            team1: The ``matches_df`` team1 id.
            team2: The ``matches_df`` team2 id.
            map_specs: List of ``(map_index, t1_ids, t2_ids,
                t1_over, t2_over)`` tuples.
            row_swapped: When ``True`` the row's orientation is
                reversed relative to ``matches_df``.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        t1_name = _TEAM_NAMES[team1]
        t2_name = _TEAM_NAMES[team2]
        matches.append(
            {
                "match_id": match_id,
                "date": date,
                "team1_id": team1,
                "team2_id": team2,
                "team1_name": t1_name,
                "team2_name": t2_name,
                "status": "completed",
                "season": season,
            }
        )
        for map_index, t1_ids, t2_ids, t1_over, t2_over in map_specs:
            maps.append(
                {
                    "match_id": match_id,
                    "map_index": int(map_index),
                    "map_name": "Haven",
                    "winner": team1,
                }
            )
            if t1_ids is not None:
                pms.extend(
                    _roster_rows(
                        match_id, map_index, t1_name, t1_ids, t1_over
                    )
                )
            if t2_ids is not None:
                pms.extend(
                    _roster_rows(
                        match_id, map_index, t2_name, t2_ids, t2_over
                    )
                )
            row_t1, row_t2 = (
                (team2, team1) if row_swapped else (team1, team2)
            )
            rows.append(
                {
                    "team1_id": row_t1,
                    "team2_id": row_t2,
                    "map_name": "Haven",
                    "date": date,
                    "match_id": match_id,
                }
            )

    def single(t1_ids, t2_ids, t1_over=None, t2_over=None):
        """Build a one-map spec for :func:`add_match`.

        Args:
            t1_ids: Team1 lineup ids.
            t2_ids: Team2 lineup ids.
            t1_over: Team1 stat overrides or ``None``.
            t2_over: Team2 stat overrides or ``None``.

        Returns:
            A one-element list of map specs.

        Raises:
            Nothing.
        """
        return [(0, t1_ids, t2_ids, t1_over, t2_over)]

    # 2023: six identity keys A-F; x1 plays for C (later transfers to D).
    add_match(
        "s23a", "2023-01-10T10:00:00", 2023, "A", "B", single(_A5, _B5)
    )
    add_match(
        "s23b",
        "2023-01-17T10:00:00",
        2023,
        "B",
        "A",
        single(_B5, _A5),
        row_swapped=True,
    )
    add_match(
        "s23c", "2023-01-24T10:00:00", 2023, "C", "D",
        single(_C23, _D23),
    )
    add_match(
        "s23d", "2023-02-07T10:00:00", 2023, "C", "E",
        single(_C23, _E5),
    )
    add_match(
        "s23e", "2023-02-14T10:00:00", 2023, "E", "F",
        single(_E5, _F5),
    )
    add_match(
        "s23f", "2023-03-07T10:00:00", 2023, "A", "F",
        single(_A5, _F5),
    )
    add_match(
        "s23g", "2023-03-14T10:00:00", 2023, "D", "E",
        single(_D23, _E5),
    )
    add_match(
        "s23h", "2023-03-21T10:00:00", 2023, "B", "D",
        single(_B5, _D23),
    )

    # 2024: A and B accumulate ten-plus maps; x1 transfers to D; a
    # null-rating and null-acs map; three same-timestamp J matches.
    opponents = [
        ("B", _B5),
        ("D", _D24),
        ("E", _E5),
        ("F", _F5),
        ("B", _B5),
        ("D", _D24),
        ("E", _E5),
        ("B", _B5),
    ]
    for offset, (code, opp_ids) in enumerate(opponents):
        date = (
            pd.Timestamp("2024-01-08T10:00:00")
            + pd.Timedelta(days=7 * offset)
        ).strftime("%Y-%m-%dT%H:%M:%S")
        add_match(
            f"s24a{offset + 1}",
            date,
            2024,
            "A",
            code,
            single(_A5, opp_ids),
        )
    add_match(
        "s24d1", "2024-03-04T10:00:00", 2024, "D", "E",
        single(_D24, _E5),
    )
    add_match(
        "s24d2",
        "2024-03-11T10:00:00",
        2024,
        "C",
        "D",
        single(
            _C24,
            _D24,
            None,
            {"x1": (None, 1.0), "d2": (None, 1.0)},
        ),
    )
    add_match(
        "s24d3",
        "2024-03-18T10:00:00",
        2024,
        "D",
        "B",
        single(_D24, _B5, {"x1": (_player_stat("x1")[0], None)}),
    )
    add_match(
        "s24j1", "2024-04-01T10:00:00", 2024, "J", "E",
        single(_J5, _E5),
    )
    add_match(
        "s24j2", "2024-04-01T10:00:00", 2024, "J", "F",
        single(_J5, _F5),
    )
    add_match(
        "s24j3", "2024-04-01T10:00:00", 2024, "J", "B",
        single(_J_NEW, _B5),
    )
    add_match(
        "s24j4", "2024-05-06T10:00:00", 2024, "J", "C",
        single(_J5, _C24),
    )
    add_match(
        "s24b1", "2024-06-03T10:00:00", 2024, "B", "C",
        single(_B5, _C24),
    )
    add_match(
        "s24b2", "2024-06-10T10:00:00", 2024, "B", "E",
        single(_B5, _E5),
    )
    add_match(
        "s24b3", "2024-06-17T10:00:00", 2024, "B", "F",
        single(_B5, _F_STANDIN),
    )

    # 2025: G rebuilt (all known), H partly rookies, I all rookies, an
    # E stand-in match, and a multi-map match whose map 0 has no pms.
    add_match(
        "s25a1", "2025-01-06T10:00:00", 2025, "A", "G",
        single(_A5, _G5),
    )
    add_match(
        "s25g2", "2025-01-13T10:00:00", 2025, "G", "B",
        single(_G5, _B5),
    )
    add_match(
        "s25a2", "2025-01-20T10:00:00", 2025, "A", "H",
        single(_A5, _H5),
    )
    add_match(
        "s25i1", "2025-01-27T10:00:00", 2025, "I", "D",
        single(_I5, _D24),
    )
    add_match(
        "s25a3", "2025-02-03T10:00:00", 2025, "A", "E",
        single(_A5, _E_STANDIN),
    )
    add_match(
        "s25m1",
        "2025-02-10T10:00:00",
        2025,
        "B",
        "D",
        [
            (0, None, None, None, None),
            (1, _B_MULTI, _D_MULTI, None, None),
            (2, _B5, _D24, None, None),
        ],
    )
    add_match(
        "s25b1", "2025-02-17T10:00:00", 2025, "B", "C",
        single(_B5, _C24),
    )
    add_match(
        "s25h2", "2025-02-24T10:00:00", 2025, "H", "C",
        single(_H5, _C24),
    )
    add_match(
        "s25c1", "2025-03-03T10:00:00", 2025, "C", "D",
        single(_C24, _D24),
    )
    add_match(
        "s25a4", "2025-03-17T10:00:00", 2025, "A", "B",
        single(_A5, _B5),
    )

    rows_df = pd.DataFrame(rows, columns=_ROW_COLS)
    matches_df = pd.DataFrame(matches, columns=_MATCH_COLS)
    maps_df = pd.DataFrame(maps, columns=_MAP_COLS)
    pms_df = pd.DataFrame(pms, columns=_PMS_COLS)
    return rows_df, matches_df, maps_df, pms_df


def _append_future(rows_df, matches_df, maps_df, pms_df):
    """Return copies with later and same-timestamp extra matches added.

    Args:
        rows_df: Original row table (returned unchanged as a copy).
        matches_df: Original matches table.
        maps_df: Original maps table.
        pms_df: Original player-map-stats table.

    Returns:
        A ``(rows_df, matches_df, maps_df, pms_df)`` tuple with two
        extra completed matches (one strictly after every original
        date, one at the exact timestamp of ``s25a4``) carrying extreme
        player stats.

    Raises:
        Nothing.
    """
    extra_matches = []
    extra_maps = []
    extra_pms = []
    extreme = (999.0, 5.0)
    for match_id, date in (
        ("fut_late", "2025-06-02T10:00:00"),
        ("fut_same", "2025-03-17T10:00:00"),
    ):
        extra_matches.append(
            {
                "match_id": match_id,
                "date": date,
                "team1_id": "A",
                "team2_id": "B",
                "team1_name": "Alpha",
                "team2_name": "Bravo",
                "status": "completed",
                "season": 2025,
            }
        )
        extra_maps.append(
            {
                "match_id": match_id,
                "map_index": 0,
                "map_name": "Haven",
                "winner": "A",
            }
        )
        for team_name, ids in (("Alpha", _A5), ("Bravo", _B5)):
            extra_pms.extend(
                _roster_rows(
                    match_id,
                    0,
                    team_name,
                    ids,
                    {pid: extreme for pid in ids},
                )
            )
    return (
        rows_df.copy(),
        pd.concat(
            [matches_df, pd.DataFrame(extra_matches, columns=_MATCH_COLS)],
            ignore_index=True,
        ),
        pd.concat(
            [maps_df, pd.DataFrame(extra_maps, columns=_MAP_COLS)],
            ignore_index=True,
        ),
        pd.concat(
            [pms_df, pd.DataFrame(extra_pms, columns=_PMS_COLS)],
            ignore_index=True,
        ),
    )


def _transfer_fixture():
    """Build a 13-match fixture with one player transferring C to D.

    ``p1`` plays twelve maps (five on C, then seven on D) so its last
    ten maps span two teams; ``p2`` plays five maps on C with a null
    rating on its last one, then joins D; ``p3`` has a null acs on its
    D debut; ``q1`` never plays before the row match.

    Args:
        Nothing.

    Returns:
        A ``(rows_df, matches_df, maps_df, pms_df)`` tuple for a row at
        ``tm13`` with D lineup ``[p1, p2, q1]``.

    Raises:
        Nothing.
    """
    matches = []
    maps = []
    pms = []
    rows = []
    names = {"C": "Charlie", "D": "Delta", "E": "Echo"}

    def add(match_id, day, t1, t2, t1_ids, t2_ids, over=None):
        """Append one single-map completed match to the fixture.

        Args:
            match_id: Match id.
            day: Integer day of January 2025.
            t1: Team1 code.
            t2: Team2 code.
            t1_ids: Team1 lineup ids or ``None`` for no pms rows.
            t2_ids: Team2 lineup ids or ``None`` for no pms rows.
            over: Optional ``{(team_code, player_id): (acs, rating)}``
                override mapping.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        date = f"2025-01-{day:02d}T10:00:00"
        matches.append(
            {
                "match_id": match_id,
                "date": date,
                "team1_id": t1,
                "team2_id": t2,
                "team1_name": names[t1],
                "team2_name": names[t2],
                "status": "completed",
                "season": 2025,
            }
        )
        maps.append(
            {
                "match_id": match_id,
                "map_index": 0,
                "map_name": "Haven",
                "winner": t1,
            }
        )
        over = over or {}
        for code, ids in ((t1, t1_ids), (t2, t2_ids)):
            if ids is None:
                continue
            team_over = {
                pid: stats
                for (team, pid), stats in over.items()
                if team == code
            }
            pms.extend(
                _roster_rows(match_id, 0, names[code], ids, team_over)
            )
        rows.append(
            {
                "team1_id": t1,
                "team2_id": t2,
                "map_name": "Haven",
                "date": date,
                "match_id": match_id,
            }
        )

    for offset in range(5):
        day = 1 + offset
        over = {}
        if offset == 4:
            over[("C", "p2")] = (200.0, None)
        add(
            f"tm{offset + 1:02d}",
            day,
            "C",
            "E",
            ["p1", "p2"],
            ["e1"],
            {
                ("C", "p1"): (100.0 + 10.0 * day, 1.0 + 0.01 * day),
                ("C", "p2"): (200.0, 1.20),
                **over,
            },
        )
    for offset in range(5, 12):
        day = 1 + offset
        over = {("D", "p1"): (100.0 + 10.0 * day, 1.0 + 0.01 * day)}
        if offset == 5:
            over[("D", "p3")] = (None, 0.90)
        add(
            f"tm{offset + 1:02d}",
            day,
            "D",
            "E",
            ["p1", "p3"],
            ["e1"],
            over,
        )
    add(
        "tm13",
        13,
        "D",
        "E",
        ["p1", "p2", "q1"],
        ["e1"],
        {
            ("D", "p1"): (999.0, 9.0),
            ("D", "p2"): (999.0, 9.0),
            ("D", "q1"): (999.0, 9.0),
        },
    )
    return (
        pd.DataFrame(rows, columns=_ROW_COLS),
        pd.DataFrame(matches, columns=_MATCH_COLS),
        pd.DataFrame(maps, columns=_MAP_COLS),
        pd.DataFrame(pms, columns=_PMS_COLS),
    )


def _stable_fixture():
    """Build a fixture where two teams keep the same five every map.

    Args:
        Nothing.

    Returns:
        A ``(rows_df, matches_df, maps_df, pms_df)`` tuple with twelve
        single-map matches between teams X and Y and fixed five-player
        rosters (no null stats).

    Raises:
        Nothing.
    """
    matches = []
    maps = []
    pms = []
    rows = []
    x_ids = ["x1", "x2", "x3", "x4", "x5"]
    y_ids = ["y1", "y2", "y3", "y4", "y5"]
    for index in range(12):
        match_id = f"st{index:02d}"
        date = f"2025-01-{index + 1:02d}T10:00:00"
        matches.append(
            {
                "match_id": match_id,
                "date": date,
                "team1_id": "X",
                "team2_id": "Y",
                "team1_name": "Xray",
                "team2_name": "Yankee",
                "status": "completed",
                "season": 2025,
            }
        )
        maps.append(
            {
                "match_id": match_id,
                "map_index": 0,
                "map_name": "Haven",
                "winner": "X",
            }
        )
        for team_name, ids, salt in (
            ("Xray", x_ids, float(index)),
            ("Yankee", y_ids, float(index) + 0.5),
        ):
            for row in _roster_rows(
                match_id, 0, team_name, ids
            ):
                row["acs"] = row["acs"] + salt
                pms.append(row)
        rows.append(
            {
                "team1_id": "X",
                "team2_id": "Y",
                "map_name": "Haven",
                "date": date,
                "match_id": match_id,
            }
        )
    return (
        pd.DataFrame(rows, columns=_ROW_COLS),
        pd.DataFrame(matches, columns=_MATCH_COLS),
        pd.DataFrame(maps, columns=_MAP_COLS),
        pd.DataFrame(pms, columns=_PMS_COLS),
    )


def _expected_recency_value(values):
    """Return the recency-weighted mean over the last N values.

    Args:
        values: Oldest-first list of floats.

    Returns:
        The weighted mean as a float.

    Raises:
        Nothing.
    """
    window = list(values[-DEFAULT_FORM_WINDOW:])
    most_recent_first = list(reversed(window))
    weights = [
        DEFAULT_DECAY_RATE ** i
        for i in range(len(most_recent_first))
    ]
    return sum(
        weight * value
        for weight, value in zip(weights, most_recent_first)
    ) / sum(weights)


def _single_diff(
    row, matches_df, maps_df, pms_df, policy
):
    """Compute one row's A-minus-B diff via both single-row calls.

    Args:
        row: One row (needs ``team1_id``, ``team2_id``, ``match_id``,
            ``date``).
        matches_df: The matches table.
        maps_df: The maps table.
        pms_df: The player-map-stats table.
        policy: The :class:`PlayerContinuityPolicy`.

    Returns:
        An ``(acs_diff, rating_diff)`` tuple of floats with the
        either-side-``None`` -> ``0.0`` fallback.

    Raises:
        ValueError / KeyError: Propagated from
            :func:`features.player_form.team_player_continuity_form`.
    """
    form_a = player_form.team_player_continuity_form(
        row.team1_id,
        row.match_id,
        row.date,
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    form_b = player_form.team_player_continuity_form(
        row.team2_id,
        row.match_id,
        row.date,
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    acs = (
        0.0
        if form_a.acs is None or form_b.acs is None
        else form_a.acs - form_b.acs
    )
    rating = (
        0.0
        if form_a.rating is None or form_b.rating is None
        else form_a.rating - form_b.rating
    )
    return acs, rating


def test_policy_validation_and_constants():
    # Policy fields must be allowed str values; the validator passes
    # None through and rejects non-policies; module constants are the
    # pre-registered tuples.
    assert player_form.PLAYER_CONTINUITY_SCOPES == ("young", "all")
    assert (
        player_form.PLAYER_CONTINUITY_ROSTER_SOURCES
        == ("own_match", "previous_match")
    )
    assert player_form.PLAYER_ID_COL == "player_id"
    policy = PlayerContinuityPolicy("all")
    assert policy.roster_source == "own_match"
    assert PlayerContinuityPolicy("young", "previous_match").scope == (
        "young"
    )
    assert (
        player_form._validate_player_continuity_policy(None) is None
    )
    assert (
        player_form._validate_player_continuity_policy(policy)
        is policy
    )
    for bad in (
        "bad",
        "ALL",
        1,
        None,
        ["all"],
    ):
        with pytest.raises(ValueError):
            PlayerContinuityPolicy(bad)
    for bad in ("bad", 1, None, True):
        with pytest.raises(ValueError):
            PlayerContinuityPolicy("all", bad)
    for bad in ("all", {"scope": "all"}, 3, object()):
        with pytest.raises(ValueError):
            player_form._validate_player_continuity_policy(bad)


def test_hand_computed_transfer_value():
    # A transferred player's last ten maps span two teams; the side
    # value equals the explicit mean over the players with history of
    # each player's decay-weighted window (null rating skipped per stat).
    rows_df, matches_df, maps_df, pms_df = _transfer_fixture()
    policy = PlayerContinuityPolicy("all", "own_match")
    form = player_form.team_player_continuity_form(
        "D", "tm13", "2025-01-13T10:00:00",
        matches_df, maps_df, pms_df, policy,
    )
    p1_acs = [
        100.0 + 10.0 * day for day in range(1, 13)
    ]
    p1_rating = [
        1.0 + 0.01 * day for day in range(1, 13)
    ]
    p2_acs = [200.0] * 5
    p2_rating = [1.20] * 4
    v_p1_acs = _expected_recency_value(p1_acs)
    v_p1_rating = _expected_recency_value(p1_rating)
    v_p2_acs = _expected_recency_value(p2_acs)
    v_p2_rating = _expected_recency_value(p2_rating)
    expected_acs = (v_p1_acs + v_p2_acs) / 2.0
    expected_rating = (v_p1_rating + v_p2_rating) / 2.0
    assert form.roster == ("p1", "p2", "q1")
    assert form.acs_players == 2
    assert form.rating_players == 2
    assert form.acs_source == "players"
    assert form.rating_source == "players"
    assert form.acs == pytest.approx(expected_acs, rel=1e-12)
    assert form.rating == pytest.approx(expected_rating, rel=1e-12)
    # The window truncates at DEFAULT_FORM_WINDOW: the last ten maps are
    # tm03..tm12 (three on C, seven on D).
    window = p1_acs[-DEFAULT_FORM_WINDOW:]
    assert len(window) == 10
    assert _expected_recency_value(p1_acs) == pytest.approx(
        _expected_recency_value(window), rel=0.0, abs=0.0
    )
    # The row match's own stats (999) never enter.
    assert form.acs < 999.0
    # The opponent (E) has only e1 with history; the batched diff uses
    # the literal same arithmetic.
    batched = player_form.batched_player_continuity_form_diff(
        rows_df, matches_df, maps_df, pms_df, policy
    )
    row_index = int(
        rows_df.index[rows_df["match_id"] == "tm13"][0]
    )
    e_form = player_form.team_player_continuity_form(
        "E", "tm13", "2025-01-13T10:00:00",
        matches_df, maps_df, pms_df, policy,
    )
    assert e_form.acs is not None
    expected_diff = form.acs - e_form.acs
    assert batched[0][row_index] == expected_diff
    assert batched[1][row_index] == form.rating - e_form.rating


def test_stable_roster_matches_team_level_within_tolerance():
    # With the same five players on every map and no nulls, the
    # player-continuity diff equals the M16 team-level diff
    # mathematically (within 1e-9, not bit-equal).
    rows_df, matches_df, maps_df, pms_df = _stable_fixture()
    policy = PlayerContinuityPolicy("all", "own_match")
    base_acs, base_rating = player_form.batched_form_diff(
        rows_df, matches_df, maps_df, pms_df
    )
    pc_acs, pc_rating = (
        player_form.batched_player_continuity_form_diff(
            rows_df, matches_df, maps_df, pms_df, policy
        )
    )
    assert np.allclose(pc_acs, base_acs, rtol=0.0, atol=1e-9)
    assert np.allclose(pc_rating, base_rating, rtol=0.0, atol=1e-9)
    last = rows_df.iloc[-1]
    form = player_form.team_player_continuity_form(
        last.team1_id,
        last.match_id,
        last.date,
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    team = player_form.team_player_form(
        last.team1_id,
        last.date,
        matches_df,
        maps_df,
        pms_df,
    )
    assert form.acs_players == 5
    assert team.acs.maps_used == DEFAULT_FORM_WINDOW
    assert form.acs == pytest.approx(team.acs.mean, abs=1e-9)
    assert form.rating == pytest.approx(team.rating.mean, abs=1e-9)
    # The main league's stable team A is also within 1e-9 of M16.
    main = _build_league()
    m_rows, m_matches, m_maps, m_pms = main
    row = m_rows[m_rows["match_id"] == "s25a4"].iloc[0]
    a_form = player_form.team_player_continuity_form(
        "A", "s25a4", row.date, m_matches, m_maps, m_pms, policy
    )
    a_team = player_form.team_player_form(
        "A", row.date, m_matches, m_maps, m_pms
    )
    assert a_form.acs == pytest.approx(a_team.acs.mean, abs=1e-9)
    assert a_form.rating == pytest.approx(
        a_team.rating.mean, abs=1e-9
    )


def test_new_identities_known_partly_and_all_rookie():
    # A rebuilt identity of known players gets a non-zero PC value where
    # BASE is 0.0; an all-rookie side is None -> 0.0; a partly unknown
    # side averages only its known players.
    rows_df, matches_df, maps_df, pms_df = _build_league()
    policy = PlayerContinuityPolicy("all", "own_match")
    base_acs, base_rating = player_form.batched_form_diff(
        rows_df, matches_df, maps_df, pms_df
    )
    pc_acs, pc_rating = (
        player_form.batched_player_continuity_form_diff(
            rows_df, matches_df, maps_df, pms_df, policy
        )
    )
    g_index = int(
        rows_df.index[rows_df["match_id"] == "s25a1"][0]
    )
    assert base_acs[g_index] == 0.0
    assert base_rating[g_index] == 0.0
    assert pc_acs[g_index] != 0.0
    assert pc_rating[g_index] != 0.0
    g_form = player_form.team_player_continuity_form(
        "G",
        "s25a1",
        "2025-01-06T10:00:00",
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    assert g_form.acs_source == "players"
    assert g_form.acs_players == 5
    assert g_form.rating_players == 5
    # I: all rookies -> None, source None, 0 players, diff 0.0.
    i_form = player_form.team_player_continuity_form(
        "I",
        "s25i1",
        "2025-01-27T10:00:00",
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    assert i_form.acs is None
    assert i_form.rating is None
    assert i_form.acs_source is None
    assert i_form.rating_source is None
    assert i_form.acs_players == 0
    assert i_form.rating_players == 0
    i_index = int(
        rows_df.index[rows_df["match_id"] == "s25i1"][0]
    )
    assert pc_acs[i_index] == 0.0
    assert pc_rating[i_index] == 0.0
    # H: two rookies dropped, the three known players averaged.
    h_form = player_form.team_player_continuity_form(
        "H",
        "s25a2",
        "2025-01-20T10:00:00",
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    assert h_form.acs_source == "players"
    assert h_form.acs_players == 3
    assert h_form.rating_players == 3
    entries = player_form._player_form_entries(
        matches_df, maps_df, pms_df
    )
    t_native = player_form._native_date_scalar(
        "2025-01-20T10:00:00"
    )
    known_values = []
    for pid in ("f4", "f5", "e2"):
        value, count = player_form._player_continuity_value(
            [pid], t_native, "acs", entries
        )
        assert count == 1
        known_values.append(value)
    assert h_form.acs == pytest.approx(
        sum(known_values) / 3.0, rel=1e-12
    )


def test_young_scope_bit_identical_full_windows():
    # Rows where both sides have full team-level windows are bit-
    # identical to BASE in that column; a short-window side uses the
    # player value with source "players".
    rows_df, matches_df, maps_df, pms_df = _build_league()
    base_acs, base_rating = player_form.batched_form_diff(
        rows_df, matches_df, maps_df, pms_df
    )
    policy = PlayerContinuityPolicy("young", "own_match")
    young_acs, young_rating = (
        player_form.batched_player_continuity_form_diff(
            rows_df, matches_df, maps_df, pms_df, policy
        )
    )
    full_acs = []
    full_rating = []
    for row in rows_df.itertuples(index=False):
        forms = [
            player_form.team_player_form(
                team, row.date, matches_df, maps_df, pms_df
            )
            for team in (row.team1_id, row.team2_id)
        ]
        full_acs.append(
            all(
                form.acs.maps_used >= DEFAULT_FORM_WINDOW
                for form in forms
            )
        )
        full_rating.append(
            all(
                form.rating.maps_used >= DEFAULT_FORM_WINDOW
                for form in forms
            )
        )
    full_acs = np.asarray(full_acs, dtype=bool)
    full_rating = np.asarray(full_rating, dtype=bool)
    assert int(full_acs.sum()) >= 1
    assert int(full_rating.sum()) >= 1
    assert (
        young_acs[full_acs].tobytes()
        == base_acs[full_acs].tobytes()
    )
    assert (
        young_rating[full_rating].tobytes()
        == base_rating[full_rating].tobytes()
    )
    a_form = player_form.team_player_continuity_form(
        "A",
        "s25a4",
        "2025-03-17T10:00:00",
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    assert a_form.acs_source == "team"
    assert a_form.rating_source == "team"
    assert a_form.acs_players == 0
    g_form = player_form.team_player_continuity_form(
        "G",
        "s25a1",
        "2025-01-06T10:00:00",
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    assert g_form.acs_source == "players"
    assert g_form.rating_source == "players"
    assert g_form.acs_players == 5
    assert g_form.acs is not None


def test_previous_match_roster_source_strict_ordering():
    # previous_match uses the identity key's latest completed match
    # strictly before the row date ordered by (date, str(match_id));
    # same-timestamp siblings are excluded and a debut has no lineup.
    matches_df, maps_df, pms_df = _build_league()[1:]
    policy = PlayerContinuityPolicy("all", "previous_match")
    debut = player_form.team_player_continuity_form(
        "J",
        "s24j1",
        "2024-04-01T10:00:00",
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    assert debut.roster == ()
    assert debut.acs is None
    assert debut.acs_source is None
    later = player_form.team_player_continuity_form(
        "J",
        "s24j4",
        "2024-05-06T10:00:00",
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    assert later.roster == tuple(sorted(_J_NEW))
    assert later.acs_source == "players"
    i_form = player_form.team_player_continuity_form(
        "I",
        "s25i1",
        "2025-01-27T10:00:00",
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    assert i_form.roster == ()
    assert i_form.acs is None
    own = player_form.team_player_continuity_form(
        "D",
        "tm13",
        "2025-01-13T10:00:00",
        *_transfer_fixture()[1:],
        PlayerContinuityPolicy("all", "previous_match"),
    )
    assert own.roster == ("p1", "p3")


def test_strict_less_than_boundary_excludes_same_timestamp():
    # A map at the row's exact timestamp and the row match's own maps
    # never enter a player history; mutating them leaves the value
    # bit-identical.
    rows_df, matches_df, maps_df, pms_df = _transfer_fixture()
    policy = PlayerContinuityPolicy("all", "own_match")
    before = player_form.batched_player_continuity_form_diff(
        rows_df, matches_df, maps_df, pms_df, policy
    )
    mutated_pms = pms_df.copy()
    mutated_pms.loc[
        mutated_pms["match_id"] == "tm13", ["acs", "rating"]
    ] = [12345.0, 42.0]
    mutated = player_form.batched_player_continuity_form_diff(
        rows_df, matches_df, maps_df, mutated_pms, policy
    )
    assert mutated[0].tobytes() == before[0].tobytes()
    assert mutated[1].tobytes() == before[1].tobytes()
    # An extra map at the exact same timestamp with extreme stats for
    # the same players is also excluded by the strict-< boundary.
    extra_map = {
        "match_id": "same_ts",
        "map_index": 0,
        "map_name": "Haven",
        "winner": "D",
    }
    extra_match = {
        "match_id": "same_ts",
        "date": "2025-01-13T10:00:00",
        "team1_id": "D",
        "team2_id": "E",
        "team1_name": "Delta",
        "team2_name": "Echo",
        "status": "completed",
        "season": 2025,
    }
    extra_pms = _roster_rows(
        "same_ts",
        0,
        "Delta",
        ["p1", "p2", "q1"],
        {
            pid: (7777.0, 77.0)
            for pid in ("p1", "p2", "q1")
        },
    )
    matches2 = pd.concat(
        [matches_df, pd.DataFrame([extra_match], columns=_MATCH_COLS)],
        ignore_index=True,
    )
    maps2 = pd.concat(
        [maps_df, pd.DataFrame([extra_map], columns=_MAP_COLS)],
        ignore_index=True,
    )
    pms2 = pd.concat(
        [pms_df, pd.DataFrame(extra_pms, columns=_PMS_COLS)],
        ignore_index=True,
    )
    after = player_form.batched_player_continuity_form_diff(
        rows_df, matches2, maps2, pms2, policy
    )
    assert after[0].tobytes() == before[0].tobytes()
    assert after[1].tobytes() == before[1].tobytes()
    # Same-timestamp sibling of the previous_match source is excluded:
    # the J matches at 2024-04-01 share one timestamp, so J's s24j1
    # has no strictly-earlier completed match.
    assert player_form.team_player_continuity_form(
        "J",
        "s24j1",
        "2024-04-01T10:00:00",
        *_build_league()[1:],
        PlayerContinuityPolicy("all", "previous_match"),
    ).roster == ()


def test_lineup_lowest_map_standin_swapped_and_unknowns():
    # The lineup is the match's own lowest map_index that has player
    # rows; a stand-in match uses the players who actually played;
    # swapped row orientation resolves sides by team_id; unknown
    # team_id / match_id raise ValueError.
    rows_df, matches_df, maps_df, pms_df = _build_league()
    policy = PlayerContinuityPolicy("all", "own_match")
    multi = player_form.team_player_continuity_form(
        "B",
        "s25m1",
        "2025-02-10T10:00:00",
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    assert multi.roster == tuple(sorted(_B_MULTI))
    assert "b5" not in multi.roster
    standin = player_form.team_player_continuity_form(
        "E",
        "s25a3",
        "2025-02-03T10:00:00",
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    assert standin.roster == tuple(sorted(_E_STANDIN))
    assert "e5" not in standin.roster
    assert standin.acs_players == 5
    swapped = player_form.batched_player_continuity_form_diff(
        rows_df, matches_df, maps_df, pms_df, policy
    )
    fixed_rows = rows_df.copy()
    s23b_mask = fixed_rows["match_id"] == "s23b"
    fixed_rows.loc[s23b_mask, "team1_id"] = "B"
    fixed_rows.loc[s23b_mask, "team2_id"] = "A"
    fixed = player_form.batched_player_continuity_form_diff(
        fixed_rows, matches_df, maps_df, pms_df, policy
    )
    index = int(np.flatnonzero(s23b_mask.to_numpy())[0])
    assert swapped[0][index] != 0.0
    assert swapped[0][index] == -fixed[0][index]
    assert swapped[1][index] == -fixed[1][index]
    with pytest.raises(ValueError):
        player_form.team_player_continuity_form(
            "Z",
            "s25a4",
            "2025-03-17T10:00:00",
            matches_df,
            maps_df,
            pms_df,
            policy,
        )
    with pytest.raises(ValueError):
        player_form.team_player_continuity_form(
            "A",
            "no_such_match",
            "2025-03-17T10:00:00",
            matches_df,
            maps_df,
            pms_df,
            policy,
        )
    bad_rows = rows_df.copy()
    bad_rows.loc[0, "team1_id"] = "Z"
    with pytest.raises(ValueError):
        player_form.batched_player_continuity_form_diff(
            bad_rows, matches_df, maps_df, pms_df, policy
        )
    with pytest.raises(ValueError):
        player_form.team_player_continuity_form(
            "A",
            "s25a4",
            "2025-03-17T10:00:00",
            matches_df,
            maps_df,
            pms_df,
            None,
        )
    with pytest.raises(ValueError):
        player_form.batched_player_continuity_form_diff(
            rows_df, matches_df, maps_df, pms_df, None
        )


def test_errors_duplicate_name_mismatch_and_missing_columns():
    # Duplicate player per map, name mismatch and missing columns raise
    # ValueError / KeyError on both entry points.
    rows_df, matches_df, maps_df, pms_df = _build_league()
    policy = PlayerContinuityPolicy("all", "own_match")
    row = rows_df[
        rows_df["match_id"] == "s23f"
    ].iloc[0]
    duplicate = pd.concat(
        [pms_df, pms_df.iloc[[0]]], ignore_index=True
    )
    with pytest.raises(ValueError):
        player_form.batched_player_continuity_form_diff(
            rows_df, matches_df, maps_df, duplicate, policy
        )
    with pytest.raises(ValueError):
        player_form.team_player_continuity_form(
            row.team1_id,
            row.match_id,
            row.date,
            matches_df,
            maps_df,
            duplicate,
            policy,
        )
    mismatched = pms_df.copy()
    mismatched.loc[0, "team_name"] = "Zzz"
    with pytest.raises(ValueError):
        player_form.batched_player_continuity_form_diff(
            rows_df, matches_df, maps_df, mismatched, policy
        )
    with pytest.raises(ValueError):
        player_form.team_player_continuity_form(
            row.team1_id,
            row.match_id,
            row.date,
            matches_df,
            maps_df,
            mismatched,
            policy,
        )
    for frames in (
        (rows_df, matches_df, maps_df,
         pms_df.drop(columns=["player_id"])),
        (rows_df, matches_df,
         maps_df.drop(columns=["winner"]), pms_df),
        (rows_df, matches_df.drop(columns=["team1_name"]),
         maps_df, pms_df),
        (rows_df.drop(columns=["date"]), matches_df, maps_df, pms_df),
    ):
        with pytest.raises(KeyError):
            player_form.batched_player_continuity_form_diff(
                frames[0], frames[1], frames[2], frames[3], policy
            )
    for frames in (
        (matches_df.drop(columns=["team1_name"]), maps_df, pms_df),
        (matches_df, maps_df.drop(columns=["winner"]), pms_df),
        (matches_df, maps_df, pms_df.drop(columns=["player_id"])),
    ):
        with pytest.raises(KeyError):
            player_form.team_player_continuity_form(
                row.team1_id,
                row.match_id,
                row.date,
                frames[0],
                frames[1],
                frames[2],
                policy,
            )


def test_batched_equals_single_row_bit_exact_all_policies():
    # Both batched columns equal the single-row A-minus-B loop to the
    # byte for every row and all four policy combinations.
    rows_df, matches_df, maps_df, pms_df = _build_league()
    for scope in ("young", "all"):
        for source in ("own_match", "previous_match"):
            policy = PlayerContinuityPolicy(scope, source)
            acs, rating = (
                player_form.batched_player_continuity_form_diff(
                    rows_df, matches_df, maps_df, pms_df, policy
                )
            )
            expected_acs = []
            expected_rating = []
            for row in rows_df.itertuples(index=False):
                value_acs, value_rating = _single_diff(
                    row, matches_df, maps_df, pms_df, policy
                )
                expected_acs.append(value_acs)
                expected_rating.append(value_rating)
            expected_acs = np.asarray(
                expected_acs, dtype=np.float64
            )
            expected_rating = np.asarray(
                expected_rating, dtype=np.float64
            )
            assert acs.tobytes() == expected_acs.tobytes()
            assert rating.tobytes() == expected_rating.tobytes()
            assert acs.dtype == np.float64
            assert rating.dtype == np.float64


def test_leakage_future_matches_do_not_change_earlier_rows():
    # Appending later matches and same-timestamp matches leaves every
    # original row byte-identical for all four policy combinations.
    league = _build_league()
    rows_df, matches_df, maps_df, pms_df = league
    extended = _append_future(*league)
    for scope in ("young", "all"):
        for source in ("own_match", "previous_match"):
            policy = PlayerContinuityPolicy(scope, source)
            before = player_form.batched_player_continuity_form_diff(
                rows_df, matches_df, maps_df, pms_df, policy
            )
            after = player_form.batched_player_continuity_form_diff(
                extended[0],
                extended[1],
                extended[2],
                extended[3],
                policy,
            )
            assert before[0].tobytes() == after[0].tobytes()
            assert before[1].tobytes() == after[1].tobytes()
    row = rows_df[rows_df["match_id"] == "s25a4"].iloc[0]
    policy = PlayerContinuityPolicy("all", "own_match")
    before_form = player_form.team_player_continuity_form(
        "A",
        row.match_id,
        row.date,
        matches_df,
        maps_df,
        pms_df,
        policy,
    )
    after_form = player_form.team_player_continuity_form(
        "A",
        row.match_id,
        row.date,
        extended[1],
        extended[2],
        extended[3],
        policy,
    )
    assert before_form == after_form
