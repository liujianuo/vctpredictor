"""Tests for the M47.1b as-of region offset in ``features.elo``.

Covers the team league-region resolver, the Newton ridge offset fit
against a 1-D brute-force minimisation, the strict ``<`` cutoff and
connectivity diagnostics, the single-row and batched adjustments (with
exact parity on a mixed table), the wiring into
``models._shared.build_feature_matrix`` / ``build_feature_vector``, the
fast-path v1 invariance (synthetic and real-v1 slow), and the
``region_offsets_as_of`` memo cache.
"""

import numpy as np
import pandas as pd
import pytest

from features import elo
from models import _shared
from tests._shared import _real_v1_available

_REGION_MATCHES_COLS = [
    "match_id",
    "date",
    "team1_id",
    "team2_id",
    "status",
    "region",
]
_REGION_MAPS_COLS = [
    "match_id",
    "map_index",
    "map_name",
    "team1_score",
    "team2_score",
    "winner",
]
_FEATURE_MATCHES_COLS = [
    "match_id",
    "date",
    "team1_id",
    "team2_id",
    "team1_name",
    "team2_name",
    "event_name",
    "status",
    "region",
]
_FEATURE_MAPS_COLS = [
    "match_id",
    "map_index",
    "map_name",
    "team1_score",
    "team2_score",
    "winner",
    "team1_first_half_rounds",
    "team1_second_half_rounds",
    "team1_atk_rounds",
    "team1_def_rounds",
    "team2_first_half_rounds",
    "team2_second_half_rounds",
    "team2_atk_rounds",
    "team2_def_rounds",
]
_FEATURE_PMS_COLS = [
    "match_id",
    "map_index",
    "player_name",
    "team_name",
    "rating",
    "acs",
    "first_kills",
    "first_deaths",
]

_D0 = "2025-12-01T10:00:00"


def _matches_df(rows, columns=None):
    """Build a region-test matches table with the fixed column set.

    Args:
        rows: A list of dicts, one per match.
        columns: Optional explicit column list; defaults to
            :data:`_REGION_MATCHES_COLS`.

    Returns:
        A ``pandas.DataFrame`` with the requested columns.

    Raises:
        Nothing (pandas ``ValueError`` on a missing key surfaces as-is).
    """
    return pd.DataFrame(rows, columns=columns or _REGION_MATCHES_COLS)


def _maps_df(rows, columns=None):
    """Build a region-test maps table with the fixed column set.

    Args:
        rows: A list of dicts, one per map.
        columns: Optional explicit column list; defaults to
            :data:`_REGION_MAPS_COLS`.

    Returns:
        A ``pandas.DataFrame`` with the requested columns.

    Raises:
        Nothing (pandas ``ValueError`` on a missing key surfaces as-is).
    """
    return pd.DataFrame(rows, columns=columns or _REGION_MAPS_COLS)


def _spec(match_id, date, t1, t2, region, t1_score=13, t2_score=8):
    """Build one match spec dict for :func:`_tables_from_specs`.

    Args:
        match_id: The match id.
        date: The match's ISO date string.
        t1: Team 1's id.
        t2: Team 2's id.
        region: The match's region label (a league region or
            ``"international"``).
        t1_score: Team 1's map score.
        t2_score: Team 2's map score.

    Returns:
        A dict describing the match and its single finished map.

    Raises:
        Nothing.
    """
    return {
        "match_id": match_id,
        "date": date,
        "team1_id": t1,
        "team2_id": t2,
        "region": region,
        "t1_score": t1_score,
        "t2_score": t2_score,
    }


def _tables_from_specs(specs):
    """Build region matches/maps tables from match specs.

    Args:
        specs: A list of spec dicts from :func:`_spec`.

    Returns:
        A ``(matches_df, maps_df)`` tuple; each spec becomes one
        completed match and one finished map (Haven, winner from score).

    Raises:
        Nothing.
    """
    match_rows = [
        {
            "match_id": s["match_id"],
            "date": s["date"],
            "team1_id": s["team1_id"],
            "team2_id": s["team2_id"],
            "status": "completed",
            "region": s["region"],
        }
        for s in specs
    ]
    map_rows = [
        {
            "match_id": s["match_id"],
            "map_index": 0,
            "map_name": "Haven",
            "team1_score": s["t1_score"],
            "team2_score": s["t2_score"],
            "winner": (
                s["team1_id"]
                if s["t1_score"] > s["t2_score"]
                else s["team2_id"]
            ),
        }
        for s in specs
    ]
    return _matches_df(match_rows), _maps_df(map_rows)


def _league_specs():
    """Build the four-region league match specs assigning team regions.

    Returns:
        A list of four completed league match specs (one per region:
        emea, americas, pacific, china) at :data:`_D0`.

    Raises:
        Nothing.
    """
    return [
        _spec("L_emea", _D0, "E1", "E2", "emea"),
        _spec("L_ame", _D0, "A1", "A2", "americas"),
        _spec("L_pac", _D0, "P1", "P2", "pacific"),
        _spec("L_chn", _D0, "C1", "C2", "china"),
    ]


def _connected_dataset():
    """Build a four-region connected cross-region dataset.

    Returns:
        A ``(matches_df, maps_df)`` tuple with four league matches
        assigning the four regions plus four cross-region international
        matches whose region graph is connected.

    Raises:
        Nothing.
    """
    specs = _league_specs() + [
        _spec("X1", "2026-01-01T10:00:00", "E1", "A1", "international"),
        _spec("X2", "2026-01-02T10:00:00", "E1", "P1", "international"),
        _spec(
            "X3",
            "2026-01-03T10:00:00",
            "A1",
            "C1",
            "international",
            t1_score=8,
            t2_score=13,
        ),
        _spec("X4", "2026-01-04T10:00:00", "P1", "C1", "international"),
    ]
    return _tables_from_specs(specs)


def _fit_1d_brute_force(sub, prior_sd):
    """Minimise the two-region objective on a 1-D grid by bisection.

    For a two-region connected fit the design depends only on
    ``t = o_a - o_b`` and the ridge term is minimised at
    ``o_a = t/2``, ``o_b = -t/2``, so the objective is a strictly convex
    1-D function of ``t``. This helper finds its root by bisection on
    the derivative (an implementation-independent brute-force check).

    Args:
        sub: Cross-region rows with ``r1``/``r2`` in ``{"a", "b"}``,
            ``y`` and ``d``.
        prior_sd: The ridge prior SD in Elo points (``0.0`` for the
            unpenalised MLE).

    Returns:
        The minimising ``t`` as a ``float``.

    Raises:
        ValueError: If the bracket does not contain the root.
    """
    scale = elo._ELO_SCALE
    diffs = sub["d"].to_numpy(dtype=float)
    outcomes = sub["y"].to_numpy(dtype=float)
    signs = np.where(
        sub["r1"].to_numpy() == "a", 1.0, -1.0
    )
    ridge = 0.0 if prior_sd == 0.0 else 1.0 / (2.0 * prior_sd * prior_sd)

    def deriv(t):
        """Return the objective derivative at ``t``.

        Args:
            t: The scalar offset difference ``o_a - o_b``.

        Returns:
            The derivative value.

        Raises:
            Nothing.
        """
        z = scale * (diffs + signs * t)
        probs = 1.0 / (1.0 + np.exp(-z))
        return scale * float(np.sum(signs * (probs - outcomes))) + (
            ridge * t
        )

    lo, hi = -2000.0, 2000.0
    if deriv(lo) > 0.0 or deriv(hi) < 0.0:
        raise ValueError("bisection bracket does not contain the root")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if deriv(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _fit_sub():
    """Build a tiny two-region cross-map sub table for the fit tests.

    Returns:
        A ``pandas.DataFrame`` with columns ``r1``, ``r2``, ``y``,
        ``d`` mixing winning and losing sides so the MLE is finite.

    Raises:
        Nothing.
    """
    return pd.DataFrame(
        [
            {"r1": "a", "r2": "b", "y": 1, "d": 20.0},
            {"r1": "a", "r2": "b", "y": 1, "d": 5.0},
            {"r1": "a", "r2": "b", "y": 0, "d": -10.0},
            {"r1": "b", "r2": "a", "y": 1, "d": 10.0},
            {"r1": "b", "r2": "a", "y": 0, "d": -5.0},
            {"r1": "a", "r2": "b", "y": 0, "d": 15.0},
        ]
    )


def _feature_tables():
    """Build a full-column multi-region feature fixture for parity tests.

    Two regions (emea: E1/E2, americas: A1/A2), league matches on the
    same date assigning regions, and four international matches whose
    cross-region history spans both regions. Every team keeps a
    constant roster and both sides of each row have the same prior
    match date, so the known baseline parity issue in
    ``days_since_diff``/``roster_decay_diff`` is zero and the full
    matrix parity is exact.

    Returns:
        A ``(rows_df, matches_df, maps_df, pms_df)`` tuple.

    Raises:
        Nothing.
    """
    t1 = "2026-01-01T10:00:00"
    t2 = "2026-01-02T10:00:00"
    t3 = "2026-01-03T10:00:00"
    names = {"E1": "Alpha", "E2": "Beta", "A1": "Gamma", "A2": "Delta"}
    matches = [
        ("L_emea", _D0, "E1", "E2", "emea", "VCT 2026: EMEA Stage 1"),
        ("L_ame", _D0, "A1", "A2", "americas",
         "VCT 2026: Americas Stage 1"),
        ("m1", t1, "E1", "A1", "international",
         "Valorant Champions 2026"),
        ("m2", t1, "E2", "A2", "international",
         "Valorant Champions 2026"),
        ("m3", t2, "E1", "A2", "international",
         "Valorant Champions 2026"),
        ("m4", t3, "E2", "A1", "international",
         "Valorant Champions 2026"),
    ]
    matches_df = pd.DataFrame(
        [
            {
                "match_id": mid,
                "date": date,
                "team1_id": e1,
                "team2_id": e2,
                "team1_name": names[e1],
                "team2_name": names[e2],
                "event_name": event,
                "status": "completed",
                "region": region,
            }
            for mid, date, e1, e2, region, event in matches
        ],
        columns=_FEATURE_MATCHES_COLS,
    )
    maps_rows = []
    pms_rows = []
    player_by_team = {
        "E1": "pe1",
        "E2": "pe2",
        "A1": "pa1",
        "A2": "pa2",
    }
    for index, (mid, _date, e1, e2, _region, _event) in enumerate(matches):
        maps_rows.append(
            {
                "match_id": mid,
                "map_index": 0,
                "map_name": "Haven",
                "team1_score": 13,
                "team2_score": 8,
                "winner": e1,
                "team1_first_half_rounds": 0.0,
                "team1_second_half_rounds": 0.0,
                "team1_atk_rounds": 7,
                "team1_def_rounds": 6,
                "team2_first_half_rounds": 0.0,
                "team2_second_half_rounds": 0.0,
                "team2_atk_rounds": 3,
                "team2_def_rounds": 5,
            }
        )
        pms_rows.append(
            {
                "match_id": mid,
                "map_index": 0,
                "player_name": player_by_team[e1],
                "team_name": names[e1],
                "rating": 1.10 + 0.01 * index,
                "acs": 210.0 + index,
                "first_kills": 11,
                "first_deaths": 10,
            }
        )
        pms_rows.append(
            {
                "match_id": mid,
                "map_index": 0,
                "player_name": player_by_team[e2],
                "team_name": names[e2],
                "rating": 0.95,
                "acs": 180.0 - index,
                "first_kills": 10,
                "first_deaths": 11,
            }
        )
    maps_df = pd.DataFrame(maps_rows, columns=_FEATURE_MAPS_COLS)
    pms_df = pd.DataFrame(pms_rows, columns=_FEATURE_PMS_COLS)
    rows_df = pd.DataFrame(
        [
            {
                "team1_id": e1,
                "team2_id": e2,
                "map_name": "Haven",
                "date": date,
                "match_id": mid,
            }
            for mid, date, e1, e2, _region, _event in matches
            if mid.startswith("m")
        ]
    )
    return rows_df, matches_df, maps_df, pms_df


# --------------------------------------------------------------------------
# team league regions
# --------------------------------------------------------------------------


def test_team_league_regions_ignores_international_and_non_completed():
    # International, non-completed and null-region rows contribute no
    # league region; only completed non-international rows count.
    matches = _matches_df(
        [
            {"match_id": "m1", "date": _D0, "team1_id": "T1",
             "team2_id": "T2", "status": "completed", "region": "emea"},
            {"match_id": "m2", "date": _D0, "team1_id": "T1",
             "team2_id": "T3", "status": "completed",
             "region": "international"},
            {"match_id": "m3", "date": _D0, "team1_id": "T1",
             "team2_id": "T2", "status": "upcoming", "region": "pacific"},
            {"match_id": "m4", "date": _D0, "team1_id": "T4",
             "team2_id": "T5", "status": "completed", "region": None},
        ]
    )
    assert elo.team_league_regions(matches) == {"T1": "emea", "T2": "emea"}


def test_team_league_regions_multi_region_raises():
    # A team appearing under two league regions raises ValueError
    # naming the team and its regions.
    matches = _matches_df(
        [
            {"match_id": "m1", "date": _D0, "team1_id": "T1",
             "team2_id": "T2", "status": "completed", "region": "emea"},
            {"match_id": "m2", "date": _D0, "team1_id": "T1",
             "team2_id": "T3", "status": "completed", "region": "pacific"},
        ]
    )
    with pytest.raises(ValueError, match="T1") as excinfo:
        elo.team_league_regions(matches)
    assert "emea" in str(excinfo.value)
    assert "pacific" in str(excinfo.value)


def test_team_league_regions_missing_column_returns_empty():
    # No region column -> the v1 fast-path empty mapping.
    matches = _matches_df(
        [
            {"match_id": "m1", "date": _D0, "team1_id": "T1",
             "team2_id": "T2", "status": "completed", "region": "emea"},
        ]
    ).drop(columns=["region"])
    assert elo.team_league_regions(matches) == {}


# --------------------------------------------------------------------------
# offset fit
# --------------------------------------------------------------------------


def test_fit_offsets_matches_brute_force_1d_minimisation():
    # The Newton fit agrees with an independent 1-D bisection
    # minimisation of the two-region objective to <= 1e-6 Elo points.
    sub = _fit_sub()
    prior_sd = 50.0
    offsets, n_iter = elo._fit_offsets(sub, ["a", "b"], prior_sd)
    t_star = _fit_1d_brute_force(sub, prior_sd)
    assert abs(offsets[0] - t_star / 2.0) <= 1e-6
    assert abs(offsets[1] + t_star / 2.0) <= 1e-6
    assert n_iter >= 1


def test_fit_offsets_sd_zero_gives_zeros():
    # prior_sd == 0 disables the fit: exact zeros and n_iter 0.
    offsets, n_iter = elo._fit_offsets(_fit_sub(), ["a", "b"], 0.0)
    assert np.array_equal(offsets, np.zeros(2))
    assert n_iter == 0


def test_fit_offsets_empty_sub_gives_zeros():
    # No cross-region rows -> zeros and n_iter 0.
    empty = pd.DataFrame(columns=["r1", "r2", "y", "d"])
    offsets, n_iter = elo._fit_offsets(empty, ["a", "b"], 50.0)
    assert np.array_equal(offsets, np.zeros(2))
    assert n_iter == 0


def test_fit_offsets_huge_sd_approaches_mle_direction():
    # A huge prior SD makes the ridge negligible, so the fitted
    # difference approaches the unpenalised MLE direction.
    sub = _fit_sub()
    offsets, _n_iter = elo._fit_offsets(sub, ["a", "b"], 1.0e4)
    t_mle = _fit_1d_brute_force(sub, 0.0)
    t_fit = offsets[0] - offsets[1]
    assert np.sign(t_fit) == np.sign(t_mle)
    assert abs(t_fit - t_mle) < 1e-3


def test_offsets_sum_to_zero_on_connected_graph():
    # The ridge picks the minimum-norm solution, so a connected graph's
    # offsets sum to approximately zero.
    matches, maps = _connected_dataset()
    result = elo.region_offsets_as_of(
        "2026-02-01T10:00:00", matches, maps
    )
    assert abs(sum(result.offsets.values())) < 1e-9
    assert result.is_connected is True
    assert result.components == (
        ("americas", "china", "emea", "pacific"),
    )


def test_region_with_no_cross_maps_gets_zero_offset():
    # A known region with no cross-region maps before the cutoff gets
    # exactly 0.0 and is its own singleton component.
    specs = [
        _spec("L_emea", _D0, "E1", "E2", "emea"),
        _spec("L_ame", _D0, "A1", "A2", "americas"),
        _spec("L_pac", _D0, "P1", "P2", "pacific"),
        _spec("X1", "2026-01-01T10:00:00", "E1", "A1", "international"),
    ]
    matches, maps = _tables_from_specs(specs)
    result = elo.region_offsets_as_of(
        "2026-02-01T10:00:00", matches, maps
    )
    assert result.offsets["pacific"] == 0.0
    assert result.components == (
        ("americas", "emea"),
        ("pacific",),
    )
    assert result.is_connected is False


def test_disconnected_four_region_components_and_flag():
    # Two disjoint cross-region pairs -> two components and
    # is_connected False.
    specs = _league_specs() + [
        _spec("X1", "2026-01-01T10:00:00", "E1", "A1", "international"),
        _spec("X2", "2026-01-02T10:00:00", "P1", "C1", "international"),
    ]
    matches, maps = _tables_from_specs(specs)
    result = elo.region_offsets_as_of(
        "2026-02-01T10:00:00", matches, maps
    )
    assert result.components == (
        ("americas", "emea"),
        ("china", "pacific"),
    )
    assert result.is_connected is False
    assert result.pair_maps == {"americas|emea": 1, "china|pacific": 1}
    assert result.pair_matches == {
        "americas|emea": 1,
        "china|pacific": 1,
    }
    assert result.maps_by_region == {
        "americas": 1,
        "china": 1,
        "emea": 1,
        "pacific": 1,
    }


def test_region_offsets_strict_before_cutoff():
    # A cross map dated exactly at the cutoff is excluded; one dated
    # one second earlier is included.
    specs = _league_specs() + [
        _spec(
            "X_before",
            "2026-02-01T09:59:59",
            "E1",
            "A1",
            "international",
        ),
        _spec(
            "X_at",
            "2026-02-01T10:00:00",
            "E1",
            "P1",
            "international",
        ),
    ]
    matches, maps = _tables_from_specs(specs)
    at_cutoff = elo.region_offsets_as_of(
        "2026-02-01T10:00:00", matches, maps
    )
    assert at_cutoff.n_cross_maps == 1
    assert at_cutoff.n_cross_matches == 1
    after = elo.region_offsets_as_of(
        "2026-02-01T10:00:01", matches, maps
    )
    assert after.n_cross_maps == 2
    assert after.n_cross_matches == 2


def test_region_offsets_sd_zero_disables():
    # prior_sd == 0 disables the fit: every offset is exactly 0.0.
    matches, maps = _connected_dataset()
    result = elo.region_offsets_as_of(
        "2026-02-01T10:00:00", matches, maps, prior_sd=0.0
    )
    assert all(value == 0.0 for value in result.offsets.values())
    assert result.n_iter == 0
    assert result.n_cross_maps == 4


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), True])
def test_invalid_prior_sd_raises(bad):
    # Invalid prior SDs (negative, nan, inf, bool) raise ValueError.
    matches, maps = _connected_dataset()
    with pytest.raises(ValueError, match="prior_sd"):
        elo.region_offsets_as_of(
            "2026-02-01T10:00:00", matches, maps, prior_sd=bad
        )


# --------------------------------------------------------------------------
# single-row and batched adjustments
# --------------------------------------------------------------------------


def test_region_offset_adjustment_same_region_unknown_and_antisymmetry():
    # Same region and unknown teams give exactly 0; swapping the two
    # teams negates the adjustment.
    matches, maps = _connected_dataset()
    date = "2026-02-01T10:00:00"
    same = elo.region_offset_adjustment(
        "E1", "E2", date, matches, maps
    )
    assert same == 0.0
    unknown = elo.region_offset_adjustment(
        "E1", "NOPE", date, matches, maps
    )
    assert unknown == 0.0
    ab = elo.region_offset_adjustment(
        "E1", "A1", date, matches, maps
    )
    ba = elo.region_offset_adjustment(
        "A1", "E1", date, matches, maps
    )
    assert ab != 0.0
    assert ab == -ba


def test_region_offset_adjustment_fast_path_without_region_column():
    # A matches table with no region column takes the v1 fast path and
    # returns exactly 0.0.
    matches, maps = _connected_dataset()
    stripped = matches.drop(columns=["region"])
    date = "2026-02-01T10:00:00"
    assert elo.region_offset_adjustment(
        "E1", "A1", date, stripped, maps
    ) == 0.0
    rows_df = pd.DataFrame(
        [{"team1_id": "E1", "team2_id": "A1", "date": date}]
    )
    got = elo.batched_region_offset_adjustment(rows_df, stripped, maps)
    assert np.array_equal(got, np.zeros(1))


def test_batched_region_offset_adjustment_exact_parity():
    # The batched adjustment equals the per-row adjustment exactly on a
    # mixed table covering cross-region, same-region and unknown rows
    # across several dates.
    matches, maps = _connected_dataset()
    rows_df = pd.DataFrame(
        [
            {"team1_id": "E1", "team2_id": "A1",
             "date": "2026-02-01T10:00:00"},
            {"team1_id": "E1", "team2_id": "E2",
             "date": "2026-02-01T10:00:00"},
            {"team1_id": "E1", "team2_id": "NOPE",
             "date": "2026-02-01T10:00:00"},
            {"team1_id": "NOPE", "team2_id": "NOPE2",
             "date": "2026-02-01T10:00:00"},
            {"team1_id": "A1", "team2_id": "P1",
             "date": "2026-01-02T12:00:00"},
            {"team1_id": "C1", "team2_id": "E1",
             "date": "2026-01-03T12:00:00"},
            {"team1_id": "A1", "team2_id": "E1",
             "date": "2026-04-01T00:00:00"},
        ]
    )
    expected = np.asarray(
        [
            elo.region_offset_adjustment(
                row.team1_id,
                row.team2_id,
                row.date,
                matches,
                maps,
            )
            for row in rows_df.itertuples(index=False)
        ],
        dtype=float,
    )
    got = elo.batched_region_offset_adjustment(rows_df, matches, maps)
    assert np.array_equal(got, expected)
    assert got[0] != 0.0
    assert got[1] == 0.0
    assert got[2] == 0.0
    assert got[3] == 0.0


def test_batched_region_offset_sd_zero_returns_zeros():
    # prior_sd == 0 disables the batched adjustment too.
    matches, maps = _connected_dataset()
    rows_df = pd.DataFrame(
        [{"team1_id": "E1", "team2_id": "A1",
          "date": "2026-02-01T10:00:00"}]
    )
    got = elo.batched_region_offset_adjustment(
        rows_df, matches, maps, prior_sd=0.0
    )
    assert np.array_equal(got, np.zeros(1))


# --------------------------------------------------------------------------
# wiring into models._shared
# --------------------------------------------------------------------------


def test_build_feature_matrix_multi_region_parity_with_vector():
    # On a multi-region table build_feature_matrix equals the stacked
    # build_feature_vector, for column 1 exactly and for the whole
    # matrix; at least one row's Elo column carries a nonzero offset.
    rows_df, matches_df, maps_df, pms_df = _feature_tables()
    expected = np.asarray(
        [
            _shared.build_feature_vector(
                row.team1_id,
                row.team2_id,
                row.map_name,
                row.date,
                matches_df,
                maps_df,
                pms_df,
            )
            for row in rows_df.itertuples(index=False)
        ],
        dtype=float,
    )
    got = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df
    )
    elo_column = _shared.FEATURE_NAMES.index("elo_differential")
    assert np.array_equal(
        got[:, elo_column], expected[:, elo_column]
    ), "elo_differential column differs from the single-row loop"
    assert np.array_equal(got, expected, equal_nan=True)
    plain = elo.batched_elo_differential(
        rows_df,
        matches_df,
        maps_df,
        k=elo.DEFAULT_K,
        initial_rating=elo.INITIAL_RATING,
    )
    assert not np.array_equal(got[:, elo_column], plain)


def test_single_region_fast_path_matches_sd_zero_and_plain_elo():
    # On a single-region table the default matrix is byte-identical to
    # the sd=0 call and column 1 is byte-identical to the plain Elo
    # differential.
    rows_df, matches_df, maps_df, pms_df = _feature_tables()
    single = matches_df.copy()
    single["region"] = "emea"
    default = _shared.build_feature_matrix(
        rows_df, single, maps_df, pms_df
    )
    zero = _shared.build_feature_matrix(
        rows_df, single, maps_df, pms_df, region_offset_prior_sd=0.0
    )
    assert default.tobytes() == zero.tobytes()
    plain = elo.batched_elo_differential(
        rows_df,
        single,
        maps_df,
        k=elo.DEFAULT_K,
        initial_rating=elo.INITIAL_RATING,
    )
    elo_column = _shared.FEATURE_NAMES.index("elo_differential")
    assert default[:, elo_column].tobytes() == plain.tobytes()


@pytest.mark.slow
@pytest.mark.skipif(
    not _real_v1_available(),
    reason="materialised v1 dataset not present (run materialize.py first)",
)
def test_real_v1_region_offset_invariance(real_v1_train_design_matrix):
    # The real v1 single-region table produces byte-identical matrices
    # with the default prior SD and with prior_sd=0.0.
    (
        _X,
        _y,
        train_rows,
        matches_df,
        maps_df,
        player_map_stats_df,
    ) = real_v1_train_design_matrix
    rows = train_rows[
        ["team1_id", "team2_id", "map_name", "date", "match_id"]
    ].copy()
    default = _shared.build_feature_matrix(
        rows, matches_df, maps_df, player_map_stats_df
    )
    zero = _shared.build_feature_matrix(
        rows,
        matches_df,
        maps_df,
        player_map_stats_df,
        region_offset_prior_sd=0.0,
    )
    assert default.tobytes() == zero.tobytes()


# --------------------------------------------------------------------------
# memo cache
# --------------------------------------------------------------------------


def test_region_offsets_cache_avoids_refit_and_refits_new_frames(
    monkeypatch,
):
    # A second call with the same frames and date does not re-fit; a
    # different frame object does re-fit.
    elo._REGION_OFFSET_CACHE.clear()
    matches, maps = _connected_dataset()
    date = "2026-02-01T10:00:00"
    calls = []
    original = elo._fit_offsets

    def counting_fit(sub, region_list, prior_sd):
        """Wrap the real offset fit while counting invocations.

        Args:
            sub: The filtered cross-region map rows.
            region_list: The sorted region list.
            prior_sd: The prior SD.

        Returns:
            The wrapped :func:`features.elo._fit_offsets` result.

        Raises:
            ValueError: Propagated from the wrapped fit.
        """
        calls.append(len(sub))
        return original(sub, region_list, prior_sd)

    monkeypatch.setattr(elo, "_fit_offsets", counting_fit)
    first = elo.region_offsets_as_of(date, matches, maps)
    second = elo.region_offsets_as_of(date, matches, maps)
    assert len(calls) == 1
    assert second is first

    matches_copy = matches.copy()
    maps_copy = maps.copy()
    third = elo.region_offsets_as_of(date, matches_copy, maps_copy)
    assert len(calls) == 2
    assert third is not first
    assert third.offsets == first.offsets
    elo._REGION_OFFSET_CACHE.clear()
