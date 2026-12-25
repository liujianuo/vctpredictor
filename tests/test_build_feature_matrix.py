"""Tests for the batched design-matrix builder (models._shared, task 052).

``models._shared.build_feature_matrix`` is the batched sibling of
``build_feature_vector``: it must produce an ``(n, 13)`` matrix that is
element-for-element identical (per column, dtype-for-dtype) to looping
``build_feature_vector`` over the same row table — the correctness bar
task 052's decision 4 sets, with no tolerance. This module hosts the
synthetic parity test (fast, runs on every commit) and the real-v1
parity test (``@pytest.mark.slow``, checkpoint 11), which asserts the
same exactness against the session-scoped
``real_v1_train_design_matrix`` fixture's ground-truth ``X`` (built by
the per-row loop) column by column so a single-column mismatch is
immediately localised.
"""

import numpy as np
import pandas as pd
import pytest

from features import elo
from features.map_win_rate import MapScopePolicy
from features.player_form import PlayerContinuityPolicy
from features.roster_churn import ChurnEloPolicy, RosterChurnPolicy
from models import _shared
from tests._shared import _real_v1_available

# Column headers of the maps table the round-detail substrate reads.
_HALF_COLS = {
    "team1_first_half_rounds": 0.0,
    "team1_second_half_rounds": 0.0,
    "team2_first_half_rounds": 0.0,
    "team2_second_half_rounds": 0.0,
}


def _matches_df(rows):
    """Build a matches table with the full column set the 13 features read.

    Args:
        rows: A list of dicts, one per match, carrying the keys in the
            column set below (extra keys ignored by the explicit
            ``columns=`` ordering).

    Returns:
        A ``pandas.DataFrame`` with the full matches column set.

    Raises:
        Nothing (pandas ``ValueError`` on a missing key surfaces as-is).
    """
    return pd.DataFrame(
        rows,
        columns=[
            "match_id", "date", "team1_id", "team2_id", "team1_name",
            "team2_name", "event_name", "status",
        ],
    )


def _maps_df(rows):
    """Build a maps table with the full column set the 13 features read.

    Args:
        rows: A list of dicts, one per map, carrying the keys in the
            column set below.

    Returns:
        A ``pandas.DataFrame`` with the full maps column set.

    Raises:
        Nothing (pandas ``ValueError`` on a missing key surfaces as-is).
    """
    return pd.DataFrame(
        rows,
        columns=[
            "match_id", "map_index", "map_name", "team1_score", "team2_score",
            "winner", "team1_first_half_rounds", "team1_second_half_rounds",
            "team1_atk_rounds", "team1_def_rounds", "team2_first_half_rounds",
            "team2_second_half_rounds", "team2_atk_rounds", "team2_def_rounds",
        ],
    )


def _pms_df(rows):
    """Build a player_map_stats table with the columns the 13 features read.

    Args:
        rows: A list of dicts, one per player-map row.

    Returns:
        A ``pandas.DataFrame`` with the pms column set.

    Raises:
        Nothing (pandas ``ValueError`` on a missing key surfaces as-is).
    """
    return pd.DataFrame(
        rows,
        columns=[
            "match_id", "map_index", "player_name", "team_name", "rating",
            "acs", "first_kills", "first_deaths",
        ],
    )


def _regulation_map_row(match_id, map_index, map_name, t1_id, t2_id,
                        t1_name, t2_name, date, t1_score, t2_score, winner,
                        t1_atk, t1_def, t2_atk, t2_def):
    """Build one internally-valid regulation map dict (scores + round cols).

    Enforces ``round_detail``'s validation invariants by construction:
    per side ``atk + def == score`` and the opposing-side pairings each
    lie in ``[0, 12]`` and sum to the map total (asserted here so a
    mis-typed fixture never reaches the module).

    Args:
        match_id: The match id (also placed on the matches table).
        map_index: The 0-based map index within the match.
        map_name: The map name (title-cased).
        t1_id: The team1 side's id.
        t2_id: The team2 side's id.
        t1_name: The team1 side's display name.
        t2_name: The team2 side's display name.
        date: The match's ISO date string.
        t1_score: Rounds won by team1.
        t2_score: Rounds won by team2.
        winner: The finished-map winner marker (non-null).
        t1_atk: Team1's regulation attack-round wins.
        t1_def: Team1's regulation defence-round wins.
        t2_atk: Team2's regulation attack-round wins.
        t2_def: Team2's regulation defence-round wins.

    Returns:
        A dict with the full maps column set, ready for :func:`_maps_df`.

    Raises:
        ValueError: If the map's per-side sums or pairing bounds fail.
    """
    if t1_atk + t1_def != t1_score or t2_atk + t2_def != t2_score:
        raise ValueError("map per-side atk+def must equal the side's score")
    pairing1 = t1_atk + t2_def
    pairing2 = t1_def + t2_atk
    if not (0 <= pairing1 <= 12 and 0 <= pairing2 <= 12):
        raise ValueError("map opposing-side pairings must lie in [0, 12]")
    if pairing1 + pairing2 != t1_score + t2_score:
        raise ValueError("map pairings must partition the map's rounds")
    row = {
        "match_id": match_id,
        "map_index": map_index,
        "map_name": map_name,
        "team1_score": t1_score,
        "team2_score": t2_score,
        "winner": winner,
        "team1_atk_rounds": t1_atk,
        "team1_def_rounds": t1_def,
        "team2_atk_rounds": t2_atk,
        "team2_def_rounds": t2_def,
    }
    row.update(_HALF_COLS)
    return row


def _synthetic_league():
    """Build a four-match, three-team synthetic league plus a row table.

    Matches: ``m1`` A-B Haven 13-8; ``m2`` B-A Haven 13-11; ``m3`` A-C
    Bind 13-8; ``m4`` C-B Haven 13-8 — one finished regulation map per
    match, with per-side rosters (one player per side) carrying acs /
    rating and mirroring ``(first_kills, first_deaths)`` pairs so the
    per-map first-blood conservation invariant holds by construction.
    The row table holds one row per match at the match's own date (the
    assembler shape), plus an extra row at m1's date querying a map the
    pair never played (Bind) to exercise the zero-history map-prior
    edges through the whole matrix.

    Returns:
        A ``(rows_df, matches_df, maps_df, player_map_stats_df)``
        tuple; ``rows_df`` has ``team1_id, team2_id, map_name, date,
        match_id`` columns.

    Raises:
        Nothing.
    """
    d1, d2, d3, d4 = (
        "2026-01-01T10:00:00",
        "2026-01-03T10:00:00",
        "2026-01-05T10:00:00",
        "2026-01-07T10:00:00",
    )
    matches_rows = [
        {"match_id": "m1", "date": d1, "team1_id": "A", "team2_id": "B",
         "team1_name": "Alpha", "team2_name": "Beta",
         "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
        {"match_id": "m2", "date": d2, "team1_id": "B", "team2_id": "A",
         "team1_name": "Beta", "team2_name": "Alpha",
         "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
        {"match_id": "m3", "date": d3, "team1_id": "A", "team2_id": "C",
         "team1_name": "Alpha", "team2_name": "Gamma",
         "event_name": "VCT 2026: EMEA Stage 2", "status": "completed"},
        {"match_id": "m4", "date": d4, "team1_id": "C", "team2_id": "B",
         "team1_name": "Gamma", "team2_name": "Beta",
         "event_name": "VCT 2026: EMEA Stage 2", "status": "completed"},
    ]
    matches_df = _matches_df(matches_rows)

    maps_rows = [
        _regulation_map_row("m1", 0, "Haven", "A", "B", "Alpha", "Beta",
                            d1, 13, 8, "A", 7, 6, 3, 5),
        _regulation_map_row("m2", 0, "Haven", "B", "A", "Beta", "Alpha",
                            d2, 13, 11, "B", 7, 6, 6, 5),
        _regulation_map_row("m3", 0, "Bind", "A", "C", "Alpha", "Gamma",
                            d3, 13, 8, "A", 7, 6, 3, 5),
        _regulation_map_row("m4", 0, "Haven", "C", "B", "Gamma", "Beta",
                            d4, 13, 8, "C", 7, 6, 3, 5),
    ]
    maps_df = _maps_df(maps_rows)

    # m1: A wins Haven 13-8 (A margin +5); B mirrored.
    pms_rows = [
        {"match_id": "m1", "map_index": 0, "player_name": "pa1",
         "team_name": "Alpha", "rating": 1.10, "acs": 220.0,
         "first_kills": 11, "first_deaths": 10},
        {"match_id": "m1", "map_index": 0, "player_name": "pb1",
         "team_name": "Beta", "rating": 0.95, "acs": 180.0,
         "first_kills": 10, "first_deaths": 11},
        # m2: B wins Haven 13-11 (A margin -2); B mirrored.
        {"match_id": "m2", "map_index": 0, "player_name": "pb2",
         "team_name": "Beta", "rating": 1.05, "acs": 190.0,
         "first_kills": 12, "first_deaths": 9},
        {"match_id": "m2", "map_index": 0, "player_name": "pa2",
         "team_name": "Alpha", "rating": 1.08, "acs": 210.0,
         "first_kills": 9, "first_deaths": 12},
        # m3: A wins Bind 13-8 (A margin +5); C mirrored.
        {"match_id": "m3", "map_index": 0, "player_name": "pa3",
         "team_name": "Alpha", "rating": 1.15, "acs": 230.0,
         "first_kills": 8, "first_deaths": 7},
        {"match_id": "m3", "map_index": 0, "player_name": "pc1",
         "team_name": "Gamma", "rating": 0.90, "acs": 160.0,
         "first_kills": 7, "first_deaths": 8},
        # m4: C wins Haven 13-8 (C margin +5); B mirrored.
        {"match_id": "m4", "map_index": 0, "player_name": "pc2",
         "team_name": "Gamma", "rating": 0.98, "acs": 175.0,
         "first_kills": 10, "first_deaths": 6},
        {"match_id": "m4", "map_index": 0, "player_name": "pb3",
         "team_name": "Beta", "rating": 0.92, "acs": 170.0,
         "first_kills": 6, "first_deaths": 10},
    ]
    pms_df = _pms_df(pms_rows)

    rows_df = pd.DataFrame(
        [
            {"team1_id": "A", "team2_id": "B", "map_name": "Haven",
             "date": d1, "match_id": "m1"},
            # A never-played map for this pair (zero-history map priors).
            {"team1_id": "A", "team2_id": "B", "map_name": "Bind",
             "date": d1, "match_id": "m1"},
            {"team1_id": "B", "team2_id": "A", "map_name": "Haven",
             "date": d2, "match_id": "m2"},
            {"team1_id": "A", "team2_id": "C", "map_name": "Bind",
             "date": d3, "match_id": "m3"},
            {"team1_id": "C", "team2_id": "B", "map_name": "Haven",
             "date": d4, "match_id": "m4"},
        ]
    )
    return rows_df, matches_df, maps_df, pms_df


def test_build_feature_matrix_synthetic_bit_exact_parity():
    # build_feature_matrix must equal, element-for-element, a per-row
    # build_feature_vector loop over the same rows — per column and as
    # a whole matrix, with no tolerance (the correctness bar of task
    # 052's decision 4).
    rows_df, matches_df, maps_df, pms_df = _synthetic_league()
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
    got = _shared.build_feature_matrix(rows_df, matches_df, maps_df, pms_df)
    assert got.shape == expected.shape == (len(rows_df), len(_shared.FEATURE_NAMES))
    # Per-column assertions first (a single-column mismatch must be
    # immediately localised, not hidden inside one blanket comparison).
    for column_index, name in enumerate(_shared.FEATURE_NAMES):
        assert np.array_equal(
            got[:, column_index], expected[:, column_index], equal_nan=True
        ), f"column {name!r} (index {column_index}) differs from the single-row loop"
    assert np.array_equal(got, expected, equal_nan=True)
    assert got.dtype == np.float64


def test_region_matrix_matches_region_vector_synthetic():
    # The live m48_sep_wide model form has train/serve parity: the
    # batched 14-column region matrix equals a per-row
    # build_region_feature_vector loop through all columns (including
    # days_since_diff, which must be nonzero on at least one row).
    rows_df, matches_df, maps_df, pms_df = _synthetic_league()
    matches_df = matches_df.assign(region="EMEA")
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    names = list(_shared.region_feature_names(spec))
    gap_index = names.index("days_since_diff")
    expected = np.asarray(
        [
            _shared.build_region_feature_vector(
                row.team1_id,
                row.team2_id,
                row.map_name,
                row.date,
                matches_df,
                maps_df,
                pms_df,
                spec,
            )
            for row in rows_df.itertuples(index=False)
        ],
        dtype=float,
    )
    got = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec
    )
    assert got.shape == expected.shape == (len(rows_df), 14)
    assert np.array_equal(got[:, gap_index], expected[:, gap_index])
    assert np.allclose(got, expected, atol=1e-12, rtol=0)
    assert np.any(got[:, gap_index] != 0.0)


def test_offseason_cold_side_region_parity():
    # Off-season-like rows: two sides idle > 30 days (m5/m6) plus a
    # genuinely never-seen side (Z, a scheduled match so it grants no
    # history). The region matrix equals the per-row region vector on
    # all columns, and days_since_diff is 0.0 for those rows.
    rows_df, matches_df, maps_df, pms_df = _synthetic_league()
    d5 = "2026-03-15T10:00:00"
    d6 = "2026-04-20T10:00:00"
    d7 = "2026-05-01T10:00:00"
    extra_matches = pd.DataFrame(
        [
            {"match_id": "m5", "date": d5, "team1_id": "C",
             "team2_id": "A", "team1_name": "Gamma", "team2_name": "Alpha",
             "event_name": "Kickoff", "status": "completed"},
            {"match_id": "m6", "date": d6, "team1_id": "A",
             "team2_id": "B", "team1_name": "Alpha", "team2_name": "Beta",
             "event_name": "Kickoff", "status": "completed"},
            {"match_id": "m7", "date": d7, "team1_id": "Z",
             "team2_id": "A", "team1_name": "Zeta", "team2_name": "Alpha",
             "event_name": "Kickoff", "status": "scheduled"},
        ]
    )
    matches_df = pd.concat([matches_df, extra_matches], ignore_index=True)
    extra_maps = pd.DataFrame(
        [
            _regulation_map_row("m5", 0, "Haven", "C", "A", "Gamma",
                                "Alpha", d5, 13, 8, "C", 7, 6, 3, 5),
            _regulation_map_row("m6", 0, "Haven", "A", "B", "Alpha",
                                "Beta", d6, 13, 8, "A", 7, 6, 3, 5),
        ]
    )
    maps_df = pd.concat([maps_df, extra_maps], ignore_index=True)
    extra_pms = pd.DataFrame(
        [
            {"match_id": "m5", "map_index": 0, "player_name": "pc1",
             "team_name": "Gamma", "rating": 1.0, "acs": 200.0,
             "first_kills": 10, "first_deaths": 8},
            {"match_id": "m5", "map_index": 0, "player_name": "pa1",
             "team_name": "Alpha", "rating": 1.0, "acs": 190.0,
             "first_kills": 8, "first_deaths": 10},
            {"match_id": "m6", "map_index": 0, "player_name": "pa1",
             "team_name": "Alpha", "rating": 1.0, "acs": 200.0,
             "first_kills": 10, "first_deaths": 9},
            {"match_id": "m6", "map_index": 0, "player_name": "pb1",
             "team_name": "Beta", "rating": 1.0, "acs": 190.0,
             "first_kills": 9, "first_deaths": 10},
        ]
    )
    pms_df = pd.concat([pms_df, extra_pms], ignore_index=True)
    matches_df = matches_df.assign(region="EMEA")
    rows_df = pd.DataFrame(
        [
            {"team1_id": "C", "team2_id": "A", "map_name": "Haven",
             "date": d5, "match_id": "m5"},
            {"team1_id": "A", "team2_id": "B", "map_name": "Haven",
             "date": d6, "match_id": "m6"},
            {"team1_id": "Z", "team2_id": "A", "map_name": "Haven",
             "date": d7, "match_id": "m7"},
        ]
    )
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    names = list(_shared.region_feature_names(spec))
    gap_index = names.index("days_since_diff")
    expected = np.asarray(
        [
            _shared.build_region_feature_vector(
                row.team1_id, row.team2_id, row.map_name, row.date,
                matches_df, maps_df, pms_df, spec,
            )
            for row in rows_df.itertuples(index=False)
        ],
        dtype=float,
    )
    got = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec
    )
    assert np.array_equal(got, expected)
    assert np.all(got[:, gap_index] == 0.0)


def test_build_feature_matrix_requires_match_id_on_rows():
    # rows_df must carry match_id (the batched contract — event stage
    # resolves by match_id, not by (team1, team2, date) re-resolution);
    # its absence is a KeyError naming the column.
    rows_df, matches_df, maps_df, pms_df = _synthetic_league()
    stripped = rows_df.drop(columns=["match_id"])
    with pytest.raises(KeyError, match="match_id"):
        _shared.build_feature_matrix(stripped, matches_df, maps_df, pms_df)


@pytest.mark.slow
@pytest.mark.skipif(
    not _real_v1_available(),
    reason="materialised v1 dataset not present (run materialize.py first)",
)
def test_batched_matches_single_row_on_real_v1_train_split(
    real_v1_train_design_matrix,
):
    # The checkpoint-11 gate: on the real v1 train split (whose ground
    # truth X was built by looping build_feature_vector), the batched
    # matrix must match X element-for-element in every FEATURE_NAMES
    # column. One flagged risk (map_round_margin_variance's two-pass
    # np.var) is handled by the exact-order recipe in
    # features/closeness.batched_map_round_margin_variance, which feeds
    # np.var the literal same values in the literal same order the
    # single-row path assembles — verified empirically across all train
    # cutoffs and map names, so no tolerance fallback is needed for any
    # column.
    X, _y_ordinal, train_rows, matches_df, maps_df, player_map_stats_df = (
        real_v1_train_design_matrix
    )
    rows = train_rows[
        ["team1_id", "team2_id", "map_name", "date", "match_id"]
    ].copy()
    got = _shared.build_feature_matrix(rows, matches_df, maps_df, player_map_stats_df)
    assert got.shape == X.shape == (len(train_rows), len(_shared.FEATURE_NAMES))
    for column_index, name in enumerate(_shared.FEATURE_NAMES):
        assert np.array_equal(
            got[:, column_index], X[:, column_index]
        ), (
            f"batched column {name!r} (index {column_index}) differs from the "
            "per-row ground truth on real v1"
        )


def _cross_region_league():
    """Build the synthetic league with two league regions and a C-D match.

    Extends :func:`_synthetic_league` with region labels (m1/m2 EMEA,
    m3/m4 international, plus a new Americas match m5 between ``C`` and
    ``D``) so ``team_league_regions`` knows two regions and the
    cross-region map table is non-empty (m3 and m4).

    Returns:
        A ``(rows_df, matches_df, maps_df, pms_df)`` 4-tuple; the
        matches table carries a ``region`` column.

    Raises:
        Nothing.
    """
    rows_df, matches_df, maps_df, pms_df = _synthetic_league()
    d5 = "2026-01-09T10:00:00"
    extra_match = {
        "match_id": "m5",
        "date": d5,
        "team1_id": "C",
        "team2_id": "D",
        "team1_name": "Gamma",
        "team2_name": "Delta",
        "event_name": "VCT 2026: Americas Stage 1",
        "status": "completed",
    }
    matches_df = pd.concat(
        [matches_df, _matches_df([extra_match])], ignore_index=True
    )
    extra_map = _regulation_map_row(
        "m5", 0, "Haven", "C", "D", "Gamma", "Delta", d5,
        13, 8, "C", 7, 6, 3, 5,
    )
    maps_df = pd.concat(
        [maps_df, _maps_df([extra_map])], ignore_index=True
    )
    extra_pms = [
        {"match_id": "m5", "map_index": 0, "player_name": "pc3",
         "team_name": "Gamma", "rating": 1.0, "acs": 200.0,
         "first_kills": 8, "first_deaths": 8},
        {"match_id": "m5", "map_index": 0, "player_name": "pd1",
         "team_name": "Delta", "rating": 1.0, "acs": 200.0,
         "first_kills": 8, "first_deaths": 8},
    ]
    pms_df = pd.concat(
        [pms_df, _pms_df(extra_pms)], ignore_index=True
    )
    region_by_match = {
        "m1": "emea",
        "m2": "emea",
        "m3": "international",
        "m4": "international",
        "m5": "americas",
    }
    matches_df = matches_df.assign(
        region=matches_df["match_id"].map(region_by_match)
    )
    return rows_df, matches_df, maps_df, pms_df


def test_initial_ratings_none_and_empty_unchanged():
    # None and {} must reproduce the default matrices exactly for both
    # build_feature_matrix and build_region_feature_matrix.
    rows_df, matches_df, maps_df, pms_df = _cross_region_league()
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    base = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=0.0,
    )
    for mapping in (None, {}):
        got = _shared.build_feature_matrix(
            rows_df, matches_df, maps_df, pms_df,
            region_offset_prior_sd=0.0,
            initial_ratings=mapping,
        )
        assert np.array_equal(got, base)
    base_region = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec
    )
    for mapping in (None, {}):
        got_region = _shared.build_region_feature_matrix(
            rows_df, matches_df, maps_df, pms_df, spec,
            initial_ratings=mapping,
        )
        assert np.array_equal(got_region, base_region)


def test_initial_ratings_changes_only_elo_columns():
    # With a prior for key C (first appearing at m3 / d3), only
    # elo_differential and region_strength_diff may change, and every
    # row dated before d3 must be bit-identical across all columns.
    # The pre-C1 prior-only path is pinned with cold_impute_policy=None
    # (the live default adds the six imputed columns; task 160).
    rows_df, matches_df, maps_df, pms_df = _cross_region_league()
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    mapping = {"C": 1700.0}
    flat = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec,
        cold_impute_policy=None,
    )
    prior = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec,
        initial_ratings=mapping,
        cold_impute_policy=None,
    )
    names = list(_shared.region_feature_names(spec))
    elo_index = names.index("elo_differential")
    rsd_index = names.index(_shared.REGION_STRENGTH_FEATURE)
    for column_index, name in enumerate(names):
        if column_index in (elo_index, rsd_index):
            continue
        assert np.array_equal(
            prior[:, column_index], flat[:, column_index]
        ), f"column {name!r} must not change with a prior"
    assert not np.array_equal(prior[:, elo_index], flat[:, elo_index])
    assert not np.array_equal(prior[:, rsd_index], flat[:, rsd_index])
    early = rows_df["date"].to_numpy() < "2026-01-03T10:00:00"
    assert int(early.sum()) == 2
    assert np.array_equal(prior[early], flat[early])


def test_initial_ratings_requires_zero_fold_prior_sd():
    # A non-empty mapping combined with a non-zero fold prior SD is a
    # hard ValueError in build_feature_matrix and the region wrapper;
    # an empty mapping is allowed.
    rows_df, matches_df, maps_df, pms_df = _cross_region_league()
    with pytest.raises(ValueError, match="initial_ratings requires"):
        _shared.build_feature_matrix(
            rows_df, matches_df, maps_df, pms_df,
            region_offset_prior_sd=50.0,
            initial_ratings={"C": 1700.0},
        )
    spec = _shared.M48_FEATURE_SPECS["m48_both"]
    with pytest.raises(ValueError, match="initial_ratings requires"):
        _shared.build_region_feature_matrix(
            rows_df, matches_df, maps_df, pms_df, spec,
            initial_ratings={"C": 1700.0},
        )
    empty = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=50.0,
        initial_ratings={},
    )
    assert empty.shape == (len(rows_df), len(_shared.FEATURE_NAMES))


def test_vector_path_initial_ratings_none_and_empty_unchanged():
    # D3: None and {} give exactly equal vectors and cache keys on
    # both the map and region vector paths.
    rows_df, matches_df, maps_df, pms_df = _cross_region_league()
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    row = rows_df.iloc[2]
    base_vec = _shared.build_feature_vector(
        row.team1_id, row.team2_id, row.map_name, row.date,
        matches_df, maps_df, pms_df, region_offset_prior_sd=0.0,
    )
    base_region = _shared.build_region_feature_vector(
        row.team1_id, row.team2_id, row.map_name, row.date,
        matches_df, maps_df, pms_df, spec,
    )
    for mapping in (None, {}):
        vec = _shared.build_feature_vector(
            row.team1_id, row.team2_id, row.map_name, row.date,
            matches_df, maps_df, pms_df, region_offset_prior_sd=0.0,
            initial_ratings=mapping,
        )
        region = _shared.build_region_feature_vector(
            row.team1_id, row.team2_id, row.map_name, row.date,
            matches_df, maps_df, pms_df, spec,
            initial_ratings=mapping,
        )
        assert np.array_equal(vec, base_vec)
        assert np.array_equal(region, base_region)
    assert _shared._initial_ratings_cache_key(None) is None
    assert _shared._initial_ratings_cache_key({}) is None
    assert _shared._initial_ratings_cache_key({"b": 2.0, "a": 1.0}) == (
        ("a", 1.0), ("b", 2.0)
    )


def test_vector_path_mapping_changes_only_elo_columns():
    # D3: a non-empty mapping changes elo_differential on the map
    # vector and both elo_differential and region_strength_diff on the
    # region vector; other columns stay bit-identical.
    rows_df, matches_df, maps_df, pms_df = _cross_region_league()
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    mapping = {"C": 1700.0}
    row = rows_df.iloc[3]
    flat = _shared.build_feature_vector(
        row.team1_id, row.team2_id, row.map_name, row.date,
        matches_df, maps_df, pms_df, region_offset_prior_sd=0.0,
        cold_impute_policy=None,
    )
    prior = _shared.build_feature_vector(
        row.team1_id, row.team2_id, row.map_name, row.date,
        matches_df, maps_df, pms_df, region_offset_prior_sd=0.0,
        initial_ratings=mapping,
        cold_impute_policy=None,
    )
    elo_index = list(_shared.FEATURE_NAMES).index("elo_differential")
    assert prior[elo_index] != flat[elo_index]
    for index in range(len(flat)):
        if index != elo_index:
            assert prior[index] == flat[index]
    later = rows_df.iloc[4]
    names = list(_shared.region_feature_names(spec))
    flat_region = _shared.build_region_feature_vector(
        later.team1_id, later.team2_id, later.map_name, later.date,
        matches_df, maps_df, pms_df, spec,
        cold_impute_policy=None,
    )
    prior_region = _shared.build_region_feature_vector(
        later.team1_id, later.team2_id, later.map_name, later.date,
        matches_df, maps_df, pms_df, spec,
        initial_ratings=mapping,
        cold_impute_policy=None,
    )
    assert prior_region[names.index("elo_differential")] != (
        flat_region[names.index("elo_differential")]
    )
    assert prior_region[names.index(_shared.REGION_STRENGTH_FEATURE)] != (
        flat_region[names.index(_shared.REGION_STRENGTH_FEATURE)]
    )
    elo_pos = names.index("elo_differential")
    rsd_pos = names.index(_shared.REGION_STRENGTH_FEATURE)
    for index in range(len(flat_region)):
        if index in (elo_pos, rsd_pos):
            continue
        assert prior_region[index] == flat_region[index]


def test_vector_cache_distinguishes_mappings_within_scope():
    # D3: inside one feature-vector cache scope, two different
    # mappings are distinct cache entries, while None and {} share
    # one.
    rows_df, matches_df, maps_df, pms_df = _cross_region_league()
    row = rows_df.iloc[3]
    args = (
        row.team1_id, row.team2_id, row.map_name, row.date,
        matches_df, maps_df, pms_df,
    )
    with _shared.feature_vector_cache_scope():
        first = _shared.build_feature_vector(
            *args, region_offset_prior_sd=0.0,
            initial_ratings={"C": 1700.0},
        )
        second = _shared.build_feature_vector(
            *args, region_offset_prior_sd=0.0,
            initial_ratings={"C": 1900.0},
        )
        none_vec = _shared.build_feature_vector(
            *args, region_offset_prior_sd=0.0
        )
        empty_vec = _shared.build_feature_vector(
            *args, region_offset_prior_sd=0.0, initial_ratings={}
        )
    assert not np.array_equal(first, second)
    assert np.array_equal(none_vec, empty_vec)
    assert not np.array_equal(first, none_vec)


def test_vector_path_guard_raises_for_nonzero_fold_sd():
    # D3: the non-empty-mapping guard mirrors build_feature_matrix on
    # both the map and region vector paths.
    rows_df, matches_df, maps_df, pms_df = _cross_region_league()
    row = rows_df.iloc[2]
    with pytest.raises(ValueError, match="initial_ratings requires"):
        _shared.build_feature_vector(
            row.team1_id, row.team2_id, row.map_name, row.date,
            matches_df, maps_df, pms_df,
            region_offset_prior_sd=50.0,
            initial_ratings={"C": 1700.0},
        )
    spec = _shared.M48_FEATURE_SPECS["m48_both"]
    with pytest.raises(ValueError, match="initial_ratings requires"):
        _shared.build_region_feature_vector(
            row.team1_id, row.team2_id, row.map_name, row.date,
            matches_df, maps_df, pms_df, spec,
            initial_ratings={"C": 1700.0},
        )
    empty = _shared.build_feature_vector(
        row.team1_id, row.team2_id, row.map_name, row.date,
        matches_df, maps_df, pms_df,
        region_offset_prior_sd=50.0, initial_ratings={},
    )
    assert len(empty) == len(_shared.FEATURE_NAMES)


def test_region_vector_equals_matrix_with_initial_ratings():
    # D3: with a mapping, every row and every column of the batched
    # region matrix equals the per-row region vector builder exactly.
    rows_df, matches_df, maps_df, pms_df = _cross_region_league()
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    mapping = {"C": 1700.0}
    got = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec,
        initial_ratings=mapping,
    )
    expected = np.asarray(
        [
            _shared.build_region_feature_vector(
                row.team1_id, row.team2_id, row.map_name, row.date,
                matches_df, maps_df, pms_df, spec,
                initial_ratings=mapping,
            )
            for row in rows_df.itertuples(index=False)
        ],
        dtype=float,
    )
    assert got.shape == expected.shape
    names = list(_shared.region_feature_names(spec))
    for column_index, name in enumerate(names):
        assert np.array_equal(
            got[:, column_index], expected[:, column_index]
        ), f"column {name!r} differs"


def test_season_policy_none_and_identity_byte_identical():
    # None and SeasonPolicy() must give byte-identical base and region
    # matrices on the existing synthetic fixtures.
    for builder in (_synthetic_league, _cross_region_league):
        rows_df, matches_df, maps_df, pms_df = builder()
        spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
        base = _shared.build_feature_matrix(
            rows_df, matches_df, maps_df, pms_df,
            region_offset_prior_sd=0.0,
        )
        ident = _shared.build_feature_matrix(
            rows_df, matches_df, maps_df, pms_df,
            region_offset_prior_sd=0.0,
            season_policy=elo.SeasonPolicy(),
        )
        assert ident.tobytes() == base.tobytes()
        base_region = _shared.build_region_feature_matrix(
            rows_df, matches_df, maps_df, pms_df, spec
        )
        ident_region = _shared.build_region_feature_matrix(
            rows_df, matches_df, maps_df, pms_df, spec,
            season_policy=elo.SeasonPolicy(),
        )
        assert ident_region.tobytes() == base_region.tobytes()


def test_season_policy_changes_only_elo_columns():
    # A non-identity policy changes only elo_differential and
    # region_strength_diff; the other 12 region-matrix columns stay
    # bit-identical.
    rows_df, matches_df, maps_df, pms_df = _cross_region_league()
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    policy = elo.SeasonPolicy(
        boost_k_multiplier=2.0, boost_maps=6
    )
    flat = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec
    )
    policy_matrix = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec,
        season_policy=policy,
    )
    names = list(_shared.region_feature_names(spec))
    elo_index = names.index("elo_differential")
    rsd_index = names.index(_shared.REGION_STRENGTH_FEATURE)
    for column_index, name in enumerate(names):
        if column_index in (elo_index, rsd_index):
            continue
        assert np.array_equal(
            policy_matrix[:, column_index], flat[:, column_index]
        ), f"column {name!r} must not change with a season policy"
    assert not np.array_equal(
        policy_matrix[:, elo_index], flat[:, elo_index]
    )
    assert not np.array_equal(
        policy_matrix[:, rsd_index], flat[:, rsd_index]
    )


def test_season_policy_requires_zero_fold_prior_sd():
    # Any non-None policy (including the identity) with a non-zero
    # region prior SD is a hard ValueError in both builders.
    rows_df, matches_df, maps_df, pms_df = _cross_region_league()
    policy = elo.SeasonPolicy()
    with pytest.raises(ValueError, match="season_policy requires"):
        _shared.build_feature_matrix(
            rows_df, matches_df, maps_df, pms_df,
            region_offset_prior_sd=50.0,
            season_policy=policy,
        )
    spec = _shared.M48_FEATURE_SPECS["m48_both"]
    with pytest.raises(ValueError, match="season_policy requires"):
        _shared.build_region_feature_matrix(
            rows_df, matches_df, maps_df, pms_df, spec,
            season_policy=policy,
        )
    with pytest.raises(ValueError):
        _shared.build_feature_matrix(
            rows_df, matches_df, maps_df, pms_df,
            region_offset_prior_sd=0.0,
            season_policy="r50",
        )


def test_map_scope_policy_none_and_identity_byte_identical():
    # None and the identity policy (lambda 1) give byte-identical base
    # and region matrices on the existing synthetic fixtures.
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    for builder in (_synthetic_league, _cross_region_league):
        rows_df, matches_df, maps_df, pms_df = builder()
        base = _shared.build_feature_matrix(
            rows_df, matches_df, maps_df, pms_df,
            region_offset_prior_sd=0.0,
        )
        none_base = _shared.build_feature_matrix(
            rows_df, matches_df, maps_df, pms_df,
            region_offset_prior_sd=0.0,
            map_scope_policy=None,
        )
        assert none_base.tobytes() == base.tobytes()
        base_region = _shared.build_region_feature_matrix(
            rows_df, matches_df, maps_df, pms_df, spec
        )
        none_region = _shared.build_region_feature_matrix(
            rows_df, matches_df, maps_df, pms_df, spec,
            map_scope_policy=None,
        )
        assert none_region.tobytes() == base_region.tobytes()
        for scope in ("era", "stint"):
            policy = MapScopePolicy(scope, 1.0)
            ident_base = _shared.build_feature_matrix(
                rows_df, matches_df, maps_df, pms_df,
                region_offset_prior_sd=0.0,
                map_scope_policy=policy,
            )
            assert ident_base.tobytes() == base.tobytes()
            ident_region = _shared.build_region_feature_matrix(
                rows_df, matches_df, maps_df, pms_df, spec,
                map_scope_policy=policy,
            )
            assert ident_region.tobytes() == base_region.tobytes()


def _era_boundary_league():
    """Build a small league with events across a map-pool era change.

    Args:
        Nothing.

    Returns:
        A ``(rows_df, matches_df, maps_df, pms_df)`` tuple where team A
        has a Sunset event in the 2025-offseason era and the row table
        queries Sunset in the 2026-s1-pre era (a different era and an
        out-of-pool query), so a non-identity map scope changes column
        0.

    Raises:
        Nothing.
    """
    rows_df, matches_df, maps_df, pms_df = _synthetic_league()
    new_dates = {
        "m1": "2025-12-01T10:00:00",
        "m2": "2025-12-03T10:00:00",
        "m3": "2026-01-15T10:00:00",
        "m4": "2026-01-17T10:00:00",
    }
    matches_df = matches_df.copy()
    matches_df["date"] = matches_df["match_id"].map(new_dates)
    rows_df = rows_df.copy()
    rows_df["date"] = rows_df["match_id"].map(new_dates)
    maps_df = maps_df.copy()
    maps_df.loc[maps_df["match_id"] == "m1", "map_name"] = "Sunset"
    extra = pd.DataFrame(
        [
            {
                "team1_id": "A",
                "team2_id": "C",
                "map_name": "Sunset",
                "date": new_dates["m3"],
                "match_id": "m3",
            }
        ]
    )
    rows_df = pd.concat([rows_df, extra], ignore_index=True)
    return rows_df, matches_df, maps_df, pms_df


def test_map_scope_policy_changes_only_column_zero():
    # A non-identity policy changes only map_win_rate_diff (column 0);
    # every other base and region column stays byte-identical.
    rows_df, matches_df, maps_df, pms_df = _era_boundary_league()
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    base = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=0.0,
    )
    base_region = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec
    )
    names = list(_shared.region_feature_names(spec))
    for scope in ("era", "stint"):
        policy = MapScopePolicy(scope, 0.5)
        got = _shared.build_feature_matrix(
            rows_df, matches_df, maps_df, pms_df,
            region_offset_prior_sd=0.0,
            map_scope_policy=policy,
        )
        assert got[:, 1:].tobytes() == base[:, 1:].tobytes()
        assert got[:, 0].tobytes() != base[:, 0].tobytes()
        got_region = _shared.build_region_feature_matrix(
            rows_df, matches_df, maps_df, pms_df, spec,
            map_scope_policy=policy,
        )
        for index, name in enumerate(names):
            if index == 0:
                assert (
                    got_region[:, index].tobytes()
                    != base_region[:, index].tobytes()
                )
                continue
            assert got_region[:, index].tobytes() == (
                base_region[:, index].tobytes()
            ), f"column {name!r} must not change with map scope"


def test_map_scope_policy_invalid_policy_raises():
    # A non-MapScopePolicy value is rejected by both builders.
    rows_df, matches_df, maps_df, pms_df = _cross_region_league()
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    with pytest.raises(ValueError):
        _shared.build_feature_matrix(
            rows_df, matches_df, maps_df, pms_df,
            region_offset_prior_sd=0.0,
            map_scope_policy={"scope": "era"},
        )
    with pytest.raises(ValueError):
        _shared.build_region_feature_matrix(
            rows_df, matches_df, maps_df, pms_df, spec,
            map_scope_policy="era",
        )


def _roster_churn_league():
    """Build a synthetic league with seasons and valid 5-player rosters.

    Takes the existing four-match synthetic league, moves ``m1``/``m2``
    into 2025 and ``m3``/``m4`` into 2026, and expands every side's
    player rows to five distinct ``player_id`` values. Alpha's ``m3``
    roster retains four of its ``m2`` players, so a churn policy gives
    a non-zero column 9 while every other feature column stays intact.

    Args:
        Nothing.

    Returns:
        A ``(rows_df, matches_df, maps_df, pms_df)`` tuple with a
        ``season`` column on ``matches_df`` and ``player_id`` on
        ``pms_df``.

    Raises:
        Nothing.
    """
    rows_df, matches_df, maps_df, pms_df = _synthetic_league()
    dates = {
        "m1": "2025-12-01T10:00:00",
        "m2": "2025-12-03T10:00:00",
        "m3": "2026-01-05T10:00:00",
        "m4": "2026-01-07T10:00:00",
    }
    seasons = {"m1": 2025, "m2": 2025, "m3": 2026, "m4": 2026}
    matches_df = matches_df.copy()
    matches_df["date"] = matches_df["match_id"].map(dates)
    matches_df["season"] = matches_df["match_id"].map(seasons)
    rows_df = rows_df.copy()
    rows_df["date"] = rows_df["match_id"].map(dates)
    rosters = {
        ("m1", "Alpha"): ["a1", "a2", "a3", "a4", "a5"],
        ("m1", "Beta"): ["b1", "b2", "b3", "b4", "b5"],
        ("m2", "Beta"): ["b1", "b2", "b3", "b4", "b5"],
        ("m2", "Alpha"): ["a1", "a2", "a3", "a4", "a5"],
        ("m3", "Alpha"): ["a1", "a2", "a3", "a4", "a6"],
        ("m3", "Gamma"): ["g1", "g2", "g3", "g4", "g5"],
        ("m4", "Gamma"): ["g1", "g2", "g3", "g4", "g5"],
        ("m4", "Beta"): ["b1", "b2", "b3", "b4", "b5"],
    }
    expanded = []
    for row in pms_df.to_dict("records"):
        roster = rosters[(row["match_id"], row["team_name"])]
        for k, player_id in enumerate(roster):
            copy = dict(row)
            copy["player_id"] = player_id
            copy["player_name"] = f"{row['player_name']}_{k}"
            if k > 0:
                copy["first_kills"] = 0
                copy["first_deaths"] = 0
            expanded.append(copy)
    pms_df = _pms_df(expanded).assign(
        player_id=[item["player_id"] for item in expanded]
    )
    return rows_df, matches_df, maps_df, pms_df


def test_roster_churn_policy_none_and_only_column_nine_changes():
    # None is byte-identical to no keyword for base and region matrices;
    # a policy changes only roster_decay_diff (column 9); an invalid
    # policy raises ValueError in both builders.
    rows_df, matches_df, maps_df, pms_df = _roster_churn_league()
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    base = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=0.0,
    )
    none_base = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=0.0,
        roster_churn_policy=None,
    )
    assert none_base.tobytes() == base.tobytes()
    base_region = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec
    )
    none_region = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec,
        roster_churn_policy=None,
    )
    assert none_region.tobytes() == base_region.tobytes()
    policy = RosterChurnPolicy(30.0)
    got = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=0.0,
        roster_churn_policy=policy,
    )
    assert got[:, 9].tobytes() != base[:, 9].tobytes()
    assert got[:, :9].tobytes() == base[:, :9].tobytes()
    assert got[:, 10:].tobytes() == base[:, 10:].tobytes()
    got_region = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec,
        roster_churn_policy=policy,
    )
    names = list(_shared.region_feature_names(spec))
    assert names.index("roster_decay_diff") == 9
    for index, name in enumerate(names):
        if index == 9:
            assert (
                got_region[:, index].tobytes()
                != base_region[:, index].tobytes()
            )
            continue
        assert got_region[:, index].tobytes() == (
            base_region[:, index].tobytes()
        ), f"column {name!r} must not change with roster churn"
    with pytest.raises(ValueError):
        _shared.build_feature_matrix(
            rows_df, matches_df, maps_df, pms_df,
            region_offset_prior_sd=0.0,
            roster_churn_policy={"half_life_days": 30.0},
        )
    with pytest.raises(ValueError):
        _shared.build_region_feature_matrix(
            rows_df, matches_df, maps_df, pms_df, spec,
            roster_churn_policy="churn",
        )


def _churn_elo_league():
    """Build a synthetic two-region, two-season churn-Elo league.

    Takes the cross-region synthetic league, moves ``m1``/``m2`` into
    2024 and ``m3``/``m4``/``m5`` into 2025, and expands every side's
    player rows to five distinct ``player_id`` values. Alpha retains
    four of its ``m2`` players at its 2025 opener ``m3``, so a
    churn-Elo policy changes column 1 and the cross-region column 13
    while every other column stays intact.

    Args:
        Nothing.

    Returns:
        A ``(rows_df, matches_df, maps_df, pms_df)`` tuple with a
        ``season`` column on ``matches_df`` and ``player_id`` on
        ``pms_df``.

    Raises:
        Nothing.
    """
    rows_df, matches_df, maps_df, pms_df = _cross_region_league()
    dates = {
        "m1": "2024-12-01T10:00:00",
        "m2": "2024-12-03T10:00:00",
        "m3": "2025-01-05T10:00:00",
        "m4": "2025-01-07T10:00:00",
        "m5": "2025-01-09T10:00:00",
    }
    seasons = {
        "m1": 2024,
        "m2": 2024,
        "m3": 2025,
        "m4": 2025,
        "m5": 2025,
    }
    matches_df = matches_df.copy()
    matches_df["date"] = matches_df["match_id"].map(dates)
    matches_df["season"] = matches_df["match_id"].map(seasons)
    rows_df = rows_df.copy()
    rows_df["date"] = rows_df["match_id"].map(dates)
    rosters = {
        ("m1", "Alpha"): ["a1", "a2", "a3", "a4", "a5"],
        ("m1", "Beta"): ["b1", "b2", "b3", "b4", "b5"],
        ("m2", "Beta"): ["b1", "b2", "b3", "b4", "b5"],
        ("m2", "Alpha"): ["a1", "a2", "a3", "a4", "a5"],
        ("m3", "Alpha"): ["a1", "a2", "a3", "a4", "a6"],
        ("m3", "Gamma"): ["c1", "c2", "c3", "c4", "c5"],
        ("m4", "Gamma"): ["c1", "c2", "c3", "c4", "c5"],
        ("m4", "Beta"): ["b1", "b2", "b3", "b4", "b5"],
        ("m5", "Gamma"): ["c1", "c2", "c3", "c4", "c5"],
        ("m5", "Delta"): ["d1", "d2", "d3", "d4", "d5"],
    }
    expanded = []
    for row in pms_df.to_dict("records"):
        roster = rosters[(row["match_id"], row["team_name"])]
        for index, player_id in enumerate(roster):
            copy = dict(row)
            copy["player_id"] = player_id
            copy["player_name"] = (
                f"{row['player_name']}_{index}"
            )
            if index > 0:
                copy["first_kills"] = 0
                copy["first_deaths"] = 0
            expanded.append(copy)
    pms_df = _pms_df(expanded).assign(
        player_id=[item["player_id"] for item in expanded]
    )
    return rows_df, matches_df, maps_df, pms_df


def test_churn_elo_policy_none_only_elo_columns_and_errors():
    # None is byte-identical to no keyword for base and region
    # matrices; a policy changes only columns 1 and 13 (both change);
    # a non-policy object raises ValueError in both builders.
    rows_df, matches_df, maps_df, pms_df = _churn_elo_league()
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    base = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=0.0,
    )
    none_base = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=0.0,
        churn_elo_policy=None,
    )
    assert none_base.tobytes() == base.tobytes()
    base_region = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec
    )
    none_region = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec,
        churn_elo_policy=None,
    )
    assert none_region.tobytes() == base_region.tobytes()
    policy = ChurnEloPolicy(0.5)
    got = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=0.0,
        churn_elo_policy=policy,
    )
    assert got[:, 1].tobytes() != base[:, 1].tobytes()
    for index in range(base.shape[1]):
        if index == 1:
            continue
        assert got[:, index].tobytes() == base[:, index].tobytes()
    got_region = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec,
        churn_elo_policy=policy,
    )
    names = list(_shared.region_feature_names(spec))
    elo_index = names.index("elo_differential")
    rsd_index = names.index(_shared.REGION_STRENGTH_FEATURE)
    for index, name in enumerate(names):
        if index in (elo_index, rsd_index):
            assert (
                got_region[:, index].tobytes()
                != base_region[:, index].tobytes()
            ), f"column {name!r} must change with churn"
            continue
        assert got_region[:, index].tobytes() == (
            base_region[:, index].tobytes()
        ), f"column {name!r} must not change with churn"
    for bad in ("churn", {"rho": 0.5}):
        with pytest.raises(ValueError):
            _shared.build_feature_matrix(
                rows_df, matches_df, maps_df, pms_df,
                region_offset_prior_sd=0.0,
                churn_elo_policy=bad,
            )
        with pytest.raises(ValueError):
            _shared.build_region_feature_matrix(
                rows_df, matches_df, maps_df, pms_df, spec,
                churn_elo_policy=bad,
            )


def _player_continuity_league():
    """Build a synthetic league where the continuity columns change.

    Takes the era-boundary synthetic league and expands every side's
    player rows to five distinct ``player_id`` values with per-index
    distinct stats, replacing one Alpha player (a5 -> rookie a6) from
    ``m2`` so the player-level mean differs from the team-level mean
    while a non-identity map scope still changes column 0.

    Args:
        Nothing.

    Returns:
        A ``(rows_df, matches_df, maps_df, pms_df)`` tuple with
        ``player_id`` on ``pms_df``.

    Raises:
        Nothing.
    """
    rows_df, matches_df, maps_df, pms_df = _era_boundary_league()
    rosters = {
        ("m1", "Alpha"): ["a1", "a2", "a3", "a4", "a5"],
        ("m1", "Beta"): ["b1", "b2", "b3", "b4", "b5"],
        ("m2", "Beta"): ["b1", "b2", "b3", "b4", "b5"],
        ("m2", "Alpha"): ["a1", "a2", "a3", "a4", "a6"],
        ("m3", "Alpha"): ["a1", "a2", "a3", "a4", "a6"],
        ("m3", "Gamma"): ["g1", "g2", "g3", "g4", "g5"],
        ("m4", "Gamma"): ["g1", "g2", "g3", "g4", "g5"],
        ("m4", "Beta"): ["b1", "b2", "b3", "b4", "b5"],
    }
    expanded = []
    for row in pms_df.to_dict("records"):
        roster = rosters[(row["match_id"], row["team_name"])]
        base_acs = float(row["acs"])
        base_rating = float(row["rating"])
        for index, player_id in enumerate(roster):
            copy = dict(row)
            copy["player_id"] = player_id
            copy["player_name"] = f"{row['player_name']}_{index}"
            copy["acs"] = base_acs + 10.0 * index
            copy["rating"] = base_rating + 0.02 * index
            if index > 0:
                copy["first_kills"] = 0
                copy["first_deaths"] = 0
            expanded.append(copy)
    pms_df = _pms_df(expanded).assign(
        player_id=[item["player_id"] for item in expanded]
    )
    return rows_df, matches_df, maps_df, pms_df


def test_player_continuity_policy_none_columns_and_errors():
    # None is byte-identical to no keyword for base and region
    # matrices; a policy changes only columns 4 and 5 (both change);
    # combined with map_scope_policy exactly columns 0, 4 and 5 change
    # vs None; a non-policy object raises ValueError in both builders.
    rows_df, matches_df, maps_df, pms_df = (
        _player_continuity_league()
    )
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    base = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=0.0,
    )
    none_base = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=0.0,
        player_continuity_policy=None,
    )
    assert none_base.tobytes() == base.tobytes()
    base_region = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec
    )
    none_region = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec,
        player_continuity_policy=None,
    )
    assert none_region.tobytes() == base_region.tobytes()
    policy = PlayerContinuityPolicy("all", "own_match")
    got = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=0.0,
        player_continuity_policy=policy,
    )
    assert got[:, 4].tobytes() != base[:, 4].tobytes()
    assert got[:, 5].tobytes() != base[:, 5].tobytes()
    for index in range(base.shape[1]):
        if index in (4, 5):
            continue
        assert got[:, index].tobytes() == base[:, index].tobytes()
    got_region = _shared.build_region_feature_matrix(
        rows_df, matches_df, maps_df, pms_df, spec,
        player_continuity_policy=policy,
    )
    names = list(_shared.region_feature_names(spec))
    assert names.index("acs_form_diff") == 4
    assert names.index("rating_form_diff") == 5
    for index, name in enumerate(names):
        if index in (4, 5):
            assert (
                got_region[:, index].tobytes()
                != base_region[:, index].tobytes()
            )
            continue
        assert got_region[:, index].tobytes() == (
            base_region[:, index].tobytes()
        ), f"column {name!r} must not change with continuity"
    combined = _shared.build_feature_matrix(
        rows_df, matches_df, maps_df, pms_df,
        region_offset_prior_sd=0.0,
        map_scope_policy=MapScopePolicy("era", 0.5),
        player_continuity_policy=policy,
    )
    assert combined[:, 0].tobytes() != base[:, 0].tobytes()
    for index in range(base.shape[1]):
        if index in (0, 4, 5):
            if index == 0:
                continue
            assert combined[:, index].tobytes() != (
                base[:, index].tobytes()
            )
            continue
        assert combined[:, index].tobytes() == base[:, index].tobytes()
    for bad in ({"scope": "all"}, "all", 3):
        with pytest.raises(ValueError):
            _shared.build_feature_matrix(
                rows_df, matches_df, maps_df, pms_df,
                region_offset_prior_sd=0.0,
                player_continuity_policy=bad,
            )
        with pytest.raises(ValueError):
            _shared.build_region_feature_matrix(
                rows_df, matches_df, maps_df, pms_df, spec,
                player_continuity_policy=bad,
            )


def _cold_impute_league():
    """Build a synthetic league for the task-160 cold-impute tests.

    The four completed matches of :func:`_synthetic_league` (A, B, C)
    are extended with four *scheduled* (non-completed) matches so the
    feature-row queries resolve an event-stage match row without
    granting any cold side completed history. Team D never has a
    completed match; ``E@predebut`` is a pre-debut feature key; team F
    is a cold side with no prior.

    Args:
        Nothing.

    Returns:
        A ``(rows_df, matches_df, maps_df, pms_df)`` tuple. Rows are
        A v D, D v A, D v E@predebut, F v A and A v B. Every match
        carries ``region="EMEA"``.

    Raises:
        Nothing.
    """
    rows_df, matches_df, maps_df, pms_df = _synthetic_league()
    d5 = "2026-01-10T10:00:00"
    d6 = "2026-01-11T10:00:00"
    d7 = "2026-01-12T10:00:00"
    d8 = "2026-01-14T10:00:00"
    extra_matches = _matches_df(
        [
            {"match_id": "m5", "date": d5, "team1_id": "A",
             "team2_id": "D", "team1_name": "Alpha",
             "team2_name": "Delta", "event_name": "Kickoff",
             "status": "scheduled"},
            {"match_id": "m6", "date": d6, "team1_id": "D",
             "team2_id": "A", "team1_name": "Delta",
             "team2_name": "Alpha", "event_name": "Kickoff",
             "status": "scheduled"},
            {"match_id": "m7", "date": d7, "team1_id": "D",
             "team2_id": "E@predebut", "team1_name": "Delta",
             "team2_name": "Echo", "event_name": "Kickoff",
             "status": "scheduled"},
            {"match_id": "m8", "date": d8, "team1_id": "F",
             "team2_id": "A", "team1_name": "Foxtrot",
             "team2_name": "Alpha", "event_name": "Kickoff",
             "status": "scheduled"},
        ]
    )
    matches_df = pd.concat(
        [matches_df, extra_matches], ignore_index=True
    ).assign(region="EMEA")
    rows_df = pd.DataFrame(
        [
            {"team1_id": "A", "team2_id": "D", "map_name": "Haven",
             "date": d5, "match_id": "m5"},
            {"team1_id": "D", "team2_id": "A", "map_name": "Haven",
             "date": d6, "match_id": "m6"},
            {"team1_id": "D", "team2_id": "E@predebut",
             "map_name": "Bind", "date": d7, "match_id": "m7"},
            {"team1_id": "F", "team2_id": "A", "map_name": "Haven",
             "date": d8, "match_id": "m8"},
            {"team1_id": "A", "team2_id": "B", "map_name": "Haven",
             "date": "2026-01-01T10:00:00", "match_id": "m1"},
        ]
    )
    return rows_df, matches_df, maps_df, pms_df


def _cold_impute_test_policy():
    """Return a distinct-slope ColdImputePolicy for the builder tests.

    Args:
        Nothing.

    Returns:
        A :class:`features.cold_impute.ColdImputePolicy` giving every
        feature in ``COLD_IMPUTE_FEATURES`` a distinct non-zero slope.

    Raises:
        Nothing.
    """
    from features import cold_impute

    mapping = {
        name: 0.01 * float(index + 1)
        for index, name in enumerate(cold_impute.COLD_IMPUTE_FEATURES)
    }
    return cold_impute.ColdImputePolicy.from_mapping(mapping)


_COLD_PRIORS = {"D": 1420.0, "E@predebut": 1530.0}
_COLD_DELTAS = [80.0, -80.0, -110.0, 0.0, 0.0]


def test_cold_impute_matrix_vector_parity():
    # build_feature_matrix with a cold-impute policy equals a per-row
    # build_feature_vector loop bit-for-bit, and the region builders
    # agree bit-for-bit too (both with priors).
    rows_df, matches_df, maps_df, pms_df = _cold_impute_league()
    policy = _cold_impute_test_policy()
    rows = list(rows_df.itertuples(index=False))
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
                region_offset_prior_sd=0.0,
                initial_ratings=_COLD_PRIORS,
                cold_impute_policy=policy,
            )
            for row in rows
        ],
        dtype=float,
    )
    got = _shared.build_feature_matrix(
        rows_df,
        matches_df,
        maps_df,
        pms_df,
        region_offset_prior_sd=0.0,
        initial_ratings=_COLD_PRIORS,
        cold_impute_policy=policy,
    )
    assert np.array_equal(got, expected)
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    expected_region = np.asarray(
        [
            _shared.build_region_feature_vector(
                row.team1_id,
                row.team2_id,
                row.map_name,
                row.date,
                matches_df,
                maps_df,
                pms_df,
                spec,
                initial_ratings=_COLD_PRIORS,
                cold_impute_policy=policy,
            )
            for row in rows
        ],
        dtype=float,
    )
    got_region = _shared.build_region_feature_matrix(
        rows_df,
        matches_df,
        maps_df,
        pms_df,
        spec,
        initial_ratings=_COLD_PRIORS,
        cold_impute_policy=policy,
    )
    assert np.array_equal(got_region, expected_region)


def test_cold_impute_values_and_unchanged_columns():
    # Only the six imputed columns move, by slope * delta; the two rows
    # with delta == 0 stay byte-identical to policy=None.
    from features import cold_impute

    rows_df, matches_df, maps_df, pms_df = _cold_impute_league()
    policy = _cold_impute_test_policy()
    base = _shared.build_feature_matrix(
        rows_df,
        matches_df,
        maps_df,
        pms_df,
        region_offset_prior_sd=0.0,
        initial_ratings=_COLD_PRIORS,
        cold_impute_policy=None,
    )
    got = _shared.build_feature_matrix(
        rows_df,
        matches_df,
        maps_df,
        pms_df,
        region_offset_prior_sd=0.0,
        initial_ratings=_COLD_PRIORS,
        cold_impute_policy=policy,
    )
    names = list(_shared.FEATURE_NAMES)
    imputed = set(cold_impute.COLD_IMPUTE_FEATURES)
    for index, name in enumerate(names):
        if name in imputed:
            continue
        assert got[:, index].tobytes() == base[:, index].tobytes()
    slopes = dict(policy.slopes)
    for row_index, delta in enumerate(_COLD_DELTAS):
        if delta == 0.0:
            assert (
                got[row_index].tobytes() == base[row_index].tobytes()
            )
            continue
        for index, name in enumerate(names):
            if name not in imputed:
                continue
            expected = base[row_index, index] + slopes[name] * delta
            assert got[row_index, index] == expected
        for index, name in enumerate(names):
            if name in imputed:
                continue
            assert got[row_index, index] == base[row_index, index]


def test_cold_impute_map_scope_column_zero_includes_shift():
    # With a MapScopePolicy the imputation is applied last, so column 0
    # (the scoped map win rate) includes the shift in both the batched
    # and the single-row builders (bit-exact).
    from features import cold_impute

    rows_df, matches_df, maps_df, pms_df = _cold_impute_league()
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    scope = MapScopePolicy("era", 0.5)
    policy = cold_impute.ColdImputePolicy.from_mapping(
        {"map_win_rate_diff": 0.25, "first_blood_diff": -0.1}
    )
    base = _shared.build_feature_matrix(
        rows_df,
        matches_df,
        maps_df,
        pms_df,
        region_offset_prior_sd=0.0,
        initial_ratings=_COLD_PRIORS,
        map_scope_policy=scope,
        cold_impute_policy=None,
    )
    got = _shared.build_feature_matrix(
        rows_df,
        matches_df,
        maps_df,
        pms_df,
        region_offset_prior_sd=0.0,
        initial_ratings=_COLD_PRIORS,
        map_scope_policy=scope,
        cold_impute_policy=policy,
    )
    vectors = np.asarray(
        [
            _shared.build_feature_vector(
                row.team1_id,
                row.team2_id,
                row.map_name,
                row.date,
                matches_df,
                maps_df,
                pms_df,
                region_offset_prior_sd=0.0,
                initial_ratings=_COLD_PRIORS,
                map_scope_policy=scope,
                cold_impute_policy=policy,
            )
            for row in rows_df.itertuples(index=False)
        ],
        dtype=float,
    )
    assert np.array_equal(got, vectors)
    for row_index, delta in enumerate(_COLD_DELTAS):
        if delta == 0.0:
            assert got[row_index, 0] == base[row_index, 0]
        else:
            expected = base[row_index, 0] + 0.25 * delta
            assert got[row_index, 0] == expected
            assert got[row_index, 0] != base[row_index, 0]
    region_matrix = _shared.build_region_feature_matrix(
        rows_df,
        matches_df,
        maps_df,
        pms_df,
        spec,
        initial_ratings=_COLD_PRIORS,
        map_scope_policy=scope,
        cold_impute_policy=policy,
    )
    region_vectors = np.asarray(
        [
            _shared.build_region_feature_vector(
                row.team1_id,
                row.team2_id,
                row.map_name,
                row.date,
                matches_df,
                maps_df,
                pms_df,
                spec,
                initial_ratings=_COLD_PRIORS,
                map_scope_policy=scope,
                cold_impute_policy=policy,
            )
            for row in rows_df.itertuples(index=False)
        ],
        dtype=float,
    )
    assert np.array_equal(region_matrix, region_vectors)


def test_cold_impute_flat_priors_noop_and_type_check():
    # With flat priors (None or {}) the policy changes nothing; a
    # non-policy object raises TypeError in both builders.
    rows_df, matches_df, maps_df, pms_df = _cold_impute_league()
    policy = _cold_impute_test_policy()
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    for ratings in (None, {}):
        plain = _shared.build_feature_matrix(
            rows_df,
            matches_df,
            maps_df,
            pms_df,
            region_offset_prior_sd=0.0,
            initial_ratings=ratings,
            cold_impute_policy=None,
        )
        with_policy = _shared.build_feature_matrix(
            rows_df,
            matches_df,
            maps_df,
            pms_df,
            region_offset_prior_sd=0.0,
            initial_ratings=ratings,
            cold_impute_policy=policy,
        )
        assert with_policy.tobytes() == plain.tobytes()
        plain_region = _shared.build_region_feature_matrix(
            rows_df,
            matches_df,
            maps_df,
            pms_df,
            spec,
            initial_ratings=ratings,
            cold_impute_policy=None,
        )
        policy_region = _shared.build_region_feature_matrix(
            rows_df,
            matches_df,
            maps_df,
            pms_df,
            spec,
            initial_ratings=ratings,
            cold_impute_policy=policy,
        )
        assert policy_region.tobytes() == plain_region.tobytes()
    with pytest.raises(TypeError):
        _shared.build_feature_matrix(
            rows_df,
            matches_df,
            maps_df,
            pms_df,
            cold_impute_policy="not-a-policy",
        )
    with pytest.raises(TypeError):
        _shared.build_feature_vector(
            "A",
            "D",
            "Haven",
            "2026-01-10T10:00:00",
            matches_df,
            maps_df,
            pms_df,
            cold_impute_policy="not-a-policy",
        )
