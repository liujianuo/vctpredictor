"""Fast synthetic tests for the M48 region-strength estimator (features.elo).

Covers the hierarchical Bradley-Terry fit, single-season identity,
season shrinkage, strict cutoff, connectivity gate and tie rules,
posterior diagnostics, batched/single-row parity, fast paths, extended
feature matrix assembly, optional ordinal-logit feature names, and the
slow real-world2026 / real-v1 parity checks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features import elo
from models import _shared, ordinal_logit
from tests._shared import _real_v1_available
from utils import asof

_REPO_ROOT = Path(__file__).resolve().parents[1]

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


def _matches_df(rows, columns=None):
    """Build a region-test matches table with the fixed column set.

    Args:
        rows: A list of dicts, one per match.
        columns: Optional explicit column list.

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
        columns: Optional explicit column list.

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
        region: The match's region label.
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
        A ``(matches_df, maps_df)`` tuple.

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
        A list of four completed league match specs.

    Raises:
        Nothing.
    """
    return [
        _spec("L_emea", "2025-12-01T10:00:00", "E1", "E2", "emea"),
        _spec("L_ame", "2025-12-01T10:00:00", "A1", "A2", "americas"),
        _spec("L_pac", "2025-12-01T10:00:00", "P1", "P2", "pacific"),
        _spec("L_chn", "2025-12-01T10:00:00", "C1", "C2", "china"),
    ]


def _connected_dataset():
    """Build a four-region connected cross-region dataset.

    Returns:
        A ``(matches_df, maps_df)`` tuple.

    Raises:
        Nothing.
    """
    specs = _league_specs() + [
        _spec(
            "X1",
            "2026-01-01T10:00:00",
            "E1",
            "A1",
            "international",
        ),
        _spec(
            "X2",
            "2026-01-02T10:00:00",
            "E1",
            "P1",
            "international",
        ),
        _spec(
            "X3",
            "2026-01-03T10:00:00",
            "A1",
            "C1",
            "international",
            t1_score=8,
            t2_score=13,
        ),
        _spec(
            "X4",
            "2026-01-04T10:00:00",
            "P1",
            "C1",
            "international",
        ),
    ]
    return _tables_from_specs(specs)


def _fit_sub():
    """Build a tiny two-region cross-map sub table for the fit tests.

    Returns:
        A ``pandas.DataFrame`` with columns ``r1``, ``r2``, ``y``,
        ``d``.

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


def _cross_table(matches_df, maps_df):
    """Build the cross-region table and aligned seasons for a fixture.

    Args:
        matches_df: The fixture matches table.
        maps_df: The fixture maps table.

    Returns:
        A ``(cross, seasons, region_list)`` tuple.

    Raises:
        ValueError: Propagated from the feature helpers.
    """
    regions = elo.team_league_regions(matches_df)
    cross = elo._cross_region_maps(
        matches_df,
        maps_df,
        regions,
        elo.DEFAULT_K,
        elo.INITIAL_RATING,
    )
    seasons = elo._season_of(asof.parse_date_column(cross["date"]))
    region_list = sorted(set(regions.values()))
    return cross, seasons, region_list


def _new_season_dataset():
    """Build two regions whose only cross maps are in 2025.

    Returns:
        A ``(matches_df, maps_df)`` tuple.

    Raises:
        Nothing.
    """
    specs = [
        _spec("L_A", "2025-01-01", "A1", "A2", "A"),
        _spec("L_B", "2025-01-01", "B1", "B2", "B"),
    ]
    for i in range(6):
        specs.append(
            _spec(
                f"X{i}",
                f"2025-06-0{i + 1}",
                "A1",
                "B1",
                "international",
            )
        )
    return _tables_from_specs(specs)


def _gate_dataset():
    """Build a main A-B-C component plus a side D-E component.

    Returns:
        A ``(matches_df, maps_df)`` tuple.

    Raises:
        Nothing.
    """
    specs = [
        _spec(f"L_{region}", "2025-12-01", f"{region}1",
              f"{region}2", region)
        for region in ("A", "B", "C", "D", "E")
    ]
    specs += [
        _spec("X1", "2026-01-01", "A1", "B1", "international"),
        _spec("X2", "2026-01-02", "B1", "C1", "international"),
        _spec("X3", "2026-01-03", "A1", "C1", "international"),
        _spec("X4", "2026-01-04", "D1", "E1", "international"),
    ]
    return _tables_from_specs(specs)


def _two_component_dataset(left_maps=1, right_maps=1):
    """Build two 2-region components with configurable map counts.

    Args:
        left_maps: Number of A-vs-B cross maps.
        right_maps: Number of C-vs-D cross maps.

    Returns:
        A ``(matches_df, maps_df)`` tuple.

    Raises:
        Nothing.
    """
    specs = [
        _spec(f"L_{region}", "2025-12-01", f"{region}1",
              f"{region}2", region)
        for region in ("A", "B", "C", "D")
    ]
    for i in range(left_maps):
        specs.append(
            _spec(
                f"XL{i}",
                f"2026-01-{i + 1:02d}",
                "A1",
                "B1",
                "international",
            )
        )
    for i in range(right_maps):
        specs.append(
            _spec(
                f"XR{i}",
                f"2026-02-{i + 1:02d}",
                "C1",
                "D1",
                "international",
            )
        )
    return _tables_from_specs(specs)


# single-season theta equals the ridge fit at the combined SD.
def test_single_season_equals_ridge_combined_sd():
    matches, maps = _connected_dataset()
    cross, seasons, region_list = _cross_table(matches, maps)
    for tau_all, tau_season, sd in (
        (40.0, 30.0, 50.0),
        (160.0, 120.0, 200.0),
    ):
        hier = elo._fit_hierarchical_offsets(
            cross,
            region_list,
            seasons,
            2026,
            tau_all,
            tau_season,
        )
        ridge, _n_iter = elo._fit_offsets(cross, region_list, sd)
        assert np.max(np.abs(hier["theta"] - ridge)) <= 1e-8
    sub = _fit_sub()
    one_season = np.full(len(sub), 2026, dtype=int)
    for tau_all, tau_season, sd in (
        (40.0, 30.0, 50.0),
        (160.0, 120.0, 200.0),
    ):
        hier = elo._fit_hierarchical_offsets(
            sub,
            ["a", "b"],
            one_season,
            2026,
            tau_all,
            tau_season,
        )
        ridge, _n_iter = elo._fit_offsets(sub, ["a", "b"], sd)
        assert np.max(np.abs(hier["theta"] - ridge)) <= 1e-8


# tau_season=0 pools all seasons into the all-time ridge fit.
def test_tau_season_zero_pools_all_seasons():
    sub = _fit_sub()
    seasons = np.array([2025, 2025, 2025, 2026, 2026, 2026])
    hier = elo._fit_hierarchical_offsets(
        sub, ["a", "b"], seasons, 2026, 40.0, 0.0
    )
    ridge, _n_iter = elo._fit_offsets(sub, ["a", "b"], 40.0)
    assert np.max(np.abs(hier["theta"] - ridge)) <= 1e-8
    assert np.all(hier["b_query"] == 0.0)


# a new season shrinks to the all-time offset with zero deviation.
def test_new_season_shrinks_to_all_time():
    matches, maps = _new_season_dataset()
    old = elo.region_strength_as_of(
        "2025-12-31", matches, maps, tau_all=40.0, tau_season=30.0
    )
    new = elo.region_strength_as_of(
        "2026-06-01", matches, maps, tau_all=40.0, tau_season=30.0
    )
    assert new.offsets["A"] == new.all_time["A"]
    assert new.season_deviation["A"] == 0.0
    assert new.season_deviation["B"] == 0.0
    assert 0.0 < new.offsets["A"] < old.offsets["A"]
    assert new.offsets["B"] < 0.0
    assert np.sign(new.offsets["B"]) == np.sign(old.offsets["B"])


# both taus zero yields zero offsets and no Newton iterations.
def test_both_taus_zero_gives_zeros_and_no_iter():
    matches, maps = _connected_dataset()
    result = elo.region_strength_as_of(
        "2027-01-01", matches, maps, tau_all=0.0, tau_season=0.0
    )
    assert result.n_iter == 0
    assert all(value == 0.0 for value in result.offsets.values())
    assert all(value == 0.0 for value in result.all_time.values())
    assert all(
        value == 0.0 for value in result.season_deviation.values()
    )


# cross maps dated exactly at the cutoff are excluded (strict <).
def test_strict_before_cutoff():
    matches, maps = _connected_dataset()
    at_cutoff = elo.region_strength_as_of(
        "2026-01-03T10:00:00", matches, maps
    )
    after = elo.region_strength_as_of(
        "2026-01-03T10:00:01", matches, maps
    )
    assert after.n_cross_maps - at_cutoff.n_cross_maps == 1


# a side component is gated to zero while the main component stays nonzero.
def test_gate_side_component_zeroed():
    matches, maps = _gate_dataset()
    result = elo.region_strength_as_of("2027-01-01", matches, maps)
    assert result.main_component == ("A", "B", "C")
    assert result.gated_regions == ("D", "E")
    assert result.offsets["D"] == 0.0
    assert result.offsets["E"] == 0.0
    assert result.posterior_sd["D"] is None
    assert result.posterior_sd["E"] is None
    assert result.shrinkage["D"] is None
    assert result.offsets["A"] != 0.0
    assert result.offsets["B"] != 0.0
    assert result.offsets["C"] != 0.0


# equal-size components with equal map counts gate every region.
def test_gate_tie_gates_everything():
    matches, maps = _two_component_dataset(1, 1)
    result = elo.region_strength_as_of("2027-01-01", matches, maps)
    assert result.main_component is None
    assert result.gated_regions == ("A", "B", "C", "D")
    assert all(value == 0.0 for value in result.offsets.values())


# equal-size components break the tie by cross-map count.
def test_gate_tie_broken_by_map_count():
    matches, maps = _two_component_dataset(2, 1)
    result = elo.region_strength_as_of("2027-01-01", matches, maps)
    assert result.main_component == ("A", "B")
    assert result.gated_regions == ("C", "D")
    assert result.offsets["C"] == 0.0
    assert result.offsets["D"] == 0.0
    assert result.offsets["A"] != 0.0


# posterior SD and n_eff match a hand-built Hessian and sum at the MAP.
def test_posterior_sd_and_n_eff():
    sub = _fit_sub()
    seasons = np.full(len(sub), 2026, dtype=int)
    tau_all = 40.0
    tau_season = 30.0
    result = elo._fit_hierarchical_offsets(
        sub,
        ["a", "b"],
        seasons,
        2026,
        tau_all,
        tau_season,
    )
    params = np.concatenate([result["a"], result["b_query"]])
    signs = np.where(
        sub["r1"].to_numpy() == "a", 1.0, -1.0
    )
    design = np.column_stack(
        [signs, -signs, signs, -signs]
    )
    diffs = sub["d"].to_numpy(dtype=float)
    probs = elo._sigmoid_array(
        elo._ELO_SCALE * (diffs + design @ params)
    )
    weights = probs * (1.0 - probs)
    hess = (elo._ELO_SCALE ** 2) * (
        design.T @ (design * weights[:, None])
    )
    hess = hess + np.diag(
        [
            1.0 / (tau_all * tau_all),
            1.0 / (tau_all * tau_all),
            1.0 / (tau_season * tau_season),
            1.0 / (tau_season * tau_season),
        ]
    )
    inv_hess = np.linalg.inv(hess)
    for i, selector in enumerate(
        (np.array([1.0, 0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0, 1.0]))
    ):
        manual_sd = float(
            np.sqrt(selector @ inv_hess @ selector)
        )
        assert (
            abs(result["posterior_sd"][i] - manual_sd) <= 1e-10
        )
    manual_n_eff = 4.0 * np.sum(weights)
    assert abs(result["n_eff"][0] - manual_n_eff) <= 1e-12
    assert abs(result["n_eff"][1] - manual_n_eff) <= 1e-12
    assert abs(result["n_eff_season"][0] - manual_n_eff) <= 1e-12
    combined = np.sqrt(tau_all ** 2 + tau_season ** 2)
    shrinkage = 1.0 - result["posterior_sd"][0] ** 2 / combined ** 2
    assert 0.0 < shrinkage < 1.0
    matches, maps = _connected_dataset()
    strength = elo.region_strength_as_of(
        "2027-01-01", matches, maps, tau_all=tau_all,
        tau_season=tau_season
    )
    assert all(
        0.0 < value < 1.0 for value in strength.shrinkage.values()
    )


# batched differences match single-row offsets and zero out non-pairs.
def test_batched_matches_single_row():
    matches, maps = _gate_dataset()
    rows = pd.DataFrame(
        [
            {
                "team1_id": "A1",
                "team2_id": "C1",
                "date": "2026-01-02",
            },
            {
                "team1_id": "A1",
                "team2_id": "B1",
                "date": "2026-01-05",
            },
            {
                "team1_id": "D1",
                "team2_id": "E1",
                "date": "2026-01-05",
            },
            {
                "team1_id": "D1",
                "team2_id": "A1",
                "date": "2026-01-05",
            },
            {
                "team1_id": "A1",
                "team2_id": "A2",
                "date": "2026-01-05",
            },
            {
                "team1_id": "UNKNOWN",
                "team2_id": "A1",
                "date": "2026-01-05",
            },
        ]
    )
    got = elo.batched_region_strength_diff(rows, matches, maps)
    regions = elo.team_league_regions(matches)
    for i, row in enumerate(rows.itertuples(index=False)):
        strength = elo.region_strength_as_of(
            row.date, matches, maps
        )
        r1 = regions.get(row.team1_id)
        r2 = regions.get(row.team2_id)
        if r1 is None or r2 is None or r1 == r2 or (
            r1 in strength.gated_regions
            or r2 in strength.gated_regions
        ):
            expected = 0.0
        else:
            expected = strength.offsets[r1] - strength.offsets[r2]
        assert got[i] == expected
    assert got[2] == 0.0
    assert got[3] == 0.0
    assert got[4] == 0.0
    assert got[5] == 0.0


# single-region and no-region tables take the zero fast path.
def test_fast_path_single_region_and_no_region_column():
    single_matches, single_maps = _tables_from_specs(
        [
            _spec("L1", "2026-01-01", "T1", "T2", "emea"),
            _spec("L2", "2026-01-02", "T1", "T3", "emea"),
        ]
    )
    rows = pd.DataFrame(
        [
            {
                "team1_id": "T1",
                "team2_id": "T3",
                "date": "2026-02-01",
            }
        ]
    )
    assert np.all(
        elo.batched_region_strength_diff(
            rows, single_matches, single_maps
        )
        == 0.0
    )
    result = elo.region_strength_as_of(
        "2026-02-01", single_matches, single_maps
    )
    assert result.offsets == {}
    assert result.components == ()
    assert result.is_connected is True
    no_region_matches = single_matches.drop(columns=["region"])
    assert elo.region_strength_as_of(
        "2026-02-01", no_region_matches, single_maps
    ).offsets == {}
    assert np.all(
        elo.batched_region_strength_diff(
            rows, no_region_matches, single_maps
        )
        == 0.0
    )


# invalid tau values raise ValueError naming the parameter.
@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), True,
                                 "x"])
def test_invalid_tau_raises(bad):
    matches, maps = _connected_dataset()
    with pytest.raises(ValueError):
        elo.region_strength_as_of(
            "2026-02-01", matches, maps, tau_all=bad
        )
    with pytest.raises(ValueError):
        elo.region_strength_as_of(
            "2026-02-01", matches, maps, tau_season=bad
        )


# cross_region_pair_mask flags known differing-region pairs only.
def test_cross_region_pair_mask():
    matches, _maps = _connected_dataset()
    rows = pd.DataFrame(
        [
            {"team1_id": "E1", "team2_id": "A1"},
            {"team1_id": "E1", "team2_id": "E2"},
            {"team1_id": "UNKNOWN", "team2_id": "A1"},
            {"team1_id": "A1", "team2_id": "C1"},
        ]
    )
    mask = elo.cross_region_pair_mask(rows, matches)
    assert mask.tolist() == [True, False, False, True]
    no_region = matches.drop(columns=["region"])
    assert not np.any(
        elo.cross_region_pair_mask(rows, no_region)
    )


# expected win probability is pure Elo on same-region rows and Elo+rsd
# on cross-region rows.
def test_expected_win_probability_same_region_equals_elo():
    matches, maps = _connected_dataset()
    rows = pd.DataFrame(
        [
            {
                "team1_id": "E1",
                "team2_id": "E2",
                "date": "2026-02-01",
            },
            {
                "team1_id": "A1",
                "team2_id": "C1",
                "date": "2026-02-01",
            },
        ]
    )
    elo_diff = elo.batched_elo_differential(rows, matches, maps)
    rsd = elo.batched_region_strength_diff(rows, matches, maps)
    probs = elo.batched_expected_win_probability(
        rows, matches, maps
    )
    same_expected = elo._sigmoid_array(
        elo._ELO_SCALE * elo_diff[:1]
    )
    assert np.max(np.abs(probs[:1] - same_expected)) <= 1e-15
    cross_expected = elo._sigmoid_array(
        elo._ELO_SCALE * (elo_diff[1] + rsd[1])
    )
    assert abs(probs[1] - cross_expected) <= 1e-15
    assert rsd[0] == 0.0
    assert rsd[1] != 0.0


# team_graph_summary reports the two-cluster component structure.
def test_team_graph_summary_components():
    matches, maps = _tables_from_specs(
        [
            _spec("M1", "2025-01-01", "T1", "T2", "A"),
            _spec("M2", "2025-01-02", "T2", "T3", "A"),
            _spec("M3", "2025-01-03", "T4", "T5", "B"),
        ]
    )
    summary = elo.team_graph_summary(
        "2026-01-01", matches, maps
    )
    assert summary["n_teams"] == 5
    assert summary["n_edges_matches"] == 3
    assert summary["n_components"] == 2
    assert summary["largest_component_size"] == 3
    assert summary["largest_component_regions"] == {"A": 3}
    assert summary["n_isolated_components"] == 0


# extended matrix columns, cross-Elo masking and fold prior pass through.
def test_build_region_feature_matrix_columns(monkeypatch):
    n_rows = 3
    base = np.zeros((n_rows, 13), dtype=float)
    base[:, 0] = np.arange(n_rows, dtype=float)
    base[:, 1] = np.asarray([10.0, 20.0, 30.0])
    for column in range(2, 13):
        base[:, column] = column
    rsd = np.asarray([1.0, -2.0, 3.0])
    mask = np.asarray([True, False, True])
    calls: list[float] = []
    rsd_calls: list[tuple[float, float]] = []

    def fake_build(
        rows_df,
        matches_df,
        maps_df,
        pms_df,
        *,
        region_offset_prior_sd=None,
    ):
        """Return the known base matrix and record the fold prior SD.

        Args:
            rows_df: Unused row table.
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            pms_df: Unused player-map-stats table.
            region_offset_prior_sd: Recorded prior SD.

        Returns:
            The known ``(n, 13)`` base matrix.

        Raises:
            Nothing.
        """
        calls.append(region_offset_prior_sd)
        return base

    def fake_rsd(rows_df, matches_df, maps_df, **kwargs):
        """Return the known region-strength diff array.

        Args:
            rows_df: Unused row table.
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            **kwargs: Recorded tau values.

        Returns:
            The known ``(n,)`` array.

        Raises:
            Nothing.
        """
        rsd_calls.append(
            (kwargs["tau_all"], kwargs["tau_season"])
        )
        return rsd

    def fake_mask(rows_df, matches_df):
        """Return the known cross-region mask.

        Args:
            rows_df: Unused row table.
            matches_df: Unused matches table.

        Returns:
            The known boolean mask.

        Raises:
            Nothing.
        """
        return mask

    monkeypatch.setattr(
        _shared, "build_feature_matrix", fake_build
    )
    monkeypatch.setattr(
        elo, "batched_region_strength_diff", fake_rsd
    )
    monkeypatch.setattr(
        elo, "cross_region_pair_mask", fake_mask
    )
    rows = pd.DataFrame({"x": [1, 2, 3]})
    expected_names = {
        "m48_sep": _shared.FEATURE_NAMES
        + (_shared.REGION_STRENGTH_FEATURE,),
        "m48_both": _shared.FEATURE_NAMES
        + (_shared.REGION_STRENGTH_FEATURE,),
        "m48_sep_wide": _shared.FEATURE_NAMES
        + (_shared.REGION_STRENGTH_FEATURE,),
        "m48_sep_x": _shared.FEATURE_NAMES
        + (
            _shared.REGION_STRENGTH_FEATURE,
            _shared.CROSS_ELO_FEATURE,
        ),
    }
    for name, spec in _shared.M48_FEATURE_SPECS.items():
        assert _shared.region_feature_names(spec) == expected_names[name]
        result = _shared.build_region_feature_matrix(
            rows, object(), object(), object(), spec
        )
        assert result.shape == (
            n_rows,
            len(expected_names[name]),
        )
        assert np.array_equal(result[:, :13], base)
        assert np.array_equal(result[:, 13], rsd)
        if spec.include_cross_elo:
            expected_cross = np.where(mask, base[:, 1], 0.0)
            assert np.array_equal(result[:, 14], expected_cross)
        assert calls[-1] == spec.fold_prior_sd
        assert rsd_calls[-1] == (spec.tau_all, spec.tau_season)


# optional feature_names keeps the default path bit-identical and
# enables wider matrices.
def test_ordinal_fit_feature_names_default_bit_identical():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 13))
    y = np.asarray(
        [(i * 7 + 3 * int(X[i, 0] > 0)) % 4 for i in range(200)],
        dtype=int,
    )
    default = ordinal_logit.fit(X, y)
    explicit = ordinal_logit.fit(
        X, y, feature_names=_shared.FEATURE_NAMES
    )
    assert np.array_equal(
        default.coefficients, explicit.coefficients
    )
    assert np.array_equal(default.thresholds, explicit.thresholds)
    assert default.feature_names == explicit.feature_names
    assert explicit.feature_names == _shared.FEATURE_NAMES
    X14 = np.column_stack([X, rng.normal(size=200)])
    names14 = _shared.FEATURE_NAMES + ("extra_feature",)
    model14 = ordinal_logit.fit(X14, y, feature_names=names14)
    assert model14.feature_names == names14
    probs = ordinal_logit.predict_proba(X14[0], model14)
    assert len(probs) == 4
    assert abs(sum(probs) - 1.0) <= 1e-9
    with pytest.raises(ValueError):
        ordinal_logit.fit(X14, y)
    with pytest.raises(ValueError):
        ordinal_logit.fit(
            X14,
            y,
            feature_names=_shared.FEATURE_NAMES
            + (_shared.FEATURE_NAMES[0],),
        )
    with pytest.raises(ValueError):
        ordinal_logit.fit(X14, y, feature_names=())
    with pytest.raises(ValueError):
        ordinal_logit.fit(
            X14, y, feature_names=_shared.FEATURE_NAMES
        )


def _world2026_available() -> bool:
    """Report whether the real world2026 tables exist on disk.

    Args:
        Nothing.

    Returns:
        ``True`` when ``data/world2026/matches.parquet`` exists under
        the repo root, else ``False``.

    Raises:
        Nothing.
    """
    return (_REPO_ROOT / "data" / "world2026" /
            "matches.parquet").exists()


@pytest.mark.slow
@pytest.mark.skipif(
    not _world2026_available(),
    reason="world2026 data not present",
)
# S1: real-world2026 theta equals task 104 offsets at SD 50.
def test_real_world2026_region_strength_matches_task104():
    from drivers import evaluate_region_splits as driver

    matches_df, maps_df = driver.load_tables(
        _REPO_ROOT / "data", "world2026"
    )[:2]
    strength = elo.region_strength_as_of(
        "2026-09-24", matches_df, maps_df
    )
    offsets = elo.region_offsets_as_of(
        "2026-09-24", matches_df, maps_df, prior_sd=50.0
    )
    assert strength.gated_regions == ()
    assert strength.n_cross_maps == 100
    assert set(strength.offsets) == set(offsets.offsets)
    for region, value in offsets.offsets.items():
        assert abs(strength.offsets[region] - value) <= 1e-6


@pytest.mark.slow
@pytest.mark.skipif(
    not _world2026_available(),
    reason="world2026 data not present",
)
# S2: real-world2026 region_strength_diff equals the offset adjustment.
def test_real_world2026_rsd_equals_offset_adjustment():
    from drivers import evaluate_region_splits as driver

    matches_df, maps_df, labels_df, _pms_df, veto_df = (
        driver.load_tables(_REPO_ROOT / "data", "world2026")
    )
    feature_rows, _series, _exclusions = driver.build_feature_rows(
        matches_df, maps_df, labels_df, veto_df
    )
    rsd = elo.batched_region_strength_diff(
        feature_rows, matches_df, maps_df
    )
    adj = elo.batched_region_offset_adjustment(
        feature_rows, matches_df, maps_df, prior_sd=50.0
    )
    diff = np.abs(rsd - adj)
    worst = float(np.max(diff))
    if worst > 1e-6:
        bad_dates = feature_rows.loc[
            diff > 1e-6, "date"
        ].unique().tolist()
        print("mismatched row dates:", bad_dates[:20])
    assert worst <= 1e-6


@pytest.mark.slow
@pytest.mark.skipif(
    not _real_v1_available(),
    reason="materialised v1 dataset not present (run materialize.py first)",
)
# S3: the extended region feature column is exactly zero on real v1.
def test_real_v1_region_feature_column_is_zero(
    real_v1_train_design_matrix,
):
    (
        _X,
        _y,
        train_rows,
        matches_df,
        maps_df,
        _player_map_stats_df,
    ) = real_v1_train_design_matrix
    result = elo.batched_region_strength_diff(
        train_rows, matches_df, maps_df
    )
    assert np.all(result == 0.0)
