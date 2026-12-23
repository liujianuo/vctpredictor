"""Fast unit tests for the pure cold-start prior estimator (M55c1).

Hand-computed numbers exercise every branch of the estimator:
league-only, tier-2-only, mixed and no valued starters; the shrinkage
weight for ``n_v = 0..5`` and both clip sides; the active-window
filter and the ``Δ = 0`` fallback when fewer than two cohort keys
qualify; the top-N tier-2 reference with fewer than N qualifiers, the
min-maps and 365-day filters, and an undefined ``M_r``; and the two
exploratory switches (``anchor_only``, ``add_region_strength``).
"""

import dataclasses

import pytest

from features import cold_start_prior as csp
from utils import asof


def _ts(value):
    """Parse one ISO date string into a timestamp via ``utils.asof``.

    Args:
        value: The ISO date string.

    Returns:
        The parsed :class:`pandas.Timestamp`.

    Raises:
        ValueError: If the date is null/unparseable (propagated from
            :func:`utils.asof.parse_query_date`).
    """
    return asof.parse_query_date(value)


def test_region_league_means_active_window_filter():
    # Keys k1/k2 are active within 120 days (k1 exactly at the window
    # edge counts); k3 is stale (121 days before); k4 has no as-of
    # rating; the empty region falls back to 1500.
    as_of = _ts("2026-08-05T00:00:00")
    ratings = {"k1": 1600.0, "k2": 1400.0, "k3": 1900.0}
    regions = {"k1": "emea", "k2": "emea", "k3": "emea",
               "k4": "emea", "p1": "pacific"}
    map_dates = {
        "k1": [_ts("2026-04-07T00:00:00")],  # exactly 120 days
        "k2": [_ts("2026-07-01T00:00:00"), _ts("2026-01-01")],
        "k3": [_ts("2026-04-06T23:59:59")],  # 120d + 1s -> stale
        "k4": [_ts("2026-07-20T00:00:00")],  # active but unrated
        "p1": [_ts("2025-01-01T00:00:00")],  # stale
    }
    means = csp.region_league_means(
        ratings, regions, map_dates, as_of, csp.D4_PARAMS
    )
    assert means["emea"] == pytest.approx((1600.0 + 1400.0) / 2.0)
    assert means["pacific"] == pytest.approx(1500.0)


def test_region_league_means_default_params_constant():
    # The shipped defaults match the pre-registered constants.
    p = csp.DEFAULT_PARAMS
    assert p.active_days == 120
    assert p.cohort_min_maps == 10
    assert p.cohort_min == 2
    assert p.ascension_2025_event_ids == (2534, 2519, 2535, 2648)
    assert p.top_n == 4
    assert p.min_tier2_maps == 15
    assert p.tier2_window_days == 365
    assert p.tier2_slope == 0.5
    assert p.shrink_n0 == 5.0
    assert p.max_offset == 200.0
    assert p.anchor_only is False
    assert p.add_region_strength is False
    assert p.activity_anchor == "region_last_map"
    assert csp.D4_PARAMS == dataclasses.replace(
        csp.DEFAULT_PARAMS, activity_anchor="as_of"
    )


def test_region_league_means_as_of_mode_bit_identical_to_c1():
    # The task-143 D4 (as_of) rule is unchanged by the M55c2
    # amendment: exact hand-computed numbers on the same inputs.
    as_of = _ts("2026-08-05T00:00:00")
    ratings = {"a": 1600.0, "b": 1400.0, "c": 1900.0, "d": 1300.0}
    regions = {"a": "emea", "b": "emea", "c": "emea", "d": "emea"}
    map_dates = {
        "a": [_ts("2026-04-07T00:00:00")],
        "b": [_ts("2026-07-01T00:00:00")],
        "c": [_ts("2026-04-06T23:59:59")],
        "d": [_ts("2026-07-01T00:00:00")],
    }
    means = csp.region_league_means(
        ratings, regions, map_dates, as_of, csp.D4_PARAMS
    )
    assert means == {"emea": (1600.0 + 1400.0 + 1300.0) / 3.0}


def test_region_league_means_amended_inclusive_edges():
    # end_R is region emea's last map 2026-08-01; a key right at end_R
    # is active (inclusive right edge), a key right at
    # end_R - 120 days is active (inclusive left edge), one second
    # earlier is stale.
    as_of = _ts("2026-12-20T00:00:00")
    end_r = "2026-08-01T00:00:00"
    ratings = {
        "right": 1700.0,
        "left": 1500.0,
        "stale": 1300.0,
    }
    regions = {"right": "emea", "left": "emea", "stale": "emea"}
    map_dates = {
        "right": [_ts(end_r)],
        "left": [_ts("2026-04-03T00:00:00")],
        "stale": [_ts("2026-04-02T23:59:59")],
    }
    means = csp.region_league_means(
        ratings, regions, map_dates, as_of
    )
    assert means["emea"] == pytest.approx((1700.0 + 1500.0) / 2.0)


def test_region_league_means_amended_stale_region_keeps_active_set():
    # A region whose last map is long before as_of keeps the keys
    # active relative to its own end_R (no off-season inflation).
    as_of = _ts("2026-12-23T00:00:00")
    ratings = {"a": 1600.0, "b": 1400.0, "c": 1900.0}
    regions = {"a": "china", "b": "china", "c": "china"}
    map_dates = {
        "a": [_ts("2026-10-02")],
        "b": [_ts("2026-09-15")],
        "c": [_ts("2026-05-01")],
    }
    means = csp.region_league_means(
        ratings, regions, map_dates, as_of
    )
    assert means["china"] == pytest.approx((1600.0 + 1400.0) / 2.0)


def test_region_league_means_amended_no_dates_falls_back():
    # A region whose rated keys have no map dates falls back to the
    # configured region mean; an unrated region also falls back.
    as_of = _ts("2026-12-23T00:00:00")
    ratings = {"a": 1600.0}
    regions = {"a": "emea", "p": "pacific"}
    map_dates = {"a": [], "p": [_ts("2026-11-01")]}
    means = csp.region_league_means(
        ratings, regions, map_dates, as_of,
        dataclasses.replace(
            csp.DEFAULT_PARAMS, fallback_region_mean=1499.0
        ),
    )
    assert means["emea"] == 1499.0
    assert means["pacific"] == 1499.0


def test_region_league_means_amended_per_region_independent_edges():
    # Each region's window ends at its own last map date.
    as_of = _ts("2026-12-23T00:00:00")
    ratings = {
        "e1": 1600.0, "e2": 1400.0,
        "p1": 1500.0, "p2": 1800.0,
    }
    regions = {
        "e1": "emea", "e2": "emea", "p1": "pacific", "p2": "pacific",
    }
    map_dates = {
        "e1": [_ts("2026-10-18")],
        "e2": [_ts("2026-06-20")],
        "p1": [_ts("2026-10-11")],
        "p2": [_ts("2026-05-01")],
    }
    means = csp.region_league_means(
        ratings, regions, map_dates, as_of
    )
    # emea end_R 2026-10-18 -> e2 is 120 days earlier, active.
    assert means["emea"] == pytest.approx((1600.0 + 1400.0) / 2.0)
    # pacific end_R 2026-10-11 -> p2 is stale.
    assert means["pacific"] == pytest.approx(1500.0)


def test_region_league_means_unknown_anchor_raises():
    params = dataclasses.replace(
        csp.DEFAULT_PARAMS, activity_anchor="bogus"
    )
    with pytest.raises(ValueError, match="activity_anchor"):
        csp.region_league_means(
            {"a": 1600.0}, {"a": "emea"}, {"a": [_ts("2026-10-01")]},
            _ts("2026-12-01"), params,
        )


def test_cohort_gap_with_amended_means():
    # The amended region means flow through cohort_gap unchanged.
    as_of = _ts("2026-12-23T00:00:00")
    ratings = {
        "act1": 1600.0, "act2": 1400.0, "stale": 1900.0,
        "c1": 1400.0, "c2": 1300.0,
    }
    regions = {
        "act1": "emea", "act2": "emea", "stale": "emea",
        "c1": "emea", "c2": "emea",
    }
    map_dates = {
        "act1": [_ts("2026-10-18")],
        "act2": [_ts("2026-09-01")],
        "stale": [_ts("2026-01-01")],
        "c1": [_ts("2026-05-01")] * 10,
        "c2": [_ts("2026-05-02")] * 12,
    }
    means = csp.region_league_means(
        ratings, regions, map_dates, as_of
    )
    assert means["emea"] == pytest.approx((1600.0 + 1400.0) / 2.0)
    gap, used = csp.cohort_gap(
        ratings, regions, map_dates, ["c1", "c2"], means
    )
    assert used == ("c1", "c2")
    expected = ((1500.0 - 1400.0) + (1500.0 - 1300.0)) / 2.0
    assert gap == pytest.approx(expected)


def test_cohort_gap_mean_and_below_min_zero():
    # Two qualifying cohort keys with >= 10 maps give the mean gap;
    # a third with 9 maps is excluded.
    region_means = {"emea": 1600.0, "americas": 1500.0}
    regions = {"c1": "emea", "c2": "americas", "c3": "emea"}
    ratings = {"c1": 1540.0, "c2": 1500.0, "c3": 1300.0}
    dates = {key: [_ts("2026-05-01")] * n for key, n in
             (("c1", 10), ("c2", 12), ("c3", 9))}
    gap, used = csp.cohort_gap(
        ratings, regions, dates, list(regions), region_means
    )
    expected = ((1600.0 - 1540.0) + (1500.0 - 1500.0)) / 2.0
    assert gap == pytest.approx(expected)
    assert used == ("c1", "c2")
    # Only one key qualifies -> Δ = 0 and no keys used.
    gap_one, used_one = csp.cohort_gap(
        ratings, regions, dates, ["c1", "c3"], region_means
    )
    assert gap_one == 0.0
    assert used_one == ()


def test_tier2_region_references_filters_and_top_n():
    # Region emea has 5 qualifying teams (top 4 averaged in), one
    # team below the 15-map minimum and one stale (outside 365 days).
    as_of = _ts("2026-08-05T00:00:00")
    recent = [_ts("2026-07-01")] * 15
    ratings = {
        "e1": 1900.0, "e2": 1800.0, "e3": 1700.0, "e4": 1600.0,
        "e5": 1500.0, "low": 2100.0, "stale": 2200.0,
        "c1": 1650.0, "c2": 1550.0,
    }
    regions = {
        "e1": "emea", "e2": "emea", "e3": "emea", "e4": "emea",
        "e5": "emea", "low": "emea", "stale": "emea",
        "c1": "china", "c2": "china",
    }
    dates = {
        "e1": recent, "e2": recent, "e3": recent, "e4": recent,
        "e5": recent,
        "low": [_ts("2026-07-01")] * 14,  # below min_tier2_maps
        "stale": [_ts("2025-07-01")] * 20,  # outside 365 days
        "c1": [_ts("2026-07-01")] * 15,
        "c2": [_ts("2026-07-01")] * 15,  # fewer than N qualifiers
    }
    refs = csp.tier2_region_references(
        ratings, regions, dates, as_of
    )
    assert refs["emea"] == pytest.approx(
        (1900.0 + 1800.0 + 1700.0 + 1600.0) / 4.0
    )
    assert refs["china"] == pytest.approx((1650.0 + 1550.0) / 2.0)


def _starter(player_id, source, team_id,
             league_ratings=None, league_regions=None,
             tier2_ratings=None, tier2_regions=None,
             tier2_references=None, anchors=None, params=None):
    """Build one ``StarterValue`` through :func:`starter_value`.

    Args:
        player_id: The starter's player id.
        source: The last team's source or None.
        team_id: The last team's id or None.
        league_ratings: Optional league ratings mapping.
        league_regions: Optional league region mapping.
        tier2_ratings: Optional tier-2 ratings mapping.
        tier2_regions: Optional tier-2 region mapping.
        tier2_references: Optional region -> M_r mapping.
        anchors: Optional region -> anchor mapping.
        params: Optional :class:`PriorParams`.

    Returns:
        The :class:`StarterValue` returned by :func:`starter_value`.

    Raises:
        ValueError: Propagated from :func:`starter_value`.
    """
    return csp.starter_value(
        player_id,
        source,
        team_id,
        league_ratings or {},
        league_regions or {},
        tier2_ratings or {},
        tier2_regions or {},
        tier2_references or {},
        anchors or {},
        csp.DEFAULT_PARAMS if params is None else params,
    )


def test_starter_value_league_tier2_and_none():
    # League starter takes its as-of league Elo; tier-2 starter maps
    # onto the region anchor with slope 0.5; no appearance is unvalued.
    league = _starter(
        "p1", "league", "L1",
        league_ratings={"L1": 1585.0},
        league_regions={"L1": "emea"},
    )
    assert league.value == pytest.approx(1585.0)
    assert league.team_region == "emea"
    tier2 = _starter(
        "p2", "tier2", "T1",
        tier2_ratings={"T1": 1700.0},
        tier2_regions={"T1": "emea"},
        tier2_references={"emea": 1600.0},
        anchors={"emea": 1500.0},
    )
    assert tier2.value == pytest.approx(1500.0 + 0.5 * (1700.0 - 1600.0))
    assert tier2.source == "tier2"
    assert tier2.team_region == "emea"
    none_starter = _starter("p3", None, None)
    assert none_starter.source is None
    assert none_starter.value is None
    assert none_starter.team_id is None


def test_starter_value_undefined_reference_and_unrated_tier2():
    # Undefined M_r or an unrated tier-2 team => x_i = T_r.
    anchors = {"emea": 1520.0}
    no_ref = _starter(
        "p1", "tier2", "T1",
        tier2_ratings={"T1": 1750.0},
        tier2_regions={"T1": "emea"},
        anchors=anchors,
    )
    assert no_ref.value == pytest.approx(1520.0)
    unrated = _starter(
        "p2", "tier2", "T2",
        tier2_regions={"T2": "emea"},
        tier2_references={"emea": 1600.0},
        anchors=anchors,
    )
    assert unrated.value == pytest.approx(1520.0)
    # Unknown region anchor => unvalued, not an error.
    no_anchor = _starter(
        "p3", "tier2", "T3",
        tier2_ratings={"T3": 1750.0},
        tier2_regions={"T3": "pacific"},
        tier2_references={"pacific": 1600.0},
        anchors=anchors,
    )
    assert no_anchor.value is None
    # A league key with no as-of rating is unvalued.
    no_rating = _starter("p4", "league", "L2")
    assert no_rating.value is None
    with pytest.raises(ValueError):
        _starter("p5", "other", "X")


def test_combine_prior_league_only_tier2_only_mixed_none():
    # League-only, tier-2-only, mixed and no valued starters all feed
    # combine_prior; none returns the anchor unchanged.
    anchor = 1500.0
    league_only = csp.combine_prior(
        "k1", "2026-08-05", "emea", 1580.0, 80.0, anchor,
        [_starter("p1", "league", "L1", league_ratings={"L1": 1700.0},
                  league_regions={"L1": "emea"}),
         _starter("p2", "league", "L2", league_ratings={"L2": 1600.0},
                  league_regions={"L2": "emea"})],
    )
    assert league_only.n_valued == 2
    assert league_only.raw_mean == pytest.approx(1650.0)
    assert league_only.weight == pytest.approx(2.0 / 7.0)
    assert league_only.prior == pytest.approx(
        anchor + (2.0 / 7.0) * (1650.0 - anchor)
    )
    tier2_only = csp.combine_prior(
        "k2", "2026-08-05", "emea", 1580.0, 80.0, anchor,
        [_starter("p1", "tier2", "T1", tier2_ratings={"T1": 1700.0},
                  tier2_regions={"T1": "emea"},
                  tier2_references={"emea": 1600.0},
                  anchors={"emea": anchor})],
    )
    assert tier2_only.n_valued == 1
    assert tier2_only.raw_mean == pytest.approx(1550.0)
    mixed = csp.combine_prior(
        "k3", "2026-08-05", "emea", 1580.0, 80.0, anchor,
        [_starter("p1", "league", "L1", league_ratings={"L1": 1600.0},
                  league_regions={"L1": "emea"}),
         _starter("p2", "tier2", "T1", tier2_ratings={"T1": 1800.0},
                  tier2_regions={"T1": "emea"},
                  tier2_references={"emea": 1500.0},
                  anchors={"emea": anchor})],
    )
    assert mixed.n_valued == 2
    assert mixed.raw_mean == pytest.approx((1600.0 + 1650.0) / 2.0)
    none_prior = csp.combine_prior(
        "k4", "2026-08-05", "emea", 1580.0, 80.0, anchor,
        [_starter("p1", None, None)],
    )
    assert none_prior.n_valued == 0
    assert none_prior.raw_mean is None
    assert none_prior.weight == 0.0
    assert none_prior.prior == pytest.approx(anchor)


def test_combine_prior_shrink_weight_and_clip():
    # n_v = 0..5 shrink weights are n_v / (n_v + 5); an extreme raw
    # mean is clipped to anchor +/- 200 on both sides.
    anchor = 1500.0
    starters = [
        _starter(f"p{i}", "league", f"L{i}",
                 league_ratings={f"L{i}": 1600.0},
                 league_regions={f"L{i}": "emea"})
        for i in range(5)
    ]
    for n_v in range(6):
        prior = csp.combine_prior(
            "k", "2026-08-05", "emea", 1500.0, 0.0, anchor,
            starters[:n_v],
        )
        assert prior.weight == pytest.approx(n_v / (n_v + 5.0))
        assert prior.prior == pytest.approx(
            anchor + (n_v / (n_v + 5.0)) * (1600.0 - anchor)
        )
    high = csp.combine_prior(
        "k", "2026-08-05", "emea", 1500.0, 0.0, anchor,
        [_starter(f"p{i}", "league", f"L{i}",
                  league_ratings={f"L{i}": 2500.0},
                  league_regions={f"L{i}": "emea"})
         for i in range(5)],
    )
    assert high.prior == pytest.approx(anchor + 200.0)
    low = csp.combine_prior(
        "k", "2026-08-05", "emea", 1500.0, 0.0, anchor,
        [_starter(f"p{i}", "league", f"L{i}",
                  league_ratings={f"L{i}": 1000.0},
                  league_regions={f"L{i}": "emea"})
         for i in range(5)],
    )
    assert low.prior == pytest.approx(anchor - 200.0)


def test_combine_prior_anchor_only_switch():
    # anchor_only (E4) forces the prior to the anchor with zero weight.
    starters = [
        _starter("p1", "league", "L1", league_ratings={"L1": 1900.0},
                 league_regions={"L1": "emea"}),
    ]
    prior = csp.combine_prior(
        "k", "2026-08-05", "emea", 1500.0, 50.0, 1450.0, starters,
        csp.PriorParams(anchor_only=True),
    )
    assert prior.weight == 0.0
    assert prior.prior == pytest.approx(1450.0)
    assert prior.n_valued == 1
    assert prior.raw_mean == pytest.approx(1900.0)


def test_anchor_values_add_region_strength_switch():
    # Default anchors are μ_R - Δ; with add_region_strength (E5) the
    # region offset is added and a missing/gated region adds 0.0.
    means = {"emea": 1600.0, "pacific": 1550.0}
    default = csp.anchor_values(means, 40.0)
    assert default == {"emea": pytest.approx(1560.0),
                       "pacific": pytest.approx(1510.0)}
    with_theta = csp.anchor_values(
        means, 40.0, {"emea": 55.0},
        csp.PriorParams(add_region_strength=True),
    )
    assert with_theta["emea"] == pytest.approx(1615.0)
    assert with_theta["pacific"] == pytest.approx(1510.0)


def test_combine_prior_validation():
    # Negative shrinkage count or clip width is rejected.
    with pytest.raises(ValueError):
        csp.combine_prior(
            "k", "2026-08-05", None, 1500.0, 0.0, 1500.0, [],
            csp.PriorParams(shrink_n0=-1.0),
        )
    with pytest.raises(ValueError):
        csp.combine_prior(
            "k", "2026-08-05", None, 1500.0, 0.0, 1500.0, [],
            csp.PriorParams(max_offset=-1.0),
        )
