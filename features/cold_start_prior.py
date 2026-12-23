"""Pure cold-start prior estimator for new league teams (M55c1).

A pure in-memory library (no table I/O, no CLI) that turns as-of Elo
ratings, league-region memberships and player last-team appearances
into a per-team starting Elo for a cold-start team. It implements the
pre-registered estimator of task 143 (plan D4) and nothing else:

- :func:`region_league_means` — the as-of mean league Elo of a
  region's active keys (the region's strength on the Elo scale).
- :func:`cohort_gap` — the mean gap between the region mean and the
  as-of Elo of previously promoted (2025 Ascension) teams.
- :func:`anchor_values` — the region anchor ``T_R = μ_R - Δ`` (plus
  the optional exploratory region-strength offset).
- :func:`tier2_region_references` — the top-``N`` tier-2 reference
  rating per region.
- :func:`starter_value` — one starter's carried-over value ``x_i``.
- :func:`combine_prior` — the shrunk, clipped team prior.

Every input is a plain dict or sequence (ratings keyed by team id,
parsed dates keyed by team id); the module imports only the standard
library, numpy/pandas and (for nothing else) no sibling feature module,
so it sits as a leaf under ``features/``.

**As-of contract.** The functions never filter by ``as_of`` against
absolute dates except through the two rolling windows the formula
defines (``ACTIVE_DAYS`` for the league mean and the 365-day tier-2
window); every rating and appearance passed in is expected to be
already strictly before ``as_of`` by the caller
(``drivers.cold_start_priors``). ``as_of`` is used only as the
right-hand edge of those two windows.

**Pre-registration.** :data:`DEFAULT_PARAMS` holds the pre-registered
constants. Exploratory arms (E1–E6) are alternative
:class:`PriorParams` values and must never feed back into the
defaults after the first real backtest run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

# The starting Elo of an unanchored league region when no key is active
# (mirrors features.elo.INITIAL_RATING, duplicated here because feature
# modules must not import sibling feature modules).
FALLBACK_REGION_MEAN = 1500.0


@dataclass(frozen=True)
class PriorParams:
    """Every pre-registered constant of the cold-start prior estimator.

    Attributes:
        active_days: Length of the league-mean activity window in days
            (a key is active when it has a completed map in
            ``[t - active_days, t)``).
        cohort_min_maps: Minimum league maps strictly before ``t`` for
            a 2025-Ascension cohort key to qualify for ``Δ(t)``.
        cohort_min: Minimum number of qualifying cohort keys for
            ``Δ(t)`` to be the mean gap; otherwise ``Δ(t) = 0``.
        ascension_2025_event_ids: The compact tier-2 event ids of the
            four 2025 Ascension events (Americas, EMEA, Pacific,
            China).
        top_n: Number of top tier-2 teams averaged into ``M_r(t)``
            (fewer are used when fewer qualify).
        min_tier2_maps: Minimum tier-2 maps in the rolling window for
            a tier-2 team to qualify for ``M_r(t)``.
        tier2_window_days: Length of the tier-2 rolling reference
            window in days.
        tier2_slope: Slope applied to ``E_2(T, t) - M_r(t)`` when
            mapping a tier-2 team onto the league scale.
        shrink_n0: Shrinkage prior count: ``w = n_v / (n_v + n0)``.
        max_offset: Clip half-width in Elo points around the anchor.
        anchor_only: Exploratory switch (E4): when true the prior is
            the anchor ``T_R`` for every key (weight zero).
        add_region_strength: Exploratory switch (E5): when true the
            anchor gains the region-strength offset ``θ_R(t)``.
        fallback_region_mean: The region mean used when no league key
            of that region is active (``1500``).
    """

    active_days: int = 120
    cohort_min_maps: int = 10
    cohort_min: int = 2
    ascension_2025_event_ids: tuple[int, ...] = (2534, 2519, 2535, 2648)
    top_n: int = 4
    min_tier2_maps: int = 15
    tier2_window_days: int = 365
    tier2_slope: float = 0.5
    shrink_n0: float = 5.0
    max_offset: float = 200.0
    anchor_only: bool = False
    add_region_strength: bool = False
    fallback_region_mean: float = FALLBACK_REGION_MEAN


DEFAULT_PARAMS = PriorParams()


@dataclass(frozen=True)
class StarterValue:
    """One starter's carried-over value for the team prior.

    Attributes:
        player_id: The starter's player id.
        source: The last team's source (``"league"``, ``"tier2"``) or
            ``None`` when the player has no as-of appearance.
        team_id: The last team's id in that source's id namespace, or
            ``None`` when there is no appearance.
        team_region: The last team's region (the league team's region,
            or the tier-2 team's latest-match region), or ``None``.
        value: The starter's Elo value ``x_i``, or ``None`` when the
            starter is unvalued.
    """

    player_id: str
    source: str | None
    team_id: str | None
    team_region: str | None
    value: float | None


@dataclass(frozen=True)
class ColdStartPrior:
    """The computed cold-start prior for one feature key.

    Attributes:
        key: The feature key the prior belongs to.
        as_of: The as-of value passed in (the caller's cutoff label).
        region: The key's league region, or ``None`` when unknown.
        region_mean: ``μ_R(as_of)`` in Elo points.
        cohort_gap: ``Δ(as_of)`` in Elo points.
        anchor: ``T_R(as_of)`` in Elo points (the unshrunk anchor).
        n_valued: Number of starters with a value ``x_i``.
        raw_mean: The mean of the valued starters' ``x_i``, or ``None``
            when ``n_valued == 0``.
        weight: The shrinkage weight ``w = n_v / (n_v + n0)`` (``0.0``
            when ``anchor_only`` or ``n_valued == 0``).
        prior: The resulting starting Elo for the key.
        starters: The per-starter :class:`StarterValue` records in
            input order.
    """

    key: str
    as_of: object
    region: str | None
    region_mean: float
    cohort_gap: float
    anchor: float
    n_valued: int
    raw_mean: float | None
    weight: float
    prior: float
    starters: tuple[StarterValue, ...]


def region_league_means(
    ratings: Mapping[str, float],
    regions: Mapping[str, str],
    map_dates: Mapping[str, Sequence],
    as_of,
    params: PriorParams = DEFAULT_PARAMS,
) -> dict[str, float]:
    """Compute the as-of mean league Elo per region.

    For each region ``R`` appearing in ``regions``, averages the as-of
    Elo ``ratings[key]`` over the *active* keys of ``R``: keys with
    ``regions[key] == R`` and at least one league map dated in
    ``[as_of - active_days, as_of)`` (from ``map_dates[key]``). A key
    absent from ``ratings`` is skipped (it has no as-of map). A region
    with no active key gets ``params.fallback_region_mean``.

    Args:
        ratings: As-of league Elo per feature key (a key absent from
            the dict has no as-of map).
        regions: Static feature key -> league region mapping.
        map_dates: Feature key -> sequence of parsed dates of that
            key's completed league maps strictly before ``as_of``.
        as_of: The as-of cutoff (parsed timestamp) defining the window
            right edge and the activity start.
        params: The pre-registered estimator constants.

    Returns:
        A dict mapping every region present in ``regions`` to its
        active-key mean Elo (float).

    Raises:
        TypeError: If a date in ``map_dates`` cannot be subtracted
            from ``as_of`` by :class:`pandas.Timedelta` (propagated
            from pandas arithmetic on a malformed input).
    """
    window_start = as_of - pd.Timedelta(days=int(params.active_days))
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for region in regions.values():
        sums.setdefault(region, 0.0)
        counts.setdefault(region, 0)
    for key, region in regions.items():
        if key not in ratings:
            continue
        dates = map_dates.get(key)
        if dates is None or len(dates) == 0:
            continue
        active = any(
            date >= window_start and date < as_of for date in dates
        )
        if not active:
            continue
        sums[region] += float(ratings[key])
        counts[region] += 1
    means: dict[str, float] = {}
    for region, total in sums.items():
        if counts[region] == 0:
            means[region] = float(params.fallback_region_mean)
        else:
            means[region] = total / counts[region]
    return means


def cohort_gap(
    ratings: Mapping[str, float],
    regions: Mapping[str, str],
    map_dates: Mapping[str, Sequence],
    cohort_keys: Sequence[str],
    region_means: Mapping[str, float],
    params: PriorParams = DEFAULT_PARAMS,
) -> tuple[float, tuple[str, ...]]:
    """Compute the as-of Ascension cohort gap ``Δ(t)``.

    A cohort key qualifies when it has at least
    ``params.cohort_min_maps`` league maps strictly before ``as_of``
    (``len(map_dates[key])``), has an as-of rating, and has a region
    mean. The gap is the mean over qualifying keys of
    ``μ_{R_c} - E_L(c)``. When fewer than ``params.cohort_min`` keys
    qualify, the gap is ``0.0`` and no keys are reported as used.

    Args:
        ratings: As-of league Elo per feature key.
        regions: Static feature key -> league region mapping.
        map_dates: Feature key -> sequence of parsed dates of that
            key's completed league maps strictly before ``as_of``.
        cohort_keys: Candidate cohort keys (the caller selects the
            static 2025-Ascension, non-debut universe).
        region_means: Region -> as-of mean from
            :func:`region_league_means`.
        params: The pre-registered estimator constants.

    Returns:
        A ``(gap, used_keys)`` tuple: the mean gap in Elo points
        (``0.0`` when fewer than ``cohort_min`` keys qualify) and the
        sorted tuple of qualifying keys that entered the mean.

    Raises:
        Nothing (total for dict/sequence inputs).
    """
    gaps: list[float] = []
    used: list[str] = []
    for key in sorted(set(cohort_keys)):
        region = regions.get(key)
        if region is None or region not in region_means:
            continue
        if key not in ratings:
            continue
        dates = map_dates.get(key)
        n_maps = 0 if dates is None else len(dates)
        if n_maps < int(params.cohort_min_maps):
            continue
        gaps.append(
            float(region_means[region]) - float(ratings[key])
        )
        used.append(key)
    if len(used) < int(params.cohort_min):
        return 0.0, ()
    return sum(gaps) / len(gaps), tuple(used)


def anchor_values(
    region_means: Mapping[str, float],
    gap: float,
    region_strengths: Mapping[str, float] | None = None,
    params: PriorParams = DEFAULT_PARAMS,
) -> dict[str, float]:
    """Compute the per-region anchor ``T_R = μ_R - Δ (+ θ_R)``.

    The exploratory ``add_region_strength`` switch (E5) adds
    ``θ_R(t)`` to each region's anchor; a region absent from
    ``region_strengths`` (a gated or missing region) contributes
    exactly ``0.0``.

    Args:
        region_means: Region -> as-of mean from
            :func:`region_league_means`.
        gap: The cohort gap ``Δ(t)`` from :func:`cohort_gap`.
        region_strengths: Optional region -> ``θ_R(t)`` mapping used
            only when ``params.add_region_strength`` is true.
        params: The pre-registered estimator constants.

    Returns:
        A dict mapping every region in ``region_means`` to its anchor
        in Elo points.

    Raises:
        Nothing (total for mapping inputs).
    """
    strengths = region_strengths or {}
    anchors: dict[str, float] = {}
    for region, mean in region_means.items():
        anchor = float(mean) - float(gap)
        if params.add_region_strength:
            anchor += float(strengths.get(region, 0.0))
        anchors[region] = anchor
    return anchors


def tier2_region_references(
    tier2_ratings: Mapping[str, float],
    tier2_regions: Mapping[str, str],
    tier2_map_dates: Mapping[str, Sequence],
    as_of,
    params: PriorParams = DEFAULT_PARAMS,
) -> dict[str, float]:
    """Compute the top-N tier-2 reference rating per region.

    A tier-2 team qualifies for its region when its latest compact
    match before ``as_of`` gives it a region (``tier2_regions``), it
    has an as-of Elo (``tier2_ratings``) and it has at least
    ``params.min_tier2_maps`` tier-2 maps dated in
    ``[as_of - tier2_window_days, as_of)`` (``tier2_map_dates``). For
    each region the qualifying teams are sorted by Elo descending
    (ties by team id) and the top ``params.top_n`` (or fewer) are
    averaged. A region with no qualifying team is absent from the
    result (``M_r`` undefined).

    Args:
        tier2_ratings: Tier-2 team id -> as-of flat tier-2 Elo.
        tier2_regions: Tier-2 team id -> region of its latest compact
            match strictly before ``as_of``.
        tier2_map_dates: Tier-2 team id -> sequence of parsed dates of
            that team's completed tier-2 maps strictly before
            ``as_of``.
        as_of: The as-of cutoff (parsed timestamp).
        params: The pre-registered estimator constants.

    Returns:
        A dict mapping each qualifying region to its reference ``M_r``
        in tier-2 Elo points.

    Raises:
        TypeError: If a date in ``tier2_map_dates`` cannot be
            compared with the window edge (propagated from pandas).
    """
    window_start = as_of - pd.Timedelta(days=int(params.tier2_window_days))
    by_region: dict[str, list[tuple[float, str]]] = {}
    for team_id, rating in tier2_ratings.items():
        region = tier2_regions.get(team_id)
        if region is None:
            continue
        dates = tier2_map_dates.get(team_id)
        if dates is None:
            continue
        in_window = sum(
            1
            for date in dates
            if date >= window_start and date < as_of
        )
        if in_window < int(params.min_tier2_maps):
            continue
        by_region.setdefault(region, []).append(
            (-float(rating), str(team_id))
        )
    references: dict[str, float] = {}
    for region, entries in by_region.items():
        entries.sort()
        top = entries[: int(params.top_n)]
        references[region] = sum(-neg for neg, _ in top) / len(top)
    return references


def starter_value(
    player_id: str,
    source: str | None,
    team_id: str | None,
    league_ratings: Mapping[str, float],
    league_regions: Mapping[str, str],
    tier2_ratings: Mapping[str, float],
    tier2_regions: Mapping[str, str],
    tier2_references: Mapping[str, float],
    anchors: Mapping[str, float],
    params: PriorParams = DEFAULT_PARAMS,
) -> StarterValue:
    """Compute one starter's carried-over value ``x_i``.

    - No appearance (``source`` is ``None``) or no team id yields an
      unvalued :class:`StarterValue`.
    - A league last team ``L`` takes ``x_i = E_L(L, t)``; when the
      league key has no as-of rating the starter is unvalued.
    - A tier-2 last team ``T`` of region ``r`` takes
      ``T_r + tier2_slope * (E_2(T, t) - M_r(t))`` when both its
      as-of tier-2 rating and the region reference exist, otherwise
      ``T_r``; when ``r`` has no anchor the starter is unvalued.

    Args:
        player_id: The starter's player id.
        source: The last team's source (``"league"``, ``"tier2"``) or
            ``None``.
        team_id: The last team's id in that source's namespace, or
            ``None``.
        league_ratings: Feature key -> as-of league Elo.
        league_regions: Feature key -> static league region.
        tier2_ratings: Tier-2 team id -> as-of tier-2 Elo.
        tier2_regions: Tier-2 team id -> latest-match region.
        tier2_references: Region -> ``M_r(t)``.
        anchors: Region -> anchor ``T_r`` (already adjusted for the
            optional region-strength switch by :func:`anchor_values`).
        params: The pre-registered estimator constants.

    Returns:
        A :class:`StarterValue`; ``value`` is ``None`` when the
        starter is unvalued.

    Raises:
        ValueError: If ``source`` is not ``None``, ``"league"`` or
            ``"tier2"``.
    """
    if source is None or team_id is None:
        return StarterValue(
            player_id=str(player_id),
            source=None,
            team_id=None,
            team_region=None,
            value=None,
        )
    if source == "league":
        region = league_regions.get(team_id)
        rating = league_ratings.get(team_id)
        value = None if rating is None else float(rating)
        return StarterValue(
            player_id=str(player_id),
            source="league",
            team_id=str(team_id),
            team_region=region,
            value=value,
        )
    if source == "tier2":
        region = tier2_regions.get(team_id)
        anchor = None if region is None else anchors.get(region)
        value: float | None
        if anchor is None:
            value = None
        else:
            base = float(anchor)
            tier2_rating = tier2_ratings.get(team_id)
            reference = (
                None if region is None
                else tier2_references.get(region)
            )
            if tier2_rating is not None and reference is not None:
                value = base + float(params.tier2_slope) * (
                    float(tier2_rating) - float(reference)
                )
            else:
                value = base
        return StarterValue(
            player_id=str(player_id),
            source="tier2",
            team_id=str(team_id),
            team_region=region,
            value=value,
        )
    raise ValueError(
        "starter source must be 'league', 'tier2' or None, got "
        f"{source!r}"
    )


def combine_prior(
    key: str,
    as_of,
    region: str | None,
    region_mean: float,
    cohort_gap_value: float,
    anchor: float,
    starters: Sequence[StarterValue],
    params: PriorParams = DEFAULT_PARAMS,
) -> ColdStartPrior:
    """Combine starter values into a shrunk, clipped team prior.

    ``n_v`` is the number of valued starters and ``x̄`` their mean.
    The weight is ``w = n_v / (n_v + shrink_n0)`` (zero when
    ``params.anchor_only`` is true), and the raw candidate is
    ``anchor + w * (x̄ - anchor)``, clipped to
    ``[anchor - max_offset, anchor + max_offset]``. With no valued
    starter (or ``anchor_only``) the prior is the anchor itself.

    Args:
        key: The feature key.
        as_of: The as-of cutoff label, stored on the result unchanged.
        region: The key's league region, or ``None``.
        region_mean: ``μ_R(t)`` reported on the result.
        cohort_gap_value: ``Δ(t)`` reported on the result.
        anchor: The anchor ``T_R(t)`` (already adjusted for the
            optional region-strength switch).
        starters: The per-starter :class:`StarterValue` records.
        params: The pre-registered estimator constants.

    Returns:
        A :class:`ColdStartPrior` holding the intermediate values and
        the final prior in Elo points.

    Raises:
        ValueError: If ``params.shrink_n0`` is negative (a negative
            prior count is not a valid shrinkage) or
            ``params.max_offset`` is negative.
    """
    if params.shrink_n0 < 0.0:
        raise ValueError(
            f"shrink_n0 must be >= 0, got {params.shrink_n0!r}"
        )
    if params.max_offset < 0.0:
        raise ValueError(
            f"max_offset must be >= 0, got {params.max_offset!r}"
        )
    base = float(anchor)
    starter_tuple = tuple(starters)
    valued = [
        float(starter.value)
        for starter in starter_tuple
        if starter.value is not None
    ]
    n_valued = len(valued)
    if n_valued == 0:
        raw_mean: float | None = None
        weight = 0.0
        prior = base
    else:
        raw_mean = sum(valued) / n_valued
        if params.anchor_only:
            weight = 0.0
        else:
            weight = n_valued / (n_valued + params.shrink_n0)
        candidate = base + weight * (raw_mean - base)
        lower = base - float(params.max_offset)
        upper = base + float(params.max_offset)
        prior = min(max(candidate, lower), upper)
    return ColdStartPrior(
        key=key,
        as_of=as_of,
        region=region,
        region_mean=float(region_mean),
        cohort_gap=float(cohort_gap_value),
        anchor=base,
        n_valued=n_valued,
        raw_mean=raw_mean,
        weight=float(weight),
        prior=float(prior),
        starters=starter_tuple,
    )
