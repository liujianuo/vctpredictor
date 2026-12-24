"""Sequential Elo ratings and team-parity differentials (roadmap M14).

A pure in-memory library that replays every finished map in
chronological order and produces, for any as-of cutoff date, each
team's Elo rating as well as the signed and absolute rating
differential between two teams (the parity feature the overtime model,
M15/M20, needs). Like the rest of ``features/``, this module has no CLI,
no ``argparse`` entry point, and no file I/O of its own — it operates
on the already-materialised ``matches_df``/``maps_df`` DataFrames a
caller passes in.

**Leakage contract (the hard requirement).** Elo is sequential:
``rating(team, t)`` depends on every prior map's outcome, not a fixed
window. An as-of query therefore replays the *entire league's* finished
maps in true global chronological order, filtered to rows dated
**strictly before** the query date — reusing ``utils.asof``'s own date
parsing and strict-``<`` boundary conventions so this module's cutoff
semantics are byte-for-byte identical to every other as-of consumer,
not a second reimplementation that could drift. The boundary is
enforced by construction (filter-then-replay), not by trusting the
replay loop to stop itself. A map dated equal to or after the query
date is never replayed, for any team, so no rating used in a query can
have seen its own or any later outcome.

**Approach: full deterministic replay, not an incremental cache.** Each
query is O(all history) rather than O(1): the filter below is computed
from scratch, then the whole surviving sequence is folded through the
Elo update rule. This is a deliberate, documented performance tradeoff
(acceptable at v1's 244-map scale, matching ``utils.asof``'s own
"correctness first" stance). A running-state snapshot table
(one row per team per map, rating *after* that map, queried by "last
snapshot strictly before the cutoff") is a valid equivalent design and
a good future performance follow-up, but it is *not* built here to
avoid a subtle staleness/off-by-one bug in a cache-invalidation path
the size budget does not justify.

**Resolved design decisions (do not re-derive in later milestones):**

- **Initial rating 1500** and **fixed K-factor 32** are conventional
  Elo defaults chosen in the absence of roadmap guidance; they are
  isolated as module constants (:data:`INITIAL_RATING`,
  :data:`DEFAULT_K`), not magic numbers, so a later change is a
  one-line diff.
- **No K-factor cross-validation in M14.** Unlike M13's ``select_k``,
  roadmap M14 asks for a rating and a parity feature, not a tuned
  update rule. A future milestone (or a revision of M20) may add a
  ``select_k`` analogue that scores candidate K values by the log loss
  of :func:`_expected_score` against held-out map outcomes via
  walk-forward CV — recorded here so it is a known gap, not a silent
  omission.
- **Global Elo, not per-map-name.** Roadmap says "a sequential rating",
  singular, and does not mention per-map splitting (contrast M13, which
  is explicitly per-map-name). One rating per team, updated by every
  map regardless of which map it was played on. A "per-map-name Elo"
  variant is a candidate future extension, explicitly out of scope here.
- **Per-map updates, not per-match.** A Bo3/Bo5 match contributes one
  update per finished map, each treating that individual map as a fresh
  binary outcome with the *pre-update* ratings of both sides feeding
  the expected score.
- **No home-field/first-pick advantage term.** VCT has no venue home
  team; the expected score uses the raw rating difference only.
- **Win/loss from scores, never the ``winner`` column.** As M13
  established, ``maps.parquet["winner"]`` is a display team-name string
  (e.g. ``"FNATIC"``), not a stable ``"team1"``/``"team2"`` marker.
  Team 1 won a map iff ``team1_score > team2_score``; team 2 won
  otherwise. A tied map raises ``ValueError`` (a finished map must have
  a winner; a draw score is never a live code path and is not silently
  defined). A finished map with a null/NaN ``team1_score`` or
  ``team2_score`` also raises ``ValueError`` *before* the tie check:
  NaN compares neither equal nor greater to anything (including
  itself), so an unguarded comparison would silently record team 2 as
  the winner — the guard makes that fail loudly instead.
- **Same-date tie-break is ``(date, match_id, map_index)``.** ``date``
  and ``match_id`` match ``utils.splits._chronological_order``'s
  existing convention; ``map_index`` (0-indexed per match in M8's
  ``maps.parquet``) is the necessary third key because multiple maps
  share one match timestamp and must replay in the order they were
  actually played. This total order is asserted deterministic via a
  repeated-run test.

**Data-shape findings (re-derived against real ``data/v1``, item 1):**

- ``maps.parquet`` carries ``map_index``, 0-indexed per ``match_id``
  (confirmed: ``[0,1,2]``, ``[0,1]`` sequences per match).
- ``utils.asof.maps_as_of`` retains ``map_index`` in its output (it is
  an inner merge of ``maps_df`` against a small join frame, so every
  original ``maps_df`` column survives). Verified empirically for
  ``data/v1``.
- No map row has ``team1_score == team2_score`` (0 ties in v1); the
  tie guard is defensive fail-loudly coverage, not a live-data fix.
- No map row has a non-null ``winner`` with a null ``team1_score`` or
  ``team2_score`` (0 such rows in v1); the null-score guard added in
  task 017 is defensive fail-loudly coverage, not a live-data fix.

**Module docstring note on the league-wide filter (item 2).**
``utils.asof``'s filters are single-team by design, so this module
writes its own small league-wide filter (:func:`_league_maps_as_of`)
that mirrors ``matches_as_of``'s completed + strictly-before boolean
masks *without* the team-id mask, then inner-joins to ``maps_df`` with
the same finished-map (``winner.notna()``) filter ``maps_as_of``
applies. The duplication is ~3 lines of boolean-mask logic and is a
conscious choice: bending the existing single-team API into a
multi-team shape it was not designed for would be more fragile than a
two-mask duplicate. A candidate ``matches_as_of_all``/
``maps_as_of_all`` (all-teams) extension of ``utils.asof`` is flagged
for a later milestone if a third consumer appears.

**Region offset (M47.1b) — cross-region forecasting minimum.** A
Champions map between teams from different leagues needs an Elo-scale
correction the raw differential cannot supply. The offset is a ridge
Bradley-Terry fit, in Elo points, from cross-region maps played
strictly before the row date, shrunk toward 0. The design decisions
are:

- **Team league region** (:func:`team_league_regions`) is a static
  franchise attribute read from all completed matches with a non-null
  ``region`` other than ``"international"``: exactly one region per
  team, two or more raise ``ValueError``. It uses all league rows, not
  as-of rows (no results are used; Masters Santiago precedes every
  2026 league match). A team with no league match is unknown.
- **Fit as of D** (:func:`region_offsets_as_of`) uses cross-region
  maps: finished maps of completed matches dated strictly before D
  whose two teams have known, different league regions. For each map,
  ``y = 1`` if team1 won and ``d`` is the as-of Elo differential from
  :func:`batched_elo_differential`. The minimised objective is
  ``sum_i NLL(y_i, sigma(s * (d_i + o[r1_i] - o[r2_i]))) + sum_r o_r^2
  / (2 * sd^2)`` with ``s = ln(10)/400``; a sum (not mean), so ``sd``
  is a real Gaussian prior SD in Elo points. Newton's method from
  ``o = 0`` stops at ``max|step| < 1e-10`` within 100 iterations;
  non-convergence raises ``ValueError``. The ridge picks the
  minimum-norm solution of the constant-shift invariance, so offsets
  sum to ~0 on a connected graph.
- **Default prior SD** :data:`REGION_OFFSET_PRIOR_SD = 50.0` Elo
  points is chosen a priori (not tuned on Champions, which stays held
  out). ``sd = 0.0`` disables the offset (all zeros, the no-offset
  baseline arm and the P32 switch). A region with no cross maps gets
  exactly 0.0; disconnected components are reported by the
  connectivity fields on :class:`RegionOffsets`; an unknown team or a
  same-region pairing gets adjustment exactly 0.0.
- **Fast path / v1 invariance.** If the matches table has no
  ``region`` column, or fewer than two distinct league regions among
  completed matches, the adjustment is skipped entirely and the
  Elo column is returned untouched. v1 (``region == "emea"``
  everywhere) always takes this path, so its design matrix and every
  downstream artifact stay bit-identical.
- **Single-row memoisation.** :func:`region_offsets_as_of` memoises
  results in a module-level dict keyed by ``(id(matches_df),
  id(maps_df), date, k, initial_rating, prior_sd)`` storing
  ``(matches_df, maps_df, result)`` and verifying ``is`` identity on a
  hit (pinning the frames, the same accepted pattern as
  ``utils.asof.cached_parsed_date_column``). The cache is capped at
  4,096 entries and cleared when full.
- **Region strength (M48) and rating-graph connectivity (M47.5).**
  A hierarchical, as-of region-strength estimator extends the M47.1b
  offset without changing it. It fits a ridge Bradley-Terry model on
  the same cross-region map table (maps dated strictly before the
  query, conditioned on the as-of Elo differential ``d``): a region
  all-time offset ``a_r ~ N(0, tau_all^2)`` plus a region-season
  deviation ``b_{r,y} ~ N(0, tau_season^2)`` for each season ``y``
  that appears among the cutoff's cross maps, with the effective
  offset ``theta_r = a_r + b_{r,y*}`` for the query season ``y*``
  (``b = 0`` when the query season has no cross maps yet). Shrinkage
  therefore runs region-season -> region all-time -> 0. Season is the
  calendar year of the map date and of the query date. Defaults are
  ``REGION_STRENGTH_TAU_ALL = 40.0`` and
  ``REGION_STRENGTH_TAU_SEASON = 30.0``; the combined prior SD is
  ``sqrt(40^2 + 30^2) = 50``, matching the production offset prior SD.
  With one season, ``theta = a + b`` has marginal prior
  ``N(0, tau_all^2 + tau_season^2)``, so the MAP ``theta`` equals the
  existing ridge fit at ``SD = sqrt(tau_all^2 + tau_season^2)`` (the
  single-season identity). The estimator is exposed as
  ``region_strength_as_of`` returning a ``RegionStrength`` with
  posterior SDs, shrinkage, effective map counts and the region-graph
  connectivity diagnostics (M47.5), and as
  ``batched_region_strength_diff``. A connectivity gate uses the
  largest region-graph component as the main component (ties broken
  by cross-map count; a remaining tie gates every region); regions
  outside it are gated to ``theta = 0`` so an unanchored cluster
  cannot carry a confident wrong number. The gate applies only to
  this estimator, never to ``region_offsets_as_of`` or the ``sd*``
  configs.
  **Selection effect (named assumption).** Teams at international
  events are their region's best, so ``theta`` estimates the
  top-team (qualified) gap. The BT fit conditions on as-of Elo, so
  ``theta`` is the residual gap after each team's within-region
  standing, not a raw region win rate; cross-region pairs in this
  corpus exist only at international events between qualified teams,
  the same population ``theta`` was fitted on, so the map model does
  not extrapolate to mid-table teams; the hierarchical prior is the
  shrinkage (tau 40 / 30 Elo, equal a priori to the audited production
  SD); and as a separate feature the column's coefficient is learned,
  so a mis-scaled ``theta`` is rescaled by the data rather than forced
  through the Elo slope. No extra conservative multiplier is applied
  because cross-region predictions are under-confident. Applying
  ``theta`` to a non-qualified team (for example inside M48b's
  expected probabilities for a cross map) is an extrapolation; in the
  current corpus that case cannot arise because league maps are
  same-region and ``theta`` cancels.
  **M48b hook.** ``batched_expected_win_probability`` returns
  ``sigma(s * (raw_elo_diff + region_strength_diff))`` per row as of
  each row's own date (strict ``<``); M48b calls it on its past-map
  rows to score results against expectation. Because feature modules
  may not import sibling feature modules, M48b must either put its
  residual builders in this module or compose them in
  ``models._shared``.

**Cold-start initial ratings (M55c1).** Every replay entry point accepts
an additive keyword-only ``initial_ratings`` mapping (feature key ->
starting Elo) that replaces ``initial_rating`` for those keys only, at
their first appearance in the fold and as the value for a side with no
history. ``None`` or an empty mapping is bit-identical to today. Only
the Elo path is threaded: the region-offset helpers
(``region_offsets_as_of`` and its siblings) are not, because the live
``m48_sep_wide`` form uses ``fold_prior_sd = 0.0``.

**M46b churn regression (task 154).** An opt-in, one-shot
churn-scaled regression of a continued identity's rating immediately
before its season opener: ``r <- r - rho * churn * (r - initial)``
with the global initial rating as target. Events are one per
``(identity key T, season S)`` built from 152's opener definition
(own-match opener, overrides applied, prev strictly earlier in date
and season); a new identity has no prior entry under its key, so it
gets no event: it starts at the global mean (or its M55 cold-start
prior live), so regressing it would double-count that prior and its
two cases are disjoint per (identity, season). Churn-0 events are
emitted for counting but skipped by the arithmetic. Events enter the
fold immediately before T's first map of the opener match (or its
next map when the opener has no finished map for T), tracked by a
per-team applied pointer; at query time the opener's own rows see the
event (same-match opener timing, no outcome data), rows before the
opener never do, and later rows already carry it in the ledger rating
exactly once. ``churn_regression`` is exclusive with a non-``None``
``season_policy`` (ValueError). The None path is byte-identical to
today, batched and single-row results are bit-identical, and the
single-row ``region_strength_as_of``/``ratings_as_of``/``elo_rating``
helpers are not threaded (147 precedent; serving out of scope).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils import asof

# Elo constants, isolated so a later change is a one-line diff.
INITIAL_RATING = 1500.0
DEFAULT_K = 32.0

# Column names this module reads from the M8 maps table. ``team1_id``,
# ``team2_id``, ``date`` and ``status`` come from the matches table via
# ``utils.asof``'s constants; the score columns and ``map_index`` are
# M8's maps-table columns, named here once so functions and tests share
# one spelling.
MAP_INDEX_COL = "map_index"
TEAM1_SCORE_COL = "team1_score"
TEAM2_SCORE_COL = "team2_score"

# The columns :func:`_league_maps_as_of` needs on each table.
_MATCHES_REQUIRED = (
    asof.MATCH_ID_COL,
    asof.TEAM1_ID_COL,
    asof.TEAM2_ID_COL,
    asof.DATE_COL,
    asof.STATUS_COL,
)
_MAPS_REQUIRED = (
    asof.MATCH_ID_COL,
    asof.WINNER_COL,
    MAP_INDEX_COL,
    TEAM1_SCORE_COL,
    TEAM2_SCORE_COL,
)

# Region-offset constants (M47.1b).
REGION_COL = "region"
INTERNATIONAL_REGION = "international"
REGION_OFFSET_PRIOR_SD = 50.0
REGION_STRENGTH_TAU_ALL = 40.0
REGION_STRENGTH_TAU_SEASON = 30.0
_ELO_SCALE = math.log(10) / 400.0
_OFFSET_MAX_ITER = 100
_OFFSET_TOL = 1e-10
_REGION_OFFSET_CACHE_MAX = 4096

# Module-level memo cache for :func:`region_offsets_as_of`. Each entry
# maps the (id(matches_df), id(maps_df), date, k, initial_rating,
# prior_sd) key to (matches_df, maps_df, result); pinning the frames
# prevents id reuse while the entry is alive. Cleared when full.
_REGION_OFFSET_CACHE: dict[tuple, tuple] = {}


@dataclass(frozen=True)
class EloDifferential:
    """The signed and absolute Elo differential between two teams.

    The single object a caller (M15's team-parity input) consumes so the
    "expose both the signed differential and its absolute value"
    requirement is a literal field pair computed from *one* shared
    replay — never two independent calls a caller could accidentally
    run at different as-of dates.

    Attributes:
        team_a_id: The first queried team's stable id, echoed unchanged.
        team_b_id: The second queried team's stable id, echoed unchanged.
        date: The as-of cutoff, exactly as passed in (original string).
        rating_a: ``team_a_id``'s rating after the replay.
        rating_b: ``team_b_id``'s rating after the replay.
        differential: The signed difference ``rating_a - rating_b``.
        abs_differential: ``abs(differential)``.
    """

    team_a_id: str
    team_b_id: str
    date: str
    rating_a: float
    rating_b: float
    differential: float
    abs_differential: float


@dataclass(frozen=True)
class RegionOffsets:
    """As-of cross-region Elo offsets plus connectivity diagnostics.

    The M47.1b minimal connectivity block (an early slice of M47.5): it
    carries the fitted offsets for every known league region and the
    cross-region map/match graph they were fitted from.

    Attributes:
        date: The as-of cutoff, exactly as passed in (original string).
        prior_sd: The Gaussian prior SD in Elo points used for the
            ridge fit (``0.0`` means disabled: all offsets are 0.0).
        offsets: Every known league region's fitted offset in Elo
            points (``0.0`` when the region has no cross-region maps
            before the cutoff).
        n_cross_maps: Number of cross-region maps dated strictly
            before the cutoff.
        n_cross_matches: Number of distinct matches among those maps.
        maps_by_region: Cross-region map appearances per known league
            region (each cross map counts for both of its regions;
            regions with no cross maps get ``0``).
        pair_maps: Cross-region map counts per unordered region pair,
            keyed ``"a|b"`` with ``a < b``.
        pair_matches: Cross-region match counts per unordered region
            pair, keyed ``"a|b"`` with ``a < b``.
        components: Connected components of the region graph (a region
            with no cross maps is its own singleton); sorted tuple of
            sorted region tuples.
        is_connected: Whether the region graph has at most one
            connected component.
        n_iter: Newton iterations used by the offset fit (``0`` when
            nothing was fitted).
    """

    date: str
    prior_sd: float
    offsets: dict[str, float]
    n_cross_maps: int
    n_cross_matches: int
    maps_by_region: dict[str, int]
    pair_maps: dict[str, int]
    pair_matches: dict[str, int]
    components: tuple[tuple[str, ...], ...]
    is_connected: bool
    n_iter: int


@dataclass(frozen=True)
class RegionStrength:
    """As-of hierarchical region strength plus connectivity diagnostics.

    The M48 estimator result: effective query-season region offsets,
    their posterior uncertainty and shrinkage, effective map counts,
    and the M47.5 region-graph connectivity block.

    Args:
        date: The as-of cutoff string.
        season: Query calendar year.
        tau_all: All-time region prior SD in Elo points.
        tau_season: Region-season deviation prior SD in Elo points.
        offsets: Effective query-season offsets per region.
        all_time: Fitted all-time offsets per region.
        season_deviation: Fitted query-season deviations per region.
        posterior_sd: Posterior SD of theta per region.
        prior_sd_combined: Combined prior SD per region.
        shrinkage: Shrinkage per region.
        n_eff: Effective map counts over all seasons per region.
        n_eff_season: Effective map counts over the query season.
        n_cross_maps: Cross-region map count before the cutoff.
        n_cross_matches: Cross-region match count before the cutoff.
        maps_by_region: Cross map appearances per region.
        pair_maps_by_season: Cross map counts by season and pair.
        pair_matches_by_season: Cross match counts by season and pair.
        components: Region-graph connected components.
        main_component: The main component tuple or None.
        gated_regions: Sorted gated regions tuple.
        is_connected: Whether the region graph is connected.
        n_iter: Newton iteration count.

    Returns:
        Nothing (a frozen dataclass instance constructed by the
            estimator callers).

    Raises:
        Nothing (a frozen dataclass with no validation).

    Attributes:
        date: The as-of cutoff, exactly as passed in (original string).
        season: The query season (calendar year of the cutoff).
        tau_all: The all-time region prior SD in Elo points.
        tau_season: The region-season deviation prior SD in Elo points.
        offsets: Query-season effective offsets ``theta_r`` in Elo
            points; gated regions are exactly ``0.0``.
        all_time: Fitted all-time offsets ``a_r`` (``0.0`` when
            ``tau_all == 0``).
        season_deviation: Fitted query-season deviations
            ``b_{r, season}`` (``0.0`` when the parameter is absent).
        posterior_sd: Posterior SD of ``theta_r`` in Elo points, or
            ``None`` for gated or no-parameter regions.
        prior_sd_combined: Combined prior SD per region
            (``sqrt(tau_all^2 + tau_season^2)`` when a query-season
            deviation parameter exists, else ``tau_all``).
        shrinkage: ``1 - posterior_sd^2 / prior_sd_combined^2`` per
            region, or ``None`` when ``posterior_sd`` is ``None``.
        n_eff: ``4 * sum p_i(1 - p_i)`` over all seasons for each
            region, with ``p`` at the MAP.
        n_eff_season: The same sum over query-season maps only.
        n_cross_maps: Number of cross-region maps dated strictly
            before the cutoff.
        n_cross_matches: Number of distinct matches among those maps.
        maps_by_region: Cross-region map appearances per known league
            region.
        pair_maps_by_season: Season string -> unordered region pair
            ``"a|b"`` -> map count.
        pair_matches_by_season: Season string -> unordered region pair
            ``"a|b"`` -> match count.
        components: Connected components of the region graph.
        main_component: The selected main component (sorted tuple) or
            ``None`` when tied/empty.
        gated_regions: Sorted regions outside the main component
            (all regions when there is no main component).
        is_connected: Whether the region graph has at most one
            connected component.
        n_iter: Newton iterations used by the fit (``0`` when nothing
            was fitted).
    """

    date: str
    season: int
    tau_all: float
    tau_season: float
    offsets: dict[str, float]
    all_time: dict[str, float]
    season_deviation: dict[str, float]
    posterior_sd: dict[str, float | None]
    prior_sd_combined: dict[str, float]
    shrinkage: dict[str, float | None]
    n_eff: dict[str, float]
    n_eff_season: dict[str, float]
    n_cross_maps: int
    n_cross_matches: int
    maps_by_region: dict[str, int]
    pair_maps_by_season: dict[str, dict[str, int]]
    pair_matches_by_season: dict[str, dict[str, int]]
    components: tuple[tuple[str, ...], ...]
    main_component: tuple[str, ...] | None
    gated_regions: tuple[str, ...]
    is_connected: bool
    n_iter: int


@dataclass(frozen=True)
class SeasonPolicy:
    """Opt-in Elo behaviour across calendar-year season boundaries.

    The M43.5c policy value: partial regression to the mean just before
    a team's first map of a new calendar-year season, and/or a raised
    K-factor for a team's first ``boost_maps`` maps of each season.
    The default instance is the identity policy and is bit-identical to
    ``season_policy=None`` in every replay path because the regression
    arithmetic is skipped when ``regress_fraction == 0`` and K is used
    unchanged when ``boost_maps == 0`` or
    ``boost_k_multiplier == 1.0``.

    Args:
        regress_fraction: Fraction of the gap to the global
            ``initial_rating`` removed per season boundary crossed
            (``0.0`` disables regression; ``1.0`` resets fully to the
            mean). Must be a finite real in ``[0, 1]``; bools are
            rejected.
        boost_k_multiplier: Multiplier on a team's own K-factor while
            it has played fewer than ``boost_maps`` maps in the current
            season. Must be finite and ``>= 1``; bools are rejected.
        boost_maps: Number of maps per team per season (counted from
            the team's first map of that season, including its debut
            season) that receive the boosted K. Must be an integer
            ``>= 0``; bools and floats are rejected.

    Attributes:
        regress_fraction: Validated regression fraction in ``[0, 1]``.
        boost_k_multiplier: Validated K multiplier ``>= 1``.
        boost_maps: Validated non-negative map count.

    Returns:
        Nothing (a frozen dataclass constructed by callers).

    Raises:
        ValueError: If any field fails validation (see the parameter
            descriptions; the checks run in ``__post_init__``).
    """

    regress_fraction: float = 0.0
    boost_k_multiplier: float = 1.0
    boost_maps: int = 0

    def __post_init__(self) -> None:
        """Validate and normalise the policy fields in place.

        Args:
            Nothing (reads the three dataclass fields).

        Returns:
            Nothing (mutates the frozen instance via ``object.__setattr__``
            with coerced ``float``/``int`` values).

        Raises:
            ValueError: If ``regress_fraction`` is not a finite real in
                ``[0, 1]``, ``boost_k_multiplier`` is not a finite real
                ``>= 1``, or ``boost_maps`` is not an int ``>= 0``;
                bools are rejected for every field.
        """
        object.__setattr__(
            self,
            "regress_fraction",
            _validate_season_regress_fraction(self.regress_fraction),
        )
        object.__setattr__(
            self,
            "boost_k_multiplier",
            _validate_season_boost_multiplier(
                self.boost_k_multiplier
            ),
        )
        object.__setattr__(
            self,
            "boost_maps",
            _validate_season_boost_maps(self.boost_maps),
        )


def _validate_season_regress_fraction(value) -> float:
    """Validate a season-policy regression fraction.

    Args:
        value: The proposed fraction. Any real number in ``[0, 1]`` is
            coerced to ``float``; bools are rejected.

    Returns:
        The validated fraction as a ``float``.

    Raises:
        ValueError: If ``value`` is a bool, not a real number, NaN,
            infinite, or outside ``[0, 1]``.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, numbers.Real
    ):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            "regress_fraction must be a real in [0, 1], "
            f"got {value!r}"
        )
    result = float(value)
    if not math.isfinite(result) or result < 0.0 or result > 1.0:
        raise ValueError(
            "regress_fraction must be a finite real in [0, 1], "
            f"got {value!r}"
        )
    return result


def _validate_season_boost_multiplier(value) -> float:
    """Validate a season-policy boosted K multiplier.

    Args:
        value: The proposed multiplier. Any real number ``>= 1`` is
            coerced to ``float``; bools are rejected.

    Returns:
        The validated multiplier as a ``float``.

    Raises:
        ValueError: If ``value`` is a bool, not a real number, NaN,
            infinite, or below ``1``.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, numbers.Real
    ):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            "boost_k_multiplier must be a finite real >= 1, "
            f"got {value!r}"
        )
    result = float(value)
    if not math.isfinite(result) or result < 1.0:
        raise ValueError(
            "boost_k_multiplier must be a finite real >= 1, "
            f"got {value!r}"
        )
    return result


def _validate_season_boost_maps(value) -> int:
    """Validate a season-policy boosted map count.

    Args:
        value: The proposed map count. Must be an integer (``int`` or
            numpy integer) ``>= 0``; bools and floats are rejected.

    Returns:
        The validated count as a Python ``int``.

    Raises:
        ValueError: If ``value`` is a bool, not an integral type, or
            negative.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, numbers.Integral
    ):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            "boost_maps must be an int >= 0, "
            f"got {value!r}"
        )
    result = int(value)
    if result < 0:
        raise ValueError(
            "boost_maps must be an int >= 0, "
            f"got {value!r}"
        )
    return result


def _validate_season_policy(
    season_policy,
) -> SeasonPolicy | None:
    """Validate an optional :class:`SeasonPolicy` argument.

    ``None`` is passed through unchanged (the unmodified legacy code
    path); a :class:`SeasonPolicy` instance is returned as-is (it was
    validated at construction); anything else is rejected.

    Args:
        season_policy: ``None`` or a :class:`SeasonPolicy` instance.

    Returns:
        ``None`` or the validated :class:`SeasonPolicy`.

    Raises:
        ValueError: If ``season_policy`` is neither ``None`` nor a
            :class:`SeasonPolicy`.
    """
    if season_policy is None:
        return None
    if not isinstance(season_policy, SeasonPolicy):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            "season_policy must be a SeasonPolicy or None, got "
            f"{season_policy!r}"
        )
    return season_policy


def _validate_churn_events(events) -> tuple:
    """Validate and normalise churn-regression event tuples.

    Args:
        events: An iterable of 4-sequences ``(team_id, match_id,
            date_ns, churn)``. ``team_id`` and ``match_id`` must be
            non-empty strings; ``date_ns`` a non-bool integer; ``churn``
            a finite non-bool real in ``[0, 1]``.

    Returns:
        A tuple of ``(team_id, match_id, int date_ns, float churn)``
        tuples sorted by ``(team_id, date_ns, match_id)``.

    Raises:
        ValueError: If ``events`` is not iterable, an entry is not a
            4-sequence, a field fails validation, or a
            ``(team_id, match_id)`` pair is duplicated.
    """
    if isinstance(events, (str, bytes)):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            "churn events must be an iterable of 4-sequences"
        )
    try:
        iterator = iter(events)
    except TypeError as exc:
        raise ValueError(
            "churn events must be an iterable of 4-sequences"
        ) from exc
    seen: set[tuple[str, str]] = set()
    normalized: list[tuple] = []
    for raw in iterator:
        if isinstance(raw, (str, bytes)):
            raise ValueError(  # noqa: TRY004 — ValueError contract
                f"churn event must be a 4-sequence, got {raw!r}"
            )
        try:
            values = list(raw)
        except TypeError as exc:
            raise ValueError(
                f"churn event must be a 4-sequence, got {raw!r}"
            ) from exc
        if len(values) != 4:
            raise ValueError(
                f"churn event must be a 4-sequence, got {raw!r}"
            )
        team_id, match_id, date_ns, churn = values
        if not isinstance(team_id, str) or not team_id:
            raise ValueError(
                "churn event team_id must be a non-empty str, got "
                f"{team_id!r}"
            )
        if not isinstance(match_id, str) or not match_id:
            raise ValueError(
                "churn event match_id must be a non-empty str, got "
                f"{match_id!r}"
            )
        if isinstance(date_ns, (bool, np.bool_)) or not isinstance(
            date_ns, numbers.Integral
        ):
            raise ValueError(  # noqa: TRY004 — ValueError contract
                "churn event date_ns must be an int, got "
                f"{date_ns!r}"
            )
        if isinstance(churn, (bool, np.bool_)) or not isinstance(
            churn, numbers.Real
        ):
            raise ValueError(  # noqa: TRY004 — ValueError contract
                "churn event churn must be a real in [0, 1], got "
                f"{churn!r}"
            )
        churn_value = float(churn)
        if (
            not math.isfinite(churn_value)
            or churn_value < 0.0
            or churn_value > 1.0
        ):
            raise ValueError(
                "churn event churn must be finite and in [0, 1], got "
                f"{churn!r}"
            )
        key = (team_id, match_id)
        if key in seen:
            raise ValueError(
                f"duplicate churn event for {key!r}"
            )
        seen.add(key)
        normalized.append(
            (team_id, match_id, int(date_ns), churn_value)
        )
    normalized.sort(key=lambda item: (item[0], item[2], item[1]))
    return tuple(normalized)


@dataclass(frozen=True)
class ChurnRegression:
    """Opt-in churn-scaled Elo season-regression policy.

    Args:
        rho: Regression strength; must be a finite non-bool real in
            ``(0, 1]`` and is normalised to ``float``.
        events: Iterable of ``(team_id, match_id, date_ns, churn)``
            tuples as validated by :func:`_validate_churn_events`;
            stored as a sorted tuple of tuples.

    Attributes:
        rho: The validated regression strength.
        events: The validated, sorted tuple of event tuples.

    Returns:
        Nothing (a frozen dataclass constructed by callers).

    Raises:
        ValueError: If ``rho`` is not a finite real in ``(0, 1]`` or
            ``events`` fails validation (see
            :func:`_validate_churn_events`).
    """

    rho: float
    events: tuple = ()

    def __post_init__(self) -> None:
        """Validate and normalise the frozen policy fields.

        Args:
            Nothing (reads the dataclass fields).

        Returns:
            Nothing (mutates the frozen instance via
            ``object.__setattr__``).

        Raises:
            ValueError: If ``rho`` is a bool, non-real, non-finite,
                ``<= 0`` or ``> 1``; or if ``events`` fails
                validation.
        """
        value = self.rho
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, numbers.Real
        ):
            raise ValueError(  # noqa: TRY004 — ValueError contract
                f"rho must be a real in (0, 1], got {value!r}"
            )
        rho = float(value)
        if not math.isfinite(rho) or rho <= 0.0 or rho > 1.0:
            raise ValueError(
                f"rho must be a finite real in (0, 1], got {value!r}"
            )
        object.__setattr__(self, "rho", rho)
        object.__setattr__(
            self, "events", _validate_churn_events(self.events)
        )


def _validate_churn_regression(value):
    """Validate an optional :class:`ChurnRegression` argument.

    Args:
        value: ``None``, a :class:`ChurnRegression`, or an invalid
            value.

    Returns:
        ``None`` for ``None`` or the validated instance unchanged.

    Raises:
        ValueError: If ``value`` is neither ``None`` nor a
            :class:`ChurnRegression`.
    """
    if value is None:
        return None
    if not isinstance(value, ChurnRegression):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            "churn_regression must be a ChurnRegression or None, "
            f"got {value!r}"
        )
    return value


def _reject_policy_combination(season_policy, churn) -> None:
    """Reject combining a season policy with a churn regression.

    Args:
        season_policy: Optional :class:`SeasonPolicy` value.
        churn: Optional :class:`ChurnRegression` value.

    Returns:
        Nothing when at most one of the two is non-``None``.

    Raises:
        ValueError: If both ``season_policy`` and ``churn`` are
            non-``None``.
    """
    if season_policy is not None and churn is not None:
        raise ValueError(
            "season_policy and churn_regression cannot be combined"
        )


def _dates_to_ns_int64(values) -> np.ndarray:
    """Convert datetime-like values to int64 nanoseconds.

    A local reimplementation so this module has no sibling-feature
    import.

    Args:
        values: A Series, DatetimeIndex, array or sequence of naive
            datetime64 values in any unit.

    Returns:
        An ``int64`` numpy array of nanoseconds since the Unix epoch,
        shaped like ``values``.

    Raises:
        ValueError: If values cannot be cast to ``datetime64[ns]``.
        TypeError: If numpy rejects the input type during the cast.
    """
    return (
        np.asarray(values)
        .astype("datetime64[ns]")
        .astype(np.int64)
    )


def _churn_events_by_team(churn) -> dict[str, list[tuple]]:
    """Group validated churn events by team in chronological order.

    Args:
        churn: The validated :class:`ChurnRegression`.

    Returns:
        A dict mapping team_id to a list of ``(date_ns, match_id,
        churn)`` tuples sorted by ``(date_ns, match_id)``.

    Raises:
        Nothing.
    """
    grouped: dict[str, list[tuple]] = {}
    for team_id, match_id, date_ns, churn_value in churn.events:
        grouped.setdefault(team_id, []).append(
            (int(date_ns), str(match_id), float(churn_value))
        )
    for events in grouped.values():
        events.sort(key=lambda item: (item[0], item[1]))
    return grouped


def _churn_regress(
    rating: float, rho: float, churn: float, initial: float
) -> float:
    """Apply one churn-scaled regression step.

    Args:
        rating: The pre-regression rating.
        rho: The validated regression strength.
        churn: The event churn in ``[0, 1]``.
        initial: The global initial rating (regression target).

    Returns:
        The unchanged rating for ``churn == 0.0``, else
        ``rating - rho * churn * (rating - initial)``.

    Raises:
        Nothing.
    """
    if churn == 0.0:
        return rating
    return rating - rho * churn * (rating - initial)


def _apply_visible_churn_events(
    rating: float,
    team_events,
    start: int,
    t_ns: int,
    query_match_id,
    rho: float,
    initial: float,
) -> float:
    """Apply query-time-visible churn events from the applied pointer.

    Args:
        rating: The as-of rating after the team's last map before the
            query date.
        team_events: The team's ``(date_ns, match_id, churn)`` events.
        start: The count of events already applied in the ledger.
        t_ns: The query date as int64 nanoseconds.
        query_match_id: The query row's match id (own-match opener).
        rho: The validated regression strength.
        initial: The global initial rating (regression target).

    Returns:
        The rating after applying every visible event in order.

    Raises:
        Nothing.
    """
    for event in team_events[start:]:
        e_ns, e_mid, e_churn = event
        if e_ns > t_ns:
            break
        if e_ns < t_ns or e_mid == str(query_match_id):
            rating = _churn_regress(
                rating, rho, e_churn, initial
            )
    return rating


def _regress_rating(
    rating: float,
    last_season: int,
    query_season: int,
    season_policy: SeasonPolicy,
    initial: float,
) -> float:
    """Apply the season-boundary regression to one rating.

    ``R' = initial + (1 - r)^(s_q - s) * (R - initial)`` where ``r`` is
    the policy's ``regress_fraction``, ``s`` the team's last season and
    ``s_q`` the query season. When ``r == 0`` or no boundary is crossed
    the input rating is returned untouched (no arithmetic), so the
    identity policy is bit-identical to no policy.

    Args:
        rating: The team's rating before regression.
        last_season: Calendar year of the team's last map.
        query_season: Calendar year of the map or query being scored.
        season_policy: The validated season policy.
        initial: The global initial rating (regression target).

    Returns:
        The regressed rating as a ``float``.

    Raises:
        Nothing.
    """
    fraction = season_policy.regress_fraction
    if fraction == 0.0:
        return rating
    boundaries = int(query_season) - int(last_season)
    if boundaries <= 0:
        return rating
    return initial + (1.0 - fraction) ** boundaries * (
        rating - initial
    )


def _update_pair_with_ks(
    rating_a: float,
    rating_b: float,
    team_a_won: bool,
    k_a: float,
    k_b: float,
) -> tuple[float, float]:
    """Apply one map's Elo update with a per-side K-factor.

    Used only when a non-identity :class:`SeasonPolicy` boost is active:
    each side uses its own K (Glicko-like), so a boosted update is not
    zero-sum. When both sides use the same K the arithmetic matches
    :func:`_update_pair`.

    Args:
        rating_a: Team A's pre-update rating.
        rating_b: Team B's pre-update rating.
        team_a_won: ``True`` if team A won this map, else ``False``.
        k_a: Team A's K-factor for this map.
        k_b: Team B's K-factor for this map.

    Returns:
        A ``(new_rating_a, new_rating_b)`` tuple.

    Raises:
        Nothing.
    """
    expected_a = _expected_score(rating_a, rating_b)
    score_a = 1.0 if team_a_won else 0.0
    score_b = 1.0 - score_a
    expected_b = 1.0 - expected_a
    new_a = rating_a + k_a * (score_a - expected_a)
    new_b = rating_b + k_b * (score_b - expected_b)
    return new_a, new_b


def _validate_k(k) -> float:
    """Validate the K-factor and return it as a float.

    ``k`` is the per-map rating-change scale factor. It must be a
    positive finite real number: ``k <= 0`` would make a winner's rating
    fall and a loser's rise (inverting the update), and non-finite ``k``
    would poison every rating it touched.

    Args:
        k: The K-factor. Any real number (``int``/``float``/numpy
            scalar) is coerced to ``float``.

    Returns:
        ``k`` as a ``float``.

    Raises:
        ValueError: If ``k`` cannot be coerced to a ``float``, or if the
            result is NaN, infinite, or ``<= 0``.
    """
    try:
        value = float(k)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"k must be a positive real number, got {k!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"k must be a positive finite real number, got {k!r}")
    return value


def _validate_initial_rating(initial_rating) -> float:
    """Validate the initial rating and return it as a float.

    The starting rating every team carries before its first as-of map.
    It must be a finite real number (any finite value is a legal Elo
    origin; NaN/inf would poison the replay).

    Args:
        initial_rating: The starting rating. Any real number
            (``int``/``float``/numpy scalar) is coerced to ``float``.

    Returns:
        ``initial_rating`` as a ``float``.

    Raises:
        ValueError: If it cannot be coerced to a ``float``, or if the
            result is NaN or infinite.
    """
    try:
        value = float(initial_rating)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"initial_rating must be a finite real number, got {initial_rating!r}"
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"initial_rating must be a finite real number, got {initial_rating!r}"
        )
    return value


def _validate_initial_ratings(initial_ratings) -> dict[str, float]:
    """Validate a cold-start ``initial_ratings`` mapping.

    ``None`` and an empty mapping both mean "no override" and return an
    empty dict. Every key must be a ``str`` (a feature key) and every
    value a finite real number (bool, non-real and non-finite values are
    rejected rather than silently coerced).

    Args:
        initial_ratings: ``None``, or a mapping from feature key
            (``str``) to starting Elo (finite real).

    Returns:
        A plain ``dict`` mapping each key to its ``float`` starting
        rating (empty when no override).

    Raises:
        TypeError: If ``initial_ratings`` is neither ``None`` nor a
            mapping, or if any key is not a ``str``.
        ValueError: If any value is a bool, not a real number, or is
            NaN/infinite.
    """
    if initial_ratings is None:
        return {}
    if not isinstance(initial_ratings, Mapping):
        raise TypeError(
            "initial_ratings must be a mapping or None, got "
            f"{type(initial_ratings).__name__}"
        )
    validated: dict[str, float] = {}
    for key, value in initial_ratings.items():
        if not isinstance(key, str):
            raise TypeError(
                "initial_ratings keys must be strings, got "
                f"{key!r}"
            )
        if isinstance(value, bool) or not isinstance(
            value, numbers.Real
        ):
            raise ValueError(  # noqa: TRY004 — D6: ValueError contract
                "initial_ratings values must be finite real numbers, "
                f"got {value!r} for key {key!r}"
            )
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(
                "initial_ratings values must be finite real numbers, "
                f"got {value!r} for key {key!r}"
            )
        validated[key] = number
    return validated


def _expected_score(rating_a: float, rating_b: float) -> float:
    """Return team A's expected score against team B (standard Elo logistic).

    The classic Elo expectation ``1 / (1 + 10^((R_b - R_a) / 400))``.
    Team B's expectation is always ``1 - E_a`` (the two sum to 1.0),
    which the update rule relies on for its zero-sum property.

    Args:
        rating_a: Team A's pre-update rating.
        rating_b: Team B's pre-update rating.

    Returns:
        Team A's expected score as a ``float`` in ``(0, 1)``.

    Raises:
        Nothing (the formula is total for any finite input, including
            extreme rating gaps, which saturate toward 1/0 but never
            reach them).
    """
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def _update_pair(
    rating_a: float,
    rating_b: float,
    team_a_won: bool,
    k: float,
) -> tuple[float, float]:
    """Apply one map's Elo update to a pair of ratings.

    The single-map update rule: ``R_a' = R_a + K*(S_a - E_a)`` and
    ``R_b' = R_b + K*(S_b - E_b)`` with ``S_a = 1`` if team A won else
    ``0``, ``S_b = 1 - S_a``, and ``E_a``/``E_b`` from
    :func:`_expected_score` (``E_b = 1 - E_a``). Because ``S_a + S_b ==
    1`` and ``E_a + E_b == 1``, the pair is exactly zero-sum:
    ``(R_a' - R_a) == -(R_b' - R_b)``.

    A tied map is **not expressible** here: ``team_a_won`` is a strict
    ``bool``, so "neither team won" has no representation. Ties are
    rejected upstream in :func:`_replay_ratings_as_of`, which reads the
    two scores and raises ``ValueError`` before calling this function.

    Args:
        rating_a: Team A's pre-update rating.
        rating_b: Team B's pre-update rating.
        team_a_won: ``True`` if team A won this map, ``False`` if team
            B won.
        k: The K-factor (already validated positive finite real; see
            :func:`_validate_k`).

    Returns:
        A ``(new_rating_a, new_rating_b)`` tuple of the two post-update
        ratings, in that order.

    Raises:
        Nothing (a strict bool has only two states and both are valid;
            the K-factor is expected pre-validated).
    """
    expected_a = _expected_score(rating_a, rating_b)
    score_a = 1.0 if team_a_won else 0.0
    score_b = 1.0 - score_a
    expected_b = 1.0 - expected_a
    new_a = rating_a + k * (score_a - expected_a)
    new_b = rating_b + k * (score_b - expected_b)
    return new_a, new_b


def _league_maps_subset(
    matches: pd.DataFrame,
    maps_df: pd.DataFrame,
) -> pd.DataFrame:
    """Inner-join finished maps against an already-filtered matches frame.

    The shared tail of :func:`_league_maps_as_of` and the unbounded
    ledger builder: given the caller's already-selected ``matches``
    rows (completed, and date-filtered when the caller is an as-of
    query), join every finished map (``winner`` non-null) of those
    matches onto the per-match team ids and date, guarding against
    ``match_id`` fan-out exactly as the as-of path does.

    Args:
        matches: The selected ``matches`` rows (needs ``match_id``,
            ``team1_id``, ``team2_id``, ``date``); its ``match_id``
            values must be unique.
        maps_df: The materialised ``maps`` table (needs ``match_id``,
            ``winner``, ``map_index``, ``team1_score``,
            ``team2_score``).

    Returns:
        A ``pandas.DataFrame`` with columns ``match_id``, ``map_index``,
        ``team1_score``, ``team2_score``, ``team1_id``, ``team2_id``
        and ``date`` — every finished map of every selected match, in
        ``maps_df``'s original row order (ordering is
        :func:`_fold_map_sequence`'s job).

    Raises:
        KeyError: If either table lacks a required column (propagated
            from ``utils.asof.require_columns`` — the caller is
            expected to have already run the matches-side checks; the
            maps-side checks run here).
        ValueError: If the selected ``matches`` frame contains
            duplicate ``match_id`` values (the join would fan out and
            duplicate map rows).
    """
    asof.require_columns(maps_df, _MAPS_REQUIRED, "maps_df")

    if not matches[asof.MATCH_ID_COL].is_unique:
        duplicates = (
            matches.loc[
                matches[asof.MATCH_ID_COL].duplicated(keep=False),
                asof.MATCH_ID_COL,
            ]
            .unique()
            .tolist()
        )
        raise ValueError(
            "matches_df contains duplicate match_id value(s) "
            f"{duplicates}; the maps join would fan out and duplicate "
            "map rows"
        )

    finished_maps = maps_df[maps_df[asof.WINNER_COL].notna()][
        [asof.MATCH_ID_COL, MAP_INDEX_COL, TEAM1_SCORE_COL, TEAM2_SCORE_COL]
    ]
    join_frame = matches[
        [asof.MATCH_ID_COL, asof.TEAM1_ID_COL, asof.TEAM2_ID_COL, asof.DATE_COL]
    ]
    return finished_maps.merge(join_frame, on=asof.MATCH_ID_COL, how="inner")


def _league_maps_as_of(
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return every finished map of every team strictly before a cutoff.

    The league-wide as-of filter item 2 calls for. It mirrors
    ``utils.asof.matches_as_of``'s three boolean masks (completed,
    strictly-before) *without* the per-team mask — because Elo needs the
    **global** map sequence (every team's maps, not just one queried
    team's) so opponent-side ratings are tracked correctly — then
    inner-joins to ``maps_df`` with the same finished-map
    (``winner.notna()``) filter ``utils.asof.maps_as_of`` applies.

    Date parsing reuses ``utils.asof``'s public parse helpers
    (``parse_query_date`` / ``parse_date_column``) rather than
    duplicating them: both modules are pure in-memory libraries and the
    dependency is ``features`` -> ``utils`` (feature modules may depend
    downward on genuine ``utils/`` utilities, not a driver import), and
    reusing the same parse functions guarantees the strict-``<``
    boundary, null-date rejection and timezone-naive-only rules are
    byte-for-byte identical to every
    other as-of consumer. The private access is a deliberate, documented
    choice over a reimplementation.

    Args:
        date: The as-of cutoff; rows dated equal to or after this are
            excluded (strict ``<``).
        matches_df: The materialised ``matches`` table (needs
            ``match_id``, ``team1_id``, ``team2_id``, ``date``,
            ``status``).
        maps_df: The materialised ``maps`` table (needs ``match_id``,
            ``winner``, ``map_index``, ``team1_score``, ``team2_score``).

    Returns:
        A ``pandas.DataFrame`` with columns ``match_id``, ``map_index``,
        ``team1_score``, ``team2_score``, ``team1_id``, ``team2_id`` and
        ``date`` — exactly the rows whose parent match is completed and
        strictly before the cutoff *and* whose own ``winner`` is
        non-null (a finished map). The output is unsorted (ordering is
        :func:`_replay_ratings_as_of`'s job) and preserves no input
        index (the merge resets it).

    Raises:
        KeyError: If either table lacks a required column (propagated
            from ``utils.asof.require_columns``).
        ValueError: If the filtered ``matches`` frame contains duplicate
            ``match_id`` values (the join would fan out and duplicate
            map rows); or if the query date or a row date is
            null/unparseable/timezone-aware (propagated from
            ``utils.asof.parse_query_date`` /
            ``utils.asof.cached_parsed_date_column``).
        TypeError: If the query date is list-like (propagated from
            ``utils.asof.parse_query_date``).
    """
    asof.require_columns(matches_df, _MATCHES_REQUIRED, "matches_df")

    parsed_dates = asof.cached_parsed_date_column(matches_df)
    query = asof.parse_query_date(date)

    is_completed = matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    is_before = parsed_dates < query
    matches = matches_df[is_completed & is_before]

    return _league_maps_subset(matches, maps_df)


def _fold_map_sequence(
    maps: pd.DataFrame,
    k_value: float,
    initial: float,
    record_ledger: bool,
    *,
    initial_ratings: Mapping[str, float] | None = None,
    season_policy: SeasonPolicy | None = None,
) -> tuple[dict[str, float], list[tuple] | None]:
    """Fold a maps frame through the Elo update rule in chronological order.

    The single shared implementation of the Elo fold behind both the
    single-row replay (:func:`_replay_ratings_as_of`) and the batched
    full-history ledger (:func:`_replay_full_ledger`), so the two never
    drift: sort ``maps`` by ``(parsed date, match_id, map_index)``
    (stable — the module's documented total order), start every team at
    ``initial`` on its first appearance, and fold
    :func:`_update_pair` over every row. When ``record_ledger`` is set,
    a ``(team_id, date, match_id, map_index, rating_after)`` tuple is
    appended for **both** sides after every map, in the same
    chronological order the fold itself runs in — the pre-sorted,
    tie-break-respecting order ``merge_asof_lookup`` needs for
    same-date events (the as-of tie-break must resolve to the last map
    actually replayed).

    When ``season_policy`` is ``None`` the exact historical loop runs
    unchanged. A non-``None`` policy adds two opt-in M43.5c behaviours,
    with the season taken as the calendar year of each map's date:

    - just before a team's first map of season ``s'`` whose previous map
      was in season ``s < s'``, its rating is regressed as
      ``R <- initial + (1 - r)^(s' - s) * (R - initial)``; a team that
      sat out a season regresses for every boundary crossed and a debut
      is never regressed;
    - each team's update uses its own K, ``K * multiplier`` while it has
      played fewer than ``boost_maps`` maps in the current season and
      ``K`` afterwards. The update is therefore not zero-sum while a
      boost is active.

    The identity policy (``SeasonPolicy()``) skips the regression
    arithmetic when ``r == 0`` and uses K unchanged when ``boost_maps
    == 0`` or the multiplier is 1.0, so it is bit-identical to
    ``None``.

    Args:
        maps: A maps frame (output of :func:`_league_maps_as_of` or
            :func:`_league_maps_subset` with the full league) carrying
            ``match_id``, ``map_index``, ``team1_score``,
            ``team2_score``, ``team1_id``, ``team2_id`` and ``date``.
        k_value: The K-factor (already validated positive finite real).
        initial: The starting rating (already validated finite real);
            also the regression target when a season policy is active.
        record_ledger: Whether to collect per-team ledger rows.
        initial_ratings: Optional validated mapping from team id to a
            per-team starting rating (M55c1). A key present in the
            mapping starts at its mapped value instead of ``initial``
            on its first appearance; every other key starts at
            ``initial``. ``None`` or empty leaves the fold
            bit-identical.
        season_policy: Optional :class:`SeasonPolicy` (M43.5c,
            keyword-only); ``None`` runs the unmodified historical
            loop.

    Returns:
        A ``(ratings, ledger)`` tuple: ``ratings`` maps each team_id
        that appears to its rating after the full fold; ``ledger`` is
        the list of ``(team_id, date, match_id, map_index,
        rating_after)`` tuples in fold order when ``record_ledger`` is
        true, else ``None``.

    Raises:
        ValueError: If a map in the frame has a null/NaN score or tied
            scores (see the replay functions' docstrings for the exact
            guard ordering); or if a map date cannot be parsed when a
            season policy is active (propagated from
            :func:`utils.asof.parse_date_column`); or if
            ``season_policy`` is not a :class:`SeasonPolicy` or
            ``None`` (propagated from :func:`_validate_season_policy`).
    """
    # Dates were already validated non-null/parseable by the caller's
    # filter, so this re-parse cannot raise a null-date error; it
    # exists purely to establish the sort key.
    sort_keys = pd.DataFrame(
        {
            "date": pd.to_datetime(maps[asof.DATE_COL]).to_numpy(),
            "match_id": maps[asof.MATCH_ID_COL].to_numpy(),
            "map_index": maps[MAP_INDEX_COL].to_numpy(),
        }
    )
    order = sort_keys.sort_values(
        ["date", "match_id", "map_index"], kind="stable"
    ).index.to_numpy()

    overrides = initial_ratings or {}
    ratings: dict[str, float] = {}
    ledger: list[tuple] = [] if record_ledger else None
    policy = _validate_season_policy(season_policy)
    if policy is None:
        for position in order:
            team1_id = maps[asof.TEAM1_ID_COL].iloc[position]
            team2_id = maps[asof.TEAM2_ID_COL].iloc[position]
            rating_a = ratings.get(
                team1_id, overrides.get(team1_id, initial)
            )
            rating_b = ratings.get(
                team2_id, overrides.get(team2_id, initial)
            )

            team1_score = maps[TEAM1_SCORE_COL].iloc[position]
            team2_score = maps[TEAM2_SCORE_COL].iloc[position]
            if pd.isna(team1_score) or pd.isna(team2_score):
                raise ValueError(
                    f"map for match "
                    f"{maps[asof.MATCH_ID_COL].iloc[position]!r} has "
                    f"a null/NaN score ({team1_score!r} vs "
                    f"{team2_score!r}); a finished map must have both "
                    "scores present"
                )
            if team1_score == team2_score:
                raise ValueError(
                    f"map for match "
                    f"{maps[asof.MATCH_ID_COL].iloc[position]!r} has "
                    f"tied scores ({team1_score} == {team2_score}); a "
                    "finished map must have a winner"
                )

            team1_won = team1_score > team2_score
            new_a, new_b = _update_pair(
                rating_a, rating_b, team1_won, k_value
            )
            ratings[team1_id] = new_a
            ratings[team2_id] = new_b
            if record_ledger:
                row_date = maps[asof.DATE_COL].iloc[position]
                row_match_id = maps[asof.MATCH_ID_COL].iloc[position]
                row_map_index = maps[MAP_INDEX_COL].iloc[position]
                ledger.append(
                    (
                        team1_id,
                        row_date,
                        row_match_id,
                        row_map_index,
                        new_a,
                    )
                )
                ledger.append(
                    (
                        team2_id,
                        row_date,
                        row_match_id,
                        row_map_index,
                        new_b,
                    )
                )
        return ratings, ledger

    season_by_pos = _season_of(
        asof.parse_date_column(maps[asof.DATE_COL])
    )
    boost_active = (
        policy.boost_maps > 0 and policy.boost_k_multiplier != 1.0
    )
    last_season: dict[str, int] = {}
    season_counts: dict[str, int] = {}
    for position in order:
        team1_id = maps[asof.TEAM1_ID_COL].iloc[position]
        team2_id = maps[asof.TEAM2_ID_COL].iloc[position]
        season = int(season_by_pos[position])
        rating_a = ratings.get(
            team1_id, overrides.get(team1_id, initial)
        )
        rating_b = ratings.get(
            team2_id, overrides.get(team2_id, initial)
        )
        if team1_id not in last_season:
            last_season[team1_id] = season
            season_counts[team1_id] = 0
        elif season > last_season[team1_id]:
            rating_a = _regress_rating(
                rating_a,
                last_season[team1_id],
                season,
                policy,
                initial,
            )
            season_counts[team1_id] = 0
            last_season[team1_id] = season
        if team2_id not in last_season:
            last_season[team2_id] = season
            season_counts[team2_id] = 0
        elif season > last_season[team2_id]:
            rating_b = _regress_rating(
                rating_b,
                last_season[team2_id],
                season,
                policy,
                initial,
            )
            season_counts[team2_id] = 0
            last_season[team2_id] = season
        # A team's rating is stored in ``ratings`` after its first map;
        # a debut keeps the raw initial/prior value above.
        team1_score = maps[TEAM1_SCORE_COL].iloc[position]
        team2_score = maps[TEAM2_SCORE_COL].iloc[position]
        if pd.isna(team1_score) or pd.isna(team2_score):
            raise ValueError(
                f"map for match "
                f"{maps[asof.MATCH_ID_COL].iloc[position]!r} has a "
                f"null/NaN score ({team1_score!r} vs "
                f"{team2_score!r}); a finished map must have both "
                "scores present"
            )
        if team1_score == team2_score:
            raise ValueError(
                f"map for match "
                f"{maps[asof.MATCH_ID_COL].iloc[position]!r} has "
                f"tied scores ({team1_score} == {team2_score}); a "
                "finished map must have a winner"
            )
        team1_won = team1_score > team2_score
        if boost_active:
            k_a = (
                k_value * policy.boost_k_multiplier
                if season_counts[team1_id] < policy.boost_maps
                else k_value
            )
            k_b = (
                k_value * policy.boost_k_multiplier
                if season_counts[team2_id] < policy.boost_maps
                else k_value
            )
            if k_a == k_value and k_b == k_value:
                new_a, new_b = _update_pair(
                    rating_a, rating_b, team1_won, k_value
                )
            else:
                new_a, new_b = _update_pair_with_ks(
                    rating_a, rating_b, team1_won, k_a, k_b
                )
        else:
            new_a, new_b = _update_pair(
                rating_a, rating_b, team1_won, k_value
            )
        ratings[team1_id] = new_a
        ratings[team2_id] = new_b
        season_counts[team1_id] += 1
        season_counts[team2_id] += 1
        if record_ledger:
            row_date = maps[asof.DATE_COL].iloc[position]
            row_match_id = maps[asof.MATCH_ID_COL].iloc[position]
            row_map_index = maps[MAP_INDEX_COL].iloc[position]
            ledger.append(
                (
                    team1_id,
                    row_date,
                    row_match_id,
                    row_map_index,
                    new_a,
                )
            )
            ledger.append(
                (
                    team2_id,
                    row_date,
                    row_match_id,
                    row_map_index,
                    new_b,
                )
            )

    return ratings, ledger


def _replay_ratings_as_of(
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
    *,
    initial_ratings: Mapping[str, float] | None = None,
    season_policy: SeasonPolicy | None = None,
) -> dict[str, float]:
    """Replay the league's as-of maps and return the post-replay ratings.

    The single shared replay implementation behind both public queries.
    It obtains the global as-of map sequence via
    :func:`_league_maps_as_of` (so the strict-``<`` boundary is applied
    exactly once, by that filter, before any update runs), sorts it by
    ``(date, match_id, map_index)``, and folds :func:`_update_pair` over
    every row in that order, starting each team at ``initial_rating`` on
    its first appearance. A team that never appears is simply absent
    from the returned dict (callers default it to ``initial_rating``;
    this function does not invent a zero-history entry).

    With a non-``None`` ``season_policy`` the fold applies the
    season-boundary policy (regression and per-side boosted K, see
    :class:`SeasonPolicy`). After the fold, every team whose last map
    was in an earlier calendar-year season than the query date is
    regressed at query time with the same formula, so a lookup after a
    boundary but before the team's first new-season map returns the
    regressed value. The regression arithmetic is skipped when the
    policy's ``regress_fraction`` is zero, so the identity policy is
    bit-identical to ``None``.

    Args:
        date: The as-of cutoff; maps dated equal to or after this are
            never replayed (strict ``<``, enforced by
            :func:`_league_maps_as_of`).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The K-factor; must be a positive finite real (see
            :func:`_validate_k`).
        initial_rating: The starting rating; must be a finite real (see
            :func:`_validate_initial_rating`); also the regression
            target under a season policy.
        initial_ratings: Optional per-team starting-rating mapping
            (validated by :func:`_validate_initial_ratings`); a key in
            the mapping starts at its mapped value instead of
            ``initial_rating``. ``None`` or empty is bit-identical to
            no override.
        season_policy: Optional :class:`SeasonPolicy` (M43.5c,
            keyword-only); ``None`` runs the unmodified code path.

    Returns:
        A ``dict`` mapping each ``team_id`` that appears in at least one
        as-of map to its rating after the full replay (a ``float``).
        A team with no as-of maps is absent from the dict.

    Raises:
        KeyError: If either table lacks a required column (propagated
            from :func:`_league_maps_as_of`).
        ValueError: If an as-of map has a null/NaN score
            (``team1_score`` or ``team2_score`` is missing, checked
            before the tie comparison) or tied scores
            (``team1_score == team2_score``); if ``k`` or
            ``initial_rating`` is invalid (see :func:`_validate_k` /
            :func:`_validate_initial_rating`); if ``season_policy`` is
            not a :class:`SeasonPolicy` or ``None``; or if the query
            date or a row date is null/unparseable/timezone-aware
            (propagated from :func:`_league_maps_as_of`).
        TypeError: If the query date is list-like (propagated from
            :func:`_league_maps_as_of`).
    """
    k_value = _validate_k(k)
    initial = _validate_initial_rating(initial_rating)
    overrides = _validate_initial_ratings(initial_ratings)
    policy = _validate_season_policy(season_policy)

    maps = _league_maps_as_of(date, matches_df, maps_df)
    if policy is None:
        ratings, _ledger = _fold_map_sequence(
            maps,
            k_value,
            initial,
            record_ledger=False,
            initial_ratings=overrides,
        )
        return ratings
    ratings, _ledger = _fold_map_sequence(
        maps,
        k_value,
        initial,
        record_ledger=False,
        initial_ratings=overrides,
        season_policy=policy,
    )
    if policy.regress_fraction != 0.0 and ratings:
        query_season = int(asof.parse_query_date(date).year)
        if not maps.empty:
            map_seasons = _season_of(
                asof.parse_date_column(maps[asof.DATE_COL])
            )
            last_season: dict[str, int] = {}
            team1_values = maps[asof.TEAM1_ID_COL].to_numpy()
            team2_values = maps[asof.TEAM2_ID_COL].to_numpy()
            for team, season in zip(team1_values, map_seasons):
                current = last_season.get(team)
                if current is None or int(season) > current:
                    last_season[team] = int(season)
            for team, season in zip(team2_values, map_seasons):
                current = last_season.get(team)
                if current is None or int(season) > current:
                    last_season[team] = int(season)
            for team in list(ratings):
                season = last_season.get(team)
                if season is not None and query_season > season:
                    ratings[team] = _regress_rating(
                        ratings[team],
                        season,
                        query_season,
                        policy,
                        initial,
                    )
    return ratings


def _fold_map_sequence_churn(
    maps: pd.DataFrame,
    k_value: float,
    initial: float,
    record_ledger: bool,
    *,
    initial_ratings: Mapping[str, float] | None = None,
    churn: ChurnRegression,
) -> tuple[dict[str, float], dict[str, int], list[tuple] | None]:
    """Fold maps with one-shot churn regressions before opener maps.

    Copies the exact chronological sort, score validation messages and
    ``_update_pair`` call of :func:`_fold_map_sequence`, inserting the
    per-team event pointer before each map update.

    Args:
        maps: The maps frame with match_id, map_index, scores, team ids
            and date columns.
        k_value: The validated K-factor.
        initial: The validated starting/regression-target rating.
        record_ledger: Whether to collect six-field ledger rows.
        initial_ratings: Optional validated per-team starting ratings.
        churn: The validated :class:`ChurnRegression`.

    Returns:
        A ``(ratings, applied, ledger)`` tuple: final ratings, per-team
        applied event counts, and the ledger of ``(team_id, date,
        match_id, map_index, rating_after, applied_after)`` tuples (or
        ``None`` when ``record_ledger`` is false).

    Raises:
        ValueError: If a map has a null/NaN score or tied scores, or if
            a map date cannot be parsed.
    """
    sort_keys = pd.DataFrame(
        {
            "date": pd.to_datetime(maps[asof.DATE_COL]).to_numpy(),
            "match_id": maps[asof.MATCH_ID_COL].to_numpy(),
            "map_index": maps[MAP_INDEX_COL].to_numpy(),
        }
    )
    order = sort_keys.sort_values(
        ["date", "match_id", "map_index"], kind="stable"
    ).index.to_numpy()
    map_dates_ns = _dates_to_ns_int64(
        asof.parse_date_column(maps[asof.DATE_COL])
    )
    overrides = initial_ratings or {}
    events_by_team = _churn_events_by_team(churn)
    ratings: dict[str, float] = {}
    applied: dict[str, int] = {}
    ledger: list[tuple] = [] if record_ledger else None
    rho = churn.rho
    for position in order:
        team1_id = maps[asof.TEAM1_ID_COL].iloc[position]
        team2_id = maps[asof.TEAM2_ID_COL].iloc[position]
        row_match_id = maps[asof.MATCH_ID_COL].iloc[position]
        map_date_ns = int(map_dates_ns[position])
        map_key = (map_date_ns, str(row_match_id))
        rating_a = ratings.get(
            team1_id, overrides.get(team1_id, initial)
        )
        rating_b = ratings.get(
            team2_id, overrides.get(team2_id, initial)
        )
        events_a = events_by_team.get(team1_id, ())
        ptr_a = applied.get(team1_id, 0)
        while ptr_a < len(events_a) and (
            events_a[ptr_a][0], events_a[ptr_a][1]
        ) <= map_key:
            rating_a = _churn_regress(
                rating_a, rho, events_a[ptr_a][2], initial
            )
            ptr_a += 1
        applied[team1_id] = ptr_a
        events_b = events_by_team.get(team2_id, ())
        ptr_b = applied.get(team2_id, 0)
        while ptr_b < len(events_b) and (
            events_b[ptr_b][0], events_b[ptr_b][1]
        ) <= map_key:
            rating_b = _churn_regress(
                rating_b, rho, events_b[ptr_b][2], initial
            )
            ptr_b += 1
        applied[team2_id] = ptr_b
        team1_score = maps[TEAM1_SCORE_COL].iloc[position]
        team2_score = maps[TEAM2_SCORE_COL].iloc[position]
        if pd.isna(team1_score) or pd.isna(team2_score):
            raise ValueError(
                f"map for match "
                f"{maps[asof.MATCH_ID_COL].iloc[position]!r} has "
                f"a null/NaN score ({team1_score!r} vs "
                f"{team2_score!r}); a finished map must have both "
                "scores present"
            )
        if team1_score == team2_score:
            raise ValueError(
                f"map for match "
                f"{maps[asof.MATCH_ID_COL].iloc[position]!r} has "
                f"tied scores ({team1_score} == {team2_score}); a "
                "finished map must have a winner"
            )
        team1_won = team1_score > team2_score
        new_a, new_b = _update_pair(
            rating_a, rating_b, team1_won, k_value
        )
        ratings[team1_id] = new_a
        ratings[team2_id] = new_b
        if record_ledger:
            row_date = maps[asof.DATE_COL].iloc[position]
            row_map_index = maps[MAP_INDEX_COL].iloc[position]
            ledger.append(
                (
                    team1_id,
                    row_date,
                    row_match_id,
                    row_map_index,
                    new_a,
                    applied[team1_id],
                )
            )
            ledger.append(
                (
                    team2_id,
                    row_date,
                    row_match_id,
                    row_map_index,
                    new_b,
                    applied[team2_id],
                )
            )
    return ratings, applied, ledger


def _replay_ratings_and_churn_as_of(
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float,
    initial_rating: float,
    *,
    initial_ratings: Mapping[str, float] | None,
    churn: ChurnRegression,
) -> tuple[dict[str, float], dict[str, int]]:
    """Replay as-of maps with churn regression and applied pointers.

    Args:
        date: The as-of cutoff (strict ``<`` filter).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The K-factor (validated here).
        initial_rating: The starting/target rating (validated here).
        initial_ratings: Optional per-team starting-rating mapping.
        churn: The validated :class:`ChurnRegression`.

    Returns:
        A ``(ratings, applied)`` tuple of final as-of ratings and
        per-team applied event counts.

    Raises:
        KeyError: If a table lacks a required column.
        ValueError: If k/initial_rating/churn is invalid, a map has a
            null/tied score, or a date fails parsing.
    """
    k_value = _validate_k(k)
    initial = _validate_initial_rating(initial_rating)
    overrides = _validate_initial_ratings(initial_ratings)
    churn_value = _validate_churn_regression(churn)
    if churn_value is None:
        raise ValueError(
            "_replay_ratings_and_churn_as_of requires a ChurnRegression"
        )
    maps = _league_maps_as_of(date, matches_df, maps_df)
    ratings, applied, _ledger = _fold_map_sequence_churn(
        maps,
        k_value,
        initial,
        record_ledger=False,
        initial_ratings=overrides,
        churn=churn_value,
    )
    return ratings, applied


def ratings_as_of(
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
    *,
    initial_ratings: Mapping[str, float] | None = None,
    season_policy: SeasonPolicy | None = None,
) -> dict[str, float]:
    """Return every as-of team rating from a full league replay.

    The public, validated wrapper of :func:`_replay_ratings_as_of` used
    by the cold-start prior assembly (M55c1): it replays every finished
    map of every completed match dated strictly before ``date`` in
    ``(date, match_id, map_index)`` order and returns each team's rating
    after the fold. A team with no as-of map is absent from the result.

    Args:
        date: The as-of cutoff; maps dated equal to or after this are
            excluded (strict ``<``).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The K-factor; must be a positive finite real (see
            :func:`_validate_k`).
        initial_rating: The starting rating; must be a finite real (see
            :func:`_validate_initial_rating`).
        initial_ratings: Optional per-team starting-rating mapping
            (feature key -> finite real); a key in the mapping starts
            at its mapped value instead of ``initial_rating``.
            ``None`` or empty is bit-identical to no override.
        season_policy: Optional :class:`SeasonPolicy` (M43.5c,
            keyword-only); ``None`` runs the unmodified code path and
            the identity policy is bit-identical to it.

    Returns:
        A ``dict`` mapping each ``team_id`` that appears in at least one
        as-of map to its rating after the full replay (a ``float``).

    Raises:
        KeyError: If either table lacks a required column (propagated
            from :func:`_replay_ratings_as_of`).
        ValueError: If ``k``, ``initial_rating`` or any value in
            ``initial_ratings`` is invalid; if ``season_policy`` is not
            a :class:`SeasonPolicy` or ``None``; if an as-of map has a
            null/NaN or tied score; or if the query date or a row date
            is null/unparseable/timezone-aware (propagated from
            :func:`_replay_ratings_as_of`).
        TypeError: If the query date is list-like, or
            ``initial_ratings`` is not a mapping or has a non-str key
            (propagated from :func:`_validate_initial_ratings`).
    """
    return _replay_ratings_as_of(
        date,
        matches_df,
        maps_df,
        k,
        initial_rating,
        initial_ratings=initial_ratings,
        season_policy=season_policy,
    )


def _replay_full_ledger(
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
    *,
    initial_ratings: Mapping[str, float] | None = None,
    season_policy: SeasonPolicy | None = None,
    churn_regression: ChurnRegression | None = None,
) -> pd.DataFrame:
    """Replay the entire league history once and return the full rating ledger.

    The batched-path ledger builder (task 052, decision 3): it runs the
    *same* chronological fold :func:`_replay_ratings_as_of` performs
    (via the shared :func:`_fold_map_sequence`) but over the whole
    league — every finished map of every completed match, with no date
    cutoff — and instead of discarding intermediate state it records a
    ledger row after every single team update:
    ``(team_id, date, match_id, map_index, rating_after)``. A later
    as-of query is then a lookup, not a fresh replay.

    **Bit-exactness argument.** The fold is the literal same arithmetic
    on the literal same per-event values in the literal same
    chronological order as the single-row replay, so the rating
    recorded after team T's k-th map is identical, in every float bit,
    to what :func:`_replay_ratings_as_of` computes today for a cutoff
    between that map and T's next. The lookup picks the *same* last-
    prior rating a single-row call would compute; no tolerance is
    needed.

    **Whole-league validation, documented difference.** Because the
    ledger is built once up front, score validation runs over the whole
    league at build time: a null/NaN/tied-score map anywhere raises,
    whereas the single-row path raises only when such a map falls
    inside a particular query's as-of prefix. Real ``data/v1`` has zero
    such maps, so this is a failure-mode difference on corrupt input
    only, never a value difference on valid input.

    When ``season_policy`` is not ``None`` the fold runs with the
    season-boundary policy and the returned frame gains a per-ledger-row
    ``season`` column (calendar year of the map date) so the batched
    lookup can apply query-time regression. ``None`` keeps the exact
    historical column set and code path.

    Args:
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The K-factor (see :func:`_validate_k`).
        initial_rating: The starting rating (see
            :func:`_validate_initial_rating`).
        initial_ratings: Optional per-team starting-rating mapping
            (validated by :func:`_validate_initial_ratings`); a key in
            the mapping starts at its mapped value instead of
            ``initial_rating``. ``None`` or empty is bit-identical to
            no override.
        season_policy: Optional :class:`SeasonPolicy` (M43.5c,
            keyword-only); when non-``None`` the ledger carries a
            ``season`` column.
        churn_regression: Optional :class:`ChurnRegression` (M46b,
            keyword-only); mutually exclusive with ``season_policy``;
            when non-``None`` the ledger carries an ``int``
            ``churn_applied`` column.

    Returns:
        A ``pandas.DataFrame`` with columns ``team_id``, ``date``,
        ``match_id``, ``map_index`` and ``rating`` (the rating *after*
        that team's map, in full replay order — pre-sorted so
        same-date as-of ties resolve to the chronologically-last map),
        plus ``season`` (an ``int`` calendar year per row) when
        ``season_policy`` is not ``None``.
        When ``churn_regression`` is not ``None`` the frame also
        carries an ``int`` applied-event pointer column named
        ``churn_applied``.

    Raises:
        KeyError: If either table lacks a required column (propagated
            from :func:`_league_maps_subset` /
            ``utils.asof.require_columns``).
        ValueError: If ``k`` or ``initial_rating`` is invalid (see
            :func:`_validate_k` / :func:`_validate_initial_rating`),
            if ``season_policy`` is not a :class:`SeasonPolicy` or
            ``None``, or if any league map has a null/NaN score or
            tied scores (see :func:`_fold_map_sequence`).
        ValueError: If ``churn_regression`` is invalid or is combined
            with a non-``None`` ``season_policy``.
    """
    k_value = _validate_k(k)
    initial = _validate_initial_rating(initial_rating)
    overrides = _validate_initial_ratings(initial_ratings)
    policy = _validate_season_policy(season_policy)
    churn = _validate_churn_regression(churn_regression)
    _reject_policy_combination(policy, churn)

    asof.require_columns(matches_df, _MATCHES_REQUIRED, "matches_df")
    is_completed = matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    completed = matches_df[is_completed]
    maps = _league_maps_subset(completed, maps_df)

    if churn is not None:
        _ratings, _applied, ledger = _fold_map_sequence_churn(
            maps,
            k_value,
            initial,
            record_ledger=True,
            initial_ratings=overrides,
            churn=churn,
        )
        ledger_df = pd.DataFrame(
            ledger,
            columns=[
                "team_id",
                asof.DATE_COL,
                asof.MATCH_ID_COL,
                MAP_INDEX_COL,
                "rating",
                "churn_applied",
            ],
        )
        ledger_df["churn_applied"] = ledger_df[
            "churn_applied"
        ].astype(int)
        return ledger_df

    if policy is None:
        _ratings, ledger = _fold_map_sequence(
            maps,
            k_value,
            initial,
            record_ledger=True,
            initial_ratings=overrides,
        )
        return pd.DataFrame(
            ledger,
            columns=[
                "team_id",
                asof.DATE_COL,
                asof.MATCH_ID_COL,
                MAP_INDEX_COL,
                "rating",
            ],
        )
    _ratings, ledger = _fold_map_sequence(
        maps,
        k_value,
        initial,
        record_ledger=True,
        initial_ratings=overrides,
        season_policy=policy,
    )
    ledger_df = pd.DataFrame(
        ledger,
        columns=[
            "team_id",
            asof.DATE_COL,
            asof.MATCH_ID_COL,
            MAP_INDEX_COL,
            "rating",
        ],
    )
    if len(ledger_df) == 0:
        ledger_df["season"] = np.zeros(0, dtype=int)
    else:
        ledger_df["season"] = _season_of(
            asof.parse_date_column(ledger_df[asof.DATE_COL])
        ).astype(int)
    return ledger_df


def batched_elo_differential(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
    *,
    initial_ratings: Mapping[str, float] | None = None,
    season_policy: SeasonPolicy | None = None,
    churn_regression: ChurnRegression | None = None,
) -> np.ndarray:
    """Return per-row ``rating_a - rating_b`` for every row of a row table.

    The batched sibling of :func:`elo_differential` (task 052): builds
    the full-history rating ledger once via
    :func:`_replay_full_ledger` (O(all maps) — the same cost as one
    full unbounded replay, paid once instead of once per row), then
    resolves both sides of every row against that static ledger with
    two ``utils.asof.merge_asof_lookup`` calls (team1 side, team2 side;
    each row independently, so a later row's data can never leak into
    an earlier row's value — the strict-``<`` boundary is enforced per
    query by the as-of primitive itself). Each side's rating is the
    rating recorded after that team's last map strictly before the
    row's date — the exact value :func:`_replay_ratings_as_of` would
    compute for that cutoff — with an unseen/never-played team
    defaulting to ``initial_rating`` (``NaN`` from the as-of fill),
    matching the single-row API's empty-history contract.

    With a non-``None`` ``season_policy`` the ledger is built with that
    policy and carries a per-ledger-row ``season``; after the lookup,
    each matched side whose ledger season is earlier than the row's
    calendar-year season is regressed with the same formula as the
    single-row path (the arithmetic is skipped when the policy's
    ``regress_fraction`` is zero, so the identity policy is
    bit-identical to ``None``).

    Args:
        rows_df: The row table; needs ``team1_id``, ``team2_id`` and
            ``date`` columns (each row's as-of cutoff). Row order is
            preserved in the output.
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The K-factor (see :func:`_validate_k`).
        initial_rating: The starting rating (see
            :func:`_validate_initial_rating`).
        initial_ratings: Optional per-team starting-rating mapping
            (validated by :func:`_validate_initial_ratings`); a key in
            the mapping starts at its mapped value instead of
            ``initial_rating``, including as the value for a side with
            no as-of history. ``None`` or empty is bit-identical to no
            override.
        season_policy: Optional :class:`SeasonPolicy` (M43.5c,
            keyword-only); ``None`` runs the unmodified code path.
        churn_regression: Optional :class:`ChurnRegression` (M46b,
            keyword-only); mutually exclusive with ``season_policy``.
            Requires ``rows_df`` to carry ``match_id``; applies
            query-time-visible churn events per side.

    Returns:
        A ``(n,)`` numpy array of ``float``: ``rating_a - rating_b``
        per row, where an unseen side is ``initial_rating`` (or its
        mapped prior when the side's key is in ``initial_ratings``).

    Raises:
        KeyError: If a table lacks a required column (propagated from
            the ledger builder / as-of helpers).
        ValueError: If ``k``/``initial_rating`` is invalid; if
            ``season_policy`` is not a :class:`SeasonPolicy` or
            ``None``; if any league map has a null/NaN score or tied
            scores (propagated from :func:`_replay_full_ledger`); or
            if any row date is null/unparseable (propagated from
            :func:`utils.asof.parse_date_column` inside
            ``merge_asof_lookup``).
        KeyError: If a churn-path ``rows_df`` lacks ``match_id``.
        ValueError: If ``churn_regression`` is invalid or is combined
            with a non-``None`` ``season_policy``.
    """
    k_value = _validate_k(k)
    initial = _validate_initial_rating(initial_rating)
    overrides = _validate_initial_ratings(initial_ratings)
    policy = _validate_season_policy(season_policy)
    churn = _validate_churn_regression(churn_regression)
    if churn is not None:
        _reject_policy_combination(policy, churn)
        asof.require_columns(
            rows_df,
            (
                asof.TEAM1_ID_COL,
                asof.TEAM2_ID_COL,
                asof.DATE_COL,
                asof.MATCH_ID_COL,
            ),
            "rows_df",
        )
        ledger = _replay_full_ledger(
            matches_df,
            maps_df,
            k_value,
            initial,
            initial_ratings=overrides,
            churn_regression=churn,
        )
        queries_a = rows_df[
            [asof.TEAM1_ID_COL, asof.DATE_COL]
        ].reset_index(drop=True)
        queries_b = rows_df[
            [asof.TEAM2_ID_COL, asof.DATE_COL]
        ].reset_index(drop=True)
        looked_a = asof.merge_asof_lookup(
            ledger,
            ("team_id",),
            asof.DATE_COL,
            ("rating", "churn_applied"),
            queries_a,
            (asof.TEAM1_ID_COL,),
            asof.DATE_COL,
        )
        looked_b = asof.merge_asof_lookup(
            ledger,
            ("team_id",),
            asof.DATE_COL,
            ("rating", "churn_applied"),
            queries_b,
            (asof.TEAM2_ID_COL,),
            asof.DATE_COL,
        )
        if overrides:
            default_a = np.array(
                [
                    overrides.get(team_id, initial)
                    for team_id in rows_df[
                        asof.TEAM1_ID_COL
                    ].tolist()
                ],
                dtype=float,
            )
            default_b = np.array(
                [
                    overrides.get(team_id, initial)
                    for team_id in rows_df[
                        asof.TEAM2_ID_COL
                    ].tolist()
                ],
                dtype=float,
            )
        else:
            default_a = initial
            default_b = initial
        raw_rating_a = looked_a["rating"].to_numpy(dtype=float)
        raw_rating_b = looked_b["rating"].to_numpy(dtype=float)
        raw_applied_a = looked_a["churn_applied"].to_numpy(
            dtype=float
        )
        raw_applied_b = looked_b["churn_applied"].to_numpy(
            dtype=float
        )
        rating_a = np.where(
            np.isnan(raw_rating_a), default_a, raw_rating_a
        )
        rating_b = np.where(
            np.isnan(raw_rating_b), default_b, raw_rating_b
        )
        applied_a = np.where(
            np.isnan(raw_applied_a), 0, raw_applied_a
        ).astype(int)
        applied_b = np.where(
            np.isnan(raw_applied_b), 0, raw_applied_b
        ).astype(int)
        t_ns_values = _dates_to_ns_int64(
            asof.parse_date_column(rows_df[asof.DATE_COL])
        )
        events_by_team = _churn_events_by_team(churn)
        team1_values = rows_df[asof.TEAM1_ID_COL].tolist()
        team2_values = rows_df[asof.TEAM2_ID_COL].tolist()
        match_values = rows_df[asof.MATCH_ID_COL].tolist()
        for i in range(len(rows_df)):
            query_mid = str(match_values[i])
            t_ns = int(t_ns_values[i])
            rating_a[i] = _apply_visible_churn_events(
                float(rating_a[i]),
                events_by_team.get(team1_values[i], ()),
                int(applied_a[i]),
                t_ns,
                query_mid,
                churn.rho,
                initial,
            )
            rating_b[i] = _apply_visible_churn_events(
                float(rating_b[i]),
                events_by_team.get(team2_values[i], ()),
                int(applied_b[i]),
                t_ns,
                query_mid,
                churn.rho,
                initial,
            )
        return (rating_a - rating_b).astype(
            dtype=float, copy=False
        )

    if policy is None:
        ledger = _replay_full_ledger(
            matches_df,
            maps_df,
            k_value,
            initial,
            initial_ratings=overrides,
        )
        queries_a = rows_df[
            [asof.TEAM1_ID_COL, asof.DATE_COL]
        ].reset_index(drop=True)
        queries_b = rows_df[
            [asof.TEAM2_ID_COL, asof.DATE_COL]
        ].reset_index(drop=True)
        looked_a = asof.merge_asof_lookup(
            ledger,
            ("team_id",),
            asof.DATE_COL,
            ("rating",),
            queries_a,
            (asof.TEAM1_ID_COL,),
            asof.DATE_COL,
        )
        looked_b = asof.merge_asof_lookup(
            ledger,
            ("team_id",),
            asof.DATE_COL,
            ("rating",),
            queries_b,
            (asof.TEAM2_ID_COL,),
            asof.DATE_COL,
        )
        if overrides:
            default_a = np.array(
                [
                    overrides.get(team_id, initial)
                    for team_id in rows_df[
                        asof.TEAM1_ID_COL
                    ].tolist()
                ],
                dtype=float,
            )
            default_b = np.array(
                [
                    overrides.get(team_id, initial)
                    for team_id in rows_df[
                        asof.TEAM2_ID_COL
                    ].tolist()
                ],
                dtype=float,
            )
        else:
            default_a = initial
            default_b = initial
        rating_a = np.where(
            np.isnan(looked_a["rating"].to_numpy(dtype=float)),
            default_a,
            looked_a["rating"].to_numpy(dtype=float),
        )
        rating_b = np.where(
            np.isnan(looked_b["rating"].to_numpy(dtype=float)),
            default_b,
            looked_b["rating"].to_numpy(dtype=float),
        )
        return (rating_a - rating_b).astype(dtype=float, copy=False)

    ledger = _replay_full_ledger(
        matches_df,
        maps_df,
        k_value,
        initial,
        initial_ratings=overrides,
        season_policy=policy,
    )
    queries_a = rows_df[
        [asof.TEAM1_ID_COL, asof.DATE_COL]
    ].reset_index(drop=True)
    queries_b = rows_df[
        [asof.TEAM2_ID_COL, asof.DATE_COL]
    ].reset_index(drop=True)
    looked_a = asof.merge_asof_lookup(
        ledger,
        ("team_id",),
        asof.DATE_COL,
        ("rating", "season"),
        queries_a,
        (asof.TEAM1_ID_COL,),
        asof.DATE_COL,
    )
    looked_b = asof.merge_asof_lookup(
        ledger,
        ("team_id",),
        asof.DATE_COL,
        ("rating", "season"),
        queries_b,
        (asof.TEAM2_ID_COL,),
        asof.DATE_COL,
    )
    if overrides:
        default_a = np.array(
            [
                overrides.get(team_id, initial)
                for team_id in rows_df[asof.TEAM1_ID_COL].tolist()
            ],
            dtype=float,
        )
        default_b = np.array(
            [
                overrides.get(team_id, initial)
                for team_id in rows_df[asof.TEAM2_ID_COL].tolist()
            ],
            dtype=float,
        )
    else:
        default_a = initial
        default_b = initial
    raw_rating_a = looked_a["rating"].to_numpy(dtype=float)
    raw_rating_b = looked_b["rating"].to_numpy(dtype=float)
    raw_season_a = looked_a["season"].to_numpy(dtype=float)
    raw_season_b = looked_b["season"].to_numpy(dtype=float)
    rating_a = np.where(
        np.isnan(raw_rating_a), default_a, raw_rating_a
    )
    rating_b = np.where(
        np.isnan(raw_rating_b), default_b, raw_rating_b
    )
    if policy.regress_fraction != 0.0:
        query_seasons = _season_of(
            asof.parse_date_column(rows_df[asof.DATE_COL])
        ).astype(int)
        for i in range(len(rows_df)):
            if not np.isnan(raw_rating_a[i]):
                season_a = int(raw_season_a[i])
                if int(query_seasons[i]) > season_a:
                    rating_a[i] = _regress_rating(
                        float(rating_a[i]),
                        season_a,
                        int(query_seasons[i]),
                        policy,
                        initial,
                    )
            if not np.isnan(raw_rating_b[i]):
                season_b = int(raw_season_b[i])
                if int(query_seasons[i]) > season_b:
                    rating_b[i] = _regress_rating(
                        float(rating_b[i]),
                        season_b,
                        int(query_seasons[i]),
                        policy,
                        initial,
                    )
    return (rating_a - rating_b).astype(dtype=float, copy=False)



def elo_rating(
    team_id: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
    *,
    initial_ratings: Mapping[str, float] | None = None,
) -> float:
    """Return one team's Elo rating as of a cutoff date.

    Replays the full league history strictly before ``date`` (via
    :func:`_replay_ratings_as_of`) and returns the queried team's rating
    after the replay. A team with zero as-of maps (unseen team, or a
    cutoff before its first completed match) is not an error: it returns
    exactly ``initial_rating``, matching ``utils.asof``'s "unknown team
    is empty, not an error" convention.

    Args:
        team_id: The queried team's stable id (a string matching the
            dtype of ``team1_id``/``team2_id``).
        date: The as-of cutoff; maps dated equal to or after this are
            excluded (strict ``<``).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The K-factor (see :func:`_validate_k`).
        initial_rating: The starting rating (see
            :func:`_validate_initial_rating`); also the exact value
            returned for a team with no as-of maps.
        initial_ratings: Optional per-team starting-rating mapping
            (validated by :func:`_validate_initial_ratings`); a key in
            the mapping starts at its mapped value instead of
            ``initial_rating`` and is the value returned for a team
            with no as-of maps. ``None`` or empty is bit-identical to
            no override.

    Returns:
        The team's rating as a ``float`` after replaying every as-of
        map; ``initial_rating`` (coerced to ``float``) if the team has
        no as-of maps, or its mapped prior when the team is in
        ``initial_ratings``.

    Raises:
        KeyError: If either table lacks a required column (propagated
            from :func:`_replay_ratings_as_of`).
        ValueError: If ``k`` or ``initial_rating`` is invalid; if an
            as-of map has a null/NaN score or tied scores; or if the
            query date or a row date is null/unparseable/timezone-aware
            (all propagated from :func:`_replay_ratings_as_of`).
        TypeError: If the query date is list-like (propagated from
            :func:`_replay_ratings_as_of`).
    """
    initial = _validate_initial_rating(initial_rating)
    overrides = _validate_initial_ratings(initial_ratings)
    ratings = _replay_ratings_as_of(
        date,
        matches_df,
        maps_df,
        k,
        initial,
        initial_ratings=overrides,
    )
    return ratings.get(team_id, overrides.get(team_id, initial))


def elo_differential(
    team_a_id: str,
    team_b_id: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
    *,
    initial_ratings: Mapping[str, float] | None = None,
    season_policy: SeasonPolicy | None = None,
    churn_regression: ChurnRegression | None = None,
    match_id=None,
) -> EloDifferential:
    """Return the signed and absolute Elo differential between two teams.

    Computes both teams' ratings from **one shared replay** (a single
    :func:`_replay_ratings_as_of` call — not two independent
    ``elo_rating`` calls, which would replay the whole league twice) and
    packages them, plus the signed ``rating_a - rating_b`` and its
    absolute value, into an :class:`EloDifferential`. This is the
    primary consumer-facing function for M15's team-parity input.

    Args:
        team_a_id: The first team's stable id.
        team_b_id: The second team's stable id.
        date: The as-of cutoff; maps dated equal to or after this are
            excluded (strict ``<``).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The K-factor (see :func:`_validate_k`).
        initial_rating: The starting rating (see
            :func:`_validate_initial_rating`); also the default for a
            side with no as-of maps.
        initial_ratings: Optional per-team starting-rating mapping
            (validated by :func:`_validate_initial_ratings`); a key in
            the mapping starts at its mapped value instead of
            ``initial_rating`` and is the default for a side with no
            as-of maps. ``None`` or empty is bit-identical to no
            override.
        season_policy: Optional :class:`SeasonPolicy` (M43.5c,
            keyword-only); ``None`` runs the unmodified code path and
            the identity policy is bit-identical to it.
        churn_regression: Optional :class:`ChurnRegression` (M46b,
            keyword-only); mutually exclusive with ``season_policy``
            and requires a non-``None`` ``match_id``.
        match_id: The queried row's match id (required with
            ``churn_regression`` so the own-match opener is visible).

    Returns:
        An :class:`EloDifferential` holding both ratings, the signed
        ``differential = rating_a - rating_b`` and
        ``abs_differential = abs(differential)``. Two unseen teams yield
        ``differential == 0.0`` and ``abs_differential == 0.0``.

    Raises:
        KeyError: If either table lacks a required column (propagated
            from :func:`_replay_ratings_as_of`).
        ValueError: If ``k`` or ``initial_rating`` is invalid; if
            ``season_policy`` is not a :class:`SeasonPolicy` or
            ``None``; if an as-of map has a null/NaN score or tied
            scores; or if the query date or a row date is
            null/unparseable/timezone-aware (all propagated from
            :func:`_replay_ratings_as_of`).
        TypeError: If the query date is list-like (propagated from
            :func:`_replay_ratings_as_of`).
        ValueError: If ``churn_regression`` is invalid, combined with
            a non-``None`` ``season_policy``, or lacks ``match_id``.
    """
    initial = _validate_initial_rating(initial_rating)
    overrides = _validate_initial_ratings(initial_ratings)
    churn = _validate_churn_regression(churn_regression)
    if churn is not None:
        _reject_policy_combination(season_policy, churn)
        if match_id is None:
            raise ValueError(
                "churn_regression requires a non-None match_id"
            )
        ratings, applied = _replay_ratings_and_churn_as_of(
            date,
            matches_df,
            maps_df,
            k,
            initial,
            initial_ratings=overrides,
            churn=churn,
        )
        events_by_team = _churn_events_by_team(churn)
        t_ns = int(
            _dates_to_ns_int64(
                [asof.parse_query_date(date)]
            )[0]
        )
        query_mid = str(match_id)
        rating_a = ratings.get(
            team_a_id, overrides.get(team_a_id, initial)
        )
        rating_b = ratings.get(
            team_b_id, overrides.get(team_b_id, initial)
        )
        rating_a = _apply_visible_churn_events(
            float(rating_a),
            events_by_team.get(team_a_id, ()),
            int(applied.get(team_a_id, 0)),
            t_ns,
            query_mid,
            churn.rho,
            initial,
        )
        rating_b = _apply_visible_churn_events(
            float(rating_b),
            events_by_team.get(team_b_id, ()),
            int(applied.get(team_b_id, 0)),
            t_ns,
            query_mid,
            churn.rho,
            initial,
        )
        differential = rating_a - rating_b
        return EloDifferential(
            team_a_id=team_a_id,
            team_b_id=team_b_id,
            date=date,
            rating_a=rating_a,
            rating_b=rating_b,
            differential=differential,
            abs_differential=abs(differential),
        )
    ratings = _replay_ratings_as_of(
        date,
        matches_df,
        maps_df,
        k,
        initial,
        initial_ratings=overrides,
        season_policy=season_policy,
    )

    rating_a = ratings.get(team_a_id, overrides.get(team_a_id, initial))
    rating_b = ratings.get(team_b_id, overrides.get(team_b_id, initial))
    differential = rating_a - rating_b

    return EloDifferential(
        team_a_id=team_a_id,
        team_b_id=team_b_id,
        date=date,
        rating_a=rating_a,
        rating_b=rating_b,
        differential=differential,
        abs_differential=abs(differential),
    )


def _validate_prior_sd(prior_sd) -> float:
    """Validate the region-offset prior SD and return it as a float.

    The prior SD is a Gaussian prior standard deviation in Elo points
    on every region offset. It must be a finite real ``>= 0``; ``0.0``
    is the documented "disabled" switch. Bools and non-real values are
    rejected rather than silently coerced.

    Args:
        prior_sd: The proposed prior SD. Any real number is coerced to
            ``float``, except ``bool`` (rejected).

    Returns:
        ``prior_sd`` as a non-negative finite ``float``.

    Raises:
        ValueError: If ``prior_sd`` is a bool, cannot be coerced to a
            float, or is NaN, infinite, or negative.
    """
    if type(prior_sd) is bool:
        raise ValueError(
            f"prior_sd must be a non-negative finite real, got {prior_sd!r}"
        )
    try:
        value = float(prior_sd)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "prior_sd must be a non-negative finite real, "
            f"got {prior_sd!r}"
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            "prior_sd must be a non-negative finite real, "
            f"got {prior_sd!r}"
        )
    return value


def team_league_regions(matches_df: pd.DataFrame) -> dict[str, str]:
    """Map every team id to its single league region.

    Over completed matches whose ``region`` column is non-null and not
    ``"international"``, each team id (``team1_id`` or ``team2_id``)
    collects the set of regions it appeared under. Exactly one region
    gives that region; two or more raise ``ValueError`` naming the team
    and its regions. A team with no league match is absent (unknown).
    When the table has no ``region`` column the result is ``{}`` (the
    v1 fast path). Membership is treated as static franchise metadata,
    so all league rows are used (not as-of rows); no results are read.

    Args:
        matches_df: The materialised ``matches`` table. Requires
            ``team1_id``, ``team2_id`` and ``status`` when ``region``
            is present.

    Returns:
        A ``dict`` mapping each team id to its league region string.

    Raises:
        KeyError: If ``region`` is present but ``team1_id``,
            ``team2_id`` or ``status`` is missing.
        ValueError: If any team appears under more than one league
            region.
    """
    if REGION_COL not in matches_df.columns:
        return {}
    asof.require_columns(
        matches_df,
        (asof.TEAM1_ID_COL, asof.TEAM2_ID_COL, asof.STATUS_COL),
        "matches_df",
    )
    completed = matches_df[
        matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    ]
    regions_by_team: dict[str, set[str]] = {}
    for row in completed.itertuples(index=False):
        region = getattr(row, REGION_COL)
        if pd.isna(region) or region == INTERNATIONAL_REGION:
            continue
        for team in (
            getattr(row, asof.TEAM1_ID_COL),
            getattr(row, asof.TEAM2_ID_COL),
        ):
            if pd.isna(team):
                continue
            regions_by_team.setdefault(team, set()).add(region)
    result: dict[str, str] = {}
    for team, team_regions in regions_by_team.items():
        if len(team_regions) > 1:
            raise ValueError(
                f"team {team!r} spans multiple league regions: "
                f"{sorted(team_regions)}"
            )
        result[team] = next(iter(team_regions))
    return result


def _spans_multiple_league_regions(matches_df: pd.DataFrame) -> bool:
    """Cheaply check whether completed matches span >= 2 league regions.

    The vectorised fast-path test shared by the single-row and batched
    region-offset entry points, run before :func:`team_league_regions`
    to avoid building anything on single-region tables (v1).

    Args:
        matches_df: The materialised ``matches`` table.

    Returns:
        ``True`` only when ``region`` is present and the completed,
        non-international, non-null region values contain at least two
        distinct regions; ``False`` otherwise (including a missing
        ``region`` column).

    Raises:
        KeyError: If ``region`` is present but ``status`` is missing.
    """
    if REGION_COL not in matches_df.columns:
        return False
    completed = matches_df[
        matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    ]
    if completed.empty:
        return False
    regions = completed[REGION_COL]
    regions = regions[regions.notna() & (regions != INTERNATIONAL_REGION)]
    return regions.nunique() >= 2


def _sigmoid_array(z: np.ndarray) -> np.ndarray:
    """Return the logistic sigmoid of an array, computed stably.

    Splits the input on sign so ``exp`` never overflows: the positive
    branch uses ``1 / (1 + exp(-z))`` and the negative branch uses
    ``exp(z) / (1 + exp(z))``.

    Args:
        z: A numpy array of finite logits.

    Returns:
        A numpy array of the same shape with values in ``(0, 1)``.

    Raises:
        Nothing (total for finite inputs).
    """
    out = np.empty_like(z, dtype=float)
    positive = z >= 0.0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def _region_components(
    region_list: list[str], pairs: set[tuple[str, str]]
) -> tuple[tuple[str, ...], ...]:
    """Compute connected components of the region graph via union-find.

    Nodes are every known league region; an edge is a region pair with
    at least one cross-region map. A region with no cross maps is its
    own singleton.

    Args:
        region_list: The known league regions (any order; output is
            sorted).
        pairs: Unordered region pairs (``a``, ``b`` with ``a < b``)
            that have at least one cross-region map.

    Returns:
        A sorted tuple of sorted region tuples, one per component.

    Raises:
        Nothing (all nodes are valid strings from ``region_list``).
    """
    parent = {region: region for region in region_list}

    def find(node: str) -> str:
        """Return the union-find root of ``node``.

        Args:
            node: The region to locate.

        Returns:
            The root region of ``node``.

        Raises:
            Nothing (``node`` is a known region).
        """
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in pairs:
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a
    grouped: dict[str, list[str]] = {}
    for region in region_list:
        grouped.setdefault(find(region), []).append(region)
    components = tuple(
        tuple(sorted(members)) for members in grouped.values()
    )
    return tuple(sorted(components))


def _cross_region_maps(
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    regions: dict[str, str],
    k: float,
    initial_rating: float,
    *,
    initial_ratings: Mapping[str, float] | None = None,
    season_policy: SeasonPolicy | None = None,
    churn_regression: ChurnRegression | None = None,
) -> pd.DataFrame:
    """Build the all-dates cross-region map table for the offset fit.

    One row per finished map of a completed match whose two teams both
    have a known league region and those regions differ. Computes each
    map's as-of Elo differential with one
    :func:`batched_elo_differential` call over those rows (the same
    value the ``elo_differential`` feature uses). The rows are unordered
    by date here; callers filter by the strict cutoff.

    Args:
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        regions: The ``team_id -> league region`` mapping from
            :func:`team_league_regions`.
        k: The K-factor (already validated).
        initial_rating: The starting rating (already validated).
        initial_ratings: Optional per-team starting-rating mapping
            (validated by :func:`_validate_initial_ratings`) passed
            through to :func:`batched_elo_differential`.
        season_policy: Optional :class:`SeasonPolicy` (M43.5c,
            keyword-only) passed through to
            :func:`batched_elo_differential` so the pre-map Elo
            differential ``d`` uses the same policy.
        churn_regression: Optional :class:`ChurnRegression` (M46b,
            keyword-only) passed through to
            :func:`batched_elo_differential`; mutually exclusive with
            ``season_policy``.

    Returns:
        A ``pandas.DataFrame`` with columns ``match_id``, ``map_index``,
        ``date``, ``r1``, ``r2``, ``y`` (1 if team1 won) and ``d``
        (as-of Elo differential), one row per cross-region map; an
        empty frame with those columns when there are none.

    Raises:
        KeyError: If either table lacks a required column (propagated
            from ``utils.asof.require_columns``).
        ValueError: If completed matches contain duplicate
            ``match_id`` values, if ``season_policy`` is invalid, or if
            any league map has a null/tied score (propagated from
            :func:`batched_elo_differential`).
        ValueError: If ``churn_regression`` is invalid or combined with
            ``season_policy``.
    """
    churn = _validate_churn_regression(churn_regression)
    _reject_policy_combination(season_policy, churn)
    columns = [
        asof.MATCH_ID_COL,
        MAP_INDEX_COL,
        asof.DATE_COL,
        "r1",
        "r2",
        "y",
        "d",
    ]
    asof.require_columns(matches_df, _MATCHES_REQUIRED, "matches_df")
    completed = matches_df[
        matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    ]
    if completed[asof.MATCH_ID_COL].duplicated().any():
        raise ValueError(
            "matches_df contains duplicate match_id values among the "
            "completed rows; the region-offset map join would fan out"
        )
    finished_maps = maps_df[maps_df[asof.WINNER_COL].notna()][
        [
            asof.MATCH_ID_COL,
            MAP_INDEX_COL,
            TEAM1_SCORE_COL,
            TEAM2_SCORE_COL,
        ]
    ]
    join_frame = completed[
        [
            asof.MATCH_ID_COL,
            asof.TEAM1_ID_COL,
            asof.TEAM2_ID_COL,
            asof.DATE_COL,
        ]
    ]
    joined = finished_maps.merge(
        join_frame, on=asof.MATCH_ID_COL, how="inner"
    )
    if joined.empty:
        return pd.DataFrame(columns=columns)
    r1 = joined[asof.TEAM1_ID_COL].map(regions)
    r2 = joined[asof.TEAM2_ID_COL].map(regions)
    mask = r1.notna() & r2.notna() & (r1 != r2)
    sub = joined[mask].copy()
    if sub.empty:
        return pd.DataFrame(columns=columns)
    sub["r1"] = r1[mask].to_numpy()
    sub["r2"] = r2[mask].to_numpy()
    policy_kwargs: dict[str, object] = {}
    if season_policy is not None:
        policy_kwargs["season_policy"] = season_policy
    if churn is not None:
        policy_kwargs["churn_regression"] = churn
    sub["d"] = batched_elo_differential(
        sub,
        matches_df,
        maps_df,
        k=k,
        initial_rating=initial_rating,
        initial_ratings=initial_ratings,
        **policy_kwargs,
    )
    sub["y"] = (
        sub[TEAM1_SCORE_COL] > sub[TEAM2_SCORE_COL]
    ).astype(int)
    return sub[columns].reset_index(drop=True)


def _fit_offsets(
    sub: pd.DataFrame, region_list: list[str], prior_sd: float
) -> tuple[np.ndarray, int]:
    """Fit the ridge Bradley-Terry region offsets by Newton's method.

    Minimises ``sum_i NLL(y_i, sigmoid(s * (d_i + o[r1_i] -
    o[r2_i]))) + sum_r o_r^2 / (2 * sd^2)`` with ``s = ln(10)/400``
    from ``o = 0``, stopping when ``max|step| < 1e-10`` (at most 100
    iterations). An empty ``sub`` or ``prior_sd == 0`` returns zeros
    and ``n_iter = 0``. The problem is strictly convex for a positive
    SD, so Newton's method should always converge.

    Args:
        sub: Cross-region map rows with columns ``r1``, ``r2``, ``y``
            and ``d`` (a date-filtered slice of
            :func:`_cross_region_maps`).
        region_list: The sorted known league regions defining the
            offset vector order.
        prior_sd: The Gaussian prior SD in Elo points (already
            validated non-negative finite).

    Returns:
        A ``(offsets, n_iter)`` tuple: the fitted offset vector aligned
        to ``region_list`` and the Newton iteration count.

    Raises:
        ValueError: If the Newton iteration does not converge within
            100 iterations, or if ``sub`` names a region absent from
            ``region_list``.
    """
    n_regions = len(region_list)
    if sub.empty or prior_sd == 0.0 or n_regions == 0:
        return np.zeros(n_regions, dtype=float), 0
    index = {region: i for i, region in enumerate(region_list)}
    try:
        r1_idx = sub["r1"].map(index).to_numpy(dtype=int)
        r2_idx = sub["r2"].map(index).to_numpy(dtype=int)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "cross-region map names a region absent from region_list"
        ) from exc
    n_rows = len(sub)
    design = np.zeros((n_rows, n_regions), dtype=float)
    positions = np.arange(n_rows)
    design[positions, r1_idx] += 1.0
    design[positions, r2_idx] -= 1.0
    diffs = sub["d"].to_numpy(dtype=float)
    outcomes = sub["y"].to_numpy(dtype=float)
    ridge = 1.0 / (prior_sd * prior_sd)
    offsets = np.zeros(n_regions, dtype=float)
    identity = np.eye(n_regions, dtype=float)
    for iteration in range(1, _OFFSET_MAX_ITER + 1):
        logits = _ELO_SCALE * (diffs + design @ offsets)
        probs = _sigmoid_array(logits)
        grad = _ELO_SCALE * (design.T @ (probs - outcomes))
        grad = grad + ridge * offsets
        weights = probs * (1.0 - probs)
        hess = (_ELO_SCALE ** 2) * (
            design.T @ (design * weights[:, None])
        )
        hess = hess + ridge * identity
        step = np.linalg.solve(hess, grad)
        offsets = offsets - step
        if float(np.max(np.abs(step))) < _OFFSET_TOL:
            return offsets, iteration
    raise ValueError(
        "region offset Newton fit did not converge within "
        f"{_OFFSET_MAX_ITER} iterations"
    )


def _compute_region_offsets(
    date: str,
    query: pd.Timestamp,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float,
    initial_rating: float,
    prior_sd: float,
) -> RegionOffsets:
    """Compute the as-of region offsets and connectivity block.

    The uncached core of :func:`region_offsets_as_of`: builds the team
    league regions and the cross-region map table, filters the table to
    maps dated strictly before ``query``, fits the offsets, and
    assembles the connectivity diagnostics on :class:`RegionOffsets`.

    Args:
        date: The original cutoff string stored on the result.
        query: The parsed cutoff timestamp (strict ``<`` filter).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The validated K-factor.
        initial_rating: The validated starting rating.
        prior_sd: The validated prior SD.

    Returns:
        A :class:`RegionOffsets` for the cutoff.

    Raises:
        KeyError: If a table lacks a required column (propagated).
        ValueError: If a team spans multiple league regions, completed
            matches have duplicate ids, a league map has a null/tied
            score, or the Newton fit does not converge (propagated).
    """
    regions = team_league_regions(matches_df)
    region_list = sorted(set(regions.values()))
    cross = _cross_region_maps(
        matches_df, maps_df, regions, k, initial_rating
    )
    if cross.empty:
        sub = cross
    else:
        parsed = asof.parse_date_column(cross[asof.DATE_COL])
        sub = cross.loc[(parsed < query).to_numpy()].reset_index(drop=True)
    offsets_arr, n_iter = _fit_offsets(sub, region_list, prior_sd)
    offsets = {
        region: float(offsets_arr[i])
        for i, region in enumerate(region_list)
    }
    maps_by_region = {region: 0 for region in region_list}
    pair_map_counts: dict[str, int] = {}
    pair_match_ids: dict[str, set] = {}
    pairs: set[tuple[str, str]] = set()
    for row in sub.itertuples(index=False):
        r1 = row.r1
        r2 = row.r2
        maps_by_region[r1] = maps_by_region.get(r1, 0) + 1
        maps_by_region[r2] = maps_by_region.get(r2, 0) + 1
        a, b = (r1, r2) if r1 < r2 else (r2, r1)
        key = f"{a}|{b}"
        pair_map_counts[key] = pair_map_counts.get(key, 0) + 1
        pair_match_ids.setdefault(key, set()).add(row.match_id)
        pairs.add((a, b))
    pair_maps = dict(sorted(pair_map_counts.items()))
    pair_matches = {
        key: len(ids) for key, ids in sorted(pair_match_ids.items())
    }
    components = _region_components(region_list, pairs)
    return RegionOffsets(
        date=date,
        prior_sd=prior_sd,
        offsets=offsets,
        n_cross_maps=len(sub),
        n_cross_matches=int(
            sub[asof.MATCH_ID_COL].nunique() if not sub.empty else 0
        ),
        maps_by_region=dict(sorted(maps_by_region.items())),
        pair_maps=pair_maps,
        pair_matches=pair_matches,
        components=components,
        is_connected=len(components) <= 1,
        n_iter=n_iter,
    )


def region_offsets_as_of(
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    *,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
    prior_sd: float = REGION_OFFSET_PRIOR_SD,
) -> RegionOffsets:
    """Return the as-of cross-region Elo offsets and connectivity block.

    Fits the ridge Bradley-Terry region offsets from cross-region maps
    dated strictly before ``date`` (see the module docstring's
    "Region offset (M47.1b)" section) and returns them with the
    connectivity diagnostics on :class:`RegionOffsets`. Results are
    memoised in a module-level cache keyed by ``(id(matches_df),
    id(maps_df), date, k, initial_rating, prior_sd)``, storing the two
    frames and the result and verifying ``is`` identity on a hit; the
    cache is cleared when it reaches 4,096 entries. Dates are parsed
    through :func:`utils.asof.parse_query_date` / :func:`parse_date_column`.

    Args:
        date: The as-of cutoff; cross-region maps dated equal to or
            after this are excluded (strict ``<``).
        matches_df: The materialised ``matches`` table (may carry
            ``region``; without it every offset is 0.0).
        maps_df: The materialised ``maps`` table.
        k: The K-factor for the as-of Elo differentials (validated).
        initial_rating: The starting rating (validated).
        prior_sd: The Gaussian prior SD in Elo points (validated;
            ``0.0`` disables the offset fit).

    Returns:
        A :class:`RegionOffsets` for the cutoff.

    Raises:
        ValueError: If ``k``/``initial_rating``/``prior_sd`` is
            invalid; if the query date or a cross-region row date is
            null/unparseable/timezone-aware; if a team spans multiple
            league regions; if completed matches contain duplicate
            ``match_id`` values; if a league map has a null/tied score;
            or if the Newton fit does not converge.
        KeyError: If a table lacks a required column (propagated).
        TypeError: If the query date is list-like (propagated from
            :func:`utils.asof.parse_query_date`).
    """
    prior = _validate_prior_sd(prior_sd)
    k_value = _validate_k(k)
    initial = _validate_initial_rating(initial_rating)
    query = asof.parse_query_date(date)
    key = (id(matches_df), id(maps_df), date, k_value, initial, prior)
    entry = _REGION_OFFSET_CACHE.get(key)
    if (
        entry is not None
        and entry[0] is matches_df
        and entry[1] is maps_df
    ):
        return entry[2]
    result = _compute_region_offsets(
        date,
        query,
        matches_df,
        maps_df,
        k_value,
        initial,
        prior,
    )
    if len(_REGION_OFFSET_CACHE) >= _REGION_OFFSET_CACHE_MAX:
        _REGION_OFFSET_CACHE.clear()
    _REGION_OFFSET_CACHE[key] = (matches_df, maps_df, result)
    return result


def region_offset_adjustment(
    team1_id: str,
    team2_id: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    *,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
    prior_sd: float = REGION_OFFSET_PRIOR_SD,
) -> float:
    """Return the single-row region-offset adjustment in Elo points.

    The adjustment is ``offsets[r1] - offsets[r2]`` from
    :func:`region_offsets_as_of` at ``date``. It is exactly 0.0 when
    either team's region is unknown, both teams share a region,
    ``prior_sd == 0.0``, or the v1 fast path applies (no ``region``
    column or fewer than two league regions among completed matches).

    Args:
        team1_id: Team 1's stable id.
        team2_id: Team 2's stable id.
        date: The as-of cutoff (strict ``<``).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The K-factor for the as-of Elo differentials (validated).
        initial_rating: The starting rating (validated).
        prior_sd: The Gaussian prior SD in Elo points (validated).

    Returns:
        The adjustment in Elo points (``0.0`` on the no-op cases).

    Raises:
        ValueError: If ``k``/``initial_rating``/``prior_sd`` is
            invalid, or any error propagated from
            :func:`region_offsets_as_of`.
        KeyError: If a table lacks a required column (propagated).
        TypeError: If the query date is list-like (propagated).
    """
    prior = _validate_prior_sd(prior_sd)
    k_value = _validate_k(k)
    initial = _validate_initial_rating(initial_rating)
    if prior == 0.0 or not _spans_multiple_league_regions(matches_df):
        return 0.0
    regions = team_league_regions(matches_df)
    r1 = regions.get(team1_id)
    r2 = regions.get(team2_id)
    if r1 is None or r2 is None or r1 == r2:
        return 0.0
    offsets = region_offsets_as_of(
        date,
        matches_df,
        maps_df,
        k=k_value,
        initial_rating=initial,
        prior_sd=prior,
    ).offsets
    return offsets[r1] - offsets[r2]


def batched_region_offset_adjustment(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    *,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
    prior_sd: float = REGION_OFFSET_PRIOR_SD,
) -> np.ndarray:
    """Return per-row region-offset adjustments (batched sibling).

    The v1 fast path (no ``region`` column, fewer than two league
    regions, or ``prior_sd == 0.0``) returns zeros without building
    anything. Otherwise the cross-region map table is built once and
    the offset fit runs once per distinct row date (cached inside the
    call), then each row's ``offsets[r1] - offsets[r2]`` is written; a
    row whose region is unknown or shared gets exactly 0.0. Exact
    parity with :func:`region_offset_adjustment` holds because both
    paths use the same cross table, region order and Newton fit.

    Args:
        rows_df: The row table; needs ``team1_id``, ``team2_id`` and
            ``date`` columns. Row order is preserved in the output.
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The K-factor for the as-of Elo differentials (validated).
        initial_rating: The starting rating (validated).
        prior_sd: The Gaussian prior SD in Elo points (validated).

    Returns:
        A ``(n,)`` numpy array of ``float`` adjustments in Elo points.

    Raises:
        KeyError: If a table lacks a required column (propagated).
        ValueError: If ``k``/``initial_rating``/``prior_sd`` is
            invalid; if any row date is null/unparseable/timezone-aware
            (when its regions differ); or the fit errors propagated
            from :func:`_compute_region_offsets`'s helpers.
        TypeError: If a row date is list-like (propagated).
    """
    prior = _validate_prior_sd(prior_sd)
    k_value = _validate_k(k)
    initial = _validate_initial_rating(initial_rating)
    asof.require_columns(
        rows_df,
        (asof.TEAM1_ID_COL, asof.TEAM2_ID_COL, asof.DATE_COL),
        "rows_df",
    )
    n_rows = len(rows_df)
    out = np.zeros(n_rows, dtype=float)
    if n_rows == 0 or prior == 0.0:
        return out
    if not _spans_multiple_league_regions(matches_df):
        return out
    regions = team_league_regions(matches_df)
    region_list = sorted(set(regions.values()))
    cross = _cross_region_maps(
        matches_df, maps_df, regions, k_value, initial
    )
    cross_dates = (
        None
        if cross.empty
        else asof.parse_date_column(cross[asof.DATE_COL]).to_numpy()
    )
    fits: dict = {}
    team1_values = rows_df[asof.TEAM1_ID_COL].tolist()
    team2_values = rows_df[asof.TEAM2_ID_COL].tolist()
    date_values = rows_df[asof.DATE_COL].tolist()
    for i in range(n_rows):
        r1 = regions.get(team1_values[i])
        r2 = regions.get(team2_values[i])
        if r1 is None or r2 is None or r1 == r2:
            continue
        row_date = date_values[i]
        if row_date not in fits:
            query = asof.parse_query_date(row_date)
            if cross.empty:
                sub = cross
            else:
                sub = cross.loc[cross_dates < query.to_datetime64()]
            offsets_arr, _n_iter = _fit_offsets(
                sub.reset_index(drop=True), region_list, prior
            )
            fits[row_date] = {
                region: float(offsets_arr[j])
                for j, region in enumerate(region_list)
            }
        offsets = fits[row_date]
        out[i] = offsets[r1] - offsets[r2]
    return out


def _validate_tau(value, name: str) -> float:
    """Validate a hierarchical region-strength prior SD (tau).

    The prior SDs are Gaussian standard deviations in Elo points. Each
    must be a finite real ``>= 0`` (``0.0`` drops the corresponding
    parameter block). Bools and non-real values are rejected.

    Args:
        value: The proposed prior SD. Any real number is coerced to
            ``float``, except bools (rejected).
        name: The parameter name inserted into the error message.

    Returns:
        ``value`` as a non-negative finite ``float``.

    Raises:
        ValueError: If ``value`` is a bool, cannot be coerced to a
            float, or is NaN, infinite, or negative.
    """
    if type(value) is bool or isinstance(value, np.bool_):
        raise ValueError(
            f"{name} must be a non-negative finite real, got {value!r}"
        )
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a non-negative finite real, got {value!r}"
        ) from exc
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(
            f"{name} must be a non-negative finite real, got {value!r}"
        )
    return result


def _season_of(timestamps: np.ndarray | pd.Series) -> np.ndarray:
    """Return the calendar year of each timestamp as an int array.

    Season is the calendar year of a map's date (or of the query date),
    not the ``season`` column: rows passed to the batched path do not
    carry ``season`` and VCT seasons run Jan-Oct inside one calendar
    year.

    Args:
        timestamps: Parsed datetime values (a numpy datetime64 array or
            a pandas Series of timestamps).

    Returns:
        An integer numpy array of calendar years aligned to
        ``timestamps``.

    Raises:
        ValueError: If a timestamp cannot be converted to a datetime
            (propagated from ``pandas.DatetimeIndex``).
    """
    return pd.DatetimeIndex(timestamps).year.to_numpy(dtype=int)


def _fit_hierarchical_offsets(
    sub: pd.DataFrame,
    region_list: list[str],
    seasons: np.ndarray,
    query_season: int,
    tau_all: float,
    tau_season: float,
) -> dict:
    """Fit the hierarchical ridge Bradley-Terry region offsets.

    Minimises the penalised NLL over an all-time region offset
    ``a_r ~ N(0, tau_all^2)`` and a region-season deviation
    ``b_{r,y} ~ N(0, tau_season^2)`` on the cross-region rows ``sub``:

    ``sum_i NLL(y_i, sigma(s * (d_i + a[r1] + b[r1, y_i] - a[r2]
    - b[r2, y_i]))) + sum_r a_r^2/(2 tau_all^2) + sum_{r,y}
    b_{r,y}^2/(2 tau_season^2)`` with ``s = ln(10)/400``. Newton's
    method starts from all zeros and stops at ``max|step| < 1e-10``
    within 100 iterations. The returned ``theta`` is the ungated
    effective offset ``a_r + b_{r, query_season}`` (with ``b = 0`` when
    the query-season parameter is absent). The posterior Hessian at the
    MAP gives ``posterior_sd[r] = sqrt(m_r^T H^-1 m_r)`` where ``m_r``
    selects ``a_r + b_{r, query_season}``.

    Args:
        sub: Cross-region map rows with columns ``r1``, ``r2``, ``y``
            and ``d`` (a date-filtered slice of the cross-region
            table).
        region_list: The sorted known league regions defining the
            vector order.
        seasons: Integer calendar-year array aligned to ``sub``.
        query_season: The query (cutoff) calendar year.
        tau_all: Validated all-time prior SD (``0.0`` drops ``a``).
        tau_season: Validated season-deviation prior SD (``0.0`` drops
            ``b``).

    Returns:
        A dict with keys ``theta`` (``np.ndarray`` of length
        ``len(region_list)``), ``a``, ``b_query``, ``posterior_sd``
        (list of ``float`` or ``None``), ``n_eff``,
        ``n_eff_season`` and ``n_iter``. With no parameters, no rows
        or an empty region list, the arrays are zeros,
        ``posterior_sd`` entries are ``None`` and ``n_iter`` is ``0``.

    Raises:
        ValueError: If Newton's method does not converge within 100
            iterations; if ``sub`` names a region absent from
            ``region_list``; or if ``seasons`` is not aligned to
            ``sub``.
    """
    n_regions = len(region_list)
    zeros = np.zeros(n_regions, dtype=float)
    no_sd: list[float | None] = [None for _ in region_list]
    zero_n = np.zeros(n_regions, dtype=float)
    seasons_arr = np.asarray(seasons, dtype=int)
    if seasons_arr.shape[0] != len(sub):
        raise ValueError(
            "seasons must be aligned to the cross-region rows"
        )
    if (
        n_regions == 0
        or len(sub) == 0
        or (tau_all == 0.0 and tau_season == 0.0)
    ):
        return {
            "theta": zeros,
            "a": zeros.copy(),
            "b_query": zeros.copy(),
            "posterior_sd": no_sd,
            "n_eff": zero_n,
            "n_eff_season": zero_n.copy(),
            "n_iter": 0,
        }
    index = {region: i for i, region in enumerate(region_list)}
    try:
        r1_idx = sub["r1"].map(index).to_numpy(dtype=int)
        r2_idx = sub["r2"].map(index).to_numpy(dtype=int)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "cross-region map names a region absent from region_list"
        ) from exc
    n_rows = len(sub)
    unique_seasons = sorted({int(value) for value in seasons_arr})
    params: list[tuple[str, object]] = []
    a_index: dict[str, int] = {}
    if tau_all > 0.0:
        for region in region_list:
            a_index[region] = len(params)
            params.append(("a", region))
    b_index: dict[tuple[str, int], int] = {}
    if tau_season > 0.0:
        for year in unique_seasons:
            for region in region_list:
                b_index[(region, year)] = len(params)
                params.append(("b", (region, year)))
    n_params = len(params)
    design = np.zeros((n_rows, n_params), dtype=float)
    if tau_all > 0.0:
        positions = np.arange(n_rows)
        design[positions, r1_idx] += 1.0
        design[positions, r2_idx] -= 1.0
    if tau_season > 0.0:
        for i in range(n_rows):
            year = int(seasons_arr[i])
            design[i, b_index[(region_list[r1_idx[i]], year)]] += 1.0
            design[i, b_index[(region_list[r2_idx[i]], year)]] -= 1.0
    prior_precision = np.zeros(n_params, dtype=float)
    for position, (kind, _key) in enumerate(params):
        if kind == "a":
            prior_precision[position] = 1.0 / (tau_all * tau_all)
        else:
            prior_precision[position] = 1.0 / (
                tau_season * tau_season
            )
    diffs = sub["d"].to_numpy(dtype=float)
    outcomes = sub["y"].to_numpy(dtype=float)
    values = np.zeros(n_params, dtype=float)
    n_iter = 0
    converged = False
    for iteration in range(1, _OFFSET_MAX_ITER + 1):
        logits = _ELO_SCALE * (diffs + design @ values)
        probs = _sigmoid_array(logits)
        grad = _ELO_SCALE * (design.T @ (probs - outcomes))
        grad = grad + prior_precision * values
        weights = probs * (1.0 - probs)
        hess = (_ELO_SCALE ** 2) * (
            design.T @ (design * weights[:, None])
        )
        hess = hess + np.diag(prior_precision)
        step = np.linalg.solve(hess, grad)
        values = values - step
        n_iter = iteration
        if float(np.max(np.abs(step))) < _OFFSET_TOL:
            converged = True
            break
    if not converged:
        raise ValueError(
            "region strength Newton fit did not converge within "
            f"{_OFFSET_MAX_ITER} iterations"
        )
    logits = _ELO_SCALE * (diffs + design @ values)
    probs = _sigmoid_array(logits)
    weights = probs * (1.0 - probs)
    hess = (_ELO_SCALE ** 2) * (
        design.T @ (design * weights[:, None])
    )
    hess = hess + np.diag(prior_precision)
    inv_hess = np.linalg.inv(hess)
    a_values = np.zeros(n_regions, dtype=float)
    b_values = np.zeros(n_regions, dtype=float)
    posterior_sd: list[float | None] = []
    for i, region in enumerate(region_list):
        selector = np.zeros(n_params, dtype=float)
        has_param = False
        if region in a_index:
            a_values[i] = float(values[a_index[region]])
            selector[a_index[region]] = 1.0
            has_param = True
        key = (region, int(query_season))
        if key in b_index:
            b_values[i] = float(values[b_index[key]])
            selector[b_index[key]] = 1.0
            has_param = True
        if not has_param:
            posterior_sd.append(None)
            continue
        variance = float(selector @ inv_hess @ selector)
        variance = max(variance, 0.0)
        posterior_sd.append(math.sqrt(variance))
    theta = a_values + b_values
    contribution = 4.0 * probs * (1.0 - probs)
    n_eff = np.zeros(n_regions, dtype=float)
    n_eff_season = np.zeros(n_regions, dtype=float)
    query_rows = seasons_arr == int(query_season)
    for i in range(n_rows):
        value = float(contribution[i])
        n_eff[r1_idx[i]] += value
        n_eff[r2_idx[i]] += value
        if query_rows[i]:
            n_eff_season[r1_idx[i]] += value
            n_eff_season[r2_idx[i]] += value
    return {
        "theta": theta,
        "a": a_values,
        "b_query": b_values,
        "posterior_sd": posterior_sd,
        "n_eff": n_eff,
        "n_eff_season": n_eff_season,
        "n_iter": n_iter,
    }


def _main_component(
    components: tuple[tuple[str, ...], ...], sub: pd.DataFrame
) -> tuple[str, ...] | None:
    """Select the main region-graph component under the D3 tie rules.

    The main component is the one with the most regions; a tie goes to
    the component with the most cross-region maps touching its regions
    (each map counted once); a remaining tie yields ``None``.

    Args:
        components: Connected components of the region graph (sorted
            tuples of sorted region names).
        sub: The cutoff's cross-region map rows (needs ``r1``/``r2``).

    Returns:
        The sorted main-component tuple, or ``None`` when there is no
        component or the top candidates tie on both regions and cross
        maps.

    Raises:
        KeyError: If ``sub`` is non-empty and lacks ``r1``/``r2``.
    """
    if not components:
        return None
    best_size = max(len(component) for component in components)
    candidates = [
        component
        for component in components
        if len(component) == best_size
    ]
    if len(candidates) == 1:
        return tuple(candidates[0])
    if sub is None or len(sub) == 0:
        map_counts = [0 for _ in candidates]
    else:
        r1 = sub["r1"]
        r2 = sub["r2"]
        map_counts = []
        for component in candidates:
            members = set(component)
            touching = (
                r1.isin(members) | r2.isin(members)
            )
            map_counts.append(int(touching.sum()))
    best_maps = max(map_counts)
    winners = [
        component
        for component, count in zip(candidates, map_counts)
        if count == best_maps
    ]
    if len(winners) == 1:
        return tuple(winners[0])
    return None


def _region_strength_from_cross(
    date: str,
    query: pd.Timestamp,
    cross: pd.DataFrame,
    cross_dates: np.ndarray | None,
    region_list: list[str],
    tau_all: float,
    tau_season: float,
) -> RegionStrength:
    """Build an as-of ``RegionStrength`` from the cross-region table.

    The shared core of the single-row and batched paths: filters the
    cross-region table to maps dated strictly before ``query``, fits
    the hierarchical offsets, applies the main-component connectivity
    gate, and assembles the diagnostics and connectivity block.

    Args:
        date: The original cutoff string stored on the result.
        query: The parsed cutoff timestamp (strict ``<`` filter).
        cross: The all-dates cross-region map table from
            :func:`_cross_region_maps`.
        cross_dates: Parsed dates aligned to ``cross`` (or ``None``
            when ``cross`` is empty).
        region_list: The sorted known league regions.
        tau_all: Validated all-time prior SD.
        tau_season: Validated season-deviation prior SD.

    Returns:
        A :class:`RegionStrength` for the cutoff.

    Raises:
        ValueError: If a cross-region row names an unknown region, the
            seasons are misaligned, or the Newton fit does not
            converge (propagated from
            :func:`_fit_hierarchical_offsets`).
        KeyError: If ``cross`` lacks ``r1``/``r2``/``y``/``d`` or the
            match id column.
    """
    season = int(query.year)
    if cross.empty or cross_dates is None:
        sub = cross.iloc[0:0].reset_index(drop=True)
        sub_seasons = np.zeros(0, dtype=int)
    else:
        mask = cross_dates < query.to_datetime64()
        sub = cross.loc[mask].reset_index(drop=True)
        sub_seasons = _season_of(cross_dates[mask])
    fit = _fit_hierarchical_offsets(
        sub,
        region_list,
        sub_seasons,
        season,
        tau_all,
        tau_season,
    )
    maps_by_region = {region: 0 for region in region_list}
    raw_pair_maps: dict[int, dict[str, int]] = {}
    raw_pair_matches: dict[int, dict[str, set]] = {}
    pairs: set[tuple[str, str]] = set()
    for i, row in enumerate(sub.itertuples(index=False)):
        r1 = row.r1
        r2 = row.r2
        maps_by_region[r1] = maps_by_region.get(r1, 0) + 1
        maps_by_region[r2] = maps_by_region.get(r2, 0) + 1
        a, b = (r1, r2) if r1 < r2 else (r2, r1)
        key = f"{a}|{b}"
        year = int(sub_seasons[i])
        season_maps = raw_pair_maps.setdefault(year, {})
        season_maps[key] = season_maps.get(key, 0) + 1
        season_matches = raw_pair_matches.setdefault(year, {})
        season_matches.setdefault(key, set()).add(row.match_id)
        pairs.add((a, b))
    pair_maps_by_season = {
        str(year): dict(sorted(counts.items()))
        for year, counts in sorted(raw_pair_maps.items())
    }
    pair_matches_by_season = {
        str(year): {key: len(ids) for key, ids in sorted(ids_map.items())}
        for year, ids_map in sorted(raw_pair_matches.items())
    }
    components = (
        _region_components(region_list, pairs) if region_list else ()
    )
    main_component = _main_component(components, sub)
    if not region_list:
        gated_regions: tuple[str, ...] = ()
    elif main_component is None:
        gated_regions = tuple(sorted(region_list))
    else:
        main_set = set(main_component)
        gated_regions = tuple(
            sorted(r for r in region_list if r not in main_set)
        )
    gated_set = set(gated_regions)
    offsets: dict[str, float] = {}
    all_time: dict[str, float] = {}
    season_deviation: dict[str, float] = {}
    posterior_sd: dict[str, float | None] = {}
    prior_combined: dict[str, float] = {}
    shrinkage: dict[str, float | None] = {}
    n_eff: dict[str, float] = {}
    n_eff_season: dict[str, float] = {}
    has_query_b = tau_season > 0.0 and int(season) in {
        int(value) for value in sub_seasons
    }
    combined_sd = (
        math.sqrt(tau_all * tau_all + tau_season * tau_season)
        if has_query_b
        else tau_all
    )
    for i, region in enumerate(region_list):
        offsets[region] = (
            0.0
            if region in gated_set
            else float(fit["theta"][i])
        )
        all_time[region] = float(fit["a"][i])
        season_deviation[region] = float(fit["b_query"][i])
        prior_combined[region] = float(combined_sd)
        if region in gated_set:
            posterior_sd[region] = None
            shrinkage[region] = None
        else:
            sd_value = fit["posterior_sd"][i]
            posterior_sd[region] = sd_value
            if sd_value is None or combined_sd <= 0.0:
                shrinkage[region] = None
            else:
                shrinkage[region] = float(
                    1.0 - (sd_value * sd_value)
                    / (combined_sd * combined_sd)
                )
        n_eff[region] = float(fit["n_eff"][i])
        n_eff_season[region] = float(fit["n_eff_season"][i])
    return RegionStrength(
        date=date,
        season=season,
        tau_all=float(tau_all),
        tau_season=float(tau_season),
        offsets=offsets,
        all_time=all_time,
        season_deviation=season_deviation,
        posterior_sd=posterior_sd,
        prior_sd_combined=prior_combined,
        shrinkage=shrinkage,
        n_eff=n_eff,
        n_eff_season=n_eff_season,
        n_cross_maps=len(sub),
        n_cross_matches=int(
            sub[asof.MATCH_ID_COL].nunique() if not sub.empty else 0
        ),
        maps_by_region=dict(sorted(maps_by_region.items())),
        pair_maps_by_season=pair_maps_by_season,
        pair_matches_by_season=pair_matches_by_season,
        components=components,
        main_component=main_component,
        gated_regions=gated_regions,
        is_connected=len(components) <= 1,
        n_iter=int(fit["n_iter"]),
    )


def region_strength_as_of(
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    *,
    tau_all: float = REGION_STRENGTH_TAU_ALL,
    tau_season: float = REGION_STRENGTH_TAU_SEASON,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
    initial_ratings: Mapping[str, float] | None = None,
) -> RegionStrength:
    """Return the as-of hierarchical region strength for one cutoff.

    Validates the inputs, builds the static team league regions and the
    all-dates cross-region map table, then delegates to
    :func:`_region_strength_from_cross` (no memo cache). With no
    ``region`` column or fewer than two league regions it returns an
    empty :class:`RegionStrength` (empty dicts, zero counts,
    ``components=()``, ``main_component=None``, ``is_connected=True``,
    ``n_iter=0``).

    Args:
        date: The as-of cutoff; cross-region maps dated equal to or
            after this are excluded (strict ``<``).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        tau_all: All-time region prior SD in Elo points (validated).
        tau_season: Region-season deviation prior SD in Elo points
            (validated).
        k: The K-factor for the as-of Elo differentials (validated).
        initial_rating: The starting rating (validated).
        initial_ratings: Optional per-team starting-rating mapping
            (validated by :func:`_validate_initial_ratings` before
            any early return, so a malformed mapping raises even on a
            single-region table) passed to the cross-region map
            table's Elo differentials.

    Returns:
        A :class:`RegionStrength` for the cutoff.

    Raises:
        ValueError: If ``tau_all``/``tau_season``/``k``/
            ``initial_rating`` is invalid; if the cutoff or a
            cross-region date is null/unparseable/timezone-aware; if a
            team spans multiple league regions; if completed matches
            contain duplicate ids; if a league map has a null/tied
            score; or if the Newton fit does not converge.
        KeyError: If a table lacks a required column (propagated).
        TypeError: If the query date is list-like (propagated).
    """
    tau_all_value = _validate_tau(tau_all, "tau_all")
    tau_season_value = _validate_tau(tau_season, "tau_season")
    k_value = _validate_k(k)
    initial = _validate_initial_rating(initial_rating)
    overrides = _validate_initial_ratings(initial_ratings)
    query = asof.parse_query_date(date)
    season = int(query.year)
    empty = RegionStrength(
        date=date,
        season=season,
        tau_all=tau_all_value,
        tau_season=tau_season_value,
        offsets={},
        all_time={},
        season_deviation={},
        posterior_sd={},
        prior_sd_combined={},
        shrinkage={},
        n_eff={},
        n_eff_season={},
        n_cross_maps=0,
        n_cross_matches=0,
        maps_by_region={},
        pair_maps_by_season={},
        pair_matches_by_season={},
        components=(),
        main_component=None,
        gated_regions=(),
        is_connected=True,
        n_iter=0,
    )
    if not _spans_multiple_league_regions(matches_df):
        return empty
    regions = team_league_regions(matches_df)
    region_list = sorted(set(regions.values()))
    if len(region_list) < 2:
        return empty
    cross = _cross_region_maps(
        matches_df,
        maps_df,
        regions,
        k_value,
        initial,
        initial_ratings=overrides or None,
    )
    cross_dates = (
        None
        if cross.empty
        else asof.parse_date_column(cross[asof.DATE_COL]).to_numpy()
    )
    return _region_strength_from_cross(
        date,
        query,
        cross,
        cross_dates,
        region_list,
        tau_all_value,
        tau_season_value,
    )


def batched_region_strength_diff(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    *,
    tau_all: float = REGION_STRENGTH_TAU_ALL,
    tau_season: float = REGION_STRENGTH_TAU_SEASON,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
    initial_ratings: Mapping[str, float] | None = None,
    season_policy: SeasonPolicy | None = None,
    churn_regression: ChurnRegression | None = None,
) -> np.ndarray:
    """Return per-row hierarchical region-strength differences.

    The batched sibling of the M48 ``region_strength_as_of`` estimator:
    fast-paths to zeros when there are no rows, both taus are zero, or
    the table is single-region (v1). Otherwise it builds the
    cross-region table once, computes the shared core once per distinct
    row date among the cross-region pairs (cached inside the call), and
    writes ``theta[r1] - theta[r2]`` per row, where a gated region's
    ``theta`` is exactly ``0.0``. Same-region and unknown rows are
    exactly ``0.0``.

    Args:
        rows_df: The row table; needs ``team1_id``, ``team2_id`` and
            ``date`` columns. Row order is preserved in the output.
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        tau_all: All-time region prior SD in Elo points (validated).
        tau_season: Region-season deviation prior SD in Elo points
            (validated).
        k: The K-factor for the as-of Elo differentials (validated).
        initial_rating: The starting rating (validated).
        initial_ratings: Optional per-team starting-rating mapping
            (validated by :func:`_validate_initial_ratings` before
            any early return, so a malformed mapping raises even on a
            single-region or empty-row table) passed to the
            cross-region map table's Elo differentials.
        season_policy: Optional :class:`SeasonPolicy` (M43.5c,
            keyword-only) passed to the cross-region map table's Elo
            differentials so the fit's ``d`` uses the same policy.
        churn_regression: Optional :class:`ChurnRegression` (M46b,
            keyword-only) passed to the cross-region map table's Elo
            differentials; mutually exclusive with ``season_policy``.

    Returns:
        A ``(n,)`` numpy array of ``float`` differences in Elo points.

    Raises:
        KeyError: If a table lacks a required column (propagated).
        ValueError: If ``tau_all``/``tau_season``/``k``/
            ``initial_rating`` is invalid; if ``season_policy`` is not
            a :class:`SeasonPolicy` or ``None``; if any cross-pair row
            date is null/unparseable/timezone-aware; or any fit error
            propagated from the shared core.
        TypeError: If a cross-pair row date is list-like (propagated).
        ValueError: If ``churn_regression`` is invalid or combined with
            ``season_policy``.
    """
    tau_all_value = _validate_tau(tau_all, "tau_all")
    tau_season_value = _validate_tau(tau_season, "tau_season")
    k_value = _validate_k(k)
    initial = _validate_initial_rating(initial_rating)
    overrides = _validate_initial_ratings(initial_ratings)
    policy = _validate_season_policy(season_policy)
    churn = _validate_churn_regression(churn_regression)
    _reject_policy_combination(policy, churn)
    asof.require_columns(
        rows_df,
        (asof.TEAM1_ID_COL, asof.TEAM2_ID_COL, asof.DATE_COL),
        "rows_df",
    )
    n_rows = len(rows_df)
    out = np.zeros(n_rows, dtype=float)
    if n_rows == 0:
        return out
    if tau_all_value == 0.0 and tau_season_value == 0.0:
        return out
    if not _spans_multiple_league_regions(matches_df):
        return out
    regions = team_league_regions(matches_df)
    region_list = sorted(set(regions.values()))
    if len(region_list) < 2:
        return out
    churn_cross_kwargs: dict[str, object] = {}
    if churn is not None:
        churn_cross_kwargs["churn_regression"] = churn
    cross = _cross_region_maps(
        matches_df,
        maps_df,
        regions,
        k_value,
        initial,
        initial_ratings=overrides or None,
        season_policy=policy,
        **churn_cross_kwargs,
    )
    cross_dates = (
        None
        if cross.empty
        else asof.parse_date_column(cross[asof.DATE_COL]).to_numpy()
    )
    fits: dict = {}
    team1_values = rows_df[asof.TEAM1_ID_COL].tolist()
    team2_values = rows_df[asof.TEAM2_ID_COL].tolist()
    date_values = rows_df[asof.DATE_COL].tolist()
    for i in range(n_rows):
        r1 = regions.get(team1_values[i])
        r2 = regions.get(team2_values[i])
        if r1 is None or r2 is None or r1 == r2:
            continue
        row_date = date_values[i]
        if row_date not in fits:
            query = asof.parse_query_date(row_date)
            fits[row_date] = _region_strength_from_cross(
                row_date,
                query,
                cross,
                cross_dates,
                region_list,
                tau_all_value,
                tau_season_value,
            )
        offsets = fits[row_date].offsets
        out[i] = offsets[r1] - offsets[r2]
    return out


def cross_region_pair_mask(
    rows_df: pd.DataFrame, matches_df: pd.DataFrame
) -> np.ndarray:
    """Return a boolean mask of cross-region team pairs per row.

    A row is true only when both teams have a known league region and
    those regions differ. Every entry is false when the matches table
    has no ``region`` column or fewer than two league regions.

    Args:
        rows_df: The row table; needs ``team1_id`` and ``team2_id``.
        matches_df: The materialised ``matches`` table.

    Returns:
        A ``(n,)`` boolean numpy array aligned to ``rows_df``.

    Raises:
        KeyError: If ``rows_df`` lacks ``team1_id``/``team2_id``, or
            ``matches_df`` lacks a required column.
        ValueError: If a team spans multiple league regions.
    """
    asof.require_columns(
        rows_df,
        (asof.TEAM1_ID_COL, asof.TEAM2_ID_COL),
        "rows_df",
    )
    n_rows = len(rows_df)
    mask = np.zeros(n_rows, dtype=bool)
    if n_rows == 0 or not _spans_multiple_league_regions(matches_df):
        return mask
    regions = team_league_regions(matches_df)
    team1_values = rows_df[asof.TEAM1_ID_COL].tolist()
    team2_values = rows_df[asof.TEAM2_ID_COL].tolist()
    for i in range(n_rows):
        r1 = regions.get(team1_values[i])
        r2 = regions.get(team2_values[i])
        if r1 is not None and r2 is not None and r1 != r2:
            mask[i] = True
    return mask


def batched_expected_win_probability(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    *,
    tau_all: float = REGION_STRENGTH_TAU_ALL,
    tau_season: float = REGION_STRENGTH_TAU_SEASON,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
) -> np.ndarray:
    """Return per-row expected side-A win probabilities (M48b hook).

    Computes ``sigma(s * (raw_elo_diff + region_strength_diff))`` per
    row, with each term as of the row's own date (strict ``<``), where
    ``s = ln(10)/400``. M48b calls this on its past-map rows to score
    results against expectation.

    Args:
        rows_df: The row table; needs ``team1_id``, ``team2_id`` and
            ``date``.
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        tau_all: All-time region prior SD in Elo points (validated).
        tau_season: Region-season deviation prior SD in Elo points
            (validated).
        k: The K-factor for the as-of Elo differentials (validated).
        initial_rating: The starting rating (validated).

    Returns:
        A ``(n,)`` numpy array of probabilities in ``(0, 1)``.

    Raises:
        KeyError: If a table lacks a required column (propagated).
        ValueError: If any hyperparameter is invalid, a date is
            unparseable, a league map has a null/tied score, or a fit
            fails (propagated from :func:`batched_elo_differential` /
            :func:`batched_region_strength_diff`).
        TypeError: If a row date is list-like (propagated).
    """
    elo_diff = batched_elo_differential(
        rows_df,
        matches_df,
        maps_df,
        k=k,
        initial_rating=initial_rating,
    )
    region_diff = batched_region_strength_diff(
        rows_df,
        matches_df,
        maps_df,
        tau_all=tau_all,
        tau_season=tau_season,
        k=k,
        initial_rating=initial_rating,
    )
    return _sigmoid_array(_ELO_SCALE * (elo_diff + region_diff))


def team_graph_summary(
    date: str, matches_df: pd.DataFrame, maps_df: pd.DataFrame
) -> dict:
    """Summarise the as-of team-match graph connectivity (M47.5).

    Nodes are teams in completed matches dated strictly before
    ``date`` that have at least one finished map; edges are those
    matches. Components come from :func:`_region_components` (generic
    over strings). Region labels come from :func:`team_league_regions`;
    teams with no league match count under ``"unknown"``.

    Args:
        date: The as-of cutoff (strict ``<``).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.

    Returns:
        A dict with ``n_teams``, ``n_edges_matches``, ``n_components``,
        ``largest_component_size``, ``largest_component_regions``
        (region -> team count) and ``n_isolated_components``.

    Raises:
        KeyError: If a table lacks a required column (propagated).
        ValueError: If ``date`` or a match date is null/unparseable/
            timezone-aware, or a team spans multiple league regions.
        TypeError: If ``date`` is list-like (propagated).
    """
    asof.require_columns(matches_df, _MATCHES_REQUIRED, "matches_df")
    asof.require_columns(maps_df, _MAPS_REQUIRED, "maps_df")
    query = asof.parse_query_date(date)
    completed = matches_df[
        matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    ]
    if completed.empty:
        selected = completed
    else:
        parsed = asof.parse_date_column(completed[asof.DATE_COL])
        before = completed.loc[(parsed < query).to_numpy()]
        finished_ids = set(
            maps_df.loc[
                maps_df[asof.WINNER_COL].notna(), asof.MATCH_ID_COL
            ].tolist()
        )
        selected = before[
            before[asof.MATCH_ID_COL].isin(finished_ids)
        ]
    team1_ids = selected[asof.TEAM1_ID_COL].dropna().tolist()
    team2_ids = selected[asof.TEAM2_ID_COL].dropna().tolist()
    teams = sorted(set(team1_ids) | set(team2_ids))
    pairs: set[tuple[str, str]] = set()
    for row in selected.itertuples(index=False):
        team1 = getattr(row, asof.TEAM1_ID_COL)
        team2 = getattr(row, asof.TEAM2_ID_COL)
        if pd.isna(team1) or pd.isna(team2) or team1 == team2:
            continue
        a, b = (team1, team2) if team1 < team2 else (team2, team1)
        pairs.add((a, b))
    components = (
        _region_components(teams, pairs) if teams else ()
    )
    largest: tuple[str, ...] | None = None
    for component in components:
        if largest is None or len(component) > len(largest):
            largest = component
    region_map = team_league_regions(matches_df)
    largest_regions: dict[str, int] = {}
    if largest is not None:
        for team in largest:
            region = region_map.get(team, "unknown")
            largest_regions[region] = largest_regions.get(region, 0) + 1
    return {
        "n_teams": len(teams),
        "n_edges_matches": len(selected),
        "n_components": len(components),
        "largest_component_size": (
            len(largest) if largest is not None else 0
        ),
        "largest_component_regions": dict(
            sorted(largest_regions.items())
        ),
        "n_isolated_components": int(
            sum(1 for component in components if len(component) == 1)
        ),
    }
