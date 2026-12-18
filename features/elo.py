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
"""

from __future__ import annotations

import math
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

    Args:
        maps: A maps frame (output of :func:`_league_maps_as_of` or
            :func:`_league_maps_subset` with the full league) carrying
            ``match_id``, ``map_index``, ``team1_score``,
            ``team2_score``, ``team1_id``, ``team2_id`` and ``date``.
        k_value: The K-factor (already validated positive finite real).
        initial: The starting rating (already validated finite real).
        record_ledger: Whether to collect per-team ledger rows.

    Returns:
        A ``(ratings, ledger)`` tuple: ``ratings`` maps each team_id
        that appears to its rating after the full fold; ``ledger`` is
        the list of ``(team_id, date, match_id, map_index,
        rating_after)`` tuples in fold order when ``record_ledger`` is
        true, else ``None``.

    Raises:
        ValueError: If a map in the frame has a null/NaN score or tied
            scores (see the replay functions' docstrings for the exact
            guard ordering).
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

    ratings: dict[str, float] = {}
    ledger: list[tuple] = [] if record_ledger else None
    for position in order:
        team1_id = maps[asof.TEAM1_ID_COL].iloc[position]
        team2_id = maps[asof.TEAM2_ID_COL].iloc[position]
        rating_a = ratings.get(team1_id, initial)
        rating_b = ratings.get(team2_id, initial)

        team1_score = maps[TEAM1_SCORE_COL].iloc[position]
        team2_score = maps[TEAM2_SCORE_COL].iloc[position]
        if pd.isna(team1_score) or pd.isna(team2_score):
            raise ValueError(
                f"map for match {maps[asof.MATCH_ID_COL].iloc[position]!r} has "
                f"a null/NaN score ({team1_score!r} vs {team2_score!r}); a "
                "finished map must have both scores present"
            )
        if team1_score == team2_score:
            raise ValueError(
                f"map for match {maps[asof.MATCH_ID_COL].iloc[position]!r} has "
                f"tied scores ({team1_score} == {team2_score}); a finished "
                "map must have a winner"
            )

        team1_won = team1_score > team2_score
        new_a, new_b = _update_pair(rating_a, rating_b, team1_won, k_value)
        ratings[team1_id] = new_a
        ratings[team2_id] = new_b
        if record_ledger:
            row_date = maps[asof.DATE_COL].iloc[position]
            row_match_id = maps[asof.MATCH_ID_COL].iloc[position]
            row_map_index = maps[MAP_INDEX_COL].iloc[position]
            ledger.append((team1_id, row_date, row_match_id, row_map_index, new_a))
            ledger.append((team2_id, row_date, row_match_id, row_map_index, new_b))

    return ratings, ledger


def _replay_ratings_as_of(
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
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

    Args:
        date: The as-of cutoff; maps dated equal to or after this are
            never replayed (strict ``<``, enforced by
            :func:`_league_maps_as_of`).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The K-factor; must be a positive finite real (see
            :func:`_validate_k`).
        initial_rating: The starting rating; must be a finite real (see
            :func:`_validate_initial_rating`).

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
            :func:`_validate_initial_rating`); or if the query date or a
            row date is null/unparseable/timezone-aware (propagated from
            :func:`_league_maps_as_of`).
        TypeError: If the query date is list-like (propagated from
            :func:`_league_maps_as_of`).
    """
    k_value = _validate_k(k)
    initial = _validate_initial_rating(initial_rating)

    maps = _league_maps_as_of(date, matches_df, maps_df)
    ratings, _ledger = _fold_map_sequence(
        maps, k_value, initial, record_ledger=False
    )
    return ratings


def _replay_full_ledger(
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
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

    Args:
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The K-factor (see :func:`_validate_k`).
        initial_rating: The starting rating (see
            :func:`_validate_initial_rating`).

    Returns:
        A ``pandas.DataFrame`` with columns ``team_id``, ``date``,
        ``match_id``, ``map_index`` and ``rating`` (the rating *after*
        that team's map, in full replay order — pre-sorted so
        same-date as-of ties resolve to the chronologically-last map).

    Raises:
        KeyError: If either table lacks a required column (propagated
            from :func:`_league_maps_subset` /
            ``utils.asof.require_columns``).
        ValueError: If ``k`` or ``initial_rating`` is invalid (see
            :func:`_validate_k` / :func:`_validate_initial_rating`), or
            if any league map has a null/NaN score or tied scores (see
            :func:`_fold_map_sequence`).
    """
    k_value = _validate_k(k)
    initial = _validate_initial_rating(initial_rating)

    asof.require_columns(matches_df, _MATCHES_REQUIRED, "matches_df")
    is_completed = matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    completed = matches_df[is_completed]
    maps = _league_maps_subset(completed, maps_df)

    _ratings, ledger = _fold_map_sequence(
        maps, k_value, initial, record_ledger=True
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


def batched_elo_differential(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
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

    Args:
        rows_df: The row table; needs ``team1_id``, ``team2_id`` and
            ``date`` columns (each row's as-of cutoff). Row order is
            preserved in the output.
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        k: The K-factor (see :func:`_validate_k`).
        initial_rating: The starting rating (see
            :func:`_validate_initial_rating`).

    Returns:
        A ``(n,)`` numpy array of ``float``: ``rating_a - rating_b``
        per row, where an unseen side is ``initial_rating``.

    Raises:
        KeyError: If a table lacks a required column (propagated from
            the ledger builder / as-of helpers).
        ValueError: If ``k``/``initial_rating`` is invalid, or if any
            league map has a null/NaN score or tied scores (propagated
            from :func:`_replay_full_ledger`); or if any row date is
            null/unparseable (propagated from
            :func:`utils.asof.parse_date_column` inside
            ``merge_asof_lookup``).
    """
    k_value = _validate_k(k)
    initial = _validate_initial_rating(initial_rating)

    ledger = _replay_full_ledger(matches_df, maps_df, k_value, initial)
    queries_a = rows_df[[asof.TEAM1_ID_COL, asof.DATE_COL]].reset_index(drop=True)
    queries_b = rows_df[[asof.TEAM2_ID_COL, asof.DATE_COL]].reset_index(drop=True)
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
    rating_a = np.where(
        np.isnan(looked_a["rating"].to_numpy(dtype=float)),
        initial,
        looked_a["rating"].to_numpy(dtype=float),
    )
    rating_b = np.where(
        np.isnan(looked_b["rating"].to_numpy(dtype=float)),
        initial,
        looked_b["rating"].to_numpy(dtype=float),
    )
    return (rating_a - rating_b).astype(dtype=float, copy=False)



def elo_rating(
    team_id: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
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

    Returns:
        The team's rating as a ``float`` after replaying every as-of
        map; ``initial_rating`` (coerced to ``float``) if the team has
        no as-of maps.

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
    ratings = _replay_ratings_as_of(date, matches_df, maps_df, k, initial)
    return ratings.get(team_id, initial)


def elo_differential(
    team_a_id: str,
    team_b_id: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k: float = DEFAULT_K,
    initial_rating: float = INITIAL_RATING,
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

    Returns:
        An :class:`EloDifferential` holding both ratings, the signed
        ``differential = rating_a - rating_b`` and
        ``abs_differential = abs(differential)``. Two unseen teams yield
        ``differential == 0.0`` and ``abs_differential == 0.0``.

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
    ratings = _replay_ratings_as_of(date, matches_df, maps_df, k, initial)

    rating_a = ratings.get(team_a_id, initial)
    rating_b = ratings.get(team_b_id, initial)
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

    Returns:
        A ``pandas.DataFrame`` with columns ``match_id``, ``map_index``,
        ``date``, ``r1``, ``r2``, ``y`` (1 if team1 won) and ``d``
        (as-of Elo differential), one row per cross-region map; an
        empty frame with those columns when there are none.

    Raises:
        KeyError: If either table lacks a required column (propagated
            from ``utils.asof.require_columns``).
        ValueError: If completed matches contain duplicate
            ``match_id`` values, or any league map has a null/tied
            score (propagated from :func:`batched_elo_differential`).
    """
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
    sub["d"] = batched_elo_differential(
        sub, matches_df, maps_df, k=k, initial_rating=initial_rating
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
        n_cross_maps=int(len(sub)),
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
