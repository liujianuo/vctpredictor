"""Recency-weighted team player-form features (roadmap M16).

A pure in-memory library producing, for one team as of a cutoff date, a
recency-weighted rolling mean of two per-player statistics — ``acs``
(Average Combat Score) and ``rating`` — aggregated up to team level from
``player_map_stats``. The roadmap calls this "recency-weighted rolling
mean ACS/rating over the last N maps, aggregated to team level"; this
module is the M16 implementation of exactly that.

Like the rest of ``features/``, this module has no CLI, no ``argparse``
entry point, and (except for :func:`load_player_form_tables`) no file
I/O of its own — it operates on the already-materialised
``matches_df`` / ``maps_df`` / ``player_map_stats_df`` DataFrames a
caller passes in.

**Leakage contract (the hard requirement).** Feature history originates
from :func:`utils.asof.maps_as_of` — never ``pd.read_parquet`` on
``matches.parquet`` / ``maps.parquet`` / ``player_map_stats.parquet``
directly. The strict ``<`` boundary is enforced by ``utils.asof``'s date
parsing (reused here, not reimplemented), so a map dated equal to or
after the query date never enters any estimate. ``player_map_stats``
carries no date of its own; its rows enter a query *only* through the
``(match_id, map_index)`` keys of the as-of-filtered maps, so it
inherits the same strict-``<`` boundary automatically.

**Linkage design (per-match name resolution, no global crosswalk).**
``player_map_stats`` has a ``team_name`` (display string) but no
``team_id``, while every as-of feature is keyed by ``team_id``. Rather
than a global/precomputed ``name <-> id`` table (which would collide if
one display string is ever reused by two ids in different eras), the
name is resolved **per as-of map row**, using the same match row that
already carries the queried team's orientation:

1. ``utils.asof.maps_as_of(team_id, date, matches_df, maps_df)`` returns
   one row per finished, strictly-prior map the team played, each
   carrying ``match_id``, ``map_index``, ``team_is_team1`` and ``date``.
2. The queried team's display name *for that specific match* is
   ``team1_name`` when ``team_is_team1`` is truthy, else ``team2_name``
   — read off ``matches_df`` (which therefore must carry ``team1_name``
   and ``team2_name``, extra required columns beyond what ``utils.asof``
   itself needs).
3. ``player_map_stats_df`` is then filtered to
   ``(match_id, map_index, team_name == resolved_name)`` to obtain that
   team's roster rows for that map.

**Three-way failure split (deliberate, load-bearing — do not collapse).**
There are exactly three distinct "something is missing" cases, handled
three different ways on purpose:

- **Name/id mismatch -> fail loud (``ValueError``).** If any
  ``player_map_stats`` row for a processed ``(match_id, map_index)``
  carries a ``team_name`` matching *neither* ``team1_name`` nor
  ``team2_name`` of that match (data corruption, or a mid-event
  rebrand not reflected in ``matches.parquet``), the query raises
  ``ValueError`` rather than silently dropping the row or guessing.
  This mirrors the repo's established fail-loud convention in
  ``features/map_win_rate.py`` / ``features/elo.py`` /
  ``features/closeness.py``.
- **A map with zero matching player rows -> skip-and-count.** A finished
  as-of map whose ``(match_id, map_index)`` has no ``player_map_stats``
  rows at all (the real 242/244 gap), or whose group has rows only for
  the opponent, is skipped and counted in
  ``PlayerFormResult.skipped_maps`` — a missing player-stat row for an
  otherwise-valid map is "no player-form signal for that map", the same
  class as a brand-new team having no signal at all, *not* corruption
  of the map's own meaning.
- **Per-row null ``acs``/``rating`` -> skip-and-count.** A roster row
  whose ``acs`` (or ``rating``) is null is excluded from that map's
  *unweighted* mean for that stat (counted in the stat's
  ``null_rows_skipped``), and the other stat still computes normally
  from the same rows. If **every** roster row for a team on a map is
  null for one stat, that map contributes no value for *that stat only*
  (the two stats are computed independently; no division by zero, no
  knock-on effect on the other stat). A null *score* is a different
  failure class — it corrupts a map's win/loss meaning — and is already
  guarded loudly in ``features/elo.py`` / ``features/map_win_rate.py``; this
  module does not re-litigate that.

**Aggregation design (two stages, in this exact order).**

1. **Per-map, per-team unweighted roster mean.** For each qualifying
   as-of map, the team's ``acs`` (and, independently, ``rating``) mean
   is the plain mean over however many roster rows actually joined
   (typically 5; never a hardcoded "5" divisor), after null rows are
   dropped. Recency weighting is *never* applied within a map — every
   roster row on the same map counts equally.
2. **Recency weighting across maps, windowed to the last N.** The
   team's most recent ``N`` qualifying maps (ordered by
   ``(date, match_id, map_index)`` — the same tie-break tuple
   ``features/elo.py`` established for its league-wide replay) receive
   weights ``w_i = decay_rate ** rank`` where rank 0 is the most recent
   map (weight 1.0), rank 1 the next, etc.; the reported value is
   ``sum(w_i * map_mean_i) / sum(w_i)``.

**Empty / partial history.** With zero qualifying maps the result is
``mean = None`` and ``maps_used = 0`` — an honest sentinel, *not* a
fabricated numeric default (a form feature has no principled
"uninformative" number the way a win-rate prior has the coin-flip 0.5;
see ``features.map_win_rate.OverallWinRate`` for the contrast). With
``1..N-1`` qualifying maps, all of them are used with no padding and no
reweighting — the same "partial window uses what exists" principle as
``features.elo``'s full replay.

**Chosen constants (documented defaults, not CV-tuned; roadmap M16 asks
for no CV routine, matching M14's documented-default precedent):**

- ``DEFAULT_FORM_WINDOW = 10`` — roughly three Bo3 matches of maps; long
  enough to smooth single-map noise, short enough to track recent
  roster/form swings.
- ``DEFAULT_DECAY_RATE = 0.9`` — with N=10 the oldest map in the window
  carries weight ``0.9**9 ≈ 0.387`` relative to the most recent, so
  recent maps dominate while the tail is not discarded; near 1.0 the
  window would be almost uniform and near 0.5 it would collapse to ~2
  effective maps. Both may be overridden per call.

**Data-shape findings (re-derived against real ``data/v1``, not
assumed):**

- ``matches.parquet`` (98 x 12) carries both the display name and the
  stable id per side (``team1_name``/``team1_id``,
  ``team2_name``/``team2_id``), which is what makes the per-match name
  resolution above possible without a crosswalk.
- ``player_map_stats.parquet`` (2420 x 15) has columns ``match_id,
  map_index, player_name, team_name, rating, acs, ...``; every
  ``(match_id, map_index)`` group has exactly 2 distinct ``team_name``
  values and 10 rows (5 per side), across 242 groups.
- ``player_map_stats``'s key set is a strict subset of ``maps.parquet``'s:
  242 of 244 maps have player rows; the 2 missing maps are
  ``(match_id=712803, map_index=0)`` and ``(match_id=712803,
  map_index=1)`` — the real, live gap the skip-and-count rule handles.
- 0 ``team_name`` mismatches (every row's ``team_name`` equals its
  match's ``team1_name`` or ``team2_name``); 16 distinct teams, all
  name<->id mappings currently 1:1 (a favourable current-data fact, not
  a guaranteed invariant — which is why no global crosswalk is built).
- 0 rows with ``team1_name == team2_name`` (and 0 with
  ``team1_id == team2_id``): the same-team-name guard added in task 019
  (Deliverable B) is defensive fail-loudly coverage, not a live-data fix
  — verified against real ``data/v1/matches.parquet`` (98 rows, 0
  collisions), matching task 017's "defensive, no behavior change on
  real data" precedent language.
- 0 null ``acs`` and 0 null ``rating`` values across all 2420 rows; the
  per-row null skip is defensive-only (matching task 017's precedent).

**Scope note.** ``utils.asof`` explicitly leaves ``player_map_stats`` out
of its own wiring "pending an id-resolution step"; this module *is* that
step, so it performs the name resolution itself on top of
``maps_as_of``'s output rather than asking ``utils.asof`` to change.

**M46.5 player continuity (task 155).** Additive opt-in estimator
(:class:`PlayerContinuityPolicy`) replacing columns 4/5
(``acs_form_diff`` / ``rating_form_diff``) with each side's current
lineup mean of each player's own recency-weighted history over the
player's last :data:`DEFAULT_FORM_WINDOW` maps on any team (decay
:data:`DEFAULT_DECAY_RATE`, both M16's untuned constants). Player
history (``_player_form_entries``) is built from finished maps of
completed matches in the global chronological order of
``_qualifying_form_entries``; every roster row with a non-null
``player_id`` contributes its non-null ``acs`` / ``rating``
independently, on any team, region or event, and a duplicate
``player_id`` in one ``(match_id, map_index)`` group raises
``ValueError``. The side lineup is the match's own lowest-``map_index``
lineup (``roster_source="own_match"``) or the identity key's latest
strictly-earlier completed match's lineup
(``roster_source="previous_match"``); identity overrides are not
applied. Players with no prior map are dropped from the side mean; a
side with no value is ``None`` and either side ``None`` gives a row
value of ``0.0``. ``scope="young"`` uses the M16 team-level value
whenever that side's team-level window holds at least
:data:`DEFAULT_FORM_WINDOW` maps and the player-continuity value
otherwise; ``scope="all"`` always uses the player-continuity value.
Player histories ignore identity keys: a player's maps under an old
identity, another org, another region or an international event all
count. The identity key is used only to pick the side and its
``team_name`` for the lineup, to count the team-level window for
``"young"``, and to find the previous match for
``"previous_match"``; a rebuilt roster that became a new identity
therefore gets an informed form value from its first match instead of
``0.0``. This replaces the continued identity's own history (M46, BASE
in both M46 families) rather than combining with it; it is
complementary to M55 cold-start Elo priors (which seed Elo, not form;
their CV interaction is unmeasured under flat priors). Every date
comparison uses the module's pandas-native int64 convention, and a
player's maps enter only with a strict ``date < t``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from features._shared import (
    TEAM1_NAME_COL,
    TEAM2_NAME_COL,
    TEAM_NAME_COL,
    _build_match_name_lookup,
    _chronological_maps,
    _validated_roster,
)
from utils import asof
from utils.table_io import DEFAULT_OUTPUT_DIR

# Default recency window (number of most-recent qualifying maps used)
# and exponential decay rate. Rationale in the module docstring.
DEFAULT_FORM_WINDOW = 10
DEFAULT_DECAY_RATE = 0.9

# Column names this module reads. ``match_id``, ``date`` and
# ``team_is_team1`` come from utils.asof's constants / maps_as_of
# output; ``map_index`` is an original maps-table column carried through
# maps_as_of (shared constant in utils.asof); the name columns and the
# name-resolution/roster helpers live in features._shared (shared with
# features.h2h_context), so they are imported above, not defined here.
ACS_COL = "acs"
RATING_COL = "rating"
PLAYER_NAME_COL = "player_name"

# Extra columns this module needs on each table, beyond what
# ``utils.asof.maps_as_of`` already requires. ``player_map_stats``'s
# required set is exactly what the aggregation actually reads
# (``player_name`` is deliberately not required: the per-map mean counts
# roster rows, not identities).
_MATCHES_REQUIRED = (TEAM1_NAME_COL, TEAM2_NAME_COL)
_MAPS_REQUIRED = (asof.MAP_INDEX_COL,)
_PMS_REQUIRED = (
    asof.MATCH_ID_COL,
    asof.MAP_INDEX_COL,
    TEAM_NAME_COL,
    ACS_COL,
    RATING_COL,
)


@dataclass(frozen=True)
class FormStat:
    """One stat's recency-weighted team form and the provenance to recompute it.

    ``per_map_means`` and ``weights`` are the exact windowed inputs the
    weighted mean was computed from, listed **most-recent-first** (so
    ``weights[i] == decay_rate ** i``), enabling a caller or test to
    independently recompute ``mean == sum(w_i * m_i) / sum(w_i)``
    without duplicating this module's internals.

    Attributes:
        mean: The recency-weighted mean over the window; ``None`` when
            ``maps_used == 0`` (no qualifying maps — an honest sentinel,
            not a fabricated default).
        maps_used: Number of qualifying maps actually included in the
            window (``<= n``).
        per_map_means: The windowed per-map roster means, most-recent
            first; length ``maps_used``.
        weights: The decay weights matching ``per_map_means``
            (``weights[i] == decay_rate ** i``); length ``maps_used``.
        null_rows_skipped: Roster rows excluded from the per-map means
            because this stat's value was null (a skip-and-count total
            over the whole history, not just the window).
    """

    mean: float | None
    maps_used: int
    per_map_means: tuple[float, ...]
    weights: tuple[float, ...]
    null_rows_skipped: int


@dataclass(frozen=True)
class PlayerFormResult:
    """The bundled ``acs`` and ``rating`` team-form result for one as-of query.

    Both stats are computed from the same as-of history but *independently*
    (one stat being fully null on a map never knocks out the other), so
    they are bundled here side by side rather than requiring two calls.
    ``as_of_maps`` and ``skipped_maps`` describe the shared history
    feeding both.

    Attributes:
        team_id: The queried team id (echoed unchanged).
        date: The as-of cutoff, exactly as passed in (original string).
        acs: The :class:`FormStat` for ``acs``.
        rating: The :class:`FormStat` for ``rating``.
        as_of_maps: Total finished, strictly-prior maps returned by
            :func:`utils.asof.maps_as_of` (the history considered).
        skipped_maps: Of those, the maps skipped-and-counted because they
            had zero matching player rows (no ``player_map_stats`` group
            at all, or a group with no rows for the queried team).
    """

    team_id: str
    date: str
    acs: FormStat
    rating: FormStat
    as_of_maps: int
    skipped_maps: int


def _validate_n(n) -> int:
    """Validate the window size ``n`` and return it as an ``int``.

    ``n`` is the number of most-recent qualifying maps kept in the
    recency window. It must be a positive integer: a ``bool`` is
    rejected explicitly (even though it is ``int``-coercible), and a
    non-integral value (a float with a fraction, a numeric string, etc.)
    is rejected rather than truncated. ``n <= 0`` would produce an empty
    window for every query, which is never a caller's intent.

    Args:
        n: The window size. An ``int`` (or numpy integer) is accepted;
            bools, non-integral floats, strings and other types are
            rejected.

    Returns:
        ``n`` as a plain ``int``.

    Raises:
        ValueError: If ``n`` is a ``bool``, not integer-valued, or
            ``<= 0``.
    """
    if type(n) is bool:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    try:
        value = int(n)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"n must be a positive integer, got {n!r}") from exc
    if value != n or value <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    return value


def _validate_decay_rate(decay_rate) -> float:
    """Validate the recency decay rate and return it as a float.

    The decay rate is the per-rank multiplier in the exponential weight
    ``w_i = decay_rate ** rank``. It must be a finite real in ``[0, 1]``:
    a rate ``> 1`` would weight *older* maps more heavily, a negative
    rate would alternate sign, and NaN/inf would poison every weight.
    ``0.0`` (only the most-recent map counts) and ``1.0`` (a uniform
    window, no decay) are both legal limit cases.

    Args:
        decay_rate: The decay rate. Any real number (``int``/``float``/
            numpy scalar) is coerced to ``float``.

    Returns:
        ``decay_rate`` as a ``float``.

    Raises:
        ValueError: If it cannot be coerced to a ``float``, or if the
            result is NaN, infinite, ``< 0`` or ``> 1``.
    """
    try:
        value = float(decay_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"decay_rate must be a real number in [0, 1], got {decay_rate!r}"
        ) from exc
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(
            f"decay_rate must be a finite real number in [0, 1], got {decay_rate!r}"
        )
    return value


def _recency_weighted(
    means: list[float],
    n: int,
    decay_rate: float,
) -> tuple[float | None, tuple[float, ...], tuple[float, ...]]:
    """Window ``means`` to the last ``n`` and apply exponential recency weights.

    The second aggregation stage: keep the most recent ``n`` per-map means
    (the input is already in chronological ascending order), then weight
    them most-recent-first as ``w_i = decay_rate ** i`` (rank 0 = most
    recent gets weight 1.0). The returned weighted mean is
    ``sum(w_i * m_i) / sum(w_i)``. An empty window returns
    ``(None, (), ())`` — the empty-history sentinel (no numeric default).

    Args:
        means: The team's qualifying per-map means in chronological
            ascending order (oldest first). May be empty.
        n: The window size (already validated positive integer).
        decay_rate: The decay rate (already validated ``[0, 1]``).

    Returns:
        A ``(weighted_mean, per_map_means, weights)`` tuple:
        ``weighted_mean`` is ``None`` when the window is empty;
        ``per_map_means`` and ``weights`` are parallel tuples listed
        most-recent-first (so ``weights[i] == decay_rate ** i``), of
        length ``min(n, len(means))``.

    Raises:
        Nothing (``n``/``decay_rate`` are expected pre-validated, and the
            formula is total for any finite means and ``decay_rate`` in
            ``[0, 1]`` — ``decay_rate == 0.0`` leaves only the most
            recent weight 1.0 with total 1.0).
    """
    window = means[-n:]
    if not window:
        return None, (), ()
    most_recent_first = tuple(reversed(window))
    weights = tuple(decay_rate ** i for i in range(len(most_recent_first)))
    total = sum(weights)
    weighted_mean = sum(w * m for w, m in zip(weights, most_recent_first)) / total
    return weighted_mean, most_recent_first, weights


def team_player_form(
    team_id: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    n: int = DEFAULT_FORM_WINDOW,
    decay_rate: float = DEFAULT_DECAY_RATE,
) -> PlayerFormResult:
    """Compute a team's recency-weighted ACS/rating form as of a cutoff.

    The single public entry point. It (1) fetches the team's finished,
    strictly-prior maps via :func:`utils.asof.maps_as_of` (the leakage
    boundary), (2) resolves, per map, the queried team's display name
    from that map's own match row and joins its ``player_map_stats``
    roster on ``(match_id, map_index, team_name)``, (3) computes the
    per-map unweighted roster mean of ``acs`` and ``rating``
    independently (null rows skipped per stat), and (4) windows to the
    last ``n`` qualifying maps and applies exponential recency decay to
    produce the final weighted means. See the module docstring for the
    exact three-way failure split (name mismatch raises; missing player
    rows and per-row null stats are skipped and counted).

    Args:
        team_id: The queried team's stable id (a string matching the
            dtype of ``team1_id``/``team2_id``).
        date: The as-of cutoff; maps dated ``>=`` this are excluded
            (strict ``<``).
        matches_df: The materialised ``matches`` table. Needs
            ``team1_name``/``team2_name`` in addition to the columns
            :func:`utils.asof.maps_as_of` already requires.
        maps_df: The materialised ``maps`` table. Needs ``map_index`` in
            addition to the columns :func:`utils.asof.maps_as_of`
            already requires.
        player_map_stats_df: The materialised ``player_map_stats`` table
            (needs ``match_id``, ``map_index``, ``team_name``, ``acs``,
            ``rating``). Its rows enter the query only via the as-of
            maps' keys, so it inherits the strict-``<`` boundary.
        n: The recency window size (see :func:`_validate_n`).
        decay_rate: The recency decay rate (see
            :func:`_validate_decay_rate`).

    Returns:
        A :class:`PlayerFormResult` bundling the ``acs`` and ``rating``
        :class:`FormStat` results (each with its weighted ``mean``,
        ``maps_used``, ``per_map_means``/``weights`` and
        ``null_rows_skipped``) plus the shared ``as_of_maps`` /
        ``skipped_maps`` counts. Zero qualifying maps yields
        ``mean is None`` and ``maps_used == 0`` for the affected stat.

    Raises:
        KeyError: If any table lacks a required column (propagated from
            :func:`utils.asof.maps_as_of` /
            :func:`utils.asof.require_columns`; includes
            ``team1_name``/``team2_name``, ``map_index``, and the
            ``player_map_stats`` columns).
        ValueError: If ``n`` or ``decay_rate`` is invalid (see the
            validate helpers); if a match's two side names are identical
            (``team1_name == team2_name``, propagated from
            :func:`_build_match_name_lookup` — the fail-loud guard that
            prevents opponent rows from being silently merged into the
            queried team's roster); if a ``player_map_stats`` ``team_name``
            matches neither side of its match (name mismatch); or if the
            query date or a row date is null/unparseable/timezone-aware
            (propagated from :func:`utils.asof.maps_as_of`).
        TypeError: If the query date is list-like (propagated from
            :func:`utils.asof.maps_as_of`).
    """
    n_value = _validate_n(n)
    decay = _validate_decay_rate(decay_rate)

    asof.require_columns(matches_df, _MATCHES_REQUIRED, "matches_df")
    asof.require_columns(maps_df, _MAPS_REQUIRED, "maps_df")
    asof.require_columns(player_map_stats_df, _PMS_REQUIRED, "player_map_stats_df")

    maps = asof.maps_as_of(team_id, date, matches_df, maps_df)
    match_names = _build_match_name_lookup(matches_df)
    maps_sorted = _chronological_maps(maps)

    pms_groups = {
        (key[0], int(key[1])): group
        for key, group in player_map_stats_df.groupby(
            [asof.MATCH_ID_COL, asof.MAP_INDEX_COL], sort=False
        )
    }

    acs_means: list[float] = []
    rating_means: list[float] = []
    null_acs_skipped = 0
    null_rating_skipped = 0
    skipped_maps = 0

    for row in maps_sorted.itertuples(index=False):
        match_id = getattr(row, asof.MATCH_ID_COL)
        map_index = int(getattr(row, asof.MAP_INDEX_COL))
        team_is_team1 = bool(getattr(row, asof.TEAM_ORIENTATION_COL))

        team1_name, team2_name = match_names[match_id]
        resolved_name = team1_name if team_is_team1 else team2_name

        group = pms_groups.get((match_id, map_index))
        if group is None:
            skipped_maps += 1
            continue

        roster = _validated_roster(
            group, resolved_name, {team1_name, team2_name}, match_id, map_index
        )
        if roster.empty:
            skipped_maps += 1
            continue

        acs_nonnull = roster[ACS_COL].dropna()
        rating_nonnull = roster[RATING_COL].dropna()
        null_acs_skipped += len(roster) - len(acs_nonnull)
        null_rating_skipped += len(roster) - len(rating_nonnull)
        if len(acs_nonnull):
            acs_means.append(float(acs_nonnull.mean()))
        if len(rating_nonnull):
            rating_means.append(float(rating_nonnull.mean()))

    acs_mean, acs_per_map, acs_weights = _recency_weighted(
        acs_means, n_value, decay
    )
    rating_mean, rating_per_map, rating_weights = _recency_weighted(
        rating_means, n_value, decay
    )

    return PlayerFormResult(
        team_id=team_id,
        date=date,
        acs=FormStat(
            mean=acs_mean,
            maps_used=len(acs_per_map),
            per_map_means=acs_per_map,
            weights=acs_weights,
            null_rows_skipped=null_acs_skipped,
        ),
        rating=FormStat(
            mean=rating_mean,
            maps_used=len(rating_per_map),
            per_map_means=rating_per_map,
            weights=rating_weights,
            null_rows_skipped=null_rating_skipped,
        ),
        as_of_maps=len(maps),
        skipped_maps=skipped_maps,
    )


def load_player_form_tables(
    version: str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the materialised matches, maps and player_map_stats tables.

    A thin disk-I/O convenience wrapper mirroring
    :func:`utils.asof.load_asof_tables` but also loading
    ``player_map_stats.parquet``. It reads
    ``<output_dir>/<version>/{matches,maps,player_map_stats}.parquet``
    via ``pandas.read_parquet`` and hands all three to
    :func:`team_player_form` — it re-implements no filtering or feature
    logic.

    Args:
        version: The dataset version subdirectory name (e.g. ``"v1"``).
        output_dir: The parent directory the version subdirectory lives
            under (default :data:`utils.table_io.DEFAULT_OUTPUT_DIR`,
            i.e. ``Path("data")``).

    Returns:
        A ``(matches_df, maps_df, player_map_stats_df)`` tuple of the
        three loaded DataFrames, in that order. ``matches_df`` is keyed
        by the raw vlr.gg page id; production feature paths use
        :func:`drivers.evaluate.load_feature_matches_table` instead.

    Raises:
        FileNotFoundError: If any Parquet file does not exist for this
            version (i.e. ``materialize.py`` has not been run for it) —
            propagated as-is from ``pandas.read_parquet`` as a clear
            "run materialize.py first" signal rather than wrapped.
        OSError: On any other file-access failure (permissions, etc.),
            also propagated as-is.
    """
    version_dir = Path(output_dir) / version
    matches_df = pd.read_parquet(version_dir / "matches.parquet")
    maps_df = pd.read_parquet(version_dir / "maps.parquet")
    player_map_stats_df = pd.read_parquet(version_dir / "player_map_stats.parquet")
    return matches_df, maps_df, player_map_stats_df


def _qualifying_form_entries(
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Precompute, per ``(team_id, stat)``, the sorted qualifying-map means.

    The rank-then-slice substrate of the batched form path (task 052,
    decision 1): walks every eligible map (finished map of a completed
    match) in the *same* chronological order the single-row path sorts
    a team's as-of maps by (``(date, match_id, map_index)`` —
    ``features._shared._chronological_maps``'s tuple), and for each map
    resolves both participating teams through the exact same per-match
    name-resolution/roster machinery
    (``features._shared._build_match_name_lookup`` /
    ``_validated_roster``) the single-row path uses. A map whose
    ``player_map_stats`` group is absent, or whose validated roster for
    a side is empty, contributes nothing for that side (the
    skip-and-count rule); a side's per-map stat mean is the plain
    unweighted ``dropna().mean()`` over its roster rows — the literal
    same pandas call on the literal same rows, so the recorded mean is
    bit-identical to the single-row path's per-map mean. Name-mismatch
    and side-name-collision validation therefore run once over the whole
    league here rather than once per query's as-of subset — the
    documented whole-league difference of the batched path (real
    ``data/v1`` has zero such rows).

    Args:
        matches_df: The materialised ``matches`` table (needs
            ``match_id``, ``team1_id``, ``team2_id``, ``team1_name``,
            ``team2_name``, ``date``, ``status``).
        maps_df: The materialised ``maps`` table (needs ``match_id``,
            ``map_index``, ``winner``).
        player_map_stats_df: The materialised ``player_map_stats``
            table (needs ``match_id``, ``map_index``, ``team_name``,
            ``acs``, ``rating``).

    Returns:
        A dict keyed by ``(team_id, stat_name)`` (``stat_name`` in
        ``{"acs", "rating"}``) mapping to a ``(dates_ns, means)`` pair
        of numpy arrays: the qualifying maps' parsed dates (int64 ns,
        non-decreasing — the global chronological walk appends per key
        in order) and their per-map unweighted means (float64),
        oldest-first. A team with no qualifying maps for a stat is
        simply absent from the dict.

    Raises:
        KeyError: If a table lacks a required column (propagated from
            ``utils.asof.require_columns``).
        ValueError: If a match's two side names are identical
            (propagated from :func:`features._shared._build_match_name_lookup`),
            if a ``player_map_stats`` ``team_name`` matches neither side
            of its match (propagated from
            :func:`features._shared._validated_roster`), or if
            ``matches_df`` contains duplicate ``match_id`` values among
            the completed rows.
    """
    asof.require_columns(
        matches_df,
        (
            asof.MATCH_ID_COL,
            asof.TEAM1_ID_COL,
            asof.TEAM2_ID_COL,
            TEAM1_NAME_COL,
            TEAM2_NAME_COL,
            asof.DATE_COL,
            asof.STATUS_COL,
        ),
        "matches_df",
    )
    asof.require_columns(maps_df, (asof.MATCH_ID_COL, asof.MAP_INDEX_COL, asof.WINNER_COL), "maps_df")
    asof.require_columns(
        player_map_stats_df,
        (
            asof.MATCH_ID_COL,
            asof.MAP_INDEX_COL,
            TEAM_NAME_COL,
            ACS_COL,
            RATING_COL,
        ),
        "player_map_stats_df",
    )

    completed = matches_df[matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS]
    if not completed[asof.MATCH_ID_COL].is_unique:
        raise ValueError(
            "matches_df contains duplicate match_id values among the "
            "completed rows; the form-event join would fan out and "
            "duplicate map rows"
        )
    match_names = _build_match_name_lookup(matches_df)
    match_meta = completed[
        [
            asof.MATCH_ID_COL,
            asof.TEAM1_ID_COL,
            asof.TEAM2_ID_COL,
            asof.DATE_COL,
        ]
    ]
    finished = maps_df[maps_df[asof.WINNER_COL].notna()][
        [asof.MATCH_ID_COL, asof.MAP_INDEX_COL]
    ]
    eligible = finished.merge(match_meta, on=asof.MATCH_ID_COL, how="inner")
    parsed = pd.to_datetime(eligible[asof.DATE_COL])
    eligible = eligible.assign(_parsed=parsed).sort_values(
        ["_parsed", asof.MATCH_ID_COL, asof.MAP_INDEX_COL], kind="stable"
    )

    pms_groups = {
        (key[0], int(key[1])): group
        for key, group in player_map_stats_df.groupby(
            [asof.MATCH_ID_COL, asof.MAP_INDEX_COL], sort=False
        )
    }

    # Per (team_id, stat): parallel lists of parsed dates and means,
    # appended in the global chronological walk so each key's entries
    # end up oldest-first.
    entries: dict[tuple[str, str], list] = {}
    ids_t1 = eligible[asof.TEAM1_ID_COL].to_numpy()
    ids_t2 = eligible[asof.TEAM2_ID_COL].to_numpy()
    ids_mid = eligible[asof.MATCH_ID_COL].to_numpy()
    ids_map = eligible[asof.MAP_INDEX_COL].to_numpy()
    dates_ns = eligible["_parsed"].astype(np.int64).to_numpy()
    for position in range(len(eligible)):
        match_id = ids_mid[position]
        map_index = int(ids_map[position])
        date_value = int(dates_ns[position])
        team1_id = ids_t1[position]
        team2_id = ids_t2[position]
        team1_name, team2_name = match_names[match_id]
        group = pms_groups.get((match_id, map_index))
        if group is None:
            continue
        for team_id, resolved_name in (
            (team1_id, team1_name),
            (team2_id, team2_name),
        ):
            roster = _validated_roster(
                group, resolved_name, {team1_name, team2_name}, match_id, map_index
            )
            if roster.empty:
                continue
            acs_nonnull = roster[ACS_COL].dropna()
            rating_nonnull = roster[RATING_COL].dropna()
            if len(acs_nonnull):
                entries.setdefault((team_id, ACS_COL), [[], []])[0].append(date_value)
                entries[(team_id, ACS_COL)][1].append(float(acs_nonnull.mean()))
            if len(rating_nonnull):
                entries.setdefault((team_id, RATING_COL), [[], []])[0].append(date_value)
                entries[(team_id, RATING_COL)][1].append(float(rating_nonnull.mean()))

    return {
        key: (np.asarray(dates, dtype=np.int64), np.asarray(means, dtype=float))
        for key, (dates, means) in entries.items()
    }


def batched_form_diff(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    n: int = DEFAULT_FORM_WINDOW,
    decay_rate: float = DEFAULT_DECAY_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row recency-weighted ``acs`` and ``rating`` form differentials.

    The batched sibling of the two :func:`team_player_form` calls
    :func:`models._shared.build_feature_vector` makes per row (task
    052). It precomputes, once for the whole league, every team's
    qualifying-map per-stat means via
    :func:`_qualifying_form_entries` (same per-map ``dropna().mean()``
    values, same chronological order — the values a window can ever
    reference are frozen, so no per-query as-of refilter/join is
    needed). For each row and side, the number of qualifying maps
    strictly before the row's date (the *rank*) is resolved with a
    binary search over that side's precomputed date array (the
    strict-``<`` boundary: maps dated equal to the row's date are
    excluded exactly as ``maps_as_of`` excludes them), the last ``n``
    entries before that rank are sliced, and the identical
    recency-decay weighting (:func:`_recency_weighted`,
    ``w_i = decay_rate ** i``, most-recent-first) is applied to the
    literal same means in the literal same order — hence bit-for-bit
    identical output to looping the single-row calls. The either-side-
    ``None`` fallback (zero qualifying maps for a side) is applied per
    stat exactly as the module docstring's missing-value policy
    describes: a side with no signal makes the whole differential
    ``0.0`` rather than a partial diff against the other side's real
    value.

    Args:
        rows_df: The row table; needs ``team1_id``, ``team2_id`` and
            ``date`` columns. Row order is preserved in the output.
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        player_map_stats_df: The materialised ``player_map_stats``
            table.
        n: The recency window size (see :func:`_validate_n`).
        decay_rate: The recency decay rate (see
            :func:`_validate_decay_rate`).

    Returns:
        An ``(acs_diff, rating_diff)`` tuple of ``(n_rows,)`` numpy
        float arrays: per row, the team1-side weighted mean minus the
        team2-side weighted mean for that stat, ``0.0`` when either
        side has no qualifying maps (the documented fallback).

    Raises:
        KeyError: If a table lacks a required column (propagated from
            :func:`_qualifying_form_entries` / ``utils.asof``).
        ValueError: If ``n`` or ``decay_rate`` is invalid (see the
            validate helpers); if a match's two side names are
            identical or a ``player_map_stats`` ``team_name`` matches
            neither side (propagated from
            :func:`_qualifying_form_entries`); or if a row date is
            null/unparseable (propagated from
            ``utils.asof.parse_date_column``).
    """
    n_value = _validate_n(n)
    decay = _validate_decay_rate(decay_rate)

    entries = _qualifying_form_entries(matches_df, maps_df, player_map_stats_df)
    row_dates = asof.parse_date_column(rows_df[asof.DATE_COL]).to_numpy().astype(np.int64)

    def _side_means(team_col: str, stat_col: str) -> np.ndarray:
        """Resolve one side's per-row weighted mean (NaN = no signal).

        Args:
            team_col: The row-table team id column
                (``"team1_id"``/``"team2_id"``).
            stat_col: The stat column name (``"acs"``/``"rating"``).

        Returns:
            A ``(n_rows,)`` float array of the side's recency-weighted
            mean per row, ``NaN`` where the side has zero qualifying
            maps strictly before that row's date.

        Raises:
            Nothing.
        """
        team_ids = rows_df[team_col].to_numpy()
        out = np.full(len(rows_df), np.nan)
        for i in range(len(rows_df)):
            pair = entries.get((team_ids[i], stat_col))
            if pair is None:
                continue
            dates_ns, means = pair
            rank = int(np.searchsorted(dates_ns, row_dates[i], side="left"))
            if rank == 0:
                continue
            window = list(means[max(0, rank - n_value):rank])
            weighted_mean, _per_map, _weights = _recency_weighted(
                window, n_value, decay
            )
            out[i] = weighted_mean
        return out

    acs_a = _side_means(asof.TEAM1_ID_COL, ACS_COL)
    acs_b = _side_means(asof.TEAM2_ID_COL, ACS_COL)
    rating_a = _side_means(asof.TEAM1_ID_COL, RATING_COL)
    rating_b = _side_means(asof.TEAM2_ID_COL, RATING_COL)

    acs_diff = np.where(np.isnan(acs_a) | np.isnan(acs_b), 0.0, acs_a - acs_b)
    rating_diff = np.where(
        np.isnan(rating_a) | np.isnan(rating_b), 0.0, rating_a - rating_b
    )
    return acs_diff, rating_diff


# ---------------------------------------------------------------------------
# M46.5 player continuity (task 155)
# ---------------------------------------------------------------------------

PLAYER_CONTINUITY_SCOPES = ("young", "all")
PLAYER_CONTINUITY_ROSTER_SOURCES = ("own_match", "previous_match")
PLAYER_ID_COL = "player_id"

_PC_MATCHES_REQUIRED = (
    asof.MATCH_ID_COL,
    asof.TEAM1_ID_COL,
    asof.TEAM2_ID_COL,
    TEAM1_NAME_COL,
    TEAM2_NAME_COL,
    asof.DATE_COL,
    asof.STATUS_COL,
)
_PC_LINEUP_MATCHES_REQUIRED = (
    asof.MATCH_ID_COL,
    TEAM1_NAME_COL,
    TEAM2_NAME_COL,
)
_PC_MAPS_REQUIRED = (
    asof.MATCH_ID_COL,
    asof.MAP_INDEX_COL,
    asof.WINNER_COL,
)
_PC_PMS_REQUIRED = (
    asof.MATCH_ID_COL,
    asof.MAP_INDEX_COL,
    TEAM_NAME_COL,
    PLAYER_ID_COL,
    ACS_COL,
    RATING_COL,
)
_PC_LINEUP_PMS_REQUIRED = (
    asof.MATCH_ID_COL,
    asof.MAP_INDEX_COL,
    TEAM_NAME_COL,
    PLAYER_ID_COL,
)
_PC_HISTORY_MATCHES_REQUIRED = (
    asof.MATCH_ID_COL,
    asof.TEAM1_ID_COL,
    asof.TEAM2_ID_COL,
    asof.DATE_COL,
    asof.STATUS_COL,
)
_PC_TEAM_PAIR_MATCHES_REQUIRED = (
    asof.MATCH_ID_COL,
    asof.TEAM1_ID_COL,
    asof.TEAM2_ID_COL,
)
_PC_ROWS_REQUIRED = (
    asof.TEAM1_ID_COL,
    asof.TEAM2_ID_COL,
    asof.MATCH_ID_COL,
    asof.DATE_COL,
)
_PC_STATS = (ACS_COL, RATING_COL)


@dataclass(frozen=True)
class PlayerContinuityPolicy:
    """Opt-in player-continuity form policy (M46.5).

    Args:
        scope: ``"young"`` (use the player-continuity value only on a
            side whose M16 team-level window is shorter than
            :data:`DEFAULT_FORM_WINDOW`) or ``"all"`` (use it on every
            side). Must be one of :data:`PLAYER_CONTINUITY_SCOPES`.
        roster_source: ``"own_match"`` (the match's own lowest
            ``map_index`` lineup) or ``"previous_match"`` (the identity
            key's latest strictly-earlier completed match's lineup).
            Must be one of :data:`PLAYER_CONTINUITY_ROSTER_SOURCES`.

    Attributes:
        scope: The validated scope string.
        roster_source: The validated roster-source string.

    Returns:
        Nothing (a frozen dataclass constructed by callers).

    Raises:
        ValueError: If ``scope`` or ``roster_source`` is not a string
            in its allowed tuple.
    """

    scope: str
    roster_source: str = "own_match"

    def __post_init__(self) -> None:
        """Validate the frozen policy fields.

        Args:
            Nothing (reads the dataclass fields).

        Returns:
            Nothing.

        Raises:
            ValueError: If ``scope`` is not a string in
                :data:`PLAYER_CONTINUITY_SCOPES` or ``roster_source``
                is not a string in
                :data:`PLAYER_CONTINUITY_ROSTER_SOURCES`.
        """
        if (
            not isinstance(self.scope, str)
            or self.scope not in PLAYER_CONTINUITY_SCOPES
        ):
            raise ValueError(
                "scope must be a str in "
                f"{PLAYER_CONTINUITY_SCOPES}, got {self.scope!r}"
            )
        if (
            not isinstance(self.roster_source, str)
            or self.roster_source
            not in PLAYER_CONTINUITY_ROSTER_SOURCES
        ):
            raise ValueError(
                "roster_source must be a str in "
                f"{PLAYER_CONTINUITY_ROSTER_SOURCES}, got "
                f"{self.roster_source!r}"
            )


def _validate_player_continuity_policy(policy):
    """Validate an optional :class:`PlayerContinuityPolicy` argument.

    ``None`` is passed through unchanged (the unmodified legacy path);
    a :class:`PlayerContinuityPolicy` instance is returned as-is (it
    was validated at construction); anything else is rejected.

    Args:
        policy: ``None`` or a :class:`PlayerContinuityPolicy` instance.

    Returns:
        ``None`` or the validated :class:`PlayerContinuityPolicy`.

    Raises:
        ValueError: If ``policy`` is neither ``None`` nor a
            :class:`PlayerContinuityPolicy`.
    """
    if policy is None:
        return None
    if not isinstance(policy, PlayerContinuityPolicy):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            "player_continuity_policy must be a "
            "PlayerContinuityPolicy or None, got "
            f"{policy!r}"
        )
    return policy


@dataclass(frozen=True)
class PlayerContinuityForm:
    """The player-continuity form result for one row side (M46.5).

    Args:
        team_id: The side's team (identity) id.
        match_id: The row's match id.
        date: The row's date exactly as passed in.
        roster: The resolved lineup (sorted player ids), empty when the
            side had no lineup.
        acs: The side's ``acs`` form value, or ``None`` when no lineup
            player had a prior non-null ``acs`` map.
        rating: The side's ``rating`` form value, or ``None`` when no
            lineup player had a prior non-null ``rating`` map.
        acs_source: ``"team"``, ``"players"`` or ``None``.
        rating_source: ``"team"``, ``"players"`` or ``None``.
        acs_players: Number of lineup players whose own history entered
            the ``acs`` value (``0`` for a team or ``None`` value).
        rating_players: Number of lineup players whose own history
            entered the ``rating`` value (``0`` for a team or ``None``
            value).

    Attributes:
        team_id: The side's team (identity) id.
        match_id: The row's match id.
        date: The row's date exactly as passed in.
        roster: The resolved sorted lineup tuple.
        acs: The ``acs`` side value or ``None``.
        rating: The ``rating`` side value or ``None``.
        acs_source: The ``acs`` value source.
        rating_source: The ``rating`` value source.
        acs_players: Number of contributing ``acs`` players.
        rating_players: Number of contributing ``rating`` players.

    Returns:
        Nothing (a frozen dataclass constructed by callers).

    Raises:
        Nothing (a frozen dataclass with no validation).
    """

    team_id: str
    match_id: str
    date: str
    roster: tuple[str, ...]
    acs: float | None
    rating: float | None
    acs_source: str | None
    rating_source: str | None
    acs_players: int
    rating_players: int


def _match_team_pairs(matches_df: pd.DataFrame) -> dict:
    """Build a ``match_id -> (team1_id, team2_id)`` lookup.

    Args:
        matches_df: The materialised ``matches`` table (needs
            ``match_id``, ``team1_id``, ``team2_id``).

    Returns:
        A dict mapping each match id to its ``(team1_id, team2_id)``
        pair; later duplicate rows overwrite earlier ones.

    Raises:
        KeyError: If ``matches_df`` lacks a required column
            (propagated from :func:`utils.asof.require_columns`).
    """
    asof.require_columns(
        matches_df, _PC_TEAM_PAIR_MATCHES_REQUIRED, "matches_df"
    )
    lookup: dict = {}
    for row in matches_df.itertuples(index=False):
        lookup[getattr(row, asof.MATCH_ID_COL)] = (
            getattr(row, asof.TEAM1_ID_COL),
            getattr(row, asof.TEAM2_ID_COL),
        )
    return lookup


def _resolve_continuity_side(pair: tuple, team_id, match_id) -> int:
    """Resolve a side number (1 or 2) from a match's team pair.

    Args:
        pair: The match's ``(team1_id, team2_id)`` pair.
        team_id: The queried team id.
        match_id: The match id, used only in the error message.

    Returns:
        ``1`` when ``team_id == pair[0]``, ``2`` when it equals
        ``pair[1]``.

    Raises:
        ValueError: If ``team_id`` is neither side of the match.
    """
    if team_id == pair[0]:
        return 1
    if team_id == pair[1]:
        return 2
    raise ValueError(
        f"team_id {team_id!r} is neither side of match "
        f"{match_id!r}"
    )


def _player_form_entries(
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Precompute, per ``(player_id, stat)``, the player's map history.

    Walks every eligible map (a finished map of a completed match) in
    the global chronological order of
    :func:`_qualifying_form_entries` — stable sort by
    ``[parsed date, match_id, map_index]`` — and for each map and each
    side takes that side's roster via
    :func:`features._shared._validated_roster`. For every roster row
    with a non-null ``player_id`` (cast to ``str``) and a non-null
    stat, the map's native integer date and the stat value are appended
    to that player's list for that stat. Maps on every team, region
    and event count. A duplicate non-null ``player_id`` within one
    ``(match_id, map_index)`` group raises ``ValueError``.

    Args:
        matches_df: The materialised ``matches`` table (needs
            ``match_id``, ``team1_id``, ``team2_id``, ``team1_name``,
            ``team2_name``, ``date``, ``status``).
        maps_df: The materialised ``maps`` table (needs ``match_id``,
            ``map_index``, ``winner``).
        player_map_stats_df: The materialised ``player_map_stats``
            table (needs ``match_id``, ``map_index``, ``team_name``,
            ``player_id``, ``acs``, ``rating``).

    Returns:
        A dict keyed by ``(player_id, stat_name)`` (``stat_name`` in
        ``{"acs", "rating"}``) mapping to a ``(dates_native, values)``
        pair of numpy arrays: the maps' parsed dates as native int64
        (non-decreasing, oldest first) and the stat values (float64).
        A player with no qualifying non-null map for a stat is absent
        from the dict.

    Raises:
        KeyError: If a table lacks a required column (propagated from
            :func:`utils.asof.require_columns`).
        ValueError: If ``matches_df`` contains duplicate ``match_id``
            values among the completed rows; if a match's two side
            names are identical (propagated from
            :func:`features._shared._build_match_name_lookup`); if a
            ``player_map_stats`` ``team_name`` matches neither side of
            its match (same fail-loud rule as
            :func:`features._shared._validated_roster`); or if a
            non-null ``player_id`` appears more than once in one
            ``(match_id, map_index)`` group.
    """
    asof.require_columns(matches_df, _PC_MATCHES_REQUIRED, "matches_df")
    asof.require_columns(maps_df, _PC_MAPS_REQUIRED, "maps_df")
    asof.require_columns(
        player_map_stats_df, _PC_PMS_REQUIRED, "player_map_stats_df"
    )
    completed = matches_df[
        matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    ]
    if not completed[asof.MATCH_ID_COL].is_unique:
        raise ValueError(
            "matches_df contains duplicate match_id values among the "
            "completed rows; the form-event join would fan out and "
            "duplicate map rows"
        )
    match_names = _build_match_name_lookup(matches_df)
    match_meta = completed[
        [
            asof.MATCH_ID_COL,
            asof.TEAM1_ID_COL,
            asof.TEAM2_ID_COL,
            asof.DATE_COL,
        ]
    ]
    finished = maps_df[maps_df[asof.WINNER_COL].notna()][
        [asof.MATCH_ID_COL, asof.MAP_INDEX_COL]
    ]
    eligible = finished.merge(
        match_meta, on=asof.MATCH_ID_COL, how="inner"
    )
    parsed = pd.to_datetime(eligible[asof.DATE_COL])
    eligible = eligible.assign(_parsed=parsed).sort_values(
        ["_parsed", asof.MATCH_ID_COL, asof.MAP_INDEX_COL],
        kind="stable",
    )
    eligible = eligible.reset_index(drop=True)
    eligible = eligible.assign(
        _map_order=np.arange(len(eligible), dtype=np.int64),
        _date_native=eligible["_parsed"].astype(np.int64),
    )
    pms_cols = [
        asof.MATCH_ID_COL,
        asof.MAP_INDEX_COL,
        TEAM_NAME_COL,
        PLAYER_ID_COL,
        ACS_COL,
        RATING_COL,
    ]
    merged = eligible.merge(
        player_map_stats_df[pms_cols],
        on=[asof.MATCH_ID_COL, asof.MAP_INDEX_COL],
        how="inner",
        sort=False,
    ).sort_values("_map_order", kind="stable")
    merged = merged.reset_index(drop=True)
    if merged.empty:
        return {}
    name1 = {
        mid: names[0] for mid, names in match_names.items()
    }
    name2 = {
        mid: names[1] for mid, names in match_names.items()
    }
    merged_t1_name = merged[asof.MATCH_ID_COL].map(name1)
    merged_t2_name = merged[asof.MATCH_ID_COL].map(name2)
    team_names = merged[TEAM_NAME_COL]
    valid = (team_names == merged_t1_name) | (
        team_names == merged_t2_name
    )
    if not bool(valid.all()):
        bad = merged.loc[~valid]
        first = bad.iloc[0]
        mid = first[asof.MATCH_ID_COL]
        map_index = int(first[asof.MAP_INDEX_COL])
        group_bad = bad.loc[
            (bad[asof.MATCH_ID_COL] == mid)
            & (bad[asof.MAP_INDEX_COL] == first[asof.MAP_INDEX_COL])
        ]
        bad_names = (
            group_bad[TEAM_NAME_COL].drop_duplicates().tolist()
        )
        raise ValueError(
            f"player_map_stats for match {mid!r} map_index "
            f"{map_index} contains team_name(s) {bad_names} "
            "matching neither team1_name nor team2_name of that "
            "match (valid names: "
            f"{sorted({name1[mid], name2[mid]})})"
        )
    raw_pids = merged[PLAYER_ID_COL].tolist()
    pids = [None if pd.isna(v) else str(v) for v in raw_pids]
    acs_series = merged[ACS_COL]
    rating_series = merged[RATING_COL]
    acs_mask = acs_series.notna().to_numpy(dtype=bool)
    rating_mask = rating_series.notna().to_numpy(dtype=bool)
    acs_vals = acs_series.to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    rating_vals = rating_series.to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    date_natives = merged["_date_native"].to_numpy().tolist()
    mids = merged[asof.MATCH_ID_COL].tolist()
    map_indices = merged[asof.MAP_INDEX_COL].tolist()
    entries: dict[tuple[str, str], list] = {}
    cur_mid = None
    cur_map = None
    seen: set[str] = set()
    for pos in range(len(merged)):
        mid = mids[pos]
        map_index = int(map_indices[pos])
        if mid != cur_mid or map_index != cur_map:
            cur_mid = mid
            cur_map = map_index
            seen = set()
        pid = pids[pos]
        if pid is None:
            continue
        if pid in seen:
            raise ValueError(
                "player_map_stats for match "
                f"{mid!r} map_index {map_index} contains duplicate "
                f"player_id {pid!r}; one player may appear at most "
                "once per map"
            )
        seen.add(pid)
        date_native = int(date_natives[pos])
        if acs_mask[pos]:
            key = (pid, ACS_COL)
            bucket = entries.get(key)
            if bucket is None:
                bucket = ([], [])
                entries[key] = bucket
            bucket[0].append(date_native)
            bucket[1].append(float(acs_vals[pos]))
        if rating_mask[pos]:
            key = (pid, RATING_COL)
            bucket = entries.get(key)
            if bucket is None:
                bucket = ([], [])
                entries[key] = bucket
            bucket[0].append(date_native)
            bucket[1].append(float(rating_vals[pos]))
    return {
        key: (
            np.asarray(dates, dtype=np.int64),
            np.asarray(values, dtype=np.float64),
        )
        for key, (dates, values) in entries.items()
    }


def _match_side_lineups(
    matches_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
) -> dict[tuple, tuple[str, ...]]:
    """Build each match side's first-map lineup from player rows.

    For every match with ``player_map_stats`` rows whose id is in
    ``matches_df``, takes the rows at the match's lowest
    ``map_index`` (the first map on which any player row exists),
    validates their ``team_name`` values against the match's two side
    names via :func:`features._shared._validated_roster`, and collects
    each side's distinct non-null ``player_id`` values (cast to ``str``,
    sorted ascending). The match's ``status`` is irrelevant.

    Args:
        matches_df: The materialised ``matches`` table (needs
            ``match_id``, ``team1_name``, ``team2_name``).
        player_map_stats_df: The materialised ``player_map_stats``
            table (needs ``match_id``, ``map_index``, ``team_name``,
            ``player_id``). Rows naming a match absent from
            ``matches_df`` are ignored.

    Returns:
        A dict keyed by ``(match_id, side)`` (``side`` is ``1`` or ``2``)
        mapping to the sorted lineup tuple. A side with no rows (or no
        non-null player ids) at the match's lowest available map is
        absent from the dict.

    Raises:
        KeyError: If a table lacks a required column (propagated from
            :func:`utils.asof.require_columns`).
        ValueError: If a match's two side names are identical
            (propagated from
            :func:`features._shared._build_match_name_lookup`) or if a
            processed group's ``team_name`` matches neither side of its
            match (same fail-loud rule as
            :func:`features._shared._validated_roster`).
    """
    asof.require_columns(
        matches_df, _PC_LINEUP_MATCHES_REQUIRED, "matches_df"
    )
    asof.require_columns(
        player_map_stats_df,
        _PC_LINEUP_PMS_REQUIRED,
        "player_map_stats_df",
    )
    match_names = _build_match_name_lookup(matches_df)
    pms = player_map_stats_df[
        [
            asof.MATCH_ID_COL,
            asof.MAP_INDEX_COL,
            TEAM_NAME_COL,
            PLAYER_ID_COL,
        ]
    ]
    if pms.empty:
        return {}
    known = set(match_names.keys())
    pms = pms[pms[asof.MATCH_ID_COL].isin(known)]
    if pms.empty:
        return {}
    min_map = pms.groupby(asof.MATCH_ID_COL)[
        asof.MAP_INDEX_COL
    ].transform("min")
    first = pms[
        pms[asof.MAP_INDEX_COL] == min_map
    ].reset_index(drop=True)
    name1 = {
        mid: names[0] for mid, names in match_names.items()
    }
    name2 = {
        mid: names[1] for mid, names in match_names.items()
    }
    t1_names = first[asof.MATCH_ID_COL].map(name1)
    t2_names = first[asof.MATCH_ID_COL].map(name2)
    team_names = first[TEAM_NAME_COL]
    is_t1 = team_names == t1_names
    is_t2 = team_names == t2_names
    invalid = ~(is_t1 | is_t2)
    if bool(invalid.any()):
        bad = first.loc[invalid]
        row = bad.iloc[0]
        mid = row[asof.MATCH_ID_COL]
        map_index = int(row[asof.MAP_INDEX_COL])
        bad_names = bad.loc[
            (bad[asof.MATCH_ID_COL] == mid)
            & (bad[asof.MAP_INDEX_COL] == row[asof.MAP_INDEX_COL]),
            TEAM_NAME_COL,
        ].drop_duplicates().tolist()
        raise ValueError(
            f"player_map_stats for match {mid!r} map_index "
            f"{map_index} contains team_name(s) {bad_names} "
            "matching neither team1_name nor team2_name of that "
            "match (valid names: "
            f"{sorted({name1[mid], name2[mid]})})"
        )
    sides = np.where(is_t1.to_numpy(), 1, 2)
    mids = first[asof.MATCH_ID_COL].tolist()
    raw_pids = first[PLAYER_ID_COL].tolist()
    buckets: dict[tuple, set[str]] = {}
    for pos in range(len(first)):
        pid = raw_pids[pos]
        if pd.isna(pid):
            continue
        key = (mids[pos], int(sides[pos]))
        bucket = buckets.get(key)
        if bucket is None:
            bucket = set()
            buckets[key] = bucket
        bucket.add(str(pid))
    return {
        key: tuple(sorted(ids))
        for key, ids in buckets.items()
        if ids
    }


def _team_lineup_history(
    matches_df: pd.DataFrame,
    lineups: dict[tuple, tuple[str, ...]],
) -> dict:
    """Build each team's chronological completed-match lineup history.

    Used by ``roster_source="previous_match"``: for each team id, every
    completed match that has a lineup for that side is recorded as
    ``(date_native, str(match_id), lineup)`` and sorted by
    ``(date_native, str(match_id))``.

    Args:
        matches_df: The materialised ``matches`` table (needs
            ``match_id``, ``team1_id``, ``team2_id``, ``date``,
            ``status``).
        lineups: The output of :func:`_match_side_lineups`.

    Returns:
        A dict keyed by team id mapping to a
        ``(dates_native, match_ids, lineups)`` triple: a non-decreasing
        int64 numpy array of parsed dates and two parallel tuples of
        ``str(match_id)`` and lineup tuples, sorted ascending by
        ``(date_native, str(match_id))``. A team with no completed
        match lineup is absent.

    Raises:
        KeyError: If ``matches_df`` lacks a required column
            (propagated from :func:`utils.asof.require_columns`).
        ValueError: If a date cannot be parsed or is null
            (propagated from :func:`utils.asof.parse_date_column`).
    """
    asof.require_columns(
        matches_df, _PC_HISTORY_MATCHES_REQUIRED, "matches_df"
    )
    completed = matches_df[
        matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    ]
    if completed.empty:
        return {}
    dates_native = (
        asof.parse_date_column(completed[asof.DATE_COL])
        .to_numpy()
        .astype(np.int64)
    )
    mids = completed[asof.MATCH_ID_COL].tolist()
    t1s = completed[asof.TEAM1_ID_COL].tolist()
    t2s = completed[asof.TEAM2_ID_COL].tolist()
    per_team: dict = {}
    for pos in range(len(completed)):
        mid = mids[pos]
        date_native = int(dates_native[pos])
        for side, team_id in ((1, t1s[pos]), (2, t2s[pos])):
            lineup = lineups.get((mid, side))
            if lineup is None:
                continue
            bucket = per_team.get(team_id)
            if bucket is None:
                bucket = ([], [], [])
                per_team[team_id] = bucket
            bucket[0].append(date_native)
            bucket[1].append(str(mid))
            bucket[2].append(lineup)
    result: dict = {}
    for team_id, (dates, mids_list, lineups_list) in per_team.items():
        order = sorted(
            range(len(dates)),
            key=lambda i: (dates[i], mids_list[i]),
        )
        result[team_id] = (
            np.asarray(
                [dates[i] for i in order], dtype=np.int64
            ),
            tuple(mids_list[i] for i in order),
            tuple(lineups_list[i] for i in order),
        )
    return result


def _player_continuity_value(
    lineup,
    t_native: int,
    stat: str,
    entries: dict,
) -> tuple[float | None, int]:
    """Compute one side's player-continuity value for one stat (D4).

    For each lineup player in ascending ``str`` order, resolves the
    number of the player's entries strictly before ``t_native`` with a
    left-sided binary search, windows that player's last
    :data:`DEFAULT_FORM_WINDOW` values and applies
    :func:`_recency_weighted` with :data:`DEFAULT_DECAY_RATE`. Players
    with no prior map for the stat are dropped; the side value is the
    built-in left-to-right ``sum(vals) / len(vals)`` over the values
    that exist.

    Args:
        lineup: The side's lineup (iterable of player ids); ``None`` or
            empty means no lineup.
        t_native: The row date as the module's native int64.
        stat: ``"acs"`` or ``"rating"``.
        entries: The :func:`_player_form_entries` dict.

    Returns:
        A ``(value, n_players_with_value)`` tuple; ``value`` is ``None``
        (with count ``0``) when no lineup player has a prior map for
        the stat.

    Raises:
        Nothing.
    """
    if not lineup:
        return None, 0
    vals: list[float] = []
    for player_id in sorted(str(player) for player in lineup):
        pair = entries.get((player_id, stat))
        if pair is None:
            continue
        dates, values = pair
        rank = int(
            np.searchsorted(dates, t_native, side="left")
        )
        if rank == 0:
            continue
        window = list(
            values[
                max(0, rank - DEFAULT_FORM_WINDOW):rank
            ]
        )
        weighted_mean, _per_map, _weights = _recency_weighted(
            window, DEFAULT_FORM_WINDOW, DEFAULT_DECAY_RATE
        )
        if weighted_mean is not None:
            vals.append(weighted_mean)
    if not vals:
        return None, 0
    value = sum(vals) / len(vals)
    return float(value), len(vals)


def _team_form_value_from_window(
    per_map_means_most_recent_first
) -> float:
    """Recompute a team-level value with batched_form_diff arithmetic.

    Takes :attr:`FormStat.per_map_means` (most-recent first) and
    applies the literal ``batched_form_diff``
    :func:`_recency_weighted` accumulation with ``float64`` scalar
    elements, so the result is bit-identical to the M16 batched
    column on every Python version (built-in ``sum`` uses a
    different float path for ``np.float64`` elements than for
    Python floats on Python 3.12+).

    Args:
        per_map_means_most_recent_first: The window's per-map means,
            most-recent first (as ``FormStat.per_map_means``).

    Returns:
        The recency-weighted mean as a ``np.float64`` scalar.

    Raises:
        Nothing (a non-empty window is expected; an empty one would
        divide by zero, and callers check ``maps_used >= 1``).
    """
    most_recent_first = tuple(
        np.float64(value)
        for value in per_map_means_most_recent_first
    )
    weights = tuple(
        DEFAULT_DECAY_RATE ** i
        for i in range(len(most_recent_first))
    )
    total = sum(weights)
    return (
        sum(
            weight * mean
            for weight, mean in zip(weights, most_recent_first)
        )
        / total
    )


def _team_form_window(
    team_entries: dict,
    team_id,
    stat: str,
    t_native: int,
) -> tuple[int, float | None]:
    """Return a side's M16 team-level rank and weighted value (D5).

    Uses the literal ``batched_form_diff`` rank and
    :func:`_recency_weighted` arithmetic on
    :func:`_qualifying_form_entries`'s precomputed arrays, so the value
    is bit-identical to the BASE M16 column.

    Args:
        team_entries: The :func:`_qualifying_form_entries` dict.
        team_id: The side's team id.
        stat: ``"acs"`` or ``"rating"``.
        t_native: The row date as the module's native int64.

    Returns:
        A ``(rank, value)`` tuple: ``rank`` is the number of the side's
        qualifying maps strictly before ``t_native``; ``value`` is the
        M16 weighted mean (``None`` when ``rank == 0``).

    Raises:
        Nothing.
    """
    pair = team_entries.get((team_id, stat))
    if pair is None:
        return 0, None
    dates, means = pair
    rank = int(np.searchsorted(dates, t_native, side="left"))
    if rank == 0:
        return 0, None
    window = list(
        means[max(0, rank - DEFAULT_FORM_WINDOW):rank]
    )
    weighted_mean, _per_map, _weights = _recency_weighted(
        window, DEFAULT_FORM_WINDOW, DEFAULT_DECAY_RATE
    )
    return rank, weighted_mean


def _previous_lineup(
    histories: dict,
    team_id,
    t_native: int,
) -> tuple[str, ...] | None:
    """Return the latest strictly-earlier completed-match lineup (D3b).

    Args:
        histories: The :func:`_team_lineup_history` dict.
        team_id: The identity (team) key.
        t_native: The row date as the module's native int64.

    Returns:
        The latest lineup with ``date_native < t_native`` (ordered by
        ``(date_native, str(match_id))``), or ``None`` when there is
        none.

    Raises:
        Nothing.
    """
    history = histories.get(team_id)
    if history is None:
        return None
    dates, _mids, lineups = history
    rank = int(np.searchsorted(dates, t_native, side="left"))
    if rank == 0:
        return None
    return lineups[rank - 1]


def _native_date_scalar(date) -> int:
    """Parse one query date to the module's native int64 convention.

    Validates the scalar through :func:`utils.asof.parse_query_date`
    (documented scalar errors) and converts it through the same
    :func:`utils.asof.parse_date_column` path the batched row dates use,
    so the integer is identical to a one-row batched call's.

    Args:
        date: A single ISO-8601 date string or naive timestamp.

    Returns:
        The parsed date as the module's native int64.

    Raises:
        ValueError: If ``date`` is null, unparseable or timezone-aware
            (propagated from :func:`utils.asof.parse_query_date` /
            :func:`utils.asof.parse_date_column`).
        TypeError: If ``date`` is list-like (propagated from
            :func:`utils.asof.parse_query_date`).
    """
    asof.parse_query_date(date)
    parsed = asof.parse_date_column(pd.Series([date]))
    return int(parsed.to_numpy().astype(np.int64)[0])


def team_player_continuity_form(
    team_id,
    match_id,
    date,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    policy: PlayerContinuityPolicy,
) -> PlayerContinuityForm:
    """Compute one row side's player-continuity form (single-row path).

    Validates the policy and row, resolves the side's lineup (the
    match's own lowest-map lineup for ``"own_match"`` or the identity
    key's latest strictly-earlier completed match's lineup for
    ``"previous_match"``), builds the player-history entries and
    applies the requested scope: ``"all"`` always uses the
    :func:`_player_continuity_value` value; ``"young"`` uses the M16
    team-level value for a stat whose :func:`team_player_form` window
    is full (``maps_used >= DEFAULT_FORM_WINDOW``), recomputed from
    that window with :func:`_team_form_value_from_window`'s literal
    ``batched_form_diff`` arithmetic so it is bit-identical to the
    BASE column, and the player-continuity value otherwise.

    Args:
        team_id: The side's team (identity) id.
        match_id: The row's match id; must be present in
            ``matches_df``.
        date: The row's as-of date (strict ``<`` boundary).
        matches_df: The materialised ``matches`` table (needs
            ``match_id``, ``team1_id``, ``team2_id``, ``team1_name``,
            ``team2_name``, ``date``, ``status``).
        maps_df: The materialised ``maps`` table (needs ``match_id``,
            ``map_index``, ``winner``).
        player_map_stats_df: The materialised ``player_map_stats``
            table (needs ``match_id``, ``map_index``, ``team_name``,
            ``player_id``, ``acs``, ``rating``).
        policy: A non-``None`` :class:`PlayerContinuityPolicy`.

    Returns:
        A :class:`PlayerContinuityForm` with the side's roster, per-stat
        values, sources and contributing-player counts.

    Raises:
        ValueError: If ``policy`` is not a
            :class:`PlayerContinuityPolicy` or is ``None``; if
            ``match_id`` is absent from ``matches_df``; if ``team_id``
            is neither side of that match; if a match's two side names
            are identical; if a ``player_map_stats`` ``team_name``
            matches neither side of its match; if a non-null
            ``player_id`` is duplicated in a map group; or if ``date``
            is null/unparseable/timezone-aware (propagated from
            :func:`utils.asof`).
        KeyError: If a table lacks a required column (propagated from
            :func:`utils.asof.require_columns`).
        TypeError: If ``date`` is list-like (propagated from
            :func:`utils.asof.parse_query_date`).
    """
    validated = _validate_player_continuity_policy(policy)
    if validated is None:
        raise ValueError(
            "policy must be a PlayerContinuityPolicy, got None"
        )
    asof.require_columns(
        matches_df, _PC_MATCHES_REQUIRED, "matches_df"
    )
    asof.require_columns(maps_df, _PC_MAPS_REQUIRED, "maps_df")
    asof.require_columns(
        player_map_stats_df, _PC_PMS_REQUIRED, "player_map_stats_df"
    )
    t_native = _native_date_scalar(date)
    teams = _match_team_pairs(matches_df)
    pair = teams.get(match_id)
    if pair is None:
        raise ValueError(
            f"match_id {match_id!r} is not in matches_df"
        )
    side = _resolve_continuity_side(pair, team_id, match_id)
    lineups = _match_side_lineups(
        matches_df, player_map_stats_df
    )
    if validated.roster_source == "own_match":
        lineup = lineups.get((match_id, side))
    else:
        histories = _team_lineup_history(matches_df, lineups)
        lineup = _previous_lineup(histories, team_id, t_native)
    entries = _player_form_entries(
        matches_df, maps_df, player_map_stats_df
    )
    team_form = None
    if validated.scope == "young":
        team_form = team_player_form(
            team_id,
            date,
            matches_df,
            maps_df,
            player_map_stats_df,
        )
    values: dict[str, tuple] = {}
    for stat in _PC_STATS:
        if team_form is not None:
            form_stat = (
                team_form.acs
                if stat == ACS_COL
                else team_form.rating
            )
            if form_stat.maps_used >= DEFAULT_FORM_WINDOW:
                team_value = _team_form_value_from_window(
                    form_stat.per_map_means
                )
                values[stat] = (float(team_value), "team", 0)
                continue
        value, n_players = _player_continuity_value(
            lineup, t_native, stat, entries
        )
        if value is None:
            values[stat] = (None, None, 0)
        else:
            values[stat] = (value, "players", n_players)
    acs_value, acs_source, acs_players = values[ACS_COL]
    rating_value, rating_source, rating_players = values[
        RATING_COL
    ]
    return PlayerContinuityForm(
        team_id=team_id,
        match_id=match_id,
        date=date,
        roster=(
            ()
            if lineup is None
            else tuple(str(player) for player in lineup)
        ),
        acs=acs_value,
        rating=rating_value,
        acs_source=acs_source,
        rating_source=rating_source,
        acs_players=acs_players,
        rating_players=rating_players,
    )


def batched_player_continuity_form_diff(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    policy: PlayerContinuityPolicy,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row player-continuity ``acs``/``rating`` diffs.

    The batched sibling of :func:`team_player_continuity_form`: builds
    the player-history entries, the side lineups and (for
    ``scope="young"``) the M16 team-level entries once, then resolves
    each row's score as ``A - B`` (``A`` = row ``team1_id``, ``B`` =
    row ``team2_id``), with the either-side-``None`` -> ``0.0`` fallback
    (M16). Each side is resolved to ``1``/``2`` through the row match's
    own ``team1_id``/``team2_id`` in ``matches_df`` (the row table's
    orientation may differ). The per-row arithmetic is identical to
    looping :func:`team_player_continuity_form` for both sides, so the
    output is bit-identical.

    Args:
        rows_df: The row table (needs ``team1_id``, ``team2_id``,
            ``match_id``, ``date``). Row order is preserved.
        matches_df: The materialised ``matches`` table (needs
            ``match_id``, ``team1_id``, ``team2_id``, ``team1_name``,
            ``team2_name``, ``date``, ``status`` when the policy is
            ``"young"``; the others always).
        maps_df: The materialised ``maps`` table (needs ``match_id``,
            ``map_index``, ``winner``).
        player_map_stats_df: The materialised ``player_map_stats``
            table (needs ``match_id``, ``map_index``, ``team_name``,
            ``player_id``, ``acs``, ``rating``).
        policy: A non-``None`` :class:`PlayerContinuityPolicy`.

    Returns:
        An ``(acs_diff, rating_diff)`` tuple of ``(n_rows,)`` float64
        numpy arrays: per row, the ``team1_id`` side value minus the
        ``team2_id`` side value, ``0.0`` when either side has no value.

    Raises:
        ValueError: If ``policy`` is not a
            :class:`PlayerContinuityPolicy` or is ``None``; if a row's
            ``match_id`` is absent from ``matches_df`` or its
            ``team1_id``/``team2_id`` is neither side of that match;
            if a match's two side names are identical; if a
            ``player_map_stats`` ``team_name`` matches neither side of
            its match; if a non-null ``player_id`` is duplicated in a
            map group; or if a row date is null/unparseable
            (propagated from :func:`utils.asof.parse_date_column`).
        KeyError: If ``rows_df`` or a table lacks a required column
            (propagated from :func:`utils.asof.require_columns`).
    """
    validated = _validate_player_continuity_policy(policy)
    if validated is None:
        raise ValueError(
            "policy must be a PlayerContinuityPolicy, got None"
        )
    asof.require_columns(rows_df, _PC_ROWS_REQUIRED, "rows_df")
    entries = _player_form_entries(
        matches_df, maps_df, player_map_stats_df
    )
    lineups = _match_side_lineups(
        matches_df, player_map_stats_df
    )
    team_entries = None
    if validated.scope == "young":
        team_entries = _qualifying_form_entries(
            matches_df, maps_df, player_map_stats_df
        )
    histories = None
    if validated.roster_source == "previous_match":
        histories = _team_lineup_history(matches_df, lineups)
    teams = _match_team_pairs(matches_df)
    row_dates = (
        asof.parse_date_column(rows_df[asof.DATE_COL])
        .to_numpy()
        .astype(np.int64)
    )
    team1_ids = rows_df[asof.TEAM1_ID_COL].tolist()
    team2_ids = rows_df[asof.TEAM2_ID_COL].tolist()
    match_ids = rows_df[asof.MATCH_ID_COL].tolist()

    def _side_value(
        team_id, match_id, t_native: int, stat: str
    ):
        """Resolve one side's value for one stat.

        Args:
            team_id: The side's team id.
            match_id: The row's match id.
            t_native: The row date as native int64.
            stat: ``"acs"`` or ``"rating"``.

        Returns:
            The side's float value, or ``None`` when the side has no
            value for that stat.

        Raises:
            ValueError: If ``match_id`` is absent from ``teams`` or
                ``team_id`` is neither side of that match.
        """
        pair = teams.get(match_id)
        if pair is None:
            raise ValueError(
                f"match_id {match_id!r} is not in matches_df"
            )
        side = _resolve_continuity_side(
            pair, team_id, match_id
        )
        if validated.roster_source == "own_match":
            lineup = lineups.get((match_id, side))
        else:
            lineup = _previous_lineup(
                histories, team_id, t_native
            )
        if validated.scope == "young":
            rank, team_value = _team_form_window(
                team_entries, team_id, stat, t_native
            )
            if rank >= DEFAULT_FORM_WINDOW:
                return team_value
        value, _n_players = _player_continuity_value(
            lineup, t_native, stat, entries
        )
        return value

    n_rows = len(rows_df)
    acs_diff = np.zeros(n_rows, dtype=np.float64)
    rating_diff = np.zeros(n_rows, dtype=np.float64)
    for pos in range(n_rows):
        match_id = match_ids[pos]
        t_native = int(row_dates[pos])
        a_team = team1_ids[pos]
        b_team = team2_ids[pos]
        a_acs = _side_value(a_team, match_id, t_native, ACS_COL)
        b_acs = _side_value(b_team, match_id, t_native, ACS_COL)
        if a_acs is not None and b_acs is not None:
            acs_diff[pos] = a_acs - b_acs
        a_rating = _side_value(
            a_team, match_id, t_native, RATING_COL
        )
        b_rating = _side_value(
            b_team, match_id, t_native, RATING_COL
        )
        if a_rating is not None and b_rating is not None:
            rating_diff[pos] = a_rating - b_rating
    return acs_diff, rating_diff
