"""Head-to-head and match-context features (roadmap M17).

A pure in-memory library producing four features from the materialised
``matches`` / ``maps`` / ``player_map_stats`` tables:

- :func:`team_pair_h2h` — a Bayesian-shrunk head-to-head win rate for a
  pair of teams, overall or restricted to one map;
- :func:`event_stage` / :func:`match_event_stage` — the stage number
  parsed out of a match's ``event_name``: an ordinal int ``N`` for
  names with a ``Stage N`` token; the neutral
  :data:`INTERNATIONAL_EVENT_STAGE` (``1.5``) for Masters / Champions
  / LOCK//IN names; :data:`LEAGUE_2023_EVENT_STAGE` (``1``) for M47c's
  2023 partnered-league names; :data:`QUALIFIER_2023_EVENT_STAGE`
  (``2``) for its 2023 LCQ / China-qualifier names; and
  :data:`KICKOFF_EVENT_STAGE` (``1``) for ``Kickoff`` names;
- :func:`days_since_last_match` — a team's rest gap (days since its most
  recent strictly-prior match);
- :func:`team_roster_change` — a roster-change flag (Jaccard similarity
  between a team's two most-recent as-of rosters) plus a post-change
  exponential decay multiplier.

Like the rest of ``features/``, this module has no CLI, no ``argparse``
entry point, and (except for :func:`load_h2h_context_tables`) no file
I/O of its own — it operates on the already-materialised DataFrames a
caller passes in.

**Leakage contract (the hard requirement).** Every feature that uses
history obtains it exclusively through ``utils.asof`` —
:func:`utils.asof.matches_as_of` / :func:`utils.asof.maps_as_of` — never
``pd.read_parquet`` on ``matches.parquet`` / ``maps.parquet`` /
``player_map_stats.parquet`` directly. The strict ``<`` boundary is
enforced by ``utils.asof``'s date parsing (reused here, not
reimplemented), so a row dated equal to or after the query date never
enters any estimate. ``player_map_stats`` carries no date of its own;
its rows enter a query *only* through the ``(match_id, map_index)`` keys
of the as-of-filtered maps, so they inherit the same strict-``<``
boundary automatically. ``event_stage`` is a pure ``str -> int | float``
parse with no history and therefore no leakage surface of its own.

**H2H shrinkage design.** The head-to-head rate is a Beta-posterior
shrinkage estimator reusing ``features.map_win_rate``'s arithmetic and
field shape: ``mean = (wins + k*prior) / (games + k)`` with
``alpha = wins + k*prior`` and ``beta = (games - wins) + k*(1 - prior)``.
Unlike M13 (whose prior is the team's *own* overall win rate, pulled
toward itself), the H2H prior is the **flat constant 0.5** — there is no
single-team anchor for a *pair*, and using team A's overall rate would
bias toward A and break the ``h2h(a, b)`` vs ``h2h(b, a)`` symmetry.
0.5 is the symmetric, maximally-uninformative choice (the same
empty-history value M13's ``OverallWinRate`` uses). The ``k`` chosen is
:data:`DEFAULT_H2H_K = 20.0`, a documented fixed "heavy" constant (not
CV-tuned — no CV routine is in scope for M17, matching M14/M16's
documented-default precedent, not M13's CV precedent). Justification,
re-derived against real ``data/v1`` (never assumed): there are 74
distinct team pairs across 244 maps, with **max 8** maps played between
any single pair, median 3.0 and mean 3.30 (see the data-shape findings
below). ``k = 20`` therefore gives the 0.5 prior 2.5x the weight of the
single most-played pair's entire history and ~6.7x the median pair's —
so even a perfect 8-0 head-to-head record only moves the posterior mean
to ``(8 + 10) / (8 + 20) = 0.643``. That is the "heavily shrunk" regime
M17 asks for.

**Event stage — stage number first, neutral international fallback.**
The real ``data/v1`` ``event_name`` values are exactly ``"VCT 2026: EMEA
Stage 1"`` and ``"VCT 2026: EMEA Stage 2"`` (nothing finer — no
"Group"/"Playoffs"/region tokens exist in this column).
:func:`event_stage` therefore parses with the strict regex
``Stage\\s+(\\d+)`` (a ``search``, so the token may appear anywhere in
the string, but the literal token must be present) and returns the stage
number as an **ordinal int** (stages are chronologically ordered within
a season, so an ordinal is more defensible than an unordered
categorical). A string with no ``Stage N`` token is then checked against
the international pattern
``^(?:Valorant (?:Masters|Champions)|Champions Tour \\d{4}:``
``(?:Masters|LOCK//IN))\\b``
(the three ``world2026`` international event names, the M47
``Champions Tour 2024: Masters Madrid`` / ``Masters Shanghai`` names and
M47c's ``Champions Tour 2023: LOCK//IN São Paulo``); a match returns
the neutral :data:`INTERNATIONAL_EVENT_STAGE` (``1.5`` — the midpoint
of the 1/2 stage grid, which standardizes to about zero on v1's stage
distribution, i.e. "no claim" about a listing/seeding asymmetry the
feature has never seen in international brackets). Next, M47c's 2023
regional names resolve to their 2023 stages: a
``Champions Tour YYYY: <Americas|EMEA|Pacific> League`` name returns
:data:`LEAGUE_2023_EVENT_STAGE` (``1``, the first and only regional
league stage, qualifying for Masters) and a ``Champions Tour YYYY:
<Americas|EMEA|Pacific> Last Chance Qualifier`` or ``Champions
Tour YYYY: Champions China Qualifier`` name returns
:data:`QUALIFIER_2023_EVENT_STAGE` (``2``, the late-season regional
stage qualifying for Champions). After those, a name containing the
word ``Kickoff`` returns :data:`KICKOFF_EVENT_STAGE` (``1``, the
earliest league stage). Anything else raises ``ValueError``
rather than emitting a sentinel/default stage.
**Known limitation, intentionally brittle:** the day a differently-named
event or region appears in ``event_name`` (a playoffs finale, another
year's or region's formatting), this *will* raise. That is deliberate — a
wrong stage number would silently corrupt every downstream feature using
it, and the repo convention (``utils.config``, M13/M16/M17) is to fail at
the first sign of unrecognised input, not to guess. The anchor
deliberately excludes ``"Champions Tour 2024: EMEA Stage 1"`` (whose
``Stage N`` token wins first anyway) and ``"Champions Tour 2024:
Ascension"``. Parsing a region or sub-stage ("Group"/"Playoffs") is
explicitly **out of scope**.

**Days since last match — honest ``None`` on empty history.** For the
queried team, the most recent strictly-prior match's date is found via
:func:`utils.asof.matches_as_of` and the returned gap is
``(query_date - that_date).days``, a non-negative ``int``. Note the plan
text's "``> 0`` always" is not quite exact: the strict ``<`` boundary
guarantees the match is strictly *earlier*, but a match at
``2026-01-01T23:00`` queried at ``2026-01-02T00:30`` yields a gap of
``0`` days (``Timedelta.days`` floors sub-day gaps). The precise
invariant is **non-negative** (``>= 0``), with ``0`` possible for a
same-calendar-day gap. Empty history (unseen team, or a cutoff before
the team's first match) returns ``None`` — an honest sentinel, *not* a
fabricated numeric default, matching ``PlayerFormResult``'s ``mean=None``
precedent rather than ``OverallWinRate``'s 0.5 (a "typical rest gap"
number is not a principled quantity the way a coin-flip 0.5 is).
The differencing rule lives in :func:`rest_gap_diff`: when either side
has no history the differential is ``0.0`` (neutral, no partial diff),
and each side's gap is capped at :data:`DAYS_SINCE_CAP_DAYS` (30) days
before subtracting.

**Roster-change design (the riskiest sub-feature; every assumption
documented inline).** A team's "current roster" is the set of distinct
``player_name`` values for that team on its **single most recent as-of
map that actually has player rows** — not aggregated over multiple maps,
and *not* literally the most-recent map if that map is one of the real
242/244 player-stat gaps (a map with no rows contributes no roster and is
skipped when selecting the two most-recent evaluable maps; using an empty
roster instead would spuriously report a change against the prior map).
The "prior roster" is the same set from the next-most-recent evaluable
map. **Known limitation:** using single maps (not "the whole previous
match") misses mid-match substitutions, which would only be visible by
comparing multiple most-recent maps — deliberately not attempted in this
v1. With fewer than two evaluable maps, ``changed = None`` (unknown, not
``False``): a fresh team must not be reported as "no roster change" when
there is nothing to compare against. Change detection is the Jaccard
similarity ``|current ∩ prior| / |current ∪ prior|``, with a change
declared when ``similarity < :data:`DEFAULT_JACCARD_THRESHOLD` (0.6)``.
For a 5-player roster with ``d`` differing players Jaccard is
``(5-d)/(5+d)``: ``d=1`` gives ``4/6 ≈ 0.67 >= 0.6`` (no change — a
single stand-in sub is common/noise) and ``d=2`` gives ``3/7 ≈ 0.43``
(change — a genuine shake-up). **Assumption called out:** the 0.6
threshold is a judgment call with no ground truth to validate against in
this repo, and is exposed as an overridable keyword arg, not a hardcoded
literal. The decay multiplier is ``0.5 ** (days_since_change /
half_life)`` with documented default
:data:`DEFAULT_HALF_LIFE_DAYS = 14.0` (two weeks — a judgment call,
explicitly unvalidated/arbitrary; there is no labelled ground truth to
fit it against). ``days_since_change`` is the days between the query
date and the current (new-roster) map's date. **Scope boundary:** this
module returns the flag + decay as its own :class:`RosterChangeResult`
and does **not** multiply ``features.player_form``/``features.map_win_rate``
outputs by it — wiring the decay into other features' consumption is
left to the M20 modelling stage (deliberate scope limit, not an
oversight).

**Data-shape findings (re-derived against real ``data/v1``, not
assumed):**

- ``matches.parquet["event_name"]`` unique values: exactly 2, both
  parse cleanly under the ``Stage\\s+(\\d+)`` regex (``"VCT 2026: EMEA
  Stage 1"``, ``"VCT 2026: EMEA Stage 2"``).
- Head-to-head sparsity: 74 distinct team pairs over 244 maps; max 8
  maps between any pair, median 3.0, mean 3.30 (the numbers behind the
  ``k = 20`` choice above).
- ``player_map_stats`` has exactly 5 rows per side per map (min == max
  == 5) across 242 ``(match_id, map_index)`` groups, each with exactly 2
  distinct ``team_name`` values — the shape the roster-change Jaccard
  math assumes.
- 0 rows with ``team1_name == team2_name`` and 0 rows with
  ``team1_id == team2_id`` (the Deliverable-B same-name bug is currently
  dormant on real data; the fix is defensive fail-loudly coverage, not a
  live-data fix — matching task 017's precedent language).

**Module note on reused helpers.** This module imports
``_validate_k`` / ``_wins_from_oriented_maps`` and
``_build_match_name_lookup`` / ``_chronological_maps`` /
``_validated_roster`` (plus the shared column-name constants) from
``features._shared`` — the single home for helpers genuinely shared by
more than one ``features/`` module — rather than reaching into sibling
feature modules, so the Beta arithmetic, the null/tie score guards, and
the per-match name-resolution/join stay defined in exactly one place
each and no feature module imports a private helper from a sibling
feature module. Feature modules may depend downward on genuine
``utils/`` utilities: the shared as-of parse helpers
(``utils.asof.require_columns`` / ``parse_query_date`` /
``parse_date_column``) are public API and are reused by every feature
module, not a driver import. The win/loss rule is scores-only
(``team1_score`` vs ``team2_score`` via the ``team_is_team1``
orientation flag), never the ``winner`` display string.
"""

from __future__ import annotations

import math
import re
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
    _validate_k,
    _validated_roster,
    _wins_from_oriented_maps,
)
from utils import asof, config
from utils.table_io import DEFAULT_OUTPUT_DIR

# Shrinkage strength for the H2H rate (effective prior sample size). A
# documented fixed "heavy" constant: 2.5x the max real per-pair map
# count (8) and ~6.7x the median (3). See the module docstring's H2H
# shrinkage section for the measured-data justification.
DEFAULT_H2H_K = 20.0

# The flat, symmetric H2H prior mean. Not the queried team's own overall
# rate (that would bias the pair toward one side); see module docstring.
H2H_PRIOR = 0.5

# Roster-change detection threshold (Jaccard similarity) and post-change
# decay half-life (days). Both documented judgment calls, overridable
# per call; see module docstring.
DEFAULT_JACCARD_THRESHOLD = 0.6
DEFAULT_HALF_LIFE_DAYS = 14.0

# Per-side cap (days) on the rest-gap differential. The live ``world``
# training side gaps have p95 = 30 and max 86 (0 of 914 above 90), so
# an off-season gap (~120 days) is outside the training range; capping
# each side at 30 keeps every >= 30-day idle pair at diff 0 and leaves
# 95% of in-season side gaps untouched.
DAYS_SINCE_CAP_DAYS = 30

# Nanoseconds in one whole day, for the batched rest-gap and roster-decay
# day arithmetic (the integer arrays are always nanoseconds).
_NS_PER_DAY = 86_400_000_000_000

# The strict event-stage regex. A ``search`` (token anywhere in the
# string) that requires the literal "Stage" token followed by whitespace
# and one or more digits, so "Stage" without a number never matches.
_STAGE_PATTERN = re.compile(r"Stage\s+(\d+)")

# The neutral stage value for Masters/Champions international events
# (M47.1b): the midpoint of the 1/2 league stage grid, which
# standardizes to about zero on v1's stage distribution, so it adds no
# listing-asymmetry claim. Only consulted when ``Stage N`` does not
# match.
INTERNATIONAL_EVENT_STAGE = 1.5
KICKOFF_EVENT_STAGE = 1

# The 2023 regional stage values (M47c): the Leagues (the first and
# only regional league stage, qualifying for Masters) and the Last
# Chance / China qualifiers (the late-season regional stage, qualifying
# for Champions). See module docstring for the U3 rationale.
LEAGUE_2023_EVENT_STAGE = 1
QUALIFIER_2023_EVENT_STAGE = 2

# The 2023 League event-name pattern: exactly a full name ending in
# "League" (so a hypothetical "... League Playoffs" still raises).
_LEAGUE_2023_PATTERN = re.compile(
    r"^Champions Tour \d{4}: (?:Americas|EMEA|Pacific) League$"
)

# The 2023 qualifier event-name pattern: exactly a full name ending in
# a regional "Last Chance Qualifier" or the "Champions China
# Qualifier". Case-sensitive on purpose, so lower-case drift fails loud.
_QUALIFIER_2023_PATTERN = re.compile(
    r"^Champions Tour \d{4}: (?:(?:Americas|EMEA|Pacific) Last "
    r"Chance Qualifier|Champions China Qualifier)$"
)

# The international event-name pattern: anchored at the start on the
# literal "Valorant Masters" / "Valorant Champions" prefix (the
# ``world2026`` international names), the older
# "Champions Tour YYYY: Masters" prefix (2024 Masters Madrid/Shanghai)
# or the 2023 "Champions Tour YYYY: LOCK//IN" prefix (M47c).
# Case-sensitive on purpose, so lower-case drift still fails loud.
_INTERNATIONAL_EVENT_PATTERN = re.compile(
    r"^(?:Valorant (?:Masters|Champions)"
    r"|Champions Tour \d{4}: (?:Masters|LOCK//IN))\b"
)

# The Kickoff event-name pattern: the word "Kickoff" (e.g. "VCT 2027:
# EMEA Kickoff"). Checked after Stage N and international names; yields
# the earliest-league-stage value KICKOFF_EVENT_STAGE so 2027 Kickoff
# matches never crash feature building.
_KICKOFF_PATTERN = re.compile(r"\bKickoff\b")

# Column names this module reads. ``match_id``, ``date``, ``team_is_team1``
# come from utils.asof's constants / maps_as_of output; ``map_index`` is
# an original maps-table column carried through maps_as_of (shared
# constant in utils.asof); the name columns come from
# features._shared (imported above); the rest are M8's
# matches/maps/player_map_stats columns, named here once so functions
# and tests share one spelling.
MAP_NAME_COL = "map_name"
EVENT_NAME_COL = "event_name"
PLAYER_NAME_COL = "player_name"

# Extra columns this module needs on each table, beyond what
# ``utils.asof.maps_as_of`` already requires.
_MATCHES_REQUIRED = (asof.TEAM1_ID_COL, asof.TEAM2_ID_COL, asof.DATE_COL, asof.STATUS_COL)
_MAPS_REQUIRED = (asof.MATCH_ID_COL, asof.WINNER_COL)
_PMS_REQUIRED = (
    asof.MATCH_ID_COL,
    asof.MAP_INDEX_COL,
    TEAM_NAME_COL,
    PLAYER_NAME_COL,
)


@dataclass(frozen=True)
class ShrunkH2H:
    """The Beta posterior for one team's head-to-head win rate vs another.

    Mirrors ``features.map_win_rate.ShrunkWinRate``'s field shape exactly.
    ``alpha`` / ``beta`` are the full posterior parameters
    ``Beta(wins + k*prior, (games - wins) + k*(1 - prior))`` — exposed,
    not just the point estimate, so callers can read off the uncertainty.
    ``mean`` is the shrinkage point estimate
    ``alpha / (alpha + beta)`` (the roadmap's
    ``(wins + k*prior) / (games + k)``); ``variance`` is the Beta
    variance ``alpha*beta / ((alpha+beta)^2 * (alpha+beta+1))``. ``wins``
    / ``games`` are the *queried team's* record against the other team
    (overall or on the named map); ``prior`` is the flat H2H prior
    (always :data:`H2H_PRIOR`); ``raw_rate`` is the unshrunk rate
    ``wins / games``, or exactly ``prior`` when ``games == 0`` (full
    shrinkage — no raw sample to compare against).
    """

    wins: int
    games: int
    prior: float
    raw_rate: float
    alpha: float
    beta: float
    mean: float
    variance: float


@dataclass(frozen=True)
class RosterChangeResult:
    """A team's roster-change flag, similarity and post-change decay.

    ``changed`` is ``None`` when fewer than two evaluable rosters exist
    (unknown, not ``False``); otherwise ``True`` when the Jaccard
    similarity between the two most-recent evaluable rosters is below the
    configured threshold, else ``False``. ``similarity`` is the Jaccard
    ``|current ∩ prior| / |current ∪ prior|`` (``None`` when ``changed``
    is ``None``). ``decay_multiplier`` is
    ``0.5 ** (days_since_change / half_life_days)`` and is populated
    **only** when ``changed`` is ``True`` (``None`` otherwise — no change,
    no decay). ``changed_as_of_date`` is the date of the map that first
    showed the new roster (the "current" map's date), also populated only
    when ``changed`` is ``True``.

    Attributes:
        team_id: The queried team id (echoed unchanged).
        date: The as-of cutoff, exactly as passed in (original string).
        changed: ``True`` / ``False`` / ``None`` as described above.
        similarity: The Jaccard similarity as a ``float``, or ``None``.
        decay_multiplier: The post-change decay multiplier as a
            ``float``, or ``None``.
        changed_as_of_date: The new-roster map's date string, or
            ``None``.
    """

    team_id: str
    date: str
    changed: bool | None
    similarity: float | None
    decay_multiplier: float | None
    changed_as_of_date: str | None


def _validate_jaccard_threshold(threshold) -> float:
    """Validate the roster-change Jaccard threshold and return it as a float.

    The threshold is the similarity *below* which a roster change is
    declared. It must be a finite real in ``[0, 1]``: outside that range
    the "more than N of 5 players differ" semantics break down (a
    threshold of 0 would declare every pair with any difference a
    change; one above 1 would declare nothing ever a change).

    Args:
        threshold: The Jaccard threshold. Any real number
            (``int``/``float``/numpy scalar) is coerced to ``float``.

    Returns:
        ``threshold`` as a ``float``.

    Raises:
        ValueError: If it cannot be coerced to a ``float``, or if the
            result is NaN, infinite, ``< 0`` or ``> 1``.
    """
    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"jaccard_threshold must be a real number in [0, 1], got {threshold!r}"
        ) from exc
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(
            f"jaccard_threshold must be a finite real number in [0, 1], got {threshold!r}"
        )
    return value


def _validate_half_life_days(half_life_days) -> float:
    """Validate the post-change decay half-life and return it as a float.

    The half-life is the number of days over which the decay multiplier
    halves (``0.5 ** (days / half_life)``). It must be a positive finite
    real: ``<= 0`` would make the exponent divide by zero or go negative
    (a multiplier that *grows* over time — nonsensical for "trust decays
    after a change"), and NaN/inf would poison the multiplier.

    Args:
        half_life_days: The half-life in days. Any real number
            (``int``/``float``/numpy scalar) is coerced to ``float``.

    Returns:
        ``half_life_days`` as a ``float``.

    Raises:
        ValueError: If it cannot be coerced to a ``float``, or if the
            result is NaN, infinite, or ``<= 0``.
    """
    try:
        value = float(half_life_days)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"half_life_days must be a positive real number, got {half_life_days!r}"
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"half_life_days must be a positive finite real number, got {half_life_days!r}"
        )
    return value


def _pair_as_of_maps(
    team_a_id: str,
    team_b_id: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return team A's as-of maps against team B, oriented to team A.

    The H2H history source. It fetches team A's completed, strictly-prior
    maps via :func:`utils.asof.maps_as_of` (the leakage boundary), then
    keeps only those whose *opponent* is ``team_b_id``. The opponent id
    is derived per row from the same match row that already carries
    team A's orientation: when ``team_is_team1`` is truthy team A is
    ``team1`` and the opponent is ``team2_id``, otherwise the opponent is
    ``team1_id``. The output keeps the ``team_is_team1`` orientation and
    score columns untouched so :func:`features._shared._wins_from_oriented_maps`
    can count team A's wins directly.

    Args:
        team_a_id: The queried team's stable id.
        team_b_id: The opponent team's stable id.
        date: The as-of cutoff; maps dated ``>=`` this are excluded
            (strict ``<``).
        matches_df: The materialised ``matches`` table (needs
            ``team1_id``, ``team2_id`` in addition to the columns
            :func:`utils.asof.maps_as_of` already requires).
        maps_df: The materialised ``maps`` table.

    Returns:
        A ``pandas.DataFrame`` — the subset of team A's as-of maps whose
        opponent is ``team_b_id``, with all of :func:`utils.asof.maps_as_of`'s
        output columns (maps columns + ``date`` + ``team_is_team1``)
        intact and the original index preserved.

    Raises:
        KeyError: If either table lacks a required column (propagated
            from :func:`utils.asof.maps_as_of`).
        ValueError: If the as-of-filtered matches frame contains
            duplicate ``match_id`` values, or if the query date or a row
            date is null/unparseable/timezone-aware (propagated from
            :func:`utils.asof.maps_as_of`).
        TypeError: If the query date is list-like (propagated from
            :func:`utils.asof.maps_as_of`).
    """
    maps = asof.maps_as_of(team_a_id, date, matches_df, maps_df)

    team1_by_match = {
        getattr(row, asof.MATCH_ID_COL): getattr(row, asof.TEAM1_ID_COL)
        for row in matches_df.itertuples(index=False)
    }
    team2_by_match = {
        getattr(row, asof.MATCH_ID_COL): getattr(row, asof.TEAM2_ID_COL)
        for row in matches_df.itertuples(index=False)
    }
    match_ids = maps[asof.MATCH_ID_COL]
    team1_series = match_ids.map(team1_by_match)
    team2_series = match_ids.map(team2_by_match)

    is_team1 = maps[asof.TEAM_ORIENTATION_COL].astype(bool)
    opponent = team2_series.where(is_team1, team1_series)
    return maps[opponent == team_b_id]


def team_pair_h2h(
    team_a_id: str,
    team_b_id: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    map_name: str | None = None,
    k=DEFAULT_H2H_K,
) -> ShrunkH2H:
    """Return the shrunk head-to-head win rate for team A vs team B.

    The shrinkage estimator. It obtains team A's as-of maps *against team
    B* via :func:`_pair_as_of_maps` (the leakage boundary), optionally
    restricts them to one normalised ``map_name`` (via
    :func:`utils.config.normalize_map_name`, matching M13's convention),
    counts team A's wins via the scores (``team1_score``/``team2_score``
    read through the ``team_is_team1`` orientation — never the ``winner``
    display string), and applies the flat-prior Beta posterior
    ``mean = (wins + k*0.5) / (games + k)``. With ``games == 0`` (the
    pair has never played, or never on this map) the formula degrades to
    ``mean == 0.5`` exactly (full shrinkage) and ``raw_rate == prior`` —
    the overwhelmingly common case at v1's scale, and a first-class path,
    not an edge case.

    This computes one direction only (team A's perspective). By
    construction — the underlying as-of match/map rows are identical and
    win/loss is derived from scores, which are complementary — the
    reverse call is symmetric: ``h2h(a, b).games == h2h(b, a).games``,
    ``h2h(a, b).wins + h2h(b, a).wins == games``, and (with the shared
    flat 0.5 prior) ``h2h(a, b).mean + h2h(b, a).mean == 1.0`` exactly
    in floating point. This is documented here rather than computing both
    directions to avoid double work/drift.

    Args:
        team_a_id: The queried team's stable id (its wins are counted).
        team_b_id: The opponent team's stable id.
        date: The as-of cutoff; maps dated ``>=`` this are excluded
            (strict ``<``).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table (needs ``team1_score``
            and ``team2_score`` — read by the win counter — and, when
            ``map_name`` is given, ``map_name``).
        map_name: Optional map to restrict the head-to-head history to;
            normalized via :func:`utils.config.normalize_map_name` before
            matching. ``None`` (the default) means overall head-to-head
            across every map.
        k: The shrinkage strength (effective prior sample size); must be
            a positive finite real number (see
            :func:`features._shared._validate_k`).

    Returns:
        A :class:`ShrunkH2H` with team A's ``wins``/``games`` against
        team B (overall or on the named map), the flat ``prior`` (always
        :data:`H2H_PRIOR`), the unshrunk ``raw_rate`` (equal to ``prior``
        when ``games == 0``), and the posterior ``alpha``, ``beta``,
        ``mean`` and ``variance``.

    Raises:
        ValueError: If ``k`` is not a positive finite real number (see
            :func:`features._shared._validate_k`); if an as-of map has
            a null/NaN score or tied scores (see
            :func:`features._shared._wins_from_oriented_maps`); or if
            the query date or a row date is
            null/unparseable/timezone-aware (propagated from
            :func:`utils.asof.maps_as_of`).
        KeyError: If either table lacks a required column (propagated
            from :func:`utils.asof.maps_as_of`; includes ``team1_score``/
            ``team2_score``, and ``map_name`` when ``map_name`` is
            given).
        TypeError: If the query date is list-like (propagated from
            :func:`utils.asof.maps_as_of`).
        ConfigError: If ``map_name`` or any as-of map's ``map_name``
            value is not a string (propagated from
            :func:`utils.config.normalize_map_name`).
    """
    k_value = _validate_k(k)
    pair_maps = _pair_as_of_maps(team_a_id, team_b_id, date, matches_df, maps_df)

    if map_name is not None:
        normalized_map = config.normalize_map_name(map_name)
        pair_maps = pair_maps[
            pair_maps[MAP_NAME_COL].map(config.normalize_map_name) == normalized_map
        ]

    wins = _wins_from_oriented_maps(pair_maps)
    games = len(pair_maps)
    prior = H2H_PRIOR
    raw_rate = wins / games if games else prior

    alpha = wins + k_value * prior
    beta = (games - wins) + k_value * (1.0 - prior)
    mean = alpha / (alpha + beta)
    variance = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1.0))

    return ShrunkH2H(
        wins=wins,
        games=games,
        prior=prior,
        raw_rate=raw_rate,
        alpha=alpha,
        beta=beta,
        mean=mean,
        variance=variance,
    )


def event_stage(event_name: str) -> int | float:
    """Parse the stage number out of an ``event_name`` string.

    The strict stage parser. It requires the literal token ``Stage``
    followed by whitespace and one or more digits somewhere in the string
    (``Stage\\s+(\\d+)``, searched, not full-matched) and returns that
    number as an ``int``. A string with no such token (including a bare
    ``"Stage"`` with no number or a different casing) is then checked
    against the international pattern
    ``^(?:Valorant (?:Masters|Champions)|Champions Tour \\d{4}:
    (?:Masters|LOCK//IN))\\b`` (the world2026 Masters/Champions names,
    the 2024 ``Champions Tour 2024: Masters Madrid`` / ``Masters
    Shanghai`` names and the 2023 ``Champions Tour 2023: LOCK//IN São
    Paulo`` name); a match returns the neutral float
    :data:`INTERNATIONAL_EVENT_STAGE` (``1.5``). Next, a M47c 2023
    regional league name (``Champions Tour YYYY: <Americas|EMEA|Pacific>
    League``) returns :data:`LEAGUE_2023_EVENT_STAGE` (``1``), and a
    2023 qualifier name (``Champions Tour YYYY: <Americas|EMEA|Pacific>
    Last Chance Qualifier`` or ``Champions Tour YYYY: Champions China
    Qualifier``) returns :data:`QUALIFIER_2023_EVENT_STAGE` (``2``).
    Next, a string containing the word ``Kickoff`` (e.g. ``"VCT 2027:
    EMEA Kickoff"``) returns :data:`KICKOFF_EVENT_STAGE` (``1``), the
    earliest league stage, so 2027 Kickoff matches never crash feature
    building. Anything else raises ``ValueError`` rather than emitting
    a sentinel/default. This brittleness is intentional and documented
    in the module docstring.

    Args:
        event_name: The match's ``event_name`` string (e.g.
            ``"VCT 2026: EMEA Stage 1"``, ``"Valorant Masters London
            2026"``, ``"VCT 2027: EMEA Kickoff"`` or ``"Champions Tour
            2023: EMEA League"``).

    Returns:
        The integer stage number (e.g. ``1``) for a ``Stage N`` name,
        the neutral float :data:`INTERNATIONAL_EVENT_STAGE` (``1.5``)
        for a Masters/Champions/LOCK//IN international name,
        :data:`LEAGUE_2023_EVENT_STAGE` (``1``) for a 2023 league name,
        :data:`QUALIFIER_2023_EVENT_STAGE` (``2``) for a 2023 qualifier
        name, or :data:`KICKOFF_EVENT_STAGE` (``1``) for a Kickoff name.

    Raises:
        TypeError: If ``event_name`` is not a ``str``.
        ValueError: If ``event_name`` contains none of a parseable
            ``Stage N`` token, an international ``Valorant
            Masters``/``Valorant Champions``/``Champions Tour YYYY:
            Masters``/``Champions Tour YYYY: LOCK//IN`` prefix, a 2023
            League or qualifier name, or ``Kickoff``.
    """
    if not isinstance(event_name, str):
        raise TypeError(
            f"event_name must be a string, got {type(event_name).__name__}: {event_name!r}"
        )
    match = _STAGE_PATTERN.search(event_name)
    if match is not None:
        return int(match.group(1))
    if _INTERNATIONAL_EVENT_PATTERN.search(event_name) is not None:
        return INTERNATIONAL_EVENT_STAGE
    if _LEAGUE_2023_PATTERN.search(event_name) is not None:
        return LEAGUE_2023_EVENT_STAGE
    if _QUALIFIER_2023_PATTERN.search(event_name) is not None:
        return QUALIFIER_2023_EVENT_STAGE
    if _KICKOFF_PATTERN.search(event_name) is not None:
        return KICKOFF_EVENT_STAGE
    raise ValueError(
        f"event_name {event_name!r} does not contain a parseable "
        "'Stage N' token (expected e.g. 'VCT 2026: EMEA Stage 1'); "
        "refusing to guess a stage number"
    )


def match_event_stage(
    match_id: str, matches_df: pd.DataFrame
) -> int | float:
    """Return a match's stage number by parsing its ``event_name``.

    A thin composition convenience: it looks up the given ``match_id`` in
    ``matches_df``, reads that match's ``event_name``, and delegates the
    parse to :func:`event_stage`. This is what a per-match feature vector
    builder composes most naturally, while :func:`event_stage` remains
    the pure, unit-testable core.

    Args:
        match_id: The match's stable id (a string matching the dtype of
            ``matches_df["match_id"]``).
        matches_df: The materialised ``matches`` table (needs
            ``match_id`` and ``event_name``).

    Returns:
        The stage number — an ``int`` for a ``Stage N`` name, the
        neutral float ``1.5`` for an international
        Masters/Champions/LOCK//IN name, ``1`` for a 2023 League or
        Kickoff name, or ``2`` for a 2023 qualifier name (see
        :func:`event_stage`).

    Raises:
        KeyError: If ``matches_df`` lacks ``match_id`` or ``event_name``
            (propagated from :func:`utils.asof.require_columns`).
        ValueError: If ``match_id`` is not present in ``matches_df``, or
            if its ``event_name`` does not parse (propagated from
            :func:`event_stage`).
        TypeError: If the match's ``event_name`` cell is not a string
            (propagated from :func:`event_stage`).
    """
    asof.require_columns(matches_df, (asof.MATCH_ID_COL, EVENT_NAME_COL), "matches_df")
    rows = matches_df[matches_df[asof.MATCH_ID_COL] == match_id]
    if rows.empty:
        raise ValueError(f"match_id {match_id!r} is not present in matches_df")
    # A match's event_name is constant across its rows (one row per match
    # in M8's schema); read the first.
    return event_stage(rows[EVENT_NAME_COL].iloc[0])


def _validate_cap(cap) -> int:
    """Validate the rest-gap cap and return it as an int.

    The cap is the per-side day ceiling applied before differencing in
    :func:`rest_gap_diff` / :func:`batched_days_since_diff`. It must be
    a positive ``int`` (and not a ``bool``, which is an ``int``
    subclass): a zero or negative cap would collapse or invert the
    rest-gap sign, and a float makes the whole-day rule ambiguous.

    Args:
        cap: The per-side cap in days; must be a positive ``int`` and
            not a ``bool``.

    Returns:
        ``cap`` unchanged as an ``int``.

    Raises:
        ValueError: If ``cap`` is a ``bool``, not an ``int``, or
            ``<= 0``.
    """
    if isinstance(cap, bool) or not isinstance(cap, int):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            f"cap must be an int (not bool), got {cap!r}"
        )
    if cap <= 0:
        raise ValueError(f"cap must be > 0, got {cap!r}")
    return cap


def rest_gap_diff(
    days_a,
    days_b,
    *,
    cap: int = DAYS_SINCE_CAP_DAYS,
) -> float:
    """Return the neutral, capped rest-gap differential (A minus B).

    Applies the module's single rule for ``days_since_diff``:

    * if either side's gap is ``None`` (no strictly-prior match), the
      differential is ``0.0`` — a neutral value, never a partial diff
      against the other side's real gap (the same rule the form
      features use);
    * otherwise each side's gap is capped at ``cap`` days before
      subtracting, so two teams idle at least ``cap`` days (every
      Kickoff opener after an off-season) get ``0.0``.

    Args:
        days_a: Team A's raw rest gap in days (non-negative ``int``),
            or ``None`` when A has no strictly-prior match.
        days_b: Team B's raw rest gap in days (non-negative ``int``),
            or ``None`` when B has no strictly-prior match.
        cap: Per-side cap in days (keyword-only; default
            :data:`DAYS_SINCE_CAP_DAYS`); validated by
            :func:`_validate_cap`.

    Returns:
        ``0.0`` when either side is ``None``; otherwise
        ``float(min(days_a, cap) - min(days_b, cap))``.

    Raises:
        ValueError: If ``cap`` is a ``bool``, not an ``int``, or
            ``<= 0`` (propagated from :func:`_validate_cap`).
    """
    cap = _validate_cap(cap)
    if days_a is None or days_b is None:
        return 0.0
    return float(min(days_a, cap) - min(days_b, cap))


def days_since_last_match(
    team_id: str,
    date: str,
    matches_df: pd.DataFrame,
) -> int | None:
    """Return the team's rest gap in days as of a cutoff date.

    Finds the team's most recent completed match strictly before ``date``
    via :func:`utils.asof.matches_as_of` (the leakage boundary) and
    returns ``(query_date - that_date).days``. The result is non-negative
    but can be ``0`` when the gap is under one calendar day
    (``Timedelta.days`` floors sub-day gaps) — the strict ``<`` boundary
    guarantees strictly-earlier, not at-least-one-day-earlier. Empty
    history (unseen team, or a cutoff before the team's first match)
    returns ``None``: there is no principled "typical gap" number the way
    0.5 is a principled coin-flip prior, so an honest sentinel is used
    rather than a fabricated default.

    Args:
        team_id: The queried team's stable id (see
            :func:`utils.asof.matches_as_of`).
        date: The as-of cutoff; matches dated ``>=`` this are excluded
            (strict ``<``).
        matches_df: The materialised ``matches`` table (needs
            ``team1_id``, ``team2_id``, ``date``, ``status``).

    Returns:
        The whole-day gap as a non-negative ``int``, or ``None`` when the
        team has no strictly-prior completed match.

    Raises:
        KeyError: If ``matches_df`` lacks a required column (propagated
            from :func:`utils.asof.matches_as_of`).
        ValueError: If the query date or a row date is
            null/unparseable/timezone-aware (propagated from
            :func:`utils.asof.matches_as_of` / the parse helpers).
        TypeError: If the query date is list-like (propagated from
            :func:`utils.asof.matches_as_of`).
    """
    matches = asof.matches_as_of(team_id, date, matches_df)
    if matches.empty:
        return None

    last = pd.to_datetime(matches[asof.DATE_COL]).max()
    query = asof.parse_query_date(date)
    return int((query - last).days)


def _decay_multiplier(days_since_change, half_life_days: float) -> float:
    """Return the post-roster-change trust decay multiplier.

    The exponential decay ``0.5 ** (days_since_change / half_life_days)``.
    At ``days_since_change == 0`` the multiplier is ``1.0`` (the new
    roster is fully relevant immediately); at
    ``days_since_change == half_life_days`` it is ``0.5``. ``days_since_change``
    is expected non-negative (the change map is strictly before the query
    date, so its floor-of-days gap is ``>= 0``).

    Args:
        days_since_change: Whole days since the roster changed (any real
            number; negative values would yield a multiplier ``> 1`` and
            are not produced by this module's call sites).
        half_life_days: The half-life in days (already validated positive
            finite real; see :func:`_validate_half_life_days`).

    Returns:
        The decay multiplier as a ``float``.

    Raises:
        Nothing (``half_life_days`` is expected pre-validated, and the
            formula is total for any finite ``days_since_change``).
    """
    return 0.5 ** (days_since_change / half_life_days)


def _roster_sets_chronological(
    maps_sorted: pd.DataFrame,
    match_names: dict,
    pms_groups: dict,
) -> list[tuple[str, set[str]]]:
    """Collect each as-of map's team roster set, in chronological order.

    Walks the chronologically-sorted as-of maps (oldest first) and, for
    each map that actually has player rows for the queried team, extracts
    the set of distinct ``player_name`` values into a
    ``(date, roster_set)`` pair. Maps with no ``player_map_stats`` group
    at all, or with a group that holds no rows for the queried team, are
    skipped: they contribute no roster and must not fabricate an empty
    set (which would spuriously report a change against the next map).

    Args:
        maps_sorted: The output of
            :func:`features._shared._chronological_maps` over the
            queried team's as-of maps (needs ``match_id``, ``map_index``,
            ``date`` and ``team_is_team1``).
        match_names: The ``match_id -> (team1_name, team2_name)`` lookup
            from :func:`features._shared._build_match_name_lookup`.
        pms_groups: A ``{(match_id, map_index): group}`` dict of
            ``player_map_stats`` rows, as built in
            :func:`features.player_form.team_player_form`.

    Returns:
        A list of ``(date_string, roster_set)`` tuples in chronological
        (oldest-first) order, one per evaluable map.

    Raises:
        ValueError: If a ``player_map_stats`` ``team_name`` matches
            neither side of its match (propagated from
            :func:`features._shared._validated_roster`).
    """
    rosters: list[tuple[str, set[str]]] = []
    for row in maps_sorted.itertuples(index=False):
        match_id = getattr(row, asof.MATCH_ID_COL)
        map_index = int(getattr(row, asof.MAP_INDEX_COL))
        team_is_team1 = bool(getattr(row, asof.TEAM_ORIENTATION_COL))
        date_str = getattr(row, asof.DATE_COL)

        team1_name, team2_name = match_names[match_id]
        resolved_name = team1_name if team_is_team1 else team2_name

        group = pms_groups.get((match_id, map_index))
        if group is None:
            continue
        roster = _validated_roster(
            group, resolved_name, {team1_name, team2_name}, match_id, map_index
        )
        players = set(roster[PLAYER_NAME_COL].dropna())
        if not players:
            continue
        rosters.append((date_str, players))
    return rosters


def team_roster_change(
    team_id: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
) -> RosterChangeResult:
    """Return a team's roster-change flag, similarity and post-change decay.

    The single public roster-change entry point. It (1) fetches the
    team's finished, strictly-prior maps via :func:`utils.asof.maps_as_of`
    (the leakage boundary), (2) resolves the team's display name per map
    via the same M16 linkage this module reuses
    (:func:`features._shared._build_match_name_lookup` /
    :func:`features._shared._validated_roster`), (3) extracts the
    player-name roster set of the two most recent maps that actually have
    player rows, and (4) declares a change when the Jaccard similarity of
    those two rosters is strictly below ``jaccard_threshold``. When a
    change is declared, the decay multiplier
    ``0.5 ** (days_since_change / half_life_days)`` is computed from the
    new-roster map's date; otherwise it is ``None``. With fewer than two
    evaluable maps, ``changed``/``similarity``/``decay_multiplier``/
    ``changed_as_of_date`` are all ``None`` (unknown, not ``False``).

    See the module docstring for the roster definition, the Jaccard
    threshold semantics, the single-most-recent-map limitation, and the
    deliberately-simple, overridable defaults.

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
            (needs ``match_id``, ``map_index``, ``team_name``,
            ``player_name``). Its rows enter the query only via the
            as-of maps' keys, so it inherits the strict-``<`` boundary.
        jaccard_threshold: The similarity below which a change is
            declared (see :func:`_validate_jaccard_threshold`).
        half_life_days: The post-change decay half-life in days (see
            :func:`_validate_half_life_days`).

    Returns:
        A :class:`RosterChangeResult` as described above.

    Raises:
        KeyError: If any table lacks a required column (propagated from
            :func:`utils.asof.maps_as_of` /
            :func:`utils.asof.require_columns`; includes
            ``team1_name``/``team2_name``, ``map_index``, and the
            ``player_map_stats`` columns).
        ValueError: If ``jaccard_threshold`` or ``half_life_days`` is
            invalid (see the validate helpers); if a match's two side
            names are identical (propagated from
            :func:`features._shared._build_match_name_lookup` — the
            Deliverable-B guard); if a ``player_map_stats`` ``team_name``
            matches neither side of its match (propagated from
            :func:`features._shared._validated_roster`); or if the query
            date or a row date is null/unparseable/timezone-aware
            (propagated from :func:`utils.asof.maps_as_of`).
        TypeError: If the query date is list-like (propagated from
            :func:`utils.asof.maps_as_of`).
    """
    threshold = _validate_jaccard_threshold(jaccard_threshold)
    half_life = _validate_half_life_days(half_life_days)

    asof.require_columns(matches_df, (TEAM1_NAME_COL, TEAM2_NAME_COL), "matches_df")
    asof.require_columns(maps_df, (asof.MAP_INDEX_COL,), "maps_df")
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

    rosters = _roster_sets_chronological(maps_sorted, match_names, pms_groups)

    if len(rosters) < 2:
        return RosterChangeResult(
            team_id=team_id,
            date=date,
            changed=None,
            similarity=None,
            decay_multiplier=None,
            changed_as_of_date=None,
        )

    current_date, current = rosters[-1]
    _prior_date, prior = rosters[-2]
    union = current | prior
    intersection = current & prior
    similarity = len(intersection) / len(union) if union else 0.0
    changed = similarity < threshold

    if changed:
        query = asof.parse_query_date(date)
        days_since = int((query - pd.to_datetime(current_date)).days)
        decay = _decay_multiplier(days_since, half_life)
        changed_as_of = current_date
    else:
        decay = None
        changed_as_of = None

    return RosterChangeResult(
        team_id=team_id,
        date=date,
        changed=changed,
        similarity=similarity,
        decay_multiplier=decay,
        changed_as_of_date=changed_as_of,
    )


def load_h2h_context_tables(
    version: str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the materialised matches, maps and player_map_stats tables.

    A thin disk-I/O convenience wrapper mirroring
    :func:`features.player_form.load_player_form_tables`. It reads
    ``<output_dir>/<version>/{matches,maps,player_map_stats}.parquet``
    via ``pandas.read_parquet`` and hands all three to the pure feature
    functions — it re-implements no filtering or feature logic.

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


def batched_h2h_win_rate_centered(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    k=DEFAULT_H2H_K,
) -> np.ndarray:
    """Return per-row shrunk H2H win rate minus the flat 0.5 prior.

    The batched sibling of the :func:`team_pair_h2h` call
    :func:`models._shared.build_feature_vector` makes per row (task
    052). A per-directed-pair ledger is built once from every eligible
    map (finished map of a completed match, contributing two directed
    events — ``(team1, team2, team1_won)`` and
    ``(team2, team1, team2_won)``), running ``wins``/``games`` are
    recorded per ordered pair over the chronologically-sorted events,
    and each row's ``(team1_id, team2_id)`` pair is resolved against
    that ledger with ``utils.asof.merge_asof_lookup`` (strict ``<`` per
    query — the pair's games/wins as of the row's own date). The flat
    ``:data:`H2H_PRIOR``` (``0.5``) Beta formula is then applied
    vectorized with the same arithmetic and operand order as the
    single-row estimator, so a never-played pair degrades to
    ``mean == 0.5`` and the centered value to exactly ``0.0``,
    bit-for-bit identical to looping the single-row calls.

    Args:
        rows_df: The row table; needs ``team1_id``, ``team2_id`` and
            ``date`` columns. Row order is preserved in the output.
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table (needs ``map_name``
            for score reads — not used here beyond the finish/completion
            filters, but the row table carries no per-pair map).
        k: The shrinkage strength (see :func:`features._shared._validate_k`).

    Returns:
        A ``(n,)`` numpy array of ``float``:
        ``team_pair_h2h(team1, team2, date, ...).mean - H2H_PRIOR`` per
        row.

    Raises:
        KeyError: If a table lacks a required column (propagated from
            the event builder / as-of helpers).
        ValueError: If ``k`` is invalid (see
            :func:`features._shared._validate_k`), if any eligible map
            has a null/NaN score or tied scores, or if a row date is
            null/unparseable (propagated from
            ``utils.asof.parse_date_column``).
    """
    k_value = _validate_k(k)
    asof.require_columns(
        matches_df,
        (
            asof.MATCH_ID_COL,
            asof.TEAM1_ID_COL,
            asof.TEAM2_ID_COL,
            asof.DATE_COL,
            asof.STATUS_COL,
        ),
        "matches_df",
    )
    asof.require_columns(
        maps_df,
        (asof.MATCH_ID_COL, asof.WINNER_COL, "team1_score", "team2_score"),
        "maps_df",
    )
    completed = matches_df[matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS]
    if not completed[asof.MATCH_ID_COL].is_unique:
        raise ValueError(
            "matches_df contains duplicate match_id values among the "
            "completed rows; the pair-event join would fan out and "
            "duplicate map rows"
        )
    finished = maps_df[maps_df[asof.WINNER_COL].notna()]
    merged = finished.merge(
        completed[
            [
                asof.MATCH_ID_COL,
                asof.TEAM1_ID_COL,
                asof.TEAM2_ID_COL,
                asof.DATE_COL,
            ]
        ],
        on=asof.MATCH_ID_COL,
        how="inner",
    )
    team1_scores = merged["team1_score"].to_numpy()
    team2_scores = merged["team2_score"].to_numpy()
    null_mask = pd.isna(team1_scores) | pd.isna(team2_scores)
    if null_mask.any():
        raise ValueError(
            "h2h batched path: league map(s) have a null/NaN score, "
            "which is impossible for a finished map"
        )
    tie_mask = team1_scores == team2_scores
    if tie_mask.any():
        raise ValueError(
            "h2h batched path: league map(s) have tied scores, which is "
            "impossible for a finished map"
        )
    date_ns = pd.to_datetime(merged[asof.DATE_COL]).astype(np.int64).to_numpy()
    order = np.lexsort(
        (np.arange(len(merged)), merged[asof.MATCH_ID_COL].to_numpy(), date_ns)
    )
    merged = merged.iloc[order].reset_index(drop=True)
    t1 = merged[asof.TEAM1_ID_COL].to_numpy()
    t2 = merged[asof.TEAM2_ID_COL].to_numpy()
    t1_won = (merged["team1_score"].to_numpy() > merged["team2_score"].to_numpy()).astype(int)

    side_a = pd.DataFrame(
        {
            "team_a_id": np.concatenate([t1, t2]),
            "team_b_id": np.concatenate([t2, t1]),
            "date": np.concatenate(
                [merged[asof.DATE_COL].to_numpy(), merged[asof.DATE_COL].to_numpy()]
            ),
            "won": np.concatenate([t1_won, 1 - t1_won]),
        }
    )
    side_a = side_a.sort_values("date", kind="stable").reset_index(drop=True)
    side_a["games_after"] = (
        side_a.groupby(["team_a_id", "team_b_id"]).cumcount() + 1
    )
    side_a["wins_after"] = side_a.groupby(["team_a_id", "team_b_id"])["won"].cumsum()

    def _pair_result() -> tuple[np.ndarray, np.ndarray]:
        """Resolve every row's ordered pair totals.

        Returns:
            A ``(games, wins)`` float array pair aligned to ``rows_df``
            (NaN where the pair has no strictly-prior map).

        Raises:
            Nothing (validation propagated from the lookup).
        """
        queries = rows_df[
            [asof.TEAM1_ID_COL, asof.TEAM2_ID_COL, asof.DATE_COL]
        ].reset_index(drop=True)
        looked = asof.merge_asof_lookup(
            side_a,
            ("team_a_id", "team_b_id"),
            asof.DATE_COL,
            ("games_after", "wins_after"),
            queries,
            (asof.TEAM1_ID_COL, asof.TEAM2_ID_COL),
            asof.DATE_COL,
        )
        return (
            looked["games_after"].to_numpy(dtype=float),
            looked["wins_after"].to_numpy(dtype=float),
        )

    games, wins = _pair_result()
    games = np.where(np.isnan(games), 0.0, games)
    wins = np.where(np.isnan(wins), 0.0, wins)
    alpha = wins + k_value * H2H_PRIOR
    beta = (games - wins) + k_value * (1.0 - H2H_PRIOR)
    mean = alpha / (alpha + beta)
    return mean - H2H_PRIOR


def batched_event_stage(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
) -> np.ndarray:
    """Return per-row integer event stage numbers as floats.

    The batched sibling of the :func:`match_event_stage` call
    :func:`models._shared.build_feature_vector` makes per row (task
    052). The row table carries each row's ``match_id`` (a required
    column of the batched contract — no ``(team1, team2, date)``
    re-resolution is needed), so the stage is a pure vectorized
    ``match_id -> event_name -> event_stage`` map built once from
    ``matches_df``; every row's stage parses through the same strict
    :func:`event_stage` parser (``Stage\\s+(\\d+)``, then the neutral
    international ``1.5`` fallback, fail loud on drift).

    Args:
        rows_df: The row table; needs a ``match_id`` column. Row order
            is preserved in the output.
        matches_df: The materialised ``matches`` table (needs
            ``match_id`` and ``event_name``).

    Returns:
        A ``(n,)`` numpy array of ``float``: each row's stage number
        (e.g. ``1.0``/``2.0``, ``1.5`` for an international
        Masters/Champions/LOCK//IN name, or the 2023 League/qualifier
        values).

    Raises:
        KeyError: If a table lacks a required column (propagated from
            ``utils.asof.require_columns``).
        ValueError: If a row's ``match_id`` is absent from
            ``matches_df``, or if any match's ``event_name`` contains
            neither a parseable ``Stage N`` token, an international
            ``Valorant Masters``/``Valorant Champions``/``Champions Tour
            YYYY: Masters``/``Champions Tour YYYY: LOCK//IN`` prefix, a
            2023 League or qualifier name, nor ``Kickoff`` (propagated
            from :func:`event_stage`).
        TypeError: If a match's ``event_name`` cell is not a string
            (propagated from :func:`event_stage`).
    """
    asof.require_columns(
        matches_df, (asof.MATCH_ID_COL, EVENT_NAME_COL), "matches_df"
    )
    if asof.MATCH_ID_COL not in rows_df.columns:
        raise KeyError(
            "rows_df is missing required column(s): ['match_id'] (the "
            "batched event-stage path resolves stages by match_id, so "
            "the row table must carry it)"
        )
    stage_by_match: dict = {}
    for row in matches_df.itertuples(index=False):
        stage_by_match[getattr(row, asof.MATCH_ID_COL)] = event_stage(
            getattr(row, EVENT_NAME_COL)
        )
    ids = rows_df[asof.MATCH_ID_COL].to_numpy()
    missing = [mid for mid in ids if mid not in stage_by_match]
    if missing:
        raise ValueError(
            f"match_id {missing[0]!r} is not present in matches_df"
        )
    return np.asarray([float(stage_by_match[mid]) for mid in ids], dtype=float)


def _datetimes_to_ns_int64(values) -> np.ndarray:
    """Convert datetime-like values to int64 nanoseconds since the epoch.

    The conversion is unit-agnostic: values parse to ``datetime64[ns]``
    on pandas 2 but ``datetime64[us]`` on pandas 3, so callers that do
    absolute-unit arithmetic (such as whole-day flooring) must convert
    through this helper rather than reading the raw int64 view. The
    input is cast to ``datetime64[ns]`` before the integer view is
    taken, so the same instants in any unit yield identical results.

    Args:
        values: A ``pandas.Series``, ``DatetimeIndex`` or numpy array of
            naive datetime64 values in any unit (``s``/``ms``/``us``/
            ``ns``), or any datetime-like sequence accepted by
            ``numpy.asarray``.

    Returns:
        A numpy ``int64`` array of nanoseconds since the Unix epoch,
        shaped like ``values``.

    Raises:
        ValueError: If the values cannot be cast to ``datetime64[ns]``
            (for example out-of-range or non-datetime strings).
        TypeError: If numpy rejects the input type during the cast.
    """
    return np.asarray(values).astype("datetime64[ns]").astype(np.int64)


def batched_days_since_diff(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    *,
    cap: int = DAYS_SINCE_CAP_DAYS,
) -> np.ndarray:
    """Return per-row rest-gap differentials (A minus B, days).

    The batched sibling of the two :func:`days_since_last_match` calls
    :func:`models._shared.build_feature_vector` makes per row (task
    052). A per-team ledger of every completed match (one event per
    participating side, dated by the match) is built once, and each
    row's two sides are resolved against it with
    ``utils.asof.merge_asof_lookup`` returning the *date string* of
    the side's last completed match strictly before the row's date
    (strict-``<`` per query). The whole-day gap
    ``int((query - last_match_date).days)`` is then computed vectorized
    (non-negative; ``0`` for a same-calendar-day gap, exactly as the
    single-row ``Timedelta.days`` floors sub-day gaps). The
    differencing rule is :func:`rest_gap_diff`'s: a row is ``0.0``
    when either side has no prior completed match, otherwise each
    side's gap is capped at ``cap`` days before subtracting —
    bit-for-bit identical to looping the single-row calls. The gap is
    unit-agnostic: both dates are converted to int64 nanoseconds
    before flooring, so pandas 2 (``datetime64[ns]``) and pandas 3
    (``datetime64[us]``) give the same whole-day gap.

    Args:
        rows_df: The row table; needs ``team1_id``, ``team2_id`` and
            ``date`` columns. Row order is preserved in the output.
        matches_df: The materialised ``matches`` table (needs
            ``match_id``, ``team1_id``, ``team2_id``, ``date``,
            ``status``).
        cap: Per-side cap in days (keyword-only; default
            :data:`DAYS_SINCE_CAP_DAYS`); validated by
            :func:`_validate_cap`.

    Returns:
        A ``(n,)`` numpy array of ``float``: the capped team1-side
        rest gap minus the capped team2-side rest gap per row, or
        ``0.0`` when either side has no prior completed match.

    Raises:
        KeyError: If a table lacks a required column (propagated from
            ``utils.asof.require_columns``).
        ValueError: If ``cap`` is a ``bool``, not an ``int``, or
            ``<= 0`` (propagated from :func:`_validate_cap`), if
            ``matches_df`` contains duplicate ``match_id`` values
            among the completed rows, or if a row date is
            null/unparseable (propagated from
            ``utils.asof.parse_date_column``).
    """
    cap = _validate_cap(cap)
    events = _completed_match_events(matches_df)
    date_col = asof.DATE_COL

    def _side_gap(team_col: str) -> tuple[np.ndarray, np.ndarray]:
        """Resolve one side's rest gap and history flag per row.

        Args:
            team_col: The row-table team id column.

        Returns:
            A ``(days, has_prior)`` tuple of ``(n_rows,)`` arrays:
            ``days`` is the whole-day gap as ``float`` (``0.0`` where
            there is no prior match), computed from unit-agnostic
            nanosecond conversions, and ``has_prior`` is a boolean
            array that is ``True`` where the side has a strictly-prior
            completed match.

        Raises:
            ValueError: If a query date cannot be parsed (propagated
                from ``utils.asof.parse_date_column``), or if a matched
                date cannot be cast to ``datetime64[ns]`` (propagated
                from ``_datetimes_to_ns_int64``).
            TypeError: If a date value has a non-datetime type
                (propagated from ``_datetimes_to_ns_int64``).
        """
        queries = rows_df[[team_col, date_col]].reset_index(drop=True)
        # The value column is the event's *date string*: the side's last
        # completed match's date, as recorded on the matched event.
        last_dates = _side_last_match_dates(events, queries, team_col)
        has_prior = ~pd.isna(last_dates)
        query_dt = asof.parse_date_column(queries[date_col])
        days = np.zeros(len(rows_df), dtype=float)
        if has_prior.any():
            last_ns = _datetimes_to_ns_int64(
                pd.to_datetime(last_dates[has_prior])
            )
            q_ns = _datetimes_to_ns_int64(query_dt[has_prior])
            days[has_prior] = (
                (q_ns - last_ns) // _NS_PER_DAY
            ).astype(float)
        return days, has_prior.to_numpy(dtype=bool)

    days_a, has_a = _side_gap(asof.TEAM1_ID_COL)
    days_b, has_b = _side_gap(asof.TEAM2_ID_COL)
    both = has_a & has_b
    capped_a = np.minimum(days_a, cap)
    capped_b = np.minimum(days_b, cap)
    return np.where(both, capped_a - capped_b, 0.0).astype(float)


def _completed_match_events(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Build the per-side completed-match event ledger.

    Validates ``matches_df`` (required columns, unique completed
    ``match_id``) and returns one row per participating side of each
    completed match, carrying ``team_id``, ``date`` and
    ``last_match_date`` (the match's own date string). This is the
    shared ledger behind both :func:`batched_prior_match_flags` and
    :func:`batched_days_since_diff`.

    Args:
        matches_df: The materialised ``matches`` table (needs
            ``match_id``, ``team1_id``, ``team2_id``, ``date``,
            ``status``).

    Returns:
        A ``pandas.DataFrame`` with ``team_id``, ``date`` and
        ``last_match_date`` columns (two rows per completed match).

    Raises:
        KeyError: If ``matches_df`` lacks a required column (propagated
            from ``utils.asof.require_columns``).
        ValueError: If ``matches_df`` contains duplicate ``match_id``
            values among the completed rows.
    """
    asof.require_columns(
        matches_df,
        (
            asof.MATCH_ID_COL,
            asof.TEAM1_ID_COL,
            asof.TEAM2_ID_COL,
            asof.DATE_COL,
            asof.STATUS_COL,
        ),
        "matches_df",
    )
    completed = matches_df[
        matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    ]
    if not completed[asof.MATCH_ID_COL].is_unique:
        raise ValueError(
            "matches_df contains duplicate match_id values among the "
            "completed rows; the days-since ledger would double count a "
            "match"
        )
    date_col = asof.DATE_COL
    side1 = pd.DataFrame(
        {
            "team_id": completed[asof.TEAM1_ID_COL].to_numpy(),
            "date": completed[date_col].to_numpy(),
            "last_match_date": completed[date_col].to_numpy(),
        }
    )
    side2 = pd.DataFrame(
        {
            "team_id": completed[asof.TEAM2_ID_COL].to_numpy(),
            "date": completed[date_col].to_numpy(),
            "last_match_date": completed[date_col].to_numpy(),
        }
    )
    return pd.concat([side1, side2], ignore_index=True)


def _side_last_match_dates(
    events: pd.DataFrame,
    queries: pd.DataFrame,
    team_col: str,
) -> pd.Series:
    """Resolve each query row's last strictly-prior match date.

    Uses ``utils.asof.merge_asof_lookup`` against the completed-match
    event ledger, returning the matched event's own date string (NaN
    where the side has no strictly-prior completed match).

    Args:
        events: The event ledger from :func:`_completed_match_events`.
        queries: The query table carrying ``team_col`` and ``date``.
        team_col: The query table's team id column name.

    Returns:
        A ``pandas.Series`` aligned to ``queries``: the matched date
        strings, with NaN for sides with no prior completed match.

    Raises:
        KeyError: If ``queries`` lacks ``team_col`` or ``date``
            (propagated from pandas / ``utils.asof.merge_asof_lookup``).
        ValueError: If a query date is null or unparseable (propagated
            from ``utils.asof.merge_asof_lookup``).
    """
    looked = asof.merge_asof_lookup(
        events,
        ("team_id",),
        asof.DATE_COL,
        ("last_match_date",),
        queries,
        (team_col,),
        asof.DATE_COL,
    )
    return looked["last_match_date"]


def batched_prior_match_flags(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row history flags for both sides (batched).

    The batched sibling of ``days_since_last_match(...) is not None``:
    a side's flag is ``True`` exactly when it has a completed match
    strictly before the row's date. It shares the completed-match
    event ledger and as-of lookup of :func:`batched_days_since_diff`,
    so the flags agree with that function's internal ``has_prior``
    arrays and with the single-row ``days_since_last_match`` condition.

    Args:
        rows_df: The row table; needs ``team1_id``, ``team2_id`` and
            ``date`` columns. Row order is preserved in the output.
        matches_df: The materialised ``matches`` table (needs
            ``match_id``, ``team1_id``, ``team2_id``, ``date``,
            ``status``).

    Returns:
        A ``(has_a, has_b)`` tuple of ``(n_rows,)`` boolean numpy
        arrays: ``has_a`` for ``team1_id`` and ``has_b`` for
        ``team2_id``, ``True`` where that side has a strictly-prior
        completed match.

    Raises:
        KeyError: If a table lacks a required column (propagated from
            ``utils.asof.require_columns`` / pandas).
        ValueError: If ``matches_df`` contains duplicate ``match_id``
            values among the completed rows, or if a row date is
            null/unparseable (propagated from
            ``utils.asof.merge_asof_lookup``).
    """
    events = _completed_match_events(matches_df)
    date_col = asof.DATE_COL
    queries_a = rows_df[[asof.TEAM1_ID_COL, date_col]].reset_index(
        drop=True
    )
    has_a = ~pd.isna(
        _side_last_match_dates(events, queries_a, asof.TEAM1_ID_COL)
    )
    queries_b = rows_df[[asof.TEAM2_ID_COL, date_col]].reset_index(
        drop=True
    )
    has_b = ~pd.isna(
        _side_last_match_dates(events, queries_b, asof.TEAM2_ID_COL)
    )
    return (
        has_a.to_numpy(dtype=bool),
        has_b.to_numpy(dtype=bool),
    )


def batched_roster_decay_diff(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
) -> np.ndarray:
    """Return per-row roster-change decay differentials (A minus B).

    The batched sibling of the two :func:`team_roster_change` calls
    :func:`models._shared.build_feature_vector` makes per row (task
    052). Per team, the chronological list of evaluable rosters (the
    distinct player-name set of each map that actually has rows for
    that team) is precomputed once over the whole league — the exact
    :func:`_roster_sets_chronological` machinery run forward over all
    maps instead of per query. Each row's sides are then resolved with
    the rank-then-slice pattern: the count of evaluable rosters
    strictly before the row's date (the strict-``<`` boundary) is found
    by binary search, and the two most recent rosters before that rank
    feed the unchanged Jaccard similarity / threshold comparison /
    ``0.5 ** (days / half_life)`` decay arithmetic (``days`` is the
    whole-day gap between the row's date and the newer roster's map,
    floored exactly as the single-row path floors it). Fewer than two
    evaluable rosters, or no declared change, yields the ``None``-then-
    ``1.0`` fallback per side (no penalty), so the output is
    bit-for-bit identical to looping the single-row calls. The day gap
    is unit-agnostic: both roster and query dates are converted to
    int64 nanoseconds before flooring, so pandas 2 (``datetime64[ns]``)
    and pandas 3 (``datetime64[us]``) give the same whole-day gap.

    Args:
        rows_df: The row table; needs ``team1_id``, ``team2_id`` and
            ``date`` columns. Row order is preserved in the output.
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        player_map_stats_df: The materialised ``player_map_stats``
            table.
        jaccard_threshold: The similarity below which a change is
            declared (see :func:`_validate_jaccard_threshold`).
        half_life_days: The post-change decay half-life in days (see
            :func:`_validate_half_life_days`).

    Returns:
        A ``(n,)`` numpy array of ``float``: the team1-side decay
        multiplier (``1.0`` when absent) minus the team2-side's per
        row.

    Raises:
        KeyError: If a table lacks a required column (propagated from
            the event builder / as-of helpers).
        ValueError: If ``jaccard_threshold`` or ``half_life_days`` is
            invalid (see the validate helpers); if a match's two side
            names are identical or a ``player_map_stats`` ``team_name``
            matches neither side (propagated from the roster walk); or
            if a row date is null/unparseable (propagated from
            ``utils.asof.parse_date_column``).
    """
    threshold = _validate_jaccard_threshold(jaccard_threshold)
    half_life = _validate_half_life_days(half_life_days)

    # Per team: parsed-date array + parallel roster-set list, in the
    # same chronological (date, match_id, map_index) order the
    # single-row path sorts a team's evaluable maps by.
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
    asof.require_columns(
        maps_df, (asof.MATCH_ID_COL, asof.MAP_INDEX_COL, asof.WINNER_COL), "maps_df"
    )
    asof.require_columns(player_map_stats_df, _PMS_REQUIRED, "player_map_stats_df")

    completed = matches_df[matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS]
    if not completed[asof.MATCH_ID_COL].is_unique:
        raise ValueError(
            "matches_df contains duplicate match_id values among the "
            "completed rows; the roster walk would double count a map"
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
    eligible = (
        eligible.assign(_parsed=pd.to_datetime(eligible[asof.DATE_COL]))
        .sort_values(
            ["_parsed", asof.MATCH_ID_COL, asof.MAP_INDEX_COL], kind="stable"
        )
        .reset_index(drop=True)
    )
    pms_groups = {
        (key[0], int(key[1])): group
        for key, group in player_map_stats_df.groupby(
            [asof.MATCH_ID_COL, asof.MAP_INDEX_COL], sort=False
        )
    }
    per_team: dict[str, tuple[np.ndarray, list]] = {}
    ids_t1 = eligible[asof.TEAM1_ID_COL].to_numpy()
    ids_t2 = eligible[asof.TEAM2_ID_COL].to_numpy()
    ids_mid = eligible[asof.MATCH_ID_COL].to_numpy()
    ids_map = eligible[asof.MAP_INDEX_COL].to_numpy()
    dates_ns = _datetimes_to_ns_int64(eligible["_parsed"])
    for position in range(len(eligible)):
        match_id = ids_mid[position]
        map_index = int(ids_map[position])
        date_value = int(dates_ns[position])
        group = pms_groups.get((match_id, map_index))
        if group is None:
            continue
        team1_name, team2_name = match_names[match_id]
        for team_id, resolved_name in (
            (ids_t1[position], team1_name),
            (ids_t2[position], team2_name),
        ):
            roster = _validated_roster(
                group, resolved_name, {team1_name, team2_name}, match_id, map_index
            )
            players = set(roster[PLAYER_NAME_COL].dropna())
            if not players:
                continue
            dates_arr, rosters = per_team.setdefault(
                team_id, (np.asarray([], dtype=np.int64), [])
            )
            per_team[team_id] = (
                np.append(dates_arr, date_value),
                rosters + [players],
            )

    query_ns = _datetimes_to_ns_int64(
        asof.parse_date_column(rows_df[asof.DATE_COL])
    )

    def _side_decay(team_col: str) -> np.ndarray:
        """Resolve one side's per-row decay multiplier (1.0 = none).

        Args:
            team_col: The row-table team id column.

        Returns:
            A ``(n_rows,)`` float array of decay multipliers, ``1.0``
            when the side has no declared roster change as of that row.

        Raises:
            Nothing.
        """
        team_ids = rows_df[team_col].to_numpy()
        out = np.ones(len(rows_df), dtype=float)
        for i in range(len(rows_df)):
            pair = per_team.get(team_ids[i])
            if pair is None:
                continue
            dates_arr, rosters = pair
            rank = int(np.searchsorted(dates_arr, query_ns[i], side="left"))
            if rank < 2:
                continue
            current_date_ns = int(dates_arr[rank - 1])
            current = rosters[rank - 1]
            prior = rosters[rank - 2]
            union = current | prior
            intersection = current & prior
            similarity = len(intersection) / len(union) if union else 0.0
            changed = similarity < threshold
            if not changed:
                continue
            days = (query_ns[i] - current_date_ns) // _NS_PER_DAY
            out[i] = _decay_multiplier(int(days), half_life)
        return out

    decay_a = _side_decay(asof.TEAM1_ID_COL)
    decay_b = _side_decay(asof.TEAM2_ID_COL)
    return decay_a - decay_b
