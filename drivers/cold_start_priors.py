"""As-of data assembly for the cold-start prior estimator (M55c1).

This driver library turns the materialised world tables and the
committed tier-2 compact artifact into the plain-dict inputs the pure
estimator in ``features.cold_start_prior`` consumes, and returns the
resulting per-key :class:`ColdStartPrior` records.

**M55c2 consumers.** The live wiring (task 144) adds:

- :func:`in_corpus_initial_ratings` / :func:`in_corpus_initial_ratings_soft`
  — the in-corpus D2 priors used by training, the bootstrap replicates
  and the promotion gate (soft wrapper policy below);
- :func:`starter_majority_region` and :func:`fixture_event_regions` —
  the live fixture-cold request region precedence (fixture event
  region first, then the starters' majority region, else the anchor
  fallback);
- :func:`write_cold_start_priors_artifact` and
  :func:`load_cold_start_priors` — the ``cold_start_priors.json``
  artifact written by ``drivers.build_cold_start_priors`` and read
  softly by the export.

**Live request rule.** A fixture page's effective feature key is
fixture-cold when it is absent from ``features.elo.ratings_as_of`` as
of the run's ``--as-of`` (no completed map before the cutoff, so it
would start at 1500). Its starters come from the pre-debut entry's
roster when one exists; with no roster the prior is the anchor
(``n_v = 0``). The in-corpus and fixture-cold key sets are disjoint by
construction and the live driver asserts it.

**Failure policy.** A prior problem must never fail a refresh, export,
trainer or gate. :func:`in_corpus_initial_ratings_soft` catches every
exception (broad catch is deliberate), logs a WARNING naming the
context and returns ``None`` so the caller runs flat; the export's
loader catches the artifact failures and runs flat; the live step is
optional in the pipeline.

**As-of contract.** For a key whose first completed side is dated
``t_k``, every prior input is dated strictly before ``t_k``:

- league Elo ``E_L(j, t_k)`` comes from ``features.elo.ratings_as_of``
  (strict ``<``) over the identity-keyed world tables, with no priors
  (the flat ledger);
- tier-2 Elo ``E_2(T, t_k)`` comes from the same replay over the
  tier-2 frames (a separate id namespace that never enters the league
  replay);
- league and tier-2 map dates and last-player appearances are filtered
  strictly ``< t_k`` here;
- a tier-2 team's region is the region of its latest compact match
  strictly before ``t_k``.

**Tier-2 frames (plan D5).** The compact artifact's matches have no
``status`` column, so :func:`tier2_elo_frames` adds
``status = "completed"``; its maps have no ``winner`` column, so a
``winner`` is derived from the round scores (team1 on a higher
score, else team2). Maps with a null or tied score are dropped and
counted.
"""

from __future__ import annotations

import json
import logging
import math
import numbers
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from drivers import audit_tier2_coverage as audit
from drivers import tier2_data
from features import cold_start_prior as csp
from features import elo
from utils import asof

logger = logging.getLogger(__name__)

# The world corpus warm-up boundary (plan D2): a feature key gets a
# prior iff its first completed side is dated on or after this string.
COLD_START_PRIOR_FROM = "2026-07-01"

# The 2025 Ascension compact event ids (Americas, EMEA, Pacific,
# China), read from the estimator's pre-registered parameters so there
# is one source of truth.
ASCENSION_2025_EVENT_IDS = csp.DEFAULT_PARAMS.ascension_2025_event_ids

# The four league regions (the non-"international" region values the
# world matches table carries; elo.team_league_regions returns them).
LEAGUE_REGIONS = frozenset(
    {"americas", "emea", "pacific", "china"}
)

# The cold_start_priors.json artifact schema version.
COLD_START_PRIORS_SCHEMA = 1

# Inclusive sane range for a prior value in Elo points. Live values sit
# around 1415-1519; an artifact entry outside this range is rejected as
# corrupt (task 156 A3), and the export's soft loader then runs flat.
PRIOR_MIN = 1000.0
PRIOR_MAX = 2000.0


@dataclass(frozen=True)
class PriorRequest:
    """One cold-start key that needs a prior, with its as-of inputs.

    Attributes:
        key: The feature key (identity-keyed team id).
        team_name: The team's display name at its first world side.
        as_of: The as-of cutoff (the timestamp of the key's first
            completed side).
        region: The key's static league region, or ``None`` when
            unknown.
        starters: The first-map roster player ids (possibly empty when
            the roster is unresolved).
    """

    key: str
    team_name: str
    as_of: pd.Timestamp
    region: str | None
    starters: tuple[str, ...]


def _date_strings(dates: pd.Series) -> pd.Series:
    """Parse a table date column through ``utils.asof``.

    Args:
        dates: The raw ISO date strings of a table.

    Returns:
        The parsed timestamp Series.

    Raises:
        ValueError: If any date is null, unparseable or
            timezone-aware (propagated from
            :func:`utils.asof.parse_date_column`).
    """
    return asof.parse_date_column(dates)


def tier2_elo_frames(
    compact: tier2_data.Tier2Compact,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Build league-Elo-compatible frames from the compact artifact.

    Adds ``status = "completed"`` to the compact matches and a
    ``winner`` column to the compact maps derived from the round
    scores (team1 id when ``team1_score > team2_score``, else team2
    id). Maps with a null or tied score are dropped and counted.

    Args:
        compact: The validated compact tier-2 artifact.

    Returns:
        A ``(matches_df, maps_df, dropped_maps)`` 3-tuple: the matches
        frame with ``status`` added, the maps frame restricted to
        finished non-tied maps with ``team1_id``, ``team2_id`` and
        ``winner`` added, and the count of dropped maps.

    Raises:
        KeyError: If a required compact column is missing (propagated
            from pandas column access).
    """
    matches = compact.matches.copy()
    matches["status"] = "completed"
    maps = compact.maps.copy()
    s1 = maps["team1_score"]
    s2 = maps["team2_score"]
    present = s1.notna() & s2.notna()
    tied = present & (s1 == s2)
    valid = present.to_numpy() & ~tied.to_numpy()
    dropped = int((~valid).sum())
    kept = maps.loc[valid].copy()
    team_lookup = matches[["match_id", "team1_id", "team2_id"]]
    kept = kept.merge(team_lookup, on="match_id", how="left")
    kept["winner"] = np.where(
        kept["team1_score"] > kept["team2_score"],
        kept["team1_id"].astype(object),
        kept["team2_id"].astype(object),
    )
    return matches, kept, dropped


def build_appearances(
    feature_matches: pd.DataFrame,
    pms: pd.DataFrame,
    compact: tier2_data.Tier2Compact,
) -> pd.DataFrame:
    """Build the combined league + tier-2 player appearances frame.

    Concatenates the league appearances from the identity-keyed world
    tables and the tier-2 appearances from the compact artifact using
    the audit helpers' canonical column set.

    Args:
        feature_matches: The identity-keyed world matches table.
        pms: The world ``player_map_stats`` table.
        compact: The validated compact tier-2 artifact.

    Returns:
        A ``pandas.DataFrame`` with
        ``drivers.audit_tier2_coverage.APPEARANCE_COLUMNS`` and parsed
        ``date`` values.

    Raises:
        ValueError: If a match date cannot be parsed (propagated from
            the audit helpers).
    """
    league = audit.league_appearances(feature_matches, pms)
    tier2 = audit.tier2_appearances(compact)
    return pd.concat([league, tier2], ignore_index=True)


def debut_requests(
    feature_matches: pd.DataFrame,
    pms: pd.DataFrame,
    prior_from: str | pd.Timestamp,
) -> list[PriorRequest]:
    """Build the D2 prior requests for the cold-start debut keys.

    Runs ``audit_tier2_coverage.find_backtest_teams`` on the
    identity-keyed matches table (so its ``team_id`` is the feature
    key) and keeps every key whose first completed side is on or after
    ``prior_from``. Starters are the first-map roster of the key's
    first match (lineup information, not a result).

    Args:
        feature_matches: The identity-keyed world matches table.
        pms: The world ``player_map_stats`` table.
        prior_from: Inclusive first-side cutoff (date string or
            timestamp).

    Returns:
        A list of :class:`PriorRequest`, sorted by first side date,
        first match id and key.

    Raises:
        ValueError: If a match date or ``prior_from`` cannot be parsed
            (propagated from ``utils.asof`` / the audit helper).
    """
    prior_ts = asof.parse_query_date(prior_from)
    regions = elo.team_league_regions(feature_matches)
    teams = audit.find_backtest_teams(feature_matches, pms, prior_ts)
    requests: list[PriorRequest] = []
    for team in teams:
        key = str(team["team_id"])
        requests.append(
            PriorRequest(
                key=key,
                team_name=str(team["team_name"]),
                as_of=team["before"],
                region=regions.get(key),
                starters=tuple(str(p) for p in team["starters"]),
            )
        )
    return requests


def cohort_keys(
    feature_matches: pd.DataFrame,
    compact: tier2_data.Tier2Compact,
    prior_from: str | pd.Timestamp,
    debut_keys: Iterable[str],
) -> tuple[str, ...]:
    """Select the 2025-Ascension cohort keys for ``Δ(t)``.

    A key qualifies statically when its page id (the key before any
    ``@``) appears as ``team1_id`` or ``team2_id`` in a compact match
    whose ``event_id`` is in
    :data:`ASCENSION_2025_EVENT_IDS`, its first completed world side
    is dated strictly before ``prior_from``, and it is not in
    ``debut_keys``.

    Args:
        feature_matches: The identity-keyed world matches table.
        compact: The validated compact tier-2 artifact.
        prior_from: The D2 debut cutoff (date string or timestamp).
        debut_keys: The D2 debut feature keys to exclude.

    Returns:
        A sorted tuple of qualifying feature keys.

    Raises:
        ValueError: If a match date or ``prior_from`` cannot be parsed
            (propagated from ``utils.asof``).
    """
    prior_ts = asof.parse_query_date(prior_from)
    excluded = {str(key) for key in debut_keys}
    ascension_pages: set[str] = set()
    event_ids = set(ASCENSION_2025_EVENT_IDS)
    for row in compact.matches.itertuples(index=False):
        if int(row.event_id) not in event_ids:
            continue
        for value in (row.team1_id, row.team2_id):
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            text = str(value).strip()
            if text:
                ascension_pages.add(text)
    dates = _date_strings(feature_matches["date"])
    first_date: dict[str, pd.Timestamp] = {}
    for date, t1, t2 in zip(
        dates.tolist(),
        feature_matches["team1_id"].tolist(),
        feature_matches["team2_id"].tolist(),
    ):
        for value in (t1, t2):
            if value is None:
                continue
            key = str(value)
            current = first_date.get(key)
            if current is None or date < current:
                first_date[key] = date
    selected: list[str] = []
    for key, first in first_date.items():
        if key in excluded:
            continue
        if first >= prior_ts:
            continue
        page_id = key.split("@", 1)[0]
        if page_id in ascension_pages:
            selected.append(key)
    return tuple(sorted(selected))


def initial_ratings_from(
    priors: Mapping[str, csp.ColdStartPrior],
) -> dict[str, float]:
    """Extract the ``initial_ratings`` mapping from computed priors.

    Args:
        priors: Mapping from feature key to its computed
            :class:`ColdStartPrior`.

    Returns:
        A dict mapping each feature key to its ``prior`` value in Elo
        points, ready for the ``initial_ratings`` keyword.

    Raises:
        Nothing.
    """
    return {
        str(key): float(prior.prior)
        for key, prior in priors.items()
    }


def _map_dates_by_key(
    matches: pd.DataFrame,
    maps: pd.DataFrame,
    parsed_match_dates: pd.Series,
    before: pd.Timestamp,
) -> dict[str, list[pd.Timestamp]]:
    """Group finished map dates per team id strictly before ``before``.

    Joins finished maps (``winner`` non-null) to their completed match
    rows and collects each map's match date for both sides. Only rows
    strictly before ``before`` are kept, so every returned date is
    already as-of clean.

    Args:
        matches: The matches table (needs ``match_id``, ``team1_id``,
            ``team2_id``, ``date``, ``status``).
        maps: The maps table (needs ``match_id`` and ``winner``).
        parsed_match_dates: The parsed ``date`` Series aligned to
            ``matches``.
        before: Exclusive upper bound on the map date.

    Returns:
        A dict mapping team id (``str``) to the list of that team's
        finished map dates strictly before ``before`` (in maps row
        order).

    Raises:
        KeyError: If a required column is missing (propagated from
            pandas column access).
    """
    completed = matches["status"] == "completed"
    finished = maps.loc[maps["winner"].notna(), ["match_id"]]
    join_frame = pd.DataFrame(
        {
            "match_id": matches["match_id"].to_numpy(),
            "team1_id": matches["team1_id"].to_numpy(),
            "team2_id": matches["team2_id"].to_numpy(),
            "date": parsed_match_dates.to_numpy(),
            "is_completed": completed.to_numpy(),
        }
    )
    joined = finished.merge(join_frame, on="match_id", how="inner")
    mask = joined["is_completed"].to_numpy(dtype=bool) & (
        joined["date"].to_numpy() < before.to_datetime64()
    )
    selected = joined.loc[mask]
    out: dict[str, list[pd.Timestamp]] = {}
    for date, team1, team2 in zip(
        selected["date"].tolist(),
        selected["team1_id"].tolist(),
        selected["team2_id"].tolist(),
    ):
        timestamp = pd.Timestamp(date)
        for value in (team1, team2):
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            out.setdefault(str(value), []).append(timestamp)
    return out


def _latest_tier2_regions(
    compact_matches: pd.DataFrame,
    parsed_dates: pd.Series,
    before: pd.Timestamp,
) -> dict[str, str]:
    """Map each tier-2 team to its latest-match region before ``before``.

    Args:
        compact_matches: The compact tier-2 matches table (needs
            ``match_id``, ``date``, ``region``, ``team1_id``,
            ``team2_id``).
        parsed_dates: Parsed ``date`` Series aligned to
            ``compact_matches``.
        before: Exclusive upper bound on the match date.

    Returns:
        A dict mapping tier-2 team id (``str``) to the region of its
        latest match dated strictly before ``before`` (ties on date
        broken by the lexicographically greatest match id).

    Raises:
        KeyError: If a required column is missing (propagated from
            pandas column access).
    """
    frame = pd.DataFrame(
        {
            "match_id": compact_matches["match_id"].astype(str).to_numpy(),
            "date": parsed_dates.to_numpy(),
            "region": compact_matches["region"].to_numpy(),
            "team1_id": compact_matches["team1_id"].to_numpy(),
            "team2_id": compact_matches["team2_id"].to_numpy(),
        }
    )
    frame = frame.loc[
        frame["date"].to_numpy() < before.to_datetime64()
    ]
    frame = frame.sort_values(
        ["date", "match_id"], kind="mergesort"
    )
    regions: dict[str, str] = {}
    for row in frame.itertuples(index=False):
        region = row.region
        if region is None or (
            isinstance(region, float) and np.isnan(region)
        ):
            continue
        for value in (row.team1_id, row.team2_id):
            if value is None or (
                isinstance(value, float) and np.isnan(value)
            ):
                continue
            regions[str(value)] = str(region)
    return regions


def compute_cold_start_priors(
    requests: Sequence[PriorRequest],
    feature_matches: pd.DataFrame,
    maps: pd.DataFrame,
    pms: pd.DataFrame,
    compact: tier2_data.Tier2Compact,
    params: csp.PriorParams = csp.DEFAULT_PARAMS,
    *,
    prior_from: str | pd.Timestamp = COLD_START_PRIOR_FROM,
) -> dict[str, csp.ColdStartPrior]:
    """Compute the cold-start prior for every requested key.

    Performs one flat league Elo replay and one flat tier-2 Elo replay
    per distinct request ``as_of`` (no priors: the estimator reads
    only the flat ledgers, which avoids recursion), assembles the
    as-of region means, cohort gap, region anchors, tier-2 references
    and each starter's last-team value, and combines them through
    :func:`features.cold_start_prior.combine_prior`.

    Args:
        requests: The cold-start requests from :func:`debut_requests`.
        feature_matches: The identity-keyed world matches table.
        maps: The world maps table.
        pms: The world ``player_map_stats`` table.
        compact: The validated compact tier-2 artifact.
        params: The estimator constants (defaults are the
            pre-registered values; exploratory arms pass an
            alternative :class:`PriorParams`).
        prior_from: The D2 debut cutoff used to select the Ascension
            cohort keys (default :data:`COLD_START_PRIOR_FROM`).

    Returns:
        A dict mapping each request key to its
        :class:`features.cold_start_prior.ColdStartPrior` (in request
        order).

    Raises:
        ValueError: If a date is unparseable or a table is malformed
            (propagated from ``utils.asof`` / ``features.elo``).
        KeyError: If a required column or table is missing
            (propagated from the loaders / Elo helpers).
    """
    if len(requests) == 0:
        return {}
    league_regions = elo.team_league_regions(feature_matches)
    appearances = build_appearances(feature_matches, pms, compact)
    tier2_matches, tier2_maps, _dropped = tier2_elo_frames(compact)
    league_parsed_dates = _date_strings(feature_matches["date"])
    tier2_parsed_dates = _date_strings(tier2_matches["date"])
    debut_keys = [request.key for request in requests]
    cohort = cohort_keys(
        feature_matches, compact, prior_from, debut_keys
    )
    league_cache: dict[pd.Timestamp, dict[str, float]] = {}
    tier2_cache: dict[pd.Timestamp, dict[str, float]] = {}
    region_cache: dict[pd.Timestamp, dict[str, str]] = {}
    strength_cache: dict[pd.Timestamp, dict[str, float]] = {}
    priors: dict[str, csp.ColdStartPrior] = {}
    for request in requests:
        as_of = pd.Timestamp(request.as_of)
        if as_of not in league_cache:
            league_cache[as_of] = elo.ratings_as_of(
                as_of, feature_matches, maps
            )
            tier2_cache[as_of] = elo.ratings_as_of(
                as_of, tier2_matches, tier2_maps
            )
            region_cache[as_of] = _latest_tier2_regions(
                tier2_matches, tier2_parsed_dates, as_of
            )
            if params.add_region_strength:
                strength_cache[as_of] = elo.region_strength_as_of(
                    as_of,
                    feature_matches,
                    maps,
                    tau_all=160.0,
                    tau_season=120.0,
                ).offsets
        league_ratings = league_cache[as_of]
        tier2_ratings = tier2_cache[as_of]
        league_map_dates = _map_dates_by_key(
            feature_matches, maps, league_parsed_dates, as_of
        )
        tier2_map_dates = _map_dates_by_key(
            tier2_matches, tier2_maps, tier2_parsed_dates, as_of
        )
        region_means = csp.region_league_means(
            league_ratings, league_regions, league_map_dates, as_of,
            params,
        )
        gap, _used = csp.cohort_gap(
            league_ratings,
            league_regions,
            league_map_dates,
            cohort,
            region_means,
            params,
        )
        anchors = csp.anchor_values(
            region_means, gap, strength_cache.get(as_of), params
        )
        tier2_regions = region_cache[as_of]
        tier2_references = csp.tier2_region_references(
            tier2_ratings, tier2_regions, tier2_map_dates, as_of, params
        )
        last_by_player = audit.last_appearances(
            appearances, list(request.starters), as_of
        )
        starter_values = []
        for player_id in request.starters:
            appearance = last_by_player.get(str(player_id))
            source = None if appearance is None else appearance["source"]
            team_id = None if appearance is None else appearance["team_id"]
            starter_values.append(
                csp.starter_value(
                    player_id,
                    None if source is None else str(source),
                    None if team_id is None else str(team_id),
                    league_ratings,
                    league_regions,
                    tier2_ratings,
                    tier2_regions,
                    tier2_references,
                    anchors,
                    params,
                )
            )
        region = request.region
        fallback = float(params.fallback_region_mean)
        region_mean = (
            fallback
            if region is None
            else float(region_means.get(region, fallback))
        )
        anchor = (
            fallback - gap
            if region is None
            else float(anchors.get(region, fallback - gap))
        )
        priors[request.key] = csp.combine_prior(
            request.key,
            as_of.isoformat(),
            region,
            region_mean,
            gap,
            anchor,
            starter_values,
            params,
        )
    return priors


def load_compact(tier2_dir: str | Path) -> tier2_data.Tier2Compact:
    """Load the compact tier-2 artifact from a directory.

    Thin wrapper over ``drivers.tier2_data.load_tier2_compact`` kept
    here so the backtest driver has a single import surface.

    Args:
        tier2_dir: The directory holding ``tier2_manifest.json`` and
            the three ``tier2_*.parquet`` files.

    Returns:
        The validated :class:`drivers.tier2_data.Tier2Compact`.

    Raises:
        FileNotFoundError: If the manifest is missing.
        Tier2ArtifactError: If the artifact fails validation
            (propagated from ``load_tier2_compact``).
    """
    return tier2_data.load_tier2_compact(Path(tier2_dir))


def in_corpus_initial_ratings(
    feature_matches: pd.DataFrame,
    maps: pd.DataFrame,
    pms: pd.DataFrame,
    compact_loader: Callable[[], tier2_data.Tier2Compact],
    *,
    prior_from: str | pd.Timestamp = COLD_START_PRIOR_FROM,
    params: csp.PriorParams = csp.DEFAULT_PARAMS,
) -> dict[str, float]:
    """Compute the in-corpus D2 cold-start priors as ``initial_ratings``.

    Calls :func:`debut_requests` first; when there are no D2 requests it
    returns ``{}`` **without calling** ``compact_loader``, so a corpus
    dated before the D2 cutoff never needs a tier-2 artifact. Otherwise
    it loads the compact artifact, computes the priors with
    :func:`compute_cold_start_priors` and returns
    :func:`initial_ratings_from`.

    Args:
        feature_matches: The identity-keyed world matches table.
        maps: The world maps table.
        pms: The world ``player_map_stats`` table.
        compact_loader: Zero-argument callable returning the validated
            compact tier-2 artifact (called at most once).
        prior_from: The D2 debut cutoff (default
            :data:`COLD_START_PRIOR_FROM`).
        params: The estimator constants (default
            ``features.cold_start_prior.DEFAULT_PARAMS``).

    Returns:
        A dict mapping each in-corpus debut feature key to its prior
        value in Elo points (empty when there are no D2 keys).

    Raises:
        ValueError: If a date is unparseable or a table is malformed
            (propagated from :func:`debut_requests` /
            :func:`compute_cold_start_priors`).
        Exception: Any exception raised by ``compact_loader``.
    """
    requests = debut_requests(feature_matches, pms, prior_from)
    if not requests:
        return {}
    compact = compact_loader()
    priors = compute_cold_start_priors(
        requests,
        feature_matches,
        maps,
        pms,
        compact,
        params,
        prior_from=prior_from,
    )
    return initial_ratings_from(priors)


def in_corpus_initial_ratings_soft(
    feature_matches: pd.DataFrame,
    maps: pd.DataFrame,
    pms: pd.DataFrame,
    tier2_dir: str | Path,
    *,
    context: str,
) -> dict[str, float] | None:
    """Load the tier-2 artifact and compute in-corpus priors fail-soft.

    The failure-policy wrapper used by training, the bootstrap
    replicates and the promotion gate. The catch is deliberately broad
    (``Exception``): the user's failure policy says a prior problem must
    never fail a refresh, trainer or gate, so any failure (missing
    tier-2 artifact, malformed table, estimator error) logs a WARNING
    naming ``context`` and returns ``None`` so the caller runs flat.

    Args:
        feature_matches: The identity-keyed world matches table.
        maps: The world maps table.
        pms: The world ``player_map_stats`` table.
        tier2_dir: The directory holding the compact tier-2 artifact.
        context: The caller label in the log lines (for example
            ``"train_model_form"``).

    Returns:
        The ``initial_ratings`` mapping on success (possibly empty), or
        ``None`` when any step failed (the flat default).

    Raises:
        Nothing; all exceptions are caught and logged.
    """
    try:
        mapping = in_corpus_initial_ratings(
            feature_matches,
            maps,
            pms,
            lambda: load_compact(tier2_dir),
        )
    except Exception as exc:  # noqa: BLE001 — failure policy D10
        logger.warning(
            "%s: cold-start priors unavailable (%s: %s); using the "
            "flat default",
            context,
            type(exc).__name__,
            exc,
        )
        return None
    logger.info(
        "%s: cold-start priors for %d in-corpus key(s)",
        context,
        len(mapping),
    )
    return mapping


def starter_majority_region(
    starters: Sequence[str],
    appearances: pd.DataFrame,
    league_regions: Mapping[str, str],
    tier2_regions: Mapping[str, str],
    as_of,
) -> str | None:
    """Return the most common last-team region among a team's starters.

    Looks up each starter's last appearance strictly before ``as_of``
    (``drivers.audit_tier2_coverage.last_appearances``) and maps its
    last team to a region: league teams through ``league_regions``,
    tier-2 teams through ``tier2_regions``. Ties go to the
    alphabetically first region; no valued region gives ``None``.

    Args:
        starters: The starter player ids.
        appearances: The combined league + tier-2 appearances frame
            from :func:`build_appearances`.
        league_regions: Feature key -> static league region.
        tier2_regions: Tier-2 team id -> latest-match region before
            ``as_of`` (from ``_latest_tier2_regions``).
        as_of: The as-of cutoff (parsed timestamp; strict ``<``).

    Returns:
        The majority region string, or ``None`` when no starter's last
        team maps to a region.

    Raises:
        ValueError: If a date is unparseable (propagated from the
            audit helper).
    """
    last_by_player = audit.last_appearances(
        appearances, list(starters), as_of
    )
    counts: dict[str, int] = {}
    for player_id in starters:
        appearance = last_by_player.get(str(player_id))
        if appearance is None:
            continue
        source = appearance.get("source")
        team_id = appearance.get("team_id")
        if team_id is None:
            continue
        if source == "league":
            region = league_regions.get(str(team_id))
        elif source == "tier2":
            region = tier2_regions.get(str(team_id))
        else:
            region = None
        if region is None:
            continue
        counts[region] = counts.get(region, 0) + 1
    if not counts:
        return None
    return min(
        counts.items(), key=lambda item: (-item[1], item[0])
    )[0]


def fixture_event_regions(
    tracked_events_path: str | Path,
) -> dict[str, str]:
    """Read tracked event name -> league region from the registry.

    Maps a casefolded, stripped event ``name`` to ``region``, keeping
    only the four league regions (``LEAGUE_REGIONS``). A missing,
    unreadable or malformed file logs a WARNING and returns ``{}``.

    Args:
        tracked_events_path: Path to ``tracked_events.json`` (a JSON
            object with an ``events`` list of entries carrying ``name``
            and ``region``).

    Returns:
        A dict mapping casefolded stripped event name to league region
        (empty on any read/parse failure).

    Raises:
        Nothing; failures are caught and logged as WARNING.
    """
    try:
        raw = json.loads(
            Path(tracked_events_path).read_text(encoding="utf-8")
        )
        events = raw.get("events") if isinstance(raw, dict) else None
        if not isinstance(events, list):
            raise ValueError(  # noqa: TRY004 — schema contract
                "tracked events file has no 'events' list"
            )
        regions: dict[str, str] = {}
        for entry in events:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            region = entry.get("region")
            if not isinstance(name, str) or not isinstance(region, str):
                continue
            region_key = region.strip().casefold()
            if region_key not in LEAGUE_REGIONS:
                continue
            regions[name.strip().casefold()] = region_key
        return regions
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        logger.warning(
            "could not read tracked events file %s (%s); fixture "
            "events will not supply a region",
            tracked_events_path,
            exc,
        )
        return {}


def write_cold_start_priors_artifact(
    path: str | Path, payload: Mapping
) -> None:
    """Write the cold-start priors artifact atomically.

    Serializes with ``json.dumps(payload, indent=2, sort_keys=True) +
    "\n"``, writes to a temp file in the same directory, fsyncs and
    ``os.replace``s onto the target with ``finally`` cleanup.

    Args:
        path: The destination artifact path; its parent directory is
            created when missing.
        payload: The artifact dict to write.

    Returns:
        Nothing.

    Raises:
        TypeError: If ``payload`` is not JSON-serializable.
        OSError: If the directory/temp file cannot be created or the
            ``os.replace`` fails.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd = None
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = None
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if fd is not None:
            os.close(fd)
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass


@dataclass(frozen=True)
class LoadedColdStartPriors:
    """The validated ``cold_start_priors.json`` artifact contents.

    Attributes:
        mapping: Feature key -> prior value in Elo points.
        dataset_version: The dataset version the artifact was built for.
        dataset_max_date: The ISO date of the artifact's dataset max
            feature-match date.
        entries: The raw entry dicts, in file order.
    """

    mapping: dict[str, float]
    dataset_version: str
    dataset_max_date: str | None
    entries: tuple[dict, ...]


def load_cold_start_priors(
    path: str | Path,
) -> LoadedColdStartPriors:
    """Load and strictly validate a cold-start priors artifact.

    Rejects (``ValueError``): a missing or non-object root, a
    ``schema_version`` other than 1, a non-list ``entries``, a
    non-object entry, an empty or non-string key, a duplicate key, a
    non-real/bool/non-finite ``prior``, a finite ``prior`` outside the
    inclusive range ``[PRIOR_MIN, PRIOR_MAX]``, or a missing
    ``dataset_version`` / ``dataset_max_date``.

    Args:
        path: The artifact path.

    Returns:
        The validated :class:`LoadedColdStartPriors`.

    Raises:
        FileNotFoundError: If the artifact file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
        ValueError: If the document fails schema validation.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(  # noqa: TRY004 — schema contract
            f"{path}: cold-start priors artifact must be a JSON object"
        )
    schema = raw.get("schema_version")
    if isinstance(schema, bool) or schema != COLD_START_PRIORS_SCHEMA:
        raise ValueError(
            f"{path}: schema_version must be "
            f"{COLD_START_PRIORS_SCHEMA}, got {schema!r}"
        )
    if "dataset_version" not in raw:
        raise ValueError(f"{path}: missing 'dataset_version'")
    if "dataset_max_date" not in raw:
        raise ValueError(f"{path}: missing 'dataset_max_date'")
    dataset_version = raw["dataset_version"]
    if not isinstance(dataset_version, str):
        raise ValueError(  # noqa: TRY004 — schema contract
            f"{path}: dataset_version must be a string, got "
            f"{dataset_version!r}"
        )
    dataset_max_date = raw["dataset_max_date"]
    if dataset_max_date is not None and not isinstance(
        dataset_max_date, str
    ):
        raise ValueError(
            f"{path}: dataset_max_date must be a string or null, got "
            f"{dataset_max_date!r}"
        )
    entries = raw.get("entries")
    if not isinstance(entries, list):
        raise ValueError(  # noqa: TRY004 — schema contract
            f"{path}: 'entries' must be a list, got "
            f"{type(entries).__name__}"
        )
    mapping: dict[str, float] = {}
    raw_entries: list[dict] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(  # noqa: TRY004 — schema contract
                f"{path}: entry {index} must be a JSON object"
            )
        key = entry.get("key")
        if not isinstance(key, str) or not key:
            raise ValueError(
                f"{path}: entry {index} has an empty or non-string key"
            )
        if key in mapping:
            raise ValueError(
                f"{path}: duplicate key {key!r}"
            )
        prior = entry.get("prior")
        if (
            prior is None
            or isinstance(prior, bool)
            or not isinstance(prior, numbers.Real)
        ):
            raise ValueError(
                f"{path}: entry {key!r} prior must be a finite real "
                f"number, got {prior!r}"
            )
        value = float(prior)
        if not math.isfinite(value):
            raise ValueError(
                f"{path}: entry {key!r} prior must be finite, got "
                f"{prior!r}"
            )
        if not (PRIOR_MIN <= value <= PRIOR_MAX):
            raise ValueError(
                f"{path}: entry {key!r} prior {value!r} is outside "
                f"[{PRIOR_MIN}, {PRIOR_MAX}]"
            )
        mapping[key] = value
        raw_entries.append(entry)
    return LoadedColdStartPriors(
        mapping=mapping,
        dataset_version=dataset_version,
        dataset_max_date=dataset_max_date,
        entries=tuple(raw_entries),
    )
