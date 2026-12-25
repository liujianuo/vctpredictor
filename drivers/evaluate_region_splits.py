"""Region-split evaluation driver (roadmap M49).

Scores named model configurations on a multi-region corpus with an
expanding weekly as-of evaluation across 2026, reports map-level and
known-veto series-level metrics on the within-region, cross-region and
international splits, and applies the pre-registered region-offset
prior-SD decision rule.

Design
------
- Windows are ``[eval_start + k*refit_days, eval_start +
  (k+1)*refit_days)`` built by
  ``evaluation.region_splits.build_windows`` (default start
  ``2026-04-13``, weekly).
- Each config's feature matrix is built once over all feature rows
  (played maps plus unplayed known-veto maps) and reused by every
  window and every OOF fold.
- Every window fits the production map recipe: unweighted
  ``ordinal_logit.fit`` plus an out-of-fold temperature, and reports
  both the ``ordinal`` and ``temperature`` probability arms.
- Known-veto series are scored from the valid veto sequence's pick
  maps then decider, with unplayed sequence positions added as
  ``is_played=False`` feature rows.
- Split tags (``event_kind`` and ``pair_kind``) and the subset
  definitions live in ``evaluation.region_splits``; a league row
  tagged ``cross`` raises ``ValueError``.
- The paired match-level bootstrap compares every config against the
  baseline SD config plus the baseline minus ``sd0``.

Exit codes
----------
- ``0`` on success (a one-line summary is logged).
- Any hard failure raises and propagates (drivers doctrine): missing
  tables, invalid flags, an invalid report path, a league cross row,
  a bad feature-matrix shape, or any downstream feature/model/metric
  error.

Report
------
The JSON report is written to
``<output_dir>/<version>/region_split_evaluation_report.json`` unless
``--report-path`` is given (which must not end in ``_model.json``: this
driver writes no model artifacts).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from drivers import evaluate
from evaluation import harness, region_splits
from features import (
    cold_impute,
    elo,
    map_win_rate,
    player_form,
    roster_churn,
)
from models import _shared
from utils import asof, series_paths, splits

logger = logging.getLogger(__name__)

# The default lambda-diagnostic SD and lambda grids (D8).
_DIAGNOSTIC_SDS = (0.0, 50.0, 200.0)
_DIAGNOSTIC_LAMBDAS = (0.3, 0.1)

# Reason labels for known-veto series exclusions (D5).
_EXCLUSION_REASONS = (
    "no_veto",
    "sequence_length",
    "map_mismatch",
    "score",
)

# Caveats recorded in every report.
_CAVEATS = (
    (
        "No Kickoff event is in the corpus, so Masters Santiago (the "
        "first event) cannot be evaluated."
    ),
    "M45, M43.5, M46 and M46.5 were not built for this harness.",
    (
        "Known-veto series scores are optimistic compared with "
        "production because the real maps are known; the full veto "
        "chain is deferred to M50b or later."
    ),
    (
        "There is no untouched 2026 holdout once the SD is selected on "
        "all of 2026; 2027 events are the true out-of-sample test."
    ),
    (
        "team_league_regions uses each team's 2026 league region from "
        "the whole table (static membership)."
    ),
    (
        "M48 arm selection uses all 2026 eval weeks; 2027 events are "
        "the true out-of-sample test."
    ),
    (
        "Region strength theta estimates the top-team (qualified) gap "
        "after conditioning on as-of Elo; applying it to non-qualified "
        "teams is an extrapolation (selection effect)."
    ),
    (
        "Season = calendar year; world2026 has one season, so "
        "region-season equals region-all-time here."
    ),
    (
        "M48b residual inputs score each past map against the as-of "
        "Elo + region-strength expectation (tau 160/120); ACS/rating "
        "form, attack-side and first-blood inputs remain raw."
    ),
    (
        "M48b arms are selected on the same 2026 eval weeks already "
        "used to select M48 (sequential selection); 2027 events are "
        "the true out-of-sample test."
    ),
    (
        "M48c cross temperature is fitted on OOF cross rows only; "
        "Santiago is in the warm-up block from window 2, so London "
        "windows rely mostly on the prior (0/9/28 OOF cross rows) and "
        "Champions windows on London plus earlier Champions rows."
    ),
    (
        "M48c arms are selected on the same 2026 eval weeks already "
        "used for M48/M48b (sequential selection); 2027 events are "
        "the true out-of-sample test."
    ),
    (
        "region_strength_diff is zero on same-region rows, so arm (b) "
        "is feature-specific L2, not a new interaction column; wider "
        "tau was not run because z-scoring makes theta's overall "
        "scale irrelevant."
    ),
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the evaluate_region_splits.py command line.

    Args:
        argv: The argument list to parse; ``None`` (default) uses
            ``sys.argv[1:]``. Passed explicitly so tests can exercise
            the flags without touching ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (str, default
        ``"world2026"``), ``output_dir`` (str, default ``"data"``),
        ``eval_start`` (str, default ``"2026-04-13"``), ``eval_end``
        (str or ``None``), ``refit_days`` (int, default 7), ``sd_grid``
        (str, default ``"0,12.5,25,50,100,200,400"``), ``baseline_sd``
        (float, default 50.0), ``lambda_diagnostic`` (bool),
        ``no_series`` (bool), ``max_windows`` (int or ``None``),
        ``bootstrap_draws`` (int, default 2000), ``seed`` (int,
        default 0), ``report_path`` (str or ``None``), ``m48`` (bool),
        ``m48_arms`` (str, default the four M48 arms), ``m48b`` (bool),
        ``m48b_arms`` (str, default the three M48b arms), ``m48c``
        (bool), ``m48c_arms`` (str, default the four M48c arms),
        ``watch_matches`` (str, default ``"753454"``) and
        ``dump_predictions`` (str or ``None``).

    Raises:
        SystemExit: On invalid argparse input (unknown flag,
            non-numeric ``--sd-grid``/``--baseline-sd``, a baseline SD
            absent from the SD grid, non-integer numeric flags,
            ``--report-path`` ending in ``_model.json``, or an unknown
            ``--m48-arms``/``--m48b-arms``/``--m48c-arms`` arm).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run the M49 region-split evaluation harness and write a "
            "JSON report."
        )
    )
    parser.add_argument(
        "--version",
        default="world2026",
        help="input subdirectory name under --output-dir "
        "(default: world2026)",
    )
    parser.add_argument(
        "--output-dir",
        default="data",
        help="parent directory the version subdirectory lives under "
        "(default: data)",
    )
    parser.add_argument(
        "--eval-start",
        default=region_splits.DEFAULT_EVAL_START,
        help="first window start date (default: 2026-04-13)",
    )
    parser.add_argument(
        "--eval-end",
        default=None,
        help="optional exclusive upper bound date on the windows",
    )
    parser.add_argument(
        "--refit-days",
        type=int,
        default=region_splits.DEFAULT_REFIT_DAYS,
        help="window length in days (default: 7)",
    )
    parser.add_argument(
        "--sd-grid",
        default="0,12.5,25,50,100,200,400",
        help="comma-separated prior-SD grid (default: "
        "0,12.5,25,50,100,200,400)",
    )
    parser.add_argument(
        "--baseline-sd",
        type=float,
        default=50.0,
        help="baseline prior SD (default: 50.0)",
    )
    parser.add_argument(
        "--lambda-diagnostic",
        action="store_true",
        help="also run the SD x l2_lambda diagnostic configs",
    )
    parser.add_argument(
        "--no-series",
        action="store_true",
        help="skip the known-veto series evaluation",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="keep only the first N windows (for smoke runs)",
    )
    parser.add_argument(
        "--bootstrap-draws",
        type=int,
        default=2000,
        help="bootstrap draw count (default: 2000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="bootstrap RNG seed (default: 0)",
    )
    parser.add_argument(
        "--report-path",
        default=None,
        help=(
            "output JSON report path (default: "
            "<output-dir>/<version>/region_split_evaluation_report.json; "
            "must not end in _model.json)"
        ),
    )
    parser.add_argument(
        "--m48",
        action="store_true",
        help="also run the M48 region-strength feature arms",
    )
    parser.add_argument(
        "--m48-arms",
        default="m48_sep,m48_both,m48_sep_wide,m48_sep_x",
        help=(
            "comma-separated M48 arms to append when --m48 is set "
            "(default: m48_sep,m48_both,m48_sep_wide,m48_sep_x)"
        ),
    )
    parser.add_argument(
        "--m48b",
        action="store_true",
        help=(
            "also run the M48b opponent-adjusted feature arms "
            "(auto-adds m48_sep_wide as baseline if absent)"
        ),
    )
    parser.add_argument(
        "--m48b-arms",
        default="m48b_resid,m48b_resid_form,m48b_resid_both",
        help=(
            "comma-separated M48b arms to append when --m48b is set "
            "(default: m48b_resid,m48b_resid_form,m48b_resid_both)"
        ),
    )
    parser.add_argument(
        "--m48c",
        action="store_true",
        help=(
            "also run the M48c cross-region scale-correction arms "
            "(auto-adds m48_sep_wide as baseline if absent)"
        ),
    )
    parser.add_argument(
        "--m48c-arms",
        default="m48c_xtemp,m48c_rsw,m48c_rsw_xtemp,m48c_lam03",
        help=(
            "comma-separated M48c arms to append when --m48c is set "
            "(default: m48c_xtemp,m48c_rsw,m48c_rsw_xtemp,m48c_lam03)"
        ),
    )
    parser.add_argument(
        "--watch-matches",
        default="753454",
        help=(
            "comma-separated match ids for the per-map watch table "
            "(default: 753454)"
        ),
    )
    parser.add_argument(
        "--dump-predictions",
        default=None,
        help=(
            "directory to write per-config map and series prediction "
            "CSVs into (default: no dump; must not resolve inside "
            "data/v1)"
        ),
    )
    args = parser.parse_args(argv)
    try:
        grid = _parse_sd_grid(args.sd_grid)
    except ValueError as exc:
        parser.error(str(exc))
    if not any(
        abs(float(args.baseline_sd) - sd) <= 1e-12 for sd in grid
    ):
        parser.error(
            f"--baseline-sd {args.baseline_sd} is not in --sd-grid "
            f"{args.sd_grid!r}"
        )
    if args.max_windows is not None and args.max_windows < 1:
        parser.error("--max-windows must be at least 1")
    if args.report_path is not None and Path(
        args.report_path
    ).name.endswith("_model.json"):
        parser.error(
            "--report-path must not end in '_model.json' (this "
            "driver writes no model artifacts)"
        )
    try:
        _parse_m48_arms(args.m48_arms)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        _parse_m48b_arms(args.m48b_arms)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        _parse_m48c_arms(args.m48c_arms)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def _parse_sd_grid(text: str) -> tuple[float, ...]:
    """Parse a comma-separated prior-SD grid string.

    Args:
        text: The raw comma-separated string (e.g.
            ``"0,12.5,50"``).

    Returns:
        A tuple of floats in the given order.

    Raises:
        ValueError: If the string is empty or any item is not a finite
            number.
    """
    parts = [part.strip() for part in text.split(",")]
    if not parts or any(part == "" for part in parts):
        raise ValueError("--sd-grid must be a comma-separated number list")
    values: list[float] = []
    for part in parts:
        try:
            value = float(part)
        except ValueError as exc:
            raise ValueError(
                f"--sd-grid item {part!r} is not a number"
            ) from exc
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                f"--sd-grid item {part!r} must be finite and >= 0"
            )
        values.append(value)
    return tuple(values)


def _parse_m48_arms(text: str) -> tuple[str, ...]:
    """Parse and validate a comma-separated M48 arm list.

    Args:
        text: The raw comma-separated arm names (for example
            ``"m48_sep,m48_both"``).

    Returns:
        A tuple of arm names in the given order, each a key of
        ``models._shared.M48_FEATURE_SPECS``.

    Raises:
        ValueError: If the string is empty, has an empty item, or names
            an arm not present in
            ``models._shared.M48_FEATURE_SPECS``.
    """
    parts = [part.strip() for part in text.split(",")]
    if not parts or any(part == "" for part in parts):
        raise ValueError(
            "--m48-arms must be a comma-separated arm list"
        )
    unknown = [
        part for part in parts if part not in _shared.M48_FEATURE_SPECS
    ]
    if unknown:
        raise ValueError(
            "unknown --m48-arms item(s): " + ", ".join(unknown)
        )
    return tuple(parts)


def _parse_m48b_arms(text: str) -> tuple[str, ...]:
    """Parse and validate a comma-separated M48b arm list.

    Args:
        text: The raw comma-separated arm names (for example
            ``"m48b_resid,m48b_resid_form"``).

    Returns:
        A tuple of arm names in the given order, each a key of
        ``models._shared.M48B_FEATURE_SPECS``.

    Raises:
        ValueError: If the string is empty, has an empty item, or names
            an arm not present in
            ``models._shared.M48B_FEATURE_SPECS``.
    """
    parts = [part.strip() for part in text.split(",")]
    if not parts or any(part == "" for part in parts):
        raise ValueError(
            "--m48b-arms must be a comma-separated arm list"
        )
    unknown = [
        part
        for part in parts
        if part not in _shared.M48B_FEATURE_SPECS
    ]
    if unknown:
        raise ValueError(
            "unknown --m48b-arms item(s): " + ", ".join(unknown)
        )
    return tuple(parts)


def _parse_m48c_arms(text: str) -> tuple[str, ...]:
    """Parse and validate a comma-separated M48c arm list.

    Args:
        text: The raw comma-separated arm names (for example
            ``"m48c_xtemp,m48c_rsw"``).

    Returns:
        A tuple of arm names in the given order, each a key of
        ``models._shared.MODEL_FORM_SPECS`` other than
        ``"m48_sep_wide"`` (the fixed baseline).

    Raises:
        ValueError: If the string is empty, has an empty item, or names
            an arm that is not a non-baseline key of
            ``models._shared.MODEL_FORM_SPECS``.
    """
    parts = [part.strip() for part in text.split(",")]
    if not parts or any(part == "" for part in parts):
        raise ValueError(
            "--m48c-arms must be a comma-separated arm list"
        )
    unknown = [
        part
        for part in parts
        if part not in _shared.MODEL_FORM_SPECS
        or part == "m48_sep_wide"
    ]
    if unknown:
        raise ValueError(
            "unknown --m48c-arms item(s): " + ", ".join(unknown)
        )
    return tuple(parts)


def load_tables(
    output_dir: Path, version: str
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load the five materialised tables the evaluation needs.

    Uses the same loaders as ``drivers.evaluate``, including the
    identity-re-keyed matches table the feature builders require.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under.
        version: The dataset version subdirectory name.

    Returns:
        A ``(matches_df, maps_df, labels_df, player_map_stats_df,
        veto_df)`` 5-tuple.

    Raises:
        FileNotFoundError: If any table is missing (propagated from
            the ``drivers.evaluate`` loaders).
        ValueError / KeyError: On a stale or malformed identity table
            or a missing table column (propagated).
    """
    matches_df = evaluate.load_feature_matches_table(output_dir, version)
    maps_df = evaluate.load_maps_table(output_dir, version)
    labels_df = evaluate.load_labels_table(output_dir, version)
    pms_df = evaluate.load_player_map_stats_table(output_dir, version)
    veto_df = evaluate.load_veto_actions_table(output_dir, version)
    return matches_df, maps_df, labels_df, pms_df, veto_df


def _parse_best_of(best_of: str) -> int:
    """Parse a ``"Bo<N>"`` string into a positive odd map count.

    Args:
        best_of: The series-length string (e.g. ``"Bo3"``).

    Returns:
        The map count as an ``int``.

    Raises:
        ValueError: If the string is not of the form ``"Bo<N>"`` with
            ``N`` a positive odd integer.
    """
    if not isinstance(best_of, str) or not best_of.startswith("Bo"):
        raise ValueError(f"invalid best_of value {best_of!r}")
    digits = best_of[2:]
    if not digits.isdigit():
        raise ValueError(f"invalid best_of value {best_of!r}")
    value = int(digits)
    if value < 1 or value % 2 == 0:
        raise ValueError(
            f"best_of must be a positive odd map count, got {best_of!r}"
        )
    return value


def _match_metadata(
    matches_df: pd.DataFrame,
) -> tuple[dict[object, str], dict[object, str]]:
    """Build per-match event-name and event-kind lookup dicts.

    Args:
        matches_df: The materialised matches table (needs
            ``match_id``, ``event_name`` and optionally ``region``).

    Returns:
        An ``(event_by_match, event_kind_by_match)`` pair of dicts
        keyed by ``match_id``; event kind is ``"international"`` when
        the match ``region`` equals ``"international"``, else
        ``"league"``.

    Raises:
        KeyError: If ``match_id`` or ``event_name`` is missing.
    """
    has_region = "region" in matches_df.columns
    event_by_match: dict[object, str] = {}
    kind_by_match: dict[object, str] = {}
    for row in matches_df.itertuples(index=False):
        event_by_match[row.match_id] = row.event_name
        region = row.region if has_region else None
        if has_region and not pd.isna(region) and (
            region == "international"
        ):
            kind_by_match[row.match_id] = "international"
        else:
            kind_by_match[row.match_id] = "league"
    return event_by_match, kind_by_match


def _empty_exclusions() -> dict:
    """Return the zeroed series-exclusion structure.

    Args:
        Nothing.

    Returns:
        A dict mapping each reason in :data:`_EXCLUSION_REASONS` to
        ``{"count": 0, "match_ids": []}``.

    Raises:
        Nothing.
    """
    return {
        reason: {"count": 0, "match_ids": []}
        for reason in _EXCLUSION_REASONS
    }


def build_feature_rows(
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    veto_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Assemble map feature rows and known-veto series rows (D5/D6).

    Played rows come from ``evaluation.harness.build_held_out_maps``
    with a synthetic all-``"train"`` splits frame, then each row is
    tagged with ``is_played=True``, ``event_name``, ``event_kind`` and
    ``pair_kind``. Every match is checked against its veto rows: the
    sequence is the ``pick`` rows in ``step_index`` order followed by
    the single decider; its length must equal ``best_of``, the played
    map names (ordered by ``map_index``) must equal its prefix, and
    the series score must be a legal terminal scoreline with
    ``n_played == team1_score + team2_score``. Valid matches yield a
    series row and unplayed sequence positions become feature rows
    with ``is_played=False``, ``map_index`` equal to the sequence
    position and ``outcome_ordinal = -1``. Invalid matches are
    excluded from series only (their played rows remain) and counted
    by reason.

    Args:
        matches_df: The materialised matches table.
        maps_df: The materialised maps table.
        labels_df: The materialised labels table.
        veto_df: The materialised veto_actions table (needs
            ``match_id``, ``step_index``, ``action`` and ``map_name``).

    Returns:
        A ``(feature_rows, series_rows, exclusions)`` 3-tuple.
        ``feature_rows`` has :data:`FEATURE_ROW_COLUMNS`,
        ``series_rows`` has :data:`SERIES_ROW_COLUMNS`, and
        ``exclusions`` maps each reason to ``{"count", "match_ids"}``.

    Raises:
        ValueError: If any league row is tagged ``cross``; if a
            ``best_of`` value is malformed; or if the played-map
            table is empty (propagated from the harness).
        KeyError: If a required table column is missing (propagated
            from the harness or pandas).
    """
    split_rows = matches_df[["match_id", "date"]].copy()
    split_rows["split"] = "train"
    split_rows = split_rows[list(splits.SPLITS_COLUMNS)].astype(
        splits.SPLITS_DTYPES
    )
    played = harness.build_held_out_maps(
        matches_df, maps_df, labels_df, split_rows, split="train"
    )
    event_by_match, kind_by_match = _match_metadata(matches_df)
    pair_regions = elo.team_league_regions(matches_df)
    played = played.copy()
    played["is_played"] = True
    played["event_name"] = played["match_id"].map(event_by_match)
    played["event_kind"] = played["match_id"].map(kind_by_match)
    played["pair_kind"] = region_splits.tag_pair_kind(
        played["team1_id"], played["team2_id"], pair_regions
    )
    league_cross = (
        (played["event_kind"] == "league")
        & (played["pair_kind"] == "cross")
    )
    if bool(league_cross.any()):
        offending = played.loc[
            league_cross, "match_id"
        ].unique().tolist()
        raise ValueError(
            "league row tagged cross (D6 invariant violated) for "
            f"match ids {offending[:5]}"
        )
    info: dict[object, object] = {}
    for row in matches_df.itertuples(index=False):
        info[row.match_id] = row
    veto_groups: dict[object, pd.DataFrame] = {}
    if len(veto_df) > 0:
        for match_id, group in veto_df.groupby("match_id", sort=False):
            veto_groups[match_id] = group
    exclusions = _empty_exclusions()
    series_rows: list[dict] = []
    unplayed_rows: list[dict] = []
    for match_id, group in played.groupby("match_id", sort=False):
        group = group.sort_values("map_index")
        played_names = group["map_name"].tolist()
        n_played = len(played_names)
        match_row = info[match_id]
        best_of_int = _parse_best_of(match_row.best_of)
        veto_group = veto_groups.get(match_id)
        if veto_group is None or len(veto_group) == 0:
            _record_exclusion(exclusions, "no_veto", match_id)
            continue
        picks = (
            veto_group.loc[veto_group["action"] == "pick"]
            .sort_values("step_index")["map_name"]
            .tolist()
        )
        deciders = veto_group.loc[
            veto_group["action"] == "decider", "map_name"
        ].tolist()
        if len(deciders) == 0:
            _record_exclusion(exclusions, "no_veto", match_id)
            continue
        if len(deciders) > 1:
            _record_exclusion(exclusions, "sequence_length", match_id)
            continue
        sequence = picks + [deciders[0]]
        if len(sequence) != best_of_int:
            _record_exclusion(exclusions, "sequence_length", match_id)
            continue
        if played_names != sequence[:n_played]:
            _record_exclusion(exclusions, "map_mismatch", match_id)
            continue
        raw_t1 = match_row.team1_score
        raw_t2 = match_row.team2_score
        if pd.isna(raw_t1) or pd.isna(raw_t2):
            _record_exclusion(exclusions, "score", match_id)
            continue
        score1 = int(raw_t1)
        score2 = int(raw_t2)
        order = series_paths.series_outcome_order(best_of_int)
        if (score1, score2) not in order or n_played != (
            score1 + score2
        ):
            _record_exclusion(exclusions, "score", match_id)
            continue
        true_index = order.index((score1, score2))
        series_rows.append(
            {
                "match_id": match_id,
                "date": match_row.date,
                "best_of": best_of_int,
                "true_index": int(true_index),
                "event_name": event_by_match[match_id],
                "event_kind": kind_by_match[match_id],
                "pair_kind": group["pair_kind"].iloc[0],
            }
        )
        for position in range(n_played, best_of_int):
            unplayed_rows.append(
                {
                    "match_id": match_id,
                    "map_index": int(position),
                    "date": match_row.date,
                    "team1_id": match_row.team1_id,
                    "team2_id": match_row.team2_id,
                    "map_name": sequence[position],
                    "outcome_ordinal": -1,
                    "is_played": False,
                    "event_name": event_by_match[match_id],
                    "event_kind": kind_by_match[match_id],
                    "pair_kind": group["pair_kind"].iloc[0],
                }
            )
    unplayed_df = pd.DataFrame(
        unplayed_rows, columns=list(region_splits.FEATURE_ROW_COLUMNS)
    )
    played_out = played[list(region_splits.FEATURE_ROW_COLUMNS)]
    feature_rows = pd.concat(
        [played_out, unplayed_df], ignore_index=True
    )
    feature_rows["map_index"] = feature_rows["map_index"].astype(int)
    feature_rows["outcome_ordinal"] = feature_rows[
        "outcome_ordinal"
    ].astype(int)
    feature_rows["is_played"] = feature_rows["is_played"].astype(bool)
    series_out = pd.DataFrame(
        series_rows, columns=list(region_splits.SERIES_ROW_COLUMNS)
    )
    league_cross_final = (
        (feature_rows["event_kind"] == "league")
        & (feature_rows["pair_kind"] == "cross")
    )
    if bool(league_cross_final.any()):
        offending = feature_rows.loc[
            league_cross_final, "match_id"
        ].unique().tolist()
        raise ValueError(
            "league row tagged cross (D6 invariant violated) for "
            f"match ids {offending[:5]}"
        )
    return feature_rows, series_out, exclusions


def _record_exclusion(
    exclusions: dict, reason: str, match_id: object
) -> None:
    """Increment one exclusion bucket and append the match id.

    Args:
        exclusions: The exclusion dict built by
            :func:`_empty_exclusions`; mutated in place.
        reason: One of :data:`_EXCLUSION_REASONS`.
        match_id: The excluded match id.

    Returns:
        Nothing.

    Raises:
        KeyError: If ``reason`` is not a known exclusion reason.
    """
    bucket = exclusions[reason]
    bucket["count"] = int(bucket["count"]) + 1
    bucket["match_ids"].append(match_id)


def config_name(sd: float, l2_lambda: float = 1.0) -> str:
    """Return the canonical config name for one SD/lambda pair.

    Args:
        sd: The region-offset prior SD.
        l2_lambda: The L2 regularization strength (default 1.0).

    Returns:
        ``f"sd{sd:g}"`` when ``l2_lambda == 1.0``, else
        ``f"sd{sd:g}_l{l2_lambda:g}"``.

    Raises:
        Nothing.
    """
    base = f"sd{float(sd):g}"
    if float(l2_lambda) == 1.0:
        return base
    return f"{base}_l{float(l2_lambda):g}"


def make_sd_config(
    sd: float,
    l2_lambda: float,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    pms_df: pd.DataFrame,
) -> region_splits.ModelConfig:
    """Build the prior-SD model configuration preset.

    M48 and M48b add their own presets next to this one (a feature
    function plus a name) without changing the harness.

    Args:
        sd: The region-offset prior SD passed to
            ``models._shared.build_feature_matrix``.
        l2_lambda: The L2 regularization strength.
        matches_df: The materialised matches table.
        maps_df: The materialised maps table.
        pms_df: The materialised player_map_stats table.

    Returns:
        A :class:`evaluation.region_splits.ModelConfig` whose
        ``feature_fn`` calls the batched
        ``build_feature_matrix(..., region_offset_prior_sd=sd)`` and
        whose ``meta`` records both hyperparameters.

    Raises:
        Nothing directly; feature_fn propagates
        ``build_feature_matrix``'s errors when called.
    """

    def feature_fn(rows: pd.DataFrame) -> np.ndarray:
        """Build the ``(n, 13)`` as-of design matrix for ``rows``.

        Args:
            rows: The feature-row table.

        Returns:
            The raw ``(n, 13)`` float design matrix.

        Raises:
            KeyError / ValueError / ConfigError: Propagated from
                ``models._shared.build_feature_matrix``.
        """
        return _shared.build_feature_matrix(
            rows,
            matches_df,
            maps_df,
            pms_df,
            region_offset_prior_sd=sd,
        )

    return region_splits.ModelConfig(
        name=config_name(sd, l2_lambda),
        feature_fn=feature_fn,
        l2_lambda=float(l2_lambda),
        meta={
            "region_offset_prior_sd": float(sd),
            "l2_lambda": float(l2_lambda),
        },
    )


def make_region_feature_config(
    name: str,
    spec: _shared.RegionFeatureSpec,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    pms_df: pd.DataFrame,
) -> region_splits.ModelConfig:
    """Build one M48 region-strength feature config preset.

    Args:
        name: The config name (an arm name from
            ``_shared.M48_FEATURE_SPECS``).
        spec: The :class:`models._shared.RegionFeatureSpec` describing
            the base fold prior SD, hierarchical taus and whether the
            cross-Elo column is included.
        matches_df: The materialised matches table.
        maps_df: The materialised maps table.
        pms_df: The materialised player_map_stats table.

    Returns:
        A :class:`evaluation.region_splits.ModelConfig` whose
        ``feature_fn`` calls
        ``models._shared.build_region_feature_matrix`` and whose
        ``feature_names`` is
        ``models._shared.region_feature_names(spec)``.

    Raises:
        Nothing directly; feature_fn propagates
        ``build_region_feature_matrix``'s errors when called.
    """
    feature_names = _shared.region_feature_names(spec)

    def feature_fn(rows: pd.DataFrame) -> np.ndarray:
        """Build the extended as-of design matrix for ``rows``.

        Args:
            rows: The feature-row table.

        Returns:
            The raw ``(n, p)`` float design matrix.

        Raises:
            KeyError / ValueError / ConfigError: Propagated from
                ``models._shared.build_region_feature_matrix``.
        """
        return _shared.build_region_feature_matrix(
            rows, matches_df, maps_df, pms_df, spec
        )

    return region_splits.ModelConfig(
        name=name,
        feature_fn=feature_fn,
        l2_lambda=1.0,
        meta={
            "feature_set": name,
            "fold_prior_sd": float(spec.fold_prior_sd),
            "tau_all": float(spec.tau_all),
            "tau_season": float(spec.tau_season),
            "include_cross_elo": bool(spec.include_cross_elo),
            "l2_lambda": 1.0,
        },
        feature_names=feature_names,
    )


def make_opponent_adjusted_config(
    name: str,
    spec: _shared.OpponentAdjustedSpec,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    pms_df: pd.DataFrame,
) -> region_splits.ModelConfig:
    """Build one M48b opponent-adjusted feature config preset.

    Args:
        name: The config name (an arm name from
            ``_shared.M48B_FEATURE_SPECS``).
        spec: The :class:`models._shared.OpponentAdjustedSpec`
            describing the base region spec, composition mode and
            whether the residual-form column is included.
        matches_df: The materialised matches table.
        maps_df: The materialised maps table.
        pms_df: The materialised player_map_stats table.

    Returns:
        A :class:`evaluation.region_splits.ModelConfig` whose
        ``feature_fn`` calls
        ``models._shared.build_opponent_adjusted_matrix`` and whose
        ``feature_names`` is
        ``models._shared.opponent_adjusted_feature_names(spec)``.

    Raises:
        Nothing directly; feature_fn propagates
        ``build_opponent_adjusted_matrix``'s errors when called.
    """
    feature_names = _shared.opponent_adjusted_feature_names(spec)

    def feature_fn(rows: pd.DataFrame) -> np.ndarray:
        """Build the M48b design matrix for ``rows``.

        Args:
            rows: The feature-row table.

        Returns:
            The raw ``(n, p)`` float design matrix.

        Raises:
            KeyError / ValueError / ConfigError: Propagated from
                ``models._shared.build_opponent_adjusted_matrix``.
        """
        return _shared.build_opponent_adjusted_matrix(
            rows, matches_df, maps_df, pms_df, spec
        )

    return region_splits.ModelConfig(
        name=name,
        feature_fn=feature_fn,
        l2_lambda=1.0,
        meta={
            "feature_set": name,
            "base_feature_set": "m48_sep_wide",
            "mode": spec.mode,
            "include_resid_form": bool(spec.include_resid_form),
            "fold_prior_sd": float(spec.region.fold_prior_sd),
            "tau_all": float(spec.region.tau_all),
            "tau_season": float(spec.region.tau_season),
            "l2_lambda": 1.0,
        },
        feature_names=feature_names,
    )


def make_model_form_config(
    name: str,
    form: _shared.ModelFormSpec,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    pms_df: pd.DataFrame,
    *,
    initial_ratings: Mapping[str, float] | None = None,
    season_policy: elo.SeasonPolicy | None = None,
    half_life_days: float | None = None,
    map_scope_policy: map_win_rate.MapScopePolicy | None = None,
    roster_churn_policy: roster_churn.RosterChurnPolicy | None = None,
    churn_elo_policy: roster_churn.ChurnEloPolicy | None = None,
    player_continuity_policy: (
        player_form.PlayerContinuityPolicy | None
    ) = None,
    cold_impute_policy: cold_impute.ColdImputePolicy | None = (
        cold_impute.LIVE_POLICY
    ),
) -> region_splits.ModelConfig:
    """Build one M48c model-form config preset.

    Args:
        name: The config name (a key of
            ``models._shared.MODEL_FORM_SPECS``).
        form: The :class:`models._shared.ModelFormSpec` describing the
            feature set, L2 strength, per-feature penalty weights and
            cross-temperature prior SD.
        matches_df: The materialised matches table.
        maps_df: The materialised maps table.
        pms_df: The materialised player_map_stats table.
        initial_ratings: Optional cold-start per-key starting-Elo
            mapping (M55c1, keyword-only; default ``None``). Closed
            over and passed into
            ``models._shared.build_region_feature_matrix``. When not
            ``None`` the config's ``meta`` gains
            ``"cold_start_prior": true``; ``None`` leaves behaviour
            and ``meta`` exactly as before.
        season_policy: Optional :class:`features.elo.SeasonPolicy`
            (M43.5c, keyword-only; default ``None``). Closed over and
            passed into ``models._shared.build_region_feature_matrix``.
            When not ``None`` the config's ``meta`` gains a
            ``season_policy`` dict; ``None`` leaves behaviour and
            ``meta`` exactly as before.
        half_life_days: Optional exponential-decay half-life in days
            (M43.5a re-tune, keyword-only; default ``None``). Stored on
            the returned :class:`evaluation.region_splits.ModelConfig`
            and added to ``meta`` when not ``None``; ``None`` leaves
            behaviour and ``meta`` exactly as before.
        map_scope_policy: Optional
            :class:`features.map_win_rate.MapScopePolicy` (M43.5b,
            keyword-only; default ``None``). Closed over and passed to
            ``models._shared.build_region_feature_matrix`` only when
            not ``None``. When not ``None`` the config's ``meta`` gains
            a ``map_scope_policy`` dict; ``None`` leaves behaviour and
            ``meta`` exactly as before.
        roster_churn_policy: Optional
            :class:`features.roster_churn.RosterChurnPolicy` (M46a,
            keyword-only; default ``None``). Closed over and passed to
            ``models._shared.build_region_feature_matrix`` only when
            not ``None``. When not ``None`` the config's ``meta`` gains
            a ``roster_churn_policy`` dict with ``half_life_days``
            (float or ``"inf"``), ``strict_opener`` and
            ``n_roster_overrides``; ``None`` leaves behaviour and
            ``meta`` exactly as before.
        churn_elo_policy: Optional
            :class:`features.roster_churn.ChurnEloPolicy` (M46b,
            keyword-only; default ``None``). Closed over and passed to
            ``models._shared.build_region_feature_matrix`` only when
            not ``None``. When not ``None`` ``meta`` gains
            ``churn_elo_policy`` with ``rho`` and
            ``n_roster_overrides``; ``None`` leaves behaviour and
            ``meta`` exactly as before.
        player_continuity_policy: Optional
            :class:`features.player_form.PlayerContinuityPolicy`
            (M46.5, keyword-only; default ``None``). Closed over and
            passed to ``models._shared.build_region_feature_matrix``
            only when not ``None``. When not ``None`` ``meta`` gains
            a ``player_continuity_policy`` dict with ``scope`` and
            ``roster_source``; ``None`` leaves behaviour and ``meta``
            exactly as before.
        cold_impute_policy: Optional
            :class:`features.cold_impute.ColdImputePolicy` (task 160,
            keyword-only; default
            :data:`features.cold_impute.LIVE_POLICY`). Closed over and
            forwarded to ``models._shared.build_region_feature_matrix``.
            When not ``None`` the config's ``meta`` gains
            ``"cold_impute": [[name, slope], ...]``; ``None`` leaves
            ``meta`` exactly as before.

    Returns:
        A :class:`evaluation.region_splits.ModelConfig` whose
        ``feature_fn`` calls
        ``models._shared.build_region_feature_matrix`` for the form's
        feature set, with ``l2_penalty_weights`` (a tuple or ``None``)
        and ``cross_temperature_prior_sd`` threaded from the form, and
        ``meta`` combining ``model_form_to_dict(name)`` with the
        region spec's ``fold_prior_sd``, ``tau_all`` and
        ``tau_season`` (plus ``cold_start_prior`` when
        ``initial_ratings`` is given, ``season_policy`` when a policy
        is given, ``half_life_days`` when a half-life is given and
        ``map_scope_policy`` when a map-scope policy is given,
        ``roster_churn_policy`` when a churn policy is given and
        ``churn_elo_policy`` when a churn-Elo policy is given).

    Raises:
        ValueError: If the form's penalty weights name an unknown
            feature or are invalid (propagated from
            :func:`models._shared.model_form_penalty_vector`); if
            ``season_policy`` is not a ``SeasonPolicy`` or ``None``
            (propagated from ``features.elo._validate_season_policy``);
            if ``map_scope_policy`` is not a ``MapScopePolicy`` or
            ``None`` (propagated from
            ``features.map_win_rate._validate_map_scope_policy``); or
            if ``roster_churn_policy`` is not a
            ``RosterChurnPolicy`` or ``None`` (propagated from
            ``features.roster_churn._validate_roster_churn_policy``).
        ValueError: If ``churn_elo_policy`` is not a
            ``ChurnEloPolicy`` or ``None`` (propagated from
            ``features.roster_churn._validate_churn_elo_policy``);
            or if ``player_continuity_policy`` is not a
            ``PlayerContinuityPolicy`` or ``None`` (propagated from
            ``features.player_form._validate_player_continuity_policy``).
        TypeError: If ``cold_impute_policy`` is not a
            ``ColdImputePolicy`` or ``None`` (propagated from
            ``features.cold_impute.validate_policy``).
        KeyError: If ``form.feature_set`` is not a key of
            ``models._shared.M48_FEATURE_SPECS``.
    """
    region = _shared.M48_FEATURE_SPECS[form.feature_set]
    feature_names = _shared.region_feature_names(region)
    penalty_vector = _shared.model_form_penalty_vector(
        form, feature_names
    )
    penalty_weights = (
        None
        if penalty_vector is None
        else tuple(float(value) for value in penalty_vector)
    )
    policy = elo._validate_season_policy(season_policy)
    scope_policy = map_win_rate._validate_map_scope_policy(
        map_scope_policy
    )
    churn_policy = roster_churn._validate_roster_churn_policy(
        roster_churn_policy
    )
    churn_elo = roster_churn._validate_churn_elo_policy(
        churn_elo_policy
    )
    continuity_policy = (
        player_form._validate_player_continuity_policy(
            player_continuity_policy
        )
    )
    impute_policy = cold_impute.validate_policy(cold_impute_policy)

    def feature_fn(rows: pd.DataFrame) -> np.ndarray:
        """Build the extended as-of design matrix for ``rows``.

        Passes the closed-over ``initial_ratings`` and, when given,
        ``season_policy`` and ``map_scope_policy`` to
        ``models._shared.build_region_feature_matrix``.

        Args:
            rows: The feature-row table.

        Returns:
            The raw ``(n, p)`` float design matrix.

        Raises:
            KeyError / ValueError / ConfigError: Propagated from
                ``models._shared.build_region_feature_matrix``.
        """
        kwargs: dict[str, object] = {}
        if policy is not None:
            kwargs["season_policy"] = policy
        if scope_policy is not None:
            kwargs["map_scope_policy"] = scope_policy
        if churn_policy is not None:
            kwargs["roster_churn_policy"] = churn_policy
        if churn_elo is not None:
            kwargs["churn_elo_policy"] = churn_elo
        if continuity_policy is not None:
            kwargs["player_continuity_policy"] = continuity_policy
        return _shared.build_region_feature_matrix(
            rows,
            matches_df,
            maps_df,
            pms_df,
            region,
            initial_ratings=initial_ratings,
            **kwargs,
            cold_impute_policy=impute_policy,
        )

    meta = {
        **_shared.model_form_to_dict(name),
        "fold_prior_sd": float(region.fold_prior_sd),
        "tau_all": float(region.tau_all),
        "tau_season": float(region.tau_season),
    }
    if initial_ratings is not None:
        meta["cold_start_prior"] = True
    if policy is not None:
        meta["season_policy"] = {
            "regress_fraction": float(policy.regress_fraction),
            "boost_k_multiplier": float(
                policy.boost_k_multiplier
            ),
            "boost_maps": int(policy.boost_maps),
        }
    if half_life_days is not None:
        meta["half_life_days"] = float(half_life_days)
    if scope_policy is not None:
        meta["map_scope_policy"] = {
            "scope": scope_policy.scope,
            "discount": float(scope_policy.discount),
        }
    if churn_policy is not None:
        meta["roster_churn_policy"] = {
            "half_life_days": (
                "inf"
                if math.isinf(float(churn_policy.half_life_days))
                else float(churn_policy.half_life_days)
            ),
            "strict_opener": bool(churn_policy.strict_opener),
            "n_roster_overrides": len(
                churn_policy.roster_overrides
            ),
        }
    if churn_elo is not None:
        meta["churn_elo_policy"] = {
            "rho": float(churn_elo.rho),
            "n_roster_overrides": len(
                churn_elo.roster_overrides
            ),
        }
    if continuity_policy is not None:
        meta["player_continuity_policy"] = {
            "scope": continuity_policy.scope,
            "roster_source": continuity_policy.roster_source,
        }
    if impute_policy is not None:
        meta["cold_impute"] = [
            [name, float(slope)]
            for name, slope in impute_policy.slopes
        ]
    return region_splits.ModelConfig(
        name=name,
        feature_fn=feature_fn,
        l2_lambda=float(form.l2_lambda),
        meta=meta,
        feature_names=feature_names,
        l2_penalty_weights=penalty_weights,
        cross_temperature_prior_sd=form.cross_temperature_prior_sd,
        half_life_days=(
            None
            if half_life_days is None
            else float(half_life_days)
        ),
    )


def build_configs(
    args: argparse.Namespace, tables: tuple
) -> list[region_splits.ModelConfig]:
    """Build the SD-grid configs plus optional lambda/M48/M48b/M48c arms.

    Args:
        args: The parsed CLI namespace (uses ``sd_grid``,
            ``lambda_diagnostic`` and, via ``getattr`` so
            namespace-based tests keep working, ``m48``, ``m48_arms``,
            ``m48b``, ``m48b_arms``, ``m48c`` and ``m48c_arms``).
        tables: The 5-tuple from :func:`load_tables`.

    Returns:
        The list of :class:`evaluation.region_splits.ModelConfig`
        presets: one per SD-grid entry at ``l2_lambda = 1.0``, plus
        the D8 diagnostic configs (SD in ``{0, 50, 200}`` times
        ``l2_lambda`` in ``{0.3, 0.1}``) when
        ``--lambda-diagnostic`` is set, plus the requested M48 arms
        when ``--m48`` is set, the requested M48b arms when
        ``--m48b`` is set and the requested M48c arms when ``--m48c``
        is set (each group adds ``m48_sep_wide`` once if absent).

    Raises:
        ValueError: If ``--sd-grid`` is malformed (propagated from
            :func:`_parse_sd_grid`) or an M48/M48b/M48c arm name is
            unknown (propagated from :func:`_parse_m48_arms` /
            :func:`_parse_m48b_arms` / :func:`_parse_m48c_arms`).
    """
    matches_df, maps_df, _labels_df, pms_df, _veto_df = tables
    grid = _parse_sd_grid(args.sd_grid)
    configs = [
        make_sd_config(sd, 1.0, matches_df, maps_df, pms_df)
        for sd in grid
    ]
    if args.lambda_diagnostic:
        for sd in _DIAGNOSTIC_SDS:
            for l2_lambda in _DIAGNOSTIC_LAMBDAS:
                configs.append(
                    make_sd_config(
                        sd, l2_lambda, matches_df, maps_df, pms_df
                    )
                )
    if getattr(args, "m48", False):
        arms = _parse_m48_arms(
            getattr(
                args,
                "m48_arms",
                "m48_sep,m48_both,m48_sep_wide,m48_sep_x",
            )
        )
        for arm in arms:
            spec = _shared.M48_FEATURE_SPECS[arm]
            configs.append(
                make_region_feature_config(
                    arm, spec, matches_df, maps_df, pms_df
                )
            )
    if getattr(args, "m48b", False):
        m48b_arms = _parse_m48b_arms(
            getattr(
                args,
                "m48b_arms",
                "m48b_resid,m48b_resid_form,m48b_resid_both",
            )
        )
        if not any(
            config.name == "m48_sep_wide" for config in configs
        ):
            configs.append(
                make_region_feature_config(
                    "m48_sep_wide",
                    _shared.M48_FEATURE_SPECS["m48_sep_wide"],
                    matches_df,
                    maps_df,
                    pms_df,
                )
            )
        for arm in m48b_arms:
            spec = _shared.M48B_FEATURE_SPECS[arm]
            configs.append(
                make_opponent_adjusted_config(
                    arm, spec, matches_df, maps_df, pms_df
                )
            )
    if getattr(args, "m48c", False):
        m48c_arms = _parse_m48c_arms(
            getattr(
                args,
                "m48c_arms",
                "m48c_xtemp,m48c_rsw,m48c_rsw_xtemp,m48c_lam03",
            )
        )
        if not any(
            config.name == "m48_sep_wide" for config in configs
        ):
            configs.append(
                make_region_feature_config(
                    "m48_sep_wide",
                    _shared.M48_FEATURE_SPECS["m48_sep_wide"],
                    matches_df,
                    maps_df,
                    pms_df,
                )
            )
        for arm in m48c_arms:
            configs.append(
                make_model_form_config(
                    arm,
                    _shared.MODEL_FORM_SPECS[arm],
                    matches_df,
                    maps_df,
                    pms_df,
                )
            )
    return configs


def _window_mask(
    parsed_dates: pd.Series, windows: Sequence[region_splits.EvalWindow]
) -> np.ndarray:
    """Return a boolean mask of rows dated inside any window.

    Args:
        parsed_dates: The parsed date Series (from
            ``utils.asof.parse_date_column``).
        windows: The evaluation windows.

    Returns:
        A boolean numpy array aligned to ``parsed_dates``, true when
        the date falls in ``[start, end)`` of at least one window.

    Raises:
        Nothing (total for aligned inputs).
    """
    mask = np.zeros(len(parsed_dates), dtype=bool)
    for window in windows:
        mask |= (
            (parsed_dates >= window.start)
            & (parsed_dates < window.end)
        ).to_numpy()
    return mask


def _subset_counts(frame: pd.DataFrame, count_key: str) -> dict:
    """Count rows and matches for every named subset in ``SUBSETS``.

    Args:
        frame: The row table to count (needs ``match_id`` and the
            subset tag columns).
        count_key: The row-count key name (``"n_maps"`` or
            ``"n_series"``).

    Returns:
        A dict mapping each subset name in
        ``evaluation.region_splits.SUBSETS`` to
        ``{count_key: int, "n_matches": int}``.

    Raises:
        ValueError: If a subset name is unknown (cannot occur for the
            constant names).
    """
    out: dict = {}
    for subset in region_splits.SUBSETS:
        mask = region_splits.subset_mask(frame, subset)
        n_rows = int(mask.sum())
        n_matches = (
            int(frame.loc[mask, "match_id"].nunique())
            if n_rows > 0
            else 0
        )
        out[subset] = {count_key: n_rows, "n_matches": n_matches}
    return out


def _delta(value: float | None, base: float | None) -> float | None:
    """Return ``value - base`` or ``None`` when either side is None.

    Args:
        value: The candidate metric value.
        base: The baseline metric value.

    Returns:
        The float difference, or ``None`` if either input is ``None``.

    Raises:
        Nothing.
    """
    if value is None or base is None:
        return None
    return float(value) - float(base)


def _align_map_predictions(
    predictions: pd.DataFrame, eval_map_rows: pd.DataFrame
) -> pd.DataFrame:
    """Align map predictions to the canonical eval-row order.

    Args:
        predictions: The full predictions table from
            ``run_rolling_evaluation`` (played and unplayed rows).
        eval_map_rows: The played eval rows in canonical order.

    Returns:
        ``eval_map_rows`` with ``window_index`` and the eight
        probability columns (``ord_p0..3``, ``tmp_p0..3``) attached.

    Raises:
        ValueError: If a played eval row has no matching prediction or
            the merged row count differs from ``len(eval_map_rows)``.
        KeyError: If a required column is missing.
    """
    prob_columns = [
        *(f"ord_p{i}" for i in range(4)),
        *(f"tmp_p{i}" for i in range(4)),
    ]
    played_preds = predictions.loc[
        predictions["is_played"].to_numpy(dtype=bool),
        ["match_id", "map_index", "window_index", *prob_columns],
    ]
    merged = eval_map_rows.merge(
        played_preds,
        on=["match_id", "map_index"],
        how="left",
        validate="one_to_one",
    )
    if len(merged) != len(eval_map_rows):
        raise ValueError(
            "played prediction alignment changed the row count: "
            f"{len(merged)} != {len(eval_map_rows)}"
        )
    if bool(merged[prob_columns].isna().any().any()):
        raise ValueError(
            "some played eval rows have no matching map prediction"
        )
    return merged


def evaluate_config(
    config: region_splits.ModelConfig,
    feature_rows: pd.DataFrame,
    series_rows: pd.DataFrame,
    train_matches_df: pd.DataFrame,
    windows: Sequence[region_splits.EvalWindow],
    with_series: bool,
    team_regions: Mapping[str, str] | None = None,
    X: np.ndarray | None = None,
) -> dict:
    """Evaluate one config over all windows, splits and levels.

    Scores both probability kinds at map level on every subset in
    ``SUBSETS``, at series level (known-veto series) on the same
    subsets when ``with_series`` is true, and reports the temperature
    arm's per-international-event ``all`` and ``cross`` map metrics.
    Also returns the per-row loss arrays used by the paired bootstrap.

    Args:
        config: The config preset to score.
        feature_rows: The full feature-row table (training rows plus
            eval rows).
        series_rows: The known-veto series rows to score (already
            restricted to the eval windows; may be empty).
        train_matches_df: The match table used to build each window's
            training matches.
        windows: The evaluation windows.
        with_series: Whether to score the series level.
        team_regions: Optional team id -> league region mapping. When
            given, the result carries a ``region_side`` D8 breakdown
            (temperature kind, cross-region eval maps).
        X: Optional precomputed ``(n, p)`` design matrix forwarded to
            ``region_splits.run_rolling_evaluation``; when given
            ``config.feature_fn`` is not called (the default ``None``
            path calls it once, unchanged).

    Returns:
        A dict with ``meta``, ``l2_lambda``, ``feature_seconds``,
        ``fit_seconds_total``, ``temperatures``, ``map`` (kind ->
        subset -> metrics), ``series`` (kind -> subset -> metrics),
        ``per_event`` (event -> ``{"all", "cross"}``), ``region_side``
        when ``team_regions`` was given, ``cross_temperatures`` (a
        list of per-window ``T_c``) when
        ``config.cross_temperature_prior_sd`` is not ``None``, plus the
        in-memory-only keys ``_windows``, ``_row_losses``, ``_merged``,
        ``_series_temp`` and ``_series_ordinal``.

    Raises:
        ValueError: If predictions cannot be aligned or any metric /
            feature step fails (propagated from
            ``evaluation.region_splits``).
        KeyError: If a required column is missing.
    """
    run = region_splits.run_rolling_evaluation(
        feature_rows, train_matches_df, windows, config, X=X
    )
    predictions = run["predictions"]
    parsed_dates = asof.parse_date_column(feature_rows["date"])
    in_window = _window_mask(parsed_dates, windows)
    is_played = feature_rows["is_played"].to_numpy(dtype=bool)
    eval_map_rows = feature_rows[is_played & in_window].reset_index(
        drop=True
    )
    merged = _align_map_predictions(predictions, eval_map_rows)
    y_values = merged["outcome_ordinal"].to_numpy(dtype=int)
    match_ids = merged["match_id"].to_numpy()
    map_block: dict = {}
    prob_by_kind: dict = {}
    for kind in region_splits.PROB_KINDS:
        prefix = "ord" if kind == "ordinal" else "tmp"
        prob_columns = [f"{prefix}_p{i}" for i in range(4)]
        probs = merged[prob_columns].to_numpy(dtype=float)
        prob_by_kind[kind] = probs
        per_subset: dict = {}
        for subset in region_splits.SUBSETS:
            mask = region_splits.subset_mask(merged, subset)
            per_subset[subset] = region_splits.map_metrics(
                probs[mask], y_values[mask], match_ids[mask]
            )
        map_block[kind] = per_subset
    events = sorted(
        merged.loc[
            merged["event_kind"] == "international", "event_name"
        ].unique().tolist()
    )
    temp_probs = prob_by_kind["temperature"]
    per_event: dict = {}
    for event in events:
        event_mask = region_splits.subset_mask(
            merged, f"event:{event}"
        )
        cross_mask = event_mask & (
            merged["pair_kind"].to_numpy() == "cross"
        )
        per_event[event] = {
            "all": region_splits.map_metrics(
                temp_probs[event_mask],
                y_values[event_mask],
                match_ids[event_mask],
            ),
            "cross": region_splits.map_metrics(
                temp_probs[cross_mask],
                y_values[cross_mask],
                match_ids[cross_mask],
            ),
        }
    series_block: dict = {}
    empty_series_columns = [
        "match_id",
        "best_of",
        "true_index",
        "p_a_series",
        "probs",
    ]
    series_temp_df = pd.DataFrame(columns=empty_series_columns)
    series_ord_df = pd.DataFrame(columns=empty_series_columns)
    for kind in region_splits.PROB_KINDS:
        if with_series and len(series_rows) > 0:
            series_preds = region_splits.build_series_predictions(
                predictions, series_rows, kind
            )
            filtered_rows = series_rows[
                series_rows["match_id"].isin(series_preds["match_id"])
            ].reset_index(drop=True)
            if (
                filtered_rows["match_id"].tolist()
                != series_preds["match_id"].tolist()
            ):
                raise ValueError(
                    "series prediction rows are not aligned to "
                    "series_rows order"
                )
            if kind == "temperature":
                series_temp_df = series_preds
            else:
                series_ord_df = series_preds
        else:
            series_preds = pd.DataFrame(
                columns=empty_series_columns
            )
            filtered_rows = series_rows.iloc[0:0].reset_index(
                drop=True
            )
        per_subset: dict = {}
        for subset in region_splits.SUBSETS:
            if len(filtered_rows) == 0:
                mask = np.zeros(0, dtype=bool)
            else:
                mask = region_splits.subset_mask(
                    filtered_rows, subset
                )
            per_subset[subset] = region_splits.series_metrics(
                series_preds.loc[mask].reset_index(drop=True)
            )
        series_block[kind] = per_subset
    row_losses = {
        "map": region_splits.map_row_losses(
            temp_probs, y_values
        ),
        "series": region_splits.series_row_losses(series_temp_df),
    }
    windows_out = run["windows"]
    fit_seconds_total = float(
        sum(
            float(item["fit_seconds"])
            for item in windows_out
        )
    )
    result = {
        "meta": dict(config.meta),
        "l2_lambda": float(config.l2_lambda),
        "feature_seconds": float(run["feature_seconds"]),
        "fit_seconds_total": fit_seconds_total,
        "temperatures": [
            float(item["temperature"]) for item in windows_out
        ],
        "map": map_block,
        "series": series_block,
        "per_event": per_event,
        "_windows": windows_out,
        "_row_losses": row_losses,
        "_merged": merged,
        "_series_temp": series_temp_df,
        "_series_ordinal": series_ord_df,
    }
    if team_regions is not None:
        result["region_side"] = region_splits.region_side_breakdown(
            merged,
            temp_probs[:, 0] + temp_probs[:, 1],
            y_values < 2,
            team_regions,
        )
    if config.cross_temperature_prior_sd is not None:
        result["cross_temperatures"] = [
            float(item["cross_temperature"]) for item in windows_out
        ]
    return result


def bootstrap_block(
    results: Mapping[str, dict],
    feature_eval_rows: pd.DataFrame,
    series_eval_rows: pd.DataFrame,
    baseline_name: str,
    draws: int,
    seed: int,
) -> dict:
    """Build the paired, match-level bootstrap block (D10).

    Comparisons are every config minus ``baseline_name`` plus
    ``<baseline>_minus_sd0`` when ``sd0`` is among the results. Each
    ``(subset, level)`` cell reuses one draw matrix (common random
    numbers) with seed ``seed + position + (1000 for series)``, where
    ``position`` is the subset's index in ``BOOTSTRAP_SUBSETS``.

    Args:
        results: Mapping config name -> :func:`evaluate_config`
            result (must carry ``_row_losses`` aligned to the eval
            row tables).
        feature_eval_rows: The played eval map rows in canonical
            order.
        series_eval_rows: The series eval rows in canonical order.
        baseline_name: The baseline config name.
        draws: The bootstrap draw count.
        seed: The base RNG seed.

    Returns:
        A dict ``{comparison_label: {"map": {subset: metrics},
        "series": {subset: metrics}}}`` where each cell holds
        ``n_rows``, ``n_clusters``, ``n_draws`` and one bootstrap
        result dict per metric (``null`` fields when the subset is
        empty).

    Raises:
        ValueError: If ``draws`` is not positive or row-loss arrays
            are misaligned (propagated from
            ``evaluation.region_splits``).
        KeyError: If a comparison references a missing result.
    """
    comparisons: dict[str, tuple[str, str]] = {}
    for name in results:
        if name != baseline_name:
            comparisons[f"{name}_minus_{baseline_name}"] = (
                name,
                baseline_name,
            )
    if "sd0" in results and baseline_name != "sd0":
        comparisons[f"{baseline_name}_minus_sd0"] = (
            baseline_name,
            "sd0",
        )
    bootstrap: dict = {
        label: {"map": {}, "series": {}}
        for label in comparisons
    }
    level_specs = (
        (
            "map",
            feature_eval_rows,
            ("map_log_loss", "map_rps", "map_binary_log_loss"),
            0,
        ),
        (
            "series",
            series_eval_rows,
            ("series_log_loss", "series_rps"),
            1000,
        ),
    )
    for level, frame, metric_names, seed_offset in level_specs:
        for position, subset in enumerate(
            region_splits.BOOTSTRAP_SUBSETS
        ):
            if len(frame) > 0:
                subset_bool = region_splits.subset_mask(frame, subset)
                match_ids = frame.loc[
                    subset_bool, "match_id"
                ].to_numpy()
                n_rows = int(subset_bool.sum())
            else:
                subset_bool = np.zeros(0, dtype=bool)
                match_ids = np.zeros(0, dtype=object)
                n_rows = 0
            if n_rows == 0:
                for label in comparisons:
                    entry: dict = {
                        "n_rows": 0,
                        "n_clusters": 0,
                        "n_draws": int(draws),
                    }
                    for metric in metric_names:
                        entry[metric] = {
                            "point": None,
                            "mean": None,
                            "ci95_low": None,
                            "ci95_high": None,
                            "p_delta_lt_0": None,
                        }
                    bootstrap[label][level][subset] = entry
                continue
            inverse, counts, idx = (
                region_splits.make_cluster_draws(
                    match_ids,
                    draws,
                    int(seed) + seed_offset + position,
                )
            )
            for label, (name_a, name_b) in comparisons.items():
                entry = {
                    "n_rows": n_rows,
                    "n_clusters": len(counts),
                    "n_draws": int(draws),
                }
                for metric in metric_names:
                    losses_a = results[name_a]["_row_losses"][level][
                        metric
                    ]
                    losses_b = results[name_b]["_row_losses"][level][
                        metric
                    ]
                    entry[metric] = (
                        region_splits.paired_bootstrap_delta(
                            losses_a[subset_bool],
                            losses_b[subset_bool],
                            inverse,
                            counts,
                            idx,
                        )
                    )
                bootstrap[label][level][subset] = entry
    return bootstrap


def sd_decision_block(
    results: Mapping[str, dict],
    bootstrap: Mapping[str, dict],
    args: argparse.Namespace,
) -> dict:
    """Assemble the D7 prior-SD decision block.

    Uses only the ``l2_lambda = 1.0`` SD-grid configs. Builds the
    cross-region temperature log loss per SD, the bootstrap delta dict
    vs the baseline, per-international-event cross point deltas, the
    within-region log loss delta and the cross-region RPS delta, calls
    ``evaluation.region_splits.decide_prior_sd``, and adds the
    leave-one-event-out stability view and the ``sd50 - sd0`` sanity
    anchor.

    Args:
        results: Mapping config name -> :func:`evaluate_config`
            result.
        bootstrap: The block from :func:`bootstrap_block`.
        args: The parsed CLI namespace (uses ``sd_grid`` and
            ``baseline_sd``).

    Returns:
        The decision dict from ``decide_prior_sd`` plus
        ``baseline_sd``, ``leave_one_event_out`` and (when available)
        ``sanity_anchor``. If no cross-region rows exist, returns a
        ``None``-valued block with reason ``"no_cross_region_rows"``.

    Raises:
        ValueError: If the baseline config/metrics are missing
            (propagated from ``decide_prior_sd`` or explicit).
        KeyError: If a required result key is missing.
    """
    grid = _parse_sd_grid(args.sd_grid)
    baseline_sd = float(args.baseline_sd)
    baseline_name = config_name(baseline_sd)
    baseline = results[baseline_name]
    baseline_map = baseline["map"]["temperature"]
    events = sorted(baseline["per_event"].keys())
    cross_ll: dict[float, float | None] = {}
    within_delta: dict[float, float | None] = {}
    cross_rps_delta: dict[float, float | None] = {}
    event_cross_delta: dict[float, dict[str, float | None]] = {}
    bootstrap_vs_50: dict[float, dict] = {}
    for sd in grid:
        sd_key = float(sd)
        name = config_name(sd_key)
        res = results[name]
        map_temp = res["map"]["temperature"]
        cross_ll[sd_key] = map_temp["cross_region"]["log_loss"]
        within_delta[sd_key] = _delta(
            map_temp["within_region"]["log_loss"],
            baseline_map["within_region"]["log_loss"],
        )
        cross_rps_delta[sd_key] = _delta(
            map_temp["cross_region"]["rps"],
            baseline_map["cross_region"]["rps"],
        )
        event_deltas: dict[str, float | None] = {}
        for event in events:
            event_deltas[event] = _delta(
                res["per_event"][event]["cross"]["log_loss"],
                baseline["per_event"][event]["cross"]["log_loss"],
            )
        event_cross_delta[sd_key] = event_deltas
        if name != baseline_name:
            label = f"{name}_minus_{baseline_name}"
            bootstrap_vs_50[sd_key] = (
                bootstrap.get(label, {})
                .get("map", {})
                .get("cross_region", {})
                .get("map_log_loss", {})
            )
    if any(value is None for value in cross_ll.values()):
        check_names = (
            "different_from_baseline",
            "cross_ci95_high_lt_0",
            "event_cross_point_le_0",
            "within_region_delta_le_tolerance",
            "cross_rps_delta_le_0",
        )
        return {
            "baseline_sd": baseline_sd,
            "best_observed_sd": None,
            "recommended_sd": baseline_sd,
            "change_default": False,
            "checks": {
                name: {"value": None, "pass": False}
                for name in check_names
            },
            "reason": "no_cross_region_rows",
            "leave_one_event_out": {},
        }
    leave_one_event_out: dict[str, float | None] = {}
    for event in events:
        event_values: dict[float, float] = {}
        for sd in grid:
            sd_key = float(sd)
            value = results[config_name(sd_key)]["per_event"][event][
                "cross"
            ]["log_loss"]
            if value is not None:
                event_values[sd_key] = float(value)
        if event_values:
            min_value = min(event_values.values())
            tied = [
                sd
                for sd, value in event_values.items()
                if value <= min_value + 1e-12
            ]
            leave_one_event_out[event] = float(min(tied))
        else:
            leave_one_event_out[event] = None
    decision = region_splits.decide_prior_sd(
        cross_ll,
        bootstrap_vs_50,
        event_cross_delta,
        within_delta,
        cross_rps_delta,
        baseline_sd=baseline_sd,
    )
    decision["baseline_sd"] = baseline_sd
    decision["leave_one_event_out"] = leave_one_event_out
    sanity_label = f"{baseline_name}_minus_sd0"
    if sanity_label in bootstrap:
        sanity = bootstrap[sanity_label]["map"]["cross_region"]
        decision["sanity_anchor"] = {
            "label": sanity_label,
            "map_cross_region": {
                "log_loss": sanity["map_log_loss"],
                "rps": sanity["map_rps"],
            },
        }
    return decision


def m48_decision_block(
    results: Mapping[str, dict],
    bootstrap: Mapping[str, dict],
    baseline_name: str,
    arms: Sequence[str],
    r1_cross_or_all: bool = False,
) -> dict:
    """Assemble the pre-registered M48/M48b adoption decision block.

    Builds the temperature-kind map-level inputs for
    ``evaluation.region_splits.decide_region_feature`` from the
    evaluated results and bootstrap labels ``<arm>_minus_<baseline>``,
    then adds the final-window coefficient summary (D9) and the D8
    region-side breakdown for ``sd0``, the baseline and every arm.
    International events whose baseline per-event cross block has
    ``n_maps == 0`` or ``log_loss is None`` are excluded from the R5
    event deltas and listed in ``r5_skipped_events`` (task-112 review
    N3 fix).

    Args:
        results: Mapping config name -> :func:`evaluate_config`
            result.
        bootstrap: The block from :func:`bootstrap_block`.
        baseline_name: The baseline config name.
        arms: The candidate arm names in tie-break order.
        r1_cross_or_all: When true, pass the M48b cross-or-all R1
            inputs (``all_ll_bootstrap`` and ``cross_ll_delta``) to
            ``decide_region_feature``; when false the legacy
            cross-only R1 inputs are passed unchanged.

    Returns:
        The decision dict from ``decide_region_feature`` plus
        ``coefficients_last_window``, ``region_side`` and
        ``r5_skipped_events``. The coefficient entry per arm holds
        ``region_strength_diff``, ``elo_differential``,
        ``cross_elo_differential`` (when the arm's feature set has it)
        and ``per_elo_point_ratio``.

    Raises:
        ValueError: If the candidate list is invalid or the baseline
            ECE is missing (propagated from
            ``decide_region_feature``).
        KeyError: If a required result key is missing.
    """
    baseline = results[baseline_name]
    baseline_map = baseline["map"]["temperature"]
    all_events = sorted(baseline["per_event"].keys())
    events: list[str] = []
    r5_skipped_events: list[str] = []
    for event in all_events:
        cross_block = baseline["per_event"][event].get("cross", {})
        n_maps = cross_block.get("n_maps", 0)
        if n_maps > 0 and cross_block.get("log_loss") is not None:
            events.append(event)
        else:
            r5_skipped_events.append(event)
    cross_ll: dict[str, float | None] = {}
    cross_ece: dict[str, float | None] = {
        baseline_name: baseline_map["cross_region"]["ece"]
    }
    cross_rps_delta: dict[str, float | None] = {}
    international_ll_delta: dict[str, float | None] = {}
    within_ll_delta: dict[str, float | None] = {}
    event_cross_delta: dict[str, dict[str, float | None]] = {}
    cross_ll_bootstrap: dict[str, Mapping] = {}
    all_ll_bootstrap: dict[str, Mapping] = {}
    cross_ll_delta: dict[str, float | None] = {}
    for arm in arms:
        res = results[arm]
        map_temp = res["map"]["temperature"]
        cross_ll[arm] = map_temp["cross_region"]["log_loss"]
        cross_ece[arm] = map_temp["cross_region"]["ece"]
        cross_rps_delta[arm] = _delta(
            map_temp["cross_region"]["rps"],
            baseline_map["cross_region"]["rps"],
        )
        international_ll_delta[arm] = _delta(
            map_temp["international"]["log_loss"],
            baseline_map["international"]["log_loss"],
        )
        within_ll_delta[arm] = _delta(
            map_temp["within_region"]["log_loss"],
            baseline_map["within_region"]["log_loss"],
        )
        event_deltas: dict[str, float | None] = {}
        for event in events:
            event_deltas[event] = _delta(
                res["per_event"][event]["cross"]["log_loss"],
                baseline["per_event"][event]["cross"]["log_loss"],
            )
        event_cross_delta[arm] = event_deltas
        label = f"{arm}_minus_{baseline_name}"
        cross_ll_bootstrap[arm] = (
            bootstrap.get(label, {})
            .get("map", {})
            .get("cross_region", {})
            .get("map_log_loss", {})
        )
        if r1_cross_or_all:
            all_ll_bootstrap[arm] = (
                bootstrap.get(label, {})
                .get("map", {})
                .get("all", {})
                .get("map_log_loss", {})
            )
            cross_ll_delta[arm] = _delta(
                map_temp["cross_region"]["log_loss"],
                baseline_map["cross_region"]["log_loss"],
            )
    if r1_cross_or_all:
        decision = region_splits.decide_region_feature(
            arms,
            baseline_name,
            cross_ll,
            cross_ll_bootstrap,
            cross_rps_delta,
            international_ll_delta,
            within_ll_delta,
            event_cross_delta,
            cross_ece,
            all_ll_bootstrap=all_ll_bootstrap,
            cross_ll_delta=cross_ll_delta,
        )
    else:
        decision = region_splits.decide_region_feature(
            arms,
            baseline_name,
            cross_ll,
            cross_ll_bootstrap,
            cross_rps_delta,
            international_ll_delta,
            within_ll_delta,
            event_cross_delta,
            cross_ece,
        )
    coefficients_last_window: dict[str, dict] = {}
    for arm in arms:
        windows = results[arm].get("_windows", [])
        if not windows:
            coefficients_last_window[arm] = {
                "region_strength_diff": None,
                "elo_differential": None,
                "per_elo_point_ratio": None,
            }
            continue
        last = windows[-1]
        coeffs = last.get("coefficients", {})
        stds = last.get("standardizer_stds", {})
        beta_rsd = coeffs.get("region_strength_diff")
        beta_elo = coeffs.get("elo_differential")
        entry: dict = {
            "region_strength_diff": beta_rsd,
            "elo_differential": beta_elo,
        }
        if "cross_elo_differential" in coeffs:
            entry["cross_elo_differential"] = coeffs[
                "cross_elo_differential"
            ]
        ratio = None
        if (
            beta_rsd is not None
            and beta_elo is not None
            and beta_elo != 0.0
        ):
            std_rsd = stds.get("region_strength_diff")
            std_elo = stds.get("elo_differential")
            if (
                std_rsd is not None
                and std_elo is not None
                and std_rsd != 0.0
                and std_elo != 0.0
            ):
                ratio = float(
                    (beta_rsd / std_rsd) / (beta_elo / std_elo)
                )
        entry["per_elo_point_ratio"] = ratio
        coefficients_last_window[arm] = entry
    region_side: dict[str, object] = {}
    for name in ("sd0", baseline_name, *arms):
        if name in results and name not in region_side:
            region_side[name] = results[name].get("region_side")
    decision["coefficients_last_window"] = coefficients_last_window
    decision["region_side"] = region_side
    decision["r5_skipped_events"] = sorted(r5_skipped_events)
    return decision


def m48b_decision_block(
    results: Mapping[str, dict],
    bootstrap_m48b: Mapping[str, dict],
    arms: Sequence[str],
) -> dict:
    """Assemble the M48b adoption decision block against m48_sep_wide.

    Applies :func:`m48_decision_block` with baseline
    ``"m48_sep_wide"`` and ``r1_cross_or_all=True``, then adds the
    baseline name, the full last-window coefficient dictionaries for
    the baseline and every arm, the ``sd50`` region-side entry when
    present, and the China/Americas gap table.

    Args:
        results: Mapping config name -> :func:`evaluate_config`
            result (must include ``m48_sep_wide`` and every arm).
        bootstrap_m48b: The second bootstrap block built with
            baseline ``"m48_sep_wide"`` over the baseline plus arms.
        arms: The M48b arm names in candidate tie-break order.

    Returns:
        The decision dict from :func:`m48_decision_block` plus
        ``baseline``, ``coefficients_last_window_full``,
        ``region_side`` (including ``sd0``, ``sd50``, the baseline and
        arms when present) and ``china_americas_gaps`` (config ->
        ``{"china": gap, "americas": gap}``, values ``None`` when
        absent).

    Raises:
        ValueError: If the candidate list is invalid or a bootstrap
            input is malformed (propagated from
            ``decide_region_feature``).
        KeyError: If a required result key is missing.
    """
    baseline_name = "m48_sep_wide"
    decision = m48_decision_block(
        results,
        bootstrap_m48b,
        baseline_name,
        arms,
        r1_cross_or_all=True,
    )
    decision["baseline"] = baseline_name
    coefficients_last_window_full: dict[str, dict | None] = {}
    for name in (baseline_name, *arms):
        windows = results[name].get("_windows", [])
        if not windows:
            coefficients_last_window_full[name] = None
        else:
            coefficients_last_window_full[name] = windows[-1].get(
                "coefficients"
            )
    decision["coefficients_last_window_full"] = (
        coefficients_last_window_full
    )
    region_side: dict[str, object] = {}
    for name in ("sd0", "sd50", baseline_name, *arms):
        if name in results and name not in region_side:
            region_side[name] = results[name].get("region_side")
    decision["region_side"] = region_side
    gaps: dict[str, dict[str, float | None]] = {}
    for name, side in region_side.items():
        if isinstance(side, Mapping):
            china_block = side.get("china")
            americas_block = side.get("americas")
            china_gap = (
                china_block.get("gap")
                if isinstance(china_block, Mapping)
                else None
            )
            americas_gap = (
                americas_block.get("gap")
                if isinstance(americas_block, Mapping)
                else None
            )
        else:
            china_gap = None
            americas_gap = None
        gaps[name] = {"china": china_gap, "americas": americas_gap}
    decision["china_americas_gaps"] = gaps
    return decision


def watch_match_block(
    results: Mapping[str, dict], match_ids: Sequence[str]
) -> dict:
    """Collect per-map watch predictions for specific matches.

    For every config and watched match id, extracts the played eval
    rows of ``result["_merged"]`` whose ``match_id`` matches (compared
    as ``str``) and reports each map's side-A win probability
    ``p_team1 = tmp_p0 + tmp_p1`` (temperature kind).

    Args:
        results: Mapping config name -> :func:`evaluate_config`
            result (must carry ``_merged``).
        match_ids: The match ids to watch (compared as strings; an
            integer id in the data still matches its string form).

    Returns:
        A dict ``{config_name: {match_id_str: [row, ...]}}`` where each
        row is ``{"map_index", "map_name", "team1_id", "team2_id",
        "p_team1", "outcome_ordinal"}`` in the merged table's order; a
        match with no played eval rows maps to ``[]``.

    Raises:
        KeyError: If ``_merged`` or a required column is missing.
    """
    watch: dict[str, dict[str, list[dict]]] = {}
    for name, result in results.items():
        merged = result.get("_merged")
        per_match: dict[str, list[dict]] = {
            str(match_id): [] for match_id in match_ids
        }
        if merged is not None and len(merged) > 0:
            merged_ids = merged["match_id"].astype(str).to_numpy()
            for match_id in match_ids:
                mask = merged_ids == str(match_id)
                if not bool(mask.any()):
                    continue
                frame = merged.loc[mask]
                rows: list[dict] = []
                for item in frame.itertuples(index=False):
                    p_team1 = float(item.tmp_p0) + float(item.tmp_p1)
                    rows.append(
                        {
                            "map_index": int(item.map_index),
                            "map_name": item.map_name,
                            "team1_id": item.team1_id,
                            "team2_id": item.team2_id,
                            "p_team1": p_team1,
                            "outcome_ordinal": int(
                                item.outcome_ordinal
                            ),
                        }
                    )
                per_match[str(match_id)] = rows
        watch[name] = per_match
    return watch


def m48c_decision_block(
    results: Mapping[str, dict],
    bootstrap_m48c: Mapping[str, dict],
    arms: Sequence[str],
    watch_ids: Sequence[str],
) -> dict:
    """Assemble the M48c adoption decision block against m48_sep_wide.

    Applies :func:`m48b_decision_block` (which inherits the task-113
    R1-R6 rule with the R1 cross-or-all branch and the N3 R5
    skip/vacuous handling) with baseline ``"m48_sep_wide"``, then adds
    the calibration table, the per-window cross-temperature table, the
    watch-match table and the adopted model-form name.

    Args:
        results: Mapping config name -> :func:`evaluate_config`
            result (must include ``m48_sep_wide`` and every arm).
        bootstrap_m48c: The dedicated bootstrap block built with
            baseline ``"m48_sep_wide"`` over the baseline plus arms.
        arms: The M48c arm names in candidate tie-break order.
        watch_ids: Match ids to report in the watch-match table.

    Returns:
        The decision dict from :func:`m48b_decision_block` plus:
        ``calibration`` (config -> subset in ``("within_region",
        "cross_region", "international")`` -> ``{"slope", "ece",
        "log_loss"}`` for ``sd50``, the baseline and every arm present);
        ``cross_temperatures`` (cross arms only: arm -> list of
        per-window ``{"index", "temperature", "cross_temperature",
        "n_cross_oof", "cross_log_offset",
        "cross_log_offset_by_prior_sd"}``); ``watch_matches`` (config ->
        match id -> per-map rows for ``sd50``, the baseline and every
        arm present); and ``adopted_model_form`` (``adopted``, or
        ``"m48_sep_wide"`` when ``adopted`` is ``None``).

    Raises:
        ValueError: If the candidate list is invalid or a bootstrap
            input is malformed (propagated from
            ``decide_region_feature``).
        KeyError: If a required result key is missing.
    """
    baseline_name = "m48_sep_wide"
    decision = m48b_decision_block(results, bootstrap_m48c, arms)
    calibration: dict[str, dict[str, dict[str, object]]] = {}
    for name in ("sd50", baseline_name, *arms):
        if name not in results:
            continue
        map_temp = results[name]["map"]["temperature"]
        calibration[name] = {
            subset: {
                "slope": map_temp[subset]["calibration_slope"],
                "ece": map_temp[subset]["ece"],
                "log_loss": map_temp[subset]["log_loss"],
            }
            for subset in (
                "within_region",
                "cross_region",
                "international",
            )
        }
    cross_temperatures: dict[str, list[dict]] = {}
    for arm in arms:
        windows = results[arm].get("_windows", [])
        if not windows or "cross_temperature" not in windows[0]:
            continue
        cross_temperatures[arm] = [
            {
                "index": int(item["index"]),
                "temperature": float(item["temperature"]),
                "cross_temperature": float(
                    item["cross_temperature"]
                ),
                "n_cross_oof": int(item["n_cross_oof"]),
                "cross_log_offset": float(item["cross_log_offset"]),
                "cross_log_offset_by_prior_sd": dict(
                    item["cross_log_offset_by_prior_sd"]
                ),
            }
            for item in windows
        ]
    watched_results = {
        name: results[name]
        for name in ("sd50", baseline_name, *arms)
        if name in results
    }
    decision["calibration"] = calibration
    decision["cross_temperatures"] = cross_temperatures
    decision["watch_matches"] = watch_match_block(
        watched_results, watch_ids
    )
    decision["adopted_model_form"] = (
        decision["adopted"]
        if decision.get("adopted") is not None
        else baseline_name
    )
    return decision


def _lambda_diagnostic_block(
    results: Mapping[str, dict],
    configs: Sequence[region_splits.ModelConfig],
    bootstrap: Mapping[str, dict],
    baseline_name: str,
) -> dict:
    """Build the D8 lambda-diagnostic comparison table.

    Args:
        results: Mapping config name -> :func:`evaluate_config`
            result.
        configs: The configs built by :func:`build_configs`.
        bootstrap: The block from :func:`bootstrap_block`.
        baseline_name: The baseline config name (e.g. ``"sd50"``).

    Returns:
        A dict ``{"diagnostic_only": True, "baseline": baseline_name,
        "configs": {name: {"region_offset_prior_sd", "l2_lambda",
        "log_loss": {...}, "delta_vs_baseline": {...}}}}`` covering
        the ``l2_lambda != 1.0`` configs.

    Raises:
        KeyError: If a diagnostic config result is missing.
    """
    baseline_map = results[baseline_name]["map"]["temperature"]
    table: dict = {}
    for config in configs:
        if float(config.l2_lambda) == 1.0:
            continue
        name = config.name
        map_temp = results[name]["map"]["temperature"]
        losses = {
            subset: map_temp[subset]["log_loss"]
            for subset in ("cross_region", "within_region", "all")
        }
        label = f"{name}_minus_{baseline_name}"
        deltas: dict = {}
        for subset in ("cross_region", "within_region", "all"):
            point = _delta(
                losses[subset],
                baseline_map[subset]["log_loss"],
            )
            boot = (
                bootstrap.get(label, {})
                .get("map", {})
                .get(subset, {})
                .get("map_log_loss", {})
            )
            deltas[subset] = {
                "point": point,
                "ci95_low": boot.get("ci95_low"),
                "ci95_high": boot.get("ci95_high"),
            }
        table[name] = {
            "region_offset_prior_sd": float(
                config.meta["region_offset_prior_sd"]
            ),
            "l2_lambda": float(config.l2_lambda),
            "log_loss": losses,
            "delta_vs_baseline": deltas,
        }
    return {
        "diagnostic_only": True,
        "baseline": baseline_name,
        "configs": table,
    }


def _sanitize_json(value: object) -> object:
    """Convert a report value into strict finite JSON-safe data.

    Recursively converts mappings, lists/tuples, numpy scalars and
    arrays, ``pandas.Timestamp`` values, and replaces any non-finite
    float (NaN/inf) with ``None``.

    Args:
        value: The value to sanitize.

    Returns:
        A plain Python JSON-serializable value (dict/list/str/int/
        float/bool/None).

    Raises:
        Nothing (unknown objects fall back to ``str``).
    """
    if isinstance(value, Mapping):
        return {
            str(key): _sanitize_json(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_sanitize_json(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _sanitize_json(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return float(value)
        return None
    if isinstance(value, (int, str)) or value is None:
        return value
    return str(value)


def _resolve_report_path(
    args: argparse.Namespace, output_dir: Path
) -> Path:
    """Resolve and validate the JSON report output path.

    Args:
        args: The parsed CLI namespace.
        output_dir: The resolved output directory.

    Returns:
        The report path as a ``Path``.

    Raises:
        ValueError: If the filename ends in ``_model.json`` (a model
            artifact name; this driver writes no model artifacts).
    """
    if args.report_path is None:
        path = (
            output_dir
            / args.version
            / "region_split_evaluation_report.json"
        )
    else:
        path = Path(args.report_path)
    if path.name.endswith("_model.json"):
        raise ValueError(
            f"report path {str(path)!r} must not end in '_model.json' "
            "(this driver writes no model artifacts)"
        )
    return path


def _resolve_dump_dir(path: str | Path) -> Path:
    """Resolve and validate the ``--dump-predictions`` directory.

    Args:
        path: The raw directory path from the CLI.

    Returns:
        The resolved absolute ``Path``.

    Raises:
        ValueError: If the path resolves inside ``<repo>/data/v1``.
    """
    resolved = Path(path).resolve()
    repo_root = Path(__file__).resolve().parents[1]
    forbidden = (repo_root / "data" / "v1").resolve()
    if resolved == forbidden or forbidden in resolved.parents:
        raise ValueError(
            f"--dump-predictions path {str(path)!r} resolves inside "
            "data/v1; refusing to write there"
        )
    return resolved


def write_prediction_dumps(
    results: Mapping[str, dict], out_dir: Path
) -> list[str]:
    """Write per-config map and series prediction CSVs (D11).

    Creates ``out_dir`` if missing. For each config writes
    ``<config>_maps.csv`` (played eval rows in canonical order with
    identity, split, window and both probability kinds) and
    ``<config>_series.csv`` (temperature-kind known-veto series, with
    ``p_0..p_{K-1}`` columns where ``K`` is the maximum series length;
    columns beyond a row's own series length are blank).

    Args:
        results: Mapping config name -> :func:`evaluate_config`
            result (must carry ``_merged`` and ``_series_temp``).
        out_dir: The output directory for the CSV dumps.

    Returns:
        The list of written file paths as strings, maps then series per
        config, in ``results`` order.

    Raises:
        KeyError: If a result is missing a required frame or column.
        OSError: If the directory or a file cannot be written.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    map_columns = [
        "match_id",
        "map_index",
        "date",
        "event_name",
        "event_kind",
        "pair_kind",
        "team1_id",
        "team2_id",
        "map_name",
        "outcome_ordinal",
        "window_index",
        "ord_p0",
        "ord_p1",
        "ord_p2",
        "ord_p3",
        "tmp_p0",
        "tmp_p1",
        "tmp_p2",
        "tmp_p3",
    ]
    series_base_columns = [
        "match_id",
        "best_of",
        "true_index",
        "p_a_series",
    ]
    written: list[str] = []
    for name, result in results.items():
        merged = result["_merged"]
        map_path = out_path / f"{name}_maps.csv"
        merged[map_columns].to_csv(map_path, index=False)
        written.append(str(map_path))
        series_df = result.get("_series_temp")
        series_records: list[dict] = []
        max_k = 0
        if series_df is not None and len(series_df) > 0:
            max_k = int(series_df["best_of"].max())
            for row in series_df.itertuples(index=False):
                probs = list(row.probs)
                record: dict = {
                    "match_id": row.match_id,
                    "best_of": int(row.best_of),
                    "true_index": int(row.true_index),
                    "p_a_series": float(row.p_a_series),
                }
                for j in range(max_k):
                    record[f"p_{j}"] = (
                        float(probs[j]) if j < len(probs) else None
                    )
                series_records.append(record)
        series_columns = series_base_columns + [
            f"p_{j}" for j in range(max_k)
        ]
        series_out = pd.DataFrame(
            series_records, columns=series_columns
        )
        series_path = out_path / f"{name}_series.csv"
        series_out.to_csv(series_path, index=False)
        written.append(str(series_path))
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Run the region-split evaluation end to end and write the report.

    Args:
        argv: The argument list to parse (``None`` means
            ``sys.argv[1:]``).

    Returns:
        ``0`` on success.

    Raises:
        ValueError: If ``--bootstrap-draws`` is not positive, the
            report path is invalid, a dump directory resolves inside
            ``data/v1``, an M48/M48b/M48c arm is unknown, a league row is
            tagged cross, or any feature/model/metric step fails
            (propagated).
        KeyError: If a required table column is missing (propagated).
        FileNotFoundError: If an input table is missing (propagated).
        OSError: If the report cannot be written.
    """
    start_time = time.perf_counter()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.bootstrap_draws < 1:
        raise ValueError(
            "--bootstrap-draws must be positive, got "
            f"{args.bootstrap_draws}"
        )
    output_dir = Path(args.output_dir)
    report_path = _resolve_report_path(args, output_dir)
    dump_dir = (
        _resolve_dump_dir(args.dump_predictions)
        if args.dump_predictions is not None
        else None
    )
    m48_arms = (
        _parse_m48_arms(args.m48_arms) if args.m48 else ()
    )
    m48b_arms = (
        _parse_m48b_arms(args.m48b_arms) if args.m48b else ()
    )
    m48c_arms = (
        _parse_m48c_arms(args.m48c_arms) if args.m48c else ()
    )
    watch_ids = [
        part.strip()
        for part in str(args.watch_matches).split(",")
        if part.strip()
    ]
    tables = load_tables(output_dir, args.version)
    matches_df = tables[0]
    maps_df = tables[1]
    labels_df = tables[2]
    veto_df = tables[4]
    feature_rows, series_rows, exclusions = build_feature_rows(
        matches_df, maps_df, labels_df, veto_df
    )
    match_dates = matches_df[["match_id", "date"]].reset_index(drop=True)
    windows = region_splits.build_windows(
        match_dates,
        args.eval_start,
        args.refit_days,
        args.eval_end,
    )
    if args.max_windows is not None:
        windows = windows[: args.max_windows]
    parsed_feature_dates = asof.parse_date_column(feature_rows["date"])
    in_window_feature = _window_mask(parsed_feature_dates, windows)
    is_played = feature_rows["is_played"].to_numpy(dtype=bool)
    feature_eval_rows = feature_rows[
        is_played & in_window_feature
    ].reset_index(drop=True)
    if args.no_series or len(series_rows) == 0:
        series_eval_rows = series_rows.iloc[0:0].reset_index(drop=True)
    else:
        parsed_series_dates = asof.parse_date_column(series_rows["date"])
        in_window_series = _window_mask(parsed_series_dates, windows)
        series_eval_rows = series_rows[
            in_window_series
        ].reset_index(drop=True)
    configs = build_configs(args, tables)
    baseline_name = config_name(
        float(args.baseline_sd)
    )
    team_regions = elo.team_league_regions(matches_df)
    results: dict[str, dict] = {}
    for config in configs:
        results[config.name] = evaluate_config(
            config,
            feature_rows,
            series_eval_rows,
            match_dates,
            windows,
            not args.no_series,
            team_regions=team_regions,
        )
    bootstrap = bootstrap_block(
        results,
        feature_eval_rows,
        series_eval_rows,
        baseline_name,
        args.bootstrap_draws,
        args.seed,
    )
    sd_decision = sd_decision_block(results, bootstrap, args)
    config_by_name = {config.name: config for config in configs}
    configs_report: dict = {}
    runtime_configs: dict = {}
    for name, result in results.items():
        config_obj = config_by_name[name]
        config_entry = {
            "meta": result["meta"],
            "l2_lambda": result["l2_lambda"],
            "feature_seconds": result["feature_seconds"],
            "fit_seconds_total": result["fit_seconds_total"],
            "temperatures": result["temperatures"],
            "map": result["map"],
            "series": result["series"],
            "per_event": result["per_event"],
            "feature_names": list(
                config_obj.feature_names or _shared.FEATURE_NAMES
            ),
        }
        if "region_side" in result:
            config_entry["region_side"] = result["region_side"]
        if (
            name in m48_arms
            or name in m48b_arms
            or name in m48c_arms
            or (args.m48b and name == "m48_sep_wide")
            or (args.m48c and name == "m48_sep_wide")
        ):
            config_entry["windows"] = result["_windows"]
        configs_report[name] = config_entry
        runtime_configs[name] = {
            "feature_seconds": result["feature_seconds"],
            "fit_seconds_total": result["fit_seconds_total"],
        }
    n_unplayed = int(
        (~feature_rows["is_played"].to_numpy(dtype=bool)).sum()
    )
    report: dict = {
        "version": args.version,
        "generated_by": "drivers.evaluate_region_splits",
        "design": {
            "eval_start": args.eval_start,
            "eval_end": args.eval_end,
            "refit_days": int(args.refit_days),
            "n_windows": len(windows),
            "n_folds": int(splits.DEFAULT_N_FOLDS),
            "min_fold_block": int(splits.MIN_FOLD_BLOCK_MATCHES),
            "bootstrap_draws": int(args.bootstrap_draws),
            "seed": int(args.seed),
            "subsets": list(region_splits.SUBSETS),
            "caveats": list(_CAVEATS),
        },
        "data": {
            "n_feature_rows": len(feature_rows),
            "n_unplayed_rows": n_unplayed,
            "n_eval_maps": len(feature_eval_rows),
            "n_series_eval": len(series_eval_rows),
            "series_exclusions": exclusions,
            "subset_counts": {
                "map": _subset_counts(
                    feature_eval_rows, "n_maps"
                ),
                "series": _subset_counts(
                    series_eval_rows, "n_series"
                ),
            },
        },
        "windows": results[baseline_name]["_windows"],
        "configs": configs_report,
        "bootstrap": bootstrap,
        "sd_decision": sd_decision,
        "runtime": {
            "total_seconds": float(
                time.perf_counter() - start_time
            ),
            "configs": runtime_configs,
        },
    }
    if args.m48:
        report["m48_decision"] = m48_decision_block(
            results, bootstrap, baseline_name, m48_arms
        )
    if args.m48b:
        bootstrap_m48b = bootstrap_block(
            {
                name: results[name]
                for name in ("m48_sep_wide", *m48b_arms)
            },
            feature_eval_rows,
            series_eval_rows,
            "m48_sep_wide",
            args.bootstrap_draws,
            args.seed,
        )
        report["bootstrap_m48b"] = bootstrap_m48b
        report["m48b_decision"] = m48b_decision_block(
            results, bootstrap_m48b, m48b_arms
        )
    adopted_model_form: str | None = None
    if args.m48c:
        bootstrap_m48c = bootstrap_block(
            {
                name: results[name]
                for name in ("m48_sep_wide", *m48c_arms)
            },
            feature_eval_rows,
            series_eval_rows,
            "m48_sep_wide",
            args.bootstrap_draws,
            args.seed,
        )
        report["bootstrap_m48c"] = bootstrap_m48c
        m48c_decision = m48c_decision_block(
            results, bootstrap_m48c, m48c_arms, watch_ids
        )
        report["m48c_decision"] = m48c_decision
        adopted_model_form = m48c_decision["adopted_model_form"]
    if args.lambda_diagnostic:
        report["lambda_diagnostic"] = _lambda_diagnostic_block(
            results, configs, bootstrap, baseline_name
        )
    if dump_dir is not None:
        written = write_prediction_dumps(results, dump_dir)
        logger.info(
            "wrote %d prediction dump files to %s",
            len(written),
            dump_dir,
        )
    safe_report = _sanitize_json(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(safe_report, indent=2, sort_keys=True) + "\n"
    )
    logger.info(
        "region split evaluation complete: recommended_sd=%s "
        "change_default=%s n_eval_maps=%d n_series=%d report=%s",
        sd_decision.get("recommended_sd"),
        sd_decision.get("change_default"),
        len(feature_eval_rows),
        len(series_eval_rows),
        report_path,
    )
    if adopted_model_form is not None:
        logger.info(
            "M48c adopted model form: %s", adopted_model_form
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
