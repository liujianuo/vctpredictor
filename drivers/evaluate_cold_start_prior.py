"""Pre-registered cold-start prior backtest (M55c1, task 143).

Runs the production rolling evaluation (``m48_sep_wide``, temperature
arm) on the world corpus for the flat baseline, the player-based
cold-start prior arm (the shipped amended ``DEFAULT_PARAMS``), the
task-143 D4-anchor arm ``prior_d4`` (always run, non-gating; M55c2
confirmatory check), and (unless ``--no-exploratory``) the six
exploratory arms E1–E6, then applies the pre-registered adoption test
of task 143 plan §6 and writes a gitignored JSON report.

**M55c2 confirmatory run (D2).** ``prior_d4`` applies the task-143
pre-registered ``D4_PARAMS`` (the ``"as_of"`` activity anchor); the
gating ``prior`` arm uses the amended ``DEFAULT_PARAMS``
(``"region_last_map"``). The report adds ``priors_d4``,
``prior_change`` and the non-gating bootstrap comparisons
``prior_d4_minus_flat`` and ``prior_minus_prior_d4`` (same draws).
The verdict rule is unchanged: ``decide_adoption`` on ``prior`` vs
``flat``. The exploratory arms keep their override dicts and now
derive from the amended ``DEFAULT_PARAMS``.

**Pre-registered decision (must not change after the first real run).**
Probability kind ``temperature``, per-map four-way log loss
(``map_log_loss``), Δ = loss(prior) − loss(flat), paired
match-clustered percentile bootstrap (``make_cluster_draws`` +
``paired_bootstrap_delta``, draws default 10000, seed 2026 + subset
offset). Verdict is ``reject`` if the 95% CI of Δ has ``ci95_low > 0``
on the primary debut-window set P (clearly worse) **or** on the
overall set O (overall regression); otherwise ``adopt``. Binary log
loss, RPS, the ordinal kind, the secondary sets (S1–S3) and the
exploratory arms are reported and never gate.

**Sets.** P = played eval rows where exactly one side is among the 14
promoted Stage 2 keys; O = all played eval rows; S1 = rows involving
any of the 15 D2 keys (the 14 plus Trace ``12685@701027``); S2 = Trace
rows; S3 = rows within each promoted key's first three matches.
Bootstrap subset offsets: P = 0, O = 1, S1 = 2, S2 = 3, S3 = 4.

**Sanity check (D10).** On the full played feature rows the flat and
prior design matrices are compared column by column: only
``elo_differential`` and ``region_strength_diff`` may differ, rows
dated before ``--prior-from`` must be identical across all columns,
and one example debut row's values are recorded for both arms.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from drivers.cold_start_priors import (
    COLD_START_PRIOR_FROM,
    cohort_keys,
    compute_cold_start_priors,
    debut_requests,
    initial_ratings_from,
    load_compact,
)
from drivers.evaluate_region_splits import (
    _align_map_predictions,
    _sanitize_json,
    _window_mask,
    build_feature_rows,
    load_tables,
    make_model_form_config,
)
from evaluation import region_splits
from features import cold_start_prior as csp_prior
from models import _shared
from utils import asof

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_BOOTSTRAP_DRAWS = 10000
DEFAULT_SEED = 2026
ADOPTED_FORM = _shared.ADOPTED_MODEL_FORM
PROB_KIND = "temperature"
PRIMARY_METRIC = "map_log_loss"

# The 14 promoted Stage 2 debut feature keys (plan §2b/§6).
PROMOTED_KEYS = (
    "20603",
    "12784",
    "14478",
    "11232",
    "20085",
    "876",
    "19189",
    "623",
    "18299",
    "17167",
    "22142",
    "11001",
    "15072",
    "23141",
)
TRACE_KEY = "12685@701027"
D2_KEYS = PROMOTED_KEYS + (TRACE_KEY,)

# Pre-registered bootstrap subset order and offsets (plan §6).
SUBSET_ORDER = ("P", "O", "S1", "S2", "S3")
SUBSET_OFFSETS = {"P": 0, "O": 1, "S1": 2, "S2": 3, "S3": 4}
METRICS = ("map_log_loss", "map_binary_log_loss", "map_rps")
KINDS = tuple(region_splits.PROB_KINDS)
_ALLOWED_DIFFERING_COLUMNS = frozenset(
    {"elo_differential", _shared.REGION_STRENGTH_FEATURE}
)

_CAVEATS = {
    "coverage_skew": (
        "Backtest starters come almost entirely from tier-2 (69 of 70 "
        "traced starters); the league-player path is exercised mainly "
        "by Trace 12685@701027, not by the 14 promoted teams."
    ),
    "league_player_path_thin": (
        "The 6 rebuilt rosters expected in 2027 are mostly former "
        "league players; Kickoff 2027 is the real test of that path."
    ),
    "static_regions": (
        "Team league regions (elo.team_league_regions) are static over "
        "the whole corpus, the same convention as M48."
    ),
    "flat_ledger_anchor": (
        "The region anchor uses the flat league Elo mean (no priors) "
        "and the cohort gap comes from only four 2025-Ascension "
        "teams (ENVY 427, Dragon Ranger Gaming 11981, FULL SENSE "
        "4050, Nongshim RedForce 11060)."
    ),
    "roster_at_debut": (
        "Starters are the announced first-map roster of each key's "
        "first world match (lineup information, not a result)."
    ),
    "eval_only": (
        "Evaluation only: no live Predictor, export, pipeline, CI or "
        "site change; PRE_DEBUT_SPLIT stays '0'."
    ),
}

# Exploratory arms E1–E6 (plan §6): alternative PriorParams only.
_EXPLORATORY_ARMS = (
    ("e1_tier2_slope0", {"tier2_slope": 0.0}),
    ("e2_tier2_slope1", {"tier2_slope": 1.0}),
    ("e3_gap_zero", {"cohort_min": 10**9}),
    ("e4_anchor_only", {"anchor_only": True}),
    ("e5_add_region_strength", {"add_region_strength": True}),
    ("e6_shrink_n0_1p25", {"shrink_n0": 1.25}),
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the cold-start prior backtest command line.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (default
        ``"world"``), ``output_dir`` (default ``"data"``),
        ``tier2_dir`` (default ``None``, resolved to
        ``<output_dir>/tier2``), ``prior_from`` (default
        :data:`drivers.cold_start_priors.COLD_START_PRIOR_FROM`),
        ``eval_start`` (default
        ``region_splits.DEFAULT_EVAL_START``), ``refit_days``
        (default 7), ``bootstrap_draws`` (default 10000), ``seed``
        (default 2026), ``no_exploratory`` (flag) and ``report_path``
        (default ``None``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run the pre-registered cold-start prior backtest (M55c1)."
        )
    )
    parser.add_argument("--version", default="world")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--tier2-dir", default=None)
    parser.add_argument(
        "--prior-from", default=COLD_START_PRIOR_FROM
    )
    parser.add_argument(
        "--eval-start", default=region_splits.DEFAULT_EVAL_START
    )
    parser.add_argument(
        "--refit-days",
        type=int,
        default=region_splits.DEFAULT_REFIT_DAYS,
    )
    parser.add_argument(
        "--bootstrap-draws",
        type=int,
        default=DEFAULT_BOOTSTRAP_DRAWS,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--no-exploratory", action="store_true"
    )
    parser.add_argument("--report-path", default=None)
    return parser.parse_args(argv)


def resolve_report_path(
    report_path: str | Path | None,
    output_dir: str | Path,
    version: str,
) -> Path:
    """Resolve and validate the JSON report output path.

    Args:
        report_path: The explicit ``--report-path`` value, or ``None``
            for the default
            ``<output_dir>/<version>/cold_start_prior_evaluation_report.json``.
        output_dir: The parent output directory.
        version: The dataset version subdirectory name.

    Returns:
        The report path as a ``Path``.

    Raises:
        ValueError: If the filename ends in ``_model.json`` (this
            driver writes no model artifacts).
    """
    if report_path is None:
        path = (
            Path(output_dir)
            / version
            / "cold_start_prior_evaluation_report.json"
        )
    else:
        path = Path(report_path)
    if path.name.endswith("_model.json"):
        raise ValueError(
            f"report path {str(path)!r} must not end in '_model.json' "
            "(this driver writes no model artifacts)"
        )
    return path


def decide_adoption(primary: dict, overall: dict) -> dict:
    """Apply the pre-registered adoption rule to two bootstrap results.

    The rule (plan §6): ``reject`` when the primary set's Δ 95% CI has
    ``ci95_low > 0`` (clearly worse) or the overall set's Δ 95% CI has
    ``ci95_low > 0`` (overall regression); otherwise ``adopt``. Only
    the temperature four-way log-loss comparison enters here.

    Args:
        primary: The ``paired_bootstrap_delta`` dict for the prior vs
            flat comparison on the primary set P (``map_log_loss``,
            temperature kind).
        overall: The ``paired_bootstrap_delta`` dict for the same
            comparison on the overall set O.

    Returns:
        A dict with ``clearly_worse`` (bool), ``overall_regression``
        (bool), ``verdict`` (``"adopt"`` or ``"reject"``), ``primary``
        and ``overall`` (the input dicts echoed unchanged).

    Raises:
        ValueError: If either input dict lacks a finite numeric
            ``ci95_low`` (an empty subset cannot be decided).
    """
    lows = []
    for label, entry in (("primary", primary), ("overall", overall)):
        if not isinstance(entry, dict) or "ci95_low" not in entry:
            raise ValueError(
                f"{label} bootstrap result has no 'ci95_low'"
            )
        low = entry["ci95_low"]
        if (
            low is None
            or isinstance(low, bool)
            or not isinstance(low, (int, float))
            or not math.isfinite(float(low))
        ):
            raise ValueError(
                f"{label} bootstrap ci95_low is not a finite number: "
                f"{low!r}"
            )
        lows.append(float(low))
    clearly_worse = lows[0] > 0.0
    overall_regression = lows[1] > 0.0
    verdict = (
        "reject" if (clearly_worse or overall_regression) else "adopt"
    )
    return {
        "clearly_worse": bool(clearly_worse),
        "overall_regression": bool(overall_regression),
        "verdict": verdict,
        "primary": primary,
        "overall": overall,
    }


def subset_masks(
    frame: pd.DataFrame,
    promoted_keys: Sequence[str] = PROMOTED_KEYS,
    trace_key: str = TRACE_KEY,
) -> dict[str, np.ndarray]:
    """Return the boolean row masks for the five report subsets.

    - ``P``: exactly one side is among the promoted keys.
    - ``O``: every row.
    - ``S1``: at least one side is among the promoted keys or Trace.
    - ``S2``: at least one side is Trace.
    - ``S3``: rows where a promoted key is on one side and the match is
      among that key's first three matches (ordered by match date and
      match id).

    Args:
        frame: A played row table carrying ``team1_id``, ``team2_id``,
            ``match_id`` and ``date``.
        promoted_keys: The promoted debut keys (default the 14 keys of
            plan §2b).
        trace_key: The rebuilt-identity key (default Trace).

    Returns:
        A dict mapping each name in :data:`SUBSET_ORDER` to a boolean
        numpy array aligned to ``frame``.

    Raises:
        KeyError: If a required column is missing (propagated from
            pandas column access).
        ValueError: If a date cannot be parsed (propagated from
            :func:`utils.asof.parse_date_column`).
    """
    team1 = frame["team1_id"].astype(str).to_numpy()
    team2 = frame["team2_id"].astype(str).to_numpy()
    promoted = {str(key) for key in promoted_keys}
    trace = str(trace_key)
    d2 = promoted | {trace}
    in1_p = np.array([value in promoted for value in team1], dtype=bool)
    in2_p = np.array([value in promoted for value in team2], dtype=bool)
    in1_d2 = np.array([value in d2 for value in team1], dtype=bool)
    in2_d2 = np.array([value in d2 for value in team2], dtype=bool)
    primary = in1_p ^ in2_p
    overall = np.ones(len(frame), dtype=bool)
    s1 = in1_d2 | in2_d2
    s2 = (team1 == trace) | (team2 == trace)
    parsed = asof.parse_date_column(frame["date"])
    match_ids = frame["match_id"].astype(str).to_numpy()
    s3 = np.zeros(len(frame), dtype=bool)
    for key in promoted:
        involves = (team1 == key) | (team2 == key)
        if not bool(involves.any()):
            continue
        positions = np.flatnonzero(involves)
        order = sorted(
            positions.tolist(),
            key=lambda i: (
                pd.Timestamp(parsed.iloc[i]).to_datetime64(),
                match_ids[i],
            ),
        )
        first_ids: list[str] = []
        for i in order:
            if match_ids[i] not in first_ids:
                first_ids.append(match_ids[i])
            if len(first_ids) == 3:
                break
        first_set = set(first_ids)
        s3 |= involves & np.array(
            [mid in first_set for mid in match_ids], dtype=bool
        )
    return {
        "P": primary,
        "O": overall,
        "S1": s1,
        "S2": s2,
        "S3": s3,
    }


def _mean_or_none(
    values: np.ndarray, mask: np.ndarray
) -> float | None:
    """Return the mean of ``values[mask]`` or ``None`` when empty.

    Args:
        values: The per-row array.
        mask: The boolean subset mask aligned to ``values``.

    Returns:
        The float mean over the masked rows, or ``None`` if no row is
        selected.

    Raises:
        IndexError: If ``values`` and ``mask`` lengths disagree
            (propagated from numpy indexing).
    """
    count = int(mask.sum())
    if count == 0:
        return None
    return float(np.mean(values[mask]))


def feature_diff_check(
    X_flat: np.ndarray,
    X_prior: np.ndarray,
    feature_names: Sequence[str],
    played_rows: pd.DataFrame,
    prior_from: str,
    example_index: int,
) -> dict:
    """Run the D10 flat-vs-prior design-matrix sanity check.

    Lists the differing columns and their row counts, raises
    ``ValueError`` if any column other than ``elo_differential`` or
    ``region_strength_diff`` differs, asserts that every row dated
    before ``prior_from`` is identical across all columns, and records
    the example row's feature values for both arms.

    Args:
        X_flat: The flat ``(n, p)`` played-row design matrix.
        X_prior: The prior ``(n, p)`` played-row design matrix.
        feature_names: The ordered feature names (length ``p``).
        played_rows: The played feature-row table (needs ``date``,
            ``match_id``, ``map_index``, ``team1_id``, ``team2_id``).
        prior_from: The D2 debut cutoff date string.
        example_index: The row index of the example debut row.

    Returns:
        A dict with ``allowed_columns``, ``differing_columns`` (name ->
        row count), ``n_rows``, ``n_early_rows_before_prior_from``,
        ``early_rows_identical`` and ``example_row`` (the 14 values for
        both arms).

    Raises:
        ValueError: If the matrix shapes disagree, a non-allowed
            column differs, or a row dated before ``prior_from``
            differs between the arms.
    """
    names = list(feature_names)
    if X_flat.shape != X_prior.shape:
        raise ValueError(
            f"flat matrix shape {X_flat.shape} differs from prior "
            f"matrix shape {X_prior.shape}"
        )
    if X_flat.shape[1] != len(names):
        raise ValueError(
            f"matrix has {X_flat.shape[1]} columns but "
            f"{len(names)} feature names"
        )
    differing: dict[str, int] = {}
    for column_index, name in enumerate(names):
        flat_col = X_flat[:, column_index]
        prior_col = X_prior[:, column_index]
        differs = ~(
            (flat_col == prior_col)
            | (np.isnan(flat_col) & np.isnan(prior_col))
        )
        count = int(differs.sum())
        if count == 0:
            continue
        if name not in _ALLOWED_DIFFERING_COLUMNS:
            raise ValueError(
                f"feature column {name!r} differs between flat and "
                f"prior on {count} row(s); only "
                f"{sorted(_ALLOWED_DIFFERING_COLUMNS)} may differ"
            )
        differing[name] = count
    parsed = asof.parse_date_column(played_rows["date"])
    cutoff = asof.parse_query_date(prior_from)
    early = (parsed < cutoff).to_numpy(dtype=bool)
    if not np.array_equal(
        X_flat[early], X_prior[early], equal_nan=True
    ):
        raise ValueError(
            "flat and prior design matrices differ on rows dated "
            f"before {prior_from!r}"
        )
    row = played_rows.iloc[example_index]
    return {
        "allowed_columns": sorted(_ALLOWED_DIFFERING_COLUMNS),
        "differing_columns": differing,
        "n_rows": len(played_rows),
        "n_early_rows_before_prior_from": int(early.sum()),
        "early_rows_identical": True,
        "example_row": {
            "match_id": str(row["match_id"]),
            "map_index": int(row["map_index"]),
            "team1_id": str(row["team1_id"]),
            "team2_id": str(row["team2_id"]),
            "date": str(row["date"]),
            "feature_names": names,
            "flat": [float(value) for value in X_flat[example_index]],
            "prior": [
                float(value) for value in X_prior[example_index]
            ],
        },
    }


def _arm_metrics(
    losses: dict[str, dict[str, np.ndarray]],
    masks: dict[str, np.ndarray],
) -> dict:
    """Summarise one arm's per-row losses over every subset and kind.

    Args:
        losses: ``{kind: {metric: per-row array}}`` for the arm.
        masks: Subset name -> boolean row mask.

    Returns:
        A dict ``{subset: {kind: {metric: mean or None}}}``.

    Raises:
        KeyError: If a kind or metric is missing from ``losses``.
    """
    out: dict = {}
    for subset in SUBSET_ORDER:
        mask = masks[subset]
        per_kind: dict = {}
        for kind in KINDS:
            per_kind[kind] = {
                metric: _mean_or_none(losses[kind][metric], mask)
                for metric in METRICS
            }
        out[subset] = per_kind
    return out


def _bootstrap_block(
    arm_losses: dict[str, dict[str, dict[str, np.ndarray]]],
    masks: dict[str, np.ndarray],
    match_ids: np.ndarray,
    draws: int,
    seed: int,
    baseline_name: str = "flat",
    extra_comparisons: Sequence[tuple[str, str, str]] = (),
) -> dict:
    """Build the paired bootstrap block for every arm vs the baseline.

    For each subset, one draw matrix is generated from the subset's
    match clusters with seed ``seed + SUBSET_OFFSETS[subset]`` and
    shared by every comparison and metric (common random numbers).
    Δ is ``loss(arm) - loss(baseline)`` per row.

    Args:
        arm_losses: ``{arm_name: {kind: {metric: per-row array}}}``
            aligned to the eval rows.
        masks: Subset name -> boolean row mask.
        match_ids: The match id per eval row.
        draws: Number of bootstrap draws.
        seed: The base RNG seed.
        baseline_name: The baseline arm name.
        extra_comparisons: Additional ``(label, arm_a, arm_b)`` paired
            comparisons evaluated on the same draw matrices (M55c2
            D2: ``prior_minus_prior_d4``).

    Returns:
        A dict ``{comparison_label: {subset: {...}}}`` where each
        subset entry holds ``n_rows``, ``n_clusters``, ``n_draws`` and
        per-kind, per-metric ``paired_bootstrap_delta`` dicts (null
        fields when the subset is empty).

    Raises:
        ValueError: If ``draws`` is not positive or loss arrays are
            misaligned (propagated from
            ``evaluation.region_splits``).
    """
    comparisons = [
        (f"{name}_minus_{baseline_name}", name, baseline_name)
        for name in arm_losses
        if name != baseline_name
    ]
    comparisons.extend(extra_comparisons)
    block: dict = {}
    for subset in SUBSET_ORDER:
        mask = masks[subset]
        n_rows = int(mask.sum())
        if n_rows > 0:
            subset_ids = match_ids[mask]
            inverse, counts, idx = region_splits.make_cluster_draws(
                subset_ids,
                draws,
                int(seed) + SUBSET_OFFSETS[subset],
            )
            n_clusters = len(counts)
        else:
            inverse = counts = idx = None
            n_clusters = 0
        for label, name_a, name_b in comparisons:
            entry: dict = {
                "n_rows": n_rows,
                "n_clusters": int(n_clusters),
                "n_draws": int(draws),
            }
            for kind in KINDS:
                per_metric: dict = {}
                for metric in METRICS:
                    if n_rows == 0:
                        per_metric[metric] = {
                            "point": None,
                            "mean": None,
                            "ci95_low": None,
                            "ci95_high": None,
                            "p_delta_lt_0": None,
                        }
                        continue
                    losses_a = arm_losses[name_a][kind][metric]
                    losses_b = arm_losses[name_b][kind][metric]
                    per_metric[metric] = (
                        region_splits.paired_bootstrap_delta(
                            losses_a[mask],
                            losses_b[mask],
                            inverse,
                            counts,
                            idx,
                        )
                    )
                entry[kind] = per_metric
            block.setdefault(label, {})[subset] = entry
    return block


def _per_team_block(
    merged: pd.DataFrame,
    losses_flat_temp: np.ndarray,
    losses_prior_temp: np.ndarray,
    keys: Sequence[str] = D2_KEYS,
) -> dict:
    """Build the per-key maps / wins / temperature log-loss table.

    For each D2 key, selects every eval row where the key is on either
    side and reports the map count, the count of maps that side won
    (``outcome_ordinal < 2`` for team 1, ``>= 2`` for team 2), and the
    mean temperature four-way log loss for the flat and prior arms.

    Args:
        merged: The aligned eval row table (needs ``team1_id``,
            ``team2_id``, ``outcome_ordinal``).
        losses_flat_temp: Flat per-row temperature ``map_log_loss``.
        losses_prior_temp: Prior per-row temperature
            ``map_log_loss``.
        keys: The feature keys to report on (default the 15 D2 keys).

    Returns:
        A dict mapping each key to ``maps``, ``map_wins``,
        ``flat_log_loss`` and ``prior_log_loss`` (losses ``None`` when
        the key has no eval row).

    Raises:
        KeyError: If a required column is missing (propagated from
            pandas).
    """
    team1 = merged["team1_id"].astype(str).to_numpy()
    team2 = merged["team2_id"].astype(str).to_numpy()
    outcomes = merged["outcome_ordinal"].to_numpy(dtype=int)
    out: dict = {}
    for key in keys:
        key_str = str(key)
        involves = (team1 == key_str) | (team2 == key_str)
        n_maps = int(involves.sum())
        wins = (
            ((team1 == key_str) & (outcomes < 2))
            | ((team2 == key_str) & (outcomes >= 2))
        )
        out[key_str] = {
            "maps": n_maps,
            "map_wins": int((wins & involves).sum()),
            "flat_log_loss": _mean_or_none(
                losses_flat_temp, involves
            ),
            "prior_log_loss": _mean_or_none(
                losses_prior_temp, involves
            ),
        }
    return out


def _priors_report(
    requests: Sequence, priors: dict
) -> dict:
    """Serialise the per-key priors and starter values for the report.

    Args:
        requests: The :class:`drivers.cold_start_priors.PriorRequest`
            list in request order.
        priors: Mapping key ->
            :class:`features.cold_start_prior.ColdStartPrior`.

    Returns:
        A dict mapping each key to the name, region, ``t_k``, starters
        (with source / last team / ``x_i``), ``n_valued``,
        ``raw_mean``, ``region_mean``, ``cohort_gap``, ``anchor``,
        ``weight`` and ``prior``.

    Raises:
        KeyError: If a request key is absent from ``priors``.
    """
    out: dict = {}
    for request in requests:
        prior = priors[request.key]
        out[request.key] = {
            "name": request.team_name,
            "region": prior.region,
            "t_k": str(prior.as_of),
            "starters": [
                {
                    "player_id": starter.player_id,
                    "source": starter.source,
                    "team_id": starter.team_id,
                    "team_region": starter.team_region,
                    "x_i": starter.value,
                }
                for starter in prior.starters
            ],
            "n_valued": prior.n_valued,
            "raw_mean": prior.raw_mean,
            "region_mean": prior.region_mean,
            "cohort_gap": prior.cohort_gap,
            "anchor": prior.anchor,
            "weight": prior.weight,
            "prior": prior.prior,
        }
    return out


def _prior_change_report(
    priors: dict,
    priors_d4: dict,
) -> dict:
    """Summarise the amended-vs-D4 prior differences for the report.

    Args:
        priors: Amended ``DEFAULT_PARAMS`` priors keyed by feature key.
        priors_d4: Task-143 ``D4_PARAMS`` priors keyed by feature key.

    Returns:
        A dict with ``n_keys``, ``n_changed`` (keys whose absolute
        difference exceeds ``1e-9``), ``max_abs_diff`` and ``per_key``
        (sorted by key; entries carry ``key``, ``prior_d4``, ``prior``
        and ``diff = prior - prior_d4``).

    Raises:
        KeyError: If a key is absent from ``priors_d4`` (propagated
            from dict access).
    """
    per_key = []
    max_abs_diff = 0.0
    n_changed = 0
    for key in sorted(set(priors) | set(priors_d4)):
        prior_value = float(priors[key].prior)
        d4_value = float(priors_d4[key].prior)
        diff = prior_value - d4_value
        if abs(diff) > 1e-9:
            n_changed += 1
        max_abs_diff = max(max_abs_diff, abs(diff))
        per_key.append(
            {
                "key": str(key),
                "prior_d4": d4_value,
                "prior": prior_value,
                "diff": diff,
            }
        )
    return {
        "n_keys": len(per_key),
        "n_changed": n_changed,
        "max_abs_diff": max_abs_diff,
        "per_key": per_key,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the cold-start prior backtest and write the JSON report.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        ``0`` on success (whatever the adoption verdict).

    Raises:
        ValueError: If ``--bootstrap-draws`` is not positive or the
            report path ends in ``_model.json`` (propagated from
            :func:`resolve_report_path`).
        FileNotFoundError: If the world tables or the tier-2 compact
            artifact are missing.
        ValueError / KeyError: On a malformed table or artifact, a
            design-matrix violation in :func:`feature_diff_check`, or
            a rolling-evaluation failure.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    start_time = time.perf_counter()
    args = parse_args(argv)
    if int(args.bootstrap_draws) < 1:
        raise ValueError(
            "--bootstrap-draws must be positive, got "
            f"{args.bootstrap_draws}"
        )
    output_dir = Path(args.output_dir)
    tier2_dir = (
        Path(args.tier2_dir)
        if args.tier2_dir is not None
        else output_dir / "tier2"
    )
    report_path = resolve_report_path(
        args.report_path, output_dir, args.version
    )
    tables = load_tables(output_dir, args.version)
    matches_df, maps_df, labels_df, pms_df, veto_df = tables
    compact = load_compact(tier2_dir)
    feature_rows, _series_rows, _exclusions = build_feature_rows(
        matches_df, maps_df, labels_df, veto_df
    )
    played_rows = feature_rows.loc[
        feature_rows["is_played"].to_numpy(dtype=bool)
    ].reset_index(drop=True)
    match_dates = matches_df[["match_id", "date"]].reset_index(drop=True)
    windows = region_splits.build_windows(
        match_dates, args.eval_start, int(args.refit_days)
    )
    parsed_played_dates = asof.parse_date_column(played_rows["date"])
    in_window = _window_mask(parsed_played_dates, windows)
    eval_rows = played_rows[in_window].reset_index(drop=True)
    requests = debut_requests(
        matches_df, pms_df, args.prior_from
    )
    priors = compute_cold_start_priors(
        requests,
        matches_df,
        maps_df,
        pms_df,
        compact,
        prior_from=args.prior_from,
    )
    priors_d4 = compute_cold_start_priors(
        requests,
        matches_df,
        maps_df,
        pms_df,
        compact,
        csp_prior.D4_PARAMS,
        prior_from=args.prior_from,
    )
    prior_ratings = initial_ratings_from(priors)
    prior_d4_ratings = initial_ratings_from(priors_d4)
    form = _shared.MODEL_FORM_SPECS[ADOPTED_FORM]
    region_spec = _shared.M48_FEATURE_SPECS[form.feature_set]
    feature_names = _shared.region_feature_names(region_spec)
    flat_config = make_model_form_config(
        ADOPTED_FORM, form, matches_df, maps_df, pms_df
    )
    prior_config = make_model_form_config(
        ADOPTED_FORM,
        form,
        matches_df,
        maps_df,
        pms_df,
        initial_ratings=prior_ratings,
    )
    prior_d4_config = make_model_form_config(
        ADOPTED_FORM,
        form,
        matches_df,
        maps_df,
        pms_df,
        initial_ratings=prior_d4_ratings,
    )
    arm_configs: list[tuple[str, region_splits.ModelConfig]] = [
        ("flat", flat_config),
        ("prior", prior_config),
        ("prior_d4", prior_d4_config),
    ]
    if not args.no_exploratory:
        for arm_name, overrides in _EXPLORATORY_ARMS:
            arm_params = dataclasses.replace(
                csp_prior.DEFAULT_PARAMS, **overrides
            )
            arm_priors = compute_cold_start_priors(
                requests,
                matches_df,
                maps_df,
                pms_df,
                compact,
                arm_params,
                prior_from=args.prior_from,
            )
            arm_ratings = initial_ratings_from(arm_priors)
            arm_configs.append(
                (
                    arm_name,
                    make_model_form_config(
                        ADOPTED_FORM,
                        form,
                        matches_df,
                        maps_df,
                        pms_df,
                        initial_ratings=arm_ratings,
                    ),
                )
            )
    X_flat = flat_config.feature_fn(played_rows)
    X_prior = prior_config.feature_fn(played_rows)
    X_prior_d4 = prior_d4_config.feature_fn(played_rows)
    team1_all = played_rows["team1_id"].astype(str).to_numpy()
    team2_all = played_rows["team2_id"].astype(str).to_numpy()
    d2_set = set(D2_KEYS)
    debut_mask = np.array(
        [
            (a in d2_set) or (b in d2_set)
            for a, b in zip(team1_all, team2_all)
        ],
        dtype=bool,
    )
    example_index = (
        int(np.flatnonzero(debut_mask)[0])
        if bool(debut_mask.any())
        else 0
    )
    diff_check = feature_diff_check(
        X_flat,
        X_prior,
        feature_names,
        played_rows,
        args.prior_from,
        example_index,
    )
    masks = subset_masks(eval_rows)
    arm_losses: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    merged_by_arm: dict[str, pd.DataFrame] = {}
    for arm_name, config in arm_configs:
        X = None
        if arm_name == "flat":
            X = X_flat
        elif arm_name == "prior":
            X = X_prior
        elif arm_name == "prior_d4":
            X = X_prior_d4
        run = region_splits.run_rolling_evaluation(
            played_rows, match_dates, windows, config, X=X
        )
        merged = _align_map_predictions(
            run["predictions"], eval_rows
        )
        merged_by_arm[arm_name] = merged
        y_values = merged["outcome_ordinal"].to_numpy(dtype=int)
        arm_losses[arm_name] = {}
        for kind, prefix in (
            ("ordinal", "ord"),
            ("temperature", "tmp"),
        ):
            probs = merged[
                [f"{prefix}_p{i}" for i in range(4)]
            ].to_numpy(dtype=float)
            arm_losses[arm_name][kind] = (
                region_splits.map_row_losses(probs, y_values)
            )
    arms_report = {
        arm_name: _arm_metrics(losses, masks)
        for arm_name, losses in arm_losses.items()
    }
    bootstrap = _bootstrap_block(
        arm_losses,
        masks,
        eval_rows["match_id"].to_numpy(),
        int(args.bootstrap_draws),
        int(args.seed),
        extra_comparisons=(
            ("prior_minus_prior_d4", "prior", "prior_d4"),
        ),
    )
    primary_boot = bootstrap["prior_minus_flat"]["P"][PROB_KIND][
        PRIMARY_METRIC
    ]
    overall_boot = bootstrap["prior_minus_flat"]["O"][PROB_KIND][
        PRIMARY_METRIC
    ]
    decision = decide_adoption(primary_boot, overall_boot)
    adoption = {
        "probability_kind": PROB_KIND,
        "metric": PRIMARY_METRIC,
        "rule": (
            "reject iff ci95_low > 0 on P (clearly worse) or on O "
            "(overall regression); otherwise adopt"
        ),
        "clearly_worse": decision["clearly_worse"],
        "overall_regression": decision["overall_regression"],
        "verdict": decision["verdict"],
        "primary": decision["primary"],
        "overall": decision["overall"],
        "n_primary_maps": int(masks["P"].sum()),
        "n_overall_maps": int(masks["O"].sum()),
    }
    subset_counts = {
        subset: {
            "n_maps": int(masks[subset].sum()),
            "n_matches": int(
                eval_rows.loc[
                    masks[subset], "match_id"
                ].nunique()
            ),
        }
        for subset in SUBSET_ORDER
    }
    cohort = cohort_keys(
        matches_df, compact, args.prior_from,
        [request.key for request in requests],
    )
    gap_by_as_of: dict = {}
    for request in requests:
        prior = priors[request.key]
        gap_by_as_of[str(prior.as_of)] = float(prior.cohort_gap)
    merged_flat = merged_by_arm["flat"]
    flat_temp_loss = arm_losses["flat"]["temperature"][
        PRIMARY_METRIC
    ]
    prior_temp_loss = arm_losses["prior"]["temperature"][
        PRIMARY_METRIC
    ]
    params_dict = dataclasses.asdict(csp_prior.DEFAULT_PARAMS)
    params_dict["ascension_2025_event_ids"] = list(
        params_dict["ascension_2025_event_ids"]
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "params": params_dict,
        "prior_from": args.prior_from,
        "eval_start": args.eval_start,
        "refit_days": int(args.refit_days),
        "bootstrap_draws": int(args.bootstrap_draws),
        "seed": int(args.seed),
        "n_windows": len(windows),
        "priors": _priors_report(requests, priors),
        "priors_d4": _priors_report(requests, priors_d4),
        "prior_change": _prior_change_report(priors, priors_d4),
        "cohort": {
            "keys": list(cohort),
            "gap_by_as_of": gap_by_as_of,
        },
        "subsets": subset_counts,
        "arms": arms_report,
        "bootstrap": bootstrap,
        "per_team": _per_team_block(
            merged_flat, flat_temp_loss, prior_temp_loss
        ),
        "adoption": adoption,
        "feature_diff_check": diff_check,
        "runtime_seconds": float(
            time.perf_counter() - start_time
        ),
        "caveats": dict(_CAVEATS),
    }
    safe_report = _sanitize_json(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(safe_report, indent=2, sort_keys=True) + "\n"
    )
    logger.info(
        "cold-start prior verdict=%s primary_delta=%.6f "
        "primary_ci95=[%.6f, %.6f] overall_delta=%.6f "
        "overall_ci95=[%.6f, %.6f] n_primary_maps=%d",
        adoption["verdict"],
        primary_boot["point"],
        primary_boot["ci95_low"],
        primary_boot["ci95_high"],
        overall_boot["point"],
        overall_boot["ci95_low"],
        overall_boot["ci95_high"],
        adoption["n_primary_maps"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
