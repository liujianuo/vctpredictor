"""Cross-region forecast evaluation driver (M47.1b / M49 slice).

Evaluates the M47.1b map model on a held-out international event
(Champions 2026 by default) with a model fitted strictly before the
event's cutoff, and runs the same diagnostics on a validation window
(Masters London 2026 by default). Everything runs in-process: the driver
writes **no model artifacts** (only the JSON evaluation report).

Windows
-------
For each ``(cutoff, event)`` window the driver:

1. computes ``splits.split_matches_before(matches_df, cutoff)``;
2. builds the train rows (``split="train"``) and the eval rows
   (``split="test"`` filtered to ``event_name == event``) through
   ``evaluation.harness.build_held_out_maps``, raising if the eval rows
   are empty or any eval row is dated before the cutoff;
3. tags each eval row ``"cross"`` (two known, different league regions)
   or ``"same"``;
4. scores the arms (``four_way_baseline`` and
   ``ordinal_offset_temperature`` for Champions; the pure-Elo grid for
   both; the diagnostic ``l2_lambda`` grid for London only) on subsets
   ``{all, cross, same}``;
5. runs a paired match-level bootstrap of the four-way log-loss and RPS
   deltas of ``ordinal_offset`` minus ``ordinal_no_offset`` (and the
   temperature arm minus ``ordinal_no_offset`` when present), and the
   ``p_A`` spread per ordinal arm.

The report also carries the connectivity block for both cutoffs, the
as-of offset trajectory over the Champions match days, and the runtime
block (the Champions fit-as-of-cutoff sequence and single-row feature
vector timings).

Exit codes
----------
- ``0`` on success (the one-line summary is logged).
- Any hard failure raises and propagates (drivers doctrine): missing
  tables, an empty event window, an eval row before the cutoff, an
  invalid report path, or any downstream feature/model error.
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

from drivers import evaluate, training_data
from evaluation import harness
from features import elo
from models import _shared, ordinal_logit, temperature_scaling
from utils import asof, scoring, splits

logger = logging.getLogger(__name__)

# The pure-Elo diagnostic prior-SD grid (Elo points).
PURE_ELO_PRIOR_SDS = (0.0, 25.0, 50.0, 100.0, 200.0)

# The London-only diagnostic l2_lambda grid (never run on Champions).
LAMBDA_GRID = (1.0, 0.3, 0.1, 0.03)

# Elo logistic scale (same as features.elo._expected_score).
_ELO_SCALE = math.log(10.0) / 400.0

# Probability clip epsilon for the binary log loss.
_PROB_CLIP_EPS = 1e-12

# Subsets every arm's metrics are reported on.
_SUBSETS = ("all", "cross", "same")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the evaluate_cross_region.py command line.

    Args:
        argv: The argument list to parse; ``None`` (default) uses
            ``sys.argv[1:]``. Passed explicitly so tests can exercise
            the flags without touching ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (str, default
        ``"world2026"``), ``output_dir`` (str, default ``"data"``),
        ``cutoff`` (str, default ``"2026-09-24"``), ``event_name``
        (str, default ``"Valorant Champions 2026"``),
        ``validation_cutoff`` (str, default ``"2026-06-05"``),
        ``validation_event`` (str, default
        ``"Valorant Masters London 2026"``), ``report_path`` (str or
        ``None``; ``None`` resolves to
        ``<output_dir>/<version>/cross_region_evaluation_report.json``),
        ``bootstrap_draws`` (int, default 2000) and ``seed`` (int,
        default 0).

    Raises:
        SystemExit: On invalid argparse input (unknown flag,
            non-integer ``--bootstrap-draws``/``--seed``).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the M47.1b cross-region map model on Champions "
            "2026 and a validation window; write a JSON report."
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
        "--cutoff",
        default="2026-09-24",
        help="held-out cutoff date (default: 2026-09-24)",
    )
    parser.add_argument(
        "--event-name",
        default="Valorant Champions 2026",
        help="held-out event name (default: Valorant Champions 2026)",
    )
    parser.add_argument(
        "--validation-cutoff",
        default="2026-06-05",
        help="validation cutoff date (default: 2026-06-05)",
    )
    parser.add_argument(
        "--validation-event",
        default="Valorant Masters London 2026",
        help="validation event name (default: Valorant Masters London 2026)",
    )
    parser.add_argument(
        "--report-path",
        default=None,
        help=(
            "output JSON report path (default: "
            "<output-dir>/<version>/cross_region_evaluation_report.json; "
            "must not end in _model.json)"
        ),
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
    return parser.parse_args(argv)


def load_tables(
    output_dir: Path, version: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the four materialised tables the evaluation needs.

    Uses the same loaders as :mod:`drivers.evaluate`, including the
    identity-re-keyed matches table the feature builders require.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under.
        version: The dataset version subdirectory name.

    Returns:
        A ``(matches_df, maps_df, labels_df, player_map_stats_df)``
        tuple.

    Raises:
        FileNotFoundError: If any table (or ``team_identities.parquet``
            for the re-keyed matches) is missing (propagated from the
            ``drivers.evaluate`` loaders).
        ValueError / KeyError: On a stale or malformed identity table
            (propagated from ``drivers.identity_keys.rekey_matches``).
    """
    matches_df = evaluate.load_feature_matches_table(output_dir, version)
    maps_df = evaluate.load_maps_table(output_dir, version)
    labels_df = evaluate.load_labels_table(output_dir, version)
    pms_df = evaluate.load_player_map_stats_table(output_dir, version)
    return matches_df, maps_df, labels_df, pms_df


def _sigmoid(x: float) -> float:
    """Return the logistic sigmoid of a scalar, computed stably.

    Args:
        x: The scalar logit.

    Returns:
        ``1 / (1 + exp(-x))`` as a ``float`` in ``(0, 1)``.

    Raises:
        Nothing (total for finite inputs).
    """
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def _binary_log_loss(p_a: float, true_a: bool) -> float:
    """Return the binary map-winner log loss for one row.

    Args:
        p_a: The predicted probability that team 1 (side A) wins.
        true_a: Whether side A actually won the map.

    Returns:
        The negative log likelihood (clipped probabilities keep it
        finite).

    Raises:
        Nothing.
    """
    p = min(max(float(p_a), _PROB_CLIP_EPS), 1.0 - _PROB_CLIP_EPS)
    if true_a:
        return -math.log(p)
    return -math.log(1.0 - p)


def _build_scored_frame(
    eval_rows: pd.DataFrame,
    probs: np.ndarray,
) -> pd.DataFrame:
    """Build a scored frame aligned to ``eval_rows`` from probabilities.

    Args:
        eval_rows: The eval row table (``match_id``, ``outcome_ordinal``
            and metadata needed for subsetting).
        probs: An ``(n, 4)`` array of category probabilities in
            ``harness.OUTCOME_LABELS`` order.

    Returns:
        A ``pandas.DataFrame`` with the identifying columns, the true
        ordinal, each row's ``region_tag`` and the four
        ``harness.PREDICTION_COLUMNS`` columns.

    Raises:
        ValueError: If ``probs`` does not have four columns or the row
            count does not match ``eval_rows``.
    """
    probs_arr = np.asarray(probs, dtype=float)
    if probs_arr.ndim != 2 or probs_arr.shape[1] != 4:
        raise ValueError(
            f"probs must be an (n, 4) array, got shape {probs_arr.shape}"
        )
    if probs_arr.shape[0] != len(eval_rows):
        raise ValueError(
            f"probs has {probs_arr.shape[0]} rows but eval_rows has "
            f"{len(eval_rows)}"
        )
    frame = eval_rows[
        [
            "match_id",
            "map_index",
            "date",
            "team1_id",
            "team2_id",
            "map_name",
            "outcome_ordinal",
            "region_tag",
        ]
    ].reset_index(drop=True).copy()
    for i, column in enumerate(harness.PREDICTION_COLUMNS):
        frame[column] = probs_arr[:, i]
    return frame


def _subset_mask(eval_rows: pd.DataFrame, subset: str) -> np.ndarray:
    """Return the boolean mask selecting one subset of eval rows.

    Args:
        eval_rows: The eval row table with a ``region_tag`` column.
        subset: One of ``"all"``, ``"cross"`` or ``"same"``.

    Returns:
        A boolean numpy array aligned to ``eval_rows``.

    Raises:
        ValueError: If ``subset`` is not one of the three known names.
    """
    if subset == "all":
        return np.ones(len(eval_rows), dtype=bool)
    if subset == "cross":
        return (
            eval_rows["region_tag"].to_numpy() == "cross"
        )
    if subset == "same":
        return (
            eval_rows["region_tag"].to_numpy() == "same"
        )
    raise ValueError(f"unknown subset {subset!r}")


def _four_way_metrics(
    scored_df: pd.DataFrame,
    mask: np.ndarray,
) -> dict:
    """Compute four-way and binary metrics on one subset of a scored frame.

    Mean RPS, mean four-way log loss and marginal binary accuracy are
    taken from :func:`evaluation.harness.build_evaluation_report` on
    the subset; the binary map-winner log loss and accuracy use
    ``p_A = p0 + p1`` against the side-A truth (ordinals 0/1).

    Args:
        scored_df: The scored frame for one arm.
        mask: The boolean subset mask aligned to ``scored_df``.

    Returns:
        A JSON-serializable dict with ``n_maps``, ``n_matches``,
        ``mean_rps``, ``mean_log_loss``, ``marginal_binary_accuracy``,
        ``binary_log_loss`` and ``binary_accuracy`` (or zero counts and
        ``None`` metrics when the subset is empty).

    Raises:
        ValueError: If a metric cannot be computed (propagated from
            :func:`evaluation.harness.build_evaluation_report` /
            :func:`utils.scoring`).
    """
    subset = scored_df.loc[mask].reset_index(drop=True)
    if subset.empty:
        return {
            "n_maps": 0,
            "n_matches": 0,
            "mean_rps": None,
            "mean_log_loss": None,
            "marginal_binary_accuracy": None,
            "binary_log_loss": None,
            "binary_accuracy": None,
        }
    report = harness.build_evaluation_report(subset)
    p_a = (
        subset[harness.PREDICTION_COLUMNS[0]].to_numpy(dtype=float)
        + subset[harness.PREDICTION_COLUMNS[1]].to_numpy(dtype=float)
    )
    true_a = subset["outcome_ordinal"].to_numpy() < 2
    losses = [
        _binary_log_loss(p, bool(t))
        for p, t in zip(p_a, true_a)
    ]
    correct = [
        (p >= 0.5) == bool(t) for p, t in zip(p_a, true_a)
    ]
    return {
        "n_maps": len(subset),
        "n_matches": int(subset["match_id"].nunique()),
        "mean_rps": float(report["mean_rps"]),
        "mean_log_loss": float(report["mean_log_loss"]),
        "marginal_binary_accuracy": float(
            report["marginal_binary_accuracy"]
        ),
        "binary_log_loss": float(np.mean(losses)),
        "binary_accuracy": float(np.mean(correct)),
    }


def _arm_metrics(
    scored_df: pd.DataFrame, eval_rows: pd.DataFrame
) -> dict:
    """Compute metrics for an arm over all, cross and same subsets.

    Args:
        scored_df: The scored frame for one arm.
        eval_rows: The eval rows (used for subset masks).

    Returns:
        A dict mapping each subset name to :func:`_four_way_metrics`'s
        dict.

    Raises:
        ValueError: If a metric computation fails (propagated).
    """
    return {
        subset: _four_way_metrics(
            scored_df, _subset_mask(eval_rows, subset)
        )
        for subset in _SUBSETS
    }


def _binary_metrics(
    eval_rows: pd.DataFrame,
    p_a: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """Compute binary map-winner metrics on one subset.

    Args:
        eval_rows: The eval row table (``outcome_ordinal``,
            ``match_id``).
        p_a: The ``(n,)`` predicted P(side A wins) array.
        mask: The boolean subset mask.

    Returns:
        A JSON-serializable dict with ``n_maps``, ``n_matches``,
        ``binary_log_loss`` and ``binary_accuracy`` (or zeros/``None``
        when the subset is empty).

    Raises:
        Nothing (the metric math is total for finite probabilities).
    """
    p = np.asarray(p_a, dtype=float)[mask]
    if len(p) == 0:
        return {
            "n_maps": 0,
            "n_matches": 0,
            "binary_log_loss": None,
            "binary_accuracy": None,
        }
    subset = eval_rows.loc[mask]
    true_a = subset["outcome_ordinal"].to_numpy() < 2
    losses = [
        _binary_log_loss(value, bool(truth))
        for value, truth in zip(p, true_a)
    ]
    correct = [
        (value >= 0.5) == bool(truth)
        for value, truth in zip(p, true_a)
    ]
    return {
        "n_maps": len(p),
        "n_matches": int(subset["match_id"].nunique()),
        "binary_log_loss": float(np.mean(losses)),
        "binary_accuracy": float(np.mean(correct)),
    }


def _p_a_spread(
    eval_rows: pd.DataFrame, probs: np.ndarray
) -> dict:
    """Summarise the spread of predicted ``p_A`` for one arm.

    Args:
        eval_rows: The eval rows (length alignment only).
        probs: An ``(n, 4)`` probability array in outcome order.

    Returns:
        A JSON-serializable dict with ``min``, ``median``, ``max`` and
        ``std`` (population std) of ``p_A = p0 + p1`` over all eval
        rows (or ``None`` values when empty).

    Raises:
        ValueError: If ``probs`` does not match ``eval_rows``.
    """
    arr = np.asarray(probs, dtype=float)
    if arr.shape[0] != len(eval_rows) or arr.ndim != 2:
        raise ValueError(
            "probs must be an (n, 4) array aligned to eval_rows"
        )
    if len(arr) == 0:
        return {
            "min": None,
            "median": None,
            "max": None,
            "std": None,
        }
    p_a = arr[:, 0] + arr[:, 1]
    return {
        "min": float(np.min(p_a)),
        "median": float(np.median(p_a)),
        "max": float(np.max(p_a)),
        "std": float(np.std(p_a)),
    }


def _row_four_way_losses(
    probs: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-row RPS and four-way log loss for an arm.

    Args:
        probs: An ``(n, 4)`` probability array.
        y: An ``(n,)`` array of true outcome ordinals.

    Returns:
        A ``(rps_losses, log_losses)`` tuple of ``(n,)`` float arrays.

    Raises:
        ValueError: If any row fails ``utils.scoring`` validation.
    """
    arr = np.asarray(probs, dtype=float)
    ys = np.asarray(y, dtype=int)
    rps_values = [
        scoring.rps(arr[i].tolist(), int(ys[i]))
        for i in range(len(ys))
    ]
    ll_values = [
        scoring.log_loss(arr[i].tolist(), int(ys[i]))
        for i in range(len(ys))
    ]
    return (
        np.asarray(rps_values, dtype=float),
        np.asarray(ll_values, dtype=float),
    )


def _paired_match_bootstrap(
    eval_rows: pd.DataFrame,
    losses_a: dict,
    losses_b: dict,
    mask: np.ndarray,
    draws: int,
    rng: np.random.Generator,
) -> dict:
    """Run a paired, match-level bootstrap of arm-A minus arm-B deltas.

    Resamples whole matches with replacement (a block bootstrap matching
    the split unit), pairing each drawn match's rows across both arms.
    Reports the full-sample point estimate, the bootstrap mean and the
    95% percentile CI for both RPS and four-way log loss.

    Args:
        eval_rows: The eval rows (needs ``match_id``).
        losses_a: Arm A's per-row losses dict with ``rps`` and
            ``log_loss`` arrays aligned to ``eval_rows``.
        losses_b: Arm B's per-row losses dict (same shape).
        mask: The boolean subset mask.
        draws: The number of bootstrap draws (must be positive).
        rng: The ``numpy.random.Generator`` supplying the draws.

    Returns:
        A JSON-serializable dict with ``n_maps``, ``n_matches``,
        ``n_draws`` and, for each of ``log_loss`` and ``rps``, the
        keys ``point_estimate``, ``mean``, ``ci95_low`` and
        ``ci95_high`` (or ``None`` values when the subset is empty).

    Raises:
        ValueError: If ``draws`` is not positive.
    """
    if draws < 1:
        raise ValueError(f"draws must be positive, got {draws}")
    subset_ids = eval_rows.loc[mask, "match_id"].to_numpy()
    if len(subset_ids) == 0:
        return {
            "n_maps": 0,
            "n_matches": 0,
            "n_draws": int(draws),
            "log_loss": None,
            "rps": None,
        }
    _unique_ids, inverse = np.unique(subset_ids, return_inverse=True)
    n_matches = int(inverse.max()) + 1
    counts = np.bincount(inverse, minlength=n_matches).astype(float)
    result = {
        "n_maps": len(subset_ids),
        "n_matches": n_matches,
        "n_draws": int(draws),
    }
    drawn = rng.integers(
        0, n_matches, size=(draws, n_matches)
    )
    total_rows = counts[drawn].sum(axis=1)
    for metric in ("log_loss", "rps"):
        arr_a = np.asarray(losses_a[metric], dtype=float)
        arr_b = np.asarray(losses_b[metric], dtype=float)
        point = float(arr_a[mask].mean() - arr_b[mask].mean())
        sum_a = np.bincount(
            inverse, weights=arr_a[mask], minlength=n_matches
        )
        sum_b = np.bincount(
            inverse, weights=arr_b[mask], minlength=n_matches
        )
        delta_draws = (
            sum_a[drawn].sum(axis=1) - sum_b[drawn].sum(axis=1)
        ) / total_rows
        low, high = np.percentile(delta_draws, [2.5, 97.5])
        result[metric] = {
            "point_estimate": point,
            "mean": float(np.mean(delta_draws)),
            "ci95_low": float(low),
            "ci95_high": float(high),
        }
    return result


def _bootstrap_block(
    eval_rows: pd.DataFrame,
    arm_losses: dict,
    comparisons: dict,
    draws: int,
    seed: int,
) -> dict:
    """Build the bootstrap block for all requested arm comparisons.

    Args:
        eval_rows: The eval rows.
        arm_losses: Mapping of arm name to its per-row losses dict.
        comparisons: Mapping of comparison label to
            ``(arm_a, arm_b)`` arm-name pairs.
        draws: The bootstrap draw count.
        seed: The RNG seed (a fresh ``default_rng(seed)`` per block).

    Returns:
        A dict ``{comparison: {subset: result}}`` where each result is
        :func:`_paired_match_bootstrap`'s dict.

    Raises:
        ValueError: If a comparison references an arm without stored
            losses, or ``draws`` is not positive.
    """
    rng = np.random.default_rng(seed)
    block: dict = {}
    for label, (arm_a, arm_b) in comparisons.items():
        if arm_a not in arm_losses or arm_b not in arm_losses:
            raise ValueError(
                f"bootstrap comparison {label!r} references missing "
                f"arm losses ({arm_a!r}, {arm_b!r})"
            )
        per_subset = {}
        for subset in ("all", "cross"):
            per_subset[subset] = _paired_match_bootstrap(
                eval_rows,
                arm_losses[arm_a],
                arm_losses[arm_b],
                _subset_mask(eval_rows, subset),
                draws,
                rng,
            )
        block[label] = per_subset
    return block


def _tag_region_pairs(
    eval_rows: pd.DataFrame, matches_df: pd.DataFrame
) -> pd.DataFrame:
    """Tag each eval row ``cross`` or ``same`` by team league regions.

    Args:
        eval_rows: The eval row table (needs ``team1_id``,
            ``team2_id``).
        matches_df: The materialised matches table (region metadata).

    Returns:
        A copy of ``eval_rows`` with a ``region_tag`` column whose value
        is ``"cross"`` when both teams have known, different league
        regions, else ``"same"``.

    Raises:
        ValueError: If a team spans multiple league regions
            (propagated from :func:`features.elo.team_league_regions`).
    """
    regions = elo.team_league_regions(matches_df)
    tags = []
    for row in eval_rows.itertuples(index=False):
        r1 = regions.get(row.team1_id)
        r2 = regions.get(row.team2_id)
        if r1 is not None and r2 is not None and r1 != r2:
            tags.append("cross")
        else:
            tags.append("same")
    tagged = eval_rows.copy()
    tagged["region_tag"] = tags
    return tagged


def _build_window_rows(
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    cutoff: str,
    event_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the train and event-filtered eval row tables for one window.

    Args:
        matches_df: The materialised matches table.
        maps_df: The materialised maps table.
        labels_df: The materialised labels table.
        splits_df: The window's splits table.
        cutoff: The window cutoff date string.
        event_name: The event name to keep in the eval rows.

    Returns:
        A ``(train_rows, eval_rows)`` tuple; ``eval_rows`` is tagged by
        :func:`_tag_region_pairs`.

    Raises:
        ValueError: If the event-filtered eval rows are empty, or if any
            eval row is dated strictly before ``cutoff`` (propagated or
            raised here).
    """
    train_rows = harness.build_held_out_maps(
        matches_df, maps_df, labels_df, splits_df, split="train"
    )
    test_rows = harness.build_held_out_maps(
        matches_df, maps_df, labels_df, splits_df, split="test"
    )
    event_by_match = matches_df[
        [asof.MATCH_ID_COL, "event_name"]
    ].drop_duplicates(asof.MATCH_ID_COL)
    merged = test_rows.merge(
        event_by_match, on=asof.MATCH_ID_COL, how="left"
    )
    eval_rows = merged[
        merged["event_name"] == event_name
    ].drop(columns=["event_name"]).reset_index(drop=True)
    if eval_rows.empty:
        raise ValueError(
            f"no test-split maps found for event {event_name!r} after "
            f"cutoff {cutoff!r}"
        )
    parsed = asof.parse_date_column(eval_rows[asof.DATE_COL])
    query = asof.parse_query_date(cutoff)
    if bool((parsed < query).any()):
        raise ValueError(
            f"eval rows for event {event_name!r} include a date before "
            f"cutoff {cutoff!r}"
        )
    return train_rows, _tag_region_pairs(eval_rows, matches_df)


def _prediction_matrix(probs: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert a sequence of probability vectors to a 2-D float array.

    Args:
        probs: A sequence of length-4 probability sequences.

    Returns:
        An ``(n, 4)`` numpy array of ``float``.

    Raises:
        ValueError: If any row does not have exactly four entries.
    """
    rows = [list(row) for row in probs]
    for row in rows:
        if len(row) != 4:
            raise ValueError(
                f"expected 4 probabilities per row, got {len(row)}"
            )
    return np.asarray(rows, dtype=float).reshape(len(rows), 4)


def _eval_etas(
    model: ordinal_logit.OrdinalLogitModel, X: np.ndarray
) -> np.ndarray:
    """Compute a fitted ordinal model's linear predictors for rows of X.

    Args:
        model: The fitted ordinal-logit model.
        X: The raw (unstandardized) design matrix.

    Returns:
        An ``(n,)`` float array of ``eta = x_standardized . beta``.

    Raises:
        ValueError: If ``X`` has the wrong number of columns (propagated
            from ``apply_standardizer``).
    """
    xs = ordinal_logit.apply_standardizer(
        X, model.standardizer_means, model.standardizer_stds
    )
    return np.asarray(xs @ model.coefficients, dtype=float)


def _ordinal_probs(
    model: ordinal_logit.OrdinalLogitModel, X: np.ndarray
) -> np.ndarray:
    """Predict four-way probabilities for every row of X with a model.

    Args:
        model: The fitted ordinal-logit model.
        X: The raw design matrix.

    Returns:
        An ``(n, 4)`` float array of probabilities.

    Raises:
        ValueError: If a row's feature length mismatches the model
            (propagated from :func:`models.ordinal_logit.predict_proba`).
    """
    return _prediction_matrix(
        [ordinal_logit.predict_proba(X[i], model) for i in range(len(X))]
    )


def _pure_elo_probs(
    eval_rows: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    prior_sd: float,
) -> np.ndarray:
    """Compute pure-Elo P(team1 wins) for every eval row.

    Args:
        eval_rows: The eval row table.
        matches_df: The materialised matches table.
        maps_df: The materialised maps table.
        prior_sd: The region-offset prior SD for the adjustment.

    Returns:
        An ``(n,)`` float array of P(side A wins) = ``sigmoid(s * (d +
        adj_sd))``.

    Raises:
        ValueError / KeyError: Propagated from the Elo and region-offset
            feature functions.
    """
    diffs = elo.batched_elo_differential(
        eval_rows,
        matches_df,
        maps_df,
        k=elo.DEFAULT_K,
        initial_rating=elo.INITIAL_RATING,
    )
    adjustment = elo.batched_region_offset_adjustment(
        eval_rows,
        matches_df,
        maps_df,
        k=elo.DEFAULT_K,
        initial_rating=elo.INITIAL_RATING,
        prior_sd=prior_sd,
    )
    raw = _ELO_SCALE * (diffs + adjustment)
    return np.asarray([_sigmoid(float(value)) for value in raw])


def _pure_elo_block(
    eval_rows: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
) -> dict:
    """Build the pure-Elo binary diagnostic arm block.

    Args:
        eval_rows: The eval row table.
        matches_df: The materialised matches table.
        maps_df: The materialised maps table.

    Returns:
        A dict keyed by the prior SD string (e.g. ``"0.0"``) mapping to
        ``{"metrics": {subset: {...}}}`` with binary metrics only.

    Raises:
        ValueError / KeyError: Propagated from the Elo helpers.
    """
    arms: dict = {}
    for prior_sd in PURE_ELO_PRIOR_SDS:
        p_a = _pure_elo_probs(eval_rows, matches_df, maps_df, prior_sd)
        arms[str(float(prior_sd))] = {
            "metrics": {
                subset: _binary_metrics(
                    eval_rows, p_a, _subset_mask(eval_rows, subset)
                )
                for subset in _SUBSETS
            }
        }
    return arms


def _lambda_grid_block(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    eval_rows: pd.DataFrame,
) -> dict:
    """Build the London-only diagnostic l2_lambda grid block.

    Args:
        X_train: The default-SD training design matrix.
        y_train: The training outcome ordinals.
        X_eval: The default-SD eval design matrix.
        eval_rows: The eval row table.

    Returns:
        A dict ``{"diagnostic_only": True, "lambdas": {...}}`` where
        each lambda key maps to its ``metrics`` and ``p_a_spread``.

    Raises:
        ValueError: Propagated from ``ordinal_logit.fit`` /
            :func:`_arm_metrics` on any invalid input.
    """
    lambdas: dict = {}
    for lam in LAMBDA_GRID:
        model = ordinal_logit.fit(
            X_train, y_train, l2_lambda=lam
        )
        probs = _ordinal_probs(model, X_eval)
        scored = _build_scored_frame(eval_rows, probs)
        lambdas[str(float(lam))] = {
            "metrics": _arm_metrics(scored, eval_rows),
            "p_a_spread": _p_a_spread(eval_rows, probs),
        }
    return {"diagnostic_only": True, "lambdas": lambdas}


def _region_offsets_dict(ro: elo.RegionOffsets) -> dict:
    """Convert a :class:`features.elo.RegionOffsets` to a JSON dict.

    Args:
        ro: The region-offsets result.

    Returns:
        A JSON-serializable dict with every dataclass field (components
        as lists of lists).

    Raises:
        Nothing.
    """
    data = dataclasses.asdict(ro)
    data["components"] = [
        list(component) for component in ro.components
    ]
    return data


def _team_graph_summary(
    matches_df: pd.DataFrame, cutoff: str
) -> dict:
    """Summarise the team graph over completed matches before a cutoff.

    Union-find over the feature-key team ids of every completed match
    dated strictly before ``cutoff``.

    Args:
        matches_df: The materialised matches table (feature-key ids,
            needs ``team1_id``, ``team2_id``, ``date``, ``status``).
        cutoff: The cutoff date string (strict ``<``).

    Returns:
        A dict with ``n_teams``, ``n_components`` and
        ``largest_component_size``.

    Raises:
        KeyError: If a required column is missing.
        ValueError: If a date is null/unparseable/timezone-aware or the
            cutoff is invalid (propagated from ``utils.asof``).
    """
    asof.require_columns(
        matches_df,
        (
            asof.TEAM1_ID_COL,
            asof.TEAM2_ID_COL,
            asof.DATE_COL,
            asof.STATUS_COL,
        ),
        "matches_df",
    )
    parsed = asof.parse_date_column(matches_df[asof.DATE_COL])
    query = asof.parse_query_date(cutoff)
    completed = matches_df[
        (matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS)
        & (parsed < query).to_numpy()
    ]
    parent: dict = {}

    def find(node: str) -> str:
        """Return the union-find root of ``node``.

        Args:
            node: A team id.

        Returns:
            The root team id.

        Raises:
            Nothing.
        """
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for row in completed.itertuples(index=False):
        a = getattr(row, asof.TEAM1_ID_COL)
        b = getattr(row, asof.TEAM2_ID_COL)
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a
    groups: dict = {}
    for team in list(parent):
        groups[find(team)] = groups.get(find(team), 0) + 1
    sizes = list(groups.values())
    return {
        "n_teams": len(parent),
        "n_components": len(sizes),
        "largest_component_size": max(sizes) if sizes else 0,
    }


def _connectivity_block(
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    cutoff: str,
) -> dict:
    """Build the connectivity block for one cutoff.

    Args:
        matches_df: The materialised matches table.
        maps_df: The materialised maps table.
        cutoff: The cutoff date string.

    Returns:
        A dict with ``cutoff``, ``region_offsets`` (the RegionOffsets as
        a dict) and ``team_graph`` (the team-graph summary).

    Raises:
        ValueError / KeyError: Propagated from the region-offset and
            team-graph helpers.
    """
    region_offsets = elo.region_offsets_as_of(
        cutoff, matches_df, maps_df
    )
    return {
        "cutoff": cutoff,
        "region_offsets": _region_offsets_dict(region_offsets),
        "team_graph": _team_graph_summary(matches_df, cutoff),
    }


def _offset_trajectory(
    eval_rows: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
) -> list[dict]:
    """Build the as-of offset trajectory over the Champions match days.

    Args:
        eval_rows: The Champions eval rows (their distinct days define
            the trajectory).
        matches_df: The materialised matches table.
        maps_df: The materialised maps table.

    Returns:
        A list of ``{"date", "offsets", "n_cross_maps"}`` dicts sorted
        by day (``YYYY-MM-DD``), one per distinct eval day.

    Raises:
        ValueError / KeyError: Propagated from the region-offset
            helpers.
    """
    parsed = asof.parse_date_column(eval_rows[asof.DATE_COL])
    days = sorted(parsed.dt.strftime("%Y-%m-%d").unique().tolist())
    trajectory = []
    for day in days:
        ro = elo.region_offsets_as_of(day, matches_df, maps_df)
        trajectory.append(
            {
                "date": day,
                "offsets": ro.offsets,
                "n_cross_maps": int(ro.n_cross_maps),
            }
        )
    return trajectory


def _single_row_timing(
    eval_rows: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    pms_df: pd.DataFrame,
) -> dict:
    """Measure single-row ``build_feature_vector`` timing on cross rows.

    Up to five Champions cross-region eval rows are timed for both the
    default region-offset prior SD (first call after clearing the
    memo cache, then a memoised second call) and ``prior_sd=0.0``.

    Args:
        eval_rows: The Champions eval rows.
        matches_df: The materialised matches table.
        maps_df: The materialised maps table.
        pms_df: The materialised player_map_stats table.

    Returns:
        A JSON-serializable dict with ``n_rows`` and, for
        ``default_sd`` and ``sd_zero``, the mean first-call and
        memoised-call seconds.

    Raises:
        ValueError / KeyError: Propagated from the feature builder on
            any invalid feature input.
    """
    cross_rows = eval_rows[
        eval_rows["region_tag"] == "cross"
    ].head(5)
    n_rows = len(cross_rows)
    results = {
        "n_rows": int(n_rows),
        "default_sd": {
            "first_call_mean_seconds": 0.0,
            "memoised_call_mean_seconds": 0.0,
        },
        "sd_zero": {
            "first_call_mean_seconds": 0.0,
            "memoised_call_mean_seconds": 0.0,
        },
    }
    if n_rows == 0:
        return results
    for label, prior_sd in (
        ("default_sd", elo.REGION_OFFSET_PRIOR_SD),
        ("sd_zero", 0.0),
    ):
        first_times = []
        memo_times = []
        for row in cross_rows.itertuples(index=False):
            elo._REGION_OFFSET_CACHE.clear()
            start = time.perf_counter()
            _shared.build_feature_vector(
                row.team1_id,
                row.team2_id,
                row.map_name,
                row.date,
                matches_df,
                maps_df,
                pms_df,
                region_offset_prior_sd=prior_sd,
            )
            first_times.append(time.perf_counter() - start)
            start = time.perf_counter()
            _shared.build_feature_vector(
                row.team1_id,
                row.team2_id,
                row.map_name,
                row.date,
                matches_df,
                maps_df,
                pms_df,
                region_offset_prior_sd=prior_sd,
            )
            memo_times.append(time.perf_counter() - start)
        results[label] = {
            "first_call_mean_seconds": float(np.mean(first_times)),
            "memoised_call_mean_seconds": float(np.mean(memo_times)),
        }
    return results


def _evaluate_window(
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    pms_df: pd.DataFrame,
    *,
    cutoff: str,
    event_name: str,
    bootstrap_draws: int,
    seed: int,
    with_baseline: bool,
    with_temperature: bool,
    with_lambda_grid: bool,
    measure_fit_cost: bool = False,
) -> tuple[dict, pd.DataFrame]:
    """Evaluate every arm on one ``(cutoff, event)`` window.

    Args:
        matches_df: The materialised matches table.
        maps_df: The materialised maps table.
        labels_df: The materialised labels table.
        pms_df: The materialised player_map_stats table.
        cutoff: The window cutoff date string.
        event_name: The held-out event name.
        bootstrap_draws: Bootstrap draw count.
        seed: Bootstrap RNG seed.
        with_baseline: Whether to score the four-way baseline arm.
        with_temperature: Whether to fit and score the temperature arm.
        with_lambda_grid: Whether to score the diagnostic l2_lambda grid.
        measure_fit_cost: Whether to time the fit-as-of-cutoff sequence.

    Returns:
        A ``(report, eval_rows)`` tuple; ``report`` is the JSON-ready
        window dict and ``eval_rows`` is the tagged eval row table.

    Raises:
        ValueError / KeyError: Propagated from the split, feature,
            model and metric helpers on any invalid input or empty
            event window.
    """
    fit_cost: dict = {}
    if measure_fit_cost:
        start = time.perf_counter()
    splits_df = splits.split_matches_before(matches_df, cutoff)
    if measure_fit_cost:
        fit_cost["splits"] = time.perf_counter() - start

    train_rows, eval_rows = _build_window_rows(
        matches_df, maps_df, labels_df, splits_df, cutoff, event_name
    )
    y_train = train_rows["outcome_ordinal"].to_numpy(dtype=int)
    arms: dict = {}
    arm_losses: dict = {}
    p_a_spreads: dict = {}

    if with_baseline:
        baseline_fn = harness.four_way_baseline_model
        baseline_probs = _prediction_matrix(
            [
                baseline_fn(
                    row.team1_id,
                    row.team2_id,
                    row.map_name,
                    row.date,
                    matches_df,
                    maps_df,
                )
                for row in eval_rows.itertuples(index=False)
            ]
        )
        scored = _build_scored_frame(eval_rows, baseline_probs)
        arms["four_way_baseline"] = {
            "metrics": _arm_metrics(scored, eval_rows),
        }
        rps_l, ll_l = _row_four_way_losses(
            baseline_probs,
            eval_rows["outcome_ordinal"].to_numpy(dtype=int),
        )
        arm_losses["four_way_baseline"] = {
            "rps": rps_l,
            "log_loss": ll_l,
        }

    X_train_zero = _shared.build_feature_matrix(
        train_rows,
        matches_df,
        maps_df,
        pms_df,
        region_offset_prior_sd=0.0,
    )
    X_eval_zero = _shared.build_feature_matrix(
        eval_rows,
        matches_df,
        maps_df,
        pms_df,
        region_offset_prior_sd=0.0,
    )
    model_zero = ordinal_logit.fit(X_train_zero, y_train)
    probs_zero = _ordinal_probs(model_zero, X_eval_zero)
    scored_zero = _build_scored_frame(eval_rows, probs_zero)
    arms["ordinal_no_offset"] = {
        "metrics": _arm_metrics(scored_zero, eval_rows),
    }
    p_a_spreads["ordinal_no_offset"] = _p_a_spread(
        eval_rows, probs_zero
    )
    rps_l, ll_l = _row_four_way_losses(
        probs_zero, eval_rows["outcome_ordinal"].to_numpy(dtype=int)
    )
    arm_losses["ordinal_no_offset"] = {"rps": rps_l, "log_loss": ll_l}

    if measure_fit_cost:
        start = time.perf_counter()
    X_train_offset = _shared.build_feature_matrix(
        train_rows, matches_df, maps_df, pms_df
    )
    if measure_fit_cost:
        fit_cost["train_matrix"] = time.perf_counter() - start
    X_eval_offset = _shared.build_feature_matrix(
        eval_rows, matches_df, maps_df, pms_df
    )
    if measure_fit_cost:
        start = time.perf_counter()
    model_offset = ordinal_logit.fit(X_train_offset, y_train)
    if measure_fit_cost:
        fit_cost["ordinal_fit"] = time.perf_counter() - start
    probs_offset = _ordinal_probs(model_offset, X_eval_offset)
    scored_offset = _build_scored_frame(eval_rows, probs_offset)
    arms["ordinal_offset"] = {
        "metrics": _arm_metrics(scored_offset, eval_rows),
    }
    p_a_spreads["ordinal_offset"] = _p_a_spread(
        eval_rows, probs_offset
    )
    rps_l, ll_l = _row_four_way_losses(
        probs_offset, eval_rows["outcome_ordinal"].to_numpy(dtype=int)
    )
    arm_losses["ordinal_offset"] = {"rps": rps_l, "log_loss": ll_l}

    if with_temperature:
        if measure_fit_cost:
            start = time.perf_counter()
        oof_df, coverage = training_data.assemble_out_of_fold_eta_rows(
            matches_df, maps_df, labels_df, splits_df, pms_df
        )
        temperature_fit = temperature_scaling.fit_temperature(
            oof_df["eta"].to_numpy(dtype=float),
            oof_df[["theta1", "theta2", "theta3"]].to_numpy(
                dtype=float
            ),
            oof_df["outcome_ordinal"].to_numpy(dtype=int),
        )
        if measure_fit_cost:
            fit_cost["oof_temperature"] = time.perf_counter() - start
        temperature = float(temperature_fit["temperature"])
        etas = _eval_etas(model_offset, X_eval_offset)
        probs_temp = _prediction_matrix(
            [
                temperature_scaling.predict_proba_with_temperature(
                    float(eta),
                    model_offset.thresholds,
                    temperature,
                )
                for eta in etas
            ]
        )
        scored_temp = _build_scored_frame(eval_rows, probs_temp)
        oof_coverage = {
            "train_matches": int(coverage["train_matches"]),
            "covered_matches": int(coverage["covered_matches"]),
            "warmup_excluded_count": int(
                coverage["warmup_excluded_count"]
            ),
        }
        arms["ordinal_offset_temperature"] = {
            "metrics": _arm_metrics(scored_temp, eval_rows),
            "temperature": temperature,
            "calibration_nll_at_t1": float(
                temperature_fit["calibration_nll_at_t1"]
            ),
            "calibration_nll_at_t_star": float(
                temperature_fit["calibration_nll_at_t_star"]
            ),
            "oof_coverage": oof_coverage,
        }
        p_a_spreads["ordinal_offset_temperature"] = _p_a_spread(
            eval_rows, probs_temp
        )
        rps_l, ll_l = _row_four_way_losses(
            probs_temp,
            eval_rows["outcome_ordinal"].to_numpy(dtype=int),
        )
        arm_losses["ordinal_offset_temperature"] = {
            "rps": rps_l,
            "log_loss": ll_l,
        }

    arms["pure_elo"] = _pure_elo_block(eval_rows, matches_df, maps_df)

    if with_lambda_grid:
        arms["ordinal_offset_lambda_grid"] = _lambda_grid_block(
            X_train_offset, y_train, X_eval_offset, eval_rows
        )

    comparisons = {
        "ordinal_offset_minus_ordinal_no_offset": (
            "ordinal_offset",
            "ordinal_no_offset",
        )
    }
    if with_temperature:
        comparisons[
            "ordinal_offset_temperature_minus_ordinal_no_offset"
        ] = ("ordinal_offset_temperature", "ordinal_no_offset")
    bootstrap = _bootstrap_block(
        eval_rows,
        arm_losses,
        comparisons,
        bootstrap_draws,
        seed,
    )
    report = {
        "cutoff": cutoff,
        "event_name": event_name,
        "n_train_maps": len(train_rows),
        "n_train_matches": int(train_rows["match_id"].nunique()),
        "n_eval_maps": len(eval_rows),
        "n_eval_matches": int(eval_rows["match_id"].nunique()),
        "subset_counts": {
            subset: {
                "n_maps": int(_subset_mask(eval_rows, subset).sum()),
                "n_matches": int(
                    eval_rows.loc[
                        _subset_mask(eval_rows, subset), "match_id"
                    ].nunique()
                ),
            }
            for subset in _SUBSETS
        },
        "arms": arms,
        "p_a_spread": p_a_spreads,
        "bootstrap": bootstrap,
    }
    if measure_fit_cost:
        fit_cost["total"] = float(sum(fit_cost.values()))
        report["fit_cost_seconds"] = {
            "total": float(fit_cost["total"]),
            "splits": float(fit_cost["splits"]),
            "train_matrix": float(fit_cost["train_matrix"]),
            "ordinal_fit": float(fit_cost["ordinal_fit"]),
            "oof_temperature": float(fit_cost["oof_temperature"]),
        }
    return report, eval_rows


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
            / "cross_region_evaluation_report.json"
        )
    else:
        path = Path(args.report_path)
    if path.name.endswith("_model.json"):
        raise ValueError(
            f"report path {str(path)!r} must not end in '_model.json' "
            "(this driver writes no model artifacts)"
        )
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the cross-region evaluation end to end and write the report.

    Args:
        argv: The argument list to parse (``None`` means
            ``sys.argv[1:]``).

    Returns:
        ``0`` on success.

    Raises:
        ValueError: If ``--bootstrap-draws`` is not positive, the
            report path ends in ``_model.json``, an event window is
            empty or has pre-cutoff rows, or any metric/model
            computation fails (propagated).
        KeyError: If a required table column is missing (propagated).
        FileNotFoundError: If an input table is missing (propagated).
        OSError: If the report cannot be written.
    """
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
    matches_df, maps_df, labels_df, pms_df = load_tables(
        output_dir, args.version
    )

    champions_report, champions_eval_rows = _evaluate_window(
        matches_df,
        maps_df,
        labels_df,
        pms_df,
        cutoff=args.cutoff,
        event_name=args.event_name,
        bootstrap_draws=args.bootstrap_draws,
        seed=args.seed,
        with_baseline=True,
        with_temperature=True,
        with_lambda_grid=False,
        measure_fit_cost=True,
    )
    validation_report, _validation_eval_rows = _evaluate_window(
        matches_df,
        maps_df,
        labels_df,
        pms_df,
        cutoff=args.validation_cutoff,
        event_name=args.validation_event,
        bootstrap_draws=args.bootstrap_draws,
        seed=args.seed,
        with_baseline=False,
        with_temperature=False,
        with_lambda_grid=True,
    )
    connectivity = {
        "champions": _connectivity_block(
            matches_df, maps_df, args.cutoff
        ),
        "validation": _connectivity_block(
            matches_df, maps_df, args.validation_cutoff
        ),
    }
    trajectory = _offset_trajectory(
        champions_eval_rows, matches_df, maps_df
    )
    single_row_timing = _single_row_timing(
        champions_eval_rows, matches_df, maps_df, pms_df
    )
    report = {
        "version": args.version,
        "config": {
            "output_dir": str(output_dir),
            "cutoff": args.cutoff,
            "event_name": args.event_name,
            "validation_cutoff": args.validation_cutoff,
            "validation_event": args.validation_event,
            "bootstrap_draws": args.bootstrap_draws,
            "seed": args.seed,
            "region_offset_prior_sd": float(
                elo.REGION_OFFSET_PRIOR_SD
            ),
            "pure_elo_prior_sds": list(PURE_ELO_PRIOR_SDS),
            "l2_lambda_grid": {
                "diagnostic_only": True,
                "values": list(LAMBDA_GRID),
            },
        },
        "champions": champions_report,
        "validation": validation_report,
        "connectivity": connectivity,
        "offset_trajectory": trajectory,
        "runtime": {
            "champions_fit_as_of_seconds": champions_report[
                "fit_cost_seconds"
            ],
            "single_row_feature_vector_seconds": single_row_timing,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    offset_arm = champions_report["arms"]["ordinal_offset"]["metrics"]
    no_offset_arm = champions_report["arms"]["ordinal_no_offset"][
        "metrics"
    ]
    logger.info(
        "cross-region evaluation %s/%s: champions %d maps (%d cross), "
        "log_loss offset=%.6f no_offset=%.6f; report=%s",
        output_dir,
        args.version,
        champions_report["n_eval_maps"],
        champions_report["subset_counts"]["cross"]["n_maps"],
        offset_arm["all"]["mean_log_loss"],
        no_offset_arm["all"]["mean_log_loss"],
        report_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
