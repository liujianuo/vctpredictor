"""Walk-forward half-life selection for the M43.5a temporal decay weights.

Thin command-line driver for the M43.5a experiment: it loads the
multi-year ``v2`` training tables, assembles the M20 ordinal-logit
design matrix once (features are already point-in-time as-of, so the
same matrix is reused across folds without leakage), and runs
``utils.splits.walk_forward_folds`` over the ``v2`` train matches. For
each candidate half-life in :data:`HALF_LIFE_GRID` it refits the ordinal
logit per fold with
:func:`models._shared.decay_weights` sample weights (``ref_date`` =
that fold's own latest training date, so validation dates never enter
the weights) and scores the fold's validation maps with the *unweighted*
mean ordinal log-loss. The half-life is then chosen by the SE rule from
the plan (decision D6): the finite half-life with the lowest pooled
validation loss is selected only if it beats ``inf`` (unweighted) by
more than one standard error of the per-fold loss difference; otherwise
``inf`` is reported ("weighting not supported by CV").

The result is written to ``data/<version>/half_life_selection.json``
(the grid, per-fold losses, pooled losses, validation-map counts, raw
argmin, and the SE-rule numbers) and summarised as a one-line log. This
driver changes nothing in production: ``train_ordinal_logit.py``,
``predict.py`` and the export stay unweighted (decision D9); wiring a
weighted fit into production is deferred until M45 shows it pays off.

Exit codes:

- ``0`` — the run completed and wrote the selection artifact.
- ``2`` — ``labels.parquet`` or ``splits.parquet`` is missing for the
  requested version (the D7 stop condition; the caller should run
  ``python -m drivers.labels --version <version>`` /
  ``python -m drivers.splits --version <version>`` first). Other hard
  failures (missing matches/maps/player_map_stats tables, an empty
  train split, a feature-computation error) raise as usual.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from drivers import evaluate, training_data
from models import _shared, ordinal_logit
from utils import asof, splits
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# The candidate half-lives in days (decision D6). ``math.inf`` is the
# unweighted baseline; it is serialised as the string ``"inf"`` because
# JSON has no infinity literal.
HALF_LIFE_GRID = (60, 90, 120, 180, 270, 365, 545, 730, math.inf)


def _half_life_label(half_life: float) -> str | float:
    """Return the JSON-serialisable label for a grid half-life.

    ``math.inf`` becomes ``"inf"``; every finite value is returned as a
    ``float`` (so the grid entries serialise uniformly as numbers).

    Args:
        half_life: A grid entry (positive float or ``math.inf``).

    Returns:
        ``"inf"`` for infinity, otherwise ``float(half_life)``.

    Raises:
        Nothing.
    """
    if math.isinf(half_life):
        return "inf"
    return float(half_life)


def _latest_date_string(dates: np.ndarray) -> str:
    """Return the chronologically latest date string in ``dates``.

    Parses ``dates`` through :func:`utils.asof.parse_date_column` (the
    as-of date-parse convention, never ``pandas.to_datetime`` directly)
    and returns the original string at the maximum parsed position. The
    returned string is passed unchanged to
    :func:`models._shared.decay_weights` as ``ref_date``.

    Args:
        dates: A 1-D array-like of ISO-8601 date strings.

    Returns:
        The original string of the chronologically latest date.

    Raises:
        ValueError: If any date is null/unparseable (propagated from
            :func:`utils.asof.parse_date_column`).
    """
    parsed = asof.parse_date_column(pd.Series(dates))
    latest_index = int(np.argmax(parsed.to_numpy()))
    return str(dates[latest_index])


def _indices_for_ids(
    row_indices_by_match: dict,
    match_ids,
) -> np.ndarray:
    """Flatten the row indices for a list of match ids into one array.

    The per-fold train/validation row sets are the union of every map
    row whose ``match_id`` is in the fold's match-id list. Row order
    follows the match-id list order (each match's maps contiguous), not
    the original feature-matrix order, which is irrelevant for the
    batch fit and the unweighted validation score.

    Args:
        row_indices_by_match: Mapping from ``match_id`` to the list of
            feature-matrix row indices for that match's maps.
        match_ids: The match ids to collect (a fold's train or
            validation ids).

    Returns:
        An ``(n_selected,)`` numpy array of ``int`` row indices.

    Raises:
        KeyError: If a ``match_id`` has no mapped row (a stale or
            inconsistent match/row pairing).
    """
    indices = []
    for mid in match_ids:
        indices.extend(row_indices_by_match[mid])
    return np.asarray(indices, dtype=int)


def _mean_log_loss(
    X_val: np.ndarray,
    y_val: np.ndarray,
    model: ordinal_logit.OrdinalLogitModel,
) -> float:
    """Return the unweighted mean ordinal log-loss of a fitted model.

    Computes ``-sum(log P_y) / n`` over the validation rows by calling
    :func:`models.ordinal_logit.total_log_likelihood` (which
    standardizes each row with the model's *own* training statistics)
    and negating/dividing. This is the unweighted score used for every
    candidate half-life, including ``inf``.

    Args:
        X_val: The raw (unstandardized) validation feature matrix,
            ``(n, 13)`` floats.
        y_val: The true validation outcome ordinals, ``(n,)`` ints.
        model: The fitted model whose predictions are scored.

    Returns:
        The mean negative log-likelihood as a non-negative ``float``.

    Raises:
        ValueError: If ``X_val``/``y_val`` lengths mismatch or a label
            is invalid (propagated from
            :func:`models.ordinal_logit.total_log_likelihood`).
    """
    return -ordinal_logit.total_log_likelihood(
        X_val, y_val, model
    ) / len(y_val)


def _pooled_loss(
    per_fold_losses: Sequence[float],
    n_val_maps_per_fold: Sequence[int],
) -> float:
    """Pool per-fold mean losses into one validation-map-weighted mean.

    The pooled loss is the total NLL over all validation maps divided by
    the total validation-map count: ``sum(loss_f * n_f) / sum(n_f)``.

    Args:
        per_fold_losses: The per-fold mean log-loss values.
        n_val_maps_per_fold: The validation-map count per fold (same
            length as ``per_fold_losses``).

    Returns:
        The pooled mean log-loss as a ``float``.

    Raises:
        ValueError: If the two sequences differ in length (a mismatched
            caller would silently misalign the weighted mean).
    """
    if len(per_fold_losses) != len(n_val_maps_per_fold):
        raise ValueError(
            f"per_fold_losses has {len(per_fold_losses)} entries but "
            f"n_val_maps_per_fold has {len(n_val_maps_per_fold)}; they "
            "must match"
        )
    total_nll = sum(
        loss * n for loss, n in zip(per_fold_losses, n_val_maps_per_fold)
    )
    return total_nll / sum(n_val_maps_per_fold)


def run_walk_forward_cv(
    X: np.ndarray,
    y: np.ndarray,
    match_ids: np.ndarray,
    dates: np.ndarray,
    train_matches_df: pd.DataFrame,
    grid: Sequence[float] = HALF_LIFE_GRID,
    n_folds: int = splits.DEFAULT_N_FOLDS,
    min_fold_block: int = splits.MIN_FOLD_BLOCK_MATCHES,
) -> dict:
    """Run the M43.5a walk-forward half-life CV and the SE-rule choice.

    The pure, testable core of the driver. ``X``/``y``/``match_ids``/
    ``dates`` are the *train-split-only* assembled design matrix and
    per-row metadata (from
    :func:`drivers.training_data.assemble_design_matrix_with_metadata`);
    features are computed once up front and reused across folds, which
    is leakage-safe because every feature is point-in-time as-of.
    ``train_matches_df`` is the train-region matches table consumed by
    :func:`utils.splits.walk_forward_folds`.

    Per fold and candidate half-life: the fold's training row indices
    are the union of every map row whose ``match_id`` is in the fold's
    training match ids; ``ref_date`` is the fold's own latest training
    date; the ordinal model is fit with
    :func:`models._shared.decay_weights` sample weights; and the fold's
    validation rows are scored with the unweighted mean log-loss. The
    pooled loss per candidate is the validation-map-weighted mean of the
    per-fold losses.

    Args:
        X: The raw ``(n, 13)`` training feature matrix.
        y: The ``(n,)`` training outcome ordinals.
        match_ids: The ``(n,)`` per-row ``match_id`` values (object
            array), aligned with ``X``/``y``/``dates``.
        dates: The ``(n,)`` per-row ISO-8601 date strings, aligned with
            ``X``/``y``/``match_ids``.
        train_matches_df: The train-region matches table (needs
            ``match_id`` and ``date``), already filtered to the
            ``"train"`` split.
        grid: The candidate half-lives to evaluate (default
            :data:`HALF_LIFE_GRID`).
        n_folds: Passed to :func:`utils.splits.walk_forward_folds`.
        min_fold_block: Passed to
            :func:`utils.splits.walk_forward_folds`.

    Returns:
        A JSON-serialisable dict with keys ``grid`` (labels),
        ``n_folds``, ``n_val_maps_per_fold``, ``results`` (one entry
        per candidate: ``half_life`` label, ``per_fold_loss`` list,
        ``pooled_loss``), ``raw_argmin_half_life``,
        ``chosen_half_life``, and ``se_rule`` (the numbers behind the
        SE choice, see :func:`_apply_se_rule`).

    Raises:
        ValueError: If the training region is too small for even one
            fold (propagated from
            :func:`utils.splits.walk_forward_folds`); if a fold has no
            validation maps; if a label/feature computation fails
            (propagated from :func:`models.ordinal_logit.fit` /
            :func:`models._shared.decay_weights`); or if a date is
            null/unparseable (propagated from
            :func:`utils.splits.walk_forward_folds` /
            :func:`models._shared.decay_weights`).
        KeyError: If ``train_matches_df`` lacks ``match_id``/``date``,
            or a fold's match id has no mapped feature rows.
    """
    row_indices_by_match: dict = {}
    for idx, mid in enumerate(match_ids):
        row_indices_by_match.setdefault(mid, []).append(idx)

    folds = list(
        splits.walk_forward_folds(
            train_matches_df,
            n_folds=n_folds,
            min_fold_block=min_fold_block,
        )
    )
    n_val_maps_per_fold = [
        len(_indices_for_ids(row_indices_by_match, val_ids))
        for _fold_id, _train_ids, val_ids in folds
    ]

    results = []
    for half_life in grid:
        per_fold_losses = []
        for _fold_id, train_ids, val_ids in folds:
            train_idx = _indices_for_ids(row_indices_by_match, train_ids)
            val_idx = _indices_for_ids(row_indices_by_match, val_ids)
            ref_date = _latest_date_string(dates[train_idx])
            weights = _shared.decay_weights(
                dates[train_idx], ref_date, half_life
            )
            model = ordinal_logit.fit(
                X[train_idx], y[train_idx], sample_weight=weights
            )
            per_fold_losses.append(
                _mean_log_loss(X[val_idx], y[val_idx], model)
            )
        results.append(
            {
                "half_life": _half_life_label(half_life),
                "per_fold_loss": [float(v) for v in per_fold_losses],
                "pooled_loss": float(
                    _pooled_loss(per_fold_losses, n_val_maps_per_fold)
                ),
            }
        )

    raw_argmin = min(results, key=lambda entry: entry["pooled_loss"])
    chosen, se_rule = _apply_se_rule(results, n_val_maps_per_fold)
    return {
        "grid": [_half_life_label(hl) for hl in grid],
        "n_folds": len(folds),
        "n_val_maps_per_fold": n_val_maps_per_fold,
        "results": results,
        "raw_argmin_half_life": raw_argmin["half_life"],
        "chosen_half_life": chosen,
        "se_rule": se_rule,
    }


def _apply_se_rule(
    results: Sequence[dict],
    n_val_maps_per_fold: Sequence[int],
) -> tuple[str | float, dict]:
    """Apply the M43.5a SE rule to pick ``inf`` vs the best finite.

    Decision D6: among the finite candidates, take the one with the
    lowest pooled loss; if its pooled loss does not beat ``inf`` by more
    than one standard error of the per-fold loss difference
    (``inf_loss - finite_loss``), report ``inf`` — i.e. weighting is not
    supported by CV within noise. Otherwise report the best finite
    half-life. The raw argmin (which may already be ``inf``) is reported
    separately by the caller.

    Args:
        results: The per-candidate entries from
            :func:`run_walk_forward_cv`, each with ``half_life`` (label),
            ``per_fold_loss`` and ``pooled_loss``.
        n_val_maps_per_fold: The per-fold validation-map counts (used
            only for the pooled-loss consistency check; the SE itself is
            computed on per-fold mean losses).

    Returns:
        A ``(chosen_half_life, se_rule)`` tuple: the chosen half-life
        label, and a dict with ``best_finite_half_life``,
        ``best_finite_pooled_loss``, ``inf_pooled_loss``,
        ``mean_loss_diff_inf_minus_finite``, ``se`` and
        ``chosen_half_life``.

    Raises:
        ValueError: If there is no ``inf`` entry or no finite entry in
            ``results`` (the grid must contain both).
    """
    inf_entry = next(
        (r for r in results if r["half_life"] == "inf"), None
    )
    finite_entries = [r for r in results if r["half_life"] != "inf"]
    if inf_entry is None or not finite_entries:
        raise ValueError(
            "the half-life grid must contain both math.inf and at least "
            "one finite candidate"
        )
    best_finite = min(finite_entries, key=lambda entry: entry["pooled_loss"])
    diffs = np.asarray(inf_entry["per_fold_loss"]) - np.asarray(
        best_finite["per_fold_loss"]
    )
    mean_diff = float(np.mean(diffs))
    if len(diffs) > 1:
        se = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs)))
    else:
        se = 0.0
    chosen: str | float
    if mean_diff <= se:
        chosen = "inf"
    else:
        chosen = best_finite["half_life"]
    se_rule = {
        "best_finite_half_life": best_finite["half_life"],
        "best_finite_pooled_loss": float(best_finite["pooled_loss"]),
        "inf_pooled_loss": float(inf_entry["pooled_loss"]),
        "mean_loss_diff_inf_minus_finite": mean_diff,
        "se": se,
        "n_folds": len(n_val_maps_per_fold),
        "chosen_half_life": chosen,
    }
    return chosen, se_rule


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the select_half_life.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]`` (argparse's standard behavior). Passed
            through explicitly so tests can exercise the flags without
            touching the process-wide ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with two attributes: ``version``
        (``str``, the input/output subdirectory name, default ``"v2"``)
        and ``output_dir`` (``str``, the parent directory the version
        subdirectory lives under, default ``"data"``). Together they
        locate the five input tables under
        ``<output_dir>/<version>/*.parquet`` and the output artifact
        ``<output_dir>/<version>/half_life_selection.json``.

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Select the M43.5a temporal-decay half-life by walk-forward "
            "CV on the v2 train split and write half_life_selection.json."
        )
    )
    parser.add_argument(
        "--version",
        default="v2",
        help="input/output subdirectory name under --output-dir (default: v2)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=(
            "parent directory the version subdirectory lives under "
            "(default: data)"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the half-life selection end to end.

    Loads the ``v2`` tables (re-keyed matches plus maps/labels/splits/
    player_map_stats), assembles the train design matrix and per-row
    metadata once, runs :func:`run_walk_forward_cv`, writes
    ``<output_dir>/<version>/half_life_selection.json``, and logs a
    one-line summary. If ``labels.parquet`` or ``splits.parquet`` is
    missing for the version, it logs a clear message and returns ``2``
    (the D7 stop condition) rather than raising.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` on success, or ``2`` if ``labels.parquet``/``splits.parquet``
        is missing for the requested version.

    Raises:
        FileNotFoundError: If ``matches.parquet``, ``maps.parquet`` or
            ``player_map_stats.parquet`` is missing (propagated from the
            ``load_*`` helpers).
        ValueError: If the train split is empty, a label is invalid, or
            a feature computation fails (propagated from
            :func:`drivers.training_data.assemble_design_matrix_with_metadata`
            / :func:`models.ordinal_logit.fit`).
        KeyError: If any input table lacks a required column (propagated
            from the feature modules / harness).
        OSError / TypeError: If the artifact cannot be written
            (propagated from ``json.dumps`` / ``Path.write_text``).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    output_dir = Path(args.output_dir)
    labels_path = output_dir / args.version / "labels.parquet"
    splits_path = output_dir / args.version / "splits.parquet"
    missing = [
        name
        for name, path in (
            ("labels", labels_path),
            ("splits", splits_path),
        )
        if not path.exists()
    ]
    if missing:
        logger.error(
            "missing %s for version %r; run `python -m drivers.labels "
            "--version %s` and `python -m drivers.splits --version %s` "
            "first",
            " and ".join(missing),
            args.version,
            args.version,
            args.version,
        )
        return 2

    matches_df = evaluate.load_feature_matches_table(output_dir, args.version)
    maps_df = evaluate.load_maps_table(output_dir, args.version)
    labels_df = evaluate.load_labels_table(output_dir, args.version)
    splits_df = evaluate.load_splits_table(output_dir, args.version)
    player_map_stats_df = evaluate.load_player_map_stats_table(
        output_dir, args.version
    )

    X, y, match_ids, dates = (
        training_data.assemble_design_matrix_with_metadata(
            matches_df,
            maps_df,
            labels_df,
            splits_df,
            player_map_stats_df,
            split="train",
        )
    )

    train_match_ids = set(
        splits_df.loc[splits_df["split"] == "train", "match_id"]
    )
    train_matches_df = matches_df[
        matches_df["match_id"].isin(train_match_ids)
    ].copy()

    selection = run_walk_forward_cv(
        X, y, match_ids, dates, train_matches_df
    )

    artifact_path = (
        output_dir / args.version / "half_life_selection.json"
    )
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "half-life selection on %s: %d folds, %d validation maps, "
        "raw argmin=%s chosen=%s (inf pooled loss=%.6f)",
        args.version,
        selection["n_folds"],
        sum(selection["n_val_maps_per_fold"]),
        selection["raw_argmin_half_life"],
        selection["chosen_half_life"],
        selection["se_rule"]["inf_pooled_loss"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
