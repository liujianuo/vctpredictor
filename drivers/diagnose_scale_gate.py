"""Scale re-run of the M21 / M22 diagnostics — the M50a gate.

Purpose: re-run exactly two existing pre-registered verdicts at scale on
the ``world2026`` corpus with the adopted feature set ``m48_sep_wide``
(the gate arm, 14 columns) and with the 13-column v1 feature set for
comparability, then record whether either verdict flips and what that
implies for M23 / M50b / P35b.

What is re-run (nothing else):

1. M21, the proportional-odds diagnostic
   (:mod:`evaluation.proportional_odds`): three independent
   per-cutpoint binary logits, sign-instability counting across the
   three cutpoints, and an AIC/BIC comparison of the ordinal model
   against the multinomial model. The original verdict rule is kept
   verbatim: ``violated if (sign_instability_count > 0 or
   bic_favors_multinomial) else holds``. Sample: all played
   ``world2026`` maps (an in-sample specification test; M21 makes no
   predictions and the features are as-of).
2. M22, the granularity ablation
   (:mod:`evaluation.granularity_ablation`): compare the ordinal
   model's 4-way output marginalized to a binary winner probability
   against a binary logit trained directly on the winner. Verdict rule
   verbatim: ``costs_accuracy if (accuracy_gap >= 0.10 or
   log_loss_gap >= 0.05) else viable``. Sample: the M49 expanding
   weekly windows pooled (as-of, strictly earlier training dates),
   with unweighted fits and no OOF temperature.

Pre-registered rules (fixed before the run; do not reinterpret after
the fact):

- **M21 materiality bootstrap (D3).** The primary M21 verdict stays the
  original rule verbatim. If ``sign_instability_count > 0`` the gate
  runs :func:`evaluation.proportional_odds.cutpoint_sign_bootstrap`: a
  match-clustered bootstrap (default 200 draws, seed 114) refitting the
  three cutpoint models per draw; a sign-unstable feature is
  **material** iff some pair of cutpoints has 90% intervals on opposite
  sides of zero (``p05(b_jk) > 0`` and ``p95(b_j'k) < 0``). The
  resulting ``m21_outcome`` is classified in this order: ``holds``
  (original verdict holds), ``violated_bic`` (BIC favors the
  multinomial), ``violated_material`` (at least one sign-unstable
  feature is material), else ``violated_not_material``.
- **M21 implications.** ``holds`` or ``violated_not_material`` keeps M23
  abandoned and keeps M50b's model form ``ordinal_logit``.
  ``violated_bic`` or ``violated_material`` makes M23 a
  ``reopen_candidate`` and M50b's model form ``undetermined`` pending a
  user decision.
- **M22 implications (D4).** ``m22_outcome`` is the verdict itself:
  ``viable`` means proceed; ``costs_accuracy`` maps to
  ``investigate_pipeline`` and blocks M50b until an investigation task
  closes it.
- **Gate decision (D6).** The gate arm is ``m48_sep_wide``; if the two
  arms disagree the report records it and ``m48_sep_wide`` still
  decides. ``m50b_unblocked`` is true iff the gate arm's M21 outcome is
  in {``holds``, ``violated_not_material``} and its M22 outcome is
  ``viable``. P35b depends on M50b, so it is unblocked exactly when
  M50b is.

This is a gate, not an experiment: no new features and no new model
forms. It makes no production changes (no model JSON, no
``Predictor.predict()``, no forecast log, no predictions/archive); the
v1 artifacts stay byte-identical and no vlr.gg network access is made.

Output: one JSON report at ``data/world2026/scale_gate_report.json``
unless ``--report-path`` is given. The driver refuses a report path
inside ``<output-dir>/<reference-version>/`` so it can never write
under ``data/v1/``.

Exit codes: ``0`` on success; hard failures raise and propagate.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from drivers import evaluate, evaluate_region_splits, training_data
from evaluation import (
    granularity_ablation,
    proportional_odds,
    region_splits,
)
from models import (
    _shared,
    binary_logit,
    multinomial_logit,
    ordinal_logit,
)
from utils import asof
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# The pre-registered original M21 / M22 findings (roadmap M23 / M22
# entries; the original report JSONs are not on disk). Kept verbatim in
# every report so the artifact is self-documenting.
ORIGINAL_M21 = {
    "n_train": 209,
    "verdict": "holds",
    "bic_ordinal": 513.84,
    "bic_multinomial": 630.57,
    "sign_instability_count": 0,
}
ORIGINAL_M22 = {
    "n_eval": 35,
    "verdict": "viable",
    "accuracy_gap": 0.0,
    "log_loss_gap": -0.0029,
}

# The gate arm: the adopted M48 feature set that M50b / P35b will use.
GATE_ARM = "m48_sep_wide"

# Caveats recorded in every report.
_CAVEATS = (
    (
        "The corpus is world2026 (one season, all four league regions "
        "plus three international events), not the roadmap's 2024-2026 "
        "multi-region corpus; M47 is not built."
    ),
    "M45, M43.5, M46 and M46.5 were not built for this harness.",
    (
        "All fits are in-memory unweighted fits with l2_lambda=1.0; "
        "they differ from decay-weighted production training if any."
    ),
    (
        "v1 has grown to 217 train / 38 test maps, so the original "
        "209 / 35 numbers cannot be reproduced from today's data."
    ),
    (
        "The M21 sign-instability rule has no significance test; the "
        "materiality bootstrap is a pre-registered addition."
    ),
    (
        "There is one season; 2027 events are the true out-of-sample "
        "test."
    ),
)

# Output columns of the pooled rolling-granularity prediction frame.
_PREDICTION_COLUMNS = (
    "row_index",
    "window_index",
    "ord_p0",
    "ord_p1",
    "ord_p2",
    "ord_p3",
    "bin_pA",
    "bin_pB",
    "true_binary",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the diagnose_scale_gate.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]`` (argparse's standard behavior). Passed
            through explicitly so tests can exercise the flags without
            touching the process-wide ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with attributes ``version`` (default
        ``"world2026"``), ``reference_version`` (``"v1"``),
        ``output_dir`` (``"data"``), ``report_path``
        (``"data/world2026/scale_gate_report.json"``), ``eval_start``
        (``"2026-04-13"``), ``eval_end`` (``None``),
        ``refit_days`` (``7``), ``max_windows`` (``None``),
        ``sign_bootstrap_draws`` (``200``), ``ll_bootstrap_draws``
        (``1000``), and ``seed`` (``114``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run the M50a scale gate: re-run the M21 proportional-odds "
            "diagnostic and the M22 granularity ablation on world2026 "
            "for m48_sep_wide and the 13-column v1 set, plus the v1 "
            "reference blocks, and write scale_gate_report.json."
        )
    )
    parser.add_argument("--version", default="world2026")
    parser.add_argument("--reference-version", default="v1")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--report-path",
        default="data/world2026/scale_gate_report.json",
    )
    parser.add_argument("--eval-start", default="2026-04-13")
    parser.add_argument("--eval-end", default=None)
    parser.add_argument("--refit-days", type=int, default=7)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--sign-bootstrap-draws", type=int, default=200)
    parser.add_argument("--ll-bootstrap-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=114)
    return parser.parse_args(argv)


def _guard_report_path(
    report_path: Path, output_dir: Path, reference_version: str
) -> None:
    """Refuse a report path inside the reference-version directory.

    The gate must never write under ``<output_dir>/<reference-version>``
    (specifically ``data/v1``), so the resolved report path is checked
    against the resolved forbidden directory before any table load.

    Args:
        report_path: The resolved-or-not report path to write.
        output_dir: The parent data directory.
        reference_version: The reference dataset version subdirectory.

    Returns:
        Nothing.

    Raises:
        ValueError: If the resolved report path lies inside the
            resolved ``<output_dir>/<reference-version>`` directory.
    """
    resolved_report = Path(report_path).resolve()
    forbidden_root = (Path(output_dir) / reference_version).resolve()
    try:
        resolved_report.relative_to(forbidden_root)
    except ValueError:
        return
    raise ValueError(
        f"report path {str(report_path)!r} resolves inside the "
        f"reference-version directory {str(forbidden_root)!r}; "
        "refusing to write under the reference-version directory"
    )


def build_world_design(
    output_dir: Path, version: str
) -> tuple[pd.DataFrame, np.ndarray, tuple[str, ...], pd.DataFrame]:
    """Build the world2026 played-row table and 14-column design matrix.

    Loads the five materialised tables via
    :func:`drivers.evaluate_region_splits.load_tables`, builds the
    feature rows via
    :func:`drivers.evaluate_region_splits.build_feature_rows`, keeps
    the played rows with a non-negative outcome ordinal
    (``is_played & (outcome_ordinal >= 0)``, re-indexed), and builds
    the ``m48_sep_wide`` extended matrix via
    :func:`models._shared.build_region_feature_matrix`.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under.
        version: The dataset version subdirectory name (world2026).

    Returns:
        A ``(played_rows, X14, names14, matches_df)`` 4-tuple: the
        re-indexed played feature rows, the ``(n, 14)`` float design
        matrix, the 14 feature names, and the re-keyed matches table.

    Raises:
        FileNotFoundError: If any input table is missing (propagated
            from :func:`load_tables`).
        ValueError: If a league row is tagged cross, or if any feature
            computation fails (propagated from
            :func:`build_feature_rows` /
            :func:`models._shared.build_region_feature_matrix`).
        KeyError: If a required table column is missing (propagated).
    """
    matches_df, maps_df, labels_df, pms_df, veto_df = (
        evaluate_region_splits.load_tables(output_dir, version)
    )
    feature_rows, _series_rows, _exclusions = (
        evaluate_region_splits.build_feature_rows(
            matches_df, maps_df, labels_df, veto_df
        )
    )
    played = feature_rows[
        feature_rows["is_played"]
        & (feature_rows["outcome_ordinal"] >= 0)
    ].reset_index(drop=True)
    spec = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    names14 = _shared.region_feature_names(spec)
    X14 = _shared.build_region_feature_matrix(
        played, matches_df, maps_df, pms_df, spec
    )
    return played, X14, names14, matches_df


def classify_m21(diagnostic: dict, sign_bootstrap: dict | None) -> str:
    """Classify the pre-registered M21 outcome (D3 order).

    Args:
        diagnostic: The report dict from
            :func:`evaluation.proportional_odds.build_diagnostic_report`
            (needs ``proportional_odds_verdict`` and
            ``bic_favors_multinomial``).
        sign_bootstrap: The dict from
            :func:`evaluation.proportional_odds.cutpoint_sign_bootstrap`,
            or ``None`` when no feature was sign-unstable.

    Returns:
        One of ``"holds"``, ``"violated_bic"``,
        ``"violated_material"``, ``"violated_not_material"`` in that
        priority order.

    Raises:
        KeyError: If ``diagnostic`` lacks
            ``proportional_odds_verdict`` or
            ``bic_favors_multinomial``.
    """
    if diagnostic["proportional_odds_verdict"] == "holds":
        return "holds"
    if bool(diagnostic["bic_favors_multinomial"]):
        return "violated_bic"
    if sign_bootstrap is not None and (
        int(sign_bootstrap.get("material_count", 0)) > 0
    ):
        return "violated_material"
    return "violated_not_material"


def m21_block(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: tuple[str, ...] | None,
    match_ids: Sequence[object],
    draws: int,
    seed: int,
) -> dict:
    """Run the M21 proportional-odds diagnostic for one feature arm.

    Fits the ordinal, multinomial, and three per-cutpoint binary models
    in memory (unweighted, ``l2_lambda=1.0``), builds the diagnostic
    report, and, when any feature is sign-unstable, runs the
    pre-registered match-clustered sign bootstrap on the unstable
    feature indices. Adds ``sign_bootstrap``, ``m21_outcome``,
    ``fit_converged`` and ``fit_seconds`` to the report.

    Args:
        X: The raw (unstandardized) design matrix, ``(n, p)``.
        y: The outcome ordinals, ``(n,)`` ints in ``{0, 1, 2, 3}``.
        feature_names: The feature vocabulary, or ``None`` for the
            default 13-column :data:`FEATURE_NAMES` path.
        match_ids: The match id per row, used as bootstrap clusters.
        draws: Sign-bootstrap draw count.
        seed: Sign-bootstrap RNG seed.

    Returns:
        The diagnostic report dict extended with ``sign_bootstrap``
        (dict or ``None``), ``m21_outcome`` (str), ``fit_converged``
        (dict of booleans keyed ordinal/multinomial/cutpoint_1..3),
        and ``fit_seconds`` (float).

    Raises:
        ValueError: If any fit or report validation fails (propagated
            from :func:`models.ordinal_logit.fit` /
            :func:`models.multinomial_logit.fit` /
            :func:`evaluation.proportional_odds.fit_cutpoint_binary_models`
            / :func:`evaluation.proportional_odds.build_diagnostic_report`
            / :func:`evaluation.proportional_odds.cutpoint_sign_bootstrap`).
        KeyError: If a diagnostic report key is missing.
    """
    start = time.perf_counter()
    ordinal_model = ordinal_logit.fit(
        X, y, feature_names=feature_names
    )
    multinomial_model = multinomial_logit.fit(
        X, y, feature_names=feature_names
    )
    cutpoint_models = proportional_odds.fit_cutpoint_binary_models(
        X, y, feature_names=feature_names
    )
    fit_seconds = time.perf_counter() - start
    names = _shared.FEATURE_NAMES if feature_names is None else feature_names
    report = proportional_odds.build_diagnostic_report(
        ordinal_model,
        multinomial_model,
        cutpoint_models,
        X,
        y,
        feature_names=names,
    )
    sign_bootstrap = None
    if int(report["sign_instability_count"]) > 0:
        unstable = [
            k
            for k, entry in enumerate(report["per_feature"])
            if entry["sign_unstable"]
        ]
        sign_bootstrap = proportional_odds.cutpoint_sign_bootstrap(
            X,
            y,
            match_ids,
            unstable,
            draws=draws,
            seed=seed,
            feature_names=feature_names,
        )
    report["sign_bootstrap"] = sign_bootstrap
    report["m21_outcome"] = classify_m21(report, sign_bootstrap)
    report["fit_converged"] = {
        "ordinal": bool(ordinal_model.converged),
        "multinomial": bool(multinomial_model.converged),
        "cutpoint_1": bool(cutpoint_models[1].converged),
        "cutpoint_2": bool(cutpoint_models[2].converged),
        "cutpoint_3": bool(cutpoint_models[3].converged),
    }
    report["fit_seconds"] = float(fit_seconds)
    return report


def rolling_granularity_predictions(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.Series,
    match_ids: Sequence[object],
    windows: Sequence[region_splits.EvalWindow],
    feature_names: tuple[str, ...] | None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Run the D4 rolling-granularity loop over the M49 windows.

    For each window, trains an ordinal logit and a binary logit
    (target ``(y <= 1)``) on the rows dated strictly before the window
    start (unweighted, ``l2_lambda=1.0``, no OOF temperature), predicts
    the rows dated in ``[start, end)``, and pools all predictions.

    Args:
        X: The raw (unstandardized) design matrix, ``(n, p)``.
        y: The outcome ordinals, ``(n,)`` ints in ``{0, 1, 2, 3}``.
        dates: The raw date column aligned with ``X`` (parsed via
            :func:`utils.asof.parse_date_column`).
        match_ids: The match id per row (unused for fitting; kept for
            signature symmetry with the caller).
        windows: The expanding evaluation windows.
        feature_names: The feature vocabulary, or ``None`` for the
            default 13-column path.

    Returns:
        A ``(predictions, per_window)`` tuple: ``predictions`` is a
        DataFrame with columns ``row_index, window_index, ord_p0..p3,
        bin_pA, bin_pB, true_binary`` (``true_binary = (y >= 2)``);
        ``per_window`` is a list of dicts with ``index, start, end,
        n_train_maps, n_eval_maps, ordinal_converged, binary_converged,
        n_train_ordinal, n_train_binary``. The frame's ``attrs`` carry
        ``last_window_n_train_ordinal`` and
        ``last_window_n_train_binary`` for :func:`m22_block`.

    Raises:
        ValueError: If a window has zero training rows, or if any fit or
            prediction fails (propagated from
            :func:`models.ordinal_logit.fit` /
            :func:`models.binary_logit.fit` / the two
            ``predict_proba`` calls).
        KeyError: If ``dates`` cannot be parsed (propagated from
            :func:`utils.asof.parse_date_column`).
    """
    parsed_dates = asof.parse_date_column(
        dates if isinstance(dates, pd.Series) else pd.Series(dates)
    )
    date_values = parsed_dates.to_numpy()
    y_arr = np.asarray(y, dtype=int)
    rows: list[dict] = []
    per_window: list[dict] = []
    for window in windows:
        train_positions = np.flatnonzero(date_values < window.start)
        eval_positions = np.flatnonzero(
            (date_values >= window.start) & (date_values < window.end)
        )
        if train_positions.shape[0] == 0:
            raise ValueError(
                f"window {window.index} starting {window.start} has "
                "zero training rows"
            )
        ordinal_model = ordinal_logit.fit(
            X[train_positions],
            y_arr[train_positions],
            feature_names=feature_names,
        )
        binary_model = binary_logit.fit(
            X[train_positions],
            (y_arr[train_positions] <= 1).astype(int),
            feature_names=feature_names,
        )
        for position in eval_positions:
            ord_probs = ordinal_logit.predict_proba(
                X[position], ordinal_model
            )
            bin_probs = binary_logit.predict_proba(
                X[position], binary_model
            )
            rows.append(
                {
                    "row_index": int(position),
                    "window_index": int(window.index),
                    "ord_p0": float(ord_probs[0]),
                    "ord_p1": float(ord_probs[1]),
                    "ord_p2": float(ord_probs[2]),
                    "ord_p3": float(ord_probs[3]),
                    "bin_pA": float(bin_probs[0]),
                    "bin_pB": float(bin_probs[1]),
                    "true_binary": int(y_arr[position] >= 2),
                }
            )
        per_window.append(
            {
                "index": int(window.index),
                "start": window.start,
                "end": window.end,
                "n_train_maps": int(train_positions.shape[0]),
                "n_eval_maps": int(eval_positions.shape[0]),
                "ordinal_converged": bool(ordinal_model.converged),
                "binary_converged": bool(binary_model.converged),
                "n_train_ordinal": int(ordinal_model.n_train),
                "n_train_binary": int(binary_model.n_train),
            }
        )
    predictions = pd.DataFrame(rows, columns=list(_PREDICTION_COLUMNS))
    if per_window:
        predictions.attrs["last_window_n_train_ordinal"] = int(
            per_window[-1]["n_train_ordinal"]
        )
        predictions.attrs["last_window_n_train_binary"] = int(
            per_window[-1]["n_train_binary"]
        )
    else:
        predictions.attrs["last_window_n_train_ordinal"] = 0
        predictions.attrs["last_window_n_train_binary"] = 0
    return predictions, per_window


def m22_block(
    predictions: pd.DataFrame,
    pair_kind: Sequence[object],
    match_ids: Sequence[object],
    ll_draws: int,
    seed: int,
) -> dict:
    """Build the pooled M22 granularity report with context blocks.

    Computes the pooled :func:`build_ablation_report` over the pooled
    rolling predictions, the same/cross ``pair_kind`` subset reports
    (``None`` when a subset is empty), and a match-clustered paired
    bootstrap of the per-row binary log-loss gap (ordinal minus binary,
    so a positive delta means the binary model has lower loss). Adds
    ``m22_outcome`` (the verdict itself), ``subsets``, and
    ``log_loss_bootstrap``.

    Args:
        predictions: The pooled predictions DataFrame from
            :func:`rolling_granularity_predictions`.
        pair_kind: The ``pair_kind`` value per design row (indexed by
            ``predictions["row_index"]``).
        match_ids: The match id per design row (indexed by
            ``predictions["row_index"]``).
        ll_draws: Log-loss bootstrap draw count.
        seed: Bootstrap RNG seed.

    Returns:
        A dict with the ablation report keys plus ``m22_outcome``,
        ``subsets`` (``{"same": dict|None, "cross": dict|None}``), and
        ``log_loss_bootstrap`` (the paired delta dict plus ``draws``
        and ``seed``).

    Raises:
        ValueError: If the predictions are empty, a probability row is
            invalid, a label is outside ``{0, 1}``, or a bootstrap
            input is invalid (propagated from
            :func:`evaluation.granularity_ablation.build_ablation_report`
            / :func:`evaluation.region_splits.make_cluster_draws` /
            :func:`evaluation.region_splits.paired_bootstrap_delta`).
        KeyError: If a required prediction column is missing.
    """
    row_index = predictions["row_index"].to_numpy(dtype=int)
    pair_sel = np.asarray(pair_kind)[row_index]
    ids_sel = np.asarray(match_ids)[row_index]
    bin_probs = predictions[["bin_pA", "bin_pB"]].to_numpy(dtype=float)
    ord_probs = predictions[
        ["ord_p0", "ord_p1", "ord_p2", "ord_p3"]
    ].to_numpy(dtype=float)
    ord_marg = granularity_ablation.marginalize_ordinal_probs(ord_probs)
    truth = predictions["true_binary"].to_numpy(dtype=int)
    n_train_ordinal = int(
        predictions.attrs.get("last_window_n_train_ordinal", 0)
    )
    n_train_binary = int(
        predictions.attrs.get("last_window_n_train_binary", 0)
    )
    report = granularity_ablation.build_ablation_report(
        bin_probs,
        ord_marg,
        truth,
        n_train_binary_model=n_train_binary,
        n_train_ordinal_model=n_train_ordinal,
    )
    report["m22_outcome"] = report["granularity_verdict"]
    subsets: dict[str, dict | None] = {}
    for kind in ("same", "cross"):
        mask = pair_sel == kind
        if not bool(mask.any()):
            subsets[kind] = None
            continue
        sub_report = granularity_ablation.build_ablation_report(
            bin_probs[mask],
            ord_marg[mask],
            truth[mask],
            n_train_binary_model=n_train_binary,
            n_train_ordinal_model=n_train_ordinal,
        )
        sub_report["m22_outcome"] = sub_report["granularity_verdict"]
        subsets[kind] = sub_report
    report["subsets"] = subsets
    row_ids = np.arange(len(truth))
    ord_loss = -np.log(
        np.clip(ord_marg[row_ids, truth], 1e-12, 1.0)
    )
    bin_loss = -np.log(
        np.clip(bin_probs[row_ids, truth], 1e-12, 1.0)
    )
    inverse, counts, idx = region_splits.make_cluster_draws(
        ids_sel, ll_draws, seed
    )
    delta = region_splits.paired_bootstrap_delta(
        ord_loss, bin_loss, inverse, counts, idx
    )
    report["log_loss_bootstrap"] = {
        "draws": int(ll_draws),
        "seed": int(seed),
        **delta,
    }
    return report


def reference_blocks(
    output_dir: Path,
    reference_version: str,
    draws: int,
    seed: int,
) -> dict:
    """Run the v1 reference M21 / M22 blocks as a parity anchor.

    Loads the reference version's five tables, assembles the 13-column
    train and test design matrices via
    :func:`drivers.training_data.assemble_design_matrix_with_metadata`,
    runs the in-memory M21 diagnostic on the train split and the M22
    temporal-holdout comparison (train -> test) with
    ``feature_names=None``.

    Args:
        output_dir: The parent directory the reference version lives
            under.
        reference_version: The reference dataset version (v1).
        draws: Sign-bootstrap draw count for the reference M21 (only
            used if a feature is sign-unstable).
        seed: Sign-bootstrap RNG seed.

    Returns:
        A ``{"m21": dict, "m22": dict}`` dict of the reference report
        blocks (`m22` carries ``m22_outcome``).

    Raises:
        FileNotFoundError: If any reference table is missing
            (propagated from the ``drivers.evaluate`` loaders).
        ValueError / KeyError: If assembly, fitting, prediction, or
            reporting fails (propagated from
            :func:`drivers.training_data.assemble_design_matrix_with_metadata`
            / the model fits / the report builders).
    """
    matches_df = evaluate.load_feature_matches_table(
        output_dir, reference_version
    )
    maps_df = evaluate.load_maps_table(output_dir, reference_version)
    labels_df = evaluate.load_labels_table(output_dir, reference_version)
    splits_df = evaluate.load_splits_table(output_dir, reference_version)
    pms_df = evaluate.load_player_map_stats_table(
        output_dir, reference_version
    )
    X_train, y_train, train_ids, _train_dates = (
        training_data.assemble_design_matrix_with_metadata(
            matches_df,
            maps_df,
            labels_df,
            splits_df,
            pms_df,
            split="train",
        )
    )
    X_test, y_test, _test_ids, _test_dates = (
        training_data.assemble_design_matrix_with_metadata(
            matches_df,
            maps_df,
            labels_df,
            splits_df,
            pms_df,
            split="test",
        )
    )
    m21 = m21_block(X_train, y_train, None, train_ids, draws, seed)
    ordinal_model = ordinal_logit.fit(X_train, y_train)
    binary_model = binary_logit.fit(
        X_train, (y_train <= 1).astype(int)
    )
    ord_rows = np.asarray(
        [
            ordinal_logit.predict_proba(X_test[i], ordinal_model)
            for i in range(len(y_test))
        ],
        dtype=float,
    )
    bin_rows = np.asarray(
        [
            binary_logit.predict_proba(X_test[i], binary_model)
            for i in range(len(y_test))
        ],
        dtype=float,
    )
    m22 = granularity_ablation.build_ablation_report(
        bin_rows,
        granularity_ablation.marginalize_ordinal_probs(ord_rows),
        (y_test >= 2).astype(int),
        n_train_binary_model=int(binary_model.n_train),
        n_train_ordinal_model=int(ordinal_model.n_train),
    )
    m22["m22_outcome"] = m22["granularity_verdict"]
    return {"m21": m21, "m22": m22}


def gate_decision(arms: dict, reference: dict) -> dict:
    """Apply the pre-registered D6 gate decision block.

    Args:
        arms: Mapping arm name -> block with ``m21`` and ``m22`` dicts
            carrying ``m21_outcome`` / ``m22_outcome``.
        reference: The v1 reference block from
            :func:`reference_blocks`.

    Returns:
        A dict with ``gate_arm``, ``m21_outcome`` / ``m22_outcome`` /
        ``m22_action`` / ``verdict_flipped`` / ``arms_agree`` keyed per
        diagnostic and per arm, ``m23_status``, ``m50b_model_form``,
        ``m50b_unblocked``, ``p35b_note``, and
        ``reference_matches_original``.

    Raises:
        KeyError: If ``arms`` lacks the gate arm or an expected
            ``m21_outcome`` / ``m22_outcome`` key.
    """
    arm_names = list(arms)
    m21_outcomes = {
        name: arms[name]["m21"]["m21_outcome"] for name in arm_names
    }
    m22_outcomes = {
        name: arms[name]["m22"]["m22_outcome"] for name in arm_names
    }
    m22_actions = {
        name: (
            "proceed"
            if m22_outcomes[name] == "viable"
            else "investigate_pipeline"
        )
        for name in arm_names
    }
    gate_m21 = m21_outcomes[GATE_ARM]
    gate_m22 = m22_outcomes[GATE_ARM]
    m21_stays = gate_m21 in ("holds", "violated_not_material")
    m23_status = "stays_abandoned" if m21_stays else "reopen_candidate"
    m50b_model_form = "ordinal_logit" if m21_stays else "undetermined"
    m50b_unblocked = bool(m21_stays and gate_m22 == "viable")
    if m50b_unblocked:
        p35b_note = (
            "P35b depends on M50b and is unblocked exactly when M50b "
            "is: M50b is unblocked, so P35b proceeds after M50b."
        )
    else:
        reasons = []
        if not m21_stays:
            reasons.append(
                f"gate M21 outcome {gate_m21} makes M50b's model form "
                "undetermined"
            )
        if gate_m22 != "viable":
            reasons.append(
                f"gate M22 outcome {gate_m22} requires "
                "investigate_pipeline before M50b"
            )
        p35b_note = (
            "P35b depends on M50b and is unblocked exactly when M50b "
            "is: M50b is blocked because " + "; ".join(reasons) + "."
        )
    ref_m21 = reference.get("m21", {}).get("m21_outcome")
    if ref_m21 is None:
        ref_m21 = reference.get("m21", {}).get(
            "proportional_odds_verdict"
        )
    ref_m22 = reference.get("m22", {}).get("m22_outcome")
    if ref_m22 is None:
        ref_m22 = reference.get("m22", {}).get(
            "granularity_verdict"
        )
    reference_matches_original = bool(
        ref_m21 == ORIGINAL_M21["verdict"]
        and ref_m22 == ORIGINAL_M22["verdict"]
    )
    return {
        "gate_arm": GATE_ARM,
        "m21_outcome": m21_outcomes,
        "m22_outcome": m22_outcomes,
        "m22_action": m22_actions,
        "verdict_flipped": {
            "m21": {
                name: m21_outcomes[name] != ORIGINAL_M21["verdict"]
                for name in arm_names
            },
            "m22": {
                name: m22_outcomes[name] != ORIGINAL_M22["verdict"]
                for name in arm_names
            },
        },
        "arms_agree": {
            "m21": len(set(m21_outcomes.values())) == 1,
            "m22": len(set(m22_outcomes.values())) == 1,
        },
        "m23_status": m23_status,
        "m50b_model_form": m50b_model_form,
        "m50b_unblocked": m50b_unblocked,
        "p35b_note": p35b_note,
        "reference_matches_original": reference_matches_original,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the M50a scale gate end to end and write the JSON report.

    Args:
        argv: The argument list to parse (``None`` means
            ``sys.argv[1:]``).

    Returns:
        ``0`` on success.

    Raises:
        ValueError: If the report path resolves inside the
            reference-version directory, or any feature/model/metric
            step fails (propagated).
        FileNotFoundError: If any input table is missing (propagated).
        KeyError: If a required table column or report key is missing
            (propagated).
        OSError: If the report cannot be written.
    """
    start_time = time.perf_counter()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = Path(args.output_dir)
    default_report_path = (
        output_dir / args.version / "scale_gate_report.json"
    )
    report_path = (
        Path(args.report_path)
        if args.report_path is not None
        else default_report_path
    )
    _guard_report_path(report_path, output_dir, args.reference_version)

    played, X14, names14, matches_df = build_world_design(
        output_dir, args.version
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
    y = played["outcome_ordinal"].to_numpy(dtype=int)
    match_ids = played["match_id"].to_numpy()
    dates = played["date"]
    pair_kind = played["pair_kind"].to_numpy()

    arms: dict[str, dict] = {}
    arm_inputs = (
        ("m48_sep_wide", X14, names14),
        ("v1_13", X14[:, :13], None),
    )
    for name, X_arm, names_arm in arm_inputs:
        m21 = m21_block(
            X_arm,
            y,
            names_arm,
            match_ids,
            args.sign_bootstrap_draws,
            args.seed,
        )
        predictions, per_window = rolling_granularity_predictions(
            X_arm,
            y,
            dates,
            match_ids,
            windows,
            names_arm,
        )
        m22 = m22_block(
            predictions,
            pair_kind,
            match_ids,
            args.ll_bootstrap_draws,
            args.seed,
        )
        arms[name] = {
            "feature_names": list(
                names_arm or _shared.FEATURE_NAMES
            ),
            "m21": m21,
            "m22": m22,
            "m22_windows": per_window,
        }
        logger.info(
            "arm %s: m21 n_train=%d verdict=%s outcome=%s "
            "bic_ordinal=%.4f bic_multinomial=%.4f | "
            "m22 n_eval=%d verdict=%s acc_gap=%.4f ll_gap=%.4f",
            name,
            m21["n_train"],
            m21["proportional_odds_verdict"],
            m21["m21_outcome"],
            m21["bic_ordinal"],
            m21["bic_multinomial"],
            m22["n_eval"],
            m22["granularity_verdict"],
            m22["accuracy_gap"],
            m22["log_loss_gap"],
        )

    reference = reference_blocks(
        output_dir,
        args.reference_version,
        args.sign_bootstrap_draws,
        args.seed,
    )
    gate = gate_decision(arms, reference)
    runtime_seconds = time.perf_counter() - start_time
    report = {
        "version": args.version,
        "reference_version": args.reference_version,
        "corpus_note": (
            f"{args.version}: {len(played)} played maps (all four "
            "league regions plus three international events) for M21; "
            "the same played maps pooled over the M49 expanding weekly "
            "windows for M22. The roadmap's 2024-2026 multi-region "
            "corpus is not used because M47 is not built."
        ),
        "n_played_maps": len(played),
        "n_windows": len(windows),
        "eval_start": args.eval_start,
        "refit_days": int(args.refit_days),
        "arms": arms,
        "reference": reference,
        "original": {"m21": ORIGINAL_M21, "m22": ORIGINAL_M22},
        "gate": gate,
        "caveats": list(_CAVEATS),
        "runtime_seconds": float(runtime_seconds),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            evaluate_region_splits._sanitize_json(report),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.info(
        "gate arm=%s m21=%s m22=%s m50b_unblocked=%s "
        "m23_status=%s model_form=%s runtime=%.1fs report=%s",
        gate["gate_arm"],
        gate["m21_outcome"][GATE_ARM],
        gate["m22_outcome"][GATE_ARM],
        gate["m50b_unblocked"],
        gate["m23_status"],
        gate["m50b_model_form"],
        runtime_seconds,
        report_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
