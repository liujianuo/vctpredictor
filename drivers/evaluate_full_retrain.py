"""Full retrain and scope-ablation driver (roadmap M50b).

Scores the adopted Stage 2 model form (``m48_sep_wide``: 14-column
extended features, ``ordinal_logit`` at ``l2_lambda = 1.0`` with
uniform penalty and one out-of-fold temperature per window) against
the non-ordinal Stage 2 arms on the full corpus, and ablates the
training scope on a common held-out EMEA set. It is a reporting
driver: no model file, production artifact, ``Predictor.predict()``
change or ``data/v1``/``data/v2`` write is made.

Design summary (D1-D7 of the M50b plan)
---------------------------------------
- **D1 two parts, one driver.** Part A scores four arms on the full
  corpus (default ``world2026``) over every M49 weekly window and
  subset: ``temperature`` (baseline production form, ordinal logit plus
  one OOF ``T``), ``ordinal`` (no ``T``), ``multinomial`` and
  ``binary`` (binary logit on ``y <= 1``; only P(A) and binary/series
  metrics). Part B reruns the same four arms for each scope in
  ``--scopes`` (default ``v1,v2,world2026``) from the common start
  date and scores them on the common EMEA held-out set. The "both"
  scope (multi-year x multi-region) needs M47 and is skipped. A full
  fit on all corpus played maps records the final coefficients,
  thresholds, ``T`` and the multinomial/binary convergence counts.
- **D2 alternative-arm harness.** ``evaluation.region_splits`` gains
  ``run_rolling_alternative_arm`` (``ALTERNATIVE_ARMS``), which
  mirrors the M49 window masks exactly without an OOF temperature.
- **D3 common start and common set.** ``common_start_date`` returns
  the first ``--eval-start + k*--refit-days`` date at which every
  scope has at least ``utils.splits.MIN_TRAIN_MATCHES`` earlier
  matches. ``common_eval_keys`` intersects the scopes' played
  ``VCT 2026: EMEA`` rows dated at or after that date, verifies
  identical outcome ordinals across scopes and returns them sorted.
  Every scope must cover every common key or a ``ValueError`` names
  the scope and count.
- **D4 metrics and bootstrap.** Map metrics use
  ``region_splits.map_metrics``; the binary arm nulls the four-way
  ``rps`` and ``log_loss``. The paired match-clustered bootstrap
  reuses one draw matrix per subset (common random numbers), with
  seed ``--seed + position`` in ``BOOTSTRAP_SUBSETS`` for Part A and
  ``--seed + 100`` for the Part B common set.
- **D5 pre-registered decision rules.** The rules are fixed before
  reading results and recorded in the report verbatim under
  ``decision_rules``. They produce informational flags (T, MN, BIN,
  SCOPE); ``ADOPTED_MODEL_FORM`` and every production default stay
  untouched and the final model-form record has ``changed: False``.
- **D6 parity / integrity.** Part A must reproduce task 115's
  ``m48_sep_wide`` map metrics and counts; the world2026 Part B
  temperature predictions on the common keys must match Part A.
- **D7 safety.** The report path and optional dump directory are
  refused if they resolve inside ``<output-dir>/v1`` or
  ``<output-dir>/v2``, or if the report name ends ``_model.json``.
  No network access and no writes outside the report and dump dir.

Caveats are recorded verbatim in every report (one-season world2026
corpus, skipped "both" arm, unbuilt M45/M43.5/M46/M46.5, short common
EMEA history, low-power common set, unweighted lambda 1.0, constant
region feature on EMEA-only scopes, 2027 as the true out-of-sample
test).

Exit codes: ``0`` on success (a one-line summary is logged); hard
failures raise and propagate (invalid argparse input exits ``2``).
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from drivers import evaluate_region_splits as region_driver
from evaluation import region_splits
from features import elo
from models import _shared, binary_logit, multinomial_logit
from utils import asof, splits

logger = logging.getLogger(__name__)

# Default flag names (D5), in report order.
_FLAGS = (
    "temperature_layer_questioned",
    "multinomial_beats_ordinal",
    "granularity_costs",
    "all_region_hurts_emea",
)

# Part A bootstrap comparison labels: label -> (arm A, arm B, metrics).
_PART_A_COMPARISONS = (
    (
        "ordinal_minus_temperature",
        "ordinal",
        "temperature",
        ("map_log_loss", "map_rps", "map_binary_log_loss"),
    ),
    (
        "multinomial_minus_temperature",
        "multinomial",
        "temperature",
        ("map_log_loss", "map_rps", "map_binary_log_loss"),
    ),
    (
        "binary_minus_temperature",
        "binary",
        "temperature",
        ("map_binary_log_loss",),
    ),
    (
        "binary_minus_ordinal",
        "binary",
        "ordinal",
        ("map_binary_log_loss",),
    ),
)

# Part B scope-comparison labels: label -> (scope A, scope B).
_PART_B_COMPARISONS = (
    ("v2_minus_v1", "v2", "v1"),
    ("world2026_minus_v1", "world2026", "v1"),
    ("world2026_minus_v2", "world2026", "v2"),
)

# Task 115 m48_sep_wide map metrics (6 dp) for the D6 parity check.
_M49_EXPECTED = {
    "all_log_loss": 1.015646,
    "within_region_log_loss": 1.033417,
    "cross_region_log_loss": 0.920688,
    "international_log_loss": 0.906314,
    "cross_region_ece": 0.112853,
}

# Task 115 / planned Part B counts for the D6 parity check.
_EXPECTED_COUNTS_PART_A = {"n_maps": 1080, "n_matches": 424, "n_windows": 22}
_EXPECTED_COUNTS_PART_B = {
    "n_common_maps": 194,
    "n_common_matches": 78,
}

# Verbatim caveats recorded in every report (plan checklist #4).
_CAVEATS = (
    (
        "world2026 is one season, not the roadmap's 2024-2026 "
        "multi-region corpus."
    ),
    (
        "The 'both' scope arm (multi-year x multi-region) needs M47 "
        "and is skipped."
    ),
    "M45, M43.5, M46 and M46.5 were not built for this harness.",
    (
        "v1 lacks EMEA history before 2026-04-01, so the common EMEA "
        "held-out set starts at the common start date (2026-04-27)."
    ),
    (
        "The common EMEA set is about 78 matches / 194 maps (about "
        "78 clusters): low statistical power for scope verdicts."
    ),
    (
        "All fits are unweighted with l2_lambda = 1.0 (production "
        "v1 differs)."
    ),
    (
        "On EMEA-only scopes region_strength_diff is constant 0, so "
        "m48_sep_wide is effectively the 13-column v1 set there."
    ),
    "2027 events are the true out-of-sample test.",
)

# Pre-registered expectation from the roadmap's Notes and deferrals.
_PHASE8_EXPECTATION = (
    "Pre-registered Phase-8 expectation: more data should help M13 "
    "shrinkage, Elo convergence and M21 test power, help H2H least, "
    "and may hurt if non-stationarity outweighs the sample gain "
    "(M43.5 mitigates that); read v2_minus_v1 against it."
)

# Pre-registered decision rules (D5), written into every report.
_DECISION_RULES = {
    "T": {
        "flag": "temperature_layer_questioned",
        "condition": (
            "Part A ordinal_minus_temperature all map_log_loss "
            "ci95_high < 0"
        ),
    },
    "MN": {
        "flag": "multinomial_beats_ordinal",
        "condition": (
            "Part A multinomial_minus_temperature all map_log_loss "
            "ci95_high < 0 and every subset map_rps point delta <= 0 "
            "and cross_region map_log_loss point delta <= 0"
        ),
    },
    "BIN": {
        "flag": "granularity_costs",
        "condition": (
            "Part A binary_minus_ordinal all map_binary_log_loss "
            "point delta < -0.05 or (binary - ordinal) all "
            "binary_accuracy > 0.10"
        ),
    },
    "SCOPE": {
        "flag": "all_region_hurts_emea",
        "condition": (
            "Part B temperature arm map_log_loss on the common EMEA "
            "set: verdict helps if ci95_high < 0, hurts if "
            "ci95_low > 0 else inconclusive; flag if "
            "world2026_minus_v1 is hurts"
        ),
    },
    "outcome": (
        "Flags never change ADOPTED_MODEL_FORM or any default; "
        "final_model_form.changed is always False. Any flag is "
        "surfaced to the user before P35b."
    ),
}

# Fixed empty series-prediction columns.
_SERIES_COLUMNS = [
    "match_id",
    "best_of",
    "true_index",
    "p_a_series",
    "probs",
]

# Binary / four-way probability column names.
_PROB_COLUMNS = (
    *(f"ord_p{i}" for i in range(4)),
    *(f"tmp_p{i}" for i in range(4)),
)


def _parse_scopes(text: str, corpus: str) -> tuple[str, ...]:
    """Parse a comma-separated scope list and require the corpus.

    Args:
        text: The raw ``--scopes`` string (e.g. ``"v1,v2,world2026"``).
        corpus: The ``--corpus`` dataset name, which must appear in
            the parsed scopes.

    Returns:
        The scope names as a tuple in input order, with duplicates
        removed while keeping the first occurrence.

    Raises:
        ValueError: If the list is empty, contains an empty entry, or
            does not contain ``corpus``.
    """
    parts = [part.strip() for part in str(text).split(",")]
    if any(part == "" for part in parts):
        raise ValueError(
            f"--scopes {text!r} must be a comma-separated list of "
            "non-empty names"
        )
    scopes: list[str] = []
    for part in parts:
        if part not in scopes:
            scopes.append(part)
    if corpus not in scopes:
        raise ValueError(
            f"--scopes {text!r} must include --corpus {corpus!r}"
        )
    return tuple(scopes)


def _guard_path(
    path: str | Path,
    output_dir: str | Path,
    forbidden_versions: Sequence[str] = ("v1", "v2"),
) -> None:
    """Refuse a path that resolves inside a forbidden version dir.

    The driver must never write under ``<output-dir>/v1`` or
    ``<output-dir>/v2``, so the resolved path is compared against each
    resolved forbidden directory before any table load or write.

    Args:
        path: The report path or dump directory to check.
        output_dir: The parent data directory.
        forbidden_versions: Version subdirectory names that must not
            be written under (default ``("v1", "v2")``).

    Returns:
        Nothing.

    Raises:
        ValueError: If the resolved path equals or lies inside the
            resolved ``<output-dir>/<version>`` directory for any
            forbidden version.
    """
    resolved = Path(path).resolve()
    for version in forbidden_versions:
        forbidden = (Path(output_dir) / version).resolve()
        if resolved == forbidden or forbidden in resolved.parents:
            raise ValueError(
                f"path {str(path)!r} resolves inside the protected "
                f"directory {str(forbidden)!r}; refusing to write there"
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the evaluate_full_retrain.py command line.

    Args:
        argv: The argument list to parse; ``None`` (default) uses
            ``sys.argv[1:]``. Passed explicitly so tests can exercise
            the flags without touching ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with ``output_dir`` (str, default
        ``"data"``), ``corpus`` (str, default ``"world2026"``),
        ``scopes`` (str, default ``"v1,v2,world2026"``), ``eval_start``
        (str, default ``"2026-04-13"``), ``refit_days`` (int, default
        7), ``bootstrap_draws`` (int, default 2000), ``seed`` (int,
        default 116), ``max_windows`` (int or ``None``), ``no_series``
        (bool), ``report_path`` (str, resolved default
        ``<output-dir>/<corpus>/full_retrain_report.json``) and
        ``dump_predictions`` (str or ``None``).

    Raises:
        SystemExit: On invalid argparse input: unknown flags,
            malformed ``--scopes`` or missing corpus, non-positive
            numeric flags, an unparseable ``--eval-start``, a
            ``--report-path`` ending in ``_model.json``, or a report
            path / dump directory inside ``<output-dir>/v1`` or
            ``<output-dir>/v2``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run the M50b full-retrain and scope-ablation "
            "comparison and write a JSON report."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="data",
        help=(
            "parent directory the version subdirectories live under "
            "(default: data)"
        ),
    )
    parser.add_argument(
        "--corpus",
        default="world2026",
        help="corpus dataset name for Part A (default: world2026)",
    )
    parser.add_argument(
        "--scopes",
        default="v1,v2,world2026",
        help=(
            "comma-separated scope dataset names for Part B (default: "
            "v1,v2,world2026; must include --corpus)"
        ),
    )
    parser.add_argument(
        "--eval-start",
        default=region_splits.DEFAULT_EVAL_START,
        help="first window start date (default: 2026-04-13)",
    )
    parser.add_argument(
        "--refit-days",
        type=int,
        default=region_splits.DEFAULT_REFIT_DAYS,
        help="window length in days (default: 7)",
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
        default=116,
        help="bootstrap RNG seed (default: 116)",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help=(
            "keep only the first N windows in Part A and Part B "
            "(smoke runs only)"
        ),
    )
    parser.add_argument(
        "--no-series",
        action="store_true",
        help="skip the known-veto series evaluation",
    )
    parser.add_argument(
        "--report-path",
        default=None,
        help=(
            "output JSON report path (default: "
            "<output-dir>/<corpus>/full_retrain_report.json; must not "
            "end in _model.json and must not be inside v1/v2)"
        ),
    )
    parser.add_argument(
        "--dump-predictions",
        default=None,
        help=(
            "directory for per-part/scope/arm prediction CSVs "
            "(default: no dump; must not resolve inside v1/v2)"
        ),
    )
    args = parser.parse_args(argv)
    try:
        _parse_scopes(args.scopes, args.corpus)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        asof.parse_query_date(args.eval_start)
    except (TypeError, ValueError) as exc:
        parser.error(f"invalid --eval-start {args.eval_start!r}: {exc}")
    if int(args.refit_days) < 1:
        parser.error("--refit-days must be at least 1")
    if int(args.bootstrap_draws) < 1:
        parser.error("--bootstrap-draws must be at least 1")
    if args.max_windows is not None and int(args.max_windows) < 1:
        parser.error("--max-windows must be at least 1")
    if args.report_path is None:
        args.report_path = str(
            Path(args.output_dir)
            / args.corpus
            / "full_retrain_report.json"
        )
    if Path(args.report_path).name.endswith("_model.json"):
        parser.error(
            "--report-path must not end in '_model.json' (this "
            "driver writes no model artifacts)"
        )
    try:
        _guard_path(args.report_path, args.output_dir)
        if args.dump_predictions is not None:
            _guard_path(args.dump_predictions, args.output_dir)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def load_scope(output_dir: Path, version: str) -> dict:
    """Load one scope's tables, feature rows, adopted config and matrix.

    Loads the five materialised tables, builds the map feature rows
    and known-veto series rows with the M49 driver helpers, derives
    the static team league-region map, builds the adopted model-form
    config (``ADOPTED_MODEL_FORM`` / ``MODEL_FORM_SPECS``) and
    evaluates its feature function once over all feature rows.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under.
        version: The dataset version subdirectory name.

    Returns:
        A dict with keys ``matches_df``, ``maps_df``, ``pms_df``,
        ``feature_rows``, ``series_rows``, ``team_regions``,
        ``config`` (the ``ModelConfig``) and ``X`` (the precomputed
        ``(n, p)`` design matrix).

    Raises:
        FileNotFoundError: If any input table is missing (propagated
            from :func:`drivers.evaluate_region_splits.load_tables`).
        ValueError / KeyError: If a league row is tagged cross or any
            feature/table validation fails (propagated from
            :func:`drivers.evaluate_region_splits.build_feature_rows` /
            :func:`models._shared.build_region_feature_matrix`).
    """
    matches_df, maps_df, labels_df, pms_df, veto_df = (
        region_driver.load_tables(output_dir, version)
    )
    feature_rows, series_rows, _exclusions = (
        region_driver.build_feature_rows(
            matches_df, maps_df, labels_df, veto_df
        )
    )
    team_regions = elo.team_league_regions(matches_df)
    form = _shared.MODEL_FORM_SPECS[_shared.ADOPTED_MODEL_FORM]
    config = region_driver.make_model_form_config(
        _shared.ADOPTED_MODEL_FORM, form, matches_df, maps_df, pms_df
    )
    X = config.feature_fn(feature_rows)
    return {
        "matches_df": matches_df,
        "maps_df": maps_df,
        "pms_df": pms_df,
        "feature_rows": feature_rows,
        "series_rows": series_rows,
        "team_regions": team_regions,
        "config": config,
        "X": X,
    }


def _arm_probabilities(
    merged: pd.DataFrame, arm: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract one arm's probabilities and labels from a merged frame.

    Args:
        merged: The aligned played eval-row frame carrying both
            ``ord_p0..3`` and ``tmp_p0..3`` columns.
        arm: One of ``"temperature"``, ``"ordinal"``,
            ``"multinomial"`` or ``"binary"``.

    Returns:
        A ``(probs, y, match_ids)`` tuple: ``probs`` is ``(n, 4)``
        (``tmp_p*`` for temperature/multinomial/binary, ``ord_p*``
        for ordinal), ``y`` is the ``(n,)`` outcome ordinal array and
        ``match_ids`` is the ``(n,)`` match-id array.

    Raises:
        ValueError: If ``arm`` is not one of the four known arms.
        KeyError: If a required probability or metadata column is
            missing.
    """
    if arm == "ordinal":
        prefix = "ord"
    elif arm in ("temperature", "multinomial", "binary"):
        prefix = "tmp"
    else:
        raise ValueError(f"unknown arm {arm!r}")
    columns = [f"{prefix}_p{i}" for i in range(4)]
    probs = merged[columns].to_numpy(dtype=float)
    y = merged["outcome_ordinal"].to_numpy(dtype=int)
    match_ids = merged["match_id"].to_numpy()
    return probs, y, match_ids


def _scorable_probs(probs: np.ndarray, arm: str) -> np.ndarray:
    """Return a strictly positive probability matrix for scoring.

    ``utils.scoring`` rejects an exact zero probability on the true
    category, but the binary arm's placeholder vector is
    ``(p_A, 0, 1 - p_A, 0)``. For scoring only, the binary arm's
    matrix is replaced by the same ``p_A`` split evenly across the
    two A categories and ``1 - p_A`` across the two B categories
    (``0.5 * p_A`` is exact in floating point, so ``p0 + p1 = p_A``
    is unchanged and every binary/calibration metric is identical).
    The four-way ``rps``/``log_loss`` are nulled afterwards anyway.

    Args:
        probs: The ``(n, 4)`` arm probability matrix.
        arm: The arm name.

    Returns:
        The original ``probs`` for four-way arms, or a positive
        ``(n, 4)`` matrix with the same ``p_A`` for the binary arm.

    Raises:
        ValueError: If ``probs`` is not ``(n, 4)`` or ``arm`` is
            unknown.
    """
    if arm not in (
        "temperature",
        "ordinal",
        "multinomial",
        "binary",
    ):
        raise ValueError(f"unknown arm {arm!r}")
    probs_arr = np.asarray(probs, dtype=float)
    if probs_arr.ndim != 2 or probs_arr.shape[1] != 4:
        raise ValueError(
            f"probs must be an (n, 4) array, got shape "
            f"{probs_arr.shape}"
        )
    if arm != "binary":
        return probs_arr
    p_a = probs_arr[:, 0] + probs_arr[:, 1]
    return np.column_stack(
        [
            0.5 * p_a,
            0.5 * p_a,
            0.5 * (1.0 - p_a),
            0.5 * (1.0 - p_a),
        ]
    )


def _null_binary_four_way(metrics: dict) -> dict:
    """Return a map-metrics copy with four-way metrics nulled.

    Args:
        metrics: A :func:`evaluation.region_splits.map_metrics` dict.

    Returns:
        A new dict identical to ``metrics`` except ``rps`` and
        ``log_loss`` are ``None`` (the binary arm has no four-way
        distribution); the binary/calibration keys are kept.

    Raises:
        Nothing.
    """
    out = dict(metrics)
    out["rps"] = None
    out["log_loss"] = None
    return out


def _score_arm(merged: pd.DataFrame, arm: str) -> dict:
    """Score one arm's map metrics on every named subset (D4).

    Calls :func:`evaluation.region_splits.map_metrics` on each subset
    in ``region_splits.SUBSETS`` using the arm's probability columns;
    for the binary arm the placeholder vector ``(p_A, 0, 1 - p_A, 0)``
    gives the correct binary keys via ``p0 + p1 = p_A``, and the
    four-way ``rps``/``log_loss`` are overwritten with ``None``.

    Args:
        merged: The aligned played eval-row frame with probability
            columns.
        arm: One of ``"temperature"``, ``"ordinal"``,
            ``"multinomial"`` or ``"binary"``.

    Returns:
        A dict mapping each subset name in
        ``region_splits.SUBSETS`` to its map-metrics dict.

    Raises:
        ValueError: If ``arm`` is unknown or a metric helper rejects
            its inputs (propagated).
        KeyError: If a required column is missing.
    """
    probs, y, match_ids = _arm_probabilities(merged, arm)
    probs = _scorable_probs(probs, arm)
    out: dict = {}
    for subset in region_splits.SUBSETS:
        mask = region_splits.subset_mask(merged, subset)
        metrics = region_splits.map_metrics(
            probs[mask], y[mask], match_ids[mask]
        )
        if arm == "binary":
            metrics = _null_binary_four_way(metrics)
        out[subset] = metrics
    return out


def _per_event_block(merged: pd.DataFrame, arm: str) -> dict:
    """Score one arm per international event (all and cross rows).

    Args:
        merged: The aligned played eval-row frame.
        arm: One of the four arm names.

    Returns:
        A dict mapping each international event name to
        ``{"all": metrics, "cross": metrics}``; the binary arm's
        four-way metrics are nulled.

    Raises:
        ValueError: If ``arm`` is unknown or a metric helper rejects
            its inputs (propagated).
        KeyError: If a required column is missing.
    """
    if len(merged) == 0:
        return {}
    probs, y, match_ids = _arm_probabilities(merged, arm)
    probs = _scorable_probs(probs, arm)
    events = sorted(
        merged.loc[
            merged["event_kind"] == "international", "event_name"
        ].unique().tolist()
    )
    pair_cross = merged["pair_kind"].to_numpy() == "cross"
    out: dict = {}
    for event in events:
        event_mask = region_splits.subset_mask(
            merged, f"event:{event}"
        )
        cross_mask = event_mask & pair_cross
        event_metrics = region_splits.map_metrics(
            probs[event_mask], y[event_mask], match_ids[event_mask]
        )
        cross_metrics = region_splits.map_metrics(
            probs[cross_mask], y[cross_mask], match_ids[cross_mask]
        )
        if arm == "binary":
            event_metrics = _null_binary_four_way(event_metrics)
            cross_metrics = _null_binary_four_way(cross_metrics)
        out[event] = {"all": event_metrics, "cross": cross_metrics}
    return out


def _score_series(
    series_preds: pd.DataFrame, series_rows: pd.DataFrame
) -> dict:
    """Score known-veto series predictions on every named subset.

    Args:
        series_preds: The series prediction table (from
            :func:`evaluation.region_splits.build_series_predictions`
            or ``evaluate_config``'s stored series frame).
        series_rows: The series row table aligned to
            ``series_preds`` (the filtered rows whose match ids have
            predictions).

    Returns:
        A dict mapping each subset in ``region_splits.SUBSETS`` to its
        series-metrics dict.

    Raises:
        ValueError: If the prediction and row match ids are not
            aligned in the same order, or series metrics reject an
            input (propagated).
        KeyError: If a required column is missing.
    """
    if len(series_preds) == 0:
        preds = series_preds.reset_index(drop=True)
        filtered = series_rows.iloc[0:0].reset_index(drop=True)
    else:
        preds = series_preds.reset_index(drop=True)
        filtered = series_rows[
            series_rows["match_id"].isin(series_preds["match_id"])
        ].reset_index(drop=True)
        if (
            filtered["match_id"].tolist()
            != preds["match_id"].tolist()
        ):
            raise ValueError(
                "series prediction rows are not aligned to "
                "series_rows order"
            )
    out: dict = {}
    for subset in region_splits.SUBSETS:
        if len(filtered) == 0:
            mask = np.zeros(0, dtype=bool)
        else:
            mask = region_splits.subset_mask(filtered, subset)
        out[subset] = region_splits.series_metrics(
            preds.loc[mask].reset_index(drop=True)
        )
    return out


def _order_like(
    merged: pd.DataFrame, reference: pd.DataFrame
) -> pd.DataFrame:
    """Reorder a merged frame to a reference frame's row order.

    Args:
        merged: The frame to reorder (needs ``match_id`` and
            ``map_index``).
        reference: The frame whose ``(match_id, map_index)`` order is
            the target.

    Returns:
        A new frame with every ``merged`` column, rows reordered to
        match ``reference``, and a clean RangeIndex.

    Raises:
        ValueError: If the row counts differ, either frame has
            duplicate keys, or the key sets differ.
        KeyError: If a required key column is missing.
    """
    if len(merged) != len(reference):
        raise ValueError(
            f"aligned frame has {len(merged)} rows but the reference "
            f"has {len(reference)}"
        )
    merged_keys = list(
        zip(
            merged["match_id"].astype(str),
            merged["map_index"].astype(int),
        )
    )
    ref_keys = list(
        zip(
            reference["match_id"].astype(str),
            reference["map_index"].astype(int),
        )
    )
    if len(set(merged_keys)) != len(merged_keys):
        raise ValueError("merged frame has duplicate (match_id, map_index)")
    if set(merged_keys) != set(ref_keys):
        raise ValueError(
            "merged frame keys differ from the reference eval rows"
        )
    indexed = merged.copy()
    indexed["_match_key"] = merged["match_id"].astype(str)
    indexed["_map_key"] = merged["map_index"].astype(int)
    indexed = indexed.set_index(["_match_key", "_map_key"])
    ordered = indexed.loc[ref_keys].reset_index()
    return ordered.drop(columns=["_match_key", "_map_key"])


def run_arms(scope: dict, windows: Sequence, with_series: bool) -> dict:
    """Run all four Stage 2 arms for one scope over the windows.

    Calls :func:`drivers.evaluate_region_splits.evaluate_config` once
    with the scope's precomputed ``X`` (which gives both the
    ``temperature`` and ``ordinal`` arms and their window
    coefficients), and
    :func:`evaluation.region_splits.run_rolling_alternative_arm` for
    ``multinomial`` and ``binary``. Alternative-arm predictions are
    aligned to the same played eval rows with the M49 driver's
    ``_align_map_predictions`` and reordered to a single canonical row
    order (``_order_like``) so all arms share row alignment for
    bootstrap and parity checks. Each arm is scored at map level
    (``_score_arm``), per international event, region-side (cross
    rows) and known-veto series level (temperature kind for
    temperature/alternative arms; ordinal kind for the ordinal arm).

    Args:
        scope: The dict from :func:`load_scope`.
        windows: The evaluation windows for this run.
        with_series: Whether to score the known-veto series level.

    Returns:
        A dict mapping each arm name
        (``temperature``, ``ordinal``, ``multinomial``, ``binary``)
        to a result dict with keys ``merged`` (canonical aligned
        eval-row frame), ``series`` (series prediction frame),
        ``series_eval_rows`` (row table aligned to ``series``),
        ``map`` (subset -> metrics), ``series_metrics`` (subset ->
        metrics), ``per_event``, ``region_side``, ``windows``,
        ``fit_seconds_total``, ``feature_seconds`` and (temperature
        arm only) ``temperatures``.

    Raises:
        ValueError: If a league row is tagged cross, the performed
            alignment changes rows or misses keys, an arm rejects its
            inputs, or series rows are misaligned (propagated from
            :func:`evaluate_config` / ``region_splits``).
        KeyError: If a required table column is missing.
    """
    feature_rows = scope["feature_rows"]
    series_rows = scope["series_rows"]
    matches_df = scope["matches_df"]
    team_regions = scope["team_regions"]
    config = scope["config"]
    X = scope["X"]
    match_dates = matches_df[["match_id", "date"]].reset_index(
        drop=True
    )
    if with_series and len(series_rows) > 0:
        parsed_series_dates = asof.parse_date_column(
            series_rows["date"]
        )
        series_in_window = region_driver._window_mask(
            parsed_series_dates, windows
        )
        series_eval_rows = series_rows[
            series_in_window
        ].reset_index(drop=True)
    else:
        series_eval_rows = series_rows.iloc[0:0].reset_index(
            drop=True
        )
    eval_result = region_driver.evaluate_config(
        config,
        feature_rows,
        series_eval_rows,
        match_dates,
        windows,
        with_series,
        team_regions=team_regions,
        X=X,
    )
    parsed_dates = asof.parse_date_column(feature_rows["date"])
    in_window = region_driver._window_mask(parsed_dates, windows)
    is_played = feature_rows["is_played"].to_numpy(dtype=bool)
    eval_map_rows = feature_rows[
        is_played & in_window
    ].reset_index(drop=True)
    base_merged = _order_like(
        eval_result["_merged"], eval_map_rows
    )
    temperature_series = (
        eval_result["_series_temp"].reset_index(drop=True)
    )
    ordinal_series = (
        eval_result["_series_ordinal"].reset_index(drop=True)
    )
    arm_inputs: dict[str, dict] = {
        "temperature": {
            "merged": base_merged,
            "series": temperature_series,
            "windows": eval_result["_windows"],
            "fit_seconds_total": float(
                eval_result["fit_seconds_total"]
            ),
            "feature_seconds": float(
                eval_result["feature_seconds"]
            ),
            "temperatures": eval_result["temperatures"],
        },
        "ordinal": {
            "merged": base_merged,
            "series": ordinal_series,
            "windows": eval_result["_windows"],
            "fit_seconds_total": float(
                eval_result["fit_seconds_total"]
            ),
            "feature_seconds": float(
                eval_result["feature_seconds"]
            ),
        },
    }
    for arm in region_splits.ALTERNATIVE_ARMS:
        run = region_splits.run_rolling_alternative_arm(
            feature_rows,
            match_dates,
            windows,
            X,
            arm,
            feature_names=config.feature_names,
            l2_lambda=float(config.l2_lambda),
        )
        predictions = run["predictions"]
        merged = region_driver._align_map_predictions(
            predictions, eval_map_rows
        )
        merged = _order_like(merged, eval_map_rows)
        if with_series and len(series_eval_rows) > 0:
            series_preds = (
                region_splits.build_series_predictions(
                    predictions, series_eval_rows, "temperature"
                )
            )
        else:
            series_preds = pd.DataFrame(columns=_SERIES_COLUMNS)
        arm_inputs[arm] = {
            "merged": merged,
            "series": series_preds,
            "windows": run["windows"],
            "fit_seconds_total": float(
                run["fit_seconds_total"]
            ),
            "feature_seconds": 0.0,
        }
    results: dict[str, dict] = {}
    for arm, entry in arm_inputs.items():
        merged = entry["merged"]
        probs, y, _match_ids = _arm_probabilities(merged, arm)
        p_a = probs[:, 0] + probs[:, 1]
        entry["map"] = _score_arm(merged, arm)
        entry["series_metrics"] = _score_series(
            entry["series"], series_eval_rows
        )
        entry["per_event"] = _per_event_block(merged, arm)
        entry["region_side"] = (
            region_splits.region_side_breakdown(
                merged, p_a, y < 2, team_regions
            )
        )
        entry["series_eval_rows"] = series_eval_rows
        results[arm] = entry
    return results


def common_start_date(
    match_tables: Mapping[str, pd.DataFrame],
    grid_start: str,
    refit_days: int,
    min_train: int = splits.MIN_TRAIN_MATCHES,
) -> str:
    """Find the first grid date where every scope has enough history.

    Walks ``grid_start + k*refit_days`` for ``k = 0, 1, ...`` and
    returns the first date at which every scope's match table has at
    least ``min_train`` matches dated strictly before it (D3).

    Args:
        match_tables: Mapping scope name -> match table (needs a
            ``date`` column).
        grid_start: The first grid date string (e.g. ``"2026-04-13"``).
        refit_days: Grid step in days; must be at least 1.
        min_train: Minimum training-match count per scope (default
            ``utils.splits.MIN_TRAIN_MATCHES``).

    Returns:
        The grid date as a ``"YYYY-MM-DD"`` string.

    Raises:
        ValueError: If ``refit_days < 1`` or ``min_train < 1``; if
            ``match_tables`` is empty; if any scope has fewer than
            ``min_train`` matches in total; or if a date column is
            unparseable/null (propagated from ``utils.asof``).
        KeyError: If a match table lacks the ``date`` column.
    """
    if int(refit_days) < 1:
        raise ValueError(
            f"refit_days must be >= 1, got {refit_days}"
        )
    if int(min_train) < 1:
        raise ValueError(
            f"min_train must be >= 1, got {min_train}"
        )
    if not match_tables:
        raise ValueError("match_tables must not be empty")
    parsed: dict[str, pd.Series] = {}
    for scope_name, table in match_tables.items():
        dates = asof.parse_date_column(table["date"])
        if len(dates) < int(min_train):
            raise ValueError(
                f"scope {scope_name!r} has only {len(dates)} matches "
                f"(minimum {int(min_train)} needed even at the end "
                "of time)"
            )
        parsed[scope_name] = dates
    start_ts = asof.parse_query_date(grid_start)
    k = 0
    while True:
        candidate = start_ts + pd.Timedelta(
            days=k * int(refit_days)
        )
        if all(
            int((dates < candidate).sum()) >= int(min_train)
            for dates in parsed.values()
        ):
            return candidate.strftime("%Y-%m-%d")
        k += 1


def common_eval_keys(
    feature_rows_by_scope: Mapping[str, pd.DataFrame],
    common_start: str,
) -> pd.DataFrame:
    """Build the common EMEA held-out key table (D3).

    Selects each scope's played rows (``is_played`` and
    ``outcome_ordinal >= 0``) whose ``event_name`` starts with
    ``"VCT 2026: EMEA"`` and whose date is at or after
    ``common_start``, intersects the scopes on
    ``(str(match_id), int(map_index))``, verifies the outcome ordinal
    matches across scopes, and returns the keys sorted by
    ``(match_id, map_index)``.

    Args:
        feature_rows_by_scope: Mapping scope name -> feature-row
            table (needs ``match_id``, ``map_index``, ``is_played``,
            ``outcome_ordinal``, ``event_name`` and ``date``).
        common_start: The inclusive first date string from
            :func:`common_start_date`.

    Returns:
        A DataFrame with columns ``match_id`` (str), ``map_index``
        (int), ``outcome_ordinal`` (int) and ``date``
        (``pandas.Timestamp``), sorted by ``match_id`` then
        ``map_index``.

    Raises:
        ValueError: If ``feature_rows_by_scope`` is empty; if any
            common key has different outcome ordinals across scopes;
            or if the common key set is empty.
        KeyError: If a required feature-row column is missing.
    """
    if not feature_rows_by_scope:
        raise ValueError("feature_rows_by_scope must not be empty")
    start_ts = asof.parse_query_date(common_start)
    per_scope: dict[str, dict[tuple[str, int], tuple[int, object]]] = {}
    for scope_name, frame in feature_rows_by_scope.items():
        dates = asof.parse_date_column(frame["date"])
        is_played = frame["is_played"].to_numpy(dtype=bool)
        outcomes = frame["outcome_ordinal"].to_numpy(dtype=int)
        event_names = frame["event_name"].astype(str).to_numpy()
        is_emea = np.asarray(
            [name.startswith("VCT 2026: EMEA") for name in event_names],
            dtype=bool,
        )
        mask = (
            is_played
            & (outcomes >= 0)
            & is_emea
            & (dates >= start_ts).to_numpy()
        )
        selected = frame.loc[mask]
        selected_dates = dates.loc[mask]
        entries: dict[tuple[str, int], tuple[int, object]] = {}
        for pos, (match_id, map_index) in enumerate(
            zip(
                selected["match_id"].astype(str).tolist(),
                selected["map_index"].astype(int).tolist(),
            )
        ):
            entries[(match_id, map_index)] = (
                int(selected["outcome_ordinal"].iloc[pos]),
                selected_dates.iloc[pos],
            )
        per_scope[scope_name] = entries
    scope_names = list(per_scope)
    common_keys = set(per_scope[scope_names[0]])
    for scope_name in scope_names[1:]:
        common_keys &= set(per_scope[scope_name])
    if not common_keys:
        raise ValueError(
            "no common EMEA keys at or after "
            f"{common_start} across scopes {scope_names}"
        )
    rows: list[dict] = []
    for match_id, map_index in sorted(common_keys):
        outcomes = [
            per_scope[scope_name][(match_id, map_index)][0]
            for scope_name in scope_names
        ]
        if len(set(outcomes)) != 1:
            raise ValueError(
                "common key "
                f"({match_id!r}, {map_index}) has different "
                f"outcome_ordinal values across scopes: "
                f"{dict(zip(scope_names, outcomes))}"
            )
        date_value = per_scope[scope_names[0]][
            (match_id, map_index)
        ][1]
        rows.append(
            {
                "match_id": match_id,
                "map_index": int(map_index),
                "outcome_ordinal": int(outcomes[0]),
                "date": date_value,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["match_id", "map_index", "outcome_ordinal", "date"],
    )


def binary_row_losses(p_a: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute per-row binary map log losses (D4).

    For ``y < 2`` (team A won) the loss is ``-log(clip(p_a))``; for
    ``y >= 2`` it is ``-log(clip(1 - p_a))``, with ``p_a`` clipped to
    ``[1e-12, 1 - 1e-12]``. Equals
    ``region_splits.map_row_losses(...)["map_binary_log_loss"]`` for
    any four-way input with ``p_a = p0 + p1``.

    Args:
        p_a: The ``(n,)`` predicted P(side A wins) array.
        y: The ``(n,)`` true outcome ordinals.

    Returns:
        An ``(n,)`` float array of binary log losses.

    Raises:
        ValueError: If ``p_a`` and ``y`` have different shapes or are
            not 1-D.
    """
    p = np.asarray(p_a, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    if p.ndim != 1 or y_arr.ndim != 1:
        raise ValueError(
            "p_a and y must both be 1-D, got shapes "
            f"{p.shape} and {y_arr.shape}"
        )
    if p.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"p_a has {p.shape[0]} entries but y has "
            f"{y_arr.shape[0]}"
        )
    clipped = np.clip(p, 1e-12, 1.0 - 1e-12)
    a_won = y_arr < 2
    return np.where(
        a_won, -np.log(clipped), -np.log(1.0 - clipped)
    )


def _arm_row_losses(merged: pd.DataFrame, arm: str) -> dict:
    """Return per-row loss arrays for one arm.

    Args:
        merged: The aligned played eval-row frame.
        arm: One of the four arm names.

    Returns:
        A dict with ``map_rps``, ``map_log_loss`` and
        ``map_binary_log_loss`` arrays for the four-way arms, or only
        ``map_binary_log_loss`` for the binary arm (from
        :func:`binary_row_losses` over ``p_A = p0 + p1``).

    Raises:
        ValueError: If ``arm`` is unknown or a loss helper rejects
            its inputs (propagated).
        KeyError: If a required column is missing.
    """
    probs, y, _match_ids = _arm_probabilities(merged, arm)
    if arm == "binary":
        p_a = probs[:, 0] + probs[:, 1]
        return {
            "map_binary_log_loss": binary_row_losses(p_a, y),
        }
    return region_splits.map_row_losses(probs, y)


def part_a_block(
    arm_results: Mapping[str, dict],
    windows: Sequence,
) -> dict:
    """Build the JSON-ready Part A report block.

    Args:
        arm_results: Mapping arm name -> :func:`run_arms` result.
        windows: The Part A evaluation windows.

    Returns:
        A dict with ``counts`` (``n_maps``, ``n_matches``,
        ``n_windows`` and per-subset ``subset_counts`` on the
        temperature arm's canonical eval rows) and ``arms`` mapping
        each arm name to its map/series metrics, per-event metrics,
        region-side breakdown, windows, temperatures (temperature arm
        only) and fit time.

    Raises:
        KeyError: If the temperature arm or a required result key is
            missing.
    """
    arms_out: dict = {}
    for arm, res in arm_results.items():
        entry = {
            "map": res["map"],
            "series": res["series_metrics"],
            "per_event": res["per_event"],
            "region_side": res["region_side"],
            "windows": res["windows"],
            "fit_seconds_total": float(
                res["fit_seconds_total"]
            ),
            "feature_seconds": float(res["feature_seconds"]),
        }
        if "temperatures" in res:
            entry["temperatures"] = list(res["temperatures"])
        arms_out[arm] = entry
    base = arm_results["temperature"]["merged"]
    subset_counts: dict = {}
    for subset in region_splits.SUBSETS:
        mask = region_splits.subset_mask(base, subset)
        subset_counts[subset] = {
            "n_maps": int(mask.sum()),
            "n_matches": (
                int(base.loc[mask, "match_id"].nunique())
                if bool(mask.any())
                else 0
            ),
        }
    return {
        "counts": {
            "n_maps": len(base),
            "n_matches": int(base["match_id"].nunique()),
            "n_windows": len(windows),
            "subset_counts": subset_counts,
        },
        "arms": arms_out,
    }


def _restrict_to_common(
    merged: pd.DataFrame,
    common_keys: pd.DataFrame,
    scope: str,
    arm: str,
) -> pd.DataFrame:
    """Filter and order a merged frame to the common key table (D3).

    Args:
        merged: The scope/arm aligned played eval-row frame.
        common_keys: The :func:`common_eval_keys` frame.
        scope: The scope name (used in error messages).
        arm: The arm name (used in error messages).

    Returns:
        A new frame with the rows of ``merged`` matching every common
        key, in ``common_keys`` order, with an extra check that the
        outcome ordinals agree with ``common_keys``.

    Raises:
        ValueError: If any common key is missing from ``merged`` or
            its ``outcome_ordinal`` disagrees with ``common_keys``.
        KeyError: If a required column is missing.
    """
    common_list = list(
        zip(
            common_keys["match_id"].astype(str).tolist(),
            common_keys["map_index"].astype(int).tolist(),
        )
    )
    merged_keys = set(
        zip(
            merged["match_id"].astype(str).tolist(),
            merged["map_index"].astype(int).tolist(),
        )
    )
    missing = [key for key in common_list if key not in merged_keys]
    if missing:
        raise ValueError(
            f"scope {scope!r} arm {arm!r} is missing {len(missing)} "
            f"common keys (first: {missing[0]!r})"
        )
    indexed = merged.copy()
    indexed["_match_key"] = merged["match_id"].astype(str)
    indexed["_map_key"] = merged["map_index"].astype(int)
    indexed = indexed.set_index(["_match_key", "_map_key"])
    selected = indexed.loc[common_list].reset_index()
    selected = selected.drop(
        columns=["_match_key", "_map_key"]
    )
    if not np.array_equal(
        selected["outcome_ordinal"].to_numpy(dtype=int),
        common_keys["outcome_ordinal"].to_numpy(dtype=int),
    ):
        raise ValueError(
            f"scope {scope!r} arm {arm!r} outcome_ordinal disagrees "
            "with the common key table"
        )
    return selected


def _restrict_arm_to_common(
    arm_result: dict,
    common_keys: pd.DataFrame,
    scope: str,
    arm: str,
) -> dict:
    """Return a copy of one arm result restricted to common keys.

    Args:
        arm_result: One arm's :func:`run_arms` result dict.
        common_keys: The :func:`common_eval_keys` frame.
        scope: The scope name (for error messages).
        arm: The arm name (for error messages).

    Returns:
        A shallow copy of ``arm_result`` whose ``merged`` frame is
        restricted to ``common_keys`` order.

    Raises:
        ValueError: If a common key is missing or outcomes disagree
            (propagated from :func:`_restrict_to_common`).
        KeyError: If a required column is missing.
    """
    out = dict(arm_result)
    out["merged"] = _restrict_to_common(
        arm_result["merged"], common_keys, scope, arm
    )
    return out


def _filter_series_common(
    series_preds: pd.DataFrame,
    series_rows: pd.DataFrame,
    common_series_ids: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict series predictions/rows to the common series sets.

    Args:
        series_preds: The arm's series prediction frame.
        series_rows: The aligned series row table.
        common_series_ids: The sorted match ids present in every
            scope's known-veto series rows.

    Returns:
        A ``(preds, rows)`` pair of aligned frames, ``preds`` in its
        original order and ``rows`` reordered to match it; both empty
        when there are no matching ids.

    Raises:
        ValueError: If the filtered rows cannot be aligned to the
            filtered predictions.
        KeyError: If a required column is missing.
    """
    if len(series_preds) == 0 or len(common_series_ids) == 0:
        return (
            series_preds.iloc[0:0].reset_index(drop=True),
            series_rows.iloc[0:0].reset_index(drop=True),
        )
    wanted = {str(match_id) for match_id in common_series_ids}
    preds = series_preds[
        series_preds["match_id"].astype(str).isin(wanted)
    ].reset_index(drop=True)
    if len(preds) == 0:
        return (
            preds,
            series_rows.iloc[0:0].reset_index(drop=True),
        )
    order = {
        str(match_id): position
        for position, match_id in enumerate(
            preds["match_id"].tolist()
        )
    }
    rows = series_rows[
        series_rows["match_id"].astype(str).isin(set(order))
    ].copy()
    rows["_order"] = (
        rows["match_id"].astype(str).map(order).astype(int)
    )
    rows = rows.sort_values("_order").drop(columns=["_order"])
    rows = rows.reset_index(drop=True)
    if (
        rows["match_id"].astype(str).tolist()
        != preds["match_id"].astype(str).tolist()
    ):
        raise ValueError(
            "common series rows are not aligned to series predictions"
        )
    return preds, rows


def part_b_block(
    part_b_frames: Mapping[str, Mapping[str, dict]],
    common_keys: pd.DataFrame,
    common_series_ids: Sequence[str],
    common_start: str,
) -> dict:
    """Build the JSON-ready Part B report block.

    Args:
        part_b_frames: Mapping scope -> arm -> restricted
            :func:`run_arms` result (merged frames already filtered to
            the common key order).
        common_keys: The :func:`common_eval_keys` frame.
        common_series_ids: Sorted match ids of the common set that
            have a known-veto series row in every scope.
        common_start: The common start date string.

    Returns:
        A dict with ``common_start``, ``n_common_maps``,
        ``n_common_matches``, ``n_common_series`` and ``scopes``
        mapping each scope to ``arms`` (arm -> map/series metrics,
        windows, temperatures, fit time) and ``window_train_counts``
        (per-window training-match/map counts from the temperature
        arm).

    Raises:
        KeyError: If a required frame column or arm result key is
            missing.
        ValueError: If series alignment fails (propagated from
            :func:`_score_series` / :func:`_filter_series_common`).
    """
    scopes_out: dict = {}
    for scope, arms in part_b_frames.items():
        arms_out: dict = {}
        for arm, res in arms.items():
            merged = res["merged"]
            series_preds, series_rows = _filter_series_common(
                res["series"],
                res["series_eval_rows"],
                common_series_ids,
            )
            entry = {
                "map": _score_arm(merged, arm),
                "series": _score_series(
                    series_preds, series_rows
                ),
                "windows": res["windows"],
                "fit_seconds_total": float(
                    res["fit_seconds_total"]
                ),
            }
            if "temperatures" in res:
                entry["temperatures"] = list(res["temperatures"])
            arms_out[arm] = entry
        window_train_counts: list[dict] = []
        temp_windows = arms.get("temperature", {}).get(
            "windows", []
        )
        for window in temp_windows:
            window_train_counts.append(
                {
                    "index": int(window["index"]),
                    "start": window["start"],
                    "end": window["end"],
                    "n_train_matches": window.get(
                        "n_train_matches"
                    ),
                    "n_train_maps": window.get("n_train_maps"),
                }
            )
        scopes_out[scope] = {
            "arms": arms_out,
            "window_train_counts": window_train_counts,
        }
    return {
        "common_start": str(common_start),
        "n_common_maps": len(common_keys),
        "n_common_matches": int(
            common_keys["match_id"].nunique()
        ),
        "n_common_series": len(common_series_ids),
        "scopes": scopes_out,
    }


def _empty_bootstrap_entry(
    draws: int, metrics: Sequence[str]
) -> dict:
    """Return the zero-count, ``None``-field bootstrap cell.

    Args:
        draws: The configured bootstrap draw count.
        metrics: The metric names the cell must carry.

    Returns:
        A dict with ``n_rows = 0``, ``n_clusters = 0``,
        ``n_draws = draws`` and each metric mapped to a dict of
        ``None`` fields (``point``, ``mean``, ``ci95_low``,
        ``ci95_high``, ``p_delta_lt_0``).

    Raises:
        Nothing.
    """
    entry: dict = {
        "n_rows": 0,
        "n_clusters": 0,
        "n_draws": int(draws),
    }
    for metric in metrics:
        entry[metric] = {
            "point": None,
            "mean": None,
            "ci95_low": None,
            "ci95_high": None,
            "p_delta_lt_0": None,
        }
    return entry


def bootstrap_part_a(
    arm_results: Mapping[str, dict], draws: int, seed: int
) -> dict:
    """Run the Part A paired match-clustered bootstrap (D4).

    For every subset in ``BOOTSTRAP_SUBSETS`` builds one draw matrix
    with seed ``seed + subset_position`` and reuses it across all
    comparisons and metrics (common random numbers). Comparisons:
    ``ordinal_minus_temperature``, ``multinomial_minus_temperature``
    and ``binary_minus_temperature`` (binary only on
    ``map_binary_log_loss``), plus ``binary_minus_ordinal`` on
    ``map_binary_log_loss``. All arms share canonical row order from
    :func:`run_arms`.

    Args:
        arm_results: Mapping arm name -> :func:`run_arms` result.
        draws: Bootstrap draw count (must be >= 1).
        seed: Base RNG seed.

    Returns:
        A dict ``{label: {subset: entry}}`` where each entry has
        ``n_rows``, ``n_clusters``, ``n_draws`` and one
        :func:`evaluation.region_splits.paired_bootstrap_delta` dict
        per applicable metric (``null`` fields on an empty subset).

    Raises:
        ValueError: If ``draws`` is not positive or a loss/bootstrap
            helper rejects its inputs (propagated).
        KeyError: If an arm result or required frame column is
            missing.
    """
    row_losses = {
        arm: _arm_row_losses(res["merged"], arm)
        for arm, res in arm_results.items()
    }
    base_merged = arm_results["temperature"]["merged"]
    bootstrap: dict = {
        label: {} for label, _a, _b, _metrics in _PART_A_COMPARISONS
    }
    for position, subset in enumerate(
        region_splits.BOOTSTRAP_SUBSETS
    ):
        mask = region_splits.subset_mask(base_merged, subset)
        n_rows = int(mask.sum())
        if n_rows == 0:
            for label, _a, _b, metrics in _PART_A_COMPARISONS:
                bootstrap[label][subset] = _empty_bootstrap_entry(
                    draws, metrics
                )
            continue
        match_ids = base_merged.loc[mask, "match_id"].to_numpy()
        inverse, counts, idx = region_splits.make_cluster_draws(
            match_ids, draws, int(seed) + position
        )
        for label, arm_a, arm_b, metrics in _PART_A_COMPARISONS:
            entry: dict = {
                "n_rows": n_rows,
                "n_clusters": int(counts.shape[0]),
                "n_draws": int(draws),
            }
            for metric in metrics:
                loss_a = row_losses[arm_a][metric][mask]
                loss_b = row_losses[arm_b][metric][mask]
                entry[metric] = region_splits.paired_bootstrap_delta(
                    loss_a, loss_b, inverse, counts, idx
                )
            bootstrap[label][subset] = entry
    return bootstrap


def bootstrap_part_b(
    part_b_frames: Mapping[str, Mapping[str, dict]],
    draws: int,
    seed: int,
) -> dict:
    """Run the Part B paired match-clustered bootstrap (D4).

    Uses one draw matrix (seed ``seed``) over the common key match
    ids, reused across all arms, comparisons and metrics (common
    random numbers). For each arm, compares scopes ``v2`` minus
    ``v1``, ``world2026`` minus ``v1`` and ``world2026`` minus ``v2``
    on ``map_log_loss``, ``map_rps`` and ``map_binary_log_loss``
    (``map_binary_log_loss`` only for the binary arm).

    Args:
        part_b_frames: Mapping scope -> arm -> restricted
            :func:`run_arms` result.
        draws: Bootstrap draw count (must be >= 1).
        seed: RNG seed for the common-set draw matrix.

    Returns:
        A dict ``{arm: {label: entry}}`` where each entry has
        ``n_rows``, ``n_clusters``, ``n_draws`` and one
        :func:`evaluation.region_splits.paired_bootstrap_delta` dict
        per applicable metric. Labels whose scopes are absent are
        omitted.

    Raises:
        ValueError: If ``draws`` is not positive or a loss/bootstrap
            helper rejects its inputs (propagated).
        KeyError: If a required arm/frame key is missing.
    """
    scopes = list(part_b_frames)
    if not scopes:
        raise ValueError("part_b_frames must not be empty")
    arms = list(part_b_frames[scopes[0]])
    row_losses: dict[str, dict[str, dict]] = {}
    for scope in scopes:
        row_losses[scope] = {}
        for arm in arms:
            row_losses[scope][arm] = _arm_row_losses(
                part_b_frames[scope][arm]["merged"], arm
            )
    base_merged = part_b_frames[scopes[0]][arms[0]]["merged"]
    n_rows = len(base_merged)
    match_ids = base_merged["match_id"].to_numpy()
    if n_rows > 0:
        inverse, counts, idx = region_splits.make_cluster_draws(
            match_ids, draws, int(seed)
        )
    else:
        inverse = np.zeros(0, dtype=int)
        counts = np.zeros(0, dtype=float)
        idx = np.zeros((int(draws), 0), dtype=int)
    bootstrap: dict = {}
    for arm in arms:
        metrics = (
            ("map_binary_log_loss",)
            if arm == "binary"
            else (
                "map_log_loss",
                "map_rps",
                "map_binary_log_loss",
            )
        )
        bootstrap[arm] = {}
        for label, scope_a, scope_b in _PART_B_COMPARISONS:
            if scope_a not in row_losses or (
                scope_b not in row_losses
            ):
                continue
            if n_rows == 0:
                bootstrap[arm][label] = _empty_bootstrap_entry(
                    draws, metrics
                )
                continue
            entry: dict = {
                "n_rows": n_rows,
                "n_clusters": int(counts.shape[0]),
                "n_draws": int(draws),
            }
            for metric in metrics:
                loss_a = row_losses[scope_a][arm][metric]
                loss_b = row_losses[scope_b][arm][metric]
                entry[metric] = region_splits.paired_bootstrap_delta(
                    loss_a, loss_b, inverse, counts, idx
                )
            bootstrap[arm][label] = entry
    return bootstrap


def parity_block(
    part_a_arm_results: Mapping[str, dict],
    part_a: Mapping,
    part_b_frames: Mapping[str, Mapping[str, dict]],
    common_keys: pd.DataFrame,
    corpus: str,
) -> dict:
    """Build the D6 parity and count-integrity block.

    Compares world2026 temperature-kind Part B predictions on the
    common keys with Part A (recording ``max_abs_diff`` and any
    missing keys), and checks Part A's temperature map metrics and
    counts against task 115's recorded values and the expected common
    set counts.

    Args:
        part_a_arm_results: Mapping arm -> :func:`run_arms` result
            for Part A.
        part_a: The Part A report block (needs ``counts`` and
            ``arms``).
        part_b_frames: Mapping scope -> arm -> restricted
            :func:`run_arms` result.
        common_keys: The :func:`common_eval_keys` frame.
        corpus: The corpus scope name.

    Returns:
        A dict with ``part_a_b_parity`` (``n_common_keys``,
        ``n_compared``, ``missing_in_part_a``, ``missing_in_part_b``,
        ``max_abs_diff``), ``m49_parity`` (``expected``, ``actual``,
        ``rounded_actual``, ``matches_task115``) and
        ``counts`` (expected/actual for both parts plus match flags).

    Raises:
        KeyError: If a required frame column or report key is missing.
        ValueError: If a merged frame has duplicate keys or a missing
            probability column (propagated from pandas/numpy).
    """
    part_a_merged = part_a_arm_results["temperature"]["merged"]
    part_b_merged = part_b_frames[corpus]["temperature"]["merged"]
    part_a_indexed = part_a_merged.copy()
    part_a_indexed["_match_key"] = part_a_indexed[
        "match_id"
    ].astype(str)
    part_a_indexed["_map_key"] = part_a_indexed[
        "map_index"
    ].astype(int)
    part_a_indexed = part_a_indexed.set_index(
        ["_match_key", "_map_key"]
    )
    prob_columns = [f"tmp_p{i}" for i in range(4)]
    common_list = list(
        zip(
            common_keys["match_id"].astype(str).tolist(),
            common_keys["map_index"].astype(int).tolist(),
        )
    )
    part_b_keys = set(
        zip(
            part_b_merged["match_id"].astype(str).tolist(),
            part_b_merged["map_index"].astype(int).tolist(),
        )
    )
    missing_in_part_b = [
        key for key in common_list if key not in part_b_keys
    ]
    part_b_indexed = part_b_merged.copy()
    part_b_indexed["_match_key"] = part_b_indexed[
        "match_id"
    ].astype(str)
    part_b_indexed["_map_key"] = part_b_indexed[
        "map_index"
    ].astype(int)
    part_b_indexed = part_b_indexed.set_index(
        ["_match_key", "_map_key"]
    )
    max_abs_diff: float | None = None
    n_compared = 0
    missing_in_part_a: list[tuple[str, int]] = []
    for key in common_list:
        if key in missing_in_part_b:
            continue
        if key not in part_a_indexed.index:
            missing_in_part_a.append(key)
            continue
        diff = np.abs(
            part_a_indexed.loc[key, prob_columns].to_numpy(
                dtype=float
            )
            - part_b_indexed.loc[key, prob_columns].to_numpy(
                dtype=float
            )
        )
        row_max = float(np.max(diff))
        max_abs_diff = (
            row_max
            if max_abs_diff is None
            else max(max_abs_diff, row_max)
        )
        n_compared += 1
    temp_map = part_a["arms"]["temperature"]["map"]
    actual_m49 = {
        "all_log_loss": _optional_float(
            temp_map["all"]["log_loss"]
        ),
        "within_region_log_loss": _optional_float(
            temp_map["within_region"]["log_loss"]
        ),
        "cross_region_log_loss": _optional_float(
            temp_map["cross_region"]["log_loss"]
        ),
        "international_log_loss": _optional_float(
            temp_map["international"]["log_loss"]
        ),
        "cross_region_ece": _optional_float(
            temp_map["cross_region"]["ece"]
        ),
    }
    rounded_actual = {
        key: (
            None
            if value is None
            else round(float(value), 6)
        )
        for key, value in actual_m49.items()
    }
    matches_task115 = all(
        rounded_actual[key] == expected
        for key, expected in _M49_EXPECTED.items()
    )
    actual_counts_a = {
        "n_maps": int(part_a["counts"]["n_maps"]),
        "n_matches": int(part_a["counts"]["n_matches"]),
        "n_windows": int(part_a["counts"]["n_windows"]),
    }
    actual_counts_b = {
        "n_common_maps": len(common_keys),
        "n_common_matches": int(
            common_keys["match_id"].nunique()
        ),
    }
    counts_match = (
        actual_counts_a == _EXPECTED_COUNTS_PART_A
        and actual_counts_b == _EXPECTED_COUNTS_PART_B
    )
    return {
        "part_a_b_parity": {
            "n_common_keys": len(common_keys),
            "n_compared": int(n_compared),
            "missing_in_part_a": len(missing_in_part_a),
            "missing_in_part_b": len(missing_in_part_b),
            "max_abs_diff": max_abs_diff,
        },
        "m49_parity": {
            "expected": dict(_M49_EXPECTED),
            "actual": actual_m49,
            "rounded_actual": rounded_actual,
            "matches_task115": bool(matches_task115),
        },
        "counts": {
            "expected": {
                "part_a": dict(_EXPECTED_COUNTS_PART_A),
                "part_b": dict(_EXPECTED_COUNTS_PART_B),
            },
            "actual": {
                "part_a": actual_counts_a,
                "part_b": actual_counts_b,
            },
            "matches_expected": bool(counts_match),
        },
    }


def full_fit_block(scope: dict) -> dict:
    """Fit the adopted form once on all played maps of a scope (D1).

    Fits ``ordinal_logit`` plus its OOF temperature on every played
    map of the scope (all matches as the fold table), and also fits
    full ``multinomial_logit`` and ``binary_logit`` models on the same
    rows to record their convergence and training size. No model file
    is written.

    Args:
        scope: The dict from :func:`load_scope`.

    Returns:
        A dict with ``model_form``, ``n_train``, ``converged``,
        ``n_iter``, ``final_loss``, ``T``, ``calibration_nll_at_t1``,
        ``calibration_nll_at_t_star``, ``thresholds``,
        ``coefficients`` (name -> value), ``standardizer_stds``,
        ``fit_seconds`` and ``multinomial`` / ``binary`` sub-dicts
        with ``converged``, ``n_train``, ``n_iter``, ``final_loss``
        and ``fit_seconds``.

    Raises:
        ValueError: If the feature matrix / masks are invalid or a fit
            rejects its inputs (propagated from ``models`` /
            ``evaluation.region_splits.fit_window``).
        KeyError: If a required column or result key is missing.
    """
    feature_rows = scope["feature_rows"]
    config = scope["config"]
    X = np.asarray(scope["X"], dtype=float)
    matches_df = scope["matches_df"]
    train_matches_df = matches_df[["match_id", "date"]].reset_index(
        drop=True
    )
    is_played = feature_rows["is_played"].to_numpy(dtype=bool)
    y_all = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    played_mask = is_played & (y_all >= 0)
    row_ids = feature_rows["match_id"].to_numpy()
    penalty_weights = (
        None
        if config.l2_penalty_weights is None
        else np.asarray(config.l2_penalty_weights, dtype=float)
    )
    row_is_cross = None
    if config.cross_temperature_prior_sd is not None:
        row_is_cross = (
            feature_rows["pair_kind"].to_numpy() == "cross"
        )
    fit_start = time.perf_counter()
    fit = region_splits.fit_window(
        X,
        y_all,
        row_ids,
        played_mask,
        train_matches_df,
        float(config.l2_lambda),
        feature_names=config.feature_names,
        penalty_weights=penalty_weights,
        row_is_cross=row_is_cross,
        cross_temperature_prior_sd=(
            config.cross_temperature_prior_sd
        ),
    )
    fit_seconds = time.perf_counter() - fit_start
    X_played = X[played_mask]
    y_played = y_all[played_mask]
    mn_start = time.perf_counter()
    mn_model = multinomial_logit.fit(
        X_played,
        y_played,
        l2_lambda=float(config.l2_lambda),
        feature_names=config.feature_names,
    )
    mn_seconds = time.perf_counter() - mn_start
    bin_start = time.perf_counter()
    bin_model = binary_logit.fit(
        X_played,
        (y_played <= 1).astype(int),
        l2_lambda=float(config.l2_lambda),
        feature_names=config.feature_names,
    )
    bin_seconds = time.perf_counter() - bin_start
    model = fit.model
    return {
        "model_form": _shared.ADOPTED_MODEL_FORM,
        "n_train": int(model.n_train),
        "converged": bool(model.converged),
        "n_iter": int(model.n_iter),
        "final_loss": float(model.final_loss),
        "T": float(fit.temperature),
        "calibration_nll_at_t1": float(
            fit.calibration_nll_at_t1
        ),
        "calibration_nll_at_t_star": float(
            fit.calibration_nll_at_t_star
        ),
        "thresholds": [
            float(value) for value in model.thresholds
        ],
        "coefficients": {
            name: float(value)
            for name, value in zip(
                model.feature_names, model.coefficients
            )
        },
        "standardizer_stds": {
            name: float(value)
            for name, value in zip(
                model.feature_names, model.standardizer_stds
            )
        },
        "fit_seconds": float(fit_seconds),
        "multinomial": {
            "converged": bool(mn_model.converged),
            "n_train": int(mn_model.n_train),
            "n_iter": int(mn_model.n_iter),
            "final_loss": float(mn_model.final_loss),
            "fit_seconds": float(mn_seconds),
        },
        "binary": {
            "converged": bool(bin_model.converged),
            "n_train": int(bin_model.n_train),
            "n_iter": int(bin_model.n_iter),
            "final_loss": float(bin_model.final_loss),
            "fit_seconds": float(bin_seconds),
        },
    }


def _optional_float(value: object) -> float | None:
    """Convert a metric value to float, preserving ``None``.

    Args:
        value: A numeric metric value or ``None``.

    Returns:
        ``None`` when ``value`` is ``None``, else ``float(value)``.

    Raises:
        TypeError / ValueError: If ``value`` is neither ``None`` nor
            convertible to float (propagated).
    """
    if value is None:
        return None
    return float(value)


def _bootstrap_metric(
    block: Mapping | None, subset: str | None, metric: str
) -> dict:
    """Safely read one bootstrap metric dict from a nested block.

    Args:
        block: The label-level bootstrap mapping (or ``None``).
        subset: The subset key, or ``None`` for the Part B shape
            where metrics sit directly under the label.
        metric: The metric name to fetch.

    Returns:
        The metric dict (with ``point`` / ``ci95_low`` /
        ``ci95_high`` / etc.), or an empty dict when any level is
        missing or not a mapping.

    Raises:
        Nothing.
    """
    if not isinstance(block, Mapping):
        return {}
    node: object = block
    if subset is not None:
        node = block.get(subset)
        if not isinstance(node, Mapping):
            return {}
    value = node.get(metric)
    if not isinstance(value, Mapping):
        return {}
    return dict(value)


def decision_block(
    part_a_boot: Mapping[str, Mapping],
    part_a_metrics: Mapping[str, Mapping],
    part_b_boot: Mapping[str, Mapping],
) -> dict:
    """Apply the pre-registered M50b decision rules mechanically (D5).

    Evaluates the T, MN, BIN and SCOPE rules on the supplied bootstrap
    and metric dicts and builds the final model-form record. It never
    modifies ``ADOPTED_MODEL_FORM`` or any default:
    ``final_model_form.changed`` is always ``False`` and
    ``user_decision_needed`` is ``bool(flags)``.

    Args:
        part_a_boot: Part A bootstrap mapping
            ``label -> subset -> metric -> delta dict``.
        part_a_metrics: Part A map metrics mapping
            ``arm -> subset -> metric dict``.
        part_b_boot: Part B bootstrap mapping
            ``arm -> label -> metric -> delta dict``.

    Returns:
        A dict with ``checks`` (rule name -> values and boolean
        conditions), ``flags`` (fired flag names in fixed order),
        ``scope_verdicts`` (``temperature`` arm Part B label ->
        ``helps`` / ``hurts`` / ``inconclusive``),
        ``final_model_form`` (the D5 record) and ``outcome_note``.

    Raises:
        Nothing (unknown/missing keys make the affected condition
        false rather than raising).
    """
    # T: ordinal minus temperature, all subset, map_log_loss.
    t_metric = _bootstrap_metric(
        part_a_boot.get("ordinal_minus_temperature"),
        "all",
        "map_log_loss",
    )
    t_high = t_metric.get("ci95_high")
    t_fired = bool(t_high is not None and float(t_high) < 0.0)

    # MN: multinomial minus temperature on all log loss + rps + cross.
    mn_all = _bootstrap_metric(
        part_a_boot.get("multinomial_minus_temperature"),
        "all",
        "map_log_loss",
    )
    mn_high = mn_all.get("ci95_high")
    mn_rps_points = {}
    for subset in region_splits.BOOTSTRAP_SUBSETS:
        rps_metric = _bootstrap_metric(
            part_a_boot.get("multinomial_minus_temperature"),
            subset,
            "map_rps",
        )
        mn_rps_points[subset] = rps_metric.get("point")
    mn_rps_ok = all(
        value is not None and float(value) <= 0.0
        for value in mn_rps_points.values()
    )
    mn_cross = _bootstrap_metric(
        part_a_boot.get("multinomial_minus_temperature"),
        "cross_region",
        "map_log_loss",
    )
    mn_cross_point = mn_cross.get("point")
    mn_cross_ok = bool(
        mn_cross_point is not None
        and float(mn_cross_point) <= 0.0
    )
    mn_fired = bool(
        mn_high is not None
        and float(mn_high) < 0.0
        and mn_rps_ok
        and mn_cross_ok
    )

    # BIN: binary minus ordinal binary log loss or accuracy gap.
    bin_delta = _bootstrap_metric(
        part_a_boot.get("binary_minus_ordinal"),
        "all",
        "map_binary_log_loss",
    )
    bin_point = bin_delta.get("point")
    bin_ll_ok = bool(
        bin_point is not None
        and float(bin_point) < -0.05
    )
    accuracy_gap: float | None = None
    try:
        binary_metrics = part_a_metrics["binary"]["all"]
        ordinal_metrics = part_a_metrics["ordinal"]["all"]
        bin_acc = binary_metrics.get("binary_accuracy")
        ord_acc = ordinal_metrics.get("binary_accuracy")
        if bin_acc is not None and ord_acc is not None:
            accuracy_gap = float(bin_acc) - float(ord_acc)
    except (KeyError, TypeError):
        accuracy_gap = None
    bin_acc_ok = bool(
        accuracy_gap is not None and accuracy_gap > 0.10
    )
    bin_fired = bool(bin_ll_ok or bin_acc_ok)

    # SCOPE: Part B temperature arm map_log_loss verdicts.
    scope_verdicts: dict = {}
    scope_values: dict = {}
    temp_scope_boot = part_b_boot.get("temperature", {})
    for label, _a, _b in _PART_B_COMPARISONS:
        label_entry = (
            temp_scope_boot.get(label)
            if isinstance(temp_scope_boot, Mapping)
            else None
        )
        metric = _bootstrap_metric(
            label_entry, None, "map_log_loss"
        )
        low = metric.get("ci95_low")
        high = metric.get("ci95_high")
        if high is not None and float(high) < 0.0:
            verdict = "helps"
        elif low is not None and float(low) > 0.0:
            verdict = "hurts"
        else:
            verdict = "inconclusive"
        scope_verdicts[label] = verdict
        scope_values[label] = {
            "point": metric.get("point"),
            "ci95_low": low,
            "ci95_high": high,
            "verdict": verdict,
        }
    scope_fired = (
        scope_verdicts.get("world2026_minus_v1") == "hurts"
    )

    fired_by_rule = {
        "T": t_fired,
        "MN": mn_fired,
        "BIN": bin_fired,
        "SCOPE": scope_fired,
    }
    flag_by_rule = {
        "T": "temperature_layer_questioned",
        "MN": "multinomial_beats_ordinal",
        "BIN": "granularity_costs",
        "SCOPE": "all_region_hurts_emea",
    }
    flags = [
        flag_by_rule[rule]
        for rule in ("T", "MN", "BIN", "SCOPE")
        if fired_by_rule[rule]
    ]
    checks = {
        "T": {
            "fired": t_fired,
            "flag": "temperature_layer_questioned",
            "ci95_high": t_high,
        },
        "MN": {
            "fired": mn_fired,
            "flag": "multinomial_beats_ordinal",
            "all_log_loss_ci95_high": mn_high,
            "rps_points": mn_rps_points,
            "rps_all_le_0": bool(mn_rps_ok),
            "cross_log_loss_point": mn_cross_point,
            "cross_log_loss_le_0": mn_cross_ok,
        },
        "BIN": {
            "fired": bin_fired,
            "flag": "granularity_costs",
            "binary_minus_ordinal_log_loss_point": bin_point,
            "log_loss_lt_minus_0_05": bin_ll_ok,
            "accuracy_gap": accuracy_gap,
            "accuracy_gt_0_10": bin_acc_ok,
        },
        "SCOPE": {
            "fired": scope_fired,
            "flag": "all_region_hurts_emea",
            "values": scope_values,
        },
    }
    form_spec = _shared.MODEL_FORM_SPECS[
        _shared.ADOPTED_MODEL_FORM
    ]
    feature_names = list(
        _shared.region_feature_names(
            _shared.M48_FEATURE_SPECS[form_spec.feature_set]
        )
    )
    final_model_form = {
        "model_form": _shared.ADOPTED_MODEL_FORM,
        "stage2_family": "ordinal_logit",
        "temperature": "single_oof_T",
        "cross_temperature": None,
        "l2_lambda": 1.0,
        "feature_names": feature_names,
        "training_scope": "world2026",
        "flags": flags,
        "user_decision_needed": bool(flags),
        "changed": False,
    }
    if flags:
        outcome_note = (
            "USER DECISION NEEDED: pre-registered flags fired "
            f"{flags}; the code did not change the model form."
        )
    else:
        outcome_note = (
            "confirmed: P35b uses m48_sep_wide / ordinal_logit + "
            "single OOF T, trained on world2026"
        )
    return {
        "checks": checks,
        "flags": flags,
        "scope_verdicts": scope_verdicts,
        "final_model_form": final_model_form,
        "outcome_note": outcome_note,
    }


def _dump_columns(merged: pd.DataFrame, arm: str) -> pd.DataFrame:
    """Select the D7 prediction-dump columns for one arm frame.

    Args:
        merged: The aligned played eval-row frame.
        arm: One of the four arm names.

    Returns:
        A DataFrame with columns ``match_id``, ``map_index``,
        ``window_index``, ``outcome_ordinal`` and ``p0``..``p3``
        holding the arm's active probabilities.

    Raises:
        ValueError: If ``arm`` is unknown.
        KeyError: If a required column is missing.
    """
    probs, _y, _ids = _arm_probabilities(merged, arm)
    frame = pd.DataFrame(
        {
            "match_id": merged["match_id"].to_numpy(),
            "map_index": merged["map_index"].to_numpy(dtype=int),
            "window_index": merged["window_index"].to_numpy(
                dtype=int
            ),
            "outcome_ordinal": merged[
                "outcome_ordinal"
            ].to_numpy(dtype=int),
        }
    )
    for j in range(4):
        frame[f"p{j}"] = probs[:, j]
    return frame


def _write_prediction_dumps(
    part_a_arm_results: Mapping[str, dict],
    part_b_frames: Mapping[str, Mapping[str, dict]],
    corpus: str,
    out_dir: Path,
) -> list[str]:
    """Write per-part/scope/arm prediction CSVs (D7).

    Creates ``out_dir`` if missing and writes
    ``<part>_<scope>_<arm>.csv`` for every arm with columns
    ``match_id``, ``map_index``, ``window_index``,
    ``outcome_ordinal``, ``p0..p3``.

    Args:
        part_a_arm_results: Part A arm results.
        part_b_frames: Part B restricted arm results.
        corpus: The Part A corpus scope name.
        out_dir: The dump directory.

    Returns:
        The list of written file paths as strings.

    Raises:
        ValueError: If an arm is unknown (propagated from
            :func:`_dump_columns`).
        KeyError: If a required frame column is missing.
        OSError: If the directory or a file cannot be written.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for arm, res in part_a_arm_results.items():
        frame = _dump_columns(res["merged"], arm)
        path = out_path / f"part_a_{corpus}_{arm}.csv"
        frame.to_csv(path, index=False)
        written.append(str(path))
    for scope, arms in part_b_frames.items():
        for arm, res in arms.items():
            frame = _dump_columns(res["merged"], arm)
            path = out_path / f"part_b_{scope}_{arm}.csv"
            frame.to_csv(path, index=False)
            written.append(str(path))
    return written


def _git_head() -> str | None:
    """Return the repository HEAD commit hash when available.

    Args:
        Nothing.

    Returns:
        The ``git rev-parse HEAD`` output as a stripped string, or
        ``None`` when git is unavailable or the command fails.

    Raises:
        Nothing (all subprocess/OS errors are caught).
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _common_series_ids(
    scope_data: Mapping[str, dict],
    common_keys: pd.DataFrame,
) -> list[str]:
    """Find common match ids with known-veto series in every scope.

    Args:
        scope_data: Mapping scope -> :func:`load_scope` dict.
        common_keys: The common EMEA key table.

    Returns:
        Sorted common-set match ids that have a known-veto series row
        in every scope's series table.

    Raises:
        Nothing (an empty series table contributes an empty id set).
    """
    if not scope_data:
        return []
    common_match_ids = {
        str(value) for value in common_keys["match_id"].tolist()
    }
    intersection = set(common_match_ids)
    for scope in scope_data.values():
        series_rows = scope["series_rows"]
        if len(series_rows) == 0:
            return []
        scope_ids = {
            str(value)
            for value in series_rows["match_id"].tolist()
        }
        intersection &= scope_ids
    return sorted(intersection)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the full-retrain and scope-ablation comparison end to end.

    Args:
        argv: The argument list to parse (``None`` means
            ``sys.argv[1:]``).

    Returns:
        ``0`` on success.

    Raises:
        ValueError: If the report path or dump directory is guarded,
            scopes are malformed, a common key is missing or has a
            mismatched outcome, a metric/model/feature step fails, or
            a required config guard is violated (propagated).
        FileNotFoundError: If a scope's input table is missing
            (propagated from :func:`load_scope`).
        KeyError: If a required table column or report key is missing
            (propagated).
        OSError: If the report or a dump cannot be written.
    """
    start_time = time.perf_counter()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = Path(args.output_dir)
    report_path = Path(args.report_path)
    _guard_path(report_path, output_dir)
    dump_dir: Path | None = None
    if args.dump_predictions is not None:
        _guard_path(args.dump_predictions, output_dir)
        dump_dir = Path(args.dump_predictions)
    scopes = _parse_scopes(args.scopes, args.corpus)
    with_series = not bool(args.no_series)
    timings: dict[str, float] = {}
    load_seconds: dict[str, float] = {}
    scope_data: dict[str, dict] = {}
    for scope in scopes:
        scope_start = time.perf_counter()
        scope_data[scope] = load_scope(output_dir, scope)
        load_seconds[scope] = time.perf_counter() - scope_start
    timings["load_scopes_seconds"] = float(
        sum(load_seconds.values())
    )
    corpus = args.corpus
    corpus_scope = scope_data[corpus]
    corpus_match_dates = corpus_scope["matches_df"][
        ["match_id", "date"]
    ].reset_index(drop=True)
    all_windows = region_splits.build_windows(
        corpus_match_dates,
        args.eval_start,
        args.refit_days,
    )
    part_a_windows = (
        all_windows[: int(args.max_windows)]
        if args.max_windows is not None
        else list(all_windows)
    )
    part_a_start = time.perf_counter()
    part_a_arm_results = run_arms(
        corpus_scope, part_a_windows, with_series
    )
    part_a = part_a_block(part_a_arm_results, part_a_windows)
    timings["part_a_seconds"] = time.perf_counter() - part_a_start
    boot_a_start = time.perf_counter()
    part_a_boot = bootstrap_part_a(
        part_a_arm_results,
        int(args.bootstrap_draws),
        int(args.seed),
    )
    timings["bootstrap_part_a_seconds"] = (
        time.perf_counter() - boot_a_start
    )
    match_tables = {
        scope: scope_data[scope]["matches_df"] for scope in scopes
    }
    common_start = common_start_date(
        match_tables,
        args.eval_start,
        int(args.refit_days),
        splits.MIN_TRAIN_MATCHES,
    )
    feature_rows_by_scope = {
        scope: scope_data[scope]["feature_rows"]
        for scope in scopes
    }
    common_keys = common_eval_keys(
        feature_rows_by_scope, common_start
    )
    common_start_ts = asof.parse_query_date(common_start)
    part_b_windows = [
        window
        for window in all_windows
        if window.start >= common_start_ts
    ]
    if args.max_windows is not None:
        part_b_windows = part_b_windows[: int(args.max_windows)]
        common_dates = asof.parse_date_column(
            common_keys["date"]
        )
        in_b_windows = np.zeros(len(common_keys), dtype=bool)
        for window in part_b_windows:
            in_b_windows |= (
                (common_dates >= window.start)
                & (common_dates < window.end)
            ).to_numpy()
        common_keys = common_keys[
            in_b_windows
        ].reset_index(drop=True)
        if len(common_keys) == 0:
            raise ValueError(
                "--max-windows leaves no common eval keys in the "
                "Part B windows"
            )
    common_series_ids = _common_series_ids(
        scope_data, common_keys
    )
    part_b_start = time.perf_counter()
    part_b_frames: dict[str, dict[str, dict]] = {}
    for scope in scopes:
        scope_arm_results = run_arms(
            scope_data[scope], part_b_windows, with_series
        )
        part_b_frames[scope] = {
            arm: _restrict_arm_to_common(
                res, common_keys, scope, arm
            )
            for arm, res in scope_arm_results.items()
        }
    part_b = part_b_block(
        part_b_frames,
        common_keys,
        common_series_ids,
        common_start,
    )
    timings["part_b_seconds"] = time.perf_counter() - part_b_start
    boot_b_start = time.perf_counter()
    part_b_boot = bootstrap_part_b(
        part_b_frames,
        int(args.bootstrap_draws),
        int(args.seed) + 100,
    )
    timings["bootstrap_part_b_seconds"] = (
        time.perf_counter() - boot_b_start
    )
    parity = parity_block(
        part_a_arm_results,
        part_a,
        part_b_frames,
        common_keys,
        corpus,
    )
    full_fit_start = time.perf_counter()
    full_fit = full_fit_block(corpus_scope)
    timings["full_fit_seconds"] = (
        time.perf_counter() - full_fit_start
    )
    part_a_metrics = {
        arm: part_a["arms"][arm]["map"]
        for arm in part_a_arm_results
    }
    decision = decision_block(
        part_a_boot, part_a_metrics, part_b_boot
    )
    report: dict = {
        "meta": {
            "args": dict(vars(args)),
            "git_head": _git_head(),
            "load_seconds": load_seconds,
            "timings": timings,
            "total_seconds": float(
                time.perf_counter() - start_time
            ),
        },
        "caveats": list(_CAVEATS),
        "decision_rules": dict(_DECISION_RULES),
        "pre_registered_expectation": _PHASE8_EXPECTATION,
        "model_form": _shared.model_form_to_dict(
            _shared.ADOPTED_MODEL_FORM
        ),
        "part_a": part_a,
        "part_b": part_b,
        "bootstrap": {
            "part_a": part_a_boot,
            "part_b": part_b_boot,
        },
        "parity": parity,
        "full_fit": full_fit,
        "final_model_form": decision["final_model_form"],
        "decision": decision,
    }
    report["meta"]["timings"]["total_seconds"] = float(
        time.perf_counter() - start_time
    )
    if dump_dir is not None:
        written = _write_prediction_dumps(
            part_a_arm_results,
            part_b_frames,
            corpus,
            dump_dir,
        )
        logger.info(
            "wrote %d prediction dump files to %s",
            len(written),
            dump_dir,
        )
    safe_report = region_driver._sanitize_json(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(safe_report, indent=2, sort_keys=True) + "\n"
    )
    logger.info(
        "full retrain complete: common_start=%s n_common_maps=%d "
        "n_common_matches=%d flags=%s final_model_form=%s report=%s",
        common_start,
        part_b["n_common_maps"],
        part_b["n_common_matches"],
        decision["flags"],
        _shared.ADOPTED_MODEL_FORM,
        report_path,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
