"""Cold-side strength imputation backtest (task 160, candidate C1).

Runs the production rolling evaluation (``m48_sep_wide``, temperature
kind) on a corpus for two arms: ``base`` (the live model: shipped
cold-start priors, no strength imputation) and ``c1`` (the same model
with the pre-registered cold-side strength imputation of task 160
plan D2 applied through ``features.cold_impute.ColdImputePolicy``),
then applies the pre-registered decision rule R1-R3 (plan D7) and
writes a gitignored JSON report.

The slopes are label-free: each corpus fits its own slopes with
``features.cold_impute.fit_slopes`` (OLS through the origin of each
strength feature on ``elo_differential`` over the rows where both
sides have a prior completed match). The priors come from the shipped
estimator (``drivers.cold_start_priors``) with its default parameters.

Primary outcome: temperature four-way per-map log loss, Δ = c1 − base,
paired match-clustered percentile bootstrap (10000 draws, seed 2026 +
subset offset: C = 0, O = 1, P = 2, S3 = 3). Subsets: C = eval rows
with a non-zero cold prior delta; O = every eval row; P and S3 are the
task-143 promoted-key subsets (world corpus only; empty on other
corpora). ``--pool-with`` concatenates both corpora's C rows and runs
the pooled bootstrap with ``"<version>:"``-prefixed cluster ids (seed
2026 + 10), stored under ``pooled_c``.
"""

from __future__ import annotations

import argparse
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
    compute_cold_start_priors,
    debut_requests,
    initial_ratings_from,
    load_compact,
)
from drivers.evaluate_cold_start_prior import (
    ADOPTED_FORM,
    METRICS,
    PRIMARY_METRIC,
    PROB_KIND,
    PROMOTED_KEYS,
    TRACE_KEY,
)
from drivers.evaluate_cold_start_prior import (
    subset_masks as subset_masks_143,
)
from drivers.evaluate_region_splits import (
    _align_map_predictions,
    _sanitize_json,
    _window_mask,
    build_feature_rows,
    load_tables,
    make_model_form_config,
)
from drivers.tune_temporal_policy import truncate_tables
from evaluation import region_splits
from features import cold_impute, h2h_context
from models import _shared
from utils import asof

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_BOOTSTRAP_DRAWS = 10000
DEFAULT_SEED = 2026
SUBSET_ORDER = ("C", "O", "P", "S3")
SUBSET_OFFSETS = {"C": 0, "O": 1, "P": 2, "S3": 3}
POOLED_SEED_OFFSET = 10
KINDS = tuple(region_splits.PROB_KINDS)
_CI_Z = 2.0 * 1.959964


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the cold-impute backtest command line.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version``, ``output_dir``,
        ``tier2_dir``, ``prior_from``, ``eval_start``, ``tune_end``,
        ``refit_days`` (default 7), ``bootstrap_draws`` (default
        10000), ``seed`` (default 2026), ``report_path`` and
        ``pool_with``.

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run the task-160 cold-side strength imputation "
            "backtest (candidate C1)."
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
    parser.add_argument("--tune-end", default=None)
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
    parser.add_argument("--report-path", default=None)
    parser.add_argument("--pool-with", default=None)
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
            ``<output_dir>/<version>/cold_impute_evaluation_report.json``.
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
            / "cold_impute_evaluation_report.json"
        )
    else:
        path = Path(report_path)
    if path.name.endswith("_model.json"):
        raise ValueError(
            f"report path {str(path)!r} must not end in '_model.json' "
            "(this driver writes no model artifacts)"
        )
    return path


def _delta_for_rows(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    overrides: dict[str, float],
) -> np.ndarray:
    """Return the per-row cold prior offset differential (A - B).

    Args:
        rows_df: The row table (needs ``team1_id``, ``team2_id``,
            ``date``).
        matches_df: The materialised ``matches`` table.
        overrides: The validated ``initial_ratings`` mapping.

    Returns:
        A ``(n_rows,)`` float numpy array: ``off_A - off_B`` where the
        per-side offset is ``0.0`` for a side with a prior completed
        match and ``prior - 1500`` otherwise.

    Raises:
        KeyError: If a table lacks a required column (propagated from
            ``features.h2h_context.batched_prior_match_flags``).
        ValueError: If a date is null/unparseable or a match table has
            duplicate completed ``match_id`` values (propagated).
    """
    has_a, has_b = h2h_context.batched_prior_match_flags(
        rows_df, matches_df
    )
    off_a = cold_impute.side_offsets(
        rows_df[asof.TEAM1_ID_COL].tolist(), has_a, overrides
    )
    off_b = cold_impute.side_offsets(
        rows_df[asof.TEAM2_ID_COL].tolist(), has_b, overrides
    )
    return off_a - off_b


def feature_sanity_check(
    X_base: np.ndarray,
    X_c1: np.ndarray,
    feature_names: Sequence[str],
    delta: np.ndarray,
    slopes: cold_impute.ColdImputePolicy,
) -> dict:
    """Verify the C1 design matrix differs as the plan requires.

    Raises ``ValueError`` if the matrix shapes disagree, if any
    non-imputed column differs, if any row with ``delta == 0`` differs
    in any column, or if ``X_c1`` is not bit-identical to
    ``features.cold_impute.apply_to_matrix`` on ``X_base``.

    Args:
        X_base: The base ``(n, p)`` design matrix (``policy=None``).
        X_c1: The imputed ``(n, p)`` design matrix.
        feature_names: The ordered feature names (length ``p``).
        delta: The ``(n,)`` per-row cold prior offset differential.
        slopes: The fitted :class:`features.cold_impute.ColdImputePolicy`.

    Returns:
        A dict with ``n_rows``, ``n_rows_changed`` (rows with a
        non-zero delta), ``imputed_columns`` (name -> count of changed
        rows), ``forbidden_column_diffs`` (always empty lists of the
        names that differed) and ``bit_exact_apply`` (True).

    Raises:
        ValueError: If any of the checks above fails.
    """
    names = list(feature_names)
    if X_base.shape != X_c1.shape:
        raise ValueError(
            f"base matrix shape {X_base.shape} differs from c1 matrix "
            f"shape {X_c1.shape}"
        )
    if X_base.shape[1] != len(names):
        raise ValueError(
            f"matrix has {X_base.shape[1]} columns but {len(names)} "
            "feature names"
        )
    if delta.shape != (X_base.shape[0],):
        raise ValueError(
            f"delta shape {delta.shape} does not match "
            f"{X_base.shape[0]} rows"
        )
    imputed = set(cold_impute.COLD_IMPUTE_FEATURES)
    zero_rows = delta == 0.0
    if bool(zero_rows.any()):
        base_zero = np.ascontiguousarray(X_base[zero_rows])
        c1_zero = np.ascontiguousarray(X_c1[zero_rows])
        if base_zero.tobytes() != c1_zero.tobytes():
            raise ValueError(
                "c1 matrix differs from base on rows with delta == 0"
            )
    differing: dict[str, int] = {}
    forbidden: list[str] = []
    for index, name in enumerate(names):
        base_col = X_base[:, index]
        c1_col = X_c1[:, index]
        differs = ~(
            (base_col == c1_col)
            | (np.isnan(base_col) & np.isnan(c1_col))
        )
        count = int(differs.sum())
        if count == 0:
            continue
        if name not in imputed:
            forbidden.append(name)
            continue
        differing[name] = count
    if forbidden:
        raise ValueError(
            "c1 matrix differs from base in non-imputed column(s): "
            f"{forbidden}"
        )
    expected = cold_impute.apply_to_matrix(
        X_base, names, delta, slopes
    )
    if expected.tobytes() != np.ascontiguousarray(X_c1).tobytes():
        raise ValueError(
            "c1 matrix is not bit-identical to apply_to_matrix on the "
            "base matrix"
        )
    return {
        "n_rows": int(X_base.shape[0]),
        "n_rows_changed": int((delta != 0.0).sum()),
        "imputed_columns": differing,
        "forbidden_column_diffs": forbidden,
        "bit_exact_apply": True,
    }


def build_subset_masks(
    eval_rows: pd.DataFrame,
    version: str,
    delta_eval: np.ndarray,
    promoted_keys: Sequence[str] = PROMOTED_KEYS,
    trace_key: str = TRACE_KEY,
) -> dict[str, np.ndarray]:
    """Return the boolean row masks for the report's four subsets.

    ``C`` selects eval rows with a non-zero delta, ``O`` selects every
    eval row. ``P`` and ``S3`` are the task-143 promoted-key subsets
    (defined by ``drivers.evaluate_cold_start_prior.subset_masks``)
    for the ``world`` corpus only; on any other corpus they are
    all-false masks.

    Args:
        eval_rows: The played eval row table (needs ``team1_id``,
            ``team2_id``, ``match_id`` and ``date`` for the P/S3
            definition).
        version: The corpus name (``"world"`` or ``"world_multi"``).
        delta_eval: The ``(n_eval,)`` per-row cold prior delta.
        promoted_keys: The 143 promoted debut keys (default
            :data:`drivers.evaluate_cold_start_prior.PROMOTED_KEYS`).
        trace_key: The 143 rebuilt-identity key (default
            :data:`drivers.evaluate_cold_start_prior.TRACE_KEY`).

    Returns:
        A dict mapping each name in :data:`SUBSET_ORDER` to a boolean
        numpy array aligned to ``eval_rows``.

    Raises:
        ValueError: If ``delta_eval`` has the wrong length, or a needed
            column is missing / a date is unparseable (propagated from
            ``subset_masks`` for the world corpus).
    """
    n_rows = len(eval_rows)
    deltas = np.asarray(delta_eval, dtype=float)
    if deltas.shape != (n_rows,):
        raise ValueError(
            f"delta_eval shape {deltas.shape} does not match "
            f"{n_rows} eval rows"
        )
    masks: dict[str, np.ndarray] = {
        "C": deltas != 0.0,
        "O": np.ones(n_rows, dtype=bool),
    }
    if version == "world":
        world_masks = subset_masks_143(
            eval_rows, promoted_keys, trace_key
        )
        masks["P"] = world_masks["P"]
        masks["S3"] = world_masks["S3"]
    else:
        masks["P"] = np.zeros(n_rows, dtype=bool)
        masks["S3"] = np.zeros(n_rows, dtype=bool)
    return masks


def _bootstrap_entry(
    losses_c1: np.ndarray,
    losses_base: np.ndarray,
    match_ids: np.ndarray,
    draws: int,
    seed: int,
) -> dict:
    """Run one paired cluster bootstrap and attach its CI-based SE.

    Args:
        losses_c1: Per-row C1 losses for the subset.
        losses_base: Per-row base losses for the same rows.
        match_ids: The match id per row (cluster ids).
        draws: Number of bootstrap draws.
        seed: The RNG seed for this subset's draw matrix.

    Returns:
        A dict with ``point``, ``mean``, ``ci95_low``, ``ci95_high``,
        ``se`` (``(ci95_high - ci95_low) / (2 * 1.959964)``),
        ``p_delta_lt_0``, ``n_rows``, ``n_clusters`` and ``n_draws``.

    Raises:
        ValueError: If the arrays are empty, misaligned or ``draws`` is
            not positive (propagated from ``evaluation.region_splits``).
    """
    inverse, counts, idx = region_splits.make_cluster_draws(
        match_ids, int(draws), int(seed)
    )
    result = region_splits.paired_bootstrap_delta(
        losses_c1, losses_base, inverse, counts, idx
    )
    result["se"] = float(
        (result["ci95_high"] - result["ci95_low"]) / _CI_Z
    )
    result["n_rows"] = len(losses_c1)
    result["n_clusters"] = len(counts)
    result["n_draws"] = int(draws)
    return result


def _bootstrap_block(
    losses_c1: dict[str, dict[str, np.ndarray]],
    losses_base: dict[str, dict[str, np.ndarray]],
    masks: dict[str, np.ndarray],
    match_ids: np.ndarray,
    draws: int,
    seed: int,
) -> dict:
    """Build the paired bootstrap block for every subset and metric.

    Args:
        losses_c1: ``{kind: {metric: per-row array}}`` for the C1 arm.
        losses_base: ``{kind: {metric: per-row array}}`` for the base
            arm, aligned to the same eval rows.
        masks: Subset name -> boolean row mask.
        match_ids: The match id per eval row.
        draws: Number of bootstrap draws.
        seed: The base RNG seed (subset offsets added from
            :data:`SUBSET_OFFSETS`).

    Returns:
        A dict ``{subset: {kind: {metric: entry}}}`` where each entry
        is :func:`_bootstrap_entry`'s dict (all-null fields when the
        subset is empty).

    Raises:
        ValueError: If ``draws`` is not positive or loss arrays are
            misaligned (propagated from
            ``evaluation.region_splits``).
    """
    block: dict = {}
    for subset in SUBSET_ORDER:
        mask = masks[subset]
        n_rows = int(mask.sum())
        per_kind: dict = {}
        for kind in KINDS:
            per_metric: dict = {}
            for metric in METRICS:
                if n_rows == 0:
                    per_metric[metric] = {
                        "point": None,
                        "mean": None,
                        "ci95_low": None,
                        "ci95_high": None,
                        "se": None,
                        "p_delta_lt_0": None,
                        "n_rows": 0,
                        "n_clusters": 0,
                        "n_draws": int(draws),
                    }
                    continue
                per_metric[metric] = _bootstrap_entry(
                    losses_c1[kind][metric][mask],
                    losses_base[kind][metric][mask],
                    match_ids[mask],
                    int(draws),
                    int(seed) + SUBSET_OFFSETS[subset],
                )
            per_kind[kind] = per_metric
        block[subset] = per_kind
    return block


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
        count = int(mask.sum())
        per_kind: dict = {}
        for kind in KINDS:
            per_kind[kind] = {
                metric: (
                    None
                    if count == 0
                    else float(np.mean(losses[kind][metric][mask]))
                )
                for metric in METRICS
            }
        out[subset] = per_kind
    return out


def _slopes_report(
    slopes: cold_impute.ColdImputePolicy,
    X_base: np.ndarray,
    feature_names: Sequence[str],
    both_history_mask: np.ndarray,
) -> dict:
    """Serialise the fitted slopes with r, mask size and Elo SD.

    Args:
        slopes: The fitted :class:`features.cold_impute.ColdImputePolicy`.
        X_base: The base ``(n, p)`` design matrix.
        feature_names: The ordered feature names (length ``p``).
        both_history_mask: The boolean ``(n,)`` both-history row mask.

    Returns:
        A dict with ``values`` (``[[name, slope], ...]``),
        ``per_feature_r`` (name -> Pearson r with ``elo_differential``
        on the mask), ``n_mask`` and ``elo_sd`` (population SD of
        ``elo_differential`` on the mask).

    Raises:
        ValueError: If a feature name or the Elo column is missing from
            ``feature_names``.
    """
    names = list(feature_names)
    mask = np.asarray(both_history_mask, dtype=bool)
    e = X_base[mask, names.index("elo_differential")]
    e_std = float(np.std(e))
    per_r: dict[str, float] = {}
    for name in cold_impute.COLD_IMPUTE_FEATURES:
        column = X_base[mask, names.index(name)]
        c_std = float(np.std(column))
        if e_std == 0.0 or c_std == 0.0:
            per_r[name] = float("nan")
        else:
            per_r[name] = float(np.corrcoef(e, column)[0, 1])
    return {
        "values": [
            [name, float(slope)] for name, slope in slopes.slopes
        ],
        "per_feature_r": per_r,
        "n_mask": int(mask.sum()),
        "elo_sd": e_std,
    }


def _prior_kind(key: str) -> str:
    """Classify one prior key as a pre-debut identity or debut team.

    Args:
        key: The feature key string.

    Returns:
        ``"predebut"`` when the key carries an ``@`` pre-debut identity
        suffix, else ``"debut"``.

    Raises:
        Nothing.
    """
    return "predebut" if "@" in str(key) else "debut"


def _priors_report(
    requests: Sequence, priors: dict
) -> dict:
    """Serialise the per-key priors for the report.

    Args:
        requests: The :class:`drivers.cold_start_priors.PriorRequest`
            list in request order.
        priors: Mapping key ->
            :class:`features.cold_start_prior.ColdStartPrior`.

    Returns:
        A dict mapping each key to ``name``, ``region``, ``prior``,
        ``n_valued`` and ``kind`` (``"predebut"`` or ``"debut"``).

    Raises:
        KeyError: If a request key is absent from ``priors``.
    """
    out: dict = {}
    for request in requests:
        prior = priors[request.key]
        out[str(request.key)] = {
            "name": request.team_name,
            "region": prior.region,
            "prior": float(prior.prior),
            "n_valued": int(prior.n_valued),
            "kind": _prior_kind(request.key),
        }
    return out


def _c_match_table(c_rows: Sequence[dict]) -> list[dict]:
    """Aggregate per-row C losses into a per-match table sorted by Δ.

    Args:
        c_rows: The C subset rows (dicts with ``match_id``, ``base``,
            ``c1``).

    Returns:
        A list of dicts (one per match, ascending by ``delta``) with
        ``match_id``, ``n_rows``, ``base``, ``c1`` and ``delta``.

    Raises:
        KeyError: If a row dict lacks ``match_id``, ``base`` or ``c1``.
    """
    grouped: dict[str, dict] = {}
    for row in c_rows:
        entry = grouped.setdefault(
            str(row["match_id"]),
            {"base": [], "c1": []},
        )
        entry["base"].append(float(row["base"]))
        entry["c1"].append(float(row["c1"]))
    table: list[dict] = []
    for match_id, entry in grouped.items():
        base_mean = float(np.mean(entry["base"]))
        c1_mean = float(np.mean(entry["c1"]))
        table.append(
            {
                "match_id": match_id,
                "n_rows": len(entry["base"]),
                "base": base_mean,
                "c1": c1_mean,
                "delta": c1_mean - base_mean,
            }
        )
    table.sort(key=lambda item: (item["delta"], item["match_id"]))
    return table


def pooled_bootstrap(
    self_rows: Sequence[dict],
    self_version: str,
    other_rows: Sequence[dict],
    other_version: str,
    draws: int,
    seed: int,
) -> dict:
    """Run the pooled C bootstrap on two corpora's C-row losses.

    Concatenates the two C rows' per-row losses with cluster ids
    ``"<version>:<match_id>"``, then runs the paired match-clustered
    percentile bootstrap (temperature four-way map log loss, Δ = c1 −
    base).

    Args:
        self_rows: This report's ``c_rows`` (dicts with ``match_id``,
            ``base``, ``c1``).
        self_version: The corpus name for the self rows.
        other_rows: The other report's ``c_rows``.
        other_version: The corpus name for the other rows.
        draws: Number of bootstrap draws.
        seed: The RNG seed.

    Returns:
        A dict with ``metric``, ``kind``, ``n_rows``, ``n_matches``,
        ``n_clusters``, ``n_draws``, ``seed``, ``self_version``,
        ``other_version`` and the bootstrap fields ``point``,
        ``mean``, ``ci95_low``, ``ci95_high``, ``se``,
        ``p_delta_lt_0``.

    Raises:
        ValueError: If the combined rows are empty, a row dict lacks a
            field, or ``draws`` is not positive (propagated).
    """
    cluster_ids: list[str] = []
    base_losses: list[float] = []
    c1_losses: list[float] = []
    for version, rows in (
        (self_version, self_rows),
        (other_version, other_rows),
    ):
        for row in rows:
            cluster_ids.append(
                f"{version}:{row['match_id']}"
            )
            base_losses.append(float(row["base"]))
            c1_losses.append(float(row["c1"]))
    if not cluster_ids:
        raise ValueError(
            "pooled bootstrap needs at least one C row across corpora"
        )
    base_arr = np.asarray(base_losses, dtype=float)
    c1_arr = np.asarray(c1_losses, dtype=float)
    ids_arr = np.asarray(cluster_ids)
    inverse, counts, idx = region_splits.make_cluster_draws(
        ids_arr, int(draws), int(seed)
    )
    result = region_splits.paired_bootstrap_delta(
        c1_arr, base_arr, inverse, counts, idx
    )
    result["se"] = float(
        (result["ci95_high"] - result["ci95_low"]) / _CI_Z
    )
    result.update(
        {
            "metric": PRIMARY_METRIC,
            "kind": PROB_KIND,
            "n_rows": len(ids_arr),
            "n_matches": len(np.unique(ids_arr)),
            "n_clusters": len(counts),
            "n_draws": int(draws),
            "seed": int(seed),
            "self_version": str(self_version),
            "other_version": str(other_version),
        }
    )
    return result


def _entry_se(entry: dict) -> float:
    """Return a bootstrap entry's SE (explicit or derived from its CI).

    Args:
        entry: A bootstrap result dict with ``point``, ``ci95_low``,
            ``ci95_high`` and optionally ``se``.

    Returns:
        The float standard error: ``entry["se"]`` when present and
        finite, else ``(ci95_high - ci95_low) / (2 * 1.959964)``.

    Raises:
        ValueError: If the needed numeric fields are missing or
            non-finite.
    """
    for field in ("point", "ci95_low", "ci95_high"):
        value = entry.get(field)
        if (
            value is None
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(
                f"bootstrap entry field {field!r} is not a finite "
                f"number: {value!r}"
            )
    se = entry.get("se")
    if (
        se is not None
        and not isinstance(se, bool)
        and isinstance(se, (int, float))
        and math.isfinite(float(se))
    ):
        return float(se)
    return float(
        (float(entry["ci95_high"]) - float(entry["ci95_low"])) / _CI_Z
    )


def decide(
    *,
    pooled_c: dict,
    ew_c: dict,
    em_c: dict,
    ew_o: dict,
    em_o: dict,
) -> dict:
    """Apply the pre-registered adoption rule R1-R3 (plan D7).

    All primary fields are the temperature four-way map log-loss
    bootstrap dicts (Δ = c1 − base):

    - R1: ``pooled_c["point"] < 0`` (strict; a zero/tie fails);
    - R2: ``ci95_low <= 0`` on each of ``ew_c``, ``em_c``, ``ew_o``
      and ``em_o``;
    - R3: on ``ew_o`` and ``em_o``, ``point <= se`` (one-SE).

    The verdict is ``"adopt"`` iff all three hold, else ``"base"``
    (the tie-break favours BASE). The strict one-SE reading (pooled C
    point < −SE) is reported non-gating.

    Args:
        pooled_c: The pooled C bootstrap dict.
        ew_c: The E-W corpus C bootstrap dict.
        em_c: The E-M corpus C bootstrap dict.
        ew_o: The E-W corpus O bootstrap dict.
        em_o: The E-M corpus O bootstrap dict.

    Returns:
        A dict with ``verdict`` (``"adopt"`` or ``"base"``), ``r1``,
        ``r2``, ``r3`` booleans, ``r2_checks`` and ``r3_checks``
        (per-corpus booleans) and ``strict_one_se`` (bool).

    Raises:
        ValueError: If any dict lacks a finite ``point``, ``ci95_low``
            or ``ci95_high`` (propagated from :func:`_entry_se`).
    """
    pooled_point = float(pooled_c["point"])
    r1 = pooled_point < 0.0
    r2_checks = {
        "ew_c": float(ew_c["ci95_low"]) <= 0.0,
        "em_c": float(em_c["ci95_low"]) <= 0.0,
        "ew_o": float(ew_o["ci95_low"]) <= 0.0,
        "em_o": float(em_o["ci95_low"]) <= 0.0,
    }
    r2 = all(r2_checks.values())
    ew_se = _entry_se(ew_o)
    em_se = _entry_se(em_o)
    r3_checks = {
        "ew_o": float(ew_o["point"]) <= ew_se,
        "em_o": float(em_o["point"]) <= em_se,
    }
    r3 = all(r3_checks.values())
    pooled_se = _entry_se(pooled_c)
    verdict = "adopt" if (r1 and r2 and r3) else "base"
    return {
        "verdict": verdict,
        "r1": bool(r1),
        "r2": bool(r2),
        "r3": bool(r3),
        "r2_checks": r2_checks,
        "r3_checks": r3_checks,
        "strict_one_se": bool(pooled_point < -pooled_se),
    }


def decide_from_reports(
    ew_report: dict, em_report: dict
) -> dict:
    """Apply :func:`decide` to the E-W and E-M report dicts.

    Args:
        ew_report: The parsed E-W (world corpus) report dict (needs
            ``bootstrap`` with ``C`` and ``O``).
        em_report: The parsed E-M (world_multi corpus) report dict
            (needs ``bootstrap`` with ``C`` and ``O`` and ``pooled_c``).

    Returns:
        The :func:`decide` result dict plus the five input entries
        echoed under ``inputs``.

    Raises:
        KeyError: If a required report key is missing.
        ValueError: If the pooled entry or a bootstrap entry is not
            decidable (propagated from :func:`decide`).
    """
    ew_c = ew_report["bootstrap"]["C"][PROB_KIND][PRIMARY_METRIC]
    ew_o = ew_report["bootstrap"]["O"][PROB_KIND][PRIMARY_METRIC]
    em_c = em_report["bootstrap"]["C"][PROB_KIND][PRIMARY_METRIC]
    em_o = em_report["bootstrap"]["O"][PROB_KIND][PRIMARY_METRIC]
    pooled_c = em_report["pooled_c"]
    decision = decide(
        pooled_c=pooled_c,
        ew_c=ew_c,
        em_c=em_c,
        ew_o=ew_o,
        em_o=em_o,
    )
    decision["inputs"] = {
        "pooled_c": pooled_c,
        "ew_c": ew_c,
        "em_c": em_c,
        "ew_o": ew_o,
        "em_o": em_o,
    }
    return decision


def main(argv: Sequence[str] | None = None) -> int:
    """Run the cold-impute backtest and write the JSON report.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        ``0`` on success (whatever the decision verdict).

    Raises:
        ValueError: If ``--bootstrap-draws`` is not positive, the
            report path ends in ``_model.json``, or the feature sanity
            check fails.
        FileNotFoundError: If the corpus tables, the tier-2 compact
            artifact or the ``--pool-with`` report are missing.
        KeyError: On a malformed table, artifact or pooled report.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    start_time = time.perf_counter()
    args = parse_args(argv)
    draws = int(args.bootstrap_draws)
    if draws < 1:
        raise ValueError(
            f"--bootstrap-draws must be positive, got {draws}"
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
    if args.tune_end is not None:
        tables, _counts = truncate_tables(tables, args.tune_end)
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
    requests = debut_requests(matches_df, pms_df, args.prior_from)
    priors = compute_cold_start_priors(
        requests,
        matches_df,
        maps_df,
        pms_df,
        compact,
        prior_from=args.prior_from,
    )
    prior_ratings = initial_ratings_from(priors)
    form = _shared.MODEL_FORM_SPECS[ADOPTED_FORM]
    region_spec = _shared.M48_FEATURE_SPECS[form.feature_set]
    feature_names = list(_shared.region_feature_names(region_spec))
    base_config = make_model_form_config(
        ADOPTED_FORM,
        form,
        matches_df,
        maps_df,
        pms_df,
        initial_ratings=prior_ratings,
        cold_impute_policy=None,
    )
    X_base = base_config.feature_fn(played_rows)
    has_a, has_b = h2h_context.batched_prior_match_flags(
        played_rows, matches_df
    )
    slopes = cold_impute.fit_slopes(
        X_base, feature_names, has_a & has_b
    )
    delta_played = _delta_for_rows(
        played_rows, matches_df, prior_ratings
    )
    c1_config = make_model_form_config(
        ADOPTED_FORM,
        form,
        matches_df,
        maps_df,
        pms_df,
        initial_ratings=prior_ratings,
        cold_impute_policy=slopes,
    )
    X_c1 = c1_config.feature_fn(played_rows)
    sanity = feature_sanity_check(
        X_base, X_c1, feature_names, delta_played, slopes
    )
    delta_eval = delta_played[np.asarray(in_window, dtype=bool)]
    masks = build_subset_masks(eval_rows, args.version, delta_eval)
    arm_losses: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    merged_by_arm: dict[str, pd.DataFrame] = {}
    for arm_name, config, X_arm in (
        ("base", base_config, X_base),
        ("c1", c1_config, X_c1),
    ):
        run = region_splits.run_rolling_evaluation(
            played_rows, match_dates, windows, config, X=X_arm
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
        arm_losses["c1"],
        arm_losses["base"],
        masks,
        eval_rows["match_id"].to_numpy(),
        draws,
        int(args.seed),
    )
    c_mask = masks["C"]
    base_temp = arm_losses["base"]["temperature"][PRIMARY_METRIC]
    c1_temp = arm_losses["c1"]["temperature"][PRIMARY_METRIC]
    match_ids_eval = eval_rows["match_id"].astype(str).to_numpy()
    c_rows = [
        {
            "match_id": str(match_ids_eval[index]),
            "base": float(base_temp[index]),
            "c1": float(c1_temp[index]),
        }
        for index in np.flatnonzero(c_mask).tolist()
    ]
    c_match_table = _c_match_table(c_rows)
    subset_counts = {
        subset: {
            "n_rows": int(masks[subset].sum()),
            "n_matches": int(
                eval_rows.loc[
                    masks[subset], "match_id"
                ].nunique()
            ),
        }
        for subset in SUBSET_ORDER
    }
    report: dict = {
        "schema_version": SCHEMA_VERSION,
        "version": args.version,
        "candidate": "c1_cold_impute",
        "params": {
            "prior_from": args.prior_from,
            "eval_start": args.eval_start,
            "tune_end": args.tune_end,
            "refit_days": int(args.refit_days),
            "bootstrap_draws": draws,
            "seed": int(args.seed),
            "prob_kind": PROB_KIND,
            "primary_metric": PRIMARY_METRIC,
        },
        "n_windows": len(windows),
        "slopes": _slopes_report(
            slopes, X_base, feature_names, has_a & has_b
        ),
        "priors": _priors_report(requests, priors),
        "subsets": subset_counts,
        "arms": arms_report,
        "bootstrap": bootstrap,
        "c_rows": c_rows,
        "c_matches": c_match_table,
        "n_c_matches_improved": int(
            sum(1 for row in c_match_table if row["delta"] < 0.0)
        ),
        "feature_sanity_check": sanity,
        "runtime_seconds": float(time.perf_counter() - start_time),
    }
    if args.pool_with is not None:
        other_path = Path(args.pool_with)
        other_report = json.loads(other_path.read_text())
        other_version = str(other_report["version"])
        other_rows = other_report["c_rows"]
        report["pooled_c"] = pooled_bootstrap(
            c_rows,
            args.version,
            other_rows,
            other_version,
            draws,
            int(args.seed) + POOLED_SEED_OFFSET,
        )
    safe_report = _sanitize_json(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(safe_report, indent=2, sort_keys=True) + "\n"
    )
    primary = bootstrap["C"][PROB_KIND][PRIMARY_METRIC]
    logger.info(
        "cold-impute version=%s slopes=%s n_mask=%d C=%s O=%s",
        args.version,
        [(name, round(slope, 6)) for name, slope in slopes.slopes],
        sanity["n_rows_changed"],
        primary,
        bootstrap["O"][PROB_KIND][PRIMARY_METRIC],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
