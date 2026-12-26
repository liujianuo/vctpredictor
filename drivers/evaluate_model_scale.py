"""M56 (task 162) model-scale / flatness study driver.

Research-only driver: builds the pre-registered training-corpus arms
(W, W0, MR, MA) for the four targets, runs every arm at every L2
lambda, scores the exact live world path on the 2026 split, and
assembles the R2 study report with calibration diagnostics, paired
bootstrap comparisons and the D10 adoption recommendation.

Nothing live changes: all artifacts are gitignored research outputs
under the report's ``.d/`` directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from drivers import (
    check_model_promotion,
    cold_start_priors,
    train_model_form,
)
from drivers import (
    evaluate as evaluate_driver,
)
from drivers import (
    tune_temporal_policy as tune,
)
from drivers.evaluate_region_splits import (
    _sanitize_json,
    build_feature_rows,
    load_tables,
    make_model_form_config,
)
from evaluation import harness, region_splits
from models import _shared
from utils import asof, splits

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
BOOTSTRAP_DRAWS = 10000
SEED = 2026
Z_975 = tune.Z_975
ECE_BINS = 10
SHARPNESS_THRESHOLD = 0.15
T_GRID_LOW = 0.05
T_GRID_HIGH = 20.0
SLOPE_NONE_UNRELIABLE_FRAC = 0.01

FORM_NAME = "m48_sep_wide"

# The lambda grid including BASE (1.0) in study order.
LAMBDA_VALUES = (
    1.0,
    0.03,
    0.1,
    0.3,
    3.0,
    10.0,
)

LAMBDA_LABELS = {
    1.0: "l2_1p0",
    0.03: "l2_0p03",
    0.1: "l2_0p1",
    0.3: "l2_0p3",
    3.0: "l2_3",
    10.0: "l2_10",
}

# Named model-form presets used by the live-path W/W0 arm.
LAMBDA_FORM_NAMES = {
    1.0: "m48_sep_wide",
    0.03: "m56_l2_0p03",
    0.1: "m56_l2_0p1",
    0.3: "m48c_lam03",
    3.0: "m56_l2_3",
    10.0: "m56_l2_10",
}

TARGET_ORDER = (
    "t25_late",
    "t25_kickoff",
    "t26_live",
    "t26_kickoff",
)

TARGET_STATUS = {
    "t25_late": "selectable_primary",
    "t25_kickoff": "selectable_secondary",
    "t26_live": "descriptive",
    "t26_kickoff": "descriptive",
}

TARGET_SEED_OFFSETS = {
    "t25_late": 0,
    "t25_kickoff": 1,
    "pooled_2025": 2,
    "t26_live": 3,
    "t26_kickoff": 4,
    "f6_walk_forward": 5,
    "f6_frozen": 6,
    "live_like_pooled": 7,
    "mawf_t26_live": 8,
}

DIAGNOSIS_SOURCES = (
    "cv_base",
    "t26_live_W_l2_1p0",
    "t25_late_W_l2_1p0",
    "live_like_pooled",
)

STUDY_CAVEATS = {
    "w_corpus_flat_priors_vs_live": (
        "W25/W24 season corpora use flat priors where the live path "
        "uses in-corpus priors. Late in the season this matters little "
        "(task 161 D2 gap on the 2026 late split 0.000125 LL), which is "
        "why t25_late is the primary selectable target."
    ),
    "kickoff_prior_bias": (
        "At season openers prior information matters a lot, so "
        "t25_kickoff is biased toward MA. It is secondary, not a gate."
    ),
    "t26_descriptive_spent": (
        "2026 is spent; t26_live, t26_kickoff and MA-WF are descriptive "
        "and used only for non-contradiction checks."
    ),
    "l2_lambda_world_multi_only": (
        "The lambda family selects a world_multi-trained model; "
        "applying it live needs the A4 transfer check on world."
    ),
    "l2_lambda_temperature_interaction": (
        "The OOF temperature is refit per window per lambda, so lambda "
        "mainly changes relative feature weights and the OOF fit."
    ),
    "l2_lambda_serving": (
        "Adopting a lambda means an ADOPTED_MODEL_FORM change plus a "
        "retrain; the live model is unchanged by this task."
    ),
    "l2_lambda_t_grid_bounds": (
        "OOF temperature grid bounds are 0.05 and 20.0; windows at a "
        "bound are flagged in the report."
    ),
    "corpus_serving_not_wired": (
        "There is no world_multi serving/CI data path; a corpus change "
        "would need one and a 12-fixture replica table first."
    ),
    "adoption_is_a_user_decision": (
        "Every non-BASE recommendation is a user decision; this task "
        "changes no live artifact."
    ),
    "winners_curse": (
        "Six lambda configs and four arms over multiple targets; any "
        "selected value is a tuned hyperparameter, not an adoption."
    ),
    "map_level_only": (
        "Diagnostics and losses are map-level only; series-level "
        "diagnostics are out of scope."
    ),
}

PROTECTED_REPORT_SUBDIRS = (
    "world",
    "v1",
    "shadow_era_d00",
)


def p_a_from_binary_loss(
    binary_ll: Sequence[float], outcome_ordinal: Sequence[int]
) -> np.ndarray:
    """Reconstruct P(side A wins) from per-row binary log loss.

    Args:
        binary_ll: Per-row binary log loss (``-log p_A`` for an A win,
            else ``-log(1 - p_A)``).
        outcome_ordinal: Per-row true four-way outcome ordinal; ``< 2``
            means side A won.

    Returns:
        A float array of reconstructed ``p_A`` values.

    Raises:
        ValueError: If the two inputs differ in length or a loss is not
            finite/non-negative.
    """
    losses = np.asarray(binary_ll, dtype=float)
    y = np.asarray(outcome_ordinal, dtype=int)
    if losses.shape != y.shape:
        raise ValueError(
            f"binary_ll has {losses.shape} entries but outcome has "
            f"{y.shape}"
        )
    if losses.size and (
        not np.all(np.isfinite(losses)) or np.any(losses < 0.0)
    ):
        raise ValueError(
            "binary_ll must be finite and non-negative"
        )
    win_prob = np.exp(-losses)
    a_won = y < 2
    return np.where(a_won, win_prob, 1.0 - win_prob)


def sharpness_summary(p_a: Sequence[float]) -> dict:
    """Summarise the sharpness distribution of ``p_A``.

    Args:
        p_a: Per-row predicted P(side A wins).

    Returns:
        A dict with ``n_rows``, ``mean_abs_dev`` (mean ``|p_A - 0.5|``),
        ``p10``/``p50``/``p90`` percentiles of ``|p_A - 0.5|``,
        ``frac_gt_0_15`` (fraction with ``|p_A - 0.5| > 0.15``) and
        ``min_p_a`` / ``max_p_a``. For an empty input all statistics
        are ``None`` (``n_rows`` 0).

    Raises:
        ValueError: If ``p_a`` is not one-dimensional.
    """
    p = np.asarray(p_a, dtype=float)
    if p.ndim != 1:
        raise ValueError(
            f"p_a must be one-dimensional, got shape {p.shape}"
        )
    n_rows = int(p.shape[0])
    if n_rows == 0:
        return {
            "n_rows": 0,
            "mean_abs_dev": None,
            "p10": None,
            "p50": None,
            "p90": None,
            "frac_gt_0_15": None,
            "min_p_a": None,
            "max_p_a": None,
        }
    dev = np.abs(p - 0.5)
    return {
        "n_rows": n_rows,
        "mean_abs_dev": float(np.mean(dev)),
        "p10": float(np.percentile(dev, 10)),
        "p50": float(np.percentile(dev, 50)),
        "p90": float(np.percentile(dev, 90)),
        "frac_gt_0_15": float(
            np.mean(dev > SHARPNESS_THRESHOLD)
        ),
        "min_p_a": float(np.min(p)),
        "max_p_a": float(np.max(p)),
    }


def _summarize_bootstrap(
    point: float | None, samples: Sequence[float | None]
) -> dict:
    """Summarise a bootstrap sample distribution and point estimate.

    Args:
        point: Full-sample point estimate, or ``None``.
        samples: Per-draw statistics (``None`` entries dropped).

    Returns:
        A dict with ``point``, ``mean``, ``ci95_low``, ``ci95_high``
        and ``se`` (the CI width / ``2 * 1.959964``); all ``None`` when
        there are no valid draws.

    Raises:
        Nothing.
    """
    valid = np.asarray(
        [float(value) for value in samples if value is not None],
        dtype=float,
    )
    if valid.size == 0:
        return {
            "point": None if point is None else float(point),
            "mean": None,
            "ci95_low": None,
            "ci95_high": None,
            "se": None,
        }
    low, high = np.percentile(valid, [2.5, 97.5])
    return {
        "point": None if point is None else float(point),
        "mean": float(np.mean(valid)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "se": float(high - low) / (2.0 * Z_975),
    }


def bootstrap_binary_diagnostics(
    p_a: Sequence[float],
    a_won: Sequence[bool],
    match_ids: Sequence[object],
    *,
    draws: int,
    seed: int,
    reference_p_a: Sequence[float] | None = None,
) -> dict:
    """Cluster-bootstrap calibration and sharpness diagnostics.

    Resamples match clusters (``make_cluster_draws`` with ``seed``) and
    recomputes, for every draw, the doubled-data calibration slope
    (``calibration_slope``), favourite-oriented ECE with 10 bins
    (``favourite_reliability``) and mean ``|p_A - 0.5|``. Draws with a
    ``None`` slope are dropped and counted.

    Args:
        p_a: Per-row predicted P(side A wins).
        a_won: Per-row indicator whether side A won.
        match_ids: Per-row match ids used as bootstrap clusters.
        draws: Number of bootstrap draws (>= 1).
        seed: RNG seed passed to ``make_cluster_draws``.
        reference_p_a: Optional reference P(A) aligned to the same rows
            for paired delta-slope and delta-sharpness diagnostics.

    Returns:
        A dict with ``n_rows``, ``n_matches``, ``n_bins``, the
        ``slope``/``ece``/``sharpness`` bootstrap summaries,
        ``n_slope_none``, ``slope_ci_unreliable``, and (when
        ``reference_p_a`` is given) ``delta_slope`` /
        ``delta_sharpness`` summaries plus ``n_delta_slope_none``.
        Without a reference those two keys are ``None``.

    Raises:
        ValueError: If inputs are misaligned/empty or ``draws < 1``
            (propagated from ``make_cluster_draws``).
    """
    p = np.asarray(p_a, dtype=float)
    a = np.asarray(a_won, dtype=bool)
    ids = np.asarray(match_ids)
    if p.shape != a.shape or p.shape != ids.shape:
        raise ValueError(
            "p_a, a_won and match_ids must have the same shape"
        )
    if p.ndim != 1:
        raise ValueError(
            f"diagnostics inputs must be 1-D, got {p.shape}"
        )
    ref = (
        None
        if reference_p_a is None
        else np.asarray(reference_p_a, dtype=float)
    )
    if ref is not None and ref.shape != p.shape:
        raise ValueError(
            "reference_p_a must align with p_a"
        )
    inverse, counts, idx = region_splits.make_cluster_draws(
        ids, int(draws), int(seed)
    )
    n_clusters = int(counts.shape[0])
    n_rows = int(p.shape[0])
    dev = np.abs(p - 0.5)
    ref_dev = None if ref is None else np.abs(ref - 0.5)

    point_slope = region_splits.calibration_slope(p, a)
    point_ece = region_splits.favourite_reliability(
        p, a, n_bins=ECE_BINS
    )["ece"]
    point_sharp = float(np.mean(dev)) if n_rows else None
    ref_point_slope = (
        None
        if ref is None
        else region_splits.calibration_slope(ref, a)
    )
    ref_point_sharp = (
        None
        if ref is None
        else float(np.mean(ref_dev))
    )

    slopes: list[float | None] = []
    eces: list[float | None] = []
    sharps: list[float | None] = []
    delta_slopes: list[float | None] = []
    delta_sharps: list[float | None] = []
    n_slope_none = 0
    n_delta_slope_none = 0
    all_rows = np.arange(n_rows)
    for draw_idx in range(int(draws)):
        multiplicities = np.bincount(
            idx[draw_idx], minlength=n_clusters
        )
        row_weights = multiplicities[inverse]
        rows = np.repeat(all_rows, row_weights)
        p_sub = p[rows]
        a_sub = a[rows]
        slope = region_splits.calibration_slope(p_sub, a_sub)
        if slope is None:
            n_slope_none += 1
        slopes.append(slope)
        ece = region_splits.favourite_reliability(
            p_sub, a_sub, n_bins=ECE_BINS
        )["ece"]
        eces.append(ece)
        sharp = float(np.average(dev, weights=row_weights))
        sharps.append(sharp)
        if ref is not None:
            ref_slope = region_splits.calibration_slope(
                ref[rows], a_sub
            )
            if slope is None or ref_slope is None:
                n_delta_slope_none += 1
                delta_slopes.append(None)
            else:
                delta_slopes.append(slope - ref_slope)
            ref_sharp = float(
                np.average(ref_dev, weights=row_weights)
            )
            delta_sharps.append(sharp - ref_sharp)
    result = {
        "n_rows": n_rows,
        "n_matches": int(np.unique(ids).shape[0]),
        "n_bins": ECE_BINS,
        "slope": _summarize_bootstrap(point_slope, slopes),
        "ece": _summarize_bootstrap(point_ece, eces),
        "sharpness": _summarize_bootstrap(
            point_sharp, sharps
        ),
        "n_slope_none": int(n_slope_none),
        "slope_ci_unreliable": bool(
            n_slope_none
            > SLOPE_NONE_UNRELIABLE_FRAC * float(draws)
        ),
        "delta_slope": None,
        "delta_sharpness": None,
        "n_delta_slope_none": None,
    }
    if ref is not None:
        result["delta_slope"] = _summarize_bootstrap(
            (
                None
                if point_slope is None
                or ref_point_slope is None
                else point_slope - ref_point_slope
            ),
            delta_slopes,
        )
        result["delta_sharpness"] = _summarize_bootstrap(
            (
                None
                if point_sharp is None
                or ref_point_sharp is None
                else point_sharp - ref_point_sharp
            ),
            delta_sharps,
        )
        result["n_delta_slope_none"] = int(
            n_delta_slope_none
        )
    return result


def diagnose(slope_ci: Mapping[str, object]) -> str:
    """Apply the pre-registered D9 diagnosis rule to a slope CI.

    Args:
        slope_ci: Mapping with numeric ``ci95_low`` and ``ci95_high``
            (``None`` when the slope CI is unavailable).

    Returns:
        ``"too_flat"`` when the CI low exceeds 1, ``"over_sharp"``
        when the CI high is below 1, ``"consistent_with_calibrated"``
        otherwise, or ``"slope_ci_unreliable"`` when either bound is
        missing.

    Raises:
        ValueError: If a present bound is non-finite.
    """
    low = slope_ci.get("ci95_low")
    high = slope_ci.get("ci95_high")
    if low is None or high is None:
        return "slope_ci_unreliable"
    low_f = float(low)
    high_f = float(high)
    if not (math.isfinite(low_f) and math.isfinite(high_f)):
        raise ValueError(
            f"slope CI bounds must be finite: {low!r}, {high!r}"
        )
    if low_f > 1.0:
        return "too_flat"
    if high_f < 1.0:
        return "over_sharp"
    return "consistent_with_calibrated"


def diagnosis_headline(pooled_diag: str, cv_diag: str) -> str:
    """Apply the pre-registered D9 headline-answer rule.

    The rule maps the two diagnosis labels reported in
    :data:`DIAGNOSIS_SOURCES` (the pooled live-like analogue and the
    decisive CV BASE) to the study headline string.

    Args:
        pooled_diag: D9 diagnosis label for ``live_like_pooled`` (one
            of ``too_flat``, ``over_sharp``,
            ``consistent_with_calibrated`` or ``slope_ci_unreliable``).
        cv_diag: D9 diagnosis label for ``cv_base``.

    Returns:
        ``"the live model is too flat (H-T plausible)"`` when
        ``pooled_diag`` is ``too_flat``;
        ``"honestly uncertain given its data"`` when both labels are
        ``consistent_with_calibrated``; otherwise the mixed-results
        string ``"mixed: live_like_pooled=<pooled>, cv_base=<cv>"``.

    Raises:
        Nothing.
    """
    if pooled_diag == "too_flat":
        return "the live model is too flat (H-T plausible)"
    if (
        pooled_diag == "consistent_with_calibrated"
        and cv_diag == "consistent_with_calibrated"
    ):
        return "honestly uncertain given its data"
    return (
        f"mixed: live_like_pooled={pooled_diag}, "
        f"cv_base={cv_diag}"
    )


def _sha256_file(path: Path) -> str:
    """Return the hex sha256 digest of a file's bytes.

    Args:
        path: File to read.

    Returns:
        The lowercase hex digest.

    Raises:
        FileNotFoundError / OSError: If the file cannot be read.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _study_inputs_sha256(output_dir: Path) -> dict[str, str]:
    """Hash every input table and sidecar the study reads.

    Args:
        output_dir: The parent data directory holding the version
            subdirectories and ``tier2``.

    Returns:
        A mapping of path string to sha256 over the world and
        world_multi inputs, ``config.json`` and the tier-2 compact
        tables.

    Raises:
        FileNotFoundError / OSError: If a required input is missing
            (propagated from the hash helpers).
    """
    result: dict[str, str] = {}
    for version in ("world_multi", "world"):
        result.update(
            tune.compute_inputs_sha256(output_dir, version)
        )
    tier2_dir = Path(output_dir) / "tier2"
    for name in (
        "matches.parquet",
        "maps.parquet",
        "player_map_stats.parquet",
    ):
        path = tier2_dir / name
        if path.exists():
            result[path.as_posix()] = _sha256_file(path)
    return {
        str(key): str(value)
        for key, value in sorted(result.items())
    }


def _filter_tables(
    tables: Sequence[pd.DataFrame], match_ids: set
) -> tuple[pd.DataFrame, ...]:
    """Keep rows whose ``match_id`` is in ``match_ids``.

    Args:
        tables: Five-table ``(matches, maps, labels, pms, veto)``
            tuple.
        match_ids: Set of match ids to keep.

    Returns:
        A new 5-tuple with each table filtered and index reset.

    Raises:
        KeyError: If a table lacks ``match_id``.
    """
    out = []
    for frame in tables:
        filtered = frame.loc[
            frame["match_id"].isin(match_ids)
        ].reset_index(drop=True)
        out.append(filtered)
    return tuple(out)


def _match_dates_by_id(
    matches: pd.DataFrame,
) -> dict[object, pd.Timestamp]:
    """Map every match id to its parsed timestamp.

    Args:
        matches: Matches table with ``match_id`` and ``date``.

    Returns:
        A dict match id -> parsed timestamp.

    Raises:
        KeyError: If a required column is missing.
        ValueError: If a date is unparseable (propagated).
    """
    parsed = asof.parse_date_column(matches["date"])
    return {
        mid: stamp
        for mid, stamp in zip(
            matches["match_id"].tolist(), parsed.tolist()
        )
    }


def _target_keys_and_outcomes(
    labels: pd.DataFrame,
    target_match_ids: set,
    label: str,
) -> tuple[list[tuple[object, int]], list[int]]:
    """Extract sorted target keys and outcomes from one labels table.

    Args:
        labels: Labels table with ``match_id``, ``map_index`` and
            ``outcome_ordinal``.
        target_match_ids: Match ids defining the target.
        label: Label used in error messages.

    Returns:
        A ``(keys, outcomes)`` pair where keys are
        ``(match_id, int(map_index))`` sorted deterministically.

    Raises:
        ValueError: If no target rows exist or duplicate keys appear.
    """
    subset = labels.loc[
        labels["match_id"].isin(target_match_ids),
        ["match_id", "map_index", "outcome_ordinal"],
    ]
    rows = [
        (
            row.match_id,
            int(row.map_index),
            int(row.outcome_ordinal),
        )
        for row in subset.itertuples(index=False)
    ]
    if not rows:
        raise ValueError(f"{label}: target has no labelled rows")
    rows.sort(key=lambda item: (str(item[0]), int(item[1])))
    keys = [(item[0], item[1]) for item in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{label}: duplicate target keys")
    outcomes = [item[2] for item in rows]
    return keys, outcomes


def _build_arm_record(
    *,
    arm_name: str,
    kind: str,
    corpus_key: str,
    tables: Sequence[pd.DataFrame],
    corpus_cutoff: str | None,
    nominal_train_ids: set,
    target_match_ids: set,
    target_match_dates: Mapping[object, pd.Timestamp],
    boundary_ts: pd.Timestamp,
    label: str,
) -> dict:
    """Build one target-arm record with masks, tables and counts.

    Args:
        arm_name: Arm name (W/W0/MR/MA).
        kind: ``"generic"`` or ``"live_path"``.
        corpus_key: Corpus cache key.
        tables: The arm's five-table corpus.
        corpus_cutoff: Exclusive truncation cutoff for preparation, or
            ``None``.
        nominal_train_ids: Nominal training match ids before the
            boundary rule.
        target_match_ids: Target match ids.
        target_match_dates: Match id -> parsed date map.
        boundary_ts: The frozen boundary timestamp.
        label: Error-message label.

    Returns:
        A dict describing the arm including effective train ids,
        target ids and counts.

    Raises:
        ValueError: If a nominal training match id is missing from the
            arm matches table or a target match is dated before B.
    """
    matches_df, maps_df, labels_df, pms_df, veto_df = tables
    dates_by_id = _match_dates_by_id(matches_df)
    effective_train: list[object] = []
    dropped_train_matches: list[object] = []
    for mid in sorted(nominal_train_ids, key=str):
        stamp = dates_by_id.get(mid)
        if stamp is None:
            raise ValueError(
                f"{label}: training match {mid!r} missing from corpus"
            )
        if kind == "live_path" or stamp < boundary_ts:
            effective_train.append(mid)
        else:
            dropped_train_matches.append(mid)
    for mid in sorted(target_match_ids, key=str):
        stamp = target_match_dates.get(mid)
        if stamp is None:
            raise ValueError(
                f"{label}: target match {mid!r} missing from tables"
            )
        if stamp < boundary_ts:
            raise ValueError(
                f"{label}: target match {mid!r} is dated before B"
            )
    target_ids = set(target_match_ids)
    train_id_set = set(effective_train)
    label_dates = labels_df["match_id"].map(dates_by_id)
    dropped_train_rows = int(
        labels_df["match_id"]
        .isin(set(dropped_train_matches))
        .sum()
    )
    non_target_mask = (
        (label_dates >= boundary_ts).to_numpy(dtype=bool)
        & ~labels_df["match_id"]
        .isin(target_ids)
        .to_numpy(dtype=bool)
        & ~labels_df["match_id"]
        .isin(train_id_set)
        .to_numpy(dtype=bool)
    )
    n_non_target_rows = int(non_target_mask.sum())
    n_non_target_matches = int(
        labels_df.loc[non_target_mask, "match_id"].nunique()
    )
    n_train_rows = int(
        labels_df["match_id"].isin(train_id_set).sum()
    )
    return {
        "arm": arm_name,
        "kind": kind,
        "corpus_key": corpus_key,
        "corpus_cutoff": corpus_cutoff,
        "tables": (
            matches_df,
            maps_df,
            labels_df,
            pms_df,
            veto_df,
        ),
        "train_match_ids": sorted(effective_train, key=str),
        "dropped_train_match_ids": sorted(
            dropped_train_matches, key=str
        ),
        "target_match_ids": sorted(target_ids, key=str),
        "train_mask": np.array(
            [
                bool(mid in train_id_set)
                for mid in matches_df["match_id"].tolist()
            ],
            dtype=bool,
        ),
        "target_mask": np.array(
            [
                bool(mid in target_ids)
                for mid in matches_df["match_id"].tolist()
            ],
            dtype=bool,
        ),
        "n_train_rows": n_train_rows,
        "n_train_match_ids": len(effective_train),
        "dropped_train_matches": len(dropped_train_matches),
        "dropped_train_rows": dropped_train_rows,
        "non_target_after_boundary_matches": (
            n_non_target_matches
        ),
        "non_target_after_boundary_rows": n_non_target_rows,
    }


def _fill_ma_train_ids(
    target: dict, date_by_id: Mapping[object, pd.Timestamp]
) -> None:
    """Fill the MA arm's effective training ids (all matches before B).

    Args:
        target: Target dict whose MA arm is updated in place.
        date_by_id: Match id -> parsed timestamp map.

    Returns:
        Nothing.

    Raises:
        ValueError: If the MA arm is absent.
    """
    target_name = str(target["name"])
    boundary = asof.parse_query_date(target["boundary"])
    if "MA" not in target["arms"]:
        raise ValueError(
            f"{target_name}: MA arm record is missing"
        )
    ma_arm = target["arms"]["MA"]
    label_dates = ma_arm["tables"][2]["match_id"].map(
        date_by_id
    )
    train_mask = (label_dates < boundary).to_numpy(dtype=bool)
    train_ids = sorted(
        set(
            ma_arm["tables"][2]
            .loc[train_mask, "match_id"]
            .tolist()
        ),
        key=str,
    )
    train_id_set = set(train_ids)
    ma_arm["nominal_train_ids"] = train_ids
    ma_arm["train_match_ids"] = train_ids
    ma_arm["train_mask"] = np.array(
        [
            bool(mid in train_id_set)
            for mid in ma_arm["tables"][0][
                "match_id"
            ].tolist()
        ],
        dtype=bool,
    )
    ma_arm["dropped_train_matches"] = 0
    ma_arm["dropped_train_rows"] = 0
    ma_arm["n_train_match_ids"] = len(train_ids)
    ma_arm["n_train_rows"] = int(
        ma_arm["tables"][2]["match_id"]
        .isin(train_id_set)
        .sum()
    )


def build_targets(
    world_multi_tables: Sequence[pd.DataFrame],
    world_tables: Sequence[pd.DataFrame],
    *,
    world_splits: pd.DataFrame,
) -> list[dict]:
    """Build the four D6 targets with per-arm masks and corpus tables.

    Args:
        world_multi_tables: Full ``world_multi`` five-table tuple.
        world_tables: Full live ``world`` five-table tuple.
        world_splits: The live world splits table (needs ``match_id``,
            ``date`` and ``split``).

    Returns:
        A list of four target dicts in :data:`TARGET_ORDER` order with
        ``name``, ``status``, ``boundary``, ``end``, ``target_keys``,
        ``target_outcome_ordinal``, per-arm metadata (``arms``) and
        target match dates.

    Raises:
        ValueError: If the D6 boundary rule fails, any arm's target
            keys/outcomes disagree (S3), or ``t25_late`` and
            ``t25_kickoff`` overlap.
    """
    wm = tuple(world_multi_tables)
    wd = tuple(world_tables)
    wm_matches = wm[0]
    if "season" not in wm_matches.columns:
        raise ValueError("world_multi matches need a season column")
    if "event_name" not in wm_matches.columns:
        raise ValueError(
            "world_multi matches need an event_name column"
        )
    season = wm_matches["season"].astype(int)
    kickoff = wm_matches["event_name"].astype(str).str.contains(
        "Kickoff", regex=False, na=False
    )
    date_by_id = _match_dates_by_id(wm_matches)
    world_date_by_id = _match_dates_by_id(wd[0])

    def _ids(mask: pd.Series) -> set:
        """Return the set of match ids selected by a boolean mask.

        Args:
            mask: Boolean series aligned to ``wm_matches``.

        Returns:
            A set of match ids.

        Raises:
            Nothing.
        """
        return set(
            wm_matches.loc[mask, "match_id"].tolist()
        )

    nk2024 = _ids((season == 2024) & ~kickoff)
    nk2025 = _ids((season == 2025) & ~kickoff)
    k2025 = _ids((season == 2025) & kickoff)
    k2026 = _ids((season == 2026) & kickoff)
    nk2025_matches = wm_matches.loc[
        wm_matches["match_id"].isin(nk2025)
    ].reset_index(drop=True)
    split_25 = splits.split_matches(
        nk2025_matches[["match_id", "date"]],
        test_frac=splits.DEFAULT_TEST_FRAC,
    )
    t25_late_train_ids = set(
        split_25.loc[
            split_25["split"] == "train", "match_id"
        ].tolist()
    )
    t25_late_target_ids = set(
        split_25.loc[
            split_25["split"] == "test", "match_id"
        ].tolist()
    )
    m25_tables = tune.truncate_tables(wm, "2026-01-01")[0]
    w25_late_tables = _filter_tables(wm, nk2025)
    w25_kickoff_tables = _filter_tables(
        wm, nk2024 | k2025
    )
    w26_kickoff_tables = _filter_tables(
        wm, nk2025 | k2026
    )
    world_splits_df = pd.DataFrame(world_splits)
    if "match_id" not in world_splits_df.columns or (
        "split" not in world_splits_df.columns
    ):
        raise ValueError(
            "world_splits needs match_id, date and split"
        )
    world_train_ids = set(
        world_splits_df.loc[
            world_splits_df["split"] == "train", "match_id"
        ].tolist()
    )
    world_test_ids = set(
        world_splits_df.loc[
            world_splits_df["split"] == "test", "match_id"
        ].tolist()
    )
    if not world_train_ids or not world_test_ids:
        raise ValueError(
            "world_splits must contain train and test matches"
        )
    wd_match_ids = set(wd[0]["match_id"].tolist())
    if not world_test_ids <= wd_match_ids:
        raise ValueError(
            "world test split references missing world matches"
        )
    if not world_train_ids <= wd_match_ids:
        raise ValueError(
            "world train split references missing world matches"
        )

    def _target_spec(
        name: str, target_ids: set, primary_dates: Mapping
    ) -> tuple[str, str, pd.Timestamp]:
        """Compute boundary/end and parsed boundary for one target.

        Args:
            name: Target name for error messages.
            target_ids: Target match ids.
            primary_dates: Match id -> parsed timestamp map.

        Returns:
            A ``(boundary, end, boundary_ts)`` tuple.

        Raises:
            ValueError: If target ids are empty or dates missing.
        """
        if not target_ids:
            raise ValueError(f"{name}: empty target match set")
        stamps = []
        for mid in target_ids:
            stamp = primary_dates.get(mid)
            if stamp is None:
                raise ValueError(
                    f"{name}: target match {mid!r} missing"
                )
            stamps.append(stamp)
        boundary = min(stamps).normalize()
        end = max(stamps).normalize() + pd.Timedelta(days=1)
        return (
            boundary.strftime("%Y-%m-%d"),
            end.strftime("%Y-%m-%d"),
            boundary,
        )

    def _make_target(
        *,
        name: str,
        primary_matches: pd.DataFrame,
        target_ids: set,
        arm_defs: list[dict],
    ) -> dict:
        """Assemble one target dict and assert all D6 invariants.

        Args:
            name: Target name.
            primary_matches: Matches table supplying target dates.
            target_ids: Target match ids.
            arm_defs: List of arm definition dicts.

        Returns:
            The target dict.

        Raises:
            ValueError: On any invariant or S3 key/outcome mismatch.
        """
        boundary, end, boundary_ts = _target_spec(
            name, target_ids, _match_dates_by_id(primary_matches)
        )
        evidence = []
        outcomes: list[int] = []
        keys_ref = None
        for arm_def in arm_defs:
            arm_name = arm_def["arm"]
            label = f"{name}/{arm_name}"
            arm = _build_arm_record(
                arm_name=arm_name,
                kind=arm_def["kind"],
                corpus_key=arm_def["corpus_key"],
                tables=arm_def["tables"],
                corpus_cutoff=arm_def["corpus_cutoff"],
                nominal_train_ids=arm_def[
                    "nominal_train_ids"
                ],
                target_match_ids=target_ids,
                target_match_dates=arm_def[
                    "target_match_dates"
                ],
                boundary_ts=boundary_ts,
                label=label,
            )
            arm_keys, arm_outcomes = (
                _target_keys_and_outcomes(
                    arm["tables"][2], target_ids, label
                )
            )
            if keys_ref is None:
                keys_ref = arm_keys
                outcomes = arm_outcomes
            else:
                if arm_keys != keys_ref:
                    raise ValueError(
                        "S3: target keys differ across arms "
                        f"for {name} ({arm_name})"
                    )
                if arm_outcomes != outcomes:
                    raise ValueError(
                        "S3: target outcomes differ across arms "
                        f"for {name} ({arm_name})"
                    )
            evidence.append(arm)
        assert keys_ref is not None
        return {
            "name": name,
            "status": TARGET_STATUS[name],
            "boundary": boundary,
            "end": end,
            "target_match_ids": sorted(target_ids, key=str),
            "target_keys": keys_ref,
            "target_outcome_ordinal": outcomes,
            "n_target_rows": len(keys_ref),
            "n_target_matches": len(target_ids),
            "arms": {arm["arm"]: arm for arm in evidence},
        }

    targets: list[dict] = []
    # t25_late: W corpus NK(2025); MR/MA M tables truncated <2026.
    target_late = _make_target(
        name="t25_late",
        primary_matches=wm_matches,
        target_ids=t25_late_target_ids,
        arm_defs=[
            {
                "arm": "W",
                "kind": "generic",
                "corpus_key": "W:t25_late",
                "tables": w25_late_tables,
                "corpus_cutoff": None,
                "nominal_train_ids": t25_late_train_ids,
                "target_match_dates": date_by_id,
            },
            {
                "arm": "MR",
                "kind": "generic",
                "corpus_key": "M:t25",
                "tables": m25_tables,
                "corpus_cutoff": "2026-01-01",
                "nominal_train_ids": t25_late_train_ids,
                "target_match_dates": date_by_id,
            },
            {
                "arm": "MA",
                "kind": "generic",
                "corpus_key": "M:t25",
                "tables": m25_tables,
                "corpus_cutoff": "2026-01-01",
                "nominal_train_ids": set(),
                "target_match_dates": date_by_id,
            },
        ],
    )
    _fill_ma_train_ids(target_late, date_by_id)
    targets.append(target_late)

    # t25_kickoff: W corpus NK(2024) union K(2025); target K(2025).
    target_kick25 = _make_target(
        name="t25_kickoff",
        primary_matches=wm_matches,
        target_ids=k2025,
        arm_defs=[
            {
                "arm": "W",
                "kind": "generic",
                "corpus_key": "W:t25_kickoff",
                "tables": w25_kickoff_tables,
                "corpus_cutoff": None,
                "nominal_train_ids": nk2024,
                "target_match_dates": date_by_id,
            },
            {
                "arm": "MR",
                "kind": "generic",
                "corpus_key": "M:t25",
                "tables": m25_tables,
                "corpus_cutoff": "2026-01-01",
                "nominal_train_ids": nk2024,
                "target_match_dates": date_by_id,
            },
            {
                "arm": "MA",
                "kind": "generic",
                "corpus_key": "M:t25",
                "tables": m25_tables,
                "corpus_cutoff": "2026-01-01",
                "nominal_train_ids": set(),
                "target_match_dates": date_by_id,
            },
        ],
    )
    _fill_ma_train_ids(target_kick25, date_by_id)
    targets.append(target_kick25)

    # t26_live: live world path (W priors, W0 flat) plus MR/MA M full.
    target_live = _make_target(
        name="t26_live",
        primary_matches=wd[0],
        target_ids=world_test_ids,
        arm_defs=[
            {
                "arm": "W",
                "kind": "live_path",
                "corpus_key": "W:t26_live",
                "tables": wd,
                "corpus_cutoff": None,
                "nominal_train_ids": world_train_ids,
                "target_match_dates": world_date_by_id,
            },
            {
                "arm": "W0",
                "kind": "live_path",
                "corpus_key": "W:t26_live",
                "tables": wd,
                "corpus_cutoff": None,
                "nominal_train_ids": world_train_ids,
                "target_match_dates": world_date_by_id,
            },
            {
                "arm": "MR",
                "kind": "generic",
                "corpus_key": "M:t26",
                "tables": wm,
                "corpus_cutoff": None,
                "nominal_train_ids": world_train_ids,
                "target_match_dates": date_by_id,
            },
            {
                "arm": "MA",
                "kind": "generic",
                "corpus_key": "M:t26",
                "tables": wm,
                "corpus_cutoff": None,
                "nominal_train_ids": set(),
                "target_match_dates": date_by_id,
            },
        ],
    )
    _fill_ma_train_ids(target_live, date_by_id)
    targets.append(target_live)

    # t26_kickoff: W corpus NK(2025) union K(2026); target K(2026).
    target_kick26 = _make_target(
        name="t26_kickoff",
        primary_matches=wm_matches,
        target_ids=k2026,
        arm_defs=[
            {
                "arm": "W",
                "kind": "generic",
                "corpus_key": "W:t26_kickoff",
                "tables": w26_kickoff_tables,
                "corpus_cutoff": None,
                "nominal_train_ids": nk2025,
                "target_match_dates": date_by_id,
            },
            {
                "arm": "MR",
                "kind": "generic",
                "corpus_key": "M:t26",
                "tables": wm,
                "corpus_cutoff": None,
                "nominal_train_ids": nk2025,
                "target_match_dates": date_by_id,
            },
            {
                "arm": "MA",
                "kind": "generic",
                "corpus_key": "M:t26",
                "tables": wm,
                "corpus_cutoff": None,
                "nominal_train_ids": set(),
                "target_match_dates": date_by_id,
            },
        ],
    )
    _fill_ma_train_ids(target_kick26, date_by_id)
    targets.append(target_kick26)

    by_name = {target["name"]: target for target in targets}
    if set(by_name["t25_late"]["target_match_ids"]) & set(
        by_name["t25_kickoff"]["target_match_ids"]
    ):
        raise ValueError(
            "t25_late and t25_kickoff target match sets overlap"
        )
    return targets


def prepare_corpus(
    tables: Sequence[pd.DataFrame],
    *,
    corpus_cutoff: str | None = None,
    form_name: str = FORM_NAME,
) -> dict:
    """Prepare played rows, dates and the design matrix for one corpus.

    Mirrors ``evaluate_season_holdout.prepare_holdout_inputs``:
    optional truncation, ``build_feature_rows``, played-row selection
    and the first-blood exclusion fallback.

    Args:
        tables: Five-table corpus tuple.
        corpus_cutoff: Optional exclusive truncation date.
        form_name: Model form name (``m48_sep_wide``).

    Returns:
        A dict with ``tables``, ``played_rows``, ``match_dates``,
        ``X``, ``excluded_maps``, ``truncation`` and
        ``feature_seconds``.

    Raises:
        ValueError / KeyError: Propagated from truncation, feature
            building or the first-blood fallback.
    """
    form = _shared.MODEL_FORM_SPECS[form_name]
    if corpus_cutoff is not None:
        truncated, trunc_counts = tune.truncate_tables(
            tables, corpus_cutoff
        )
    else:
        truncated = tuple(
            frame.reset_index(drop=True) for frame in tables
        )
        trunc_counts = None
    matches_df, maps_df, labels_df, pms_df, veto_df = truncated

    def _rows() -> tuple[pd.DataFrame, pd.DataFrame]:
        """Build played rows and match dates from current tables.

        Args:
            Nothing (reads enclosing truncated tables).

        Returns:
            A ``(played, match_dates)`` tuple.

        Raises:
            ValueError / KeyError: Propagated.
        """
        feature_rows, _series, _exclusions = build_feature_rows(
            matches_df, maps_df, labels_df, veto_df
        )
        played_mask = feature_rows["is_played"].to_numpy(
            dtype=bool
        )
        played = feature_rows.loc[played_mask].reset_index(
            drop=True
        )
        dates = matches_df[
            [asof.MATCH_ID_COL, asof.DATE_COL]
        ].reset_index(drop=True)
        return played, dates

    played_rows, match_dates = _rows()
    excluded_maps: list[dict] = []

    def _matrix(
        played: pd.DataFrame,
    ) -> tuple[np.ndarray, float]:
        """Build the BASE design matrix and time it.

        Args:
            played: Played feature rows.

        Returns:
            A ``(matrix, seconds)`` tuple.

        Raises:
            ValueError / KeyError: Propagated.
        """
        config = make_model_form_config(
            form_name,
            form,
            matches_df,
            maps_df,
            pms_df,
            season_policy=None,
            half_life_days=None,
        )
        started = time.perf_counter()
        matrix = config.feature_fn(played)
        return matrix, time.perf_counter() - started

    try:
        X, feature_seconds = _matrix(played_rows)
    except ValueError:
        maps_kept, labels_kept, pms_kept, dropped = (
            tune._apply_first_blood_exclusion(
                maps_df, labels_df, pms_df
            )
        )
        if not dropped:
            raise
        maps_df, labels_df, pms_df = (
            maps_kept,
            labels_kept,
            pms_kept,
        )
        excluded_maps = list(dropped)
        truncated = (
            matches_df,
            maps_df,
            labels_df,
            pms_df,
            veto_df,
        )
        played_rows, match_dates = _rows()
        X, feature_seconds = _matrix(played_rows)
    return {
        "tables": truncated,
        "played_rows": played_rows,
        "match_dates": match_dates,
        "X": np.asarray(X, dtype=float),
        "excluded_maps": excluded_maps,
        "truncation": trunc_counts,
        "feature_seconds": float(feature_seconds),
    }


def run_generic_arm(
    target: Mapping[str, object],
    arm_name: str,
    lam: float,
    *,
    prepared: Mapping[str, object],
    checkpoint_dir: Path,
    git_head: str,
    inputs_sha256: Mapping[str, str],
) -> dict:
    """Run one generic corpus arm at one lambda through the CV path.

    Slices the prepared corpus to the arm's training and target rows,
    builds the single frozen window ``[B, END)`` and writes the
    checkpoint via ``tune_temporal_policy._ensure_checkpoint`` with
    detail recording enabled.

    Args:
        target: One target dict from :func:`build_targets`.
        arm_name: Arm name (W/MR/MA).
        lam: L2 lambda value from :data:`LAMBDA_VALUES`.
        prepared: Prepared corpus dict from :func:`prepare_corpus`.
        checkpoint_dir: Directory for checkpoints.
        git_head: Git HEAD recorded in the fingerprint.
        inputs_sha256: Input file hashes recorded in the fingerprint.

    Returns:
        The checkpoint dict (loaded or newly written).

    Raises:
        ValueError: If target keys or outcomes drift, a target row is
            dated before B, or window construction does not yield
            exactly one window.
        KeyError: If a required column is missing.
    """
    target_name = str(target["name"])
    arm = target["arms"][arm_name]
    boundary_str = str(target["boundary"])
    end_str = str(target["end"])
    boundary_ts = asof.parse_query_date(boundary_str)
    end_ts = asof.parse_query_date(end_str)
    played = prepared["played_rows"]
    match_dates = prepared["match_dates"]
    X = np.asarray(prepared["X"], dtype=float)
    if len(played) != X.shape[0]:
        raise ValueError(
            "prepared X rows differ from played rows"
        )
    target_keys = [
        (item[0], int(item[1]))
        for item in target["target_keys"]
    ]
    target_outcomes = [
        int(value)
        for value in target["target_outcome_ordinal"]
    ]
    key_order = {
        key: pos for pos, key in enumerate(target_keys)
    }
    train_ids = set(arm["train_match_ids"])
    parsed = asof.parse_date_column(played["date"])
    match_ids = played["match_id"].to_numpy()
    map_indices = played["map_index"].to_numpy(dtype=int)
    is_train = (
        played["match_id"]
        .isin(train_ids)
        .to_numpy(dtype=bool)
        & (parsed < boundary_ts).to_numpy(dtype=bool)
    )
    keys = list(zip(match_ids.tolist(), map_indices.tolist()))
    is_target = np.array(
        [key in key_order for key in keys], dtype=bool
    )
    if int(is_target.sum()) != len(target_keys):
        raise ValueError(
            f"{target_name}/{arm_name}: played rows missing "
            "some target keys"
        )
    if bool((parsed[is_target] < boundary_ts).any()):
        raise ValueError(
            f"{target_name}/{arm_name}: target row dated before B"
        )
    selected = is_train | is_target
    played_arm = played.loc[selected].reset_index(drop=True)
    X_arm = X[selected]
    target_mask_arm = is_target[selected]
    target_rows = played_arm.loc[
        target_mask_arm
    ].reset_index(drop=True)
    row_keys = list(
        zip(
            target_rows["match_id"].tolist(),
            target_rows["map_index"]
            .to_numpy(dtype=int)
            .tolist(),
        )
    )
    order = np.array(
        [key_order[key] for key in row_keys], dtype=int
    )
    target_rows = target_rows.iloc[
        np.argsort(order, kind="stable")
    ].reset_index(drop=True)
    got_outcomes = [
        int(value)
        for value in target_rows["outcome_ordinal"].tolist()
    ]
    if got_outcomes != target_outcomes:
        raise ValueError(
            f"S3: outcomes differ for {target_name}/{arm_name}"
        )
    selected_ids = set(played_arm["match_id"].tolist())
    match_dates_arm = match_dates.loc[
        match_dates["match_id"].isin(selected_ids)
    ].reset_index(drop=True)
    span_days = int((end_ts - boundary_ts).days)
    windows = region_splits.build_windows(
        match_dates_arm,
        boundary_str,
        span_days,
        eval_end=end_str,
    )
    if len(windows) != 1:
        raise ValueError(
            f"{target_name}/{arm_name}: expected 1 window, got "
            f"{len(windows)}"
        )
    lam_value = float(lam)
    lam_label = LAMBDA_LABELS[lam_value]
    spec = tune.ConfigSpec(
        name=f"{target_name}__{arm_name}__{lam_label}",
        family="corpus",
        label=arm_name,
        half_life_days=None,
        season_policy=None,
        l2_lambda=None if lam_value == 1.0 else lam_value,
    )
    fingerprint = {
        "schema": SCHEMA_VERSION,
        "git_head": str(git_head),
        "target": target_name,
        "arm": arm_name,
        "l2_lambda": lam_value,
        "boundary": boundary_str,
        "end": end_str,
        "n_train": int(is_train.sum()),
        "n_target": int(is_target.sum()),
        "inputs_sha256": {
            str(key): str(value)
            for key, value in sorted(inputs_sha256.items())
        },
        "priors_key_count": 0,
    }
    tables = prepared["tables"]
    matches_df, maps_df, _labels, pms_df, _veto = tables
    checkpoint, _X_used = tune._ensure_checkpoint(
        spec,
        checkpoint_dir=Path(checkpoint_dir),
        fingerprint=fingerprint,
        form_name=FORM_NAME,
        form=_shared.MODEL_FORM_SPECS[FORM_NAME],
        matches_df=matches_df,
        maps_df=maps_df,
        pms_df=pms_df,
        played_rows=played_arm,
        match_dates=match_dates_arm,
        windows=windows,
        eval_rows=target_rows,
        X=X_arm,
        feature_seconds=0.0,
        record_detail=True,
    )
    return checkpoint


def _live_checkpoint_path(
    out_dir: Path, target_name: str, arm_name: str, lam: float
) -> Path:
    """Return the live-path checkpoint path for one arm and lambda.

    Args:
        out_dir: The scratch artifact directory for the arm.
        target_name: Target name.
        arm_name: Arm name (W or W0).
        lam: Lambda value.

    Returns:
        ``out_dir.parent / f"{target}__{arm}__{label}.json"``.

    Raises:
        Nothing.
    """
    label = LAMBDA_LABELS[float(lam)]
    return Path(out_dir).parent / (
        f"{target_name}__{arm_name}__{label}.json"
    )


def run_live_path_arm(
    target: Mapping[str, object],
    lam: float,
    priors: bool,
    out_dir: Path | str,
    *,
    arm_name: str | None = None,
    output_dir: Path | str = "data",
    score_tables: Sequence[pd.DataFrame] | None = None,
    initial_ratings: Mapping[str, float] | None = None,
    git_head: str = "unknown",
    inputs_sha256: Mapping[str, str] | None = None,
) -> dict:
    """Train and score the live world path for one lambda.

    Calls ``train_model_form.main`` into ``out_dir`` (the exact live
    train path), scores it with
    ``check_model_promotion.score_model_dir`` and writes a checkpoint
    in this driver's own format to the parent directory of ``out_dir``.

    Args:
        target: Target dict (``t26_live``).
        lam: Lambda value from :data:`LAMBDA_VALUES`.
        priors: Whether to use in-corpus cold-start priors (W) or train
            flat (W0).
        out_dir: Scratch artifact directory for the trained model.
        arm_name: Optional arm override (``W``/``W0``); defaults to
            ``W`` when ``priors`` is true else ``W0``.
        output_dir: Parent data directory (default ``data``).
        score_tables: Optional preloaded world scoring tables.
        initial_ratings: Optional preloaded in-corpus priors mapping.
        git_head: Git HEAD recorded in the checkpoint fingerprint.
        inputs_sha256: Input hashes recorded in the fingerprint.

    Returns:
        The written live-path checkpoint dict.

    Raises:
        ValueError: If the recomputed losses disagree with the scored
            frame, the target is not ``t26_live``, or the model form is
            unknown.
        FileNotFoundError / KeyError: Propagated from training or
            scoring.
    """
    target_name = str(target["name"])
    if target_name != "t26_live":
        raise ValueError(
            "live-path arm only supports t26_live, got "
            f"{target_name!r}"
        )
    lam_value = float(lam)
    arm = arm_name or ("W" if priors else "W0")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    argv = [
        "--version",
        "world",
        "--output-dir",
        str(output_dir),
        "--model-form",
        LAMBDA_FORM_NAMES[lam_value],
        "--artifact-dir",
        str(out_path),
    ]
    if not priors:
        argv.append("--no-cold-start-prior")
    train_model_form.main(argv)
    world_root = Path(output_dir) / "world"
    if score_tables is None:
        matches_df = (
            evaluate_driver.load_feature_matches_table(
                Path(output_dir), "world"
            )
        )
        maps_df = evaluate_driver.load_maps_table(
            Path(output_dir), "world"
        )
        labels_df = evaluate_driver.load_labels_table(
            Path(output_dir), "world"
        )
        splits_df = evaluate_driver.load_splits_table(
            Path(output_dir), "world"
        )
        pms_df = (
            evaluate_driver.load_player_map_stats_table(
                Path(output_dir), "world"
            )
        )
        score_tables = (
            matches_df,
            maps_df,
            labels_df,
            splits_df,
            pms_df,
        )
    else:
        matches_df, maps_df, _labels, _splits, pms_df = (
            score_tables
        )
    if priors and initial_ratings is None:
        initial_ratings = (
            cold_start_priors.in_corpus_initial_ratings_soft(
                matches_df,
                maps_df,
                pms_df,
                Path(output_dir) / "tier2",
                context="evaluate_model_scale",
            )
        )
    initial_used = initial_ratings if priors else None
    sidecar_copied = None
    try:
        scored = check_model_promotion.score_model_dir(
            out_path,
            tuple(score_tables),
            initial_ratings=initial_used,
        )
    except FileNotFoundError:
        sidecar = out_path / "model_form.json"
        source = world_root / "model_form.json"
        if sidecar.exists() or not source.exists():
            raise
        shutil.copy2(source, sidecar)
        sidecar_copied = "model_form.json"
        scored = check_model_promotion.score_model_dir(
            out_path,
            tuple(score_tables),
            initial_ratings=initial_used,
        )
    frame = scored["frame"]
    probs = frame[
        list(harness.PREDICTION_COLUMNS)
    ].to_numpy(dtype=float)
    y = frame["outcome_ordinal"].to_numpy(dtype=int)
    losses = region_splits.map_row_losses(probs, y)
    frame_ll = frame["log_loss"].to_numpy(dtype=float)
    diff = np.abs(losses["map_log_loss"] - frame_ll)
    if float(diff.max()) > 1e-12:
        raise ValueError(
            "recomputed log_loss disagrees with scored frame: "
            f"max abs diff {float(diff.max())}"
        )
    if (
        abs(
            float(losses["map_log_loss"].mean())
            - float(scored["log_loss"])
        )
        > 1e-12
    ):
        raise ValueError(
            "recomputed mean log_loss disagrees with "
            "score_model_dir"
        )
    model_dict = json.loads(
        (out_path / "ordinal_logit_model.json").read_text()
    )
    temp_dict = json.loads(
        (out_path / "temperature_scaling_model.json").read_text()
    )
    feature_names = [
        str(name) for name in model_dict["feature_names"]
    ]
    coefficients = {
        name: float(value)
        for name, value in zip(
            feature_names, model_dict["coefficients"]
        )
    }
    keys = [
        [mid, int(mi)]
        for mid, mi in zip(
            frame["match_id"].tolist(),
            frame["map_index"]
            .to_numpy(dtype=int)
            .tolist(),
        )
    ]
    arm_record = target["arms"].get(arm)
    if arm_record is None:
        raise ValueError(
            f"target {target_name!r} has no arm {arm!r}"
        )
    priors_count = len(initial_used or {}) if priors else 0
    fingerprint = {
        "schema": SCHEMA_VERSION,
        "git_head": str(git_head),
        "target": target_name,
        "arm": arm,
        "l2_lambda": lam_value,
        "boundary": str(target["boundary"]),
        "end": str(target["end"]),
        "n_train": int(arm_record["n_train_rows"]),
        "n_target": len(keys),
        "inputs_sha256": {
            str(key): str(value)
            for key, value in sorted(
                (inputs_sha256 or {}).items()
            )
        },
        "priors_key_count": int(priors_count),
    }
    checkpoint = {
        "schema": SCHEMA_VERSION,
        "config": (
            f"{target_name}__{arm}__"
            f"{LAMBDA_LABELS[lam_value]}"
        ),
        "family": "corpus",
        "label": arm,
        "fingerprint": fingerprint,
        "keys": keys,
        "match_ids": [item[0] for item in keys],
        "map_indices": [item[1] for item in keys],
        "dates": [
            str(value) for value in frame["date"].tolist()
        ],
        "y": [int(value) for value in y.tolist()],
        "probs": [
            [float(value) for value in row]
            for row in probs.tolist()
        ],
        "losses": {
            "map_log_loss": [
                float(value)
                for value in losses["map_log_loss"].tolist()
            ],
            "map_binary_log_loss": [
                float(value)
                for value in losses[
                    "map_binary_log_loss"
                ].tolist()
            ],
            "map_rps": [
                float(value)
                for value in losses["map_rps"].tolist()
            ],
        },
        "T": float(temp_dict["temperature"]),
        "coefficients": coefficients,
        "n_train": int(model_dict["n_train"]),
        "ordinal": None,
        "priors_key_count": int(priors_count),
        "sidecar_copied": sidecar_copied,
        "runtime_seconds": float(
            time.perf_counter() - started
        ),
    }
    checkpoint_path = _live_checkpoint_path(
        out_path, target_name, arm, lam_value
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    safe = _sanitize_json(checkpoint)
    tmp_path = checkpoint_path.with_suffix(
        checkpoint_path.suffix + ".tmp"
    )
    tmp_path.write_text(
        json.dumps(safe, indent=2, sort_keys=True) + "\n"
    )
    tmp_path.replace(checkpoint_path)
    return checkpoint


def _live_expected_fingerprint(
    target: Mapping[str, object],
    arm_name: str,
    lam: float,
    *,
    priors_key_count: int,
    git_head: str,
    inputs_sha256: Mapping[str, str],
) -> dict:
    """Build the expected live-path checkpoint fingerprint.

    Args:
        target: Target dict (``t26_live``).
        arm_name: Arm name (``W`` or ``W0``).
        lam: Lambda value.
        priors_key_count: Number of in-corpus priors (0 for flat).
        git_head: Git HEAD.
        inputs_sha256: Input file hashes.

    Returns:
        A fingerprint dict matching :func:`run_live_path_arm`.

    Raises:
        KeyError: If the arm is absent from the target.
    """
    arm = target["arms"][arm_name]
    return {
        "schema": SCHEMA_VERSION,
        "git_head": str(git_head),
        "target": str(target["name"]),
        "arm": arm_name,
        "l2_lambda": float(lam),
        "boundary": str(target["boundary"]),
        "end": str(target["end"]),
        "n_train": int(arm["n_train_rows"]),
        "n_target": int(target["n_target_rows"]),
        "inputs_sha256": {
            str(key): str(value)
            for key, value in sorted(inputs_sha256.items())
        },
        "priors_key_count": int(priors_key_count),
    }


def decide_lambda(
    *,
    chosen_config: str,
    slope_ci: Mapping[str, object] | None,
    sharpness_candidate: float | None,
    sharpness_base: float | None,
    transfer_t25_late: float | None,
    transfer_t26_live: float | None,
) -> dict:
    """Apply the D10 lambda-family adoption rule (A1-A4).

    Args:
        chosen_config: R1 chosen config name (``base`` or ``l2_*``).
        slope_ci: The chosen config's temperature slope CI mapping.
        sharpness_candidate: Chosen config sharpness point.
        sharpness_base: BASE sharpness point.
        transfer_t25_late: W(lambda*) - W(1.0) point delta on
            ``t25_late`` temperature 4-way LL.
        transfer_t26_live: The same on the descriptive ``t26_live``.

    Returns:
        A dict with ``rule`` (``A1``-``A4`` booleans plus inputs) and
        ``verdict`` (``would_adopt_on_world``, ``world_multi_only`` or
        ``BASE``).

    Raises:
        Nothing.
    """
    ci_low = (
        None if slope_ci is None else slope_ci.get("ci95_low")
    )
    ci_high = (
        None if slope_ci is None else slope_ci.get("ci95_high")
    )
    a1 = str(chosen_config) != "base"
    a2 = (
        ci_low is not None
        and ci_high is not None
        and float(ci_low) <= 1.0 <= float(ci_high)
    )
    a3 = (
        sharpness_candidate is not None
        and sharpness_base is not None
        and float(sharpness_candidate) > float(sharpness_base)
    )
    a4 = (
        transfer_t25_late is not None
        and transfer_t26_live is not None
        and float(transfer_t25_late) <= 0.0
        and float(transfer_t26_live) <= 0.0
    )
    if a1 and a2 and a3 and a4:
        verdict = "would_adopt_on_world"
    elif a1 and a2 and a3 and not a4:
        verdict = "world_multi_only"
    else:
        verdict = "BASE"
    return {
        "rule": {
            "A1_non_base": bool(a1),
            "A2_slope_ci_contains_1": bool(a2),
            "A3_sharper": bool(a3),
            "A4_transfer_to_world": bool(a4),
            "chosen_config": str(chosen_config),
            "slope_ci_low": ci_low,
            "slope_ci_high": ci_high,
            "sharpness_candidate": sharpness_candidate,
            "sharpness_base": sharpness_base,
            "transfer_t25_late": transfer_t25_late,
            "transfer_t26_live": transfer_t26_live,
        },
        "verdict": verdict,
    }


def decide_corpus(
    *,
    ma_minus_w_point: float | None,
    ma_minus_w_se: float | None,
    ma_slope_ci: Mapping[str, object] | None,
    sharpness_ma: float | None,
    sharpness_w: float | None,
    t26_live_ma_minus_w_point: float | None,
) -> dict:
    """Apply the D10 corpus-family adoption rule (B1-B4).

    Args:
        ma_minus_w_point: MA - W temperature LL point on ``t25_late``
            at lambda 1.
        ma_minus_w_se: Its bootstrap SE.
        ma_slope_ci: MA ``t25_late`` temperature slope CI.
        sharpness_ma: MA ``t25_late`` sharpness point.
        sharpness_w: W ``t25_late`` sharpness point.
        t26_live_ma_minus_w_point: Descriptive ``t26_live`` MA - W
            (priors) LL point.

    Returns:
        A dict with ``rule`` (``B1``-``B4`` booleans plus inputs) and
        ``verdict`` (``would_adopt_world_multi_corpus`` or ``BASE``).

    Raises:
        Nothing.
    """
    ci_low = (
        None if ma_slope_ci is None else ma_slope_ci.get(
            "ci95_low"
        )
    )
    ci_high = (
        None if ma_slope_ci is None else ma_slope_ci.get(
            "ci95_high"
        )
    )
    b1 = (
        ma_minus_w_point is not None
        and ma_minus_w_se is not None
        and -float(ma_minus_w_point) > float(ma_minus_w_se)
    )
    b2 = (
        ci_low is not None
        and ci_high is not None
        and float(ci_low) <= 1.0 <= float(ci_high)
    )
    b3 = (
        sharpness_ma is not None
        and sharpness_w is not None
        and float(sharpness_ma) > float(sharpness_w)
    )
    b4 = (
        t26_live_ma_minus_w_point is not None
        and float(t26_live_ma_minus_w_point) <= 0.0
    )
    verdict = (
        "would_adopt_world_multi_corpus"
        if (b1 and b2 and b3 and b4)
        else "BASE"
    )
    return {
        "rule": {
            "B1_one_se_ll": bool(b1),
            "B2_ma_slope_ci_contains_1": bool(b2),
            "B3_sharper": bool(b3),
            "B4_t26_non_contradiction": bool(b4),
            "ma_minus_w_point": ma_minus_w_point,
            "ma_minus_w_se": ma_minus_w_se,
            "ma_slope_ci_low": ci_low,
            "ma_slope_ci_high": ci_high,
            "sharpness_ma": sharpness_ma,
            "sharpness_w": sharpness_w,
            "t26_live_ma_minus_w_point": (
                t26_live_ma_minus_w_point
            ),
        },
        "verdict": verdict,
    }


def resolve_report_path(
    report_path: str | Path | None, output_dir: str | Path
) -> Path:
    """Resolve and validate the study report path.

    Args:
        report_path: Explicit path or ``None`` for
            ``<output_dir>/world_multi/model_scale_study_m56.json``.
        output_dir: Parent data directory.

    Returns:
        The validated report path.

    Raises:
        ValueError: If the filename ends in ``_model.json`` or the
            resolved path lies under a protected data directory
            (``world``, ``v1`` or ``shadow_era_d00``).
    """
    if report_path is None:
        path = (
            Path(output_dir)
            / "world_multi"
            / "model_scale_study_m56.json"
        )
    else:
        path = Path(report_path)
    if path.name.endswith("_model.json"):
        raise ValueError(
            f"report path {str(path)!r} must not end in '_model.json'"
        )
    resolved = path.resolve()
    for name in PROTECTED_REPORT_SUBDIRS:
        protected = (Path(output_dir) / name).resolve()
        if (
            resolved == protected
            or protected in resolved.parents
        ):
            raise ValueError(
                f"report path {str(path)!r} must not lie under "
                f"{str(protected)!r}"
            )
    return path


def _checkpoint_dir_for(report_path: Path) -> Path:
    """Return the checkpoint directory for a report path.

    Args:
        report_path: The resolved report path.

    Returns:
        ``<report path>.d`` as a ``Path``.

    Raises:
        Nothing.
    """
    return Path(str(report_path) + ".d")


def _load_json(path: Path) -> dict:
    """Load one JSON file.

    Args:
        path: Path to read.

    Returns:
        The parsed JSON dict.

    Raises:
        FileNotFoundError / OSError / json.JSONDecodeError: Propagated.
    """
    return json.loads(Path(path).read_text())


def _checkpoint_matches_fp(
    checkpoint: Mapping[str, object], fingerprint: Mapping[str, object]
) -> bool:
    """Return whether a loaded checkpoint carries a fingerprint.

    Args:
        checkpoint: Loaded checkpoint dict.
        fingerprint: Expected fingerprint dict.

    Returns:
        ``True`` when the recorded fingerprint equals the expected one.

    Raises:
        Nothing.
    """
    return dict(checkpoint.get("fingerprint") or {}) == dict(
        fingerprint
    )


def _run_gate_w(
    output_dir: Path,
    target: Mapping[str, object],
    checkpoint: Mapping[str, object],
    out_dir: Path,
) -> dict:
    """Check the G-W live-path reproduction gate (stop rule S2).

    Args:
        output_dir: Parent data directory.
        target: The ``t26_live`` target dict.
        checkpoint: The live-path checkpoint just loaded/written.
        out_dir: The scratch artifact directory.

    Returns:
        A gate summary dict.

    Raises:
        ValueError: If coefficients, standardizer, thresholds, T,
            row count or served test LL differ from the frozen live
            values.
    """
    trained_model = _load_json(
        out_dir / "ordinal_logit_model.json"
    )
    live_model = _load_json(
        Path(output_dir) / "world" / "ordinal_logit_model.json"
    )
    for key in (
        "feature_names",
        "coefficients",
        "standardizer_means",
        "standardizer_stds",
        "thresholds",
    ):
        if trained_model[key] != live_model[key]:
            raise ValueError(
                f"G-W: trained {key} differs from live world model"
            )
    trained_temp = _load_json(
        out_dir / "temperature_scaling_model.json"
    )
    expected_t = 0.6637520512605343
    if float(trained_temp["temperature"]) != expected_t:
        raise ValueError(
            "G-W: T "
            f"{trained_temp['temperature']!r} != {expected_t!r}"
        )
    ll = float(
        np.mean(
            np.asarray(
                checkpoint["losses"]["map_log_loss"],
                dtype=float,
            )
        )
    )
    expected_ll = 0.9247838291380269
    if abs(ll - expected_ll) > 1e-12:
        raise ValueError(
            f"G-W: served test LL {ll!r} != {expected_ll!r}"
        )
    n_rows = len(checkpoint["keys"])
    if n_rows != 197:
        raise ValueError(
            f"G-W: expected 197 rows, got {n_rows}"
        )
    return {
        "passed": True,
        "n_rows": n_rows,
        "served_test_ll": ll,
        "expected_ll": expected_ll,
        "T": float(trained_temp["temperature"]),
    }


def _live_arm_output_dir(
    checkpoint_dir: Path, target_name: str, arm_name: str, lam: float
) -> Path:
    """Return the scratch artifact directory for one live-path arm.

    Args:
        checkpoint_dir: The report's ``.d`` directory.
        target_name: Target name.
        arm_name: Arm name (W/W0).
        lam: Lambda value.

    Returns:
        ``checkpoint_dir / f"{target}__{arm}__{form_name}"``.

    Raises:
        Nothing.
    """
    form = LAMBDA_FORM_NAMES[float(lam)]
    return checkpoint_dir / f"{target_name}__{arm_name}__{form}"


def _world_score_tables(
    output_dir: Path,
) -> tuple[pd.DataFrame, ...]:
    """Load the live world tables in promotion-scoring order.

    Args:
        output_dir: Parent data directory.

    Returns:
        A ``(matches, maps, labels, splits, pms)`` tuple.

    Raises:
        FileNotFoundError / KeyError: Propagated from the loaders.
    """
    matches_df = evaluate_driver.load_feature_matches_table(
        output_dir, "world"
    )
    maps_df = evaluate_driver.load_maps_table(
        output_dir, "world"
    )
    labels_df = evaluate_driver.load_labels_table(
        output_dir, "world"
    )
    splits_df = evaluate_driver.load_splits_table(
        output_dir, "world"
    )
    pms_df = (
        evaluate_driver.load_player_map_stats_table(
            output_dir, "world"
        )
    )
    return matches_df, maps_df, labels_df, splits_df, pms_df


def run_arms(
    output_dir: Path,
    report_path: Path,
    *,
    gate_only: bool = False,
) -> int:
    """Run the arms checkpoints (or only the G-W gate).

    Args:
        output_dir: Parent data directory.
        report_path: The resolved R2 report path (its ``.d/`` holds the
            checkpoints).
        gate_only: When true run only the ``t26_live`` W lambda-1
            live-path arm and check G-W.

    Returns:
        ``0`` on success.

    Raises:
        ValueError: On G-W failure or any run error.
        FileNotFoundError / KeyError: Propagated from loading.
    """
    checkpoint_dir = _checkpoint_dir_for(report_path)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    wm_tables = load_tables(output_dir, "world_multi")
    world_tables = load_tables(output_dir, "world")
    world_splits = evaluate_driver.load_splits_table(
        output_dir, "world"
    )
    targets = build_targets(
        wm_tables,
        world_tables,
        world_splits=world_splits,
    )
    by_name = {target["name"]: target for target in targets}
    inputs_sha = _study_inputs_sha256(output_dir)
    git_head = tune._git_head()
    live_target = by_name["t26_live"]
    if gate_only:
        lam = 1.0
        arm_name = "W"
        out_dir = _live_arm_output_dir(
            checkpoint_dir, "t26_live", arm_name, lam
        )
        score_tables = _world_score_tables(output_dir)
        priors = (
            cold_start_priors.in_corpus_initial_ratings_soft(
                score_tables[0],
                score_tables[1],
                score_tables[4],
                output_dir / "tier2",
                context="evaluate_model_scale",
            )
        )
        expected_fp = _live_expected_fingerprint(
            live_target,
            arm_name,
            lam,
            priors_key_count=len(priors or {}),
            git_head=git_head,
            inputs_sha256=inputs_sha,
        )
        ckpt_path = _live_checkpoint_path(
            out_dir, "t26_live", arm_name, lam
        )
        checkpoint = None
        if ckpt_path.exists():
            existing = _load_json(ckpt_path)
            if _checkpoint_matches_fp(existing, expected_fp):
                checkpoint = existing
        if checkpoint is None:
            checkpoint = run_live_path_arm(
                live_target,
                lam,
                True,
                out_dir,
                arm_name=arm_name,
                output_dir=output_dir,
                score_tables=score_tables,
                initial_ratings=priors,
                git_head=git_head,
                inputs_sha256=inputs_sha,
            )
        gate = _run_gate_w(
            output_dir, live_target, checkpoint, out_dir
        )
        logger.info(
            "G-W passed: %s", json.dumps(gate, sort_keys=True)
        )
        return 0
    corpus_cache: dict[str, dict] = {}
    score_tables = None
    priors = None
    live_loaded = False
    for target in targets:
        for arm_name, arm in target["arms"].items():
            if arm["kind"] == "live_path":
                if not live_loaded:
                    score_tables = _world_score_tables(
                        output_dir
                    )
                    priors = (
                        cold_start_priors
                        .in_corpus_initial_ratings_soft(
                            score_tables[0],
                            score_tables[1],
                            score_tables[4],
                            output_dir / "tier2",
                            context="evaluate_model_scale",
                        )
                    )
                    live_loaded = True
                priors_flag = arm_name == "W"
                for lam in LAMBDA_VALUES:
                    out_dir = _live_arm_output_dir(
                        checkpoint_dir,
                        str(target["name"]),
                        arm_name,
                        lam,
                    )
                    priors_count = (
                        len(priors or {}) if priors_flag else 0
                    )
                    expected_fp = _live_expected_fingerprint(
                        target,
                        arm_name,
                        lam,
                        priors_key_count=priors_count,
                        git_head=git_head,
                        inputs_sha256=inputs_sha,
                    )
                    ckpt_path = _live_checkpoint_path(
                        out_dir,
                        str(target["name"]),
                        arm_name,
                        lam,
                    )
                    if ckpt_path.exists():
                        existing = _load_json(ckpt_path)
                        if _checkpoint_matches_fp(
                            existing, expected_fp
                        ):
                            logger.info(
                                "skip %s (live checkpoint match)",
                                ckpt_path.name,
                            )
                            continue
                    run_live_path_arm(
                        target,
                        lam,
                        priors_flag,
                        out_dir,
                        arm_name=arm_name,
                        output_dir=output_dir,
                        score_tables=score_tables,
                        initial_ratings=priors,
                        git_head=git_head,
                        inputs_sha256=inputs_sha,
                    )
            else:
                corpus_key = str(arm["corpus_key"])
                prepared = corpus_cache.get(corpus_key)
                if prepared is None:
                    logger.info(
                        "prepare corpus %s", corpus_key
                    )
                    prepared = prepare_corpus(
                        arm["tables"],
                        corpus_cutoff=arm["corpus_cutoff"],
                        form_name=FORM_NAME,
                    )
                    prepared["cutoff"] = arm["corpus_cutoff"]
                    corpus_cache[corpus_key] = prepared
                for lam in LAMBDA_VALUES:
                    run_generic_arm(
                        target,
                        arm_name,
                        lam,
                        prepared=prepared,
                        checkpoint_dir=checkpoint_dir,
                        git_head=git_head,
                        inputs_sha256=inputs_sha,
                    )
    return 0


def _target_key_tuples(
    target: Mapping[str, object],
) -> list[tuple[object, int]]:
    """Return a target's canonical key list as tuples.

    Args:
        target: Target dict.

    Returns:
        A list of ``(match_id, int(map_index))`` tuples.

    Raises:
        Nothing.
    """
    return [
        (item[0], int(item[1]))
        for item in target["target_keys"]
    ]


def _align_by_keys(
    keys: Sequence[object],
    values: Sequence[np.ndarray],
    target_keys: Sequence[tuple[object, int]],
    label: str,
) -> list[np.ndarray]:
    """Reorder arrays from checkpoint key order to target key order.

    Args:
        keys: Checkpoint key list (``(match_id, map_index)``).
        values: Arrays aligned with ``keys``.
        target_keys: Canonical target key order.
        label: Error-message label.

    Returns:
        A list of reordered numpy arrays.

    Raises:
        ValueError: If keys duplicate, are missing or extra.
    """
    parsed_keys = [(item[0], int(item[1])) for item in keys]
    if len(set(parsed_keys)) != len(parsed_keys):
        raise ValueError(f"{label}: duplicate checkpoint keys")
    index = {key: pos for pos, key in enumerate(parsed_keys)}
    if set(index.keys()) != set(target_keys):
        missing = set(target_keys) - set(index.keys())
        extra = set(index.keys()) - set(target_keys)
        raise ValueError(
            f"{label}: key set differs from target "
            f"(missing {len(missing)}, extra {len(extra)})"
        )
    positions = [index[key] for key in target_keys]
    return [np.asarray(value)[positions] for value in values]


def _summarize_losses(
    losses: Mapping[str, Sequence[float]]
) -> dict:
    """Return mean per-metric losses from a loss mapping.

    Args:
        losses: Metric name -> per-row loss sequence.

    Returns:
        A dict metric name -> mean float (``None`` for empty).

    Raises:
        Nothing.
    """
    out = {}
    for metric in tune.METRICS:
        values = np.asarray(losses[metric], dtype=float)
        out[metric] = (
            None if values.size == 0 else float(np.mean(values))
        )
    return out


def _normalize_checkpoint(
    checkpoint: Mapping[str, object],
    target_keys: Sequence[tuple[object, int]],
    label: str,
) -> dict:
    """Normalize a generic or live-path checkpoint into study arrays.

    Args:
        checkpoint: Loaded checkpoint dict.
        target_keys: Canonical target key order.
        label: Error-message label.

    Returns:
        A dict with ``keys``, ``y``, ``temperature`` (probs, losses,
        p_a), ``ordinal`` (or ``None``), ``window_detail``, ``T``,
        ``coefficients``, ``dates`` and ``raw``.

    Raises:
        ValueError: If keys do not align with the target.
    """
    if "keys" in checkpoint:
        keys = [
            (item[0], int(item[1]))
            for item in checkpoint["keys"]
        ]
        y = np.asarray(checkpoint["y"], dtype=int)
        probs_t = np.asarray(
            checkpoint["probs"], dtype=float
        )
        losses_t = {
            metric: np.asarray(
                checkpoint["losses"][metric], dtype=float
            )
            for metric in tune.METRICS
        }
        temp = {"probs": probs_t, "losses": losses_t}
        ordinal = None
        raw_window = None
        t_value = float(checkpoint["T"])
        coefficients = dict(
            checkpoint.get("coefficients") or {}
        )
        dates = list(checkpoint.get("dates") or [])
    else:
        keys = list(
            zip(
                checkpoint["match_ids"],
                [
                    int(value)
                    for value in checkpoint["map_indices"]
                ],
            )
        )
        y = np.asarray(
            checkpoint["outcome_ordinal"], dtype=int
        )
        probs_block = checkpoint["probs"]
        losses_block = checkpoint["losses"]
        temp = {
            "probs": np.asarray(
                probs_block["temperature"], dtype=float
            ),
            "losses": {
                metric: np.asarray(
                    losses_block["temperature"][metric],
                    dtype=float,
                )
                for metric in tune.METRICS
            },
        }
        ordinal = {
            "probs": np.asarray(
                probs_block["ordinal"], dtype=float
            ),
            "losses": {
                metric: np.asarray(
                    losses_block["ordinal"][metric],
                    dtype=float,
                )
                for metric in tune.METRICS
            },
        }
        raw_window = list(
            checkpoint.get("window_detail") or []
        )
        t_values = [
            float(window["temperature"])
            for window in raw_window
        ]
        t_value = (
            t_values[0]
            if len(t_values) == 1
            else (min(t_values) if t_values else None)
        )
        coefficients = (
            dict(raw_window[0]["coefficients"])
            if raw_window
            else {}
        )
        dates = [
            str(value)
            for value in checkpoint.get("dates", [])
        ]
    arrays = [y]
    arrays.extend(temp["probs"][:, i] for i in range(4))
    arrays.extend(
        temp["losses"][metric] for metric in tune.METRICS
    )
    if ordinal is not None:
        arrays.extend(
            ordinal["probs"][:, i] for i in range(4)
        )
        arrays.extend(
            ordinal["losses"][metric]
            for metric in tune.METRICS
        )
    aligned = _align_by_keys(
        keys, arrays, target_keys, label
    )
    y_aligned = aligned[0]
    offset = 1
    temp_probs = np.column_stack(aligned[offset : offset + 4])
    offset += 4
    temp_losses = {
        metric: aligned[offset + idx]
        for idx, metric in enumerate(tune.METRICS)
    }
    offset += len(tune.METRICS)
    ordinal_out = None
    if ordinal is not None:
        ord_probs = np.column_stack(
            aligned[offset : offset + 4]
        )
        offset += 4
        ord_losses = {
            metric: aligned[offset + idx]
            for idx, metric in enumerate(tune.METRICS)
        }
        ordinal_out = {
            "probs": ord_probs,
            "losses": ord_losses,
        }
    return {
        "keys": list(target_keys),
        "y": y_aligned,
        "temperature": {
            "probs": temp_probs,
            "losses": temp_losses,
            "p_a": temp_probs[:, 0] + temp_probs[:, 1],
        },
        "ordinal": (
            None
            if ordinal_out is None
            else {
                "probs": ordinal_out["probs"],
                "losses": ordinal_out["losses"],
                "p_a": (
                    ordinal_out["probs"][:, 0]
                    + ordinal_out["probs"][:, 1]
                ),
            }
        ),
        "window_detail": raw_window,
        "T": t_value,
        "coefficients": coefficients,
        "dates": dates,
        "raw": checkpoint,
    }


def _diagnostic_block(
    *,
    p_a: np.ndarray,
    y: np.ndarray,
    losses: Mapping[str, np.ndarray],
    match_ids: Sequence[object],
    draws: int,
    seed: int,
    reference_p_a: np.ndarray | None = None,
) -> dict:
    """Build one kind's diagnostics block.

    Args:
        p_a: Per-row predicted P(A).
        y: Per-row outcome ordinal.
        losses: Loss mapping for this kind.
        match_ids: Per-row match ids.
        draws: Bootstrap draw count.
        seed: Bootstrap seed.
        reference_p_a: Optional reference P(A) for paired diagnostics.

    Returns:
        A dict with loss means, reliability bins, sharpness detail,
        bootstrap summaries and ``diagnosis``.

    Raises:
        ValueError: Propagated from diagnostics helpers.
    """
    a_won = y < 2
    reliability = region_splits.favourite_reliability(
        p_a, a_won, n_bins=ECE_BINS
    )
    boot = bootstrap_binary_diagnostics(
        p_a,
        a_won,
        match_ids,
        draws=draws,
        seed=seed,
        reference_p_a=reference_p_a,
    )
    slope_ci = boot["slope"]
    return {
        "losses": _summarize_losses(losses),
        "reliability": reliability,
        "sharpness_detail": sharpness_summary(p_a),
        "bootstrap": boot,
        "diagnosis": diagnose(slope_ci),
    }


def _paired_delta(
    losses_a: np.ndarray,
    losses_b: np.ndarray,
    draws_tuple: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict:
    """Compute a paired bootstrap delta with SE from a shared draw set.

    Args:
        losses_a: Candidate losses.
        losses_b: Reference losses.
        draws_tuple: The ``(inverse, counts, idx)`` draw matrix.

    Returns:
        The ``paired_bootstrap_delta`` dict plus ``se``.

    Raises:
        ValueError: Propagated from ``paired_bootstrap_delta`` or
            ``_standard_error``.
    """
    inverse, counts, idx = draws_tuple
    result = region_splits.paired_bootstrap_delta(
        losses_a, losses_b, inverse, counts, idx
    )
    result["se"] = tune._standard_error(result)
    return result


class _DrawCache:
    """Lazy cache of shared bootstrap draw matrices per subset."""

    def __init__(
        self,
        draws: int,
        seed: int,
        match_ids: Mapping[str, np.ndarray],
    ) -> None:
        """Store the draw count, base seed and per-subset match ids.

        Args:
            draws: Bootstrap draw count.
            seed: Base RNG seed.
            match_ids: Subset name -> per-row match id array.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        self.draws = int(draws)
        self.seed = int(seed)
        self.match_ids = dict(match_ids)
        self.cache: dict[str, tuple] = {}

    def get(self, subset: str, offset: int) -> tuple:
        """Return (and cache) the draw matrix for a subset.

        Args:
            subset: Subset name.
            offset: Seed offset from :data:`TARGET_SEED_OFFSETS`.

        Returns:
            The ``(inverse, counts, idx)`` tuple.

        Raises:
            ValueError: Propagated from ``make_cluster_draws``.
        """
        if subset not in self.cache:
            self.cache[subset] = (
                region_splits.make_cluster_draws(
                    self.match_ids[subset],
                    self.draws,
                    self.seed + int(offset),
                )
            )
        return self.cache[subset]


def _reconstruct_source_from_losses(
    checkpoint: Mapping[str, object],
    labels_outcome: Mapping[tuple[object, int], int],
    target_keys: Sequence[tuple[object, int]] | None,
    label: str,
) -> dict:
    """Build study arrays from a loss-only checkpoint via D4 p_A.

    Args:
        checkpoint: Loss-only checkpoint dict.
        labels_outcome: Key -> outcome ordinal mapping.
        target_keys: Optional canonical key subset/order.
        label: Error-message label.

    Returns:
        A dict with keys, y, temperature/ordinal dicts (losses and
        reconstructed p_a).

    Raises:
        ValueError: If keys are missing from the outcome map or
            misaligned.
    """
    keys = [
        (mid, int(mi))
        for mid, mi in zip(
            checkpoint["match_ids"],
            checkpoint["map_indices"],
        )
    ]
    if target_keys is not None:
        index = {key: pos for pos, key in enumerate(keys)}
        if not set(target_keys) <= set(index.keys()):
            missing_target = (
                set(target_keys) - set(index.keys())
            )
            raise ValueError(
                f"{label}: checkpoint misses "
                f"{len(missing_target)} target keys"
            )
        positions = [index[key] for key in target_keys]
        keys = list(target_keys)
    else:
        positions = list(range(len(keys)))
    missing = [
        key for key in keys if key not in labels_outcome
    ]
    if missing:
        raise ValueError(
            f"{label}: {len(missing)} keys missing outcomes"
        )
    y = np.asarray(
        [labels_outcome[key] for key in keys], dtype=int
    )
    temp_losses = {
        metric: np.asarray(
            checkpoint["losses"]["temperature"][metric],
            dtype=float,
        )[positions]
        for metric in tune.METRICS
    }
    temp_p = p_a_from_binary_loss(
        temp_losses["map_binary_log_loss"], y
    )
    ordinal = None
    if "ordinal" in checkpoint["losses"]:
        ord_losses = {
            metric: np.asarray(
                checkpoint["losses"]["ordinal"][metric],
                dtype=float,
            )[positions]
            for metric in tune.METRICS
        }
        ordinal = {
            "losses": ord_losses,
            "p_a": p_a_from_binary_loss(
                ord_losses["map_binary_log_loss"], y
            ),
        }
    return {
        "keys": keys,
        "y": y,
        "temperature": {"losses": temp_losses, "p_a": temp_p},
        "ordinal": ordinal,
    }


def _metrics_record(
    *,
    checkpoint: Mapping[str, object],
    normalized: Mapping[str, object] | None = None,
    reconstructed: Mapping[str, object] | None = None,
) -> dict:
    """Build one arm/lambda metrics record for the report tables.

    Args:
        checkpoint: Raw checkpoint dict.
        normalized: Normalized checkpoint dict when available.
        reconstructed: Reconstructed source dict for MA-WF.

    Returns:
        A dict with row counts, temperature/ordinal means, T and
        window temperatures.

    Raises:
        Nothing.
    """
    if normalized is not None:
        n_rows = len(normalized["y"])
        temp_losses = normalized["temperature"]["losses"]
        ordinal_losses = (
            None
            if normalized["ordinal"] is None
            else normalized["ordinal"]["losses"]
        )
        window_detail = normalized.get("window_detail")
        t_value = normalized.get("T")
        n_matches = len(
            {key[0] for key in normalized["keys"]}
        )
    else:
        n_rows = len(reconstructed["y"])
        temp_losses = reconstructed["temperature"]["losses"]
        ordinal_losses = (
            None
            if reconstructed["ordinal"] is None
            else reconstructed["ordinal"]["losses"]
        )
        window_detail = None
        t_value = None
        n_matches = len(
            {key[0] for key in reconstructed["keys"]}
        )
    record = {
        "n_rows": n_rows,
        "n_matches": n_matches,
        "temperature": _summarize_losses(temp_losses),
        "ordinal": (
            None
            if ordinal_losses is None
            else _summarize_losses(ordinal_losses)
        ),
        "T": None if t_value is None else float(t_value),
        "window_T": [],
    }
    if window_detail:
        record["window_T"] = [
            float(entry["temperature"])
            for entry in window_detail
        ]
    elif t_value is not None:
        record["window_T"] = [float(t_value)]
    return record


def _t_bound_flags(
    record: Mapping[str, object], label: str
) -> list[dict]:
    """Flag windows whose temperature sits at a bound.

    Args:
        record: A metrics record with ``window_T``.
        label: Source/config label.

    Returns:
        A list of flag dicts (empty when no window is at a bound).

    Raises:
        Nothing.
    """
    flags = []
    for pos, value in enumerate(record.get("window_T") or []):
        temp = float(value)
        if temp <= T_GRID_LOW + 1e-12:
            flags.append(
                {
                    "label": label,
                    "window_position": pos,
                    "temperature": temp,
                    "bound": T_GRID_LOW,
                }
            )
        elif temp >= T_GRID_HIGH - 1e-12:
            flags.append(
                {
                    "label": label,
                    "window_position": pos,
                    "temperature": temp,
                    "bound": T_GRID_HIGH,
                }
            )
    return flags


def _corpus_arm_sources(
    target: Mapping[str, object],
    checkpoint_dir: Path,
) -> dict[str, dict[str, dict]]:
    """Load and normalize arm x lambda checkpoints for a target.

    Args:
        target: Target dict.
        checkpoint_dir: The R2 ``.d`` directory.

    Returns:
        A nested dict arm -> lambda label -> normalized checkpoint.

    Raises:
        ValueError / KeyError: If a checkpoint is missing/malformed.
    """
    target_keys = _target_key_tuples(target)
    out: dict[str, dict[str, dict]] = {}
    for arm_name, arm in target["arms"].items():
        out[arm_name] = {}
        for lam in LAMBDA_VALUES:
            lam_label = LAMBDA_LABELS[float(lam)]
            if arm["kind"] == "live_path":
                out_dir = _live_arm_output_dir(
                    checkpoint_dir,
                    str(target["name"]),
                    arm_name,
                    lam,
                )
                path = _live_checkpoint_path(
                    out_dir,
                    str(target["name"]),
                    arm_name,
                    lam,
                )
            else:
                path = checkpoint_dir / (
                    f"{target['name']}__{arm_name}__"
                    f"{lam_label}.json"
                )
            if not path.exists():
                raise ValueError(
                    f"missing checkpoint {str(path)!r}"
                )
            checkpoint = _load_json(path)
            out[arm_name][lam_label] = (
                _normalize_checkpoint(
                    checkpoint,
                    target_keys,
                    f"{target['name']}/{arm_name}/{lam_label}",
                )
            )
    return out


def _paired_reference_for(
    *,
    source_kind: str,
    target_name: str,
    arm_name: str,
    lam_label: str,
    arm_sources: Mapping[str, Mapping[str, dict]] | None,
    cv_sources: Mapping[str, dict] | None,
) -> tuple[str | None, np.ndarray | None]:
    """Choose the pre-registered reference source for a diagnostic.

    Args:
        source_kind: ``"cv"``, ``"target"`` or ``"other"``.
        target_name: Target name.
        arm_name: Arm name (empty for CV).
        lam_label: Lambda label.
        arm_sources: Target arm sources (normalized).
        cv_sources: CV normalized sources.

    Returns:
        A ``(reference_source_name, reference_p_a)`` pair; both
        ``None`` when the source is unpaired.

    Raises:
        Nothing.
    """
    base_label = LAMBDA_LABELS[1.0]
    if source_kind == "cv":
        if lam_label == base_label:
            return None, None
        ref_name = "cv_base"
        return (
            ref_name,
            cv_sources[ref_name]["temperature"]["p_a"],
        )
    if source_kind != "target":
        return None, None
    if arm_name == "W":
        if lam_label == base_label:
            return None, None
        ref = arm_sources["W"][base_label]
        return (
            f"{target_name}_W_{base_label}",
            ref["temperature"]["p_a"],
        )
    if arm_name in ("MR", "MA"):
        ref = arm_sources["W"][lam_label]
        return (
            f"{target_name}_W_{lam_label}",
            ref["temperature"]["p_a"],
        )
    if arm_name == "W0":
        ref = arm_sources["W"][lam_label]
        return (
            f"{target_name}_W_{lam_label}",
            ref["temperature"]["p_a"],
        )
    return None, None


def _diagnose_block(
    *,
    source: str,
    block: Mapping[str, object],
) -> dict:
    """Build the D9 diagnosis and power statement for one source.

    Args:
        source: Source name.
        block: The temperature diagnostics block.

    Returns:
        A dict with the diagnosis, slope CI, CI width, reliability flag
        and a power statement string.

    Raises:
        Nothing.
    """
    boot = block["bootstrap"]
    slope = boot["slope"]
    low = slope.get("ci95_low")
    high = slope.get("ci95_high")
    diag = block["diagnosis"]
    width = (
        None
        if low is None or high is None
        else float(high) - float(low)
    )
    statement = None
    if low is not None and high is not None:
        statement = (
            f"95% slope CI [{float(low):.3f}, "
            f"{float(high):.3f}] (width {width:.3f}); "
            f"cannot exclude b = {float(high):.3f}"
        )
    return {
        "source": source,
        "diagnosis": diag,
        "slope_ci_low": low,
        "slope_ci_high": high,
        "ci_width": width,
        "slope_ci_unreliable": bool(
            boot.get("slope_ci_unreliable")
        ),
        "power_statement": statement,
    }


def run_report(
    output_dir: Path,
    report_path: Path,
    *,
    cv_report: Path,
    cv_base_reference: Path,
    f6_checkpoint_dir: Path,
) -> int:
    """Assemble and write the R2 model-scale study report.

    Args:
        output_dir: Parent data directory.
        report_path: Resolved R2 report path.
        cv_report: The R1 temporal-policy CV report JSON.
        cv_base_reference: Task 159 post158 ``base.json`` checkpoint.
        f6_checkpoint_dir: Task 159 F6 post158 ``.d`` directory.

    Returns:
        ``0`` on success.

    Raises:
        ValueError: On missing/malformed inputs, S3 key mismatch or
            reconstruction check failure.
        FileNotFoundError / KeyError: Propagated.
    """
    started = time.perf_counter()
    checkpoint_dir = _checkpoint_dir_for(report_path)
    r1 = _load_json(cv_report)
    r1_dir = _checkpoint_dir_for(cv_report)
    wm_tables = load_tables(output_dir, "world_multi")
    world_tables = load_tables(output_dir, "world")
    world_splits = evaluate_driver.load_splits_table(
        output_dir, "world"
    )
    targets = build_targets(
        wm_tables,
        world_tables,
        world_splits=world_splits,
    )
    by_name = {target["name"]: target for target in targets}
    inputs_sha = _study_inputs_sha256(output_dir)
    git_head = tune._git_head()
    draws = BOOTSTRAP_DRAWS
    seed = SEED
    labels_wm = wm_tables[2]
    labels_outcome = {
        (row.match_id, int(row.map_index)): int(
            row.outcome_ordinal
        )
        for row in labels_wm.itertuples(index=False)
    }
    cv_sources: dict[str, dict] = {}
    cv_metrics: dict[str, dict] = {}
    cv_flags: list[dict] = []
    cv_configs = list(r1["families"]["l2_lambda"]["curve"])
    cv_keys: list[tuple[object, int]] | None = None
    for entry in cv_configs:
        config_name = str(entry["config"])
        ckpt_path = r1_dir / f"{config_name}.json"
        if not ckpt_path.exists():
            raise ValueError(
                f"missing R1 checkpoint {str(ckpt_path)!r}"
            )
        checkpoint = _load_json(ckpt_path)
        keys = list(
            zip(
                checkpoint["match_ids"],
                [
                    int(value)
                    for value in checkpoint["map_indices"]
                ],
            )
        )
        if "probs" not in checkpoint:
            raise ValueError(
                f"R1 checkpoint {config_name!r} lacks detail probs"
            )
        y = np.asarray(
            checkpoint["outcome_ordinal"], dtype=int
        )
        probs_block = checkpoint["probs"]
        losses_block = checkpoint["losses"]
        temp_probs = np.asarray(
            probs_block["temperature"], dtype=float
        )
        ord_probs = np.asarray(
            probs_block["ordinal"], dtype=float
        )
        temp_losses = {
            metric: np.asarray(
                losses_block["temperature"][metric],
                dtype=float,
            )
            for metric in tune.METRICS
        }
        ord_losses = {
            metric: np.asarray(
                losses_block["ordinal"][metric], dtype=float
            )
            for metric in tune.METRICS
        }
        if cv_keys is None:
            cv_keys = keys
        elif set(cv_keys) != set(keys):
            raise ValueError(
                "R1 checkpoints disagree on V keys"
            )
        source = f"cv_{config_name}"
        cv_sources[source] = {
            "config": config_name,
            "label": entry["label"],
            "keys": keys,
            "y": y,
            "temperature": {
                "probs": temp_probs,
                "losses": temp_losses,
                "p_a": temp_probs[:, 0] + temp_probs[:, 1],
            },
            "ordinal": {
                "probs": ord_probs,
                "losses": ord_losses,
                "p_a": ord_probs[:, 0] + ord_probs[:, 1],
            },
            "window_detail": (
                checkpoint.get("window_detail") or []
            ),
            "T": None,
            "coefficients": (
                checkpoint["window_detail"][0][
                    "coefficients"
                ]
                if checkpoint.get("window_detail")
                else {}
            ),
            "dates": [
                str(value)
                for value in checkpoint.get("dates", [])
            ],
            "raw": checkpoint,
        }
        cv_metrics[source] = _metrics_record(
            checkpoint=checkpoint,
            normalized=cv_sources[source],
        )
        cv_flags.extend(
            _t_bound_flags(cv_metrics[source], source)
        )
    cv_base_dates = [
        str(value)
        for value in cv_sources["cv_base"]["dates"]
    ]
    ref_base = _load_json(cv_base_reference)
    ref_keys = [
        (mid, int(mi))
        for mid, mi in zip(
            ref_base["match_ids"], ref_base["map_indices"]
        )
    ]
    ref_y = np.asarray(
        [labels_outcome[key] for key in ref_keys], dtype=int
    )
    ref_binary = np.asarray(
        ref_base["losses"]["temperature"][
            "map_binary_log_loss"
        ],
        dtype=float,
    )
    ref_p_a = p_a_from_binary_loss(ref_binary, ref_y)
    base_src = cv_sources["cv_base"]
    aligned_ref = _align_by_keys(
        ref_keys,
        [ref_p_a, ref_y],
        base_src["keys"],
        "cv_base_reference",
    )
    aligned_ref_p_a = aligned_ref[0]
    max_diff = float(
        np.max(
            np.abs(
                aligned_ref_p_a
                - base_src["temperature"]["p_a"]
            )
        )
    )
    if max_diff > 1e-12:
        raise ValueError(
            "cv_base_reconstructed check failed: max |dp_A| "
            f"{max_diff}"
        )
    win_prob = np.exp(-ref_binary)
    clip_binds = int(
        np.sum(
            (win_prob <= 1e-12)
            | (win_prob >= 1.0 - 1e-12)
        )
    )
    cv_reconstructed_check = {
        "n_rows": len(ref_keys),
        "max_abs_p_a_diff": max_diff,
        "threshold": 1e-12,
        "passed": True,
        "clip_binds_count": clip_binds,
        "min_exp_neg_binary_ll": float(np.min(win_prob)),
        "max_exp_neg_binary_ll": float(np.max(win_prob)),
    }
    arm_sources_by_target: dict[str, dict] = {}
    tables_out: dict[str, dict] = {}
    for target in targets:
        target_name = str(target["name"])
        sources = _corpus_arm_sources(target, checkpoint_dir)
        arm_sources_by_target[target_name] = sources
        tables_out[target_name] = {}
        for arm_name, lam_map in sources.items():
            tables_out[target_name][arm_name] = {}
            for lam_label, normalized in lam_map.items():
                record = _metrics_record(
                    checkpoint=normalized["raw"],
                    normalized=normalized,
                )
                tables_out[target_name][arm_name][
                    lam_label
                ] = record
                cv_flags.extend(
                    _t_bound_flags(
                        record,
                        f"{target_name}_{arm_name}_{lam_label}",
                    )
                )
    f6_dir = Path(f6_checkpoint_dir)
    f6_wf_ckpt = _load_json(
        f6_dir / "walk_forward__base.json"
    )
    f6_fz_ckpt = _load_json(
        f6_dir / "frozen__base.json"
    )
    f6_sources = {
        "f6_walk_forward": _reconstruct_source_from_losses(
            f6_wf_ckpt,
            labels_outcome,
            None,
            "f6_walk_forward",
        ),
        "f6_frozen": _reconstruct_source_from_losses(
            f6_fz_ckpt,
            labels_outcome,
            None,
            "f6_frozen",
        ),
    }
    live_keys = _target_key_tuples(by_name["t26_live"])
    mawf_source = _reconstruct_source_from_losses(
        f6_wf_ckpt, labels_outcome, live_keys, "mawf_t26_live"
    )
    f6_sources["mawf_t26_live"] = mawf_source
    tables_out["t26_live"]["MA-WF"] = {
        "l2_1p0": _metrics_record(
            checkpoint=f6_wf_ckpt,
            reconstructed=mawf_source,
        )
    }
    diagnostics: dict[str, dict] = {}
    cv_match_ids = np.asarray(
        [key[0] for key in cv_sources["cv_base"]["keys"]]
    )

    def _add_diagnostic(
        source: str,
        normalized: Mapping[str, object],
        *,
        match_ids: Sequence[object],
        seed_offset: int,
        reference_p_a: np.ndarray | None,
        reference_source: str | None,
    ) -> None:
        """Compute and store all-kind diagnostics for one source.

        Args:
            source: Source name.
            normalized: Source arrays dict.
            match_ids: Per-row match ids.
            seed_offset: Bootstrap seed offset.
            reference_p_a: Optional paired reference P(A).
            reference_source: Reference source label.

        Returns:
            Nothing.

        Raises:
            ValueError: Propagated from diagnostics helpers.
        """
        block = {
            "n_rows": len(normalized["y"]),
            "n_matches": len({key[0] for key in normalized["keys"]}),
            "match_ids": [
                str(value) for value in match_ids
            ],
            "reference_source": reference_source,
        }
        for kind in ("temperature", "ordinal"):
            kind_data = normalized.get(kind)
            if kind_data is None:
                block[kind] = None
                continue
            block[kind] = _diagnostic_block(
                p_a=kind_data["p_a"],
                y=normalized["y"],
                losses=kind_data["losses"],
                match_ids=match_ids,
                draws=draws,
                seed=seed + int(seed_offset),
                reference_p_a=reference_p_a,
            )
        diagnostics[source] = block

    date_series = asof.parse_date_column(
        pd.Series(cv_base_dates)
    )
    years = date_series.dt.year.to_numpy(dtype=int)
    cutoffs = {
        int(year): asof.parse_query_date(
            tune._season_cutoff(int(year))
        )
        for year in sorted(set(years.tolist()))
    }
    early = np.zeros(len(years), dtype=bool)
    for year, cutoff in cutoffs.items():
        mask = years == year
        early |= mask & (
            date_series < cutoff
        ).to_numpy(dtype=bool)
    for source, normalized in cv_sources.items():
        lam_label = (
            LAMBDA_LABELS[1.0]
            if normalized["config"] == "base"
            else normalized["label"]
        )
        ref_name, ref_p_a_cv = _paired_reference_for(
            source_kind="cv",
            target_name="",
            arm_name="",
            lam_label=lam_label,
            arm_sources=None,
            cv_sources=cv_sources,
        )
        _add_diagnostic(
            source,
            normalized,
            match_ids=cv_match_ids,
            seed_offset=0,
            reference_p_a=ref_p_a_cv,
            reference_source=ref_name,
        )
        subsets_block = {}
        for subset_name, mask, offset in (
            ("early_season", early, 1),
            ("rest_season", ~early, 2),
        ):
            if not bool(mask.any()):
                subsets_block[subset_name] = None
                continue
            sub_match_ids = cv_match_ids[mask]
            sub_ref = (
                None
                if ref_p_a_cv is None
                else ref_p_a_cv[mask]
            )
            subsets_block[subset_name] = {
                "n_rows": int(mask.sum()),
                "n_matches": len(np.unique(sub_match_ids)),
                "temperature": _diagnostic_block(
                    p_a=normalized["temperature"]["p_a"][
                        mask
                    ],
                    y=normalized["y"][mask],
                    losses={
                        metric: values[mask]
                        for metric, values in normalized[
                            "temperature"
                        ]["losses"].items()
                    },
                    match_ids=sub_match_ids,
                    draws=draws,
                    seed=seed + offset,
                    reference_p_a=sub_ref,
                ),
                "ordinal": (
                    None
                    if normalized["ordinal"] is None
                    else _diagnostic_block(
                        p_a=normalized["ordinal"]["p_a"][
                            mask
                        ],
                        y=normalized["y"][mask],
                        losses={
                            metric: values[mask]
                            for metric, values in normalized[
                                "ordinal"
                            ]["losses"].items()
                        },
                        match_ids=sub_match_ids,
                        draws=draws,
                        seed=seed + offset,
                        reference_p_a=None,
                    )
                ),
            }
        diagnostics[source]["subsets"] = subsets_block
    for target in targets:
        target_name = str(target["name"])
        sources = arm_sources_by_target[target_name]
        keys = _target_key_tuples(target)
        match_ids = np.asarray([key[0] for key in keys])
        offset = TARGET_SEED_OFFSETS[target_name]
        for arm_name, lam_map in sources.items():
            for lam_label, normalized in lam_map.items():
                ref_name, ref_p_a_t = _paired_reference_for(
                    source_kind="target",
                    target_name=target_name,
                    arm_name=arm_name,
                    lam_label=lam_label,
                    arm_sources=sources,
                    cv_sources=None,
                )
                source = (
                    f"{target_name}_{arm_name}_{lam_label}"
                )
                _add_diagnostic(
                    source,
                    normalized,
                    match_ids=match_ids,
                    seed_offset=offset,
                    reference_p_a=ref_p_a_t,
                    reference_source=ref_name,
                )
    for source in ("f6_walk_forward", "f6_frozen"):
        normalized = f6_sources[source]
        match_ids = np.asarray(
            [key[0] for key in normalized["keys"]]
        )
        _add_diagnostic(
            source,
            normalized,
            match_ids=match_ids,
            seed_offset=TARGET_SEED_OFFSETS[source],
            reference_p_a=None,
            reference_source=None,
        )
    mawf_match_ids = np.asarray(
        [key[0] for key in mawf_source["keys"]]
    )
    _add_diagnostic(
        "mawf_t26_live",
        mawf_source,
        match_ids=mawf_match_ids,
        seed_offset=TARGET_SEED_OFFSETS["mawf_t26_live"],
        reference_p_a=None,
        reference_source=None,
    )
    live_w = arm_sources_by_target["t26_live"]["W"][
        LAMBDA_LABELS[1.0]
    ]
    late_w = arm_sources_by_target["t25_late"]["W"][
        LAMBDA_LABELS[1.0]
    ]
    pooled_rows = {
        "keys": list(live_w["keys"]) + list(late_w["keys"]),
        "y": np.concatenate([live_w["y"], late_w["y"]]),
        "temperature": {
            "p_a": np.concatenate(
                [
                    live_w["temperature"]["p_a"],
                    late_w["temperature"]["p_a"],
                ]
            ),
            "losses": {
                metric: np.concatenate(
                    [
                        live_w["temperature"]["losses"][
                            metric
                        ],
                        late_w["temperature"]["losses"][
                            metric
                        ],
                    ]
                )
                for metric in tune.METRICS
            },
        },
        "ordinal": None,
    }
    pooled_match_ids = np.asarray(
        [key[0] for key in pooled_rows["keys"]]
    )
    _add_diagnostic(
        "live_like_pooled",
        pooled_rows,
        match_ids=pooled_match_ids,
        seed_offset=TARGET_SEED_OFFSETS["live_like_pooled"],
        reference_p_a=None,
        reference_source=None,
    )
    diagnoses = {
        source: _diagnose_block(
            source=source,
            block=diagnostics[source]["temperature"],
        )
        for source in DIAGNOSIS_SOURCES
    }
    comparisons: dict[str, dict] = {}
    draw_match_ids = {}
    for target_name in TARGET_ORDER:
        draw_match_ids[target_name] = np.asarray(
            [
                key[0]
                for key in _target_key_tuples(
                    by_name[target_name]
                )
            ]
        )
    late_keys = _target_key_tuples(by_name["t25_late"])
    kick_keys = _target_key_tuples(by_name["t25_kickoff"])
    if {k[0] for k in late_keys} & {
        k[0] for k in kick_keys
    }:
        raise ValueError("pooled_2025 match sets overlap")
    pooled_keys = late_keys + kick_keys
    draw_match_ids["pooled_2025"] = np.asarray(
        [key[0] for key in pooled_keys]
    )
    draw_cache = _DrawCache(draws, seed, draw_match_ids)
    for target_name in TARGET_ORDER:
        sources = arm_sources_by_target[target_name]
        offset = TARGET_SEED_OFFSETS[target_name]
        draws_tuple = draw_cache.get(target_name, offset)
        comparisons[target_name] = {}
        for lam_label in [
            LAMBDA_LABELS[value] for value in LAMBDA_VALUES
        ]:
            ref_w = sources["W"][lam_label]
            entry = {}
            for arm_name in ("MR", "MA"):
                cand = sources[arm_name][lam_label]
                entry[f"{arm_name}_minus_W"] = _paired_delta(
                    cand["temperature"]["losses"][
                        "map_log_loss"
                    ],
                    ref_w["temperature"]["losses"][
                        "map_log_loss"
                    ],
                    draws_tuple,
                )
            entry["MA_minus_MR"] = _paired_delta(
                sources["MA"][lam_label]["temperature"][
                    "losses"
                ]["map_log_loss"],
                sources["MR"][lam_label]["temperature"][
                    "losses"
                ]["map_log_loss"],
                draws_tuple,
            )
            if target_name == "t26_live":
                w0 = sources["W0"][lam_label]
                entry["W0_minus_W"] = _paired_delta(
                    w0["temperature"]["losses"][
                        "map_log_loss"
                    ],
                    ref_w["temperature"]["losses"][
                        "map_log_loss"
                    ],
                    draws_tuple,
                )
                for arm_name in ("MR", "MA"):
                    cand = sources[arm_name][lam_label]
                    entry[f"{arm_name}_minus_W0"] = (
                        _paired_delta(
                            cand["temperature"]["losses"][
                                "map_log_loss"
                            ],
                            w0["temperature"]["losses"][
                                "map_log_loss"
                            ],
                            draws_tuple,
                        )
                    )
            comparisons[target_name][lam_label] = entry
    pooled_sources = {}
    for arm_name in ("W", "MR", "MA"):
        late = arm_sources_by_target["t25_late"][arm_name]
        kick = arm_sources_by_target["t25_kickoff"][arm_name]
        pooled_sources[arm_name] = {}
        for lam_label in [
            LAMBDA_LABELS[value] for value in LAMBDA_VALUES
        ]:
            pooled_sources[arm_name][
                lam_label
            ] = np.concatenate(
                [
                    late[lam_label]["temperature"]["losses"][
                        "map_log_loss"
                    ],
                    kick[lam_label]["temperature"]["losses"][
                        "map_log_loss"
                    ],
                ]
            )
    pooled_draws = draw_cache.get(
        "pooled_2025",
        TARGET_SEED_OFFSETS["pooled_2025"],
    )
    comparisons["pooled_2025"] = {}
    for lam_label in [
        LAMBDA_LABELS[value] for value in LAMBDA_VALUES
    ]:
        ref_w = pooled_sources["W"][lam_label]
        entry = {}
        for arm_name in ("MR", "MA"):
            entry[f"{arm_name}_minus_W"] = _paired_delta(
                pooled_sources[arm_name][lam_label],
                ref_w,
                pooled_draws,
            )
        entry["MA_minus_MR"] = _paired_delta(
            pooled_sources["MA"][lam_label],
            pooled_sources["MR"][lam_label],
            pooled_draws,
        )
        comparisons["pooled_2025"][lam_label] = entry
    live_draws = draw_cache.get(
        "t26_live", TARGET_SEED_OFFSETS["t26_live"]
    )
    comparisons["t26_live"][LAMBDA_LABELS[1.0]][
        "MA-WF_minus_W"
    ] = _paired_delta(
        mawf_source["temperature"]["losses"]["map_log_loss"],
        live_w["temperature"]["losses"]["map_log_loss"],
        live_draws,
    )
    r1_family = r1["families"]["l2_lambda"]
    chosen = r1_family["chosen"]
    chosen_config = str(chosen["config"])
    chosen_label = str(chosen["label"])
    lambda_value_by_config = {"base": 1.0}
    for entry in cv_configs:
        if entry["config"] == "base":
            continue
        lambda_value_by_config[str(entry["config"])] = float(
            entry["params"]["l2_lambda"]
        )
    chosen_lambda = lambda_value_by_config.get(
        chosen_config, 1.0
    )
    chosen_source = f"cv_{chosen_config}"
    chosen_temp = diagnostics[chosen_source]["temperature"]
    base_temp = diagnostics["cv_base"]["temperature"]
    t25_w_star = arm_sources_by_target["t25_late"]["W"][
        LAMBDA_LABELS[chosen_lambda]
    ]
    t25_w_one = arm_sources_by_target["t25_late"]["W"][
        LAMBDA_LABELS[1.0]
    ]
    t26_w_star = arm_sources_by_target["t26_live"]["W"][
        LAMBDA_LABELS[chosen_lambda]
    ]
    t26_w_one = arm_sources_by_target["t26_live"]["W"][
        LAMBDA_LABELS[1.0]
    ]
    transfer_late = float(
        np.mean(
            t25_w_star["temperature"]["losses"][
                "map_log_loss"
            ]
        )
        - np.mean(
            t25_w_one["temperature"]["losses"][
                "map_log_loss"
            ]
        )
    )
    transfer_live = float(
        np.mean(
            t26_w_star["temperature"]["losses"][
                "map_log_loss"
            ]
        )
        - np.mean(
            t26_w_one["temperature"]["losses"][
                "map_log_loss"
            ]
        )
    )
    lambda_decision = decide_lambda(
        chosen_config=chosen_config,
        slope_ci=chosen_temp["bootstrap"]["slope"],
        sharpness_candidate=chosen_temp["bootstrap"][
            "sharpness"
        ]["point"],
        sharpness_base=base_temp["bootstrap"][
            "sharpness"
        ]["point"],
        transfer_t25_late=transfer_late,
        transfer_t26_live=transfer_live,
    )
    lambda_decision["chosen_label"] = chosen_label
    lambda_decision["chosen_lambda"] = chosen_lambda
    lambda_decision["chosen_supported_by_cv"] = bool(
        chosen.get("supported_by_cv")
    )
    ma_vs_w_late = comparisons["t25_late"][
        LAMBDA_LABELS[1.0]
    ]["MA_minus_W"]
    ma_vs_w_live = comparisons["t26_live"][
        LAMBDA_LABELS[1.0]
    ]["MA_minus_W"]
    ma_late_temp = diagnostics["t25_late_MA_l2_1p0"][
        "temperature"
    ]
    w_late_temp = diagnostics["t25_late_W_l2_1p0"][
        "temperature"
    ]
    corpus_decision = decide_corpus(
        ma_minus_w_point=float(ma_vs_w_late["point"]),
        ma_minus_w_se=float(ma_vs_w_late["se"]),
        ma_slope_ci=ma_late_temp["bootstrap"]["slope"],
        sharpness_ma=ma_late_temp["bootstrap"]["sharpness"][
            "point"
        ],
        sharpness_w=w_late_temp["bootstrap"]["sharpness"][
            "point"
        ],
        t26_live_ma_minus_w_point=float(
            ma_vs_w_live["point"]
        ),
    )
    combined = None
    if chosen_lambda != 1.0 or chosen_config != "base":
        combined = {}
        lam_star_label = LAMBDA_LABELS[chosen_lambda]
        for target in targets:
            target_name = str(target["name"])
            sources = arm_sources_by_target[target_name]
            ma_star = sources["MA"][lam_star_label]
            w_one = sources["W"][LAMBDA_LABELS[1.0]]
            combined[target_name] = _paired_delta(
                ma_star["temperature"]["losses"][
                    "map_log_loss"
                ],
                w_one["temperature"]["losses"][
                    "map_log_loss"
                ],
                draw_cache.get(
                    target_name,
                    TARGET_SEED_OFFSETS[target_name],
                ),
            )
    lambda_verdict = lambda_decision["verdict"]
    corpus_verdict = corpus_decision["verdict"]
    if corpus_verdict == "would_adopt_world_multi_corpus":
        if lambda_verdict in (
            "would_adopt_on_world",
            "world_multi_only",
        ):
            overall = "world_multi corpus at λ*"
        else:
            overall = "world_multi corpus at λ=1"
    elif lambda_verdict == "would_adopt_on_world":
        overall = "λ* on world"
    else:
        overall = "BASE (no change)"
    pooled_diag = diagnoses["live_like_pooled"]["diagnosis"]
    cv_diag = diagnoses["cv_base"]["diagnosis"]
    headline = diagnosis_headline(pooled_diag, cv_diag)
    targets_out = {}
    for target in targets:
        name = str(target["name"])
        arms_out = {}
        for arm_name, arm in target["arms"].items():
            arms_out[arm_name] = {
                "kind": arm["kind"],
                "corpus_key": arm["corpus_key"],
                "corpus_cutoff": arm["corpus_cutoff"],
                "n_train_rows": arm["n_train_rows"],
                "n_train_match_ids": arm[
                    "n_train_match_ids"
                ],
                "n_target_rows": target["n_target_rows"],
                "dropped_train_matches": arm[
                    "dropped_train_matches"
                ],
                "dropped_train_rows": arm[
                    "dropped_train_rows"
                ],
                "non_target_after_boundary_matches": arm[
                    "non_target_after_boundary_matches"
                ],
                "non_target_after_boundary_rows": arm[
                    "non_target_after_boundary_rows"
                ],
            }
        targets_out[name] = {
            "name": name,
            "status": target["status"],
            "boundary": target["boundary"],
            "end": target["end"],
            "n_target_rows": target["n_target_rows"],
            "n_target_matches": target["n_target_matches"],
            "target_keys": [
                [key[0], int(key[1])]
                for key in target["target_keys"]
            ],
            "target_outcome_ordinal": list(
                target["target_outcome_ordinal"]
            ),
            "arms": arms_out,
        }
    report = {
        "schema_version": SCHEMA_VERSION,
        "git_head": str(git_head),
        "inputs": inputs_sha,
        "protocol": {
            "bootstrap_draws": draws,
            "seed": seed,
            "seed_offsets": dict(TARGET_SEED_OFFSETS),
            "ece_bins": ECE_BINS,
            "sharpness_threshold": SHARPNESS_THRESHOLD,
            "t_grid_bounds": [T_GRID_LOW, T_GRID_HIGH],
            "lambda_values": list(LAMBDA_VALUES),
            "lambda_labels": {
                str(key): value
                for key, value in LAMBDA_LABELS.items()
            },
            "lambda_forms": {
                str(key): value
                for key, value in LAMBDA_FORM_NAMES.items()
            },
            "diagnosis_rule": (
                "too_flat if slope CI low > 1; over_sharp if slope "
                "CI high < 1; else consistent_with_calibrated"
            ),
            "adoption_rule": (
                "A1 lambda* != BASE; A2 slope CI contains 1; A3 "
                "sharper; A4 W transfer <= 0 on t25_late and "
                "t26_live. B1 -Delta_MA-W > SE on t25_late; B2 MA "
                "slope CI contains 1; B3 sharper; B4 t26_live "
                "MA-W <= 0."
            ),
            "cv_report": {
                "path": str(cv_report),
                "sha256": _sha256_file(Path(cv_report)),
            },
            "cv_base_reference": {
                "path": str(cv_base_reference),
                "sha256": _sha256_file(
                    Path(cv_base_reference)
                ),
            },
            "f6_checkpoint_dir": str(f6_checkpoint_dir),
        },
        "targets": targets_out,
        "arms": tables_out,
        "tables": tables_out,
        "diagnostics": {
            source: _sanitize_json(block)
            for source, block in diagnostics.items()
        },
        "diagnoses": diagnoses,
        "diagnosis_headline": headline,
        "comparisons": comparisons,
        "cv": {
            "lambda_curve": r1_family["curve"],
            "raw_argmin": r1_family["raw_argmin"],
            "chosen": r1_family["chosen"],
            "rule": r1_family["rule"],
            "cv_base_reconstructed_check": (
                cv_reconstructed_check
            ),
            "cv_metrics": cv_metrics,
            "t_grid_bound_flags": cv_flags,
        },
        "decision": {
            "lambda": lambda_decision,
            "corpus": corpus_decision,
            "combined_MA_lambda_star_minus_W_lambda1": (
                combined
            ),
            "overall_recommendation": overall,
            "diagnosis": diagnoses,
            "diagnosis_headline": headline,
            "live_model_unchanged": True,
        },
        "caveats": dict(STUDY_CAVEATS),
        "total_runtime_seconds": float(
            time.perf_counter() - started
        ),
    }
    safe_report = _sanitize_json(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(safe_report, indent=2, sort_keys=True) + "\n"
    )
    logger.info(
        "model-scale study report written to %s (%.1fs)",
        report_path,
        float(report["total_runtime_seconds"]),
    )
    logger.info(
        "lambda verdict=%s corpus verdict=%s overall=%s",
        lambda_decision["verdict"],
        corpus_decision["verdict"],
        overall,
    )
    return 0


def parse_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse the model-scale study command line.

    Args:
        argv: Argument list; ``None`` uses ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``command`` (``arms`` or
        ``report``) and the command-specific flags.

    Raises:
        SystemExit: On invalid arguments (argparse behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "M56 model-scale / flatness study: corpus arms and R2 "
            "report."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)
    arms_parser = sub.add_parser("arms")
    arms_parser.add_argument(
        "--gate-only", action="store_true", default=False
    )
    arms_parser.add_argument("--output-dir", default="data")
    arms_parser.add_argument("--report-path", default=None)
    report_parser = sub.add_parser("report")
    report_parser.add_argument("--output-dir", default="data")
    report_parser.add_argument("--report-path", default=None)
    report_parser.add_argument("--cv-report", required=True)
    report_parser.add_argument(
        "--cv-base-reference", required=True
    )
    report_parser.add_argument(
        "--f6-checkpoint-dir", required=True
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the model-scale study arms or report command.

    Args:
        argv: Argument list; ``None`` uses ``sys.argv[1:]``.

    Returns:
        ``0`` on success.

    Raises:
        ValueError: On invalid report paths, G-W failure or report
            assembly failure.
        FileNotFoundError / KeyError: Propagated from inputs.
    """
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s %(levelname)s %(name)s: %(message)s"
        ),
    )
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    report_path = resolve_report_path(
        args.report_path, output_dir
    )
    if args.command == "arms":
        return run_arms(
            output_dir,
            report_path,
            gate_only=bool(args.gate_only),
        )
    return run_report(
        output_dir,
        report_path,
        cv_report=Path(args.cv_report),
        cv_base_reference=Path(args.cv_base_reference),
        f6_checkpoint_dir=Path(args.f6_checkpoint_dir),
    )


if __name__ == "__main__":
    raise SystemExit(main())
