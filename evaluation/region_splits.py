"""Expanding-window region-split evaluation harness (roadmap M49).

Pure, I/O-free evaluation logic for scoring model configurations on a
2026-style multi-region corpus. The driver
``drivers/evaluate_region_splits.py`` handles table loading, row
assembly, config presets, the CLI and writing the JSON report.

Design summary (D1-D10 of the M49 plan):

- **D1 placement.** This module lives in ``evaluation/`` and imports
  only downward: ``models._shared``, ``models.ordinal_logit``,
  ``models.temperature_scaling`` and the ``utils`` leaf modules
  ``asof``, ``scoring``, ``series_paths`` and ``splits``. No driver,
  no sibling ``evaluation`` module, no I/O.
- **D2 held-out design.** Expanding weekly windows
  ``[eval_start + k*refit_days, eval_start + (k+1)*refit_days)``. A
  window's model is fitted on every labelled map of matches dated
  strictly before the window start (the ``--train-before`` split).
  Empty weeks are skipped.
- **D3 one feature matrix per config.** ``ModelConfig.feature_fn`` is
  called exactly once over all feature rows and every window's fit,
  OOF folds and predictions index into that matrix.
  **As-of contract:** ``feature_fn`` must be strictly as-of — row
  ``i`` may depend only on data dated before row ``i``'s own date,
  never on which rows are in the training set. Under that contract a
  single matrix reused by every window and every OOF fold is exact.
- **D4 map-level fit and arms.** Per window: an unweighted
  ``ordinal_logit.fit`` on the window's training maps, then an
  out-of-fold temperature re-implemented on the precomputed matrix
  with the exact fold logic of
  ``drivers.training_data.assemble_out_of_fold_eta_rows`` (the OOF
  loop is duplicated here because ``evaluation/`` may not import
  ``drivers/``). Two probability kinds are reported: ``ordinal`` and
  ``temperature`` (the production arm and the decision-rule arm).
- **D5 series level.** Known-veto series only: the valid veto
  sequence's pick maps in step order followed by the decider; played
  map names must be its prefix and the sequence length must equal
  ``best_of``. Series probabilities come from
  ``utils.series_paths.series_probabilities_in_order`` over per-map
  ``p_A = P0 + P1``. This reduced form is deliberately optimistic
  (the real maps are known) and is not the full production chain.
- **D6 splits.** Every row carries ``event_kind`` (``"international"``
  or ``"league"``) and ``pair_kind`` (``"cross"`` or ``"same"``).
  Subsets are ``all``, ``within_region``, ``cross_region``,
  ``international``, ``international_same`` and ``event:<name>``.
- **D7 prior-SD decision rule.** Pre-registered rule implemented in
  :func:`decide_prior_sd`; see that function's docstring.
- **D8 lambda diagnostic.** Reported only; this module knows nothing
  of lambda beyond the ``l2_lambda`` passed in ``ModelConfig``.
- **D9 metric definitions.** RPS and four-way log loss come from
  ``utils.scoring``; binary map-winner log loss/accuracy, favourite
  reliability, ECE and the doubled-data calibration slope are defined
  here. Empty subsets yield zero counts and ``None`` metrics.
- **D10 bootstrap.** Paired, match-level percentile bootstrap with
  common random numbers across comparisons and metrics in each
  ``(subset, level)`` cell.
- **D11 M48c additions.** Additive, opt-in knobs: per-feature L2
  penalty weights threaded into ``ordinal_logit.fit``
  (``ModelConfig.l2_penalty_weights``), and a shrunk cross-region
  temperature ``T_c`` fitted on the OOF cross rows
  (``ModelConfig.cross_temperature_prior_sd``) that
  :func:`predict_rows` applies to cross rows via
  ``temperature_scaling.select_temperature``. With both left at their
  defaults the code path is exactly the pre-M48c one.
- **D12 M50b additions.** Additive
  :func:`run_rolling_alternative_arm` scores the two non-ordinal
  Stage 2 arms (``ALTERNATIVE_ARMS``: ``multinomial`` and ``binary``)
  over the same expanding windows, with the exact window masks of
  :func:`run_rolling_evaluation`. Binary predictions are encoded as a
  placeholder four-way vector ``(p_A, 0.0, 1 - p_A, 0.0)`` so the
  existing map and series metric helpers work unchanged; the driver
  nulls the four-way metrics. With the old API untouched the pre-M50b
  code path is unchanged.

Duplication notes: the OOF fold loop and the small metric/bootstrap
helpers are local reimplementations of logic that also exists in
``drivers/training_data.py`` (which cannot be imported here) or in
``drivers/evaluate_cross_region.py`` (a driver, also off-limits).
Keep their semantics in sync with those callers.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from models import (
    _shared,
    binary_logit,
    multinomial_logit,
    ordinal_logit,
    temperature_scaling,
)
from utils import asof, scoring, series_paths, splits

# Named subsets every metric table reports (D6). ``event:<name>`` is
# accepted by ``subset_mask`` in addition to these constant names.
SUBSETS = (
    "all",
    "within_region",
    "cross_region",
    "international",
    "international_same",
)

# Subsets the paired bootstrap covers (D10). Their position in this
# tuple is the RNG seed offset.
BOOTSTRAP_SUBSETS = (
    "all",
    "within_region",
    "cross_region",
    "international",
)

# Fixed column order for the per-map feature row table.
FEATURE_ROW_COLUMNS = (
    "match_id",
    "map_index",
    "date",
    "team1_id",
    "team2_id",
    "map_name",
    "outcome_ordinal",
    "is_played",
    "event_name",
    "event_kind",
    "pair_kind",
)

# Fixed column order for the per-match known-veto series table.
SERIES_ROW_COLUMNS = (
    "match_id",
    "date",
    "best_of",
    "true_index",
    "event_name",
    "event_kind",
    "pair_kind",
)

# Default evaluation-window geometry (D2).
DEFAULT_EVAL_START = "2026-04-13"
DEFAULT_REFIT_DAYS = 7

# The two reported probability kinds (D4).
PROB_KINDS = ("ordinal", "temperature")

# The non-ordinal Stage 2 arms scored by run_rolling_alternative_arm
# (D12).
ALTERNATIVE_ARMS = ("multinomial", "binary")

# Fixed column order for the predictions table returned by
# ``run_rolling_evaluation``.
PREDICTION_COLUMNS = (
    "match_id",
    "map_index",
    "is_played",
    "window_index",
    "ord_p0",
    "ord_p1",
    "ord_p2",
    "ord_p3",
    "tmp_p0",
    "tmp_p1",
    "tmp_p2",
    "tmp_p3",
)

# Probability clip for the binary log loss (D9).
_BINARY_CLIP_EPS = 1e-12

# Input clip for the calibration-slope logit (D9).
_SLOPE_CLIP_EPS = 1e-6

# Newton iteration cap and step tolerance for the calibration slope.
_SLOPE_MAX_ITER = 50
_SLOPE_STEP_TOL = 1e-10
_SLOPE_MAX_ABS = 100.0

# Tie tolerance for the prior-SD argmin (D7).
_SD_TIE_TOL = 1e-12


@dataclass(frozen=True)
class ModelConfig:
    """One named model configuration scored by the harness.

    Args:
        name: Unique config name used as its report key and in
            bootstrap comparison labels (e.g. ``"sd50"``).
        feature_fn: Callable mapping the feature-row table to an
            ``(n, p)`` float design matrix. Contract (D3): it must be
            strictly as-of — row ``i`` may depend only on data dated
            before row ``i``'s own date, never on the training set.
        l2_lambda: L2 regularization strength passed to
            ``models.ordinal_logit.fit`` for every window and fold.
        meta: JSON-serializable metadata recorded in the report.
        feature_names: Optional feature-name tuple for an extended
            feature set; ``None`` means
            ``models._shared.FEATURE_NAMES`` (the 13-column default).
        l2_penalty_weights: Optional per-feature L2 penalty weights
            (M48c), a tuple of one weight per feature column passed as
            ``penalty_weights`` to every window/fold fit; ``None``
            keeps the uniform penalty.
        cross_temperature_prior_sd: Optional prior SD (M48c) for the
            shrunk cross-region temperature ``T_c``; ``None`` disables
            the cross temperature entirely (the pre-M48c path).
        half_life_days: Optional exponential-decay half-life in days
            for row sample weights (M43.5a re-tune, task 147);
            ``None`` keeps the unweighted fit path unchanged.

    Attributes:
        name: The config name.
        feature_fn: The as-of feature builder.
        l2_lambda: The L2 strength.
        meta: The metadata mapping.
        feature_names: The optional extended feature-name tuple.
        l2_penalty_weights: The optional per-feature L2 weights.
        cross_temperature_prior_sd: The optional cross-temperature
            prior SD.
        half_life_days: The optional decay half-life in days.

    Returns:
        Nothing (a frozen dataclass instance constructed by callers).

    Raises:
        Nothing (a frozen dataclass with no validation).
    """

    name: str
    feature_fn: Callable[[pd.DataFrame], np.ndarray]
    l2_lambda: float = 1.0
    meta: Mapping[str, object] = field(default_factory=dict)
    feature_names: tuple[str, ...] | None = None
    l2_penalty_weights: tuple[float, ...] | None = None
    cross_temperature_prior_sd: float | None = None
    half_life_days: float | None = None


@dataclass(frozen=True)
class EvalWindow:
    """One expanding-window evaluation week.

    Args:
        index: Sequential zero-based index among the kept windows.
        start: Inclusive window start timestamp (window start).
        end: Exclusive window end timestamp.
        n_train_matches: Number of matches dated strictly before
            ``start``.
        n_eval_matches: Number of matches dated in ``[start, end)``.

    Attributes:
        index: Sequential zero-based window index.
        start: Inclusive start timestamp.
        end: Exclusive end timestamp.
        n_train_matches: Training-match count at the window start.
        n_eval_matches: Evaluation-match count in the window.

    Raises:
        Nothing (a frozen dataclass with no validation).
    """

    index: int
    start: pd.Timestamp
    end: pd.Timestamp
    n_train_matches: int
    n_eval_matches: int


@dataclass(frozen=True)
class WindowFit:
    """The fitted map model and OOF temperature for one window.

    Args:
        model: The final ordinal-logit model fitted on all training
            maps of the window.
        temperature: The OOF temperature fitted on the window's
            training matches.
        calibration_nll_at_t1: OOF NLL at ``T = 1``.
        calibration_nll_at_t_star: OOF NLL at the fitted ``T``.
        oof_coverage: The coverage dict from
            ``utils.splits.assemble_out_of_fold_predictions``.
        cross_temperature: The fitted cross-region temperature
            ``T_c`` (M48c), or ``None`` when no cross temperature was
            fitted.
        cross_fit: The ``fit_cross_temperature`` result dict plus a
            ``"by_prior_sd"`` sensitivity mapping (M48c), or ``None``.
        n_calibration: Number of assembled OOF rows the temperature was
            fit on (P35b artifact metadata), or ``None``.
        t_grid_min: Lower temperature grid bound from the OOF
            temperature fit (``0.05``), or ``None``.
        t_grid_max: Upper temperature grid bound from the OOF
            temperature fit (``20.0``), or ``None``.

    Attributes:
        model: The fitted ``OrdinalLogitModel``.
        temperature: The fitted temperature scalar.
        calibration_nll_at_t1: OOF NLL at ``T = 1``.
        calibration_nll_at_t_star: OOF NLL at ``T = T*``.
        oof_coverage: OOF coverage metadata.
        cross_temperature: The fitted cross temperature or ``None``.
        cross_fit: The cross-temperature fit metadata or ``None``.
        n_calibration: The OOF calibration row count or ``None``.
        t_grid_min: The lower temperature grid bound or ``None``.
        t_grid_max: The upper temperature grid bound or ``None``.

    Raises:
        Nothing (a frozen dataclass with no validation).
    """

    model: ordinal_logit.OrdinalLogitModel
    temperature: float
    calibration_nll_at_t1: float
    calibration_nll_at_t_star: float
    oof_coverage: dict
    cross_temperature: float | None = None
    cross_fit: Mapping[str, object] | None = None
    n_calibration: int | None = None
    t_grid_min: float | None = None
    t_grid_max: float | None = None


def tag_pair_kind(
    team1_ids: Sequence[object],
    team2_ids: Sequence[object],
    team_regions: Mapping[object, str],
) -> list[str]:
    """Tag each team pair ``"cross"`` or ``"same"`` by league region.

    A pair is ``"cross"`` only when both team ids have a known region
    in ``team_regions`` and those regions differ (D6). A missing
    region on either side (or an equal pair of regions) is ``"same"``.

    Args:
        team1_ids: Sequence of side-A team ids, one per row.
        team2_ids: Sequence of side-B team ids, same length as
            ``team1_ids``.
        team_regions: Mapping from team id to its league region string.

    Returns:
        A list of ``"cross"``/``"same"`` strings, one per input pair,
        in input order.

    Raises:
        ValueError: If ``team1_ids`` and ``team2_ids`` have different
            lengths.
    """
    ids1 = list(team1_ids)
    ids2 = list(team2_ids)
    if len(ids1) != len(ids2):
        raise ValueError(
            f"team1_ids has {len(ids1)} entries but team2_ids has "
            f"{len(ids2)}"
        )
    tags: list[str] = []
    for team1, team2 in zip(ids1, ids2):
        region1 = team_regions.get(team1)
        region2 = team_regions.get(team2)
        if (
            region1 is not None
            and region2 is not None
            and region1 != region2
        ):
            tags.append("cross")
        else:
            tags.append("same")
    return tags


def subset_mask(frame: pd.DataFrame, subset: str) -> np.ndarray:
    """Return the boolean row mask for one named subset (D6).

    Supports the five constant names in :data:`SUBSETS` (``within``
    region is ``event_kind == "league"``; ``cross_region`` is
    ``pair_kind == "cross"``; ``international_same`` is international
    and same-region) plus the ``event:<event_name>`` prefix, which
    selects that event's rows.

    Args:
        frame: A row table carrying ``event_kind``, ``pair_kind`` and
            (for ``event:`` subsets) ``event_name`` columns.
        subset: One of :data:`SUBSETS` or ``"event:<name>"``.

    Returns:
        A boolean numpy array aligned to ``frame``'s rows.

    Raises:
        ValueError: If ``subset`` is not a known subset name.
        KeyError: If a column the subset needs is missing (propagated
            from pandas column access).
    """
    if subset == "all":
        return np.ones(len(frame), dtype=bool)
    if subset == "within_region":
        return frame["event_kind"].to_numpy() == "league"
    if subset == "cross_region":
        return frame["pair_kind"].to_numpy() == "cross"
    if subset == "international":
        return frame["event_kind"].to_numpy() == "international"
    if subset == "international_same":
        return (frame["event_kind"].to_numpy() == "international") & (
            frame["pair_kind"].to_numpy() == "same"
        )
    if subset.startswith("event:"):
        event_name = subset[len("event:") :]
        return frame["event_name"].to_numpy() == event_name
    raise ValueError(f"unknown subset {subset!r}")


def build_windows(
    match_dates: pd.DataFrame,
    eval_start: str,
    refit_days: int,
    eval_end: str | None = None,
) -> list[EvalWindow]:
    """Build the expanding weekly evaluation windows (D2).

    Generates ``[eval_start + k*refit_days, eval_start +
    (k+1)*refit_days)`` for ``k = 0, 1, ...`` while the window start
    is not past the last match date, clamps the end to ``eval_end``
    when given, and drops windows with zero evaluation matches. Kept
    windows are re-indexed sequentially from zero.

    Args:
        match_dates: Table with ``match_id`` and ``date`` columns (one
            row per match) used to count train and eval matches.
        eval_start: Inclusive first-window start date string.
        refit_days: Window length in days; must be at least 1.
        eval_end: Optional exclusive upper bound date string on the
            windows; rows dated at or after it are never evaluated.

    Returns:
        List of :class:`EvalWindow`, ascending by start date.

    Raises:
        ValueError: If ``refit_days < 1``; if ``match_dates`` has no
            rows; if no window has any evaluation matches; if a kept
            window has fewer than
            ``utils.splits.MIN_TRAIN_MATCHES`` training matches; or if
            the dates or bounds are unparseable/null (propagated from
            ``utils.asof``).
        KeyError: If ``match_dates`` lacks ``match_id`` or ``date``.
    """
    if int(refit_days) < 1:
        raise ValueError(f"refit_days must be >= 1, got {refit_days}")
    parsed_dates = asof.parse_date_column(match_dates["date"])
    if len(parsed_dates) == 0:
        raise ValueError(
            "cannot build evaluation windows from an empty match table"
        )
    start_ts = asof.parse_query_date(eval_start)
    end_bound = (
        asof.parse_query_date(eval_end)
        if eval_end is not None
        else None
    )
    last_date = parsed_dates.max()
    windows: list[EvalWindow] = []
    k = 0
    while True:
        window_start = start_ts + pd.Timedelta(days=k * int(refit_days))
        if end_bound is not None and window_start >= end_bound:
            break
        if window_start > last_date:
            break
        window_end = window_start + pd.Timedelta(days=int(refit_days))
        if end_bound is not None and window_end > end_bound:
            window_end = end_bound
        train_count = int((parsed_dates < window_start).sum())
        eval_count = int(
            (
                (parsed_dates >= window_start)
                & (parsed_dates < window_end)
            ).sum()
        )
        if eval_count > 0:
            windows.append(
                EvalWindow(
                    index=len(windows),
                    start=window_start,
                    end=window_end,
                    n_train_matches=train_count,
                    n_eval_matches=eval_count,
                )
            )
        k += 1
    if not windows:
        raise ValueError(
            f"no evaluation windows with any matches from eval_start="
            f"{eval_start!r} (refit_days={refit_days})"
        )
    for window in windows:
        if window.n_train_matches < splits.MIN_TRAIN_MATCHES:
            raise ValueError(
                f"window starting {window.start} has only "
                f"{window.n_train_matches} training matches (minimum "
                f"{splits.MIN_TRAIN_MATCHES})"
            )
    return windows


def _decay_weights_for_rows(
    dates_subset, half_life_days: float
) -> np.ndarray:
    """Compute decay weights using a subset's own latest date.

    Args:
        dates_subset: The training rows' ISO-8601 date strings, aligned
            to the rows being weighted.
        half_life_days: The decay half-life in days (positive finite
            or ``math.inf``; validated by
            ``models._shared.decay_weights``).

    Returns:
        A mean-1-normalised per-row weight array from
        ``models._shared.decay_weights``.

    Raises:
        ValueError: If ``dates_subset`` is empty, any date is
            null/unparseable, or ``half_life_days`` is invalid
            (propagated from ``utils.asof.parse_date_column`` /
            ``models._shared.decay_weights``).
    """
    if len(dates_subset) == 0:
        raise ValueError(
            "decay weights require at least one training row"
        )
    parsed = asof.parse_date_column(pd.Series(dates_subset))
    ref_date = parsed.max()
    return _shared.decay_weights(
        dates_subset, ref_date, half_life_days
    )


def fit_window(
    X: np.ndarray,
    y: np.ndarray,
    row_match_ids: Sequence[object],
    train_mask: np.ndarray,
    train_matches_df: pd.DataFrame,
    l2_lambda: float,
    n_folds: int = splits.DEFAULT_N_FOLDS,
    min_fold_block: int = splits.MIN_FOLD_BLOCK_MATCHES,
    feature_names: tuple[str, ...] | None = None,
    penalty_weights: np.ndarray | None = None,
    row_is_cross: np.ndarray | None = None,
    cross_temperature_prior_sd: float | None = None,
    *,
    row_dates=None,
    half_life_days: float | None = None,
) -> WindowFit:
    """Fit one window's model and its out-of-fold temperature (D4).

    Reads only the rows of ``X``/``y``/``row_match_ids`` where
    ``train_mask`` is true (never arithmetic on rows outside the
    mask), fits the final unweighted ``ordinal_logit.fit`` on those
    training rows, then re-runs the walk-forward OOF loop on the same
    precomputed matrix: ``utils.splits.walk_forward_folds`` over
    ``train_matches_df``, a fold model per fold, per-row ``eta`` from
    the fold model's own standardizer and coefficients (with that
    fold model's own thresholds), the
    ``utils.splits.assemble_out_of_fold_predictions`` leak check, and
    ``temperature_scaling.fit_temperature``.

    When ``half_life_days`` is not ``None`` the final fit and every
    fold fit receive ``sample_weight=decay_weights(...)`` computed from
    that fit's own training rows and ``ref_date`` = that fit's latest
    training date (M43.5a D7). The OOF temperature fit stays unweighted
    (it fits one scalar; a deliberate simplification), as does the
    standardizer inside ``ordinal_logit.fit``. With ``half_life_days
    is None`` the exact historical code path runs unchanged.

    Args:
        X: The full ``(n, p)`` precomputed design matrix.
        y: The ``(n,)`` outcome ordinals (negative for unplayed rows,
            which ``train_mask`` must exclude).
        row_match_ids: The ``(n,)`` match id per row, aligned to ``X``.
        train_mask: Boolean mask selecting the window's training rows
            (played maps of matches dated before the window start).
        train_matches_df: The window's training-match table (needs
            ``match_id`` and ``date``) passed to the fold generator.
        l2_lambda: L2 regularization strength for every fit.
        n_folds: Maximum walk-forward folds (default
            ``DEFAULT_N_FOLDS``).
        min_fold_block: Minimum validation-block size in matches
            (default ``MIN_FOLD_BLOCK_MATCHES``).
        feature_names: Optional feature-name tuple for an extended
            feature set; passed to both ``ordinal_logit.fit`` calls
            (``None`` keeps the 13-column default path).
        penalty_weights: Optional per-feature L2 penalty weights
            (M48c), passed to both ``ordinal_logit.fit`` calls (final
            and every fold); ``None`` keeps the uniform penalty.
        row_is_cross: Optional per-row cross-region flags aligned to
            ``X`` (length ``X.shape[0]``). Required when
            ``cross_temperature_prior_sd`` is not ``None``; ignored
            (and never read) otherwise.
        cross_temperature_prior_sd: Optional prior SD (M48c) for the
            shrunk cross-region temperature. When not ``None``, each
            fold's prediction table gains an ``is_cross`` column and,
            after the unchanged ``fit_temperature`` call, the cross
            temperature and its prior-SD sensitivity are fitted on the
            assembled OOF cross rows.
        row_dates: Optional per-row ISO-8601 date values aligned to
            ``X`` (keyword-only). Required when ``half_life_days`` is
            not ``None``; ignored (and never read) otherwise.
        half_life_days: Optional exponential-decay half-life in days
            (keyword-only; M43.5a re-tune). ``None`` runs the unweighted
            historical path.

    Returns:
        A :class:`WindowFit` holding the final model, the OOF
        temperature, the two calibration NLLs, the OOF coverage dict,
        the OOF calibration row count and temperature grid bounds
        (``n_calibration``/``t_grid_min``/``t_grid_max`` from the
        ``fit_temperature`` result) and (cross configs only)
        ``cross_temperature`` and ``cross_fit`` (the fit dict plus
        ``"by_prior_sd"``).

    Raises:
        ValueError: If ``train_mask`` length does not match ``X``; if
            the training subset is empty; if ``half_life_days`` is not
            ``None`` and ``row_dates`` is missing or misaligned, or a
            weighted fit has no training rows; if
            ``cross_temperature_prior_sd`` is not ``None`` and
            ``row_is_cross`` is missing or has the wrong length, or the
            cross-temperature fit rejects its inputs; if the fold loop
            or final fit rejects its inputs (propagated from
            ``models.ordinal_logit.fit``); if the training region is
            too small for a fold or a fold's predicted match-id set
            does not match its recomputed validation set (propagated
            from ``utils.splits``); or if a date is unparseable/null
            (propagated from ``utils.splits`` or
            ``utils.asof.parse_date_column``).
        KeyError: If ``train_matches_df`` lacks ``match_id``/``date``.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    ids_arr = np.asarray(row_match_ids)
    mask = np.asarray(train_mask, dtype=bool)
    if mask.shape[0] != X_arr.shape[0]:
        raise ValueError(
            f"train_mask has {mask.shape[0]} entries but X has "
            f"{X_arr.shape[0]} rows"
        )
    X_train = X_arr[mask]
    y_train = y_arr[mask]
    ids_train = ids_arr[mask]
    cross_train: np.ndarray | None = None
    if cross_temperature_prior_sd is not None:
        if row_is_cross is None:
            raise ValueError(
                "row_is_cross is required when "
                "cross_temperature_prior_sd is not None"
            )
        cross_all = np.asarray(row_is_cross, dtype=bool)
        if cross_all.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"row_is_cross has {cross_all.shape[0]} entries but X "
                f"has {X_arr.shape[0]} rows"
            )
        cross_train = cross_all[mask]
    dates_train = None
    if half_life_days is not None:
        if row_dates is None:
            raise ValueError(
                "row_dates is required when half_life_days is not None"
            )
        dates_all = np.asarray(row_dates, dtype=object)
        if dates_all.ndim != 1 or dates_all.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"row_dates must be a 1-D sequence of {X_arr.shape[0]} "
                f"entries, got shape {dates_all.shape}"
            )
        dates_train = dates_all[mask]
        final_weights = _decay_weights_for_rows(
            dates_train, half_life_days
        )
        model = ordinal_logit.fit(
            X_train,
            y_train,
            l2_lambda=l2_lambda,
            feature_names=feature_names,
            penalty_weights=penalty_weights,
            sample_weight=final_weights,
        )
    else:
        model = ordinal_logit.fit(
            X_train,
            y_train,
            l2_lambda=l2_lambda,
            feature_names=feature_names,
            penalty_weights=penalty_weights,
        )
    fold_predictions: list[tuple[int, pd.DataFrame]] = []
    for fold_id, fold_train_ids, fold_val_ids in (
        splits.walk_forward_folds(
            train_matches_df,
            n_folds=n_folds,
            min_fold_block=min_fold_block,
        )
    ):
        fold_train_mask = np.isin(ids_train, fold_train_ids)
        fold_val_mask = np.isin(ids_train, fold_val_ids)
        if half_life_days is None:
            fold_model = ordinal_logit.fit(
                X_train[fold_train_mask],
                y_train[fold_train_mask],
                l2_lambda=l2_lambda,
                feature_names=feature_names,
                penalty_weights=penalty_weights,
            )
        else:
            fold_weights = _decay_weights_for_rows(
                dates_train[fold_train_mask], half_life_days
            )
            fold_model = ordinal_logit.fit(
                X_train[fold_train_mask],
                y_train[fold_train_mask],
                l2_lambda=l2_lambda,
                feature_names=feature_names,
                penalty_weights=penalty_weights,
                sample_weight=fold_weights,
            )
        X_val = X_train[fold_val_mask]
        standardized = ordinal_logit.apply_standardizer(
            X_val,
            fold_model.standardizer_means,
            fold_model.standardizer_stds,
        )
        etas = np.asarray(
            standardized @ fold_model.coefficients, dtype=float
        )
        predictions_dict: dict[str, object] = {
            "match_id": ids_train[fold_val_mask],
            "eta": etas,
            "theta1": float(fold_model.thresholds[0]),
            "theta2": float(fold_model.thresholds[1]),
            "theta3": float(fold_model.thresholds[2]),
            "outcome_ordinal": y_train[fold_val_mask],
        }
        if cross_train is not None:
            predictions_dict["is_cross"] = cross_train[fold_val_mask]
        predictions_df = pd.DataFrame(predictions_dict)
        fold_predictions.append((fold_id, predictions_df))
    assembled_df, coverage = splits.assemble_out_of_fold_predictions(
        train_matches_df,
        fold_predictions,
        n_folds=n_folds,
        min_fold_block=min_fold_block,
    )
    temperature_fit = temperature_scaling.fit_temperature(
        assembled_df["eta"].to_numpy(dtype=float),
        assembled_df[["theta1", "theta2", "theta3"]].to_numpy(
            dtype=float
        ),
        assembled_df["outcome_ordinal"].to_numpy(dtype=int),
    )
    cross_temperature: float | None = None
    cross_fit: dict[str, object] | None = None
    if cross_temperature_prior_sd is not None:
        etas_oof = assembled_df["eta"].to_numpy(dtype=float)
        thresholds_oof = assembled_df[
            ["theta1", "theta2", "theta3"]
        ].to_numpy(dtype=float)
        y_oof = assembled_df["outcome_ordinal"].to_numpy(dtype=int)
        is_cross_oof = assembled_df["is_cross"].to_numpy(dtype=bool)
        fit_dict = temperature_scaling.fit_cross_temperature(
            etas_oof,
            thresholds_oof,
            y_oof,
            is_cross_oof,
            float(temperature_fit["temperature"]),
            float(cross_temperature_prior_sd),
        )
        sensitivity = temperature_scaling.cross_temperature_sensitivity(
            etas_oof,
            thresholds_oof,
            y_oof,
            is_cross_oof,
            float(temperature_fit["temperature"]),
        )
        cross_temperature = float(fit_dict["cross_temperature"])
        cross_fit = {**fit_dict, "by_prior_sd": sensitivity}
    return WindowFit(
        model=model,
        temperature=float(temperature_fit["temperature"]),
        calibration_nll_at_t1=float(
            temperature_fit["calibration_nll_at_t1"]
        ),
        calibration_nll_at_t_star=float(
            temperature_fit["calibration_nll_at_t_star"]
        ),
        oof_coverage=coverage,
        cross_temperature=cross_temperature,
        cross_fit=cross_fit,
        n_calibration=int(temperature_fit["n_calibration"]),
        t_grid_min=float(temperature_fit["t_grid_min"]),
        t_grid_max=float(temperature_fit["t_grid_max"]),
    )


def predict_rows(
    fit: WindowFit,
    X_rows: np.ndarray,
    row_is_cross: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict both probability kinds for a block of feature rows.

    Args:
        fit: The fitted window model and temperature.
        X_rows: The ``(n, p)`` raw design matrix to predict.
        row_is_cross: Optional per-row cross-region flags, ``(n,)``
            bool-coercible. Ignored when ``fit.cross_temperature`` is
            ``None`` (the pre-M48c path); required when it is not
            ``None``, in which case each row's temperature is
            ``temperature_scaling.select_temperature(row_is_cross[i],
            fit.temperature, fit.cross_temperature)`` (so non-cross
            rows keep the within temperature exactly).

    Returns:
        A ``(ordinal_probs, temperature_probs)`` tuple of ``(n, 4)``
        float arrays in ``harness.OUTCOME_LABELS`` order. The
        ``ordinal`` arm calls ``ordinal_logit.predict_proba``; the
        ``temperature`` arm divides each row's ``eta`` by its selected
        temperature before applying the final model's thresholds via
        ``temperature_scaling.predict_proba_with_temperature``. The
        ordinal probabilities never depend on the cross flags.

    Raises:
        ValueError: If ``fit.cross_temperature`` is not ``None`` and
            ``row_is_cross`` is missing, not 1-D, or its length does
            not match ``X_rows``; if the model rejects a row's feature
            length; or if the temperature/thresholds are invalid
            (propagated from ``models.ordinal_logit`` /
            ``models.temperature_scaling``).
    """
    X_arr = np.asarray(X_rows, dtype=float)
    cross_arr: np.ndarray | None = None
    if fit.cross_temperature is not None:
        if row_is_cross is None:
            raise ValueError(
                "row_is_cross is required when the fit carries a "
                "cross_temperature"
            )
        cross_arr = np.asarray(row_is_cross, dtype=bool)
        if cross_arr.ndim != 1 or cross_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"row_is_cross must be a 1-D vector of "
                f"{X_arr.shape[0]} entries, got shape "
                f"{cross_arr.shape}"
            )
    if X_arr.shape[0] == 0:
        empty = np.zeros((0, 4), dtype=float)
        return empty, empty.copy()
    model = fit.model
    ordinal_probs = np.asarray(
        [
            ordinal_logit.predict_proba(X_arr[i], model)
            for i in range(X_arr.shape[0])
        ],
        dtype=float,
    )
    standardized = ordinal_logit.apply_standardizer(
        X_arr,
        model.standardizer_means,
        model.standardizer_stds,
    )
    etas = np.asarray(standardized @ model.coefficients, dtype=float)
    temperature_probs = np.asarray(
        [
            temperature_scaling.predict_proba_with_temperature(
                float(eta),
                model.thresholds,
                temperature_scaling.select_temperature(
                    False if cross_arr is None else cross_arr[i],
                    fit.temperature,
                    fit.cross_temperature,
                ),
            )
            for i, eta in enumerate(etas)
        ],
        dtype=float,
    )
    return ordinal_probs, temperature_probs


def run_rolling_evaluation(
    feature_rows: pd.DataFrame,
    train_matches_df: pd.DataFrame,
    windows: Sequence[EvalWindow],
    config: ModelConfig,
    X: np.ndarray | None = None,
) -> dict:
    """Run the expanding-window evaluation for one model configuration.

    Calls ``config.feature_fn(feature_rows)`` exactly once when ``X``
    is ``None`` (D3), validates its shape is
    ``(len(feature_rows), len(config.feature_names or FEATURE_NAMES))``,
    then for each window fits on the played rows dated strictly before
    the window start and predicts every row (played and unplayed)
    dated in ``[start, end)``.

    Args:
        feature_rows: The full feature-row table (:data:`FEATURE_ROW_COLUMNS`).
        train_matches_df: The match table (needs ``match_id`` and
            ``date``) used to build each window's training-match set.
        windows: The evaluation windows from :func:`build_windows`.
        config: The model configuration to score.
        X: Optional precomputed ``(n, p)`` design matrix; when given
            ``config.feature_fn`` is not called.

    Returns:
        A dict with ``predictions`` (a DataFrame with
        :data:`PREDICTION_COLUMNS`), ``windows`` (one dict per window
        with ``index``, ``start``, ``end``, ``n_train_matches``,
        ``n_train_maps``, ``n_eval_maps``, ``temperature``,
        ``converged``, ``fit_seconds``, ``feature_names``,
        ``coefficients`` and ``standardizer_stds``; cross-temperature
        configs also record ``cross_temperature``, ``n_cross_oof``,
        ``cross_log_offset`` and ``cross_log_offset_by_prior_sd``) and
        ``feature_seconds`` (``0.0`` when ``X`` was supplied).

    Raises:
        ValueError: If the feature matrix shape is not ``(n, p)``; if
            ``config.half_life_days`` is not ``None`` and the weighted
            window fit rejects its dates or half-life; if
            ``config.l2_penalty_weights`` is not ``None`` and its length
            differs from the feature width; if a cross-temperature
            config cannot build its ``pair_kind`` flags (missing
            ``pair_kind`` column or failed fit); if a date cannot be
            parsed; or if a window fit fails (propagated from
            :func:`fit_window`).
        KeyError: If ``feature_rows`` lacks ``pair_kind`` on a
            cross-temperature config.
        KeyError: If ``feature_rows`` lacks a required column
            (``match_id``, ``map_index``, ``date``, ``is_played``,
            ``outcome_ordinal``).
    """
    feature_seconds = 0.0
    if X is None:
        start_time = time.perf_counter()
        X = config.feature_fn(feature_rows)
        feature_seconds = time.perf_counter() - start_time
    X_arr = np.asarray(X, dtype=float)
    expected_width = len(
        config.feature_names or _shared.FEATURE_NAMES
    )
    expected_shape = (len(feature_rows), expected_width)
    if X_arr.ndim != 2 or X_arr.shape != expected_shape:
        raise ValueError(
            f"feature matrix must have shape {expected_shape}, got "
            f"{X_arr.shape}"
        )
    penalty_weights: np.ndarray | None = None
    if config.l2_penalty_weights is not None:
        if len(config.l2_penalty_weights) != expected_width:
            raise ValueError(
                f"l2_penalty_weights has "
                f"{len(config.l2_penalty_weights)} entries but the "
                f"feature width is {expected_width}"
            )
        penalty_weights = np.asarray(
            config.l2_penalty_weights, dtype=float
        )
    row_is_cross: np.ndarray | None = None
    if config.cross_temperature_prior_sd is not None:
        row_is_cross = (
            feature_rows["pair_kind"].to_numpy() == "cross"
        )
    parsed_dates = asof.parse_date_column(feature_rows["date"])
    match_dates = asof.parse_date_column(train_matches_df["date"])
    is_played = feature_rows["is_played"].to_numpy(dtype=bool)
    y_all = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    row_ids = feature_rows["match_id"].to_numpy()
    map_indices = feature_rows["map_index"].to_numpy(dtype=int)
    prediction_rows: list[dict] = []
    window_summaries: list[dict] = []
    for window in windows:
        train_mask = (
            is_played
            & (parsed_dates < window.start).to_numpy()
            & (y_all >= 0)
        )
        eval_mask = (
            (parsed_dates >= window.start) & (parsed_dates < window.end)
        ).to_numpy()
        window_matches = train_matches_df.loc[
            match_dates < window.start
        ].reset_index(drop=True)
        fit_start = time.perf_counter()
        fit_kwargs: dict[str, object] = {}
        if config.half_life_days is not None:
            fit_kwargs["row_dates"] = feature_rows["date"]
            fit_kwargs["half_life_days"] = config.half_life_days
        fit = fit_window(
            X_arr,
            y_all,
            row_ids,
            train_mask,
            window_matches,
            config.l2_lambda,
            feature_names=config.feature_names,
            penalty_weights=penalty_weights,
            row_is_cross=row_is_cross,
            cross_temperature_prior_sd=(
                config.cross_temperature_prior_sd
            ),
            **fit_kwargs,
        )
        fit_seconds = time.perf_counter() - fit_start
        ordinal_probs, temperature_probs = predict_rows(
            fit,
            X_arr[eval_mask],
            None if row_is_cross is None else row_is_cross[eval_mask],
        )
        eval_positions = np.flatnonzero(eval_mask)
        for local_i, row_i in enumerate(eval_positions):
            row = {
                "match_id": row_ids[row_i],
                "map_index": int(map_indices[row_i]),
                "is_played": bool(is_played[row_i]),
                "window_index": int(window.index),
            }
            for j in range(4):
                row[f"ord_p{j}"] = float(
                    ordinal_probs[local_i, j]
                )
                row[f"tmp_p{j}"] = float(
                    temperature_probs[local_i, j]
                )
            prediction_rows.append(row)
        summary: dict[str, object] = {
            "index": int(window.index),
            "start": window.start.strftime("%Y-%m-%d"),
            "end": window.end.strftime("%Y-%m-%d"),
            "n_train_matches": len(window_matches),
            "n_train_maps": int(train_mask.sum()),
            "n_eval_maps": int(eval_mask.sum()),
            "temperature": float(fit.temperature),
            "converged": bool(fit.model.converged),
            "fit_seconds": float(fit_seconds),
            "feature_names": list(fit.model.feature_names),
            "coefficients": {
                name: float(coefficient)
                for name, coefficient in zip(
                    fit.model.feature_names,
                    fit.model.coefficients,
                )
            },
            "standardizer_stds": {
                name: float(std)
                for name, std in zip(
                    fit.model.feature_names,
                    fit.model.standardizer_stds,
                )
            },
        }
        if fit.cross_temperature is not None and fit.cross_fit is not None:
            summary["cross_temperature"] = float(
                fit.cross_temperature
            )
            summary["n_cross_oof"] = int(fit.cross_fit["n_cross"])
            summary["cross_log_offset"] = float(
                fit.cross_fit["log_offset"]
            )
            summary["cross_log_offset_by_prior_sd"] = dict(
                fit.cross_fit["by_prior_sd"]
            )
        window_summaries.append(summary)
    predictions_df = pd.DataFrame(
        prediction_rows, columns=list(PREDICTION_COLUMNS)
    )
    return {
        "predictions": predictions_df,
        "windows": window_summaries,
        "feature_seconds": float(feature_seconds),
    }


def run_rolling_alternative_arm(
    feature_rows: pd.DataFrame,
    train_matches_df: pd.DataFrame,
    windows: Sequence[EvalWindow],
    X: np.ndarray,
    arm: str,
    feature_names: tuple[str, ...] | None = None,
    l2_lambda: float = 1.0,
) -> dict:
    """Run the expanding-window loop for a non-ordinal arm (D12).

    Mirrors :func:`run_rolling_evaluation`'s window masks exactly,
    without an OOF temperature: for each window every played map dated
    strictly before the window start trains one ``multinomial_logit``
    (four-way target ``y``) or ``binary_logit`` (target ``y <= 1``,
    P(A wins) = ``predict_proba(...)[0]``), and every row (played and
    unplayed) dated in ``[start, end)`` is predicted. Predictions use
    the same :data:`PREDICTION_COLUMNS` layout for both arms:
    multinomial fills ``ord_p* = tmp_p* = (p0, p1, p2, p3)`` and
    binary fills ``ord_p* = tmp_p* = (p_A, 0.0, 1 - p_A, 0.0)`` so
    ``p0 + p1 = p_A`` and the existing series builder works unchanged.

    Args:
        feature_rows: The full feature-row table
            (:data:`FEATURE_ROW_COLUMNS`).
        train_matches_df: The match table (needs ``match_id`` and
            ``date``); unused for fitting but kept for signature
            symmetry with :func:`run_rolling_evaluation` (the caller
            passes the same table).
        windows: The evaluation windows from :func:`build_windows`.
        X: The precomputed ``(n, p)`` design matrix aligned to
            ``feature_rows``.
        arm: One of :data:`ALTERNATIVE_ARMS` (``"multinomial"`` or
            ``"binary"``).
        feature_names: Optional feature-name tuple for an extended
            feature set; ``None`` uses
            ``models._shared.FEATURE_NAMES`` (the 13-column default).
        l2_lambda: L2 regularization strength passed to the arm's
            ``fit`` for every window.

    Returns:
        A dict with ``predictions`` (a DataFrame with
        :data:`PREDICTION_COLUMNS`), ``windows`` (one dict per window
        with ``index``, ``start``, ``end``, ``n_train_maps``,
        ``n_eval_maps``, ``converged``, ``n_train`` and
        ``fit_seconds``) and ``fit_seconds_total`` (float).

    Raises:
        ValueError: If ``arm`` is not in :data:`ALTERNATIVE_ARMS`; if
            ``X`` does not have shape
            ``(len(feature_rows), len(feature_names or
            FEATURE_NAMES))``; if a window has zero training rows; if
            a date cannot be parsed (propagated from
            :func:`utils.asof.parse_date_column`); or if a fit or
            prediction rejects its inputs (propagated from
            ``models.multinomial_logit`` / ``models.binary_logit``).
        KeyError: If ``feature_rows`` lacks a required column
            (``match_id``, ``map_index``, ``date``, ``is_played``,
            ``outcome_ordinal``).
    """
    if arm not in ALTERNATIVE_ARMS:
        raise ValueError(
            f"unknown alternative arm {arm!r}; expected one of "
            f"{ALTERNATIVE_ARMS}"
        )
    X_arr = np.asarray(X, dtype=float)
    expected_width = len(feature_names or _shared.FEATURE_NAMES)
    expected_shape = (len(feature_rows), expected_width)
    if X_arr.ndim != 2 or X_arr.shape != expected_shape:
        raise ValueError(
            f"feature matrix must have shape {expected_shape}, got "
            f"{X_arr.shape}"
        )
    parsed_dates = asof.parse_date_column(feature_rows["date"])
    is_played = feature_rows["is_played"].to_numpy(dtype=bool)
    y_all = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    row_ids = feature_rows["match_id"].to_numpy()
    map_indices = feature_rows["map_index"].to_numpy(dtype=int)
    prediction_rows: list[dict] = []
    window_summaries: list[dict] = []
    fit_seconds_total = 0.0
    for window in windows:
        train_mask = (
            is_played
            & (parsed_dates < window.start).to_numpy()
            & (y_all >= 0)
        )
        eval_mask = (
            (parsed_dates >= window.start) & (parsed_dates < window.end)
        ).to_numpy()
        n_train_maps = int(train_mask.sum())
        if n_train_maps == 0:
            raise ValueError(
                f"window {window.index} starting {window.start} has "
                "zero training rows"
            )
        fit_start = time.perf_counter()
        if arm == "multinomial":
            model = multinomial_logit.fit(
                X_arr[train_mask],
                y_all[train_mask],
                l2_lambda=l2_lambda,
                feature_names=feature_names,
            )
        else:
            model = binary_logit.fit(
                X_arr[train_mask],
                (y_all[train_mask] <= 1).astype(int),
                l2_lambda=l2_lambda,
                feature_names=feature_names,
            )
        fit_seconds = time.perf_counter() - fit_start
        fit_seconds_total += fit_seconds
        eval_positions = np.flatnonzero(eval_mask)
        for row_i in eval_positions:
            if arm == "multinomial":
                p0, p1, p2, p3 = multinomial_logit.predict_proba(
                    X_arr[row_i], model
                )
                ord_probs = (float(p0), float(p1), float(p2), float(p3))
            else:
                p_a = float(
                    binary_logit.predict_proba(
                        X_arr[row_i], model
                    )[0]
                )
                ord_probs = (p_a, 0.0, 1.0 - p_a, 0.0)
            row: dict = {
                "match_id": row_ids[row_i],
                "map_index": int(map_indices[row_i]),
                "is_played": bool(is_played[row_i]),
                "window_index": int(window.index),
            }
            for j in range(4):
                row[f"ord_p{j}"] = ord_probs[j]
                row[f"tmp_p{j}"] = ord_probs[j]
            prediction_rows.append(row)
        window_summaries.append(
            {
                "index": int(window.index),
                "start": window.start.strftime("%Y-%m-%d"),
                "end": window.end.strftime("%Y-%m-%d"),
                "n_train_maps": n_train_maps,
                "n_eval_maps": int(eval_mask.sum()),
                "converged": bool(model.converged),
                "n_train": int(model.n_train),
                "fit_seconds": float(fit_seconds),
            }
        )
    predictions_df = pd.DataFrame(
        prediction_rows, columns=list(PREDICTION_COLUMNS)
    )
    return {
        "predictions": predictions_df,
        "windows": window_summaries,
        "fit_seconds_total": float(fit_seconds_total),
    }


def series_probabilities(
    map_p_a: Sequence[float], best_of: int
) -> np.ndarray:
    """Enumerate a series scoreline vector from per-map A-win odds.

    Wraps ``utils.series_paths.series_probabilities_in_order`` over
    the ``best_of`` per-map probabilities, returning them in the
    canonical ``series_outcome_order`` order.

    Args:
        map_p_a: Exactly ``best_of`` per-map P(side A wins) values in
            play order.
        best_of: The series length as a positive odd integer.

    Returns:
        A ``(best_of + 1,)`` float array of scoreline probabilities
        summing to 1 within floating-point error.

    Raises:
        ValueError: If ``best_of`` is not a positive odd integer or
            ``map_p_a`` has the wrong length or an invalid probability
            (propagated from ``utils.series_paths``).
    """
    ordered = series_paths.series_probabilities_in_order(
        [float(value) for value in map_p_a], best_of
    )
    return np.asarray(ordered, dtype=float)


def build_series_predictions(
    predictions: pd.DataFrame,
    series_rows: pd.DataFrame,
    prob_kind: str,
) -> pd.DataFrame:
    """Build per-series scoreline predictions from map predictions.

    For each row of ``series_rows`` that has map predictions, looks up
    the sequence positions ``0..best_of-1`` in ``predictions``, forms
    each map's ``p_A = p0 + p1`` for the requested probability kind,
    enumerates the scoreline distribution with
    :func:`series_probabilities`, and stores ``p_a_series`` (the sum
    of the first ``threshold`` scoreline probabilities).

    Args:
        predictions: Map predictions with ``match_id``, ``map_index``
            and the probability columns (``ord_p0..ord_p3`` or
            ``tmp_p0..tmp_p3``).
        series_rows: The known-veto series table (needs ``match_id``,
            ``best_of``, ``true_index``).
        prob_kind: ``"ordinal"`` or ``"temperature"``.

    Returns:
        A DataFrame with one row per series match that has predictions
        and columns ``match_id``, ``best_of``, ``true_index``,
        ``p_a_series`` and ``probs`` (an object column of numpy
        arrays).

    Raises:
        ValueError: If ``prob_kind`` is unknown; if any sequence
            position ``0..best_of-1`` is missing for a match that has
            predictions; or if the sequence enumeration rejects a
            probability (propagated from :func:`series_probabilities`).
        KeyError: If a required column is missing from either input.
    """
    if prob_kind == "ordinal":
        prefix = "ord"
    elif prob_kind == "temperature":
        prefix = "tmp"
    else:
        raise ValueError(f"unknown prob_kind {prob_kind!r}")
    prob_columns = [f"{prefix}_p{i}" for i in range(4)]
    needed = ["match_id", "map_index", *prob_columns]
    pred_frame = predictions[needed]
    by_match: dict[object, dict[int, np.ndarray]] = {}
    for row in pred_frame.itertuples(index=False):
        probs = np.asarray(
            [getattr(row, column) for column in prob_columns],
            dtype=float,
        )
        by_match.setdefault(row.match_id, {})[
            int(row.map_index)
        ] = probs
    out_rows: list[dict] = []
    for row in series_rows.itertuples(index=False):
        match_positions = by_match.get(row.match_id)
        if match_positions is None:
            continue
        best_of = int(row.best_of)
        map_p_a: list[float] = []
        for position in range(best_of):
            probs = match_positions.get(position)
            if probs is None:
                raise ValueError(
                    f"series match {row.match_id!r} is missing "
                    f"sequence position {position} (best_of={best_of})"
                )
            map_p_a.append(float(probs[0]) + float(probs[1]))
        series_probs = series_probabilities(map_p_a, best_of)
        threshold = series_paths.series_win_threshold(best_of)
        p_a_series = float(np.sum(series_probs[:threshold]))
        out_rows.append(
            {
                "match_id": row.match_id,
                "best_of": best_of,
                "true_index": int(row.true_index),
                "p_a_series": p_a_series,
                "probs": series_probs,
            }
        )
    return pd.DataFrame(
        out_rows,
        columns=[
            "match_id",
            "best_of",
            "true_index",
            "p_a_series",
            "probs",
        ],
    )


def _binary_metrics_block(
    p_a: np.ndarray, a_won: np.ndarray, n_bins: int | None
) -> dict:
    """Compute binary winner metrics, reliability, ECE and slope.

    Shared by :func:`map_metrics` and :func:`series_metrics` (D9):
    clips ``p_A`` to ``[1e-12, 1 - 1e-12]`` for the binary log loss,
    calls :func:`favourite_reliability` and :func:`calibration_slope`
    on ``(p_A, a_won)``, and returns the binary and calibration keys.

    Args:
        p_a: The ``(n,)`` predicted side-A win probabilities.
        a_won: The ``(n,)`` boolean side-A outcome array.
        n_bins: Optional fixed bin count for favourite reliability.

    Returns:
        A dict with ``binary_log_loss``, ``binary_accuracy``,
        ``mean_p_a``, ``observed_a_rate``, ``reliability``, ``ece``
        and ``calibration_slope``.

    Raises:
        ValueError: If ``p_a`` and ``a_won`` have different lengths or
            ``n_bins`` is invalid (propagated from
            :func:`favourite_reliability`).
    """
    p = np.asarray(p_a, dtype=float)
    a = np.asarray(a_won, dtype=bool)
    if p.shape != a.shape:
        raise ValueError(
            f"p_a has {p.shape[0]} entries but a_won has {a.shape[0]}"
        )
    clipped = np.clip(p, _BINARY_CLIP_EPS, 1.0 - _BINARY_CLIP_EPS)
    losses = np.where(
        a, -np.log(clipped), -np.log(1.0 - clipped)
    )
    reliability = favourite_reliability(p, a, n_bins=n_bins)
    return {
        "binary_log_loss": float(np.mean(losses)),
        "binary_accuracy": float(np.mean((p >= 0.5) == a)),
        "mean_p_a": float(np.mean(p)),
        "observed_a_rate": float(np.mean(a)),
        "reliability": reliability,
        "ece": reliability["ece"],
        "calibration_slope": calibration_slope(p, a),
    }


def _empty_metrics(count_key: str) -> dict:
    """Return the zero-count, ``None``-metric dict for an empty subset.

    Args:
        count_key: The count key name (``"n_maps"`` or ``"n_series"``).

    Returns:
        A dict with the count keys set to 0 and every metric set to
        ``None``.

    Raises:
        Nothing.
    """
    return {
        count_key: 0,
        "n_matches": 0,
        "rps": None,
        "log_loss": None,
        "binary_log_loss": None,
        "binary_accuracy": None,
        "mean_p_a": None,
        "observed_a_rate": None,
        "reliability": {"n_bins": 0, "bins": [], "ece": None},
        "ece": None,
        "calibration_slope": None,
    }


def map_metrics(
    probs: np.ndarray,
    y: np.ndarray,
    match_ids: Sequence[object],
    n_bins: int | None = None,
) -> dict:
    """Compute the D9 map-level metric block for one subset.

    Uses ``utils.scoring.rps`` / ``log_loss`` per row for mean RPS and
    mean four-way log loss, and the shared binary/calibration block
    over ``p_A = p0 + p1`` and ``a_won = (y < 2)``.

    Args:
        probs: An ``(n, 4)`` array of four-way probabilities in
            ``harness.OUTCOME_LABELS`` order.
        y: The ``(n,)`` true outcome ordinals.
        match_ids: The ``(n,)`` match id per row (for the distinct
            match count).
        n_bins: Optional fixed bin count for favourite reliability.

    Returns:
        A dict with ``n_maps``, ``n_matches``, ``rps``, ``log_loss``,
        ``binary_log_loss``, ``binary_accuracy``, ``mean_p_a``,
        ``observed_a_rate``, ``reliability``, ``ece`` and
        ``calibration_slope``. An empty input gives zero counts and
        ``None`` metrics.

    Raises:
        ValueError: If the probability array is not ``(n, 4)``, the
            row counts disagree, or a scoring/metric helper rejects a
            row (propagated from ``utils.scoring`` /
            :func:`calibration_slope`).
    """
    probs_arr = np.asarray(probs, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    ids = list(match_ids)
    if probs_arr.ndim != 2 or probs_arr.shape[1] != 4:
        raise ValueError(
            f"probs must be an (n, 4) array, got shape "
            f"{probs_arr.shape}"
        )
    if (
        probs_arr.shape[0] != y_arr.shape[0]
        or probs_arr.shape[0] != len(ids)
    ):
        raise ValueError(
            f"probs ({probs_arr.shape[0]}), y ({y_arr.shape[0]}) and "
            f"match_ids ({len(ids)}) must have the same row count"
        )
    if probs_arr.shape[0] == 0:
        return _empty_metrics("n_maps")
    rps_values = [
        scoring.rps(probs_arr[i].tolist(), int(y_arr[i]))
        for i in range(y_arr.shape[0])
    ]
    ll_values = [
        scoring.log_loss(probs_arr[i].tolist(), int(y_arr[i]))
        for i in range(y_arr.shape[0])
    ]
    p_a = probs_arr[:, 0] + probs_arr[:, 1]
    a_won = y_arr < 2
    binary = _binary_metrics_block(p_a, a_won, n_bins)
    result = {
        "n_maps": int(probs_arr.shape[0]),
        "n_matches": len(set(ids)),
        "rps": float(np.mean(rps_values)),
        "log_loss": float(np.mean(ll_values)),
    }
    result.update(binary)
    return result


def series_metrics(
    series_df: pd.DataFrame, n_bins: int | None = None
) -> dict:
    """Compute the D9 series-level metric block for one subset.

    Scores each row's ``(best_of + 1)``-way ``probs`` vector against
    ``true_index`` with the generic ``utils.scoring.rps`` /
    ``log_loss``, and applies the binary/calibration block to
    ``p_a_series`` against ``true_index < threshold`` (the series
    winner side).

    Args:
        series_df: The series prediction table from
            :func:`build_series_predictions` (needs ``probs``,
            ``true_index``, ``p_a_series``, ``best_of`` and
            ``match_id``).
        n_bins: Optional fixed bin count for favourite reliability.

    Returns:
        A dict with ``n_series``, ``n_matches``, ``rps``,
        ``log_loss``, ``binary_log_loss``, ``binary_accuracy``,
        ``mean_p_a``, ``observed_a_rate``, ``reliability``, ``ece``
        and ``calibration_slope``. An empty frame gives zero counts
        and ``None`` metrics.

    Raises:
        ValueError: If any row fails scoring validation (propagated
            from ``utils.scoring`` / :func:`calibration_slope`).
        KeyError: If a required column is missing.
    """
    if len(series_df) == 0:
        return _empty_metrics("n_series")
    true_indices = series_df["true_index"].to_numpy(dtype=int)
    n_rows = len(series_df)
    rps_values: list[float] = []
    ll_values: list[float] = []
    for i in range(n_rows):
        probs = np.asarray(
            series_df["probs"].iloc[i], dtype=float
        ).tolist()
        rps_values.append(scoring.rps(probs, int(true_indices[i])))
        ll_values.append(
            scoring.log_loss(probs, int(true_indices[i]))
        )
    p_a = series_df["p_a_series"].to_numpy(dtype=float)
    best_of = series_df["best_of"].to_numpy(dtype=int)
    thresholds = (best_of + 1) // 2
    a_won = true_indices < thresholds
    binary = _binary_metrics_block(p_a, a_won, n_bins)
    result = {
        "n_series": int(n_rows),
        "n_matches": int(series_df["match_id"].nunique()),
        "rps": float(np.mean(rps_values)),
        "log_loss": float(np.mean(ll_values)),
    }
    result.update(binary)
    return result


def favourite_reliability(
    p_a: Sequence[float],
    a_won: Sequence[bool],
    n_bins: int | None = None,
) -> dict:
    """Compute favourite-oriented reliability bins and ECE (D9).

    ``p_fav = max(p_A, 1 - p_A)`` and ``y_fav`` is whether the
    favourite won (``a_won`` when ``p_A >= 0.5``, else ``not a_won``).
    Rows are stably sorted ascending by ``p_fav`` and split into
    ``n_bins`` bins via ``numpy.array_split``. Default
    ``n_bins = min(10, max(1, n // 20))``. Each non-empty bin reports
    ``count``, ``mean_predicted``, ``observed`` and
    ``gap = observed - mean_predicted``; ``ece`` is the count-weighted
    mean absolute gap. Negative gaps mean favourites were
    overconfident.

    Args:
        p_a: Predicted P(side A wins) per row.
        a_won: Whether side A won per row (same length as ``p_a``).
        n_bins: Optional explicit bin count; must be at least 1.

    Returns:
        A dict ``{"n_bins": int, "bins": [...], "ece": float | None}``.
        An empty input returns ``n_bins = 0``, no bins and ``ece``
        ``None``.

    Raises:
        ValueError: If ``p_a`` and ``a_won`` have different lengths or
            ``n_bins`` is not a positive integer.
    """
    p = np.asarray(p_a, dtype=float)
    a = np.asarray(a_won, dtype=bool)
    if p.shape != a.shape:
        raise ValueError(
            f"p_a has {p.shape[0]} entries but a_won has {a.shape[0]}"
        )
    n = p.shape[0]
    if n == 0:
        return {"n_bins": 0, "bins": [], "ece": None}
    if n_bins is None:
        bins_count = min(10, max(1, n // 20))
    else:
        bins_count = int(n_bins)
        if bins_count < 1:
            raise ValueError(
                f"n_bins must be at least 1, got {n_bins!r}"
            )
    p_fav = np.maximum(p, 1.0 - p)
    y_fav = np.where(p >= 0.5, a, ~a)
    order = np.argsort(p_fav, kind="stable")
    bin_indices = np.array_split(order, bins_count)
    bins: list[dict] = []
    weighted_gap = 0.0
    for indices in bin_indices:
        if len(indices) == 0:
            continue
        count = len(indices)
        mean_predicted = float(np.mean(p_fav[indices]))
        observed = float(np.mean(y_fav[indices]))
        gap = observed - mean_predicted
        bins.append(
            {
                "count": count,
                "mean_predicted": mean_predicted,
                "observed": observed,
                "gap": float(gap),
            }
        )
        weighted_gap += count * abs(gap)
    ece = float(weighted_gap / n)
    return {"n_bins": int(bins_count), "bins": bins, "ece": ece}


def calibration_slope(
    p_a: Sequence[float], a_won: Sequence[bool]
) -> float | None:
    """Fit the doubled-data calibration slope of ``p_A`` (D9).

    Forms ``z = logit(clip(p_A, 1e-6, 1 - 1e-6))``, doubles the data
    symmetrically with ``(z, a_won)`` and ``(-z, 1 - a_won)``, and
    maximises ``sum(y log sigma(b z) + (1 - y) log(1 - sigma(b z)))``
    over the scalar ``b`` by Newton's method from ``b = 1``. Stops at
    ``|step| < 1e-10`` with at most 50 iterations.

    Args:
        p_a: Predicted P(side A wins) per row.
        a_won: Whether side A won per row.

    Returns:
        The fitted slope ``b`` as a float, or ``None`` if there are
        fewer than 10 rows, all ``z`` are zero, Newton does not
        converge, or ``|b| > 100``. ``b < 1`` means overconfident.

    Raises:
        ValueError: If ``p_a`` and ``a_won`` have different lengths.
    """
    p = np.asarray(p_a, dtype=float)
    a = np.asarray(a_won, dtype=float)
    if p.shape != a.shape:
        raise ValueError(
            f"p_a has {p.shape[0]} entries but a_won has {a.shape[0]}"
        )
    if p.shape[0] < 10:
        return None
    clipped = np.clip(p, _SLOPE_CLIP_EPS, 1.0 - _SLOPE_CLIP_EPS)
    z = np.log(clipped / (1.0 - clipped))
    if not np.any(z != 0.0):
        return None
    zz = np.concatenate([z, -z])
    yy = np.concatenate([a, 1.0 - a])
    b = 1.0
    converged = False
    for _ in range(_SLOPE_MAX_ITER):
        linear = b * zz
        sigma = np.where(
            linear >= 0.0,
            1.0 / (1.0 + np.exp(-linear)),
            np.exp(linear) / (1.0 + np.exp(linear)),
        )
        gradient = float(np.sum((yy - sigma) * zz))
        information = float(
            np.sum(sigma * (1.0 - sigma) * zz * zz)
        )
        if information <= 0.0:
            return None
        step = gradient / information
        b = b + step
        if abs(b) > _SLOPE_MAX_ABS:
            return None
        if abs(step) < _SLOPE_STEP_TOL:
            converged = True
            break
    if not converged:
        return None
    if not math.isfinite(b) or abs(b) > _SLOPE_MAX_ABS:
        return None
    return float(b)


def make_cluster_draws(
    match_ids: Sequence[object], draws: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build match-cluster indices and bootstrap draw indices (D10).

    Assigns each row to its match cluster via ``numpy.unique`` and
    draws ``draws`` bootstrap resamples of the clusters with
    ``numpy.random.default_rng(seed).integers(0, n_clusters, size=
    (draws, n_clusters))``.

    Args:
        match_ids: The subset's match id per row.
        draws: Number of bootstrap draws; must be at least 1.
        seed: The RNG seed for this draw matrix.

    Returns:
        A ``(inverse, counts, idx)`` tuple: ``inverse`` is the ``(n,)``
        cluster index per row, ``counts`` is the ``(n_clusters,)``
        row count per cluster as float, and ``idx`` is the
        ``(draws, n_clusters)`` drawn cluster-index matrix.

    Raises:
        ValueError: If ``draws < 1`` or ``match_ids`` is empty.
    """
    if int(draws) < 1:
        raise ValueError(f"draws must be >= 1, got {draws}")
    ids = np.asarray(match_ids)
    if ids.shape[0] == 0:
        raise ValueError("cannot draw clusters from empty match_ids")
    unique_ids, inverse = np.unique(ids, return_inverse=True)
    n_clusters = int(unique_ids.shape[0])
    counts = np.bincount(
        inverse, minlength=n_clusters
    ).astype(float)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(
        0, n_clusters, size=(int(draws), n_clusters)
    )
    return inverse, counts, idx


def paired_bootstrap_delta(
    loss_a: Sequence[float],
    loss_b: Sequence[float],
    inverse: np.ndarray,
    counts: np.ndarray,
    idx: np.ndarray,
) -> dict:
    """Compute a paired cluster-bootstrap delta distribution (D10).

    For per-row losses ``la`` and ``lb``, aggregates per-cluster sums
    with ``numpy.bincount`` and forms ``delta_d = (sa[idx_d].sum() -
    sb[idx_d].sum()) / counts[idx_d].sum()`` for every draw.

    Args:
        loss_a: Per-row losses of arm A (length ``n``).
        loss_b: Per-row losses of arm B (same length).
        inverse: The ``(n,)`` cluster index per row.
        counts: The ``(n_clusters,)`` row count per cluster.
        idx: The ``(draws, n_clusters)`` draw index matrix.

    Returns:
        A dict with ``point`` (full-sample mean difference), ``mean``
        (bootstrap mean delta), ``ci95_low`` / ``ci95_high`` (2.5th /
        97.5th percentiles) and ``p_delta_lt_0`` (fraction of draws
        with delta < 0).

    Raises:
        ValueError: If the two loss arrays differ in length or are
            empty, or if ``index``/``counts`` shapes disagree with the
            cluster indices (``numpy`` / explicit checks).
    """
    la = np.asarray(loss_a, dtype=float)
    lb = np.asarray(loss_b, dtype=float)
    if la.shape != lb.shape:
        raise ValueError(
            f"loss_a has {la.shape[0]} entries but loss_b has "
            f"{lb.shape[0]}"
        )
    if la.shape[0] == 0:
        raise ValueError("cannot bootstrap empty loss arrays")
    inv = np.asarray(inverse)
    counts_arr = np.asarray(counts, dtype=float)
    idx_arr = np.asarray(idx)
    if idx_arr.ndim != 2 or idx_arr.shape[1] != counts_arr.shape[0]:
        raise ValueError(
            f"idx shape {idx_arr.shape} does not match "
            f"{counts_arr.shape[0]} clusters"
        )
    point = float(la.mean() - lb.mean())
    n_clusters = counts_arr.shape[0]
    sums_a = np.bincount(inv, weights=la, minlength=n_clusters)
    sums_b = np.bincount(inv, weights=lb, minlength=n_clusters)
    denominator = counts_arr[idx_arr].sum(axis=1)
    delta_draws = (
        sums_a[idx_arr].sum(axis=1) - sums_b[idx_arr].sum(axis=1)
    ) / denominator
    low, high = np.percentile(delta_draws, [2.5, 97.5])
    return {
        "point": point,
        "mean": float(np.mean(delta_draws)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_delta_lt_0": float(np.mean(delta_draws < 0.0)),
    }


def decide_prior_sd(
    cross_ll: Mapping[float, float],
    bootstrap_vs_50: Mapping[float, dict],
    event_cross_delta: Mapping[float, Mapping[str, float]],
    within_delta: Mapping[float, float],
    cross_rps_delta: Mapping[float, float],
    baseline_sd: float = 50.0,
    within_tolerance: float = 0.001,
) -> dict:
    """Apply the pre-registered prior-SD decision rule (D7).

    ``SD* = argmin_sd cross_ll[sd]`` with ties within 1e-12 resolved
    to the smaller SD. The default changes to ``SD*`` only if all of:
    (a) ``SD* != baseline_sd``; (b) the ``ci95_high`` of the bootstrap
    ``map_log_loss`` delta (``SD*`` minus baseline) on
    ``cross_region`` is ``< 0``; (c) the point ``map_log_loss`` delta
    on every event's cross rows is ``<= 0``; (d) the point
    ``map_log_loss`` delta on ``within_region`` is ``<=
    within_tolerance``; (e) the point ``map_rps`` delta on
    ``cross_region`` is ``<= 0``.

    Args:
        cross_ll: Mapping SD -> pooled cross-region temperature mean
            map log loss.
        bootstrap_vs_50: Mapping SD -> bootstrap delta dict (from
            :func:`paired_bootstrap_delta`) for map log loss on
            ``cross_region``.
        event_cross_delta: Mapping SD -> event name -> point map log
            loss delta on that event's cross rows.
        within_delta: Mapping SD -> point map log loss delta on
            ``within_region``.
        cross_rps_delta: Mapping SD -> point map RPS delta on
            ``cross_region``.
        baseline_sd: The current default SD; must be a key of
            ``cross_ll``.
        within_tolerance: Maximum allowed within-region harm.

    Returns:
        A dict with ``best_observed_sd``, ``recommended_sd``,
        ``change_default`` (bool), ``checks`` (name -> ``{"value",
        "pass"}``) and ``reason`` (``"best_is_baseline"``,
        ``"change_default"`` or ``"failed:<names>"``).

    Raises:
        ValueError: If ``baseline_sd`` is not a key of ``cross_ll``,
            or ``cross_ll`` is empty.
    """
    if not cross_ll:
        raise ValueError("cross_ll must not be empty")
    if baseline_sd not in cross_ll:
        raise ValueError(
            f"baseline_sd {baseline_sd!r} is not among the cross_ll "
            f"keys {sorted(cross_ll)}"
        )
    min_value = min(cross_ll.values())
    tied = [
        sd
        for sd, value in cross_ll.items()
        if value <= min_value + _SD_TIE_TOL
    ]
    best_sd = min(tied)
    if best_sd == baseline_sd:
        checks = {
            "different_from_baseline": {
                "value": float(best_sd),
                "pass": False,
            },
            "cross_ci95_high_lt_0": {"value": None, "pass": False},
            "event_cross_point_le_0": {"value": {}, "pass": False},
            "within_region_delta_le_tolerance": {
                "value": within_delta.get(baseline_sd),
                "pass": False,
            },
            "cross_rps_delta_le_0": {
                "value": cross_rps_delta.get(baseline_sd),
                "pass": False,
            },
        }
        return {
            "best_observed_sd": float(best_sd),
            "recommended_sd": float(baseline_sd),
            "change_default": False,
            "checks": checks,
            "reason": "best_is_baseline",
        }
    ci95_high = bootstrap_vs_50[best_sd]["ci95_high"]
    events_delta = event_cross_delta[best_sd]
    within_value = within_delta[best_sd]
    rps_value = cross_rps_delta[best_sd]
    checks = {
        "different_from_baseline": {
            "value": float(best_sd),
            "pass": bool(best_sd != baseline_sd),
        },
        "cross_ci95_high_lt_0": {
            "value": ci95_high,
            "pass": bool(ci95_high is not None and ci95_high < 0.0),
        },
        "event_cross_point_le_0": {
            "value": dict(events_delta),
            "pass": bool(
                events_delta
                and all(
                    value is not None and value <= 0.0
                    for value in events_delta.values()
                )
            ),
        },
        "within_region_delta_le_tolerance": {
            "value": within_value,
            "pass": bool(
                within_value is not None
                and within_value <= within_tolerance
            ),
        },
        "cross_rps_delta_le_0": {
            "value": rps_value,
            "pass": bool(rps_value is not None and rps_value <= 0.0),
        },
    }
    change_default = all(
        check["pass"] for check in checks.values()
    )
    failed = [
        name for name, check in checks.items() if not check["pass"]
    ]
    if change_default:
        reason = "change_default"
    else:
        reason = "failed:" + ",".join(failed)
    return {
        "best_observed_sd": float(best_sd),
        "recommended_sd": (
            float(best_sd) if change_default else float(baseline_sd)
        ),
        "change_default": bool(change_default),
        "checks": checks,
        "reason": reason,
    }


def region_side_breakdown(
    frame: pd.DataFrame,
    p_a: np.ndarray,
    a_won: np.ndarray,
    team_regions: Mapping[str, str],
) -> dict:
    """Break down cross-region predictions by the league-region side (D8).

    For each league region ``r`` in ``team_regions``'s values, selects
    the ``pair_kind == "cross"`` rows where exactly one team is in
    ``r``, orients each row to that side (``p_r = p_A`` when team 1 is
    in ``r``, else ``1 - p_A``; ``won_r`` matches), and reports the
    map count, mean predicted probability, observed win rate, gap
    (``observed - mean_p``) and binary log loss. ``calibration_slope``
    is ``None`` when ``n < 10`` (via :func:`calibration_slope`).

    Args:
        frame: The row table; needs ``team1_id``, ``team2_id`` and
            ``pair_kind`` columns.
        p_a: Predicted P(side A / team 1 wins) per row.
        a_won: Whether side A / team 1 won per row.
        team_regions: Mapping from team id to its league region.

    Returns:
        A dict mapping every region in ``sorted(set(team_regions
        .values()))`` to ``{"n_maps", "mean_p", "observed", "gap",
        "binary_log_loss", "calibration_slope"}``. An empty region has
        ``n_maps == 0`` and ``None`` metrics.

    Raises:
        ValueError: If ``p_a``, ``a_won`` and ``frame`` lengths
            disagree.
        KeyError: If a required column is missing.
    """
    p = np.asarray(p_a, dtype=float)
    a = np.asarray(a_won, dtype=bool)
    if p.shape != a.shape:
        raise ValueError(
            f"p_a has {p.shape[0]} entries but a_won has {a.shape[0]}"
        )
    if p.shape[0] != len(frame):
        raise ValueError(
            f"p_a has {p.shape[0]} entries but frame has {len(frame)}"
        )
    pair_kind = frame["pair_kind"].to_numpy()
    is_cross = pair_kind == "cross"
    team1_regions = [
        team_regions.get(team_id)
        for team_id in frame["team1_id"].tolist()
    ]
    team2_regions = [
        team_regions.get(team_id)
        for team_id in frame["team2_id"].tolist()
    ]
    region1 = np.asarray(
        [region is not None for region in team1_regions], dtype=bool
    )
    region2 = np.asarray(
        [region is not None for region in team2_regions], dtype=bool
    )
    out: dict[str, dict] = {}
    for region in sorted(set(team_regions.values())):
        side1 = np.asarray(
            [value == region for value in team1_regions], dtype=bool
        )
        side2 = np.asarray(
            [value == region for value in team2_regions], dtype=bool
        )
        mask = is_cross & region1 & region2 & (side1 ^ side2)
        indices = np.flatnonzero(mask)
        n_maps = int(indices.shape[0])
        if n_maps == 0:
            out[region] = {
                "n_maps": 0,
                "mean_p": None,
                "observed": None,
                "gap": None,
                "binary_log_loss": None,
                "calibration_slope": None,
            }
            continue
        is_team1 = side1[indices]
        p_r = np.where(is_team1, p[indices], 1.0 - p[indices])
        won_r = np.where(is_team1, a[indices], ~a[indices])
        mean_p = float(np.mean(p_r))
        observed = float(np.mean(won_r))
        clipped = np.clip(
            p_r, _BINARY_CLIP_EPS, 1.0 - _BINARY_CLIP_EPS
        )
        losses = np.where(
            won_r, -np.log(clipped), -np.log(1.0 - clipped)
        )
        out[region] = {
            "n_maps": n_maps,
            "mean_p": mean_p,
            "observed": observed,
            "gap": float(observed - mean_p),
            "binary_log_loss": float(np.mean(losses)),
            "calibration_slope": calibration_slope(p_r, won_r),
        }
    return out


def decide_region_feature(
    candidates: Sequence[str],
    baseline_name: str,
    cross_ll: Mapping[str, float | None],
    cross_ll_bootstrap: Mapping[str, Mapping],
    cross_rps_delta: Mapping[str, float | None],
    international_ll_delta: Mapping[str, float | None],
    within_ll_delta: Mapping[str, float | None],
    event_cross_delta: Mapping[
        str, Mapping[str, float | None]
    ],
    cross_ece: Mapping[str, float | None],
    within_tolerance: float = 0.001,
    event_tolerance: float = 0.002,
    *,
    all_ll_bootstrap: Mapping[str, Mapping] | None = None,
    cross_ll_delta: Mapping[str, float | None] | None = None,
) -> dict:
    """Apply the pre-registered M48/M48b region-feature adoption rule.

    For every candidate ``c``, relative to ``baseline_name`` (all
    values are temperature-kind map-level quantities on the current
    corpus):

    - R1: bootstrap ``cross_region`` ``map_log_loss`` delta
      ``ci95_high < 0``; when ``all_ll_bootstrap`` and
      ``cross_ll_delta`` are given, the stored key is instead
      ``R1_cross_or_all_ci95_high_lt_0`` and R1 passes when the cross
      CI high is < 0, or when the all-region CI high is < 0 and the
      cross log-loss point delta is <= 0 (any ``None`` in a branch
      fails that branch);
    - R2: ``cross_region`` RPS point delta ``<= 0``;
    - R3: ``international`` log loss point delta ``<= 0``;
    - R4: ``within_region`` log loss point delta ``<=
      within_tolerance`` (default 0.001);
    - R5: every international event's cross log loss point delta
      ``<= event_tolerance`` (default 0.002); an empty event mapping
      passes and is recorded with ``"vacuous": true``;
    - R6: ``cross_region`` ECE(c) ``<=`` ECE(baseline).

    Any ``None`` value fails its check. Among candidates passing all
    six, the adopted arm is the one with the lowest ``cross_region``
    log loss; a tie within 1e-12 goes to the earlier candidate in
    ``candidates`` order. If none passes, ``adopted`` is ``None``.

    Args:
        candidates: Candidate config names in tie-break order.
        baseline_name: The baseline config name. ``cross_ece`` must
            include its key.
        cross_ll: Candidate -> ``cross_region`` log loss.
        cross_ll_bootstrap: Candidate -> bootstrap ``map_log_loss``
            delta dict (with ``ci95_high``) on ``cross_region``.
        cross_rps_delta: Candidate -> ``cross_region`` RPS point delta.
        international_ll_delta: Candidate -> ``international`` log
            loss point delta.
        within_ll_delta: Candidate -> ``within_region`` log loss point
            delta.
        event_cross_delta: Candidate -> event name -> cross log loss
            point delta.
        cross_ece: Config name -> ``cross_region`` ECE (candidates and
            the baseline).
        within_tolerance: R4 tolerance.
        event_tolerance: R5 per-event tolerance.
        all_ll_bootstrap: Optional candidate -> bootstrap ``map`` /
            ``all`` ``map_log_loss`` delta dict (with ``ci95_high``),
            enabling the M48b cross-or-all R1 variant.
        cross_ll_delta: Optional candidate -> ``cross_region`` log-loss
            point delta used by the cross-or-all R1 variant.

    Returns:
        A dict with ``adopted`` (str or ``None``), ``passing`` (list
        of names in candidate order), ``checks`` (candidate -> check
        name -> ``{"value", "pass"}``; the R5 entry carries
        ``"vacuous": true`` only when the candidate's event mapping is
        empty) and ``reason`` (``"adopted:<name>"`` or
        ``"no_candidate_passed"``).

    Raises:
        ValueError: If ``candidates`` is empty, contains
            ``baseline_name``, or ``cross_ece`` lacks the baseline key;
            or if exactly one of ``all_ll_bootstrap`` and
            ``cross_ll_delta`` is provided.
    """
    if len(candidates) == 0:
        raise ValueError("candidates must not be empty")
    if baseline_name in candidates:
        raise ValueError(
            f"candidates must not contain baseline {baseline_name!r}"
        )
    if baseline_name not in cross_ece:
        raise ValueError(
            f"cross_ece is missing baseline {baseline_name!r}"
        )
    if (all_ll_bootstrap is None) != (cross_ll_delta is None):
        raise ValueError(
            "all_ll_bootstrap and cross_ll_delta must either both be "
            "given or both be None"
        )
    r1_cross_or_all = all_ll_bootstrap is not None
    r1_key = (
        "R1_cross_or_all_ci95_high_lt_0"
        if r1_cross_or_all
        else "R1_cross_ci95_high_lt_0"
    )
    baseline_ece = cross_ece[baseline_name]
    checks: dict[str, dict] = {}
    passing: list[str] = []
    for candidate in candidates:
        ci_entry = cross_ll_bootstrap.get(candidate, {})
        ci_high = (
            ci_entry.get("ci95_high")
            if isinstance(ci_entry, Mapping)
            else None
        )
        if r1_cross_or_all:
            all_entry = all_ll_bootstrap.get(candidate, {})
            all_high = (
                all_entry.get("ci95_high")
                if isinstance(all_entry, Mapping)
                else None
            )
            cross_delta = cross_ll_delta.get(candidate)
            r1_value: object = {
                "cross_ci95_high": ci_high,
                "all_ci95_high": all_high,
                "cross_delta": cross_delta,
            }
            r1_pass = (
                ci_high is not None and ci_high < 0.0
            ) or (
                all_high is not None
                and all_high < 0.0
                and cross_delta is not None
                and cross_delta <= 0.0
            )
        else:
            r1_value = ci_high
            r1_pass = ci_high is not None and ci_high < 0.0
        rps_value = cross_rps_delta.get(candidate)
        intl_value = international_ll_delta.get(candidate)
        within_value = within_ll_delta.get(candidate)
        event_map = event_cross_delta.get(candidate)
        if isinstance(event_map, Mapping):
            event_value: dict | None = dict(event_map)
            event_pass = all(
                value is not None and value <= event_tolerance
                for value in event_value.values()
            )
            vacuous = len(event_value) == 0
        else:
            event_value = None
            event_pass = False
            vacuous = False
        if vacuous:
            r5_entry = {
                "value": event_value,
                "pass": True,
                "vacuous": True,
            }
        else:
            r5_entry = {
                "value": event_value,
                "pass": bool(event_pass),
            }
        ece_value = cross_ece.get(candidate)
        candidate_checks = {
            r1_key: {
                "value": r1_value,
                "pass": bool(r1_pass),
            },
            "R2_cross_rps_delta_le_0": {
                "value": rps_value,
                "pass": bool(
                    rps_value is not None and rps_value <= 0.0
                ),
            },
            "R3_international_ll_delta_le_0": {
                "value": intl_value,
                "pass": bool(
                    intl_value is not None and intl_value <= 0.0
                ),
            },
            "R4_within_ll_delta_le_tol": {
                "value": within_value,
                "pass": bool(
                    within_value is not None
                    and within_value <= within_tolerance
                ),
            },
            "R5_event_cross_le_tol": r5_entry,
            "R6_cross_ece_le_baseline": {
                "value": ece_value,
                "pass": bool(
                    ece_value is not None
                    and baseline_ece is not None
                    and ece_value <= baseline_ece
                ),
            },
        }
        checks[candidate] = candidate_checks
        if all(
            check["pass"] for check in candidate_checks.values()
        ):
            passing.append(candidate)
    eligible = [
        name for name in passing if cross_ll.get(name) is not None
    ]
    adopted: str | None = None
    if eligible:
        min_value = min(float(cross_ll[name]) for name in eligible)
        for name in eligible:
            if float(cross_ll[name]) <= min_value + _SD_TIE_TOL:
                adopted = name
                break
    reason = (
        f"adopted:{adopted}"
        if adopted is not None
        else "no_candidate_passed"
    )
    return {
        "adopted": adopted,
        "passing": passing,
        "checks": checks,
        "reason": reason,
    }


def map_row_losses(
    probs: np.ndarray, y: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute per-row map losses for the paired bootstrap (D10).

    Args:
        probs: An ``(n, 4)`` array of four-way probabilities.
        y: The ``(n,)`` true outcome ordinals.

    Returns:
        A dict with :class:`numpy.ndarray` values aligned to the rows:
        ``map_rps``, ``map_log_loss`` and ``map_binary_log_loss``
        (the binary loss with ``p_A`` clipped to ``[1e-12, 1 - 1e-12]``).
        An empty input yields empty arrays.

    Raises:
        ValueError: If the shapes disagree or a row fails
            ``utils.scoring`` validation (propagated).
    """
    probs_arr = np.asarray(probs, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    if probs_arr.ndim != 2 or probs_arr.shape[1] != 4:
        raise ValueError(
            f"probs must be an (n, 4) array, got shape "
            f"{probs_arr.shape}"
        )
    if probs_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"probs has {probs_arr.shape[0]} rows but y has "
            f"{y_arr.shape[0]}"
        )
    n_rows = probs_arr.shape[0]
    if n_rows == 0:
        empty = np.zeros(0, dtype=float)
        return {
            "map_rps": empty,
            "map_log_loss": empty.copy(),
            "map_binary_log_loss": empty.copy(),
        }
    rps_values = np.asarray(
        [
            scoring.rps(probs_arr[i].tolist(), int(y_arr[i]))
            for i in range(n_rows)
        ],
        dtype=float,
    )
    ll_values = np.asarray(
        [
            scoring.log_loss(probs_arr[i].tolist(), int(y_arr[i]))
            for i in range(n_rows)
        ],
        dtype=float,
    )
    p_a = np.clip(
        probs_arr[:, 0] + probs_arr[:, 1],
        _BINARY_CLIP_EPS,
        1.0 - _BINARY_CLIP_EPS,
    )
    a_won = y_arr < 2
    binary_values = np.where(
        a_won, -np.log(p_a), -np.log(1.0 - p_a)
    )
    return {
        "map_rps": rps_values,
        "map_log_loss": ll_values,
        "map_binary_log_loss": binary_values,
    }


def series_row_losses(series_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute per-row series losses for the paired bootstrap (D10).

    Args:
        series_df: The series prediction table from
            :func:`build_series_predictions`.

    Returns:
        A dict with :class:`numpy.ndarray` values aligned to
        ``series_df``: ``series_rps`` and ``series_log_loss``. An
        empty frame yields empty arrays.

    Raises:
        ValueError: If a row fails ``utils.scoring`` validation
            (propagated).
        KeyError: If ``probs`` or ``true_index`` is missing.
    """
    n_rows = len(series_df)
    if n_rows == 0:
        empty = np.zeros(0, dtype=float)
        return {
            "series_rps": empty,
            "series_log_loss": empty.copy(),
        }
    true_indices = series_df["true_index"].to_numpy(dtype=int)
    rps_values: list[float] = []
    ll_values: list[float] = []
    for i in range(n_rows):
        probs = np.asarray(
            series_df["probs"].iloc[i], dtype=float
        ).tolist()
        rps_values.append(scoring.rps(probs, int(true_indices[i])))
        ll_values.append(
            scoring.log_loss(probs, int(true_indices[i]))
        )
    return {
        "series_rps": np.asarray(rps_values, dtype=float),
        "series_log_loss": np.asarray(ll_values, dtype=float),
    }
