"""M45 (task 151) pre-registered 2026 season holdout.

Scores every played 2026 ``world_multi`` map under the protocol fixed
in task 151's plan before any 2026 result existed (P1-P8, D1-D7).

Protocol summary:

- **P1 corpus**: ``world_multi`` truncated to matches dated before
  :data:`HOLDOUT_END` (``2027-01-01``); the held-out season H26 is
  every played map row dated in ``[2026-01-01, 2027-01-01)``.
- **P2 arms** (fixed order): ``base`` (current ``m48_sep_wide`` form
  with flat priors), ``era_d00`` (BASE plus ``MapScopePolicy("era",
  0.0)``) and ``hl730`` (BASE plus ``half_life_days=730.0``,
  reference only, never selected).
- **P3 modes**: walk-forward weekly windows from ``2026-01-01``
  (decision mode), frozen cross-season single window, and a
  within-season tail from :data:`TAIL_START`.
- **P4 metric**: temperature-arm four-way map log loss (secondary
  metrics and the ordinal arm reported only).
- **P5 bootstrap**: paired match-cluster bootstrap, 10 000 draws,
  base seed 2026, one shared draw matrix per subset of H26.
- **P6 decision**: era_d00 PASS iff H1 (WF log-loss delta point < 0
  and CI95 high < 0), H2 (WF RPS delta point <= 0) and H3 (FZ
  log-loss delta point <= 0); otherwise a deterministic fail grade.
- **P7 gaps**: ``gap_tail`` (FZ - WT on tail rows) and ``gap_walk``
  (FZ - WF on H26) per arm, plus the weighting deltas.
- **P8 single decisive run**: no model is fitted or scored on any 2026
  row before the one decisive launch; checkpoints resume identically.

**D1**: ``utils/splits.py`` is not extended. The frozen holdout's
training set is asserted equal to
``splits.split_matches_before(match_dates, "2026-01-01")``'s train set.

**Nothing live changes**: the existing live model, feature path,
serving wiring and ``drivers/predict.py`` are untouched.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from drivers.evaluate_region_splits import (
    _sanitize_json,
    _window_mask,
    build_feature_rows,
    load_tables,
    make_model_form_config,
)
from drivers.tune_temporal_policy import (
    EXPECTED_FORM,
    HALF_LIFE_GRID,
    KINDS,
    MAP_SCOPE_GRID,
    METRICS,
    ConfigSpec,
    _apply_first_blood_exclusion,
    _assert_same_v_rows,
    _checkpoint_keys,
    _ensure_checkpoint,
    _first_n_mask,
    _git_head,
    _params_dict,
    _standard_error,
    _v_row_keys,
    compute_inputs_sha256,
    resolve_adopted_form_name,
    truncate_tables,
)
from evaluation import region_splits
from models import _shared
from utils import asof, splits
from utils import config as config_module

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
HOLDOUT_START = "2026-01-01"
HOLDOUT_END = "2027-01-01"
REFIT_DAYS = 7
TAIL_START = "2026-08-19"
TAIL_TEST_FRAC = splits.DEFAULT_TEST_FRAC
EARLY_2026_CUTOFF = "2026-03-16"
REFERENCE_HALF_LIFE = 730.0
MODES = ("walk_forward", "frozen", "within_tail")
BOOTSTRAP_DRAWS = 10000
SEED = 2026

ARMS = (
    (
        "base",
        {
            "half_life_days": None,
            "season_policy": None,
            "map_scope_policy": None,
        },
    ),
    (
        "era_d00",
        {
            "half_life_days": None,
            "season_policy": None,
            "map_scope_policy": dict(MAP_SCOPE_GRID)["era_d00"],
        },
    ),
    (
        "hl730",
        {
            "half_life_days": REFERENCE_HALF_LIFE,
            "season_policy": None,
            "map_scope_policy": None,
        },
    ),
)

SUBSET_OFFSETS = {
    "all": 0,
    "early_2026": 1,
    "rest_2026": 2,
    "first_n": 3,
    "within_region": 4,
    "cross_region": 5,
    "international": 6,
    "tail": 7,
}

DECISION_RULE = (
    "Delta = era_d00 - base. H1 (superiority): "
    "Delta_WF(map_log_loss).point < 0 and ci95_high < 0. "
    "H2 (secondary-metric agreement): Delta_WF(map_rps).point <= 0. "
    "H3 (cross-season agreement): Delta_FZ(map_log_loss).point <= 0. "
    "PASS iff H1 and H2 and H3. Otherwise FAIL, graded in order: "
    "fail_contradicted if Delta_WF(map_log_loss).point >= 0; else "
    "fail_inconclusive if ci95_high >= 0; else fail_guard."
)

CAVEATS = {
    "base_form_tuned_on_2026": (
        "m48_sep_wide (and its features and priors) was chosen on 2026 "
        "data in M48-M50b (world2026/world). 2026 is untouched only "
        "with respect to M43.5's configs. The absolute BASE losses and "
        "the generalisation gap are therefore optimistic. The "
        "era_d00-vs-BASE comparison is conservative for era_d00."
    ),
    "era_config_timing": (
        "The 2026 era boundaries came from whole-corpus veto evidence "
        "(task 146) and map pools are public ex ante (150 review A1), "
        "but the test assumes perfectly timed era config for the "
        "first match of a new pool."
    ),
    "flat_priors": (
        "Tier-2 data is not loaded; all arms use flat cold-start priors "
        "(initial_ratings=None), while live trains with in-corpus "
        "priors."
    ),
    "world_multi_not_live_corpus": (
        "Live trains on world (2026 only). This holdout measures "
        "world_multi-trained forms."
    ),
    "map_level_only": (
        "Scoring is map-level only; it covers the 7 Bo5 Grand-Final "
        "veto-order exceptions and series-level metrics (M42)."
    ),
    "serving_not_wired": (
        "models._shared.build_feature_vector has no MapScopePolicy; "
        "adopting era_d00 would need a separate serving-wiring task."
    ),
    "winners_curse_and_power": (
        "Assuming the CV effect is true (-0.000195) and SE scales to "
        "the 2026 size (~0.000136), z is about 1.43 and P(H1) is about "
        "0.30; at half that effect P(H1) is about 0.12. A FAIL means "
        "'not adopted', not 'proven harmful'."
    ),
    "holdout_spent": (
        "2026 is spent as a holdout either way. No later task may "
        "retest an M43.5 variant on 2026 as held out."
    ),
    "region_offset_not_threaded": (
        "The region-offset path (fold_prior_sd > 0) is inherited "
        "unchanged and not threaded with SeasonPolicy (147 caveat)."
    ),
}


@dataclass(frozen=True)
class HoldoutInputs:
    """Prepared, truncated holdout inputs shared by every mode.

    Args:
        tables: The truncated ``(matches, maps, labels,
            player_map_stats, veto_actions)`` 5-tuple (after any
            first-blood exclusion fallback).
        played_rows: Played feature rows for the truncated corpus.
        match_dates: The truncated matches table with only
            ``match_id`` and ``date``.
        excluded_maps: Maps dropped by the first-blood exclusion
            fallback (empty when it did not fire).
        truncation: The before/after row counts from
            ``truncate_tables``.
        series_exclusions: Series-level exclusion record from
            ``build_feature_rows`` (does not affect map scoring).
        h26_rows: Played rows dated in the holdout span, in canonical
            played-row order.
        x_base: The BASE design matrix over ``played_rows``.
        base_feature_seconds: Wall time to build ``x_base``.
        form_name: The model form name.
        form: The ``ModelFormSpec`` for ``form_name``.

    Attributes:
        tables: Truncated five-table tuple.
        played_rows: Played feature rows.
        match_dates: Truncated match dates table.
        excluded_maps: First-blood dropped maps.
        truncation: Truncation row counts.
        series_exclusions: Series-level exclusions dict.
        h26_rows: Held-out season rows.
        x_base: BASE design matrix.
        base_feature_seconds: BASE matrix build seconds.
        form_name: Model form name.
        form: Model form spec.

    Returns:
        Nothing (a frozen dataclass constructed by callers).

    Raises:
        Nothing (no validation in the dataclass).
    """

    tables: tuple[pd.DataFrame, ...]
    played_rows: pd.DataFrame
    match_dates: pd.DataFrame
    excluded_maps: tuple[dict, ...]
    truncation: dict
    series_exclusions: dict
    h26_rows: pd.DataFrame
    x_base: np.ndarray
    base_feature_seconds: float
    form_name: str
    form: object


def _arm_config_spec(
    mode: str, arm_name: str, params: Mapping[str, object]
) -> ConfigSpec:
    """Build the checkpoint ConfigSpec for one arm in one mode.

    Args:
        mode: The evaluation mode name.
        arm_name: The arm name (``base``/``era_d00``/``hl730``).
        params: The arm params mapping with ``half_life_days``,
            ``season_policy`` and ``map_scope_policy``.

    Returns:
        A :class:`ConfigSpec` named ``f"{mode}__{arm_name}"`` with
        family ``season_holdout`` and label ``arm_name``.

    Raises:
        Nothing (missing keys default to ``None``).
    """
    return ConfigSpec(
        name=f"{mode}__{arm_name}",
        family="season_holdout",
        label=arm_name,
        half_life_days=params.get("half_life_days"),
        season_policy=params.get("season_policy"),
        map_scope_policy=params.get("map_scope_policy"),
    )


def prepare_holdout_inputs(
    tables: Sequence[pd.DataFrame],
    *,
    holdout_start: str,
    holdout_end: str,
    form_name: str,
) -> HoldoutInputs:
    """Truncate tables, build rows and the BASE matrix, select H26.

    Mirrors ``tune_temporal_policy.run_tune`` preparation exactly:
    truncate to ``holdout_end``, build feature rows, keep played rows,
    and build the BASE design matrix with the first-blood exclusion
    fallback applied only when building raises ``ValueError``.

    Args:
        tables: The ``(matches, maps, labels, player_map_stats,
            veto_actions)`` 5-tuple from ``load_tables``.
        holdout_start: Inclusive holdout span start date string.
        holdout_end: Exclusive truncation and holdout span end string.
        form_name: The model form name (a key of
            ``models._shared.MODEL_FORM_SPECS``).

    Returns:
        A :class:`HoldoutInputs` with the truncated tables, played
        rows, match dates, exclusions, truncation counts, H26 rows,
        BASE matrix and its build seconds.

    Raises:
        ValueError: If ``holdout_start``/``holdout_end`` are invalid,
            truncation or feature building fails, the first-blood
            fallback drops nothing, or H26 has no played rows.
        KeyError: If a required table or column is missing
            (propagated).
    """
    truncated, truncation_counts = truncate_tables(
        tables, holdout_end
    )
    matches_df, maps_df, labels_df, pms_df, veto_df = truncated
    form = _shared.MODEL_FORM_SPECS[form_name]

    def _prepare_played_rows() -> tuple[
        pd.DataFrame, pd.DataFrame, dict
    ]:
        """Build played feature rows and match dates from current tables.

        Args:
            Nothing (reads the enclosing truncated tables).

        Returns:
            A ``(played_rows, match_dates, exclusions)`` tuple.

        Raises:
            ValueError: Propagated from ``build_feature_rows``.
            KeyError: If a required column is missing (propagated).
        """
        feature_rows, _series, exclusions = build_feature_rows(
            matches_df, maps_df, labels_df, veto_df
        )
        played_mask = feature_rows["is_played"].to_numpy(dtype=bool)
        played = feature_rows.loc[played_mask].reset_index(
            drop=True
        )
        dates = matches_df[
            [asof.MATCH_ID_COL, asof.DATE_COL]
        ].reset_index(drop=True)
        return played, dates, exclusions

    played_rows, match_dates, series_exclusions = (
        _prepare_played_rows()
    )
    excluded_maps: list[dict] = []

    def _build_base_matrix() -> tuple[np.ndarray, float]:
        """Build the unweighted BASE design matrix and time it.

        Args:
            Nothing (reads the enclosing form, tables and played rows).

        Returns:
            A ``(matrix, feature_seconds)`` tuple.

        Raises:
            ValueError: Propagated from the feature builder.
            KeyError: If a required column is missing (propagated).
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
        feature_start = time.perf_counter()
        matrix = config.feature_fn(played_rows)
        return matrix, time.perf_counter() - feature_start

    try:
        x_base, base_feature_seconds = _build_base_matrix()
    except ValueError:
        maps_kept, labels_kept, pms_kept, dropped = (
            _apply_first_blood_exclusion(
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
        played_rows, match_dates, series_exclusions = (
            _prepare_played_rows()
        )
        x_base, base_feature_seconds = _build_base_matrix()

    parsed_played = asof.parse_date_column(
        played_rows[asof.DATE_COL]
    )
    start_ts = asof.parse_query_date(holdout_start)
    end_ts = asof.parse_query_date(holdout_end)
    h26_mask = (
        (parsed_played >= start_ts) & (parsed_played < end_ts)
    ).to_numpy(dtype=bool)
    h26_rows = played_rows.loc[h26_mask].reset_index(drop=True)
    if len(h26_rows) == 0:
        raise ValueError(
            f"holdout [{holdout_start}, {holdout_end}) has no "
            "played rows"
        )
    truncated_tables = (
        matches_df,
        maps_df,
        labels_df,
        pms_df,
        veto_df,
    )
    return HoldoutInputs(
        tables=truncated_tables,
        played_rows=played_rows,
        match_dates=match_dates,
        excluded_maps=tuple(excluded_maps),
        truncation=truncation_counts,
        series_exclusions=series_exclusions,
        h26_rows=h26_rows,
        x_base=x_base,
        base_feature_seconds=float(base_feature_seconds),
        form_name=str(form_name),
        form=form,
    )


def compute_tail_start(
    match_dates: pd.DataFrame,
    holdout_start: str,
    holdout_end: str,
    test_frac: float,
) -> str:
    """Compute the within-season tail start by the P3 split rule.

    Takes the matches dated in ``[holdout_start, holdout_end)``, runs
    ``utils.splits.split_matches`` with ``test_frac``, and returns the
    calendar day (``YYYY-MM-DD``) of the earliest test match. Same-day
    ties therefore all fall in the tail.

    Args:
        match_dates: Matches table with ``match_id`` and ``date``.
        holdout_start: Inclusive holdout span start string.
        holdout_end: Exclusive holdout span end string.
        test_frac: Test fraction passed to ``split_matches``.

    Returns:
        The ISO ``YYYY-MM-DD`` start day of the tail.

    Raises:
        ValueError: If the span has no matches, ``test_frac`` is out of
            range, the split leaves too few training matches, or dates
            are unparseable (propagated from ``split_matches`` or
            ``utils.asof``).
        KeyError: If ``match_id`` or ``date`` is missing (propagated).
    """
    parsed = asof.parse_date_column(match_dates[asof.DATE_COL])
    start_ts = asof.parse_query_date(holdout_start)
    end_ts = asof.parse_query_date(holdout_end)
    mask = (
        (parsed >= start_ts) & (parsed < end_ts)
    ).to_numpy(dtype=bool)
    season = match_dates.loc[
        mask, [asof.MATCH_ID_COL, asof.DATE_COL]
    ].reset_index(drop=True)
    split = splits.split_matches(
        season, test_frac=float(test_frac)
    )
    test_ids = set(
        split.loc[split["split"] == "test", "match_id"].tolist()
    )
    test_rows = season.loc[
        season[asof.MATCH_ID_COL].isin(test_ids)
    ]
    test_dates = asof.parse_date_column(test_rows[asof.DATE_COL])
    earliest = test_dates.min().normalize()
    return earliest.strftime("%Y-%m-%d")


def build_mode_windows(
    match_dates: pd.DataFrame,
    mode: str,
    *,
    holdout_start: str,
    holdout_end: str,
    tail_start: str,
    refit_days: int,
) -> list[region_splits.EvalWindow]:
    """Build the evaluation windows for one pre-registered mode.

    ``walk_forward`` uses weekly windows from ``holdout_start`` with
    ``refit_days``; ``frozen`` uses one 365-day window from
    ``holdout_start`` clamped to ``holdout_end``; ``within_tail`` uses
    one window from ``tail_start`` to ``holdout_end``.

    Args:
        match_dates: Matches table with ``match_id`` and ``date``.
        mode: One of :data:`MODES`.
        holdout_start: Inclusive holdout span start string.
        holdout_end: Exclusive holdout span end string.
        tail_start: Within-season tail start string.
        refit_days: Walk-forward window length in days.

    Returns:
        The list of :class:`EvalWindow` for the mode (exactly one for
        ``frozen`` and ``within_tail``).

    Raises:
        ValueError: If ``mode`` is unknown; the window span is not
            positive; ``build_windows`` fails; or ``frozen`` /
            ``within_tail`` did not produce exactly one window.
    """
    if mode == "walk_forward":
        return region_splits.build_windows(
            match_dates,
            holdout_start,
            int(refit_days),
            eval_end=holdout_end,
        )
    if mode == "frozen":
        windows = region_splits.build_windows(
            match_dates,
            holdout_start,
            365,
            eval_end=holdout_end,
        )
        if len(windows) != 1:
            raise ValueError(
                "frozen mode expected exactly 1 window, got "
                f"{len(windows)}"
            )
        return windows
    if mode == "within_tail":
        start_ts = asof.parse_query_date(tail_start)
        end_ts = asof.parse_query_date(holdout_end)
        span_days = int((end_ts - start_ts).days)
        if span_days < 1:
            raise ValueError(
                "within_tail span must be at least 1 day, got "
                f"{span_days}"
            )
        windows = region_splits.build_windows(
            match_dates,
            tail_start,
            span_days,
            eval_end=holdout_end,
        )
        if len(windows) != 1:
            raise ValueError(
                "within_tail mode expected exactly 1 window, got "
                f"{len(windows)}"
            )
        return windows
    raise ValueError(
        f"unknown mode {mode!r}; expected one of {MODES}"
    )


def mode_eval_rows(
    inputs: HoldoutInputs,
    mode: str,
    windows: Sequence[region_splits.EvalWindow],
) -> pd.DataFrame:
    """Select the validation rows for one mode through the window mask.

    Args:
        inputs: The prepared holdout inputs.
        mode: One of :data:`MODES`.
        windows: The mode's evaluation windows.

    Returns:
        The played rows inside the windows, in canonical order with a
        reset index (H26 for ``walk_forward`` and ``frozen``, its tail
        subset for ``within_tail``).

    Raises:
        ValueError: If ``mode`` is unknown or dates are unparseable
            (propagated from ``utils.asof``).
    """
    if mode not in MODES:
        raise ValueError(
            f"unknown mode {mode!r}; expected one of {MODES}"
        )
    parsed = asof.parse_date_column(
        inputs.played_rows[asof.DATE_COL]
    )
    mask = _window_mask(parsed, windows)
    return inputs.played_rows.loc[mask].reset_index(drop=True)


def assert_frozen_matches_season_split(
    match_dates: pd.DataFrame,
    windows: Sequence[region_splits.EvalWindow],
    holdout_start: str,
) -> None:
    """Assert the frozen window equals ``split_matches_before``.

    The frozen window's training match ids (dated strictly before its
    start) must equal ``split_matches_before(match_dates,
    holdout_start)``'s train ids, and its test ids (dated in
    ``[start, end)``) must equal that split's test ids.

    Args:
        match_dates: Matches table with ``match_id`` and ``date``.
        windows: The frozen mode windows (must contain exactly one).
        holdout_start: The calendar cutoff string for the season split.

    Returns:
        Nothing.

    Raises:
        ValueError: If ``windows`` does not contain exactly one
            window, or either the train or test match-id set differs
            from ``split_matches_before``'s split.
        KeyError: If ``match_id`` or ``date`` is missing (propagated).
    """
    if len(windows) != 1:
        raise ValueError(
            "frozen split assertion needs exactly 1 window, got "
            f"{len(windows)}"
        )
    window = windows[0]
    split = splits.split_matches_before(
        match_dates[[asof.MATCH_ID_COL, asof.DATE_COL]],
        holdout_start,
    )
    split_train = set(
        split.loc[split["split"] == "train", "match_id"].tolist()
    )
    split_test = set(
        split.loc[split["split"] == "test", "match_id"].tolist()
    )
    parsed = asof.parse_date_column(match_dates[asof.DATE_COL])
    ids = match_dates[asof.MATCH_ID_COL]
    window_train = set(
        ids.loc[
            (parsed < window.start).to_numpy(dtype=bool)
        ].tolist()
    )
    window_test = set(
        ids.loc[
            ((parsed >= window.start) & (parsed < window.end)).to_numpy(
                dtype=bool
            )
        ].tolist()
    )
    if window_train != split_train:
        raise ValueError(
            "frozen window train match ids differ from "
            "split_matches_before(HOLDOUT_START) train ids"
        )
    if window_test != split_test:
        raise ValueError(
            "frozen window test match ids differ from "
            "split_matches_before(HOLDOUT_START) test ids"
        )


def mode_fingerprint(
    mode: str,
    *,
    arms: Sequence[tuple[str, Mapping[str, object]]],
    windows: Sequence[region_splits.EvalWindow],
    holdout_start: str,
    holdout_end: str,
    tail_start: str | None,
    refit_days: int,
    form_name: str,
    git_head: str,
    inputs_sha256: Mapping[str, str] | None,
) -> dict:
    """Build the checkpoint fingerprint for one mode.

    Covers the schema, driver name, mode, holdout bounds, tail start,
    refit, window starts/ends, form name, git HEAD, input hashes and
    every arm's params.

    Args:
        mode: The evaluation mode name.
        arms: Sequence of ``(arm_name, params)`` pairs.
        windows: The mode's evaluation windows.
        holdout_start: Inclusive holdout span start string.
        holdout_end: Exclusive holdout span end string.
        tail_start: Within-season tail start string or ``None``.
        refit_days: Walk-forward window length in days.
        form_name: The model form name.
        git_head: The git HEAD string.
        inputs_sha256: Optional mapping of input path to sha256 hex.

    Returns:
        A JSON-serialisable plain dict fingerprint.

    Raises:
        Nothing.
    """
    normalized_inputs = (
        None
        if inputs_sha256 is None
        else {
            str(key): str(value)
            for key, value in sorted(inputs_sha256.items())
        }
    )
    return {
        "schema_version": int(SCHEMA_VERSION),
        "driver": "drivers.evaluate_season_holdout",
        "mode": str(mode),
        "holdout_start": str(holdout_start),
        "holdout_end": str(holdout_end),
        "tail_start": (
            None if tail_start is None else str(tail_start)
        ),
        "refit_days": int(refit_days),
        "windows": [
            {
                "index": int(window.index),
                "start": window.start.strftime("%Y-%m-%d"),
                "end": window.end.strftime("%Y-%m-%d"),
            }
            for window in windows
        ],
        "form_name": str(form_name),
        "git_head": str(git_head),
        "inputs_sha256": normalized_inputs,
        "arms": {
            str(name): _params_dict(
                _arm_config_spec(mode, str(name), params)
            )
            for name, params in arms
        },
    }


def run_mode(
    inputs: HoldoutInputs,
    mode: str,
    arms: Sequence[tuple[str, Mapping[str, object]]],
    *,
    checkpoint_dir: Path | str,
    windows: Sequence[region_splits.EvalWindow],
    eval_rows: pd.DataFrame,
    fingerprint: dict,
    x_cache: dict,
) -> dict[str, dict]:
    """Run or resume every arm of one mode from checkpoints.

    BASE and ``hl730`` share the BASE design matrix; any arm with a
    ``map_scope_policy`` builds its own matrix once via its own
    ``make_model_form_config(...).feature_fn`` and caches it in
    ``x_cache`` for reuse across modes.

    Args:
        inputs: The prepared holdout inputs.
        mode: The evaluation mode name.
        arms: Sequence of ``(arm_name, params)`` pairs.
        checkpoint_dir: Directory for per-checkpoint JSON files.
        windows: The mode's evaluation windows.
        eval_rows: The mode's canonical validation rows.
        fingerprint: The mode fingerprint recorded in checkpoints.
        x_cache: Mutable cache shared across modes mapping cache keys
            to ``(matrix, feature_seconds)`` pairs.

    Returns:
        A dict mapping arm name to its loaded/created checkpoint dict.

    Raises:
        ValueError: If ``mode`` is unknown; a map-scope arm would reuse
            the BASE matrix; a checkpoint's V row keys differ from
            ``eval_rows``; or evaluation fails (propagated from
            ``_ensure_checkpoint``).
        KeyError: If a required column is missing (propagated).
        OSError: If a checkpoint cannot be written.
    """
    if mode not in MODES:
        raise ValueError(
            f"unknown mode {mode!r}; expected one of {MODES}"
        )
    checkpoint_path = Path(checkpoint_dir)
    matches_df, maps_df, _labels_df, pms_df, _veto_df = inputs.tables
    results: dict[str, dict] = {}
    for arm_name, params in arms:
        name = str(arm_name)
        spec = _arm_config_spec(mode, name, params)
        policy = spec.map_scope_policy
        if policy is None:
            cache_key = "base"
        else:
            cache_key = (
                f"arm:{name}:{policy.scope}:{policy.discount}"
            )
        if cache_key not in x_cache:
            if policy is None:
                x_cache[cache_key] = (
                    inputs.x_base,
                    float(inputs.base_feature_seconds),
                )
            else:
                config = make_model_form_config(
                    inputs.form_name,
                    inputs.form,
                    matches_df,
                    maps_df,
                    pms_df,
                    season_policy=spec.season_policy,
                    half_life_days=spec.half_life_days,
                    map_scope_policy=policy,
                )
                feature_start = time.perf_counter()
                matrix = config.feature_fn(inputs.played_rows)
                elapsed = time.perf_counter() - feature_start
                x_cache[cache_key] = (matrix, float(elapsed))
        x_used, feature_seconds = x_cache[cache_key]
        if policy is not None and x_used is inputs.x_base:
            raise ValueError(
                "map-scope arm must not reuse the BASE design matrix"
            )
        checkpoint, _maybe_x = _ensure_checkpoint(
            spec,
            checkpoint_dir=checkpoint_path,
            fingerprint=fingerprint,
            form_name=inputs.form_name,
            form=inputs.form,
            matches_df=matches_df,
            maps_df=maps_df,
            pms_df=pms_df,
            played_rows=inputs.played_rows,
            match_dates=inputs.match_dates,
            windows=windows,
            eval_rows=eval_rows,
            X=x_used,
            feature_seconds=float(feature_seconds),
        )
        results[name] = checkpoint
    expected_keys = _v_row_keys(eval_rows)
    for arm_name, checkpoint in results.items():
        _assert_same_v_rows(
            expected_keys,
            _checkpoint_keys(checkpoint),
            arm_name,
        )
    return results


def subset_masks(
    eval_rows: pd.DataFrame,
    tail_start: str,
    early_cutoff: str,
) -> dict[str, np.ndarray]:
    """Return the P5 boolean subset masks aligned to ``eval_rows``.

    Subsets in :data:`SUBSET_OFFSETS` order: ``all``, ``early_2026``
    (date < ``early_cutoff``), ``rest_2026`` (complement), ``first_n``
    (``tune_temporal_policy._first_n_mask``), ``within_region``,
    ``cross_region``, ``international`` (via
    ``region_splits.subset_mask``) and ``tail`` (date >=
    ``tail_start``).

    Args:
        eval_rows: The validation rows (needs ``date``, ``match_id``,
            ``map_index``, ``team1_id``, ``team2_id``, ``event_kind``
            and ``pair_kind``).
        tail_start: Within-season tail start date string.
        early_cutoff: Early-2026 exclusive cutoff date string.

    Returns:
        An insertion-ordered dict mapping subset name to a boolean
        numpy array aligned to ``eval_rows``.

    Raises:
        KeyError: If a required column is missing (propagated).
        ValueError: If dates are unparseable (propagated from
            ``utils.asof.parse_date_column``).
    """
    parsed = asof.parse_date_column(eval_rows[asof.DATE_COL])
    early_ts = asof.parse_query_date(early_cutoff)
    tail_ts = asof.parse_query_date(tail_start)
    early = (parsed < early_ts).to_numpy(dtype=bool)
    tail = (parsed >= tail_ts).to_numpy(dtype=bool)
    n_rows = len(eval_rows)
    return {
        "all": np.ones(n_rows, dtype=bool),
        "early_2026": early,
        "rest_2026": ~early,
        "first_n": _first_n_mask(eval_rows),
        "within_region": region_splits.subset_mask(
            eval_rows, "within_region"
        ),
        "cross_region": region_splits.subset_mask(
            eval_rows, "cross_region"
        ),
        "international": region_splits.subset_mask(
            eval_rows, "international"
        ),
        "tail": tail,
    }


def draw_matrices(
    rows: pd.DataFrame,
    masks: Mapping[str, np.ndarray],
    draws: int,
    seed: int,
) -> dict[str, tuple | None]:
    """Build the shared per-subset bootstrap draw matrices (P5).

    Each non-empty subset gets one ``make_cluster_draws`` matrix with
    seed ``seed + SUBSET_OFFSETS[subset]``; empty subsets get
    ``None``.

    Args:
        rows: The H26 rows (needs ``match_id``).
        masks: Subset name -> boolean mask aligned to ``rows``.
        draws: Number of bootstrap draws; must be at least 1.
        seed: The base RNG seed.

    Returns:
        A dict mapping each subset name to ``(inverse, counts, idx)``
        or ``None`` for an empty subset.

    Raises:
        ValueError: If ``draws < 1`` or a mask names an unknown
            subset.
        KeyError: If ``match_id`` is missing (propagated).
    """
    if int(draws) < 1:
        raise ValueError(
            f"bootstrap_draws must be >= 1, got {draws}"
        )
    match_ids = rows[asof.MATCH_ID_COL].to_numpy()
    out: dict[str, tuple | None] = {}
    for subset, raw_mask in masks.items():
        if subset not in SUBSET_OFFSETS:
            raise ValueError(
                f"unknown subset {subset!r}; expected one of "
                f"{tuple(SUBSET_OFFSETS)}"
            )
        mask = np.asarray(raw_mask, dtype=bool)
        if int(mask.sum()) == 0:
            out[subset] = None
            continue
        out[subset] = region_splits.make_cluster_draws(
            match_ids[mask],
            int(draws),
            int(seed) + int(SUBSET_OFFSETS[subset]),
        )
    return out


def compare(
    loss_a: Sequence[float],
    loss_b: Sequence[float],
    mask: np.ndarray,
    draws: tuple | None,
) -> dict | None:
    """Run the paired bootstrap delta for one masked comparison.

    Args:
        loss_a: Per-row losses of arm A (candidate).
        loss_b: Per-row losses of arm B (reference).
        mask: Boolean row mask aligned to both loss arrays.
        draws: ``(inverse, counts, idx)`` for this subset, or ``None``.

    Returns:
        The ``paired_bootstrap_delta`` dict plus an ``se`` field, or
        ``None`` when the mask is empty or ``draws`` is ``None``.

    Raises:
        ValueError: If an array does not align with ``mask`` or the
            bootstrap fails (propagated).
    """
    mask_arr = np.asarray(mask, dtype=bool)
    if int(mask_arr.sum()) == 0 or draws is None:
        return None
    arr_a = np.asarray(loss_a, dtype=float)
    arr_b = np.asarray(loss_b, dtype=float)
    if arr_a.shape != mask_arr.shape or arr_b.shape != mask_arr.shape:
        raise ValueError(
            "loss arrays and mask must be aligned: "
            f"{arr_a.shape}, {arr_b.shape}, {mask_arr.shape}"
        )
    inverse, counts, idx = draws
    result = region_splits.paired_bootstrap_delta(
        arr_a[mask_arr],
        arr_b[mask_arr],
        inverse,
        counts,
        idx,
    )
    result["se"] = _standard_error(result)
    return result


def _preregistered_protocol() -> dict:
    """Return the minimal protocol mapping expected for a decisive run.

    Args:
        Nothing.

    Returns:
        A dict with the default bootstrap, bounds, refit and arm params
        that :func:`decide_holdout` checks when no protocol is passed.

    Raises:
        Nothing.
    """
    return {
        "holdout_start": HOLDOUT_START,
        "holdout_end": HOLDOUT_END,
        "tail_start": TAIL_START,
        "early_2026_cutoff": EARLY_2026_CUTOFF,
        "refit_days": REFIT_DAYS,
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS,
            "seed": SEED,
            "shared_draws": True,
        },
        "arms": {
            name: _params_dict(
                _arm_config_spec("protocol", name, params)
            )
            for name, params in ARMS
        },
    }


def _protocol_is_preregistered(protocol: object) -> bool:
    """Return whether a protocol block matches the pre-registered one.

    Args:
        protocol: The report protocol mapping (or any object).

    Returns:
        ``True`` iff ``protocol`` is a mapping with draws =
        :data:`BOOTSTRAP_DRAWS`, seed = :data:`SEED`, refit =
        :data:`REFIT_DAYS`, bounds equal :data:`HOLDOUT_START`,
        :data:`HOLDOUT_END`, :data:`TAIL_START`,
        :data:`EARLY_2026_CUTOFF`, and arm params equal :data:`ARMS`.

    Raises:
        Nothing.
    """
    if not isinstance(protocol, Mapping):
        return False
    bootstrap = protocol.get("bootstrap")
    if not isinstance(bootstrap, Mapping):
        return False
    if bootstrap.get("draws") != BOOTSTRAP_DRAWS:
        return False
    if bootstrap.get("seed") != SEED:
        return False
    if protocol.get("refit_days") != REFIT_DAYS:
        return False
    for key, expected in (
        ("holdout_start", HOLDOUT_START),
        ("holdout_end", HOLDOUT_END),
        ("tail_start", TAIL_START),
        ("early_2026_cutoff", EARLY_2026_CUTOFF),
    ):
        if protocol.get(key) != expected:
            return False
    arms = protocol.get("arms")
    if not isinstance(arms, Mapping):
        return False
    expected_names = [name for name, _params in ARMS]
    if set(arms.keys()) != set(expected_names):
        return False
    for name, params in ARMS:
        expected_params = _params_dict(
            _arm_config_spec("protocol", name, params)
        )
        got = arms.get(name)
        if not isinstance(got, Mapping):
            return False
        if dict(got) != expected_params:
            return False
    return True


def decide_holdout(
    wf_ll: Mapping[str, object] | None,
    wf_rps: Mapping[str, object] | None,
    fz_ll: Mapping[str, object] | None,
    *,
    protocol: Mapping[str, object] | None = None,
) -> dict:
    """Apply the pre-registered P6 decision rule for era_d00.

    Args:
        wf_ll: WF ``era_d00 - base`` temperature ``map_log_loss``
            bootstrap dict (point and CI bounds).
        wf_rps: WF ``era_d00 - base`` temperature ``map_rps``
            bootstrap dict.
        fz_ll: FZ ``era_d00 - base`` temperature ``map_log_loss``
            bootstrap dict.
        protocol: Optional protocol block used for the
            ``protocol_is_preregistered`` flag; ``None`` uses the
            default pre-registered snapshot.

    Returns:
        A dict with ``rule``, ``H1``/``H2``/``H3`` (criterion, delta,
        value and pass flag), ``verdict`` (``"pass"``/``"fail"``),
        ``grade`` (``"pass"``, ``"fail_contradicted"``,
        ``"fail_inconclusive"`` or ``"fail_guard"``) and
        ``protocol_is_preregistered``.

    Raises:
        Nothing (missing or non-numeric delta fields fail their check).
    """
    wf_ll_point = _delta_field(wf_ll, "point")
    wf_ll_high = _delta_field(wf_ll, "ci95_high")
    wf_rps_point = _delta_field(wf_rps, "point")
    fz_ll_point = _delta_field(fz_ll, "point")
    h1 = bool(
        wf_ll_point is not None
        and wf_ll_point < 0.0
        and wf_ll_high is not None
        and wf_ll_high < 0.0
    )
    h2 = bool(
        wf_rps_point is not None and wf_rps_point <= 0.0
    )
    h3 = bool(fz_ll_point is not None and fz_ll_point <= 0.0)
    if h1 and h2 and h3:
        verdict = "pass"
        grade = "pass"
    else:
        verdict = "fail"
        if wf_ll_point is not None and wf_ll_point >= 0.0:
            grade = "fail_contradicted"
        elif wf_ll_high is None or wf_ll_high >= 0.0:
            grade = "fail_inconclusive"
        else:
            grade = "fail_guard"
    protocol_used = (
        _preregistered_protocol() if protocol is None else protocol
    )
    return {
        "rule": DECISION_RULE,
        "H1": {
            "criterion": (
                "Delta_WF(map_log_loss).point < 0 and ci95_high < 0"
            ),
            "delta": (
                None if wf_ll is None else dict(wf_ll)
            ),
            "value": {
                "point": wf_ll_point,
                "ci95_high": wf_ll_high,
            },
            "pass": h1,
        },
        "H2": {
            "criterion": "Delta_WF(map_rps).point <= 0",
            "delta": (
                None if wf_rps is None else dict(wf_rps)
            ),
            "value": {"point": wf_rps_point},
            "pass": h2,
        },
        "H3": {
            "criterion": "Delta_FZ(map_log_loss).point <= 0",
            "delta": (
                None if fz_ll is None else dict(fz_ll)
            ),
            "value": {"point": fz_ll_point},
            "pass": h3,
        },
        "verdict": verdict,
        "grade": grade,
        "protocol_is_preregistered": bool(
            _protocol_is_preregistered(protocol_used)
        ),
    }


def _delta_field(
    value: Mapping[str, object] | None, key: str
) -> float | None:
    """Return a finite numeric delta field or ``None``.

    Args:
        value: A bootstrap result mapping or ``None``.
        key: The field name to read.

    Returns:
        The finite float value, or ``None`` when missing/non-finite.

    Raises:
        Nothing.
    """
    if value is None:
        return None
    raw = value.get(key)
    if raw is None or isinstance(raw, bool):
        return None
    if not isinstance(raw, (int, float)):
        return None
    result = float(raw)
    if not np.isfinite(result):
        return None
    return result


def _per_era_block(
    eval_rows_by_mode: Mapping[str, pd.DataFrame],
    checkpoints_by_mode: Mapping[str, Mapping[str, dict]],
    h26_rows: pd.DataFrame,
    mode_list: Sequence[str],
    arm_names: Sequence[str],
) -> dict:
    """Build the descriptive per-2026-era temperature-LL table.

    Args:
        eval_rows_by_mode: Mode name -> validation rows.
        checkpoints_by_mode: Mode name -> arm -> checkpoint.
        h26_rows: All H26 rows in canonical order.
        mode_list: Modes that ran.
        arm_names: Arm names to include.

    Returns:
        A dict mapping era name to ``n_rows`` (H26 rows in the era) and
        ``map_log_loss`` mapping mode -> arm -> mean temperature log
        loss (``None`` when the era has no rows in that mode).

    Raises:
        ValueError: If a loss array length disagrees with its mode's
            row table.
        ConfigError: If a date is not covered by config eras
            (propagated from ``utils.config.Config.era_as_of``).
    """
    config = config_module.load_config()
    parsed_h26 = asof.parse_date_column(h26_rows[asof.DATE_COL])
    era_by_row = [
        config.era_as_of(ts.date()).name
        for ts in parsed_h26.tolist()
    ]
    ordered_eras: list[str] = []
    for era in era_by_row:
        if era not in ordered_eras:
            ordered_eras.append(era)
    out: dict[str, dict] = {}
    for era in ordered_eras:
        h26_mask = np.asarray(
            [name == era for name in era_by_row], dtype=bool
        )
        era_block = {
            "n_rows": int(h26_mask.sum()),
            "map_log_loss": {},
        }
        for mode in mode_list:
            rows = eval_rows_by_mode[mode]
            checkpoints = checkpoints_by_mode[mode]
            if mode in ("walk_forward", "frozen"):
                mask = h26_mask
            else:
                parsed_mode = asof.parse_date_column(
                    rows[asof.DATE_COL]
                )
                mode_eras = [
                    config.era_as_of(ts.date()).name
                    for ts in parsed_mode.tolist()
                ]
                mask = np.asarray(
                    [name == era for name in mode_eras],
                    dtype=bool,
                )
            n_here = int(mask.sum())
            per_arm: dict[str, float | None] = {}
            for arm_name in arm_names:
                if arm_name not in checkpoints:
                    continue
                losses = np.asarray(
                    checkpoints[arm_name]["losses"]["temperature"][
                        "map_log_loss"
                    ],
                    dtype=float,
                )
                if losses.shape[0] != len(rows):
                    raise ValueError(
                        "loss array length differs from eval rows for "
                        f"{mode}__{arm_name}"
                    )
                per_arm[arm_name] = (
                    float(np.mean(losses[mask]))
                    if n_here > 0
                    else None
                )
            era_block["map_log_loss"][mode] = per_arm
        out[era] = era_block
    return out


def assemble_report(
    *,
    form_name: str,
    git_head: str,
    inputs: HoldoutInputs,
    normalized_inputs: Mapping[str, str] | None,
    holdout_end: str,
    h26_rows: pd.DataFrame,
    tail_rows: pd.DataFrame | None,
    masks: Mapping[str, np.ndarray],
    windows_by_mode: Mapping[str, Sequence],
    checkpoints_by_mode: Mapping[str, Mapping[str, dict]],
    losses: dict,
    comparisons: dict,
    gaps: dict | None,
    decision: dict | None,
    window_curve: list[dict],
    per_era: dict,
    runtime: dict,
    protocol: dict,
    arm_names: Sequence[str],
    mode_list: Sequence[str],
) -> dict:
    """Assemble the final holdout report with every D4 key.

    Args:
        form_name: The model form name.
        git_head: The git HEAD string.
        inputs: The prepared holdout inputs.
        normalized_inputs: Normalised input hash map or ``None``.
        holdout_end: Exclusive holdout cutoff string.
        h26_rows: All H26 rows in canonical order.
        tail_rows: H26 tail rows, or ``None`` when ``within_tail`` did
            not run.
        masks: The H26 subset masks.
        windows_by_mode: Mode name -> evaluation windows.
        checkpoints_by_mode: Mode name -> arm -> checkpoint.
        losses: Per mode/arm/subset/kind/metric mean losses.
        comparisons: Per mode/comparison/subset/kind/metric bootstrap
            deltas.
        gaps: Gap block or ``None``.
        decision: Decision block or ``None``.
        window_curve: WF per-window curve.
        per_era: Descriptive per-era block.
        runtime: Runtime block.
        protocol: Protocol block.
        arm_names: Arm names in order.
        mode_list: Modes that ran.

    Returns:
        The JSON-serialisable report dict.

    Raises:
        KeyError: If a required checkpoint field is missing.
        ValueError: If a subset row table cannot be counted.
    """
    h26_ids = h26_rows[asof.MATCH_ID_COL].to_numpy()
    subset_counts: dict[str, dict] = {}
    for subset, raw_mask in masks.items():
        mask = np.asarray(raw_mask, dtype=bool)
        n_rows = int(mask.sum())
        subset_counts[subset] = {
            "n_rows": n_rows,
            "n_matches": int(
                pd.Series(h26_ids[mask]).nunique()
            )
            if n_rows > 0
            else 0,
        }
    rows_block = {
        "h26": {
            "n_rows": len(h26_rows),
            "n_matches": int(
                pd.Series(h26_ids).nunique()
            ),
        },
        "tail": (
            None
            if tail_rows is None
            else {
                "n_rows": len(tail_rows),
                "n_matches": int(
                    tail_rows[asof.MATCH_ID_COL].nunique()
                ),
            }
        ),
        "subsets": subset_counts,
    }
    windows_block: dict[str, dict] = {}
    for mode in mode_list:
        windows = windows_by_mode[mode]
        windows_block[mode] = {
            "count": len(windows),
            "starts": [
                window.start.strftime("%Y-%m-%d")
                for window in windows
            ],
            "ends": [
                window.end.strftime("%Y-%m-%d")
                for window in windows
            ],
            "n_train": [
                int(window.n_train_matches) for window in windows
            ],
            "n_eval": [
                int(window.n_eval_matches) for window in windows
            ],
        }
    runtime_block = {
        "checkpoints": {
            f"{mode}__{arm_name}": {
                "runtime_seconds": float(
                    checkpoint.get("runtime_seconds", 0.0)
                ),
                "feature_seconds": float(
                    checkpoint.get("feature_seconds", 0.0)
                ),
            }
            for mode in mode_list
            for arm_name, checkpoint in (
                checkpoints_by_mode[mode].items()
            )
        },
        "total_seconds": float(runtime["total_seconds"]),
    }
    return {
        "schema_version": int(SCHEMA_VERSION),
        "git_head": str(git_head),
        "inputs": (
            None
            if normalized_inputs is None
            else {
                str(key): str(value)
                for key, value in normalized_inputs.items()
            }
        ),
        "form_name": str(form_name),
        "protocol": protocol,
        "truncation": {
            **inputs.truncation,
            "cutoff": str(holdout_end),
        },
        "excluded_maps": [
            dict(entry) for entry in inputs.excluded_maps
        ],
        "rows": rows_block,
        "windows": windows_block,
        "losses": losses,
        "comparisons": comparisons,
        "gaps": gaps,
        "decision": decision,
        "window_curve": window_curve,
        "per_era": per_era,
        "runtime": runtime_block,
        "caveats": dict(CAVEATS),
    }


def run_holdout(
    tables: Sequence[pd.DataFrame],
    *,
    holdout_start: str = HOLDOUT_START,
    holdout_end: str = HOLDOUT_END,
    tail_start: str = TAIL_START,
    early_cutoff: str = EARLY_2026_CUTOFF,
    refit_days: int = REFIT_DAYS,
    arms: Sequence[
        tuple[str, Mapping[str, object]]
    ] = ARMS,
    modes: Sequence[str] = MODES,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    seed: int = SEED,
    inputs_sha256: Mapping[str, str] | None = None,
    checkpoint_dir: Path | str,
    git_head: str = "unknown",
    form_name: str = EXPECTED_FORM,
) -> dict:
    """Run the pre-registered 2026 season holdout and return the report.

    Prepares inputs, builds and evaluates every requested mode (with
    checkpoint resume), computes the shared-draw comparisons, gaps,
    decision, window curve and per-era table, and returns the report
    dict (not yet written). Every structural assertion (V-row checks,
    the frozen split against ``split_matches_before`` and the
    walk-forward/frozen same-V check) runs before any fit.

    Args:
        tables: The ``(matches, maps, labels, player_map_stats,
            veto_actions)`` 5-tuple.
        holdout_start: Inclusive holdout span start string.
        holdout_end: Exclusive holdout end and truncation string.
        tail_start: Pre-registered within-season tail start string.
        early_cutoff: Early-2026 exclusive cutoff date string.
        refit_days: Walk-forward window length in days.
        arms: Sequence of ``(arm_name, params)`` pairs.
        modes: Modes to run (subset of :data:`MODES`).
        bootstrap_draws: Number of paired bootstrap draws.
        seed: Bootstrap base RNG seed.
        inputs_sha256: Optional input hash mapping.
        checkpoint_dir: Directory for per-checkpoint JSON files.
        git_head: Git HEAD string recorded in fingerprints/report.
        form_name: The model form name.

    Returns:
        The report dict with every D4 key.

    Raises:
        ValueError: If ``form_name`` is not :data:`EXPECTED_FORM`,
            ``bootstrap_draws < 1``, ``arms`` or ``modes`` is empty or
            unknown, truncation/feature/window building fails, the
            computed tail start differs from ``tail_start`` when
            ``within_tail`` runs, row sets disagree, or a fit fails
            (propagated from ``_ensure_checkpoint``).
        KeyError: If a required table/column is missing (propagated).
        OSError: If a checkpoint or report cannot be written.
    """
    total_start = time.perf_counter()
    if form_name != EXPECTED_FORM:
        raise ValueError(
            f"adopted model form is {form_name!r}; expected "
            f"{EXPECTED_FORM!r}"
        )
    if int(bootstrap_draws) < 1:
        raise ValueError(
            "bootstrap_draws must be >= 1, got "
            f"{bootstrap_draws}"
        )
    normalized_inputs = (
        None
        if inputs_sha256 is None
        else {
            str(key): str(value)
            for key, value in sorted(inputs_sha256.items())
        }
    )
    arm_list = [
        (str(name), dict(params)) for name, params in arms
    ]
    if not arm_list:
        raise ValueError("arms must be non-empty")
    arm_names = [name for name, _params in arm_list]
    mode_list = [str(mode) for mode in modes]
    if not mode_list:
        raise ValueError("modes must be non-empty")
    for mode in mode_list:
        if mode not in MODES:
            raise ValueError(
                f"unknown mode {mode!r}; expected one of {MODES}"
            )
    inputs = prepare_holdout_inputs(
        tables,
        holdout_start=holdout_start,
        holdout_end=holdout_end,
        form_name=form_name,
    )
    computed_tail = compute_tail_start(
        inputs.match_dates,
        holdout_start,
        holdout_end,
        TAIL_TEST_FRAC,
    )
    if "within_tail" in mode_list and computed_tail != tail_start:
        raise ValueError(
            f"computed tail start {computed_tail!r} differs from "
            f"pre-registered tail_start {tail_start!r}"
        )
    checkpoint_path = Path(checkpoint_dir)
    windows_by_mode: dict[str, list] = {}
    eval_rows_by_mode: dict[str, pd.DataFrame] = {}
    checkpoints_by_mode: dict[str, dict[str, dict]] = {}
    x_cache: dict = {}
    for mode in mode_list:
        windows = build_mode_windows(
            inputs.match_dates,
            mode,
            holdout_start=holdout_start,
            holdout_end=holdout_end,
            tail_start=tail_start,
            refit_days=refit_days,
        )
        eval_rows = mode_eval_rows(inputs, mode, windows)
        if mode in ("walk_forward", "frozen"):
            _assert_same_v_rows(
                _v_row_keys(inputs.h26_rows),
                _v_row_keys(eval_rows),
                mode,
            )
        windows_by_mode[mode] = windows
        eval_rows_by_mode[mode] = eval_rows
    if "frozen" in mode_list:
        assert_frozen_matches_season_split(
            inputs.match_dates,
            windows_by_mode["frozen"],
            holdout_start,
        )
    if "walk_forward" in mode_list and "frozen" in mode_list:
        _assert_same_v_rows(
            _v_row_keys(eval_rows_by_mode["walk_forward"]),
            _v_row_keys(eval_rows_by_mode["frozen"]),
            "frozen",
        )
    for mode in mode_list:
        windows = windows_by_mode[mode]
        eval_rows = eval_rows_by_mode[mode]
        fingerprint = mode_fingerprint(
            mode,
            arms=arm_list,
            windows=windows,
            holdout_start=holdout_start,
            holdout_end=holdout_end,
            tail_start=tail_start,
            refit_days=refit_days,
            form_name=form_name,
            git_head=git_head,
            inputs_sha256=normalized_inputs,
        )
        checkpoints = run_mode(
            inputs,
            mode,
            arm_list,
            checkpoint_dir=checkpoint_path,
            windows=windows,
            eval_rows=eval_rows,
            fingerprint=fingerprint,
            x_cache=x_cache,
        )
        checkpoints_by_mode[mode] = checkpoints
    h26_rows = inputs.h26_rows
    masks = subset_masks(h26_rows, tail_start, early_cutoff)
    draws = draw_matrices(
        h26_rows, masks, int(bootstrap_draws), int(seed)
    )
    tail_rows: pd.DataFrame | None = None
    if "within_tail" in mode_list:
        parsed_h26 = asof.parse_date_column(
            h26_rows[asof.DATE_COL]
        )
        tail_mask = (
            parsed_h26 >= asof.parse_query_date(tail_start)
        ).to_numpy(dtype=bool)
        tail_rows = h26_rows.loc[tail_mask].reset_index(drop=True)
        _assert_same_v_rows(
            _v_row_keys(tail_rows),
            _v_row_keys(eval_rows_by_mode["within_tail"]),
            "within_tail",
        )
    losses_block: dict[str, dict] = {}
    comparisons_block: dict[str, dict] = {}
    for mode in mode_list:
        checkpoints = checkpoints_by_mode[mode]
        eval_rows = eval_rows_by_mode[mode]
        if mode == "within_tail":
            mode_subset_names = ["all", "tail"]
            ones = np.ones(len(eval_rows), dtype=bool)
            mode_masks: Mapping[str, np.ndarray] = {
                "all": ones,
                "tail": ones,
            }
            mode_draws: Mapping[str, tuple | None] = {
                "all": draws["tail"],
                "tail": draws["tail"],
            }
        else:
            mode_subset_names = list(SUBSET_OFFSETS)
            mode_masks = masks
            mode_draws = draws
        mode_losses: dict[str, dict] = {}
        for arm_name, checkpoint in checkpoints.items():
            arm_losses: dict[str, dict] = {}
            for subset in mode_subset_names:
                mask = np.asarray(
                    mode_masks[subset], dtype=bool
                )
                n_rows = int(mask.sum())
                per_kind: dict[str, dict] = {}
                for kind in KINDS:
                    per_metric: dict[str, float | None] = {}
                    for metric in METRICS:
                        arr = np.asarray(
                            checkpoint["losses"][kind][metric],
                            dtype=float,
                        )
                        if arr.shape[0] != len(eval_rows):
                            raise ValueError(
                                "loss array length differs from eval "
                                f"rows for {mode}__{arm_name}"
                            )
                        per_metric[metric] = (
                            float(np.mean(arr[mask]))
                            if n_rows > 0
                            else None
                        )
                    per_kind[kind] = per_metric
                arm_losses[subset] = per_kind
            mode_losses[arm_name] = arm_losses
        losses_block[mode] = mode_losses
        mode_comp: dict[str, dict] = {}
        base_checkpoint = checkpoints.get("base")
        for arm_name in arm_names:
            if (
                arm_name == "base"
                or base_checkpoint is None
                or arm_name not in checkpoints
            ):
                continue
            cand_checkpoint = checkpoints[arm_name]
            subset_comp: dict[str, dict] = {}
            for subset in mode_subset_names:
                mask = np.asarray(
                    mode_masks[subset], dtype=bool
                )
                per_kind: dict[str, dict] = {}
                for kind in KINDS:
                    per_metric: dict[str, dict | None] = {}
                    for metric in METRICS:
                        cand_arr = np.asarray(
                            cand_checkpoint["losses"][kind][metric],
                            dtype=float,
                        )
                        base_arr = np.asarray(
                            base_checkpoint["losses"][kind][metric],
                            dtype=float,
                        )
                        per_metric[metric] = compare(
                            cand_arr,
                            base_arr,
                            mask,
                            mode_draws[subset],
                        )
                    per_kind[kind] = per_metric
                subset_comp[subset] = per_kind
            mode_comp[f"{arm_name}_vs_base"] = subset_comp
        comparisons_block[mode] = mode_comp
    gaps_block: dict | None = None
    if "within_tail" in mode_list:
        gap_tail: dict[str, dict] = {}
        gap_walk: dict[str, dict] = {}
        tail_mask = np.asarray(masks["tail"], dtype=bool)
        n_tail = int(tail_mask.sum())
        if "frozen" in mode_list:
            fz_cps = checkpoints_by_mode["frozen"]
            if "within_tail" in mode_list:
                wt_cps = checkpoints_by_mode["within_tail"]
                for arm_name in arm_names:
                    if (
                        arm_name not in fz_cps
                        or arm_name not in wt_cps
                    ):
                        continue
                    per_kind: dict[str, dict] = {}
                    for kind in KINDS:
                        per_metric: dict[str, dict | None] = {}
                        for metric in METRICS:
                            fz_arr = np.asarray(
                                fz_cps[arm_name]["losses"][kind][
                                    metric
                                ],
                                dtype=float,
                            )
                            wt_arr = np.asarray(
                                wt_cps[arm_name]["losses"][kind][
                                    metric
                                ],
                                dtype=float,
                            )
                            if wt_arr.shape[0] != n_tail:
                                raise ValueError(
                                    "within_tail loss length differs "
                                    f"from tail rows for {arm_name}"
                                )
                            per_metric[metric] = compare(
                                fz_arr[tail_mask],
                                wt_arr,
                                np.ones(n_tail, dtype=bool),
                                draws["tail"],
                            )
                        per_kind[kind] = per_metric
                    gap_tail[arm_name] = per_kind
            if "walk_forward" in mode_list:
                wf_cps = checkpoints_by_mode["walk_forward"]
                for arm_name in arm_names:
                    if (
                        arm_name not in fz_cps
                        or arm_name not in wf_cps
                    ):
                        continue
                    per_kind = {}
                    for kind in KINDS:
                        per_metric = {}
                        for metric in METRICS:
                            fz_arr = np.asarray(
                                fz_cps[arm_name]["losses"][kind][
                                    metric
                                ],
                                dtype=float,
                            )
                            wf_arr = np.asarray(
                                wf_cps[arm_name]["losses"][kind][
                                    metric
                                ],
                                dtype=float,
                            )
                            per_metric[metric] = compare(
                                fz_arr,
                                wf_arr,
                                masks["all"],
                                draws["all"],
                            )
                        per_kind[kind] = per_metric
                    gap_walk[arm_name] = per_kind
        gaps_block = {
            "gap_tail": gap_tail,
            "gap_walk": gap_walk,
        }
    protocol = {
        "holdout_start": holdout_start,
        "holdout_end": holdout_end,
        "tail_start": tail_start,
        "early_2026_cutoff": early_cutoff,
        "refit_days": int(refit_days),
        "tail_test_frac": float(TAIL_TEST_FRAC),
        "tail_rule": (
            "TAIL_START = day floor of the earliest test match of "
            "splits.split_matches(2026 matches, test_frac=0.15)"
        ),
        "arms": {
            name: _params_dict(
                _arm_config_spec("protocol", name, params)
            )
            for name, params in arm_list
        },
        "modes": list(mode_list),
        "subset_offsets": {
            key: int(value)
            for key, value in SUBSET_OFFSETS.items()
        },
        "decision_rule": DECISION_RULE,
        "bootstrap": {
            "draws": int(bootstrap_draws),
            "seed": int(seed),
            "shared_draws": True,
        },
        "split_assertion": (
            "frozen train == "
            "split_matches_before(HOLDOUT_START).train"
        ),
        "primary": {
            "kind": "temperature",
            "metric": "map_log_loss",
        },
        "metrics": list(METRICS),
        "kinds": list(KINDS),
        "reference_half_life": float(REFERENCE_HALF_LIFE),
        "reference_half_life_in_grid": bool(
            REFERENCE_HALF_LIFE in HALF_LIFE_GRID
        ),
    }
    decision_block: dict | None = None
    if (
        "walk_forward" in comparisons_block
        and "frozen" in comparisons_block
    ):
        wf_comp = comparisons_block["walk_forward"].get(
            "era_d00_vs_base"
        )
        fz_comp = comparisons_block["frozen"].get(
            "era_d00_vs_base"
        )
        if wf_comp is not None and fz_comp is not None:
            wf_ll = wf_comp["all"]["temperature"]["map_log_loss"]
            wf_rps = wf_comp["all"]["temperature"]["map_rps"]
            fz_ll = fz_comp["all"]["temperature"]["map_log_loss"]
            if (
                wf_ll is not None
                and wf_rps is not None
                and fz_ll is not None
            ):
                decision_block = decide_holdout(
                    wf_ll,
                    wf_rps,
                    fz_ll,
                    protocol=protocol,
                )
    window_curve: list[dict] = []
    if "walk_forward" in mode_list:
        wf_checkpoints = checkpoints_by_mode["walk_forward"]
        ref_checkpoint = (
            wf_checkpoints.get("base")
            or next(iter(wf_checkpoints.values()))
        )
        window_indices = np.asarray(
            ref_checkpoint["window_indices"], dtype=int
        )
        for window in windows_by_mode["walk_forward"]:
            mask = window_indices == int(window.index)
            n_rows = int(mask.sum())
            arms_curve: dict[str, float | None] = {}
            for arm_name, checkpoint in wf_checkpoints.items():
                losses = np.asarray(
                    checkpoint["losses"]["temperature"][
                        "map_log_loss"
                    ],
                    dtype=float,
                )
                arms_curve[arm_name] = (
                    float(np.mean(losses[mask]))
                    if n_rows > 0
                    else None
                )
            window_curve.append(
                {
                    "window_index": int(window.index),
                    "start": window.start.strftime("%Y-%m-%d"),
                    "end": window.end.strftime("%Y-%m-%d"),
                    "n_rows": n_rows,
                    "arms": arms_curve,
                }
            )
    per_era = _per_era_block(
        eval_rows_by_mode,
        checkpoints_by_mode,
        h26_rows,
        mode_list,
        arm_names,
    )
    runtime = {
        "total_seconds": float(time.perf_counter() - total_start)
    }
    return assemble_report(
        form_name=form_name,
        git_head=git_head,
        inputs=inputs,
        normalized_inputs=normalized_inputs,
        holdout_end=holdout_end,
        h26_rows=h26_rows,
        tail_rows=tail_rows,
        masks=masks,
        windows_by_mode=windows_by_mode,
        checkpoints_by_mode=checkpoints_by_mode,
        losses=losses_block,
        comparisons=comparisons_block,
        gaps=gaps_block,
        decision=decision_block,
        window_curve=window_curve,
        per_era=per_era,
        runtime=runtime,
        protocol=protocol,
        arm_names=arm_names,
        mode_list=mode_list,
    )


def parse_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse the season-holdout command line.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (default
        ``world_multi``), ``output_dir`` (default ``data``),
        ``report_path`` (required) and ``checkpoint_dir`` (default
        ``None``).

    Raises:
        SystemExit: On invalid arguments (argparse's behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Pre-registered M45 2026 season holdout (task 151)."
        )
    )
    parser.add_argument("--version", default="world_multi")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--checkpoint-dir", default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pre-registered holdout and write the JSON report.

    Every safety check (path rules and protected checkpoint dirs) runs
    before ``compute_inputs_sha256`` and ``load_tables``; the report
    is written only at the end.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        ``0`` on success.

    Raises:
        ValueError: If the report path exists, ends in ``_model.json``
            or lies under ``<output-dir>/world`` or
            ``<output-dir>/v1``; if the checkpoint dir resolves to any
            existing ``temporal_policy_selection*.json.d`` under
            ``<output-dir>/<version>``; or if the run fails
            (propagated from ``run_holdout``).
        FileNotFoundError / KeyError: On missing or malformed tables
            (propagated).
        OSError: If the report cannot be written.
    """
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s %(levelname)s %(name)s: %(message)s"
        ),
    )
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    version = str(args.version)
    report_path = Path(args.report_path)
    checkpoint_dir = (
        Path(args.checkpoint_dir)
        if args.checkpoint_dir is not None
        else Path(str(report_path) + ".d")
    )
    if report_path.name.endswith("_model.json"):
        raise ValueError(
            f"report path {str(report_path)!r} must not end in "
            "'_model.json' (this driver writes no model artifacts)"
        )
    if report_path.exists():
        raise ValueError(
            f"report path {str(report_path)!r} already exists; "
            "refusing to overwrite"
        )
    resolved_report = report_path.resolve()
    for protected in (
        (output_dir / "world").resolve(),
        (output_dir / "v1").resolve(),
    ):
        if (
            resolved_report == protected
            or protected in resolved_report.parents
        ):
            raise ValueError(
                f"report path {str(report_path)!r} must not lie under "
                f"{str(protected)!r}"
            )
    protected_root = output_dir / version
    if protected_root.is_dir():
        resolved_checkpoint = checkpoint_dir.resolve()
        for candidate in sorted(
            protected_root.glob(
                "temporal_policy_selection*.json.d"
            )
        ):
            if resolved_checkpoint == candidate.resolve():
                raise ValueError(
                    "checkpoint dir must not resolve to an existing "
                    f"temporal_policy_selection*.json.d "
                    f"({str(candidate)!r})"
                )
    form_name = resolve_adopted_form_name()
    inputs_sha256 = compute_inputs_sha256(output_dir, version)
    tables = load_tables(output_dir, version)
    report = run_holdout(
        tables,
        inputs_sha256=inputs_sha256,
        checkpoint_dir=checkpoint_dir,
        git_head=_git_head(),
        form_name=form_name,
    )
    safe_report = _sanitize_json(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(safe_report, indent=2, sort_keys=True) + "\n"
    )
    logger.info(
        "season holdout report written to %s (total %.1fs)",
        report_path,
        float(report["runtime"]["total_seconds"]),
    )
    if report["decision"] is not None:
        logger.info(
            "decision: verdict=%s grade=%s preregistered=%s",
            report["decision"]["verdict"],
            report["decision"]["grade"],
            report["decision"]["protocol_is_preregistered"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
