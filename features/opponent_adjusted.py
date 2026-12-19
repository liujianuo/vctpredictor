"""Opponent-adjusted residual team inputs (roadmap M48b).

Raw strength-like inputs such as the M13 map win rate and the M38.3
signed round margin are records against the general field: a team that
dominates a weak region accumulates a high raw rate and a high signed
margin, inflating its cross-region probability on top of Elo and the
M48 region-strength ``theta``. This module replaces those sums with
*expectation residuals* scored against the as-of Elo + region-strength
expectation.

**D1 expectation residuals.** For each finished past map ``j`` (team1
``A``, team2 ``B``, timestamp ``d_j``), the caller supplies the expected
side-A win probability ``E_j`` as of ``d_j`` (computed in
:mod:`models._shared` via
``features.elo.batched_expected_win_probability`` with the adopted M48
taus). The win residual is ``won_A - E_j`` for A and its negation for B;
the margin residual is ``m_j - gamma_j * x_j`` where
``m_j = team1_score - team2_score`` (OT rounds included, as M38.3),
``x_j = logit(E_j)`` and ``gamma_j`` is the league as-of through-origin
slope (D2). Both residuals are antisymmetric between the two sides.

**D1 aggregation.** Residual sums are aggregated with the raw
estimators' shrinkage formulae, applied to residual sums ``S`` instead
of raw sums: ``prior = S_o / (n_o + K_o)`` when ``n_o + K_o > 0`` else
``0.0`` and ``mean = (S_m + k * prior) / (n_m + k)``. Map win rate uses
``k = 10``, ``K_o = 0`` (M13's unshrunk overall prior); signed margin
uses ``k = 5``, ``K_o = 10`` (M38.3's overall shrinkage to zero). Column
values are ``mean(A) - mean(B)``.

**D2 expected-margin slope.** Over past maps sorted by parsed date,
``gamma_j = sum_{i: d_i < d_j} m_i x_i / sum_{i: d_i < d_j} x_i^2``
when the denominator exceeds ``1e-12``, else ``0.0``. Maps sharing a
timestamp share ``gamma`` and do not see each other. Swapping team1 and
team2 negates both ``m`` and ``x``, so the products are orientation
invariant.

**D3 recent residual form.** ``resid_form(team, t)`` is the
recency-weighted mean of the team's last ``W = 10`` win residuals
strictly before ``t`` (chronological order ``(date, match_id,
map_index)``), weights ``0.9 ** rank`` with rank 0 the most recent, and
pseudo-weight 1.0 of prior-mean-zero shrinkage:
``sum(w_i r_i) / (sum(w_i) + 1.0)``; ``0.0`` with no history.

**As-of contract.** Expected probabilities are supplied by the caller
and must already be as of each past map's own date (strict ``<``). This
module enforces strict ``<`` for every aggregation through
``utils.asof.merge_asof_lookup``; same-timestamp events never see each
other. Dates are parsed through ``utils.asof.parse_date_column``.

**Sibling rule.** Feature modules may not import sibling feature
modules, so composition with ``features.elo`` (which supplies ``E``)
happens in ``models._shared`` rather than here.

**E = 0.5 identity.** If every ``E_j = 0.5``, the win residual is
``won - 0.5`` and the map-win-rate residual difference equals
:func:`features.map_win_rate.batched_map_win_rate_diff` (subtracting
0.5 shifts both sides' M13 means by 0.5, cancelling in the difference;
a zero-history side is 0.5 raw and 0.0 residual, also cancelling).

**Out of scope.** The round/player-stat strength inputs
(``acs_form_diff``, ``rating_form_diff``,
``attack_side_win_rate_diff``, ``first_blood_diff``) stay raw; adjusting
them needs a per-stat expected-value model.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from features._shared import _validate_k
from utils import asof, config

RESID_MAP_K = 10.0  # mirrors map_win_rate.DEFAULT_K
RESID_MAP_OVERALL_K = 0.0  # M13: unshrunk overall prior
RESID_MARGIN_K = 5.0  # mirrors signed_margin.DEFAULT_MAP_K
RESID_MARGIN_OVERALL_K = 10.0  # mirrors signed_margin.DEFAULT_OVERALL_K
RESID_FORM_WINDOW = 10  # mirrors player_form.DEFAULT_FORM_WINDOW
RESID_FORM_DECAY = 0.9  # mirrors player_form.DEFAULT_DECAY_RATE
RESID_FORM_PRIOR_WEIGHT = 1.0
MAP_WIN_RATE_RESID = "map_win_rate_resid_diff"
SIGNED_MARGIN_RESID = "signed_margin_resid_diff"
RESID_FORM = "resid_form_diff"
_SLOPE_EPS = 1e-12

_PAST_MATCH_COLS = (
    asof.MATCH_ID_COL,
    asof.TEAM1_ID_COL,
    asof.TEAM2_ID_COL,
    asof.DATE_COL,
    asof.STATUS_COL,
)
_PAST_MAP_COLS = (
    asof.MATCH_ID_COL,
    "map_index",
    "map_name",
    "team1_score",
    "team2_score",
    asof.WINNER_COL,
)


def past_map_table(
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build the chronological finished-map table of completed matches.

    Filters the matches table to completed matches (requiring unique
    ``match_id`` values among them) and the maps table to finished maps
    (non-null ``winner``), inner-joins them, validates that no score is
    null and no map is tied, and returns one row per surviving map with
    normalized map names and float scores. The original date strings are
    kept; rows are stably sorted by ``(parsed date, match_id,
    map_index)``.

    Args:
        matches_df: The materialised ``matches`` table; needs
            ``match_id``, ``team1_id``, ``team2_id``, ``date`` and
            ``status``.
        maps_df: The materialised ``maps`` table; needs ``match_id``,
            ``map_index``, ``map_name``, ``team1_score``,
            ``team2_score`` and ``winner``.

    Returns:
        A ``pandas.DataFrame`` with columns, in order: ``match_id``,
        ``map_index``, ``date``, ``team1_id``, ``team2_id``,
        ``map_name`` (normalized via
        :func:`utils.config.normalize_map_name`), ``team1_score`` and
        ``team2_score`` (both float), with a reset index.

    Raises:
        KeyError: If either table lacks a required column.
        ValueError: If completed matches contain duplicate ``match_id``
            values, if any surviving map has a null/NaN score, if any
            map has tied scores, or if a date is null/unparseable.
        ConfigError: If a map name is not a string (propagated from
            :func:`utils.config.normalize_map_name`).
    """
    asof.require_columns(matches_df, _PAST_MATCH_COLS, "matches_df")
    asof.require_columns(maps_df, _PAST_MAP_COLS, "maps_df")

    completed = matches_df[
        matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    ]
    if not completed[asof.MATCH_ID_COL].is_unique:
        raise ValueError(
            "matches_df contains duplicate match_id values among the "
            "completed rows; the map join would fan out and duplicate "
            "map rows"
        )
    finished = maps_df[maps_df[asof.WINNER_COL].notna()]
    merged = finished.merge(
        completed[
            [
                asof.MATCH_ID_COL,
                asof.TEAM1_ID_COL,
                asof.TEAM2_ID_COL,
                asof.DATE_COL,
            ]
        ],
        on=asof.MATCH_ID_COL,
        how="inner",
    )

    team1_scores = pd.to_numeric(
        merged["team1_score"], errors="coerce"
    ).to_numpy(dtype=float)
    team2_scores = pd.to_numeric(
        merged["team2_score"], errors="coerce"
    ).to_numpy(dtype=float)
    null_mask = pd.isna(team1_scores) | pd.isna(team2_scores)
    if null_mask.any():
        offending = merged.loc[
            null_mask, asof.MATCH_ID_COL
        ].tolist()
        raise ValueError(
            f"{len(offending)} map(s) have a null/NaN score "
            "(team1_score or team2_score is missing), which is "
            "impossible for a finished map; offending match_id(s): "
            f"{offending[:5]}"
        )
    tie_mask = team1_scores == team2_scores
    if tie_mask.any():
        offending = merged.loc[
            tie_mask, asof.MATCH_ID_COL
        ].tolist()
        raise ValueError(
            f"{len(offending)} map(s) have tied scores "
            "(team1_score == team2_score), which is impossible for a "
            f"finished map; offending match_id(s): {offending[:5]}"
        )

    normalized_names = merged["map_name"].map(
        config.normalize_map_name
    )
    out = pd.DataFrame(
        {
            asof.MATCH_ID_COL: merged[asof.MATCH_ID_COL].to_numpy(),
            "map_index": merged["map_index"].to_numpy(),
            asof.DATE_COL: merged[asof.DATE_COL].to_numpy(),
            asof.TEAM1_ID_COL: merged[asof.TEAM1_ID_COL].to_numpy(),
            asof.TEAM2_ID_COL: merged[asof.TEAM2_ID_COL].to_numpy(),
            "map_name": normalized_names.to_numpy(),
            "team1_score": team1_scores,
            "team2_score": team2_scores,
        }
    )
    parsed = asof.parse_date_column(out[asof.DATE_COL])
    out = (
        out.assign(_parsed_date=parsed)
        .sort_values(
            ["_parsed_date", asof.MATCH_ID_COL, "map_index"],
            kind="stable",
        )
        .drop(columns=["_parsed_date"])
        .reset_index(drop=True)
    )
    return out


def _validate_expected(expected, n: int) -> np.ndarray:
    """Validate expected side-A win probabilities.

    Args:
        expected: The candidate probabilities; coerced to a 1-D float
            array of length ``n``.
        n: The required number of entries.

    Returns:
        A ``(n,)`` float numpy array of the validated probabilities.

    Raises:
        ValueError: If ``expected`` cannot be converted to a float
            array, is not 1-D, has length other than ``n``, or contains
            any non-finite value or a value outside the open interval
            ``(0, 1)``.
    """
    try:
        arr = np.asarray(expected, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"expected must be a numeric probability array: {exc}"
        ) from exc
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(
            "expected must be a 1-D array of length "
            f"{n}, got shape {arr.shape}"
        )
    bad = ~np.isfinite(arr) | (arr <= 0.0) | (arr >= 1.0)
    if bad.any():
        positions = [int(i) for i in np.flatnonzero(bad)[:5]]
        raise ValueError(
            "expected probabilities must be finite and strictly inside "
            f"(0, 1); offending position(s): {positions}"
        )
    return arr


def _validate_nonneg(value, name: str) -> float:
    """Validate a non-negative finite real parameter.

    Args:
        value: The proposed parameter value.
        name: The parameter name used in error messages.

    Returns:
        ``value`` as a non-negative finite ``float``.

    Raises:
        ValueError: If ``value`` is a bool, cannot be coerced to a
            float, or is NaN, infinite, or negative.
    """
    if type(value) is bool or isinstance(value, np.bool_):
        raise ValueError(
            f"{name} must be a non-negative finite real, got {value!r}"
        )
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a non-negative finite real, got {value!r}"
        ) from exc
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(
            f"{name} must be a non-negative finite real, got {value!r}"
        )
    return result


def expected_margin_slopes(
    past: pd.DataFrame,
    expected: np.ndarray,
) -> np.ndarray:
    """Compute the as-of league expected-margin slope per past map (D2).

    For each past map ``j``, ``gamma_j = sum_{i: d_i < d_j} m_i x_i /
    sum_{i: d_i < d_j} x_i^2`` when the denominator is strictly greater
    than ``1e-12``, else ``0.0``, where ``m`` is the team1-minus-team2
    score and ``x`` is the logit of ``expected``. Computed with group
    sums over sorted unique parsed timestamps and exclusive prefix sums
    (``O(n log n)``); maps sharing a timestamp share ``gamma`` and do
    not see each other.

    Args:
        past: The past-map table from :func:`past_map_table`; needs
            ``date``, ``team1_score`` and ``team2_score``.
        expected: The expected side-A win probability for each past map,
            aligned to ``past`` row order.

    Returns:
        A ``(len(past),)`` float numpy array of slopes aligned to
        ``past`` row order.

    Raises:
        KeyError: If ``past`` lacks a required column.
        ValueError: If ``expected`` is invalid (see
            :func:`_validate_expected`) or a date is null/unparseable.
    """
    exp = _validate_expected(expected, len(past))
    if len(past) == 0:
        return np.zeros(0, dtype=float)
    x = np.log(exp) - np.log1p(-exp)
    team1 = past["team1_score"].to_numpy(dtype=float)
    team2 = past["team2_score"].to_numpy(dtype=float)
    margin = team1 - team2
    parsed = asof.parse_date_column(past[asof.DATE_COL])
    values = parsed.to_numpy()
    unique_dates, inverse = np.unique(values, return_inverse=True)
    group_num = np.bincount(
        inverse, weights=margin * x, minlength=len(unique_dates)
    )
    group_den = np.bincount(
        inverse, weights=x * x, minlength=len(unique_dates)
    )
    num_prefix = np.cumsum(group_num)
    den_prefix = np.cumsum(group_den)
    excl_num = np.concatenate(([0.0], num_prefix[:-1]))
    excl_den = np.concatenate(([0.0], den_prefix[:-1]))
    safe_den = np.where(excl_den > _SLOPE_EPS, excl_den, 1.0)
    group_gamma = np.where(
        excl_den > _SLOPE_EPS, excl_num / safe_den, 0.0
    )
    return group_gamma[inverse]


def residual_events(
    past: pd.DataFrame,
    expected: np.ndarray,
) -> pd.DataFrame:
    """Expand each past map into two antisymmetric team residual rows.

    For each past map the team1 row carries ``res_win = won_A - E`` and
    ``res_margin = m - gamma * x`` (D1); the team2 row carries the
    negations. Rows are stably sorted by ``(parsed date, match_id,
    map_index, team_id)``, matching the event-order convention of
    ``batched_map_win_rate_diff``.

    Args:
        past: The past-map table from :func:`past_map_table`.
        expected: The expected side-A win probability for each past map,
            aligned to ``past`` row order.

    Returns:
        A ``pandas.DataFrame`` with columns ``team_id``, ``date``,
        ``match_id``, ``map_index``, ``map_name``, ``res_win`` and
        ``res_margin`` (two rows per map, reset index).

    Raises:
        KeyError: If ``past`` lacks a required column.
        ValueError: If ``expected`` is invalid (see
            :func:`_validate_expected`) or a date is null/unparseable.
    """
    exp = _validate_expected(expected, len(past))
    gamma = expected_margin_slopes(past, exp)
    if len(past) == 0:
        return pd.DataFrame(
            columns=[
                "team_id",
                asof.DATE_COL,
                asof.MATCH_ID_COL,
                "map_index",
                "map_name",
                "res_win",
                "res_margin",
            ]
        )
    x = np.log(exp) - np.log1p(-exp)
    team1_scores = past["team1_score"].to_numpy(dtype=float)
    team2_scores = past["team2_score"].to_numpy(dtype=float)
    margin = team1_scores - team2_scores
    won1 = (team1_scores > team2_scores).astype(float)
    res_win1 = won1 - exp
    res_margin1 = margin - gamma * x
    side1 = pd.DataFrame(
        {
            "team_id": past[asof.TEAM1_ID_COL].to_numpy(),
            asof.DATE_COL: past[asof.DATE_COL].to_numpy(),
            asof.MATCH_ID_COL: past[asof.MATCH_ID_COL].to_numpy(),
            "map_index": past["map_index"].to_numpy(),
            "map_name": past["map_name"].to_numpy(),
            "res_win": res_win1,
            "res_margin": res_margin1,
        }
    )
    side2 = pd.DataFrame(
        {
            "team_id": past[asof.TEAM2_ID_COL].to_numpy(),
            asof.DATE_COL: past[asof.DATE_COL].to_numpy(),
            asof.MATCH_ID_COL: past[asof.MATCH_ID_COL].to_numpy(),
            "map_index": past["map_index"].to_numpy(),
            "map_name": past["map_name"].to_numpy(),
            "res_win": -res_win1,
            "res_margin": -res_margin1,
        }
    )
    events = pd.concat([side1, side2], ignore_index=True)
    parsed = asof.parse_date_column(events[asof.DATE_COL])
    return (
        events.assign(_parsed_date=parsed)
        .sort_values(
            [
                "_parsed_date",
                asof.MATCH_ID_COL,
                "map_index",
                "team_id",
            ],
            kind="stable",
        )
        .drop(columns=["_parsed_date"])
        .reset_index(drop=True)
    )


def _two_level_mean(
    sum_o: np.ndarray,
    n_o: np.ndarray,
    sum_m: np.ndarray,
    n_m: np.ndarray,
    k: float,
    overall_k: float,
) -> np.ndarray:
    """Apply the two-level linear pooled-mean hierarchy vectorized (D1).

    ``prior = sum_o / (n_o + overall_k)`` when ``n_o + overall_k > 0``
    else ``0.0``; ``mean = (sum_m + k * prior) / (n_m + k)``. NaN inputs
    (no strictly-prior event for that ledger) are treated as ``0``
    before the formula.

    Args:
        sum_o: Overall residual sum array (NaN = no prior event).
        n_o: Overall residual count array (NaN = no prior event).
        sum_m: Per-map residual sum array (NaN = no prior event).
        n_m: Per-map residual count array (NaN = no prior event).
        k: Outer shrinkage strength (positive).
        overall_k: Inner shrinkage strength added to ``n_o``.

    Returns:
        A float array of the shrunk means, same shape as ``sum_o``.

    Raises:
        Nothing.
    """
    so = np.where(np.isnan(sum_o), 0.0, sum_o).astype(float)
    no = np.where(np.isnan(n_o), 0.0, n_o).astype(float)
    sm = np.where(np.isnan(sum_m), 0.0, sum_m).astype(float)
    nm = np.where(np.isnan(n_m), 0.0, n_m).astype(float)
    denom_o = no + overall_k
    safe_o = np.where(denom_o > 0.0, denom_o, 1.0)
    prior = np.where(denom_o > 0.0, so / safe_o, 0.0)
    denom_m = nm + k
    numerator = sm + k * prior
    return np.divide(
        numerator,
        denom_m,
        out=np.zeros_like(numerator),
        where=denom_m != 0.0,
    )


def _validate_form_window(value) -> int:
    """Validate the residual-form window as an integer >= 1.

    Args:
        value: The proposed window size; bools are rejected.

    Returns:
        The validated positive ``int``.

    Raises:
        ValueError: If ``value`` is a bool, not integer-valued, or
            ``< 1``.
    """
    if type(value) is bool or isinstance(value, np.bool_):
        raise ValueError(
            f"form_window must be an integer >= 1, got {value!r}"
        )
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"form_window must be an integer >= 1, got {value!r}"
        ) from exc
    if result != value or result < 1:
        raise ValueError(
            f"form_window must be an integer >= 1, got {value!r}"
        )
    return result


def _validate_form_decay(value) -> float:
    """Validate the residual-form decay rate as finite in (0, 1].

    Args:
        value: The proposed decay rate; bools are rejected.

    Returns:
        The validated ``float`` in ``(0, 1]``.

    Raises:
        ValueError: If ``value`` is a bool, non-numeric, non-finite,
            ``<= 0`` or ``> 1``.
    """
    if type(value) is bool or isinstance(value, np.bool_):
        raise ValueError(
            f"form_decay must be finite in (0, 1], got {value!r}"
        )
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"form_decay must be finite in (0, 1], got {value!r}"
        ) from exc
    if not math.isfinite(result) or result <= 0.0 or result > 1.0:
        raise ValueError(
            f"form_decay must be finite in (0, 1], got {value!r}"
        )
    return result


def batched_residual_features(
    rows_df: pd.DataFrame,
    past: pd.DataFrame,
    expected: np.ndarray,
    *,
    map_k=RESID_MAP_K,
    map_overall_k=RESID_MAP_OVERALL_K,
    margin_k=RESID_MARGIN_K,
    margin_overall_k=RESID_MARGIN_OVERALL_K,
    form_window=RESID_FORM_WINDOW,
    form_decay=RESID_FORM_DECAY,
    form_prior_weight=RESID_FORM_PRIOR_WEIGHT,
) -> dict[str, np.ndarray]:
    """Compute the three opponent-adjusted residual columns per row.

    Validates every parameter, builds the antisymmetric residual events
    with :func:`residual_events`, records per-team and per-``(team,
    map_name)`` running residual sums over chronologically-sorted events
    and resolves each row's two sides with
    ``utils.asof.merge_asof_lookup`` (strict ``<``), exactly like the
    batched M13/M38.3 paths. Applies the two-level shrinkage of D1 to
    produce ``map_win_rate_resid_diff`` and
    ``signed_margin_resid_diff``, and computes the D3 recent residual
    form ``resid_form_diff`` from each team's chronological win-residual
    array.

    Args:
        rows_df: The query row table; needs ``team1_id``, ``team2_id``,
            ``map_name`` and ``date``. Row order is preserved.
        past: The past-map table from :func:`past_map_table`.
        expected: Expected side-A win probability for each ``past`` row
            (as of that map's own date).
        map_k: Outer shrinkage strength for map win rate (positive
            finite).
        map_overall_k: Inner overall shrinkage for map win rate
            (non-negative finite; ``0`` is M13's unshrunk prior).
        margin_k: Outer shrinkage strength for signed margin (positive
            finite).
        margin_overall_k: Inner overall shrinkage for signed margin
            (non-negative finite; M38.3 uses ``10``).
        form_window: Number of most recent win residuals used by the
            residual form (integer >= 1, bools rejected).
        form_decay: Geometric weight decay per rank (finite in
            ``(0, 1]``).
        form_prior_weight: Pseudo-weight of the zero prior in the
            residual-form denominator (non-negative finite).

    Returns:
        A dict mapping :data:`MAP_WIN_RATE_RESID`,
        :data:`SIGNED_MARGIN_RESID` and :data:`RESID_FORM` to
        ``(len(rows_df),)`` float numpy arrays in row order.

    Raises:
        KeyError: If ``rows_df`` lacks a required column (or a past
            table lacks one, propagated from :func:`residual_events`).
        ValueError: If ``expected`` is invalid (see
            :func:`_validate_expected`); ``map_k``/``margin_k`` are
            invalid (see :func:`features._shared._validate_k`); any
            overall ``k``, ``form_prior_weight``, ``form_window`` or
            ``form_decay`` is invalid; or a date is null/unparseable.
        ConfigError: If a row or past map name is not a string
            (propagated from :func:`utils.config.normalize_map_name`).
    """
    asof.require_columns(
        rows_df,
        (
            asof.TEAM1_ID_COL,
            asof.TEAM2_ID_COL,
            "map_name",
            asof.DATE_COL,
        ),
        "rows_df",
    )
    exp = _validate_expected(expected, len(past))
    map_k_value = _validate_k(map_k)
    margin_k_value = _validate_k(margin_k)
    map_overall_k_value = _validate_nonneg(
        map_overall_k, "map_overall_k"
    )
    margin_overall_k_value = _validate_nonneg(
        margin_overall_k, "margin_overall_k"
    )
    window = _validate_form_window(form_window)
    decay = _validate_form_decay(form_decay)
    prior_weight = _validate_nonneg(
        form_prior_weight, "form_prior_weight"
    )

    events = residual_events(past, exp)
    if events.empty:
        zeros = np.zeros(len(rows_df), dtype=float)
        return {
            MAP_WIN_RATE_RESID: zeros.copy(),
            SIGNED_MARGIN_RESID: zeros.copy(),
            RESID_FORM: zeros.copy(),
        }
    events["n_after"] = events.groupby("team_id").cumcount() + 1
    events["rw_after"] = events.groupby("team_id")["res_win"].cumsum()
    events["rm_after"] = events.groupby("team_id")[
        "res_margin"
    ].cumsum()
    events["map_n_after"] = (
        events.groupby(["team_id", "map_name"]).cumcount() + 1
    )
    events["map_rw_after"] = events.groupby(
        ["team_id", "map_name"]
    )["res_win"].cumsum()
    events["map_rm_after"] = events.groupby(
        ["team_id", "map_name"]
    )["res_margin"].cumsum()

    def _side_arrays(team_col: str) -> tuple[np.ndarray, ...]:
        """Resolve one side's ledgers for every query row.

        Args:
            team_col: The row-table team id column to resolve
                (``"team1_id"`` or ``"team2_id"``).

        Returns:
            A 6-tuple of float arrays ``(n_o, rw_o, rm_o, n_m, rw_m,
            rm_m)`` aligned to ``rows_df`` (``NaN`` where no strictly
            prior event exists).

        Raises:
            KeyError: Propagated from the as-of lookup if a required
                column is missing.
            ValueError: If a row date is null/unparseable (propagated
                from the lookup).
        """
        queries_overall = rows_df[
            [team_col, asof.DATE_COL]
        ].reset_index(drop=True)
        overall = asof.merge_asof_lookup(
            events,
            ("team_id",),
            asof.DATE_COL,
            ("n_after", "rw_after", "rm_after"),
            queries_overall,
            (team_col,),
            asof.DATE_COL,
        )
        query_map = rows_df[
            [team_col, "map_name", asof.DATE_COL]
        ].copy()
        query_map["map_name"] = query_map["map_name"].map(
            config.normalize_map_name
        )
        query_map = query_map.reset_index(drop=True)
        per_map = asof.merge_asof_lookup(
            events,
            ("team_id", "map_name"),
            asof.DATE_COL,
            ("map_n_after", "map_rw_after", "map_rm_after"),
            query_map,
            (team_col, "map_name"),
            asof.DATE_COL,
        )
        return (
            overall["n_after"].to_numpy(dtype=float),
            overall["rw_after"].to_numpy(dtype=float),
            overall["rm_after"].to_numpy(dtype=float),
            per_map["map_n_after"].to_numpy(dtype=float),
            per_map["map_rw_after"].to_numpy(dtype=float),
            per_map["map_rm_after"].to_numpy(dtype=float),
        )

    n_o_a, rw_o_a, rm_o_a, n_m_a, rw_m_a, rm_m_a = _side_arrays(
        asof.TEAM1_ID_COL
    )
    n_o_b, rw_o_b, rm_o_b, n_m_b, rw_m_b, rm_m_b = _side_arrays(
        asof.TEAM2_ID_COL
    )
    map_rate_a = _two_level_mean(
        rw_o_a,
        n_o_a,
        rw_m_a,
        n_m_a,
        map_k_value,
        map_overall_k_value,
    )
    map_rate_b = _two_level_mean(
        rw_o_b,
        n_o_b,
        rw_m_b,
        n_m_b,
        map_k_value,
        map_overall_k_value,
    )
    margin_a = _two_level_mean(
        rm_o_a,
        n_o_a,
        rm_m_a,
        n_m_a,
        margin_k_value,
        margin_overall_k_value,
    )
    margin_b = _two_level_mean(
        rm_o_b,
        n_o_b,
        rm_m_b,
        n_m_b,
        margin_k_value,
        margin_overall_k_value,
    )

    team_residuals: dict[object, np.ndarray] = {}
    for team_id, group in events.groupby("team_id", sort=False):
        team_residuals[team_id] = group["res_win"].to_numpy(
            dtype=float
        )

    def _form_side(
        team_col: str, n_overall: np.ndarray
    ) -> np.ndarray:
        """Compute the D3 recency-weighted residual form per row side.

        Args:
            team_col: The row-table team id column to resolve.
            n_overall: The overall count of strictly-prior events per
                row (NaN = none), aligned to ``rows_df``.

        Returns:
            A ``(len(rows_df),)`` float array of residual-form values.

        Raises:
            Nothing.
        """
        out = np.zeros(len(rows_df), dtype=float)
        teams = rows_df[team_col].tolist()
        for i, (team, count) in enumerate(
            zip(teams, n_overall)
        ):
            if not np.isfinite(count) or count <= 0:
                continue
            arr = team_residuals.get(team)
            if arr is None:
                continue
            n_prior = min(int(count), len(arr))
            if n_prior <= 0:
                continue
            start = max(0, n_prior - window)
            values = arr[start:n_prior]
            ranks = np.arange(len(values) - 1, -1, -1, dtype=float)
            weights = decay ** ranks
            denom = float(weights.sum()) + prior_weight
            if denom == 0.0:
                continue
            out[i] = float((weights * values).sum() / denom)
        return out

    form_a = _form_side(asof.TEAM1_ID_COL, n_o_a)
    form_b = _form_side(asof.TEAM2_ID_COL, n_o_b)
    return {
        MAP_WIN_RATE_RESID: (map_rate_a - map_rate_b).astype(float),
        SIGNED_MARGIN_RESID: (margin_a - margin_b).astype(float),
        RESID_FORM: (form_a - form_b).astype(float),
    }
