"""Shared helper logic for the ``models/`` package (not a genuine utility).

This module is the single home for logic genuinely shared by more than
one ``models/`` module, so no models module ever imports a private
helper from a sibling models module. It deliberately lives under
``models/`` (not ``utils/``): it is model-support code — feature
assembly, standardization, hyperparameter validation, and the shared
numeric constants — not a leaf-level utility, and placing it in
``utils/`` would reopen the exact lateral-dependency problem this
package layout closes (and would violate the "``utils/`` is reserved
for genuine, leaf-level utilities" rule).

It is consumed by :mod:`models.ordinal_logit` (roadmap M20) and
:mod:`models.multinomial_logit` (roadmap M21), both of which need the
identical 13-feature vector (the roadmap's "compare M21 against M20 on
identical splits" requirement means the identical vector, not merely a
similar one), the same per-feature z-score standardizer, the same
hyperparameter validators, and the same probability-clip and Armijo
line-search constants. Like the rest of ``models/`` it has no CLI and
no file I/O of its own; history still flows exclusively through
``utils.asof`` inside the feature calls.

**Missing-value fallback policy (apply per-side before differencing).**
The M16/M17 features legitimately return ``None`` for "no signal";
each is converted to a neutral value *before* the A-minus-B
subtraction in :func:`build_feature_vector`:

- ``acs_form_diff`` / ``rating_form_diff``: if either side's
  ``FormStat.mean`` is ``None`` (zero qualifying maps), the feature is
  ``0.0`` (no signal), not a partial diff against the other side's
  real value.
- ``days_since_diff``: if either side's ``days_since_last_match`` is
  ``None`` (unseen team / no strictly-prior match), the feature is
  ``0.0`` (neutral, not a partial diff); otherwise each side's gap is
  capped at ``h2h_context.DAYS_SINCE_CAP_DAYS`` (30) days before
  subtracting (via :func:`features.h2h_context.rest_gap_diff`).
- ``roster_decay_diff``: if a side's ``decay_multiplier`` is ``None``
  (either ``changed is None`` — fewer than two evaluable maps — or
  ``changed is False``, i.e. no roster change declared), that side is
  treated as ``1.0`` (no penalty) before subtracting.
- ``map_round_margin_variance``: ``float("nan")`` when ``n <= 1`` for
  that map is replaced with ``0.0`` — documented as "no observed-
  variance signal contributes no information", not a statistically
  principled imputation.
- ``attack_side_win_rate_diff`` / ``signed_margin_diff`` /
  ``first_blood_diff`` (M38.5 additions; the M38.7 pruning removed
  ``defense_side_win_rate_diff`` and ``close_map_freq_diff``): **no
  fallback needed**. All three wrapped estimators
  (``side_win_rate.team_map_side_rate``,
  ``signed_margin.team_map_signed_margin``,
  ``first_blood.team_map_first_blood_rate``) return a numeric posterior
  ``.mean`` that degrades to exactly the (non-``None``) prior at zero
  as-of history, so a zero-history side contributes ``prior`` and the
  A-minus-B difference of two zero-history sides is ``0.0`` with no
  conditional (unlike the M16/M17 ``None``-returning estimators above).

**Standardization is its own, separate leakage boundary.** A
per-feature ``(mean, std)`` z-score standardizer is fit *only on the
assembled training design matrix* — never on test/held-out rows — via
:func:`fit_standardizer` / :func:`apply_standardizer`. This is a
second, distinct leakage boundary on top of each feature's own as-of
``<`` cutoff, and must be documented as such: the means/stds describe
the training population and would leak test-distribution information
if fit on the full data. A zero-variance training column standardizes
to ``0.0`` for every row (its std is replaced by ``1.0`` to guard the
divide-by-zero) rather than raising, since a degenerate/constant
column is plausible at this data scale.

**Region adjustment (M47.1b).** ``elo_differential`` is region-adjusted
when the matches table spans >= 2 league regions (an as-of ridge region
offset from cross-region maps, added into the existing Elo column — no
new column, same :data:`FEATURE_NAMES` order); it is identical to the
plain Elo differential otherwise (the v1 single-region fast path). Both
builders accept a keyword-only ``region_offset_prior_sd`` (default
:data:`features.elo.REGION_OFFSET_PRIOR_SD`); passing ``0.0`` disables
the adjustment.

**Region-strength extended feature set (M48).** After
:func:`build_feature_matrix`, :func:`build_region_feature_matrix`
assembles an opt-in wider matrix for a :class:`RegionFeatureSpec`:
the 13 default columns plus ``region_strength_diff`` (the hierarchical
as-of ``theta[r1] - theta[r2]`` from ``features.elo``) and optionally
``cross_elo_differential`` (the row's ``elo_differential`` column when
the pair is cross-region, else ``0.0``). This extended set is never
part of :data:`FEATURE_NAMES`; the default builders, drivers and v1
artifacts are untouched. Only explicit callers (the M49 harness and
later P37/P38) opt in via :func:`region_feature_names` and
:data:`M48_FEATURE_SPECS`.

**Opponent-adjusted extended feature set (M48b).** After
:func:`build_region_feature_matrix`, :func:`build_opponent_adjusted_matrix`
assembles a further opt-in wider matrix described by an
:class:`OpponentAdjustedSpec`: the M48 base columns with the raw
``map_win_rate_diff``/``signed_margin_diff`` columns either replaced in
place (``"replace"``) or kept and extended (``"append"``) by the
as-of expectation residuals from :mod:`features.opponent_adjusted`, and
optionally a recent-residual-form column. Expected probabilities come
from ``features.elo.batched_expected_win_probability`` (tau taken from
the spec's base region spec). These names are never part of
:data:`FEATURE_NAMES`; default builders, drivers and v1 artifacts stay
byte-identical. Presets live in :data:`M48B_FEATURE_SPECS`.

**Cold-side strength imputation (task 160, opt-in).** All four public
builders accept a keyword-only ``cold_impute_policy`` (default
:data:`features.cold_impute.LIVE_POLICY`, bound at definition time).
When a policy is set and ``initial_ratings`` is non-empty, the six
strength features of :data:`features.cold_impute.COLD_IMPUTE_FEATURES`
are shifted by ``slope * (off_A - off_B)`` *last* (after the cached base
vector and any map-scope substitution) — the candidate C1 of task 160.
With flat priors (an empty or absent mapping) every offset is zero and
the policy is a no-op. ``None`` keeps the historical behaviour
byte-identical.

**Model form presets (M48c).** "The adopted model form" is a named
:class:`ModelFormSpec` in :data:`MODEL_FORM_SPECS`, selected by
:data:`ADOPTED_MODEL_FORM` (updated mechanically by task 115 from the
pre-registered M48c decision rule). A spec names the M48 feature set
(key of :data:`M48_FEATURE_SPECS`, built with
:func:`build_region_feature_matrix` and named by
:func:`region_feature_names`), the global L2 strength, optional
feature-specific L2 weights (:func:`model_form_penalty_vector`, passed
as ``penalty_weights`` to ``models.ordinal_logit.fit``) and an optional
cross-region temperature prior SD (``sigma`` of
``models.temperature_scaling.fit_cross_temperature``). One invariant:
**the temperature parameters are not frozen numbers** — they are refit
at every retrain by the same out-of-fold procedure (``fit_temperature``
for the within temperature ``T_w``, then ``fit_cross_temperature`` for
``T_c`` when the prior SD is not ``None``). P35b's serving path
(``drivers/evaluate.py``'s model-form branch) rebuilds the spec from
the artifact's stored ``region_spec`` via :func:`region_spec_from_dict`
and computes one map's extended vector with
:func:`build_region_feature_vector`, then applies
``temperature_scaling.select_temperature(is_cross, T_w, T_c)`` at
predict time.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from features import (
    closeness,
    cold_impute,
    elo,
    first_blood,
    h2h_context,
    map_win_rate,
    opponent_adjusted,
    player_form,
    roster_churn,
    side_win_rate,
    signed_margin,
)
from utils import asof

# The 13 features in the fixed order every model consumes, one shared
# coefficient each. Team-specific features are expressed as A-minus-B
# differences (A = team1_id, B = team2_id, matching the
# ``drivers.labels``/``models.four_way_baseline`` convention) so one
# coefficient vector applies regardless of which side is "A" in a given
# match row. See this module's docstring and :func:`build_feature_vector`
# for the exact per-feature recipe and the missing-value fallbacks.
# (M38.7: pruned ``close_map_freq_diff`` and ``defense_side_win_rate_diff``
# down from the M38.5 15-feature tuple to these 13.)
# Under a roster_churn_policy, column 9 carries the off-season churn
# diff (opt-in, evaluation only).
# churn_elo_policy: columns 1 and 13 use the regressed replay.
# Under player_continuity_policy, columns 4/5 carry player form diffs.
FEATURE_NAMES = (
    "map_win_rate_diff",
    "elo_differential",
    "ot_rate_diff",
    "map_round_margin_variance",
    "acs_form_diff",
    "rating_form_diff",
    "h2h_win_rate_centered",
    "event_stage",
    "days_since_diff",
    "roster_decay_diff",
    "attack_side_win_rate_diff",
    "signed_margin_diff",
    "first_blood_diff",
)

# The four outcome categories in ordinal order, mirroring
# ``drivers.labels.OUTCOME_LABELS`` (documented, deliberately *not*
# imported: this module must not depend on ``drivers/``). Index 0 is
# "A-regulation", 1 "A-OT", 2 "B-OT", 3 "B-regulation" — the order
# each consuming model's :func:`predict_proba` returns and
# ``utils.scoring``'s metrics expect.
OUTCOME_LABELS = ("A-regulation", "A-OT", "B-OT", "B-regulation")

# Clip epsilon for the category probabilities before the log in the
# negative log-likelihood (same epsilon convention as
# ``features.map_win_rate._PROB_CLIP_EPS``). Every model's link
# (cumulative logit, softmax, binary logit) guarantees strictly
# positive probabilities for any finite linear predictor, so the clip
# is defensive floor/sky coverage for extreme inputs, not a live-data
# fix.
_PROB_CLIP_EPS = 1e-12

# Armijo line-search constants: the sufficient-decrease parameter and
# the maximum number of step halvings (step starts at 1.0, halving up to
# this many times) before an iteration is declared unable to make
# progress.
_ARMIJO_C = 1e-4
_LINE_SEARCH_MAX_STEPS = 50

# Number of categories (the length of OUTCOME_LABELS / the K of each
# consuming model).
_N_CATEGORIES = 4


def _sigmoid(x: float) -> float:
    """Return the logistic sigmoid of ``x``, computed stably.

    ``1 / (1 + exp(-x))`` evaluated in the numerically-stable branch
    that avoids ``exp(-x)`` overflowing to ``inf`` for large negative
    ``x`` (and, symmetrically, avoids ``exp(x)`` overflowing for large
    positive ``x``). ``sigmoid`` is strictly increasing, so with
    strictly increasing thresholds the three ``C_j`` of the ordinal
    link stay strictly ordered.

    Args:
        x: The scalar argument (typically ``theta_j + eta`` for the
            ordinal link or ``alpha + x . beta`` for the binary link).

    Returns:
        The sigmoid value as a ``float`` in ``(0, 1)`` (asymptotically
        approaching but never reaching 0 and 1 for finite ``x``).

    Raises:
        Nothing (the formula is total for any finite input).
    """
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _validate_l2_lambda(l2_lambda) -> float:
    """Validate the L2 strength and return it as a float.

    The L2 strength must be a non-negative finite real: a negative value
    would anti-regularize (grow coefficients unboundedly) and NaN/inf
    would poison every gradient step.

    Args:
        l2_lambda: The proposed L2 strength.

    Returns:
        ``l2_lambda`` as a ``float``.

    Raises:
        ValueError: If it cannot be coerced to a float, or if the result
            is NaN, infinite, or negative.
    """
    try:
        value = float(l2_lambda)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"l2_lambda must be a non-negative finite real number, got {l2_lambda!r}"
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"l2_lambda must be a non-negative finite real number, got {l2_lambda!r}"
        )
    return value


def _validate_positive_int(value, name: str) -> int:
    """Validate a positive integer parameter and return it as an ``int``.

    Used for ``max_iter``: rejects bools (which are int-coercible but
    never intended), non-integral values, and non-positive values.

    Args:
        value: The proposed parameter value.
        name: The parameter name for the error message.

    Returns:
        ``value`` as a positive ``int``.

    Raises:
        ValueError: If ``value`` is a bool, not integer-valued, or
            ``<= 0``.
    """
    if type(value) is bool:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    if result != value or result <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return result


def _validate_positive_float(value, name: str) -> float:
    """Validate a positive finite parameter and return it as a ``float``.

    Used for ``grad_tol``/``loss_tol``: both are convergence tolerances
    that must be strictly positive and finite (zero or negative would
    disable or invert the convergence checks; NaN/inf would poison them).

    Args:
        value: The proposed parameter value.
        name: The parameter name for the error message.

    Returns:
        ``value`` as a positive finite ``float``.

    Raises:
        ValueError: If it cannot be coerced to a float, or if the result
            is NaN, infinite, or ``<= 0``.
    """
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive real number, got {value!r}") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(
            f"{name} must be a positive finite real number, got {value!r}"
        )
    return result


def fit_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit the per-feature z-score standardizer on a design matrix.

    Computes the per-column ``(mean, std)`` of ``X`` (population std,
    matching numpy's ``std`` convention). A zero-variance column's std
    is replaced with ``1.0`` rather than raising, so
    :func:`apply_standardizer` turns that column into ``0.0`` for every
    row (a degenerate/constant training column contributes no signal);
    see this module's docstring's standardization bullet.

    Args:
        X: The design matrix to compute statistics from, ``(n, p)``
            floats.

    Returns:
        A ``(means, stds)`` tuple of ``(p,)`` numpy arrays: the
        per-column means and the per-column stds (zero-variance columns
        carry ``1.0``).

    Raises:
        ValueError: If ``X`` is empty or is not a 2-D array (no
            per-column statistics exist for an empty matrix).
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError(
            "fit_standardizer requires a non-empty 2-D design matrix, got "
            f"shape {X_arr.shape}"
        )
    means = X_arr.mean(axis=0)
    stds = X_arr.std(axis=0)
    zero_variance = stds == 0.0
    stds = np.where(zero_variance, 1.0, stds)
    return means, stds


def apply_standardizer(
    X: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    """Standardize a design matrix with pre-computed (mean, std) statistics.

    Applies ``(X - means) / stds`` column-wise. With the
    :func:`fit_standardizer` zero-variance guard (``std == 1.0`` for a
    constant column), a zero-variance column standardizes to ``0.0`` for
    every row instead of dividing by zero.

    Args:
        X: The design matrix to standardize, ``(n, p)`` floats.
        means: The per-column means, length ``p``.
        stds: The per-column stds, length ``p`` (all non-zero; see
            :func:`fit_standardizer`).

    Returns:
        The standardized matrix as a ``(n, p)`` numpy array of ``float``.

    Raises:
        ValueError: If ``means``/``stds`` do not have exactly as many
            entries as ``X`` has columns (a shape mismatch would
            silently misalign columns).
    """
    X_arr = np.asarray(X, dtype=float)
    means_arr = np.asarray(means, dtype=float)
    stds_arr = np.asarray(stds, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError(
            f"apply_standardizer requires a 2-D design matrix, got shape {X_arr.shape}"
        )
    if means_arr.shape[0] != X_arr.shape[1] or stds_arr.shape[0] != X_arr.shape[1]:
        raise ValueError(
            f"standardizer has {means_arr.shape[0]} means / {stds_arr.shape[0]} "
            f"stds but X has {X_arr.shape[1]} columns; they must match"
        )
    return (X_arr - means_arr) / stds_arr


def decay_weights(
    dates,
    ref_date: str | pd.Timestamp,
    half_life: float,
) -> np.ndarray:
    """Compute exponential-decay per-row sample weights by row age.

    The M43.5a weighting rule (decision D1/D2): each row's raw weight is
    ``0.5 ** (age_i / half_life)`` where ``age_i`` is the number of days
    from that row's date to ``ref_date`` (so the most recent row has
    ``age == 0`` and raw weight ``1.0``, and a row one half-life older
    has raw weight ``0.5``). ``ref_date`` must be the *latest* date
    among the rows being weighted (in walk-forward CV, the fold's own
    max training date), so validation dates never leak into the weights;
    any row dated after ``ref_date`` raises. The raw weights are then
    rescaled to mean ``1.0`` over the input rows so the weighted
    log-likelihood sum keeps the unweighted scale and ``l2_lambda``
    keeps its meaning (D2).

    Dates are parsed through :func:`utils.asof.parse_date_column` (never
    ``pandas.to_datetime`` directly on a materialised table) and
    ``ref_date`` through :func:`utils.asof.parse_query_date`, so the
    usual as-of null/unparseable-date guards apply unchanged.

    Args:
        dates: An array-like of ISO-8601 date strings (one per row, the
            same length as the rows being weighted). Each must be
            parseable and non-null; any date strictly after ``ref_date``
            is rejected.
        ref_date: The reference date for age computation (a single
            ISO-8601 date string or a ``pandas.Timestamp``), normally
            the latest date among ``dates``.
        half_life: The decay half-life in days: a strictly positive
            finite ``float``, or ``math.inf`` for uniform (all-ones)
            weights. NaN, zero, and negative values are rejected.

    Returns:
        A ``(len(dates),)`` numpy array of ``float`` weights, each in
        ``(0, 1]`` before normalisation and rescaled to mean ``1.0``.
        ``half_life == math.inf`` returns all ones (exactly the
        unweighted case).

    Raises:
        ValueError: If ``half_life`` is not a positive float or
            ``math.inf``; if any ``dates`` value is null or
            unparseable (propagated from
            :func:`utils.asof.parse_date_column`); if ``ref_date`` is
            null/unparseable/timezone-aware (propagated from
            :func:`utils.asof.parse_query_date`); or if any date is
            strictly after ``ref_date``.
        TypeError: If ``dates`` is not array-like, or if ``ref_date``
            is list-like (propagated from
            :func:`utils.asof.parse_query_date`).
    """
    invalid_half_life = (
        "half_life must be a positive float or math.inf, "
        f"got {half_life!r}"
    )
    if type(half_life) is bool:
        raise ValueError(invalid_half_life)
    try:
        hl = float(half_life)
    except (TypeError, ValueError) as exc:
        raise ValueError(invalid_half_life) from exc
    if math.isnan(hl) or hl <= 0.0:
        raise ValueError(invalid_half_life)

    parsed = asof.parse_date_column(pd.Series(dates))
    ref = asof.parse_query_date(ref_date)
    age_days = (ref - parsed).dt.total_seconds().to_numpy() / 86400.0
    if (age_days < 0.0).any():
        raise ValueError(
            "decay_weights requires every date to be on or before "
            f"ref_date={ref_date!r}, but some dates are after it"
        )
    weights = 0.5 ** (age_days / hl)
    return weights / float(weights.mean())


def _match_id_for(
    team1_id: str,
    team2_id: str,
    date: str,
    matches_df: pd.DataFrame,
) -> str:
    """Resolve the unique match row for a (team1, team2, date) triple.

    Feature ``event_stage`` needs the *match*'s ``event_name`` (and
    therefore its ``match_id``), but the fixed feature-builder signature
    carries no ``match_id`` argument. This helper recovers it by locating
    the unique match row matching the two team ids and the as-of date.
    At v1 scale the ``(team1_id, team2_id, date)`` triple is unique per
    match (verified against the real data: every match has a distinct
    timestamp), so the lookup is unambiguous; the guard below fails
    loudly if a future dataset makes it ambiguous, rather than silently
    picking an arbitrary row.

    Args:
        team1_id: The queried team1's stable id ("A").
        team2_id: The queried team2's stable id ("B").
        date: The match's own date string (the as-of cutoff).
        matches_df: The materialised ``matches`` table (needs
            ``team1_id``, ``team2_id``, ``date``, ``match_id``).

    Returns:
        The ``match_id`` of the unique matching row, as a ``str``.

    Raises:
        KeyError: If ``matches_df`` lacks a required column (propagated
            from :func:`utils.asof.require_columns`).
        ValueError: If zero or more than one match row matches the
            triple (the event-stage feature would be undefined or
            ambiguous).
    """
    asof.require_columns(
        matches_df,
        (asof.TEAM1_ID_COL, asof.TEAM2_ID_COL, asof.DATE_COL, asof.MATCH_ID_COL),
        "matches_df",
    )
    matches = matches_df[
        (matches_df[asof.TEAM1_ID_COL] == team1_id)
        & (matches_df[asof.TEAM2_ID_COL] == team2_id)
        & (matches_df[asof.DATE_COL] == date)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one match for (team1_id={team1_id!r}, "
            f"team2_id={team2_id!r}, date={date!r}) to resolve the "
            f"event-stage match_id, found {len(matches)}"
        )
    return matches.iloc[0][asof.MATCH_ID_COL]


# D2-D4: per-public-call feature-vector memo. A ContextVar holding a
# dict keyed by (namespace, scalar arguments, tuple of table object ids)
# while a scope is open (None outside any scope). ContextVar is
# thread-safe (no global mutable dict), nested scopes reuse the outer
# cache, and the stored value keeps strong references to the input
# tables so ids cannot be reused by garbage collection while the cache
# is alive.
_FEATURE_VECTOR_CACHE: contextvars.ContextVar[dict | None] = (
    contextvars.ContextVar("_FEATURE_VECTOR_CACHE", default=None)
)


@contextlib.contextmanager
def feature_vector_cache_scope() -> Iterator[None]:
    """Open a per-call memo scope for map/ban/pick feature vectors.

    Inside the scope, :func:`cached_feature_vector` stores each
    computed vector keyed by its namespace, scalar arguments and table
    identities, and returns a copy of the stored array on every call.
    The scope creates a fresh cache dict on entry and always resets the
    ContextVar on exit, including when an exception escapes the ``with``
    block, so nothing persists across calls and memory cannot grow. A
    nested scope is a no-op that reuses the outer cache.

    Returns:
        A context manager that yields ``None`` (nothing).

    Raises:
        Nothing of its own; exceptions from the body propagate after the
        cache is reset.
    """
    if _FEATURE_VECTOR_CACHE.get() is not None:
        yield
        return
    token = _FEATURE_VECTOR_CACHE.set({})
    try:
        yield
    finally:
        _FEATURE_VECTOR_CACHE.reset(token)


def cached_feature_vector(
    namespace: str,
    scalar_key: tuple,
    tables: tuple,
    compute: Callable[[], np.ndarray],
) -> np.ndarray:
    """Memoise one feature vector within the active cache scope.

    Outside :func:`feature_vector_cache_scope` this simply calls
    ``compute()`` and returns its array unchanged (no copy). Inside a
    scope the cache key is ``(namespace, scalar_key, tuple(id(t) for t
    in tables))``; the cached entry stores the ``tables`` tuple itself
    so its strong references pin the DataFrame objects and their ids
    cannot be reused by garbage collection while the cache is alive.
    Every call returns ``vector.copy()`` so callers may mutate their
    row without corrupting the cache. If the key is unhashable (for
    example a list-like ``date``), caching is skipped and ``compute()``
    runs directly so callers see the same exception as uncached code.

    Args:
        namespace: The cache namespace (``"map"``, ``"ban"`` or
            ``"pick"``) separating builders that share scalar shapes.
        scalar_key: The builder's non-table arguments in signature
            order.
        tables: The builder's DataFrame arguments in signature order.
        compute: Zero-argument callable computing the vector on a cache
            miss.

    Returns:
        The feature vector as a numpy array: ``compute()``'s own array
        outside a scope, or a fresh copy of the cached array inside a
        scope.

    Raises:
        TypeError: Propagated from ``compute`` (for example a list-like
            query date); an unhashable cache key itself never raises.
        Exception: Any exception raised by ``compute`` propagates and is
            never cached.
    """
    cache = _FEATURE_VECTOR_CACHE.get()
    if cache is None:
        return compute()
    key = (namespace, scalar_key, tuple(id(t) for t in tables))
    try:
        hash(key)
    except TypeError:
        return compute()
    hit = cache.get(key)
    if hit is None:
        vector = compute()
        cache[key] = (tables, vector)
    else:
        vector = hit[1]
    return vector.copy()


def _initial_ratings_cache_key(validated: Mapping[str, float]) -> tuple | None:
    """Return the feature-vector cache key suffix for a rating mapping.

    ``None`` for an empty or absent mapping (so today's cache keys are
    unchanged); otherwise a sorted tuple of ``(key, value)`` pairs.

    Args:
        validated: The validated mapping returned by
            ``features.elo._validate_initial_ratings`` (possibly
            empty).

    Returns:
        ``None`` when the mapping is empty, else
        ``tuple(sorted(validated.items()))``.

    Raises:
        Nothing.
    """
    if not validated:
        return None
    return tuple(sorted(validated.items()))


def _compute_feature_vector(
    team1_id: str,
    team2_id: str,
    map_name: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    *,
    region_offset_prior_sd: float = elo.REGION_OFFSET_PRIOR_SD,
    initial_ratings: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Build the 13-feature vector for one map, in FEATURE_NAMES order.

    This is the uncached computation behind :func:`build_feature_vector`.

    Computes every feature exactly as the consuming models' designs
    specify (section A of :mod:`models.ordinal_logit`'s design; the
    identical vector is used unchanged by :mod:`models.multinomial_logit`
    — that is the entire point of "identical splits" comparability),
    each as of the map's own match ``date`` (strict ``<`` boundary,
    inherited unchanged from each feature module's own ``utils.asof``
    usage — this module adds no new date filtering), with team-specific
    features expressed as A-minus-B differences (A = ``team1_id``, B =
    ``team2_id``). The missing-value fallback policy from this module's
    docstring is applied per-side *before* differencing. No
    normalization/standardization happens here — the returned values are
    raw feature values; standardization is :func:`fit_standardizer` /
    :func:`apply_standardizer`'s job (training-side only).

    The three features added by roadmap M38.5 that survive M38.7's
    pruning (steps 11-13 below — ``attack_side_win_rate_diff``,
    ``signed_margin_diff``, ``first_blood_diff``) need **no
    missing-value fallback**: all three wrapped estimators
    (:func:`features.side_win_rate.team_map_side_rate`,
    :func:`features.signed_margin.team_map_signed_margin`,
    :func:`features.first_blood.team_map_first_blood_rate`) return a
    numeric posterior ``.mean`` that degrades to exactly the (non-``None``)
    prior when the team has zero as-of history on the map — never
    ``None``. A zero-history side therefore contributes ``prior`` and the
    A-minus-B difference of two zero-history sides is naturally ``0.0``,
    so no ``if ... is None`` fallback code is needed (unlike the
    ``acs_form_diff``/``days_since_diff``/``roster_decay_diff`` steps
    immediately above, which wrap M16/M17 estimators that do return
    ``None``). (The two M38.5 features pruned by M38.7 —
    ``close_map_freq_diff`` and ``defense_side_win_rate_diff`` — were
    removed from this vector entirely.)

    Args:
        team1_id: The queried team1's stable id ("A").
        team2_id: The queried team2's stable id ("B").
        map_name: The map to predict for (normalized inside each feature
            estimator, so case/whitespace never break a match).
        date: The as-of cutoff; rows dated ``>=`` this are excluded
            (strict ``<``).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        player_map_stats_df: The materialised ``player_map_stats`` table
            (needed by the M16/M17 features and the M38.4 first-blood
            feature; required because the fixed model interface does not
            pass it — see this module's docstring and the consuming
            models' :func:`models.ordinal_logit.make_model_fn` /
            :func:`models.multinomial_logit.make_model_fn`).
        region_offset_prior_sd: The Gaussian prior SD in Elo points for
            the M47.1b region offset added into ``elo_differential``
            (keyword-only; default
            :data:`features.elo.REGION_OFFSET_PRIOR_SD`). ``0.0``
            disables the adjustment; a single-region table takes the
            fast path and leaves the Elo column untouched.
        initial_ratings: Optional mapping from feature key to a
            cold-start starting Elo (M55c2, keyword-only; default
            ``None``). Validated with
            ``features.elo._validate_initial_ratings`` and passed to
            ``features.elo.elo_differential``. ``None`` or empty is
            bit-identical to today; keys that never appear in the
            tables are inert except for the cache-key fingerprint.
            Must be empty/absent when ``region_offset_prior_sd`` is
            non-zero.

    Returns:
        A 13-vector numpy array of ``float`` in :data:`FEATURE_NAMES`
        order: ``map_win_rate_diff, elo_differential, ot_rate_diff,
        map_round_margin_variance, acs_form_diff, rating_form_diff,
        h2h_win_rate_centered, event_stage, days_since_diff,
        roster_decay_diff, attack_side_win_rate_diff,
        signed_margin_diff, first_blood_diff``.

    Raises:
        ValueError: If a feature's as-of history contains a null/tied
            score or a null/unparseable date, if ``k``/window/threshold
            hyperparameters are invalid, if the match row for
            ``(team1_id, team2_id, date)`` is not unique (see
            :func:`_match_id_for`), if a ``player_map_stats`` team name
            matches neither side of its match, if the two side names
            of a match collide, or if ``region_offset_prior_sd`` or a
            region-offset fit is invalid (all propagated from the
            individual feature modules); or if a non-empty
            ``initial_ratings`` mapping is combined with a non-zero
            ``region_offset_prior_sd``.
        TypeError: If ``initial_ratings`` is not a mapping or has a
            non-string key (propagated from
            ``features.elo._validate_initial_ratings``).
        KeyError: If any table lacks a required column (propagated from
            the individual feature modules / :func:`_match_id_for`).
        TypeError: If the query date is list-like (propagated from
            ``utils.asof`` via the feature modules).
        ConfigError: If ``map_name`` or an as-of map's ``map_name`` is
            not a string (propagated from
            :func:`utils.config.normalize_map_name` via the feature
            modules).
    """
    overrides = elo._validate_initial_ratings(initial_ratings)
    if overrides and region_offset_prior_sd != 0.0:
        raise ValueError(
            "initial_ratings requires region_offset_prior_sd == 0 "
            f"(got {region_offset_prior_sd!r})"
        )
    # 1. map_win_rate_diff — shrunk per-map win rate, A minus B.
    map_win_a = map_win_rate.team_map_win_rate(
        team1_id, map_name, date, matches_df, maps_df, map_win_rate.DEFAULT_K
    ).mean
    map_win_b = map_win_rate.team_map_win_rate(
        team2_id, map_name, date, matches_df, maps_df, map_win_rate.DEFAULT_K
    ).mean
    map_win_rate_diff = map_win_a - map_win_b

    # 2. elo_differential — signed A-minus-B already, from one shared
    #    league replay. M47.1b adds the as-of region offset (0.0 on the
    #    v1 single-region fast path or when unknown/same region), into
    #    the existing Elo column.
    elo_diff = elo.elo_differential(
        team1_id,
        team2_id,
        date,
        matches_df,
        maps_df,
        k=elo.DEFAULT_K,
        initial_rating=elo.INITIAL_RATING,
        initial_ratings=overrides or None,
    ).differential
    region_adj = elo.region_offset_adjustment(
        team1_id,
        team2_id,
        date,
        matches_df,
        maps_df,
        k=elo.DEFAULT_K,
        initial_rating=elo.INITIAL_RATING,
        prior_sd=region_offset_prior_sd,
    )
    if region_adj != 0.0:
        elo_diff += region_adj

    # 3. ot_rate_diff — heavily-shrunk team OT rate, A minus B.
    ot_a = closeness.team_ot_rate(
        team1_id,
        date,
        matches_df,
        maps_df,
        k=closeness.DEFAULT_OT_K,
    ).mean
    ot_b = closeness.team_ot_rate(
        team2_id,
        date,
        matches_df,
        maps_df,
        k=closeness.DEFAULT_OT_K,
    ).mean
    ot_rate_diff = ot_a - ot_b

    # 4. map_round_margin_variance — match-level (not a team diff);
    #    NaN (n <= 1) replaced with 0.0 per the documented fallback.
    margin_var = closeness.map_round_margin_variance(
        map_name, date, matches_df, maps_df
    ).variance
    if math.isnan(margin_var):
        map_round_margin_variance = 0.0
    else:
        map_round_margin_variance = float(margin_var)

    # 5/6. acs_form_diff / rating_form_diff — recency-weighted form,
    #    A minus B, with the either-side-None -> 0.0 fallback.
    form_a = player_form.team_player_form(
        team1_id,
        date,
        matches_df,
        maps_df,
        player_map_stats_df,
        n=player_form.DEFAULT_FORM_WINDOW,
        decay_rate=player_form.DEFAULT_DECAY_RATE,
    )
    form_b = player_form.team_player_form(
        team2_id,
        date,
        matches_df,
        maps_df,
        player_map_stats_df,
        n=player_form.DEFAULT_FORM_WINDOW,
        decay_rate=player_form.DEFAULT_DECAY_RATE,
    )
    if form_a.acs.mean is None or form_b.acs.mean is None:
        acs_form_diff = 0.0
    else:
        acs_form_diff = form_a.acs.mean - form_b.acs.mean
    if form_a.rating.mean is None or form_b.rating.mean is None:
        rating_form_diff = 0.0
    else:
        rating_form_diff = form_a.rating.mean - form_b.rating.mean

    # 7. h2h_win_rate_centered — shrunk H2H mean minus the 0.5 prior
    #    (0 = no/even history, matching the estimator's own
    #    full-shrinkage default).
    h2h_mean = h2h_context.team_pair_h2h(
        team1_id,
        team2_id,
        date,
        matches_df,
        maps_df,
        k=h2h_context.DEFAULT_H2H_K,
    ).mean
    h2h_win_rate_centered = h2h_mean - h2h_context.H2H_PRIOR

    # 8. event_stage — the match's own stage (match-level int), resolved
    #    through the unique (team1, team2, date) match row.
    match_id = _match_id_for(team1_id, team2_id, date, matches_df)
    event_stage = float(
        h2h_context.match_event_stage(match_id, matches_df)
    )

    # 9. days_since_diff — rest gap, A minus B, neutral (0.0) when
    #     either side has no prior match, each side capped at 30 days.
    days_a = h2h_context.days_since_last_match(team1_id, date, matches_df)
    days_b = h2h_context.days_since_last_match(team2_id, date, matches_df)
    days_since_diff = h2h_context.rest_gap_diff(days_a, days_b)

    # 10. roster_decay_diff — post-change decay multiplier, A minus B,
    #     with None (changed is None/False) treated as 1.0 per the
    #     fallback.
    roster_a = h2h_context.team_roster_change(
        team1_id,
        date,
        matches_df,
        maps_df,
        player_map_stats_df,
        jaccard_threshold=h2h_context.DEFAULT_JACCARD_THRESHOLD,
        half_life_days=h2h_context.DEFAULT_HALF_LIFE_DAYS,
    )
    roster_b = h2h_context.team_roster_change(
        team2_id,
        date,
        matches_df,
        maps_df,
        player_map_stats_df,
        jaccard_threshold=h2h_context.DEFAULT_JACCARD_THRESHOLD,
        half_life_days=h2h_context.DEFAULT_HALF_LIFE_DAYS,
    )
    decay_a = roster_a.decay_multiplier if roster_a.decay_multiplier is not None else 1.0
    decay_b = roster_b.decay_multiplier if roster_b.decay_multiplier is not None else 1.0
    roster_decay_diff = decay_a - decay_b

    # 11. attack_side_win_rate_diff — two-level shrunk per-map
    #     attack-phase round win rates (M38.2), A minus B, with the
    #     CV-chosen outer k (BEST_K_ATTACK; NOT DEFAULT_K, which is the
    #     no-CV fallback). Zero history on the map degrades each side to
    #     its shrunk overall-phase prior, never None, so no fallback
    #     branch is needed (see the docstring). (M38.7: the sibling
    #     defense_side_win_rate_diff feature was pruned, so only the
    #     attack half of M38.2's two-side-rate feature survives here.)
    attack_a = side_win_rate.team_map_side_rate(
        team1_id,
        map_name,
        side_win_rate.PHASE_ATTACK,
        date,
        matches_df,
        maps_df,
        side_win_rate.BEST_K_ATTACK,
    ).mean
    attack_b = side_win_rate.team_map_side_rate(
        team2_id,
        map_name,
        side_win_rate.PHASE_ATTACK,
        date,
        matches_df,
        maps_df,
        side_win_rate.BEST_K_ATTACK,
    ).mean
    attack_side_win_rate_diff = attack_a - attack_b

    # 12. signed_margin_diff — two-level shrunk mean signed round margin
    #     (M38.3), A minus B, with the fixed outer k DEFAULT_MAP_K (M38.3
    #     ran no CV; DEFAULT_MAP_K is the real, documented constant).
    #     Zero history degrades each side to the 0.0 league prior.
    margin_a = signed_margin.team_map_signed_margin(
        team1_id,
        map_name,
        date,
        matches_df,
        maps_df,
        signed_margin.DEFAULT_MAP_K,
    ).mean
    margin_b = signed_margin.team_map_signed_margin(
        team2_id,
        map_name,
        date,
        matches_df,
        maps_df,
        signed_margin.DEFAULT_MAP_K,
    ).mean
    signed_margin_diff = margin_a - margin_b

    # 13. first_blood_diff — two-level shrunk first-blood rate (M38.4), A
    #     minus B, with the CV-chosen outer k first_blood.BEST_K. The one
    #     M38.5 feature that also reads player_map_stats_df (already a
    #     parameter). Zero history degrades each side to the 0.5
    #     structural prior.
    fb_a = first_blood.team_map_first_blood_rate(
        team1_id,
        map_name,
        date,
        matches_df,
        maps_df,
        player_map_stats_df,
        first_blood.BEST_K,
    ).mean
    fb_b = first_blood.team_map_first_blood_rate(
        team2_id,
        map_name,
        date,
        matches_df,
        maps_df,
        player_map_stats_df,
        first_blood.BEST_K,
    ).mean
    first_blood_diff = fb_a - fb_b

    return np.asarray(
        [
            map_win_rate_diff,
            elo_diff,
            ot_rate_diff,
            map_round_margin_variance,
            acs_form_diff,
            rating_form_diff,
            h2h_win_rate_centered,
            event_stage,
            days_since_diff,
            roster_decay_diff,
            attack_side_win_rate_diff,
            signed_margin_diff,
            first_blood_diff,
        ],
        dtype=float,
    )


def _cold_impute_delta(
    team1_id: str,
    team2_id: str,
    date: str,
    matches_df: pd.DataFrame,
    overrides: Mapping[str, float],
    ratings_key: tuple | None,
) -> float:
    """Return the single-row cold prior offset differential (A - B).

    Calls ``features.h2h_context.days_since_last_match`` for each side
    (``None`` means the side is cold) and computes the per-side offsets
    with ``features.cold_impute.side_offsets``. The result is memoised
    under the ``"cold"`` namespace of
    :func:`cached_feature_vector`, keyed by
    ``(team1_id, team2_id, date)`` plus the ``ratings_key`` suffix
    when the overrides mapping is non-empty, so the ``"map"`` cache
    entries stay the unimputed base.

    Args:
        team1_id: The queried team1's feature key (A).
        team2_id: The queried team2's feature key (B).
        date: The as-of cutoff (strict ``<``).
        matches_df: The materialised ``matches`` table.
        overrides: The validated non-empty ``initial_ratings`` mapping.
        ratings_key: The sorted mapping cache key suffix (``None`` when
            the mapping is empty).

    Returns:
        The float differential ``off_A - off_B`` (``0.0`` when both
        sides have history or neither has a non-flat prior).

    Raises:
        KeyError: If ``matches_df`` lacks a required column
            (propagated from
            ``features.h2h_context.days_since_last_match``).
        ValueError: If the query date or a match date is
            null/unparseable (propagated from ``utils.asof`` via
            ``features.h2h_context.days_since_last_match``).
        TypeError: If the query date is list-like (propagated from
            ``utils.asof`` via
            ``features.h2h_context.days_since_last_match``).
    """
    cold_key: tuple = (team1_id, team2_id, date)
    if ratings_key is not None:
        cold_key = cold_key + (ratings_key,)

    def _compute() -> np.ndarray:
        """Compute the pair's delta as a one-element float array.

        Args:
            Nothing (reads the closure variables).

        Returns:
            A ``(1,)`` float numpy array holding ``off_A - off_B``.

        Raises:
            KeyError: If ``matches_df`` lacks a required column
                (propagated from ``days_since_last_match``).
            ValueError: If a date is null/unparseable (propagated from
                ``utils.asof`` via ``days_since_last_match``).
            TypeError: If the query date is list-like (propagated from
                ``utils.asof``).
        """
        has_a = (
            h2h_context.days_since_last_match(
                team1_id, date, matches_df
            )
            is not None
        )
        has_b = (
            h2h_context.days_since_last_match(
                team2_id, date, matches_df
            )
            is not None
        )
        offsets = cold_impute.side_offsets(
            (team1_id, team2_id),
            np.asarray([has_a, has_b], dtype=bool),
            overrides,
        )
        return np.asarray([offsets[0] - offsets[1]], dtype=float)

    delta = cached_feature_vector(
        "cold", cold_key, (matches_df,), _compute
    )
    return float(delta[0])


def build_feature_vector(
    team1_id: str,
    team2_id: str,
    map_name: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    *,
    region_offset_prior_sd: float = elo.REGION_OFFSET_PRIOR_SD,
    initial_ratings: Mapping[str, float] | None = None,
    map_scope_policy: map_win_rate.MapScopePolicy | None = None,
    cold_impute_policy: cold_impute.ColdImputePolicy | None = (
        cold_impute.LIVE_POLICY
    ),
) -> np.ndarray:
    """Build the 13-feature vector for one map, in FEATURE_NAMES order.

    Computes every feature exactly as the consuming models' designs
    specify (section A of :mod:`models.ordinal_logit`'s design; the
    identical vector is used unchanged by :mod:`models.multinomial_logit`
    — that is the entire point of "identical splits" comparability),
    each as of the map's own match ``date`` (strict ``<`` boundary,
    inherited unchanged from each feature module's own ``utils.asof``
    usage — this module adds no new date filtering), with team-specific
    features expressed as A-minus-B differences (A = ``team1_id``, B =
    ``team2_id``). The missing-value fallback policy from this module's
    docstring is applied per-side *before* differencing. No
    normalization/standardization happens here — the returned values are
    raw feature values; standardization is :func:`fit_standardizer` /
    :func:`apply_standardizer`'s job (training-side only).

    **Task-106 cache:** inside
    :func:`models._shared.feature_vector_cache_scope` this returns a
    copy of a memoised vector keyed by the argument values and input
    table identities (so repeated calls within one ``predict()`` call
    compute once per distinct team pair, map, date and prior SD);
    outside a scope it computes exactly as before.

    The three features added by roadmap M38.5 that survive M38.7's
    pruning (steps 11-13 below — ``attack_side_win_rate_diff``,
    ``signed_margin_diff``, ``first_blood_diff``) need **no
    missing-value fallback**: all three wrapped estimators
    (:func:`features.side_win_rate.team_map_side_rate`,
    :func:`features.signed_margin.team_map_signed_margin`,
    :func:`features.first_blood.team_map_first_blood_rate`) return a
    numeric posterior ``.mean`` that degrades to exactly the (non-``None``)
    prior when the team has zero as-of history on the map — never
    ``None``. A zero-history side therefore contributes ``prior`` and the
    A-minus-B difference of two zero-history sides is naturally ``0.0``,
    so no ``if ... is None`` fallback code is needed (unlike the
    ``acs_form_diff``/``days_since_diff``/``roster_decay_diff`` steps
    immediately above, which wrap M16/M17 estimators that do return
    ``None``). (The two M38.5 features pruned by M38.7 —
    ``close_map_freq_diff`` and ``defense_side_win_rate_diff`` — were
    removed from this vector entirely.)

    Args:
        team1_id: The queried team1's stable id ("A").
        team2_id: The queried team2's stable id ("B").
        map_name: The map to predict for (normalized inside each feature
            estimator, so case/whitespace never break a match).
        date: The as-of cutoff; rows dated ``>=`` this are excluded
            (strict ``<``).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        player_map_stats_df: The materialised ``player_map_stats`` table
            (needed by the M16/M17 features and the M38.4 first-blood
            feature; required because the fixed model interface does not
            pass it — see this module's docstring and the consuming
            models' :func:`models.ordinal_logit.make_model_fn` /
            :func:`models.multinomial_logit.make_model_fn`).
        region_offset_prior_sd: The Gaussian prior SD in Elo points for
            the M47.1b region offset added into ``elo_differential``
            (keyword-only; default
            :data:`features.elo.REGION_OFFSET_PRIOR_SD`). ``0.0``
            disables the adjustment; a single-region table takes the
            fast path and leaves the Elo column untouched.
        initial_ratings: Optional mapping from feature key to a
            cold-start starting Elo (M55c2, keyword-only; default
            ``None``). Validated with
            ``features.elo._validate_initial_ratings`` and passed to
            ``features.elo.elo_differential``. ``None`` or empty is
            bit-identical to today and leaves the memo cache key
            unchanged; a non-empty mapping appends a sorted key/value
            tuple to the cache key. Mapping keys that never appear in
            the tables are inert. Must be empty/absent when
            ``region_offset_prior_sd`` is non-zero.
        map_scope_policy: Optional
            :class:`features.map_win_rate.MapScopePolicy` (M45,
            keyword-only; default ``None``). When ``None`` the
            historical unscoped path runs unchanged. When set, the
            unscoped vector is computed through the same cached
            ``"map"`` call (sharing the live cache entry) and element
            0 is replaced with the scoped estimator's
            ``team_map_win_rate_scoped(a).mean -
            team_map_win_rate_scoped(b).mean`` difference, memoised
            under the ``"map_scope"`` namespace. Columns 1-12 are
            unaffected by the policy.
        cold_impute_policy: Optional
            :class:`features.cold_impute.ColdImputePolicy` (task 160,
            keyword-only; default
            :data:`features.cold_impute.LIVE_POLICY`, bound at
            definition time). When not ``None`` and ``initial_ratings``
            is non-empty, the six strength features of
            :data:`features.cold_impute.COLD_IMPUTE_FEATURES` are
            shifted by ``slope * delta`` (task 160 candidate C1)
            *last*, after the cached base vector and the optional
            map-scope substitution, so element 0 keeps the shift too.
            The cold flag of each side is its
            ``days_since_last_match(...) is None`` condition; the
            delta is memoised under the ``"cold"`` cache namespace.
            ``None`` or an empty ``initial_ratings`` mapping leaves
            behaviour byte-identical to today.

    Returns:
        A 13-vector numpy array of ``float`` in :data:`FEATURE_NAMES`
        order: ``map_win_rate_diff, elo_differential, ot_rate_diff,
        map_round_margin_variance, acs_form_diff, rating_form_diff,
        h2h_win_rate_centered, event_stage, days_since_diff,
        roster_decay_diff, attack_side_win_rate_diff,
        signed_margin_diff, first_blood_diff``. With a
        ``map_scope_policy`` element 0 is the scoped difference; with a
        ``cold_impute_policy`` and non-empty priors the six imputed
        columns carry the cold-side shift.

    Raises:
        ValueError: If a feature's as-of history contains a null/tied
            score or a null/unparseable date, if ``k``/window/threshold
            hyperparameters are invalid, if the match row for
            ``(team1_id, team2_id, date)`` is not unique (see
            :func:`_match_id_for`), if a ``player_map_stats`` team name
            matches neither side of its match, if the two side names
            of a match collide, or if ``region_offset_prior_sd`` or a
            region-offset fit is invalid (all propagated from the
            individual feature modules); or if a non-empty
            ``initial_ratings`` mapping is combined with a non-zero
            ``region_offset_prior_sd``; or if ``map_scope_policy`` is
            neither ``None`` nor a
            :class:`features.map_win_rate.MapScopePolicy`.
        TypeError: If ``initial_ratings`` is not a mapping or has a
            non-string key (propagated from
            ``features.elo._validate_initial_ratings``).
        KeyError: If any table lacks a required column (propagated from
            the individual feature modules / :func:`_match_id_for`).
        TypeError: If the query date is list-like (propagated from
            ``utils.asof`` via the feature modules); or if
            ``cold_impute_policy`` is neither ``None`` nor a
            :class:`features.cold_impute.ColdImputePolicy` (propagated
            from ``features.cold_impute.validate_policy``).
        ConfigError: If ``map_name`` or an as-of map's ``map_name`` is
            not a string (propagated from
            :func:`utils.config.normalize_map_name` via the feature
            modules), or if a scoped query or its as-of map history
            has a date outside every configured era (propagated from
            :func:`utils.config.Config.era_as_of` via
            :func:`features.map_win_rate.team_map_win_rate_scoped`).
    """
    policy = map_win_rate._validate_map_scope_policy(map_scope_policy)
    impute_policy = cold_impute.validate_policy(cold_impute_policy)
    overrides = elo._validate_initial_ratings(initial_ratings)
    if overrides and region_offset_prior_sd != 0.0:
        raise ValueError(
            "initial_ratings requires region_offset_prior_sd == 0 "
            f"(got {region_offset_prior_sd!r})"
        )
    scalar_key: tuple = (
        team1_id, team2_id, map_name, date, region_offset_prior_sd,
    )
    ratings_key = _initial_ratings_cache_key(overrides)
    if ratings_key is not None:
        scalar_key = scalar_key + (ratings_key,)
    if policy is None:
        vector = cached_feature_vector(
            "map",
            scalar_key,
            (matches_df, maps_df, player_map_stats_df),
            lambda: _compute_feature_vector(
                team1_id,
                team2_id,
                map_name,
                date,
                matches_df,
                maps_df,
                player_map_stats_df,
                region_offset_prior_sd=region_offset_prior_sd,
                initial_ratings=overrides or None,
            ),
        )
    else:
        vector = cached_feature_vector(
            "map",
            scalar_key,
            (matches_df, maps_df, player_map_stats_df),
            lambda: _compute_feature_vector(
                team1_id,
                team2_id,
                map_name,
                date,
                matches_df,
                maps_df,
                player_map_stats_df,
                region_offset_prior_sd=region_offset_prior_sd,
                initial_ratings=overrides or None,
            ),
        )
        scope_key: tuple = (
            team1_id,
            team2_id,
            map_name,
            date,
            policy.scope,
            policy.discount,
        )
        scoped = cached_feature_vector(
            "map_scope",
            scope_key,
            (matches_df, maps_df),
            lambda: np.asarray(
                [
                    map_win_rate.team_map_win_rate_scoped(
                        team1_id,
                        map_name,
                        date,
                        matches_df,
                        maps_df,
                        map_win_rate.DEFAULT_K,
                        policy,
                        cfg=None,
                    ).mean
                    - map_win_rate.team_map_win_rate_scoped(
                        team2_id,
                        map_name,
                        date,
                        matches_df,
                        maps_df,
                        map_win_rate.DEFAULT_K,
                        policy,
                        cfg=None,
                    ).mean
                ],
                dtype=float,
            ),
        )
        result = vector.copy()
        result[0] = scoped[0]
        vector = result
    if impute_policy is not None and overrides:
        delta = _cold_impute_delta(
            team1_id,
            team2_id,
            date,
            matches_df,
            overrides,
            ratings_key,
        )
        vector = cold_impute.apply_to_vector(
            vector, FEATURE_NAMES, delta, impute_policy
        )
    return vector


def _churn_regression_for(
    policy: roster_churn.ChurnEloPolicy,
    matches_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
) -> elo.ChurnRegression:
    """Build the Elo churn-regression object for one policy.

    Args:
        policy: The validated :class:`features.roster_churn.
            ChurnEloPolicy`.
        matches_df: The materialised ``matches`` table.
        player_map_stats_df: The materialised ``player_map_stats``
            table.

    Returns:
        An :class:`features.elo.ChurnRegression` carrying ``rho`` and
        the season-opener churn events for the policy's overrides.

    Raises:
        KeyError: If a table lacks a required column (propagated from
            ``season_opener_churn_events``).
        ValueError: If a completed match has a null season, a date is
            unparseable, or the overrides are malformed (propagated
            from ``season_opener_churn_events``).
    """
    return elo.ChurnRegression(
        policy.rho,
        roster_churn.season_opener_churn_events(
            matches_df,
            player_map_stats_df,
            policy.roster_overrides,
        ),
    )


def build_feature_matrix(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    *,
    region_offset_prior_sd: float = elo.REGION_OFFSET_PRIOR_SD,
    initial_ratings: Mapping[str, float] | None = None,
    season_policy: elo.SeasonPolicy | None = None,
    map_scope_policy: map_win_rate.MapScopePolicy | None = None,
    roster_churn_policy: roster_churn.RosterChurnPolicy | None = None,
    churn_elo_policy: roster_churn.ChurnEloPolicy | None = None,
    player_continuity_policy: (
        player_form.PlayerContinuityPolicy | None
    ) = None,
    cold_impute_policy: cold_impute.ColdImputePolicy | None = (
        cold_impute.LIVE_POLICY
    ),
) -> np.ndarray:
    """Build the 13-feature design matrix for a whole row table at once.

    The batched sibling of :func:`build_feature_vector` (task 052): it
    computes the identical 13 features, in the identical
    :data:`FEATURE_NAMES` order, for *every* row of ``rows_df`` in one
    call, by delegating each column to the corresponding feature
    module's batched entry point (which builds its full-history ledger
    once and resolves all rows against it, instead of re-filtering and
    re-folding per row). Each batched entry point reproduces its
    single-row estimator's arithmetic bit-for-bit (same inputs, same
    operand order — proven by the per-feature synthetic parity tests
    and the real-v1 parity test in ``tests/test_build_feature_matrix.py``),
    so the returned matrix is element-for-element identical, per column,
    to looping :func:`build_feature_vector` over the same rows.

    **Required-columns contract.** ``rows_df`` must carry ``team1_id``,
    ``team2_id``, ``map_name``, ``date`` **and ``match_id``** — the
    ``match_id`` column is what lets the event-stage feature resolve
    each row's stage without a ``(team1_id, team2_id, date)``
    re-resolution (the three training-data assemblers' row tables, via
    ``evaluation.harness.build_held_out_maps``, all carry it). The three
    materialised tables must carry the full column sets the 13 feature
    modules read (matches: ids, names, date/status/event_name; maps:
    scores, ``winner``, ``map_name``, ``map_index`` and the eight
    round-detail columns; player_map_stats: the roster/stat/first-blood
    columns).

    **Missing-value fallback policy (restated from this module's
    docstring — applied in the same places, never altered).** Each
    batched column entry point applies its single-row estimator's
    per-side fallback exactly as :func:`build_feature_vector` applies
    it: ``acs_form_diff``/``rating_form_diff`` are ``0.0`` when either
    side's form mean is ``None``; ``days_since_diff`` is ``0.0`` when
    either side has no prior match, else each side's gap is capped at
    30 days before subtracting; ``roster_decay_diff`` treats a side
    with no declared roster change as ``1.0``. The one fallback applied
    here (mirroring ``build_feature_vector``'s step 4) is
    ``map_round_margin_variance``'s ``NaN`` (``n <= 1`` prior maps on
    that map) -> ``0.0`` conversion, done vectorized with a boolean
    mask. The three M38 features (``attack_side_win_rate_diff``,
    ``signed_margin_diff``, ``first_blood_diff``) need no fallback:
    their estimators degrade to numeric priors at zero history. No
    standardization happens here — the returned matrix holds raw
    feature values; standardization is :func:`fit_standardizer` /
    :func:`apply_standardizer`'s job (training-side only).

    Args:
        rows_df: The row table (one row per held-out map), with
            ``team1_id``, ``team2_id``, ``map_name``, ``date`` and
            ``match_id`` columns. Row order is preserved in the output.
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        player_map_stats_df: The materialised ``player_map_stats``
            table.
        region_offset_prior_sd: The Gaussian prior SD in Elo points for
            the M47.1b region offset added into ``elo_differential``
            (keyword-only; default
            :data:`features.elo.REGION_OFFSET_PRIOR_SD`). ``0.0``
            disables the adjustment; a single-region table takes the
            fast path and leaves the Elo column untouched.
        initial_ratings: Optional mapping from feature key to a
            cold-start starting Elo (M55c1, keyword-only; default
            ``None``). Threaded to ``elo.batched_elo_differential``
            (per-team starting rating and unseen-side default).
            ``None`` or empty is bit-identical to the default path.
            Must be combined with ``region_offset_prior_sd == 0.0``.
        season_policy: Optional :class:`features.elo.SeasonPolicy`
            (M43.5c, keyword-only; default ``None``). Threaded to
            ``elo.batched_elo_differential`` only; ``None`` runs the
            unmodified path and the identity policy is bit-identical
            to it. Must be combined with
            ``region_offset_prior_sd == 0.0``.
        map_scope_policy: Optional
            :class:`features.map_win_rate.MapScopePolicy` (M43.5b,
            keyword-only; default ``None``). Threaded to
            ``features.map_win_rate.batched_scoped_map_win_rate_diff``
            only when non-``None``; ``None`` runs the unmodified
            ``batched_map_win_rate_diff`` path and the identity policy
            (discount 1.0) is bit-identical to it. Independent of
            ``region_offset_prior_sd`` (no restriction).
        roster_churn_policy: Optional
            :class:`features.roster_churn.RosterChurnPolicy` (M46a,
            keyword-only; default ``None``). When given, replaces
            column 9 (``roster_decay_diff``) with
            ``features.roster_churn.batched_offseason_churn_diff``;
            ``None`` runs the existing ``batched_roster_decay_diff``
            call unchanged. Independent of ``region_offset_prior_sd``.
        churn_elo_policy: Optional
            :class:`features.roster_churn.ChurnEloPolicy` (M46b,
            keyword-only; default ``None``). When given, column 1 uses
            the churn-regressed Elo replay; ``None`` runs the unmodified
            path. Mutually exclusive with ``season_policy`` and
            requires ``region_offset_prior_sd == 0.0``.
        player_continuity_policy: Optional
            :class:`features.player_form.PlayerContinuityPolicy`
            (M46.5, keyword-only; default ``None``). When given,
            columns 4 and 5 (``acs_form_diff`` /
            ``rating_form_diff``) are replaced in place by
            ``features.player_form.batched_player_continuity_form_diff``;
            ``None`` runs the existing ``batched_form_diff`` call
            unchanged. Independent of every other policy.
        cold_impute_policy: Optional
            :class:`features.cold_impute.ColdImputePolicy` (task 160,
            keyword-only; default
            :data:`features.cold_impute.LIVE_POLICY`, bound at
            definition time). When not ``None`` and ``initial_ratings``
            is non-empty this is applied *last*: the per-side cold
            flags come from
            ``features.h2h_context.batched_prior_match_flags``, the
            offsets from ``features.cold_impute.side_offsets``, and
            ``features.cold_impute.apply_to_matrix`` adds
            ``slope * (off_a - off_b)`` to the six
            :data:`features.cold_impute.COLD_IMPUTE_FEATURES` columns
            of every row with a non-zero delta. ``None`` or an empty
            ``initial_ratings`` mapping leaves behaviour
            byte-identical to today.

    Returns:
        An ``(n, 13)`` numpy array of ``float`` in
        :data:`FEATURE_NAMES` order, one row per ``rows_df`` row.

    Raises:
        KeyError: If ``rows_df`` lacks a required column, or any table
            lacks a column a feature module needs (propagated from the
            feature modules / ``utils.asof``).
        ValueError: If a feature computation fails (null/tied scores,
            invalid hyperparameters, a missing or ambiguous match row,
            round-detail validation, roster/name or first-blood
            conservation violations, unparseable dates, or an invalid
            region-offset prior SD / fit — all propagated from the
            individual feature modules, which validate the whole league
            once up front on the batched path); if a non-empty
            ``initial_ratings`` mapping is combined with a non-zero
            ``region_offset_prior_sd``; if a non-``None``
            ``season_policy`` is combined with a non-zero
            ``region_offset_prior_sd`` or is not a
            :class:`features.elo.SeasonPolicy`; if
            ``map_scope_policy`` is neither ``None`` nor a
            :class:`features.map_win_rate.MapScopePolicy`; or if
            ``roster_churn_policy`` is neither ``None`` nor a
            :class:`features.roster_churn.RosterChurnPolicy`; or if
            ``player_continuity_policy`` is neither ``None`` nor a
            :class:`features.player_form.PlayerContinuityPolicy`.
        ValueError: If ``churn_elo_policy`` is invalid, combined with
            ``season_policy``, or combined with a non-zero
            ``region_offset_prior_sd``.
        TypeError: If ``initial_ratings`` is not a mapping or has a
            non-string key (propagated from
            ``features.elo._validate_initial_ratings``); or if
            ``cold_impute_policy`` is neither ``None`` nor a
            :class:`features.cold_impute.ColdImputePolicy` (propagated
            from ``features.cold_impute.validate_policy``).
        ConfigError: If a map name is not a string or an event/query
            date has no configured era (propagated from
            :func:`utils.config.normalize_map_name` via the feature
            modules).
    """
    required = (
        asof.TEAM1_ID_COL,
        asof.TEAM2_ID_COL,
        "map_name",
        asof.DATE_COL,
        asof.MATCH_ID_COL,
    )
    asof.require_columns(rows_df, required, "rows_df")
    overrides = elo._validate_initial_ratings(initial_ratings)
    policy = elo._validate_season_policy(season_policy)
    map_scope = map_win_rate._validate_map_scope_policy(
        map_scope_policy
    )
    churn_policy = roster_churn._validate_roster_churn_policy(
        roster_churn_policy
    )
    churn_elo = roster_churn._validate_churn_elo_policy(
        churn_elo_policy
    )
    continuity_policy = (
        player_form._validate_player_continuity_policy(
            player_continuity_policy
        )
    )
    impute_policy = cold_impute.validate_policy(cold_impute_policy)
    if policy is not None and churn_elo is not None:
        raise ValueError(
            "season_policy and churn_elo_policy cannot be combined"
        )
    if churn_elo is not None and region_offset_prior_sd != 0.0:
        raise ValueError(
            "churn_elo_policy requires region_offset_prior_sd == 0 "
            f"(got {region_offset_prior_sd!r})"
        )
    if overrides and region_offset_prior_sd != 0.0:
        raise ValueError(
            "initial_ratings requires region_offset_prior_sd == 0 "
            f"(got {region_offset_prior_sd!r})"
        )
    if policy is not None and region_offset_prior_sd != 0.0:
        raise ValueError(
            "season_policy requires region_offset_prior_sd == 0 "
            f"(got {region_offset_prior_sd!r})"
        )

    # 1. map_win_rate_diff — shrunk per-map win rate, A minus B.
    if map_scope is None:
        map_win_rate_diff = map_win_rate.batched_map_win_rate_diff(
            rows_df, matches_df, maps_df, k=map_win_rate.DEFAULT_K
        )
    else:
        map_win_rate_diff = (
            map_win_rate.batched_scoped_map_win_rate_diff(
                rows_df,
                matches_df,
                maps_df,
                map_scope,
                k=map_win_rate.DEFAULT_K,
            )
        )
    # 2. elo_differential — signed A-minus-B from one shared league
    #    replay (the ledger path replays once for the whole table).
    #    M47.1b adds the as-of region offset into the existing Elo
    #    column (0.0 on the v1 single-region fast path).
    elo_kwargs: dict[str, object] = {}
    if policy is not None:
        elo_kwargs["season_policy"] = policy
    if churn_elo is not None:
        elo_kwargs["churn_regression"] = _churn_regression_for(
            churn_elo, matches_df, player_map_stats_df
        )
    elo_diff = elo.batched_elo_differential(
        rows_df,
        matches_df,
        maps_df,
        k=elo.DEFAULT_K,
        initial_rating=elo.INITIAL_RATING,
        initial_ratings=overrides or None,
        **elo_kwargs,
    )
    region_adj = elo.batched_region_offset_adjustment(
        rows_df,
        matches_df,
        maps_df,
        k=elo.DEFAULT_K,
        initial_rating=elo.INITIAL_RATING,
        prior_sd=region_offset_prior_sd,
    )
    elo_diff = np.where(
        region_adj != 0.0, elo_diff + region_adj, elo_diff
    )
    # 3. ot_rate_diff — heavily-shrunk team OT rate, A minus B.
    ot_rate_diff = closeness.batched_ot_rate_diff(
        rows_df, matches_df, maps_df, k=closeness.DEFAULT_OT_K
    )
    # 4. map_round_margin_variance — match-level (not a team diff);
    #    NaN (n <= 1) replaced with 0.0 per the documented fallback.
    raw_margin_var = closeness.batched_map_round_margin_variance(
        rows_df, matches_df, maps_df
    )
    map_round_margin_variance = np.where(
        np.isnan(raw_margin_var), 0.0, raw_margin_var
    )
    # 5/6. acs_form_diff / rating_form_diff — recency-weighted form,
    #    A minus B, with the either-side-None -> 0.0 fallback applied
    #    inside batched_form_diff.
    acs_form_diff, rating_form_diff = player_form.batched_form_diff(
        rows_df,
        matches_df,
        maps_df,
        player_map_stats_df,
        n=player_form.DEFAULT_FORM_WINDOW,
        decay_rate=player_form.DEFAULT_DECAY_RATE,
    )
    if continuity_policy is not None:
        acs_form_diff, rating_form_diff = (
            player_form.batched_player_continuity_form_diff(
                rows_df,
                matches_df,
                maps_df,
                player_map_stats_df,
                continuity_policy,
            )
        )
    # 7. h2h_win_rate_centered — shrunk H2H mean minus the 0.5 prior.
    h2h_win_rate_centered = h2h_context.batched_h2h_win_rate_centered(
        rows_df, matches_df, maps_df, k=h2h_context.DEFAULT_H2H_K
    )
    # 8. event_stage — the match's own stage, resolved by match_id.
    event_stage = h2h_context.batched_event_stage(rows_df, matches_df)
    # 9. days_since_diff — rest gap, A minus B, neutral (0.0) when
    #     either side has no prior match, each side capped at 30 days.
    days_since_diff = h2h_context.batched_days_since_diff(
        rows_df, matches_df
    )
    # 10. roster_decay_diff — post-change decay multiplier, A minus B,
    #     None -> 1.0 per side.
    roster_decay_diff = h2h_context.batched_roster_decay_diff(
        rows_df,
        matches_df,
        maps_df,
        player_map_stats_df,
        jaccard_threshold=h2h_context.DEFAULT_JACCARD_THRESHOLD,
        half_life_days=h2h_context.DEFAULT_HALF_LIFE_DAYS,
    )
    if churn_policy is not None:
        roster_decay_diff = (
            roster_churn.batched_offseason_churn_diff(
                rows_df,
                matches_df,
                player_map_stats_df,
                churn_policy,
            )
        )
    # 11. attack_side_win_rate_diff — two-level shrunk per-map attack
    #     phase rate (M38.2), A minus B, CV-chosen outer k.
    attack_side_win_rate_diff = side_win_rate.batched_attack_side_win_rate_diff(
        rows_df,
        matches_df,
        maps_df,
        k=side_win_rate.BEST_K_ATTACK,
        prior_k=side_win_rate.DEFAULT_PRIOR_K,
    )
    # 12. signed_margin_diff — two-level shrunk mean signed margin
    #     (M38.3), A minus B, fixed outer k.
    signed_margin_diff = signed_margin.batched_signed_margin_diff(
        rows_df,
        matches_df,
        maps_df,
        k=signed_margin.DEFAULT_MAP_K,
        overall_k=signed_margin.DEFAULT_OVERALL_K,
    )
    # 13. first_blood_diff — two-level shrunk first-blood rate (M38.4),
    #     A minus B, CV-chosen outer k.
    first_blood_diff = first_blood.batched_first_blood_diff(
        rows_df,
        matches_df,
        maps_df,
        player_map_stats_df,
        k=first_blood.BEST_K,
        overall_k=first_blood.DEFAULT_OVERALL_K,
    )

    matrix = np.column_stack(
        [
            map_win_rate_diff,
            elo_diff,
            ot_rate_diff,
            map_round_margin_variance,
            acs_form_diff,
            rating_form_diff,
            h2h_win_rate_centered,
            event_stage,
            days_since_diff,
            roster_decay_diff,
            attack_side_win_rate_diff,
            signed_margin_diff,
            first_blood_diff,
        ]
    ).astype(dtype=float, copy=False)
    if impute_policy is not None and overrides:
        has_a, has_b = h2h_context.batched_prior_match_flags(
            rows_df, matches_df
        )
        off_a = cold_impute.side_offsets(
            rows_df[asof.TEAM1_ID_COL].tolist(), has_a, overrides
        )
        off_b = cold_impute.side_offsets(
            rows_df[asof.TEAM2_ID_COL].tolist(), has_b, overrides
        )
        matrix = cold_impute.apply_to_matrix(
            matrix, FEATURE_NAMES, off_a - off_b, impute_policy
        )
    return matrix


REGION_STRENGTH_FEATURE = "region_strength_diff"
CROSS_ELO_FEATURE = "cross_elo_differential"


@dataclass(frozen=True)
class RegionFeatureSpec:
    """Specification of one extended region-strength feature set.

    Args:
        fold_prior_sd: The region-offset prior SD passed as
            ``region_offset_prior_sd`` into the base
            :func:`build_feature_matrix` (the folded-in Elo column).
        tau_all: The hierarchical all-time prior SD in Elo points.
        tau_season: The hierarchical region-season prior SD in Elo
            points.
        include_cross_elo: Whether to append the
            ``cross_elo_differential`` column.

    Attributes:
        fold_prior_sd: The base Elo region-offset prior SD.
        tau_all: The all-time prior SD.
        tau_season: The season prior SD.
        include_cross_elo: Whether the cross-Elo column is included.

    Returns:
        Nothing (a frozen dataclass instance constructed by callers).

    Raises:
        Nothing (a frozen dataclass with no validation).
    """

    fold_prior_sd: float
    tau_all: float
    tau_season: float
    include_cross_elo: bool = False


M48_FEATURE_SPECS: dict[str, RegionFeatureSpec] = {
    "m48_sep": RegionFeatureSpec(0.0, 40.0, 30.0),
    "m48_both": RegionFeatureSpec(50.0, 40.0, 30.0),
    "m48_sep_wide": RegionFeatureSpec(0.0, 160.0, 120.0),
    "m48_sep_x": RegionFeatureSpec(0.0, 40.0, 30.0, True),
}


def region_feature_names(
    spec: RegionFeatureSpec,
) -> tuple[str, ...]:
    """Return the ordered feature names for one extended spec.

    Args:
        spec: The :class:`RegionFeatureSpec` to name.

    Returns:
        :data:`FEATURE_NAMES` plus ``region_strength_diff``, and
        ``cross_elo_differential`` when ``spec.include_cross_elo`` is
        true.

    Raises:
        Nothing.
    """
    names = FEATURE_NAMES + (REGION_STRENGTH_FEATURE,)
    if spec.include_cross_elo:
        names = names + (CROSS_ELO_FEATURE,)
    return names


def build_region_feature_matrix(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    spec: RegionFeatureSpec,
    *,
    initial_ratings: Mapping[str, float] | None = None,
    season_policy: elo.SeasonPolicy | None = None,
    map_scope_policy: map_win_rate.MapScopePolicy | None = None,
    roster_churn_policy: roster_churn.RosterChurnPolicy | None = None,
    churn_elo_policy: roster_churn.ChurnEloPolicy | None = None,
    player_continuity_policy: (
        player_form.PlayerContinuityPolicy | None
    ) = None,
    cold_impute_policy: cold_impute.ColdImputePolicy | None = (
        cold_impute.LIVE_POLICY
    ),
) -> np.ndarray:
    """Build an extended region-strength design matrix for a row table.

    Calls the default :func:`build_feature_matrix` with
    ``region_offset_prior_sd=spec.fold_prior_sd``, computes the
    hierarchical region-strength difference with
    ``features.elo.batched_region_strength_diff``, and optionally adds
    ``cross_elo_differential`` (the base ``elo_differential`` column
    masked to cross-region pairs, else ``0.0``). Column order follows
    :func:`region_feature_names`.

    Args:
        rows_df: The row table (one row per held-out map).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        player_map_stats_df: The materialised ``player_map_stats``
            table.
        spec: The :class:`RegionFeatureSpec` to build.
        initial_ratings: Optional mapping from feature key to a
            cold-start starting Elo (M55c1, keyword-only; default
            ``None``). Passed to :func:`build_feature_matrix` and
            ``features.elo.batched_region_strength_diff``; ``None`` or
            empty is bit-identical to the default path. Requires
            ``spec.fold_prior_sd == 0.0`` when non-empty.
        season_policy: Optional :class:`features.elo.SeasonPolicy`
            (M43.5c, keyword-only; default ``None``). Passed to
            :func:`build_feature_matrix` and
            ``features.elo.batched_region_strength_diff`` so the Elo
            and region-strength columns share the same policy. ``None``
            runs the unmodified path and the identity policy is
            bit-identical to it. Requires ``spec.fold_prior_sd == 0.0``
            when non-``None``.
        map_scope_policy: Optional
            :class:`features.map_win_rate.MapScopePolicy` (M43.5b,
            keyword-only; default ``None``). Forwarded to
            :func:`build_feature_matrix` only when not ``None`` (the
            kwarg-free ``None`` path); ``None`` leaves behaviour and
            output byte-identical.
        roster_churn_policy: Optional
            :class:`features.roster_churn.RosterChurnPolicy` (M46a,
            keyword-only; default ``None``). Forwarded to
            :func:`build_feature_matrix` only when not ``None``;
            ``None`` leaves behaviour and output byte-identical.
        churn_elo_policy: Optional
            :class:`features.roster_churn.ChurnEloPolicy` (M46b,
            keyword-only; default ``None``). Forwarded to
            :func:`build_feature_matrix` and the region-strength
            differential only when not ``None``; ``None`` leaves
            behaviour and output byte-identical. Mutually exclusive
            with ``season_policy`` and requires
            ``spec.fold_prior_sd == 0.0``.
        player_continuity_policy: Optional
            :class:`features.player_form.PlayerContinuityPolicy`
            (M46.5, keyword-only; default ``None``). Forwarded to
            :func:`build_feature_matrix` only when not ``None``;
            ``None`` leaves behaviour and output byte-identical.
        cold_impute_policy: Optional
            :class:`features.cold_impute.ColdImputePolicy` (task 160,
            keyword-only; default
            :data:`features.cold_impute.LIVE_POLICY`, bound at
            definition time). Validated here and forwarded explicitly
            to :func:`build_feature_matrix` (always, so the default is
            resolved once); ``region_strength_diff`` is not touched.

    Returns:
        An ``(n, p)`` float numpy array with ``p`` equal to
        ``len(region_feature_names(spec))``.

    Raises:
        KeyError: If a table lacks a required column (propagated from
            :func:`build_feature_matrix` /
            ``features.elo.batched_region_strength_diff``).
        ValueError: If any feature computation fails (null/tied
            scores, invalid hyperparameters, an invalid prior SD/fit,
            an unparseable date — all propagated); if a non-empty
            ``initial_ratings`` mapping is combined with a non-zero
            ``spec.fold_prior_sd``; if a non-``None``
            ``season_policy`` is combined with a non-zero
            ``spec.fold_prior_sd`` or is invalid; if
            ``map_scope_policy`` is neither ``None`` nor a
            :class:`features.map_win_rate.MapScopePolicy`; if
            ``roster_churn_policy`` is neither ``None`` nor a
            :class:`features.roster_churn.RosterChurnPolicy`; or if
            ``player_continuity_policy`` is neither ``None`` nor a
            :class:`features.player_form.PlayerContinuityPolicy`.
        ValueError: If ``churn_elo_policy`` is invalid, combined with
            ``season_policy``, or combined with a non-zero
            ``spec.fold_prior_sd``.
        TypeError: If ``initial_ratings`` is not a mapping or has a
            non-string key (propagated from
            ``features.elo._validate_initial_ratings``); or if
            ``cold_impute_policy`` is neither ``None`` nor a
            :class:`features.cold_impute.ColdImputePolicy` (propagated
            from ``features.cold_impute.validate_policy``).
        ConfigError: If a map name is not a string or an event/query
            date has no configured era (propagated from
            :func:`build_feature_matrix`).
    """
    elo._validate_initial_ratings(initial_ratings)
    policy = elo._validate_season_policy(season_policy)
    map_scope = map_win_rate._validate_map_scope_policy(
        map_scope_policy
    )
    churn_policy = roster_churn._validate_roster_churn_policy(
        roster_churn_policy
    )
    churn_elo = roster_churn._validate_churn_elo_policy(
        churn_elo_policy
    )
    continuity_policy = (
        player_form._validate_player_continuity_policy(
            player_continuity_policy
        )
    )
    impute_policy = cold_impute.validate_policy(cold_impute_policy)
    if policy is not None and churn_elo is not None:
        raise ValueError(
            "season_policy and churn_elo_policy cannot be combined"
        )
    if churn_elo is not None and spec.fold_prior_sd != 0.0:
        raise ValueError(
            "churn_elo_policy requires region_offset_prior_sd == 0 "
            f"(got {spec.fold_prior_sd!r})"
        )
    if policy is not None and spec.fold_prior_sd != 0.0:
        raise ValueError(
            "season_policy requires region_offset_prior_sd == 0 "
            f"(got {spec.fold_prior_sd!r})"
        )
    policy_kwargs: dict[str, object] = {}
    if policy is not None:
        policy_kwargs["season_policy"] = policy
    scope_kwargs: dict[str, object] = {}
    if map_scope is not None:
        scope_kwargs["map_scope_policy"] = map_scope
    churn_kwargs: dict[str, object] = {}
    if churn_policy is not None:
        churn_kwargs["roster_churn_policy"] = churn_policy
    churn_elo_kwargs: dict[str, object] = {}
    churn_region_kwargs: dict[str, object] = {}
    if churn_elo is not None:
        churn_elo_kwargs["churn_elo_policy"] = churn_elo
        churn_region_kwargs["churn_regression"] = (
            _churn_regression_for(
                churn_elo, matches_df, player_map_stats_df
            )
        )
    continuity_kwargs: dict[str, object] = {}
    if continuity_policy is not None:
        continuity_kwargs["player_continuity_policy"] = (
            continuity_policy
        )
    base = build_feature_matrix(
        rows_df,
        matches_df,
        maps_df,
        player_map_stats_df,
        region_offset_prior_sd=spec.fold_prior_sd,
        initial_ratings=initial_ratings,
        **policy_kwargs,
        **scope_kwargs,
        **churn_kwargs,
        **churn_elo_kwargs,
        **continuity_kwargs,
        cold_impute_policy=impute_policy,
    )
    region_diff = elo.batched_region_strength_diff(
        rows_df,
        matches_df,
        maps_df,
        tau_all=spec.tau_all,
        tau_season=spec.tau_season,
        initial_ratings=initial_ratings,
        **policy_kwargs,
        **churn_region_kwargs,
    )
    columns = [base, region_diff]
    if spec.include_cross_elo:
        cross_mask = elo.cross_region_pair_mask(rows_df, matches_df)
        cross_elo = np.where(cross_mask, base[:, 1], 0.0)
        columns.append(cross_elo)
    return np.column_stack(columns).astype(float)


def region_spec_from_dict(d: dict) -> RegionFeatureSpec:
    """Rebuild a :class:`RegionFeatureSpec` from a stored dict.

    The serving path (P35b) rebuilds the spec from the artifact's own
    ``region_spec`` so an artifact keeps serving as it was trained even
    if the current preset table changes later. Validation: the four
    keys ``fold_prior_sd``, ``tau_all``, ``tau_season`` and
    ``include_cross_elo`` must all be present (a missing key raises
    ``KeyError``); each of the three floats must be finite and
    non-negative, and ``include_cross_elo`` must be a real ``bool``
    (not an int/string) — anything else raises ``ValueError``.

    Args:
        d: The stored mapping with keys ``fold_prior_sd``, ``tau_all``,
            ``tau_season`` and ``include_cross_elo``.

    Returns:
        A :class:`RegionFeatureSpec` carrying the validated values.

    Raises:
        KeyError: If any of the four required keys is missing.
        ValueError: If a float is a boolean, non-numeric, non-finite or
            negative, or if ``include_cross_elo`` is not a ``bool``.
    """
    raw_fold = d["fold_prior_sd"]
    raw_all = d["tau_all"]
    raw_season = d["tau_season"]
    include_cross = d["include_cross_elo"]
    vals = []
    for name, value in (
        ("fold_prior_sd", raw_fold),
        ("tau_all", raw_all),
        ("tau_season", raw_season),
    ):
        if isinstance(value, bool):
            raise ValueError(  # noqa: TRY004 — D2: ValueError contract
                f"{name} must be a non-negative finite float, got "
                f"{value!r}"
            )
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} must be a non-negative finite float, got "
                f"{value!r}"
            ) from exc
        if not math.isfinite(parsed) or parsed < 0.0:
            raise ValueError(
                f"{name} must be a non-negative finite float, got "
                f"{value!r}"
            )
        vals.append(parsed)
    if not isinstance(include_cross, bool):
        raise ValueError(  # noqa: TRY004 — D2: ValueError contract
            "include_cross_elo must be a bool, got "
            f"{include_cross!r}"
        )
    return RegionFeatureSpec(
        fold_prior_sd=vals[0],
        tau_all=vals[1],
        tau_season=vals[2],
        include_cross_elo=include_cross,
    )


def build_region_feature_vector(
    team1_id: str,
    team2_id: str,
    map_name: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    spec: RegionFeatureSpec,
    *,
    initial_ratings: Mapping[str, float] | None = None,
    map_scope_policy: map_win_rate.MapScopePolicy | None = None,
    cold_impute_policy: cold_impute.ColdImputePolicy | None = (
        cold_impute.LIVE_POLICY
    ),
) -> np.ndarray:
    """Build one extended region-strength feature vector for one map.

    The single-row serving sibling of
    :func:`build_region_feature_matrix`: it returns the same columns in
    the same :func:`region_feature_names` order for one map. Steps:

    1. The 13 base values come from :func:`build_feature_vector` with
       ``region_offset_prior_sd=spec.fold_prior_sd`` (memoised under
       the ``"map"`` namespace with the prior SD in its cache key).
    2. ``region_strength_diff`` is
       ``features.elo.batched_region_strength_diff`` over a one-row
       frame ``(team1_id, team2_id, date)`` with
       ``tau_all=spec.tau_all`` / ``tau_season=spec.tau_season``,
       memoised under the ``"region"`` namespace keyed by
       ``(team1_id, team2_id, date, tau_all, tau_season)`` so different
       maps of the same pair/date share one computation inside a
       :func:`feature_vector_cache_scope`.
    3. When ``spec.include_cross_elo`` is true, the row's base
       ``elo_differential`` (``base[1]``) is appended when
       ``features.elo.cross_region_pair_mask`` says the pair is
       cross-region, else ``0.0``.

    Args:
        team1_id: The queried team1's stable id ("A").
        team2_id: The queried team2's stable id ("B").
        map_name: The map to predict for.
        date: The as-of cutoff (strict ``<``).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        player_map_stats_df: The materialised ``player_map_stats``
            table.
        spec: The :class:`RegionFeatureSpec` to build.
        initial_ratings: Optional mapping from feature key to a
            cold-start starting Elo (M55c2, keyword-only; default
            ``None``). Validated once here and passed to both
            :func:`build_feature_vector` and the one-row
            ``features.elo.batched_region_strength_diff``. ``None`` or
            empty is bit-identical to today and leaves both memo cache
            keys unchanged; a non-empty mapping appends a sorted
            key/value tuple to them. Mapping keys that never appear in
            the tables are inert. Must be empty/absent when
            ``spec.fold_prior_sd`` is non-zero.
        map_scope_policy: Optional
            :class:`features.map_win_rate.MapScopePolicy` (M45,
            keyword-only; default ``None``). Forwarded to
            :func:`build_feature_vector` (which replaces element 0
            with the scoped difference) only when set; ``None`` runs
            the unmodified path and leaves output byte-identical.
        cold_impute_policy: Optional
            :class:`features.cold_impute.ColdImputePolicy` (task 160,
            keyword-only; default
            :data:`features.cold_impute.LIVE_POLICY`, bound at
            definition time). Validated here and forwarded explicitly
            to :func:`build_feature_vector` (always, so the default is
            resolved once); ``region_strength_diff`` is not touched and
            the imputation is applied last inside
            :func:`build_feature_vector`, so element 0 keeps the
            shift under a map-scope policy too.

    Returns:
        A float numpy array of length
        ``len(region_feature_names(spec))``: the 13 base features, then
        ``region_strength_diff``, then (only when
        ``spec.include_cross_elo``) ``cross_elo_differential``. With a
        ``map_scope_policy`` element 0 is the scoped difference.

    Raises:
        ValueError: If a base feature fails (see
            :func:`build_feature_vector`), if the region-strength fit or
            a tau is invalid (propagated from
            ``features.elo.batched_region_strength_diff``), if a
            non-empty ``initial_ratings`` mapping is combined with a
            non-zero ``spec.fold_prior_sd``, if ``map_scope_policy`` is
            neither ``None`` nor a
            :class:`features.map_win_rate.MapScopePolicy`, or if the
            assembled length disagrees with
            :func:`region_feature_names`.
        KeyError: If any table lacks a required column (propagated from
            :func:`build_feature_vector`,
            ``features.elo.batched_region_strength_diff`` or
            ``features.elo.cross_region_pair_mask``).
        TypeError: If the query date is list-like (propagated from
            ``utils.asof``), or if ``initial_ratings`` is not a mapping
            or has a non-string key (propagated from
            ``features.elo._validate_initial_ratings``); or if
            ``cold_impute_policy`` is neither ``None`` nor a
            :class:`features.cold_impute.ColdImputePolicy` (propagated
            from ``features.cold_impute.validate_policy``).
        ConfigError: If ``map_name`` is not a string (propagated from
            ``utils.config.normalize_map_name`` via the feature
            modules), or if a scoped query or its as-of map history
            has a date outside every configured era (propagated from
            :func:`utils.config.Config.era_as_of` via
            :func:`build_feature_vector`).
    """
    policy = map_win_rate._validate_map_scope_policy(map_scope_policy)
    overrides = elo._validate_initial_ratings(initial_ratings)
    impute_policy = cold_impute.validate_policy(cold_impute_policy)
    if overrides and spec.fold_prior_sd != 0.0:
        raise ValueError(
            "initial_ratings requires region_offset_prior_sd == 0 "
            f"(got {spec.fold_prior_sd!r})"
        )
    scope_kwargs: dict[str, object] = {}
    if policy is not None:
        scope_kwargs["map_scope_policy"] = policy
    if overrides:
        base = build_feature_vector(
            team1_id,
            team2_id,
            map_name,
            date,
            matches_df,
            maps_df,
            player_map_stats_df,
            region_offset_prior_sd=spec.fold_prior_sd,
            initial_ratings=overrides,
            **scope_kwargs,
            cold_impute_policy=impute_policy,
        )
    else:
        base = build_feature_vector(
            team1_id,
            team2_id,
            map_name,
            date,
            matches_df,
            maps_df,
            player_map_stats_df,
            region_offset_prior_sd=spec.fold_prior_sd,
            **scope_kwargs,
            cold_impute_policy=impute_policy,
        )
    one_row = pd.DataFrame(
        {
            asof.TEAM1_ID_COL: [team1_id],
            asof.TEAM2_ID_COL: [team2_id],
            asof.DATE_COL: [date],
        }
    )
    region_key: tuple = (
        team1_id,
        team2_id,
        date,
        float(spec.tau_all),
        float(spec.tau_season),
    )
    ratings_key = _initial_ratings_cache_key(overrides)
    if ratings_key is not None:
        region_key = region_key + (ratings_key,)
    if overrides:
        region = cached_feature_vector(
            "region",
            region_key,
            (matches_df, maps_df),
            lambda: elo.batched_region_strength_diff(
                one_row,
                matches_df,
                maps_df,
                tau_all=spec.tau_all,
                tau_season=spec.tau_season,
                initial_ratings=overrides,
            ),
        )
    else:
        region = cached_feature_vector(
            "region",
            region_key,
            (matches_df, maps_df),
            lambda: elo.batched_region_strength_diff(
                one_row,
                matches_df,
                maps_df,
                tau_all=spec.tau_all,
                tau_season=spec.tau_season,
            ),
        )
    parts = [base, np.asarray(region, dtype=float).ravel()]
    if spec.include_cross_elo:
        is_cross = bool(
            elo.cross_region_pair_mask(one_row, matches_df)[0]
        )
        parts.append(
            np.asarray(
                [base[1] if is_cross else 0.0], dtype=float
            )
        )
    vector = np.concatenate(parts).astype(float)
    expected = len(region_feature_names(spec))
    if vector.shape != (expected,):
        raise ValueError(
            f"assembled region feature vector has length "
            f"{vector.shape[0]}, expected {expected} for spec "
            f"{spec!r}"
        )
    return vector


@dataclass(frozen=True)
class OpponentAdjustedSpec:
    """Specification of one M48b opponent-adjusted feature set.

    Args:
        region: The base :class:`RegionFeatureSpec` whose columns (and
            taus) the adjusted matrix starts from.
        mode: ``"replace"`` to overwrite the raw map-win-rate and
            signed-margin columns in place, or ``"append"`` to keep the
            raw columns and append the residual columns at the end.
        include_resid_form: Whether to append the recent residual-form
            column at the very end.

    Attributes:
        region: The base region-feature spec.
        mode: ``"replace"`` or ``"append"``.
        include_resid_form: Whether the ``resid_form_diff`` column is
            included.

    Returns:
        Nothing (a frozen dataclass constructed by callers).

    Raises:
        Nothing (a frozen dataclass with no validation; mode is
        validated by :func:`opponent_adjusted_feature_names`).
    """

    region: RegionFeatureSpec
    mode: str
    include_resid_form: bool = False


M48B_FEATURE_SPECS: dict[str, OpponentAdjustedSpec] = {
    "m48b_resid": OpponentAdjustedSpec(
        M48_FEATURE_SPECS["m48_sep_wide"], "replace"
    ),
    "m48b_resid_form": OpponentAdjustedSpec(
        M48_FEATURE_SPECS["m48_sep_wide"], "replace", True
    ),
    "m48b_resid_both": OpponentAdjustedSpec(
        M48_FEATURE_SPECS["m48_sep_wide"], "append"
    ),
}


def _validate_mode(mode: str) -> str:
    """Validate an M48b composition mode and return it.

    Args:
        mode: The proposed mode; must be ``"replace"`` or ``"append"``.

    Returns:
        ``mode`` unchanged when valid.

    Raises:
        ValueError: If ``mode`` is neither ``"replace"`` nor
            ``"append"``.
    """
    if mode not in ("replace", "append"):
        raise ValueError(
            f"mode must be 'replace' or 'append', got {mode!r}"
        )
    return mode


def opponent_adjusted_feature_names(
    spec: OpponentAdjustedSpec,
) -> tuple[str, ...]:
    """Return the ordered feature names for one M48b spec.

    Starts from :func:`region_feature_names` of ``spec.region``. In
    ``"replace"`` mode the raw ``map_win_rate_diff`` and
    ``signed_margin_diff`` positions (indices in
    :data:`FEATURE_NAMES`) are replaced in place by
    ``map_win_rate_resid_diff`` and ``signed_margin_resid_diff``; in
    ``"append"`` mode those two residual names are appended after the
    base columns. When ``spec.include_resid_form`` is true,
    ``resid_form_diff`` is appended at the very end.

    Args:
        spec: The :class:`OpponentAdjustedSpec` to name.

    Returns:
        The ordered tuple of feature names.

    Raises:
        ValueError: If ``spec.mode`` is not ``"replace"`` or
            ``"append"``.
    """
    mode = _validate_mode(spec.mode)
    names = list(region_feature_names(spec.region))
    if mode == "replace":
        mwr_index = FEATURE_NAMES.index("map_win_rate_diff")
        smr_index = FEATURE_NAMES.index("signed_margin_diff")
        names[mwr_index] = opponent_adjusted.MAP_WIN_RATE_RESID
        names[smr_index] = opponent_adjusted.SIGNED_MARGIN_RESID
    else:
        names.extend(
            (
                opponent_adjusted.MAP_WIN_RATE_RESID,
                opponent_adjusted.SIGNED_MARGIN_RESID,
            )
        )
    if spec.include_resid_form:
        names.append(opponent_adjusted.RESID_FORM)
    return tuple(names)


def opponent_adjusted_columns(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    *,
    tau_all: float,
    tau_season: float,
) -> dict[str, np.ndarray]:
    """Compute the three M48b residual columns for every query row.

    Builds the chronological finished-map table with
    :func:`features.opponent_adjusted.past_map_table`, scores each past
    map with the as-of Elo + region-strength expectation
    :func:`features.elo.batched_expected_win_probability` (taus passed
    through from the caller's adopted spec), and aggregates the
    expectation residuals per row with
    :func:`features.opponent_adjusted.batched_residual_features`. An
    empty past table short-circuits to zero columns.

    Args:
        rows_df: The query row table (one row per held-out map).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        tau_all: All-time region prior SD used for the expectation.
        tau_season: Region-season deviation prior SD used for the
            expectation.

    Returns:
        A dict mapping ``map_win_rate_resid_diff``,
        ``signed_margin_resid_diff`` and ``resid_form_diff`` to
        ``(len(rows_df),)`` float numpy arrays.

    Raises:
        KeyError: If a table lacks a required column (propagated).
        ValueError: If a date is unparseable, a map score is null/tied,
            or a tau/parameter is invalid (propagated).
        ConfigError: If a map name is not a string (propagated).
    """
    past = opponent_adjusted.past_map_table(matches_df, maps_df)
    if len(past) == 0:
        zeros = np.zeros(len(rows_df), dtype=float)
        return {
            opponent_adjusted.MAP_WIN_RATE_RESID: zeros.copy(),
            opponent_adjusted.SIGNED_MARGIN_RESID: zeros.copy(),
            opponent_adjusted.RESID_FORM: zeros.copy(),
        }
    expected = elo.batched_expected_win_probability(
        past,
        matches_df,
        maps_df,
        tau_all=tau_all,
        tau_season=tau_season,
    )
    return opponent_adjusted.batched_residual_features(
        rows_df, past, expected
    )


def build_opponent_adjusted_matrix(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    spec: OpponentAdjustedSpec,
) -> np.ndarray:
    """Build an M48b opponent-adjusted design matrix for a row table.

    Calls :func:`build_region_feature_matrix` for the base columns and
    :func:`opponent_adjusted_columns` for the three residual columns
    (with the taus taken from ``spec.region``). In ``"replace"`` mode
    the raw ``map_win_rate_diff`` and ``signed_margin_diff`` columns
    (located via :data:`FEATURE_NAMES` indices) are overwritten in
    place; in ``"append"`` mode the two residual columns are appended
    after the base matrix. ``resid_form_diff`` is appended last when
    ``spec.include_resid_form`` is true.

    Args:
        rows_df: The row table (one row per held-out map).
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        player_map_stats_df: The materialised ``player_map_stats``
            table.
        spec: The :class:`OpponentAdjustedSpec` to build.

    Returns:
        An ``(n, p)`` float numpy array whose width equals
        ``len(opponent_adjusted_feature_names(spec))``.

    Raises:
        ValueError: If ``spec.mode`` is invalid, the assembled width
            disagrees with the feature-name tuple, or a feature/Tau
            computation fails (propagated).
        KeyError: If a table lacks a required column (propagated).
        ConfigError: If a map name is not a string (propagated).
    """
    mode = _validate_mode(spec.mode)
    names = opponent_adjusted_feature_names(spec)
    base = build_region_feature_matrix(
        rows_df,
        matches_df,
        maps_df,
        player_map_stats_df,
        spec.region,
    )
    columns = opponent_adjusted_columns(
        rows_df,
        matches_df,
        maps_df,
        tau_all=spec.region.tau_all,
        tau_season=spec.region.tau_season,
    )
    mwr_index = FEATURE_NAMES.index("map_win_rate_diff")
    smr_index = FEATURE_NAMES.index("signed_margin_diff")
    if mode == "replace":
        out = base.copy()
        out[:, mwr_index] = columns[
            opponent_adjusted.MAP_WIN_RATE_RESID
        ]
        out[:, smr_index] = columns[
            opponent_adjusted.SIGNED_MARGIN_RESID
        ]
    else:
        out = np.column_stack(
            [
                base,
                columns[opponent_adjusted.MAP_WIN_RATE_RESID],
                columns[opponent_adjusted.SIGNED_MARGIN_RESID],
            ]
        )
    if spec.include_resid_form:
        out = np.column_stack(
            [out, columns[opponent_adjusted.RESID_FORM]]
        )
    out = out.astype(float)
    if out.shape[1] != len(names):
        raise ValueError(
            f"assembled matrix width {out.shape[1]} does not match "
            f"{len(names)} feature names for mode {mode!r}"
        )
    return out


@dataclass(frozen=True)
class ModelFormSpec:
    """Specification of one named model form (M48c).

    Bundles the four knobs the M50b / P35b model form decision fixes:
    which M48 feature set to build, the global L2 strength, optional
    feature-specific L2 penalty weights, and whether a shrunk
    cross-region temperature is fitted.

    Args:
        feature_set: Key of :data:`M48_FEATURE_SPECS`.
        l2_lambda: Global L2 strength passed to
            ``models.ordinal_logit.fit``.
        penalty_weights: Tuple of ``(feature_name, weight)`` pairs
            multiplying the L2 term featurewise; empty for the uniform
            penalty.
        cross_temperature_prior_sd: Prior SD of the cross log-offset
            ``delta`` (``fit_cross_temperature``), or ``None`` for no
            cross temperature.

    Attributes:
        feature_set: Key of :data:`M48_FEATURE_SPECS`.
        l2_lambda: Global L2 strength.
        penalty_weights: Per-feature L2 weight pairs.
        cross_temperature_prior_sd: Cross-temperature prior SD or
            ``None``.

    Returns:
        Nothing (a frozen dataclass constructed by callers).

    Raises:
        Nothing (a frozen dataclass with no validation; the helpers
        validate names and weights).
    """

    feature_set: str
    l2_lambda: float = 1.0
    penalty_weights: tuple[tuple[str, float], ...] = ()
    cross_temperature_prior_sd: float | None = None


MODEL_FORM_SPECS: dict[str, ModelFormSpec] = {
    "m48_sep_wide": ModelFormSpec("m48_sep_wide"),
    "m48c_xtemp": ModelFormSpec(
        "m48_sep_wide", cross_temperature_prior_sd=0.5
    ),
    "m48c_rsw": ModelFormSpec(
        "m48_sep_wide",
        penalty_weights=((REGION_STRENGTH_FEATURE, 0.1),),
    ),
    "m48c_rsw_xtemp": ModelFormSpec(
        "m48_sep_wide",
        penalty_weights=((REGION_STRENGTH_FEATURE, 0.1),),
        cross_temperature_prior_sd=0.5,
    ),
    "m48c_lam03": ModelFormSpec("m48_sep_wide", l2_lambda=0.3),
    # Task 162 (M56) research-only L2 presets for the model-scale study
    # and the prospective Kickoff 2027 lambda table; not adopted.
    "m56_l2_0p03": ModelFormSpec("m48_sep_wide", l2_lambda=0.03),
    "m56_l2_0p1": ModelFormSpec("m48_sep_wide", l2_lambda=0.1),
    "m56_l2_3": ModelFormSpec("m48_sep_wide", l2_lambda=3.0),
    "m56_l2_10": ModelFormSpec("m48_sep_wide", l2_lambda=10.0),
}

# The adopted model form. task 115 decision: no_candidate_passed (all
# four M48c arms failed the pre-registered rule, so the baseline stays;
# see tasks/115-cross-region-scale-correction/report.md).
ADOPTED_MODEL_FORM = "m48_sep_wide"


def model_form_penalty_vector(
    spec: ModelFormSpec,
    feature_names: tuple[str, ...],
) -> np.ndarray | None:
    """Build the per-feature L2 penalty vector for one model form.

    Returns ``None`` when ``spec.penalty_weights`` is empty (the exact
    historical uniform L2 path). Otherwise starts from an all-ones
    vector of length ``len(feature_names)`` and sets each named
    feature's weight.

    Args:
        spec: The :class:`ModelFormSpec` to expand.
        feature_names: The ordered feature names of the design matrix
            (e.g. from :func:`region_feature_names`).

    Returns:
        Either ``None`` (uniform penalty) or a float ``ndarray`` of
        shape ``(len(feature_names),)``. Returns a new array every
        call.

    Raises:
        ValueError: If a named feature is not in ``feature_names``, if
            a name appears more than once in ``spec.penalty_weights``,
            or if a weight is not a finite non-negative real number
            (booleans included).
    """
    if len(spec.penalty_weights) == 0:
        return None
    seen: set[str] = set()
    vector = np.ones(len(feature_names), dtype=float)
    for pair in spec.penalty_weights:
        name, weight = pair
        if name in seen:
            raise ValueError(
                f"duplicate penalty weight for feature {name!r}"
            )
        seen.add(name)
        if name not in feature_names:
            raise ValueError(
                f"unknown feature {name!r} in penalty_weights; known "
                f"features are {tuple(feature_names)}"
            )
        if isinstance(weight, bool):
            raise ValueError(  # noqa: TRY004 — D2: ValueError contract
                f"penalty weight for {name!r} must be a finite "
                f"non-negative float, got {weight!r}"
            )
        try:
            w = float(weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"penalty weight for {name!r} must be a finite "
                f"non-negative float, got {weight!r}"
            ) from exc
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(
                f"penalty weight for {name!r} must be a finite "
                f"non-negative float, got {weight!r}"
            )
        vector[feature_names.index(name)] = w
    return vector


def model_form_to_dict(name: str) -> dict:
    """Return a JSON-serializable description of one model form.

    Used in the M48c report meta and in P35b's ``model_version`` notes
    so each artifact records the exact form it was trained with.

    Args:
        name: Key of :data:`MODEL_FORM_SPECS`.

    Returns:
        A plain dict with keys ``name``, ``feature_set``, ``l2_lambda``,
        ``penalty_weights`` (a ``{feature: weight}`` dict) and
        ``cross_temperature_prior_sd`` (float or ``None``).

    Raises:
        KeyError: If ``name`` is not a key of :data:`MODEL_FORM_SPECS`.
    """
    spec = MODEL_FORM_SPECS[name]
    return {
        "name": name,
        "feature_set": spec.feature_set,
        "l2_lambda": float(spec.l2_lambda),
        "penalty_weights": {
            feature: float(weight)
            for feature, weight in spec.penalty_weights
        },
        "cross_temperature_prior_sd": (
            None
            if spec.cross_temperature_prior_sd is None
            else float(spec.cross_temperature_prior_sd)
        ),
    }
