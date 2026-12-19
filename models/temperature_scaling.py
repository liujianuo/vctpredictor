"""One-parameter temperature scaling of the M20 ordinal latent score (roadmap M24).

A single fitted scalar ``T > 0`` that rescales the M20 ordinal logit's
latent score ``eta = x . beta`` *before* the three thresholds are
applied, fit on the leakage-safe walk-forward out-of-fold calibration
set (M10's :func:`utils.splits.assemble_out_of_fold_predictions`
assembly, driven from :func:`drivers.training_data.assemble_out_of_fold_eta_rows`).
This is the M24 implementation of the roadmap's "One-parameter
Platt-style rescaling of the ordinal latent score before applying
thresholds" — no resampling, no class reweighting anywhere (the
roadmap's explicit prohibition: "those improve accuracy while
destroying the base rate").

This module is deliberately pure math (like its sibling
``models.ordinal_logit``): it operates on already-computed ``eta`` /
``thresholds`` / ``y`` arrays, never on raw feature vectors or a fitted
``OrdinalLogitModel``. All file I/O, table joining, and the
per-fold refit-and-collect loop live in the drivers. The design
decisions below are recorded verbatim from the M24 plan so later
milestones do not re-derive them.

**Decision A — Rescaling form (recorded verbatim, do not re-derive).**
``eta' = eta / T`` with ``T > 0``; the three thresholds are *not*
rescaled — the literal reading of "rescale the latent score ... before
applying thresholds" (thresholds are applied to the already-rescaled
score, unchanged themselves). So ``C_j = sigmoid(theta_j + eta / T)``,
``P0 = C1``, ``P1 = C2 - C1``, ``P2 = C3 - C2``, ``P3 = 1 - C3``, each
clipped into ``[eps, 1-eps]`` via :data:`models._shared._PROB_CLIP_EPS`
— the exact formula in ``models/ordinal_logit.py``'s
``_category_probabilities`` with ``eta`` replaced by ``eta / T``. At
``T = 1`` this recovers the M20 model exactly (locked in by a test).
This is a **second, independent implementation** of that formula (not an
import of ``ordinal_logit._category_probabilities``, which is private
and which module-boundary rules forbid reaching into anyway) — matching
the established repo convention of independent reimplementation over
sibling-model reuse (``multinomial_logit``, ``binary_logit``,
``proportional_odds``'s cutpoint fits are all independent for the same
reason).

**Decision D — Module placement (module-boundary standard).** This
module is added to ``MODELS_MODULES`` in
``tests/test_module_boundaries.py``. It must **not** import
``models.ordinal_logit`` (only ``models._shared`` is an allowed lateral
import per the existing boundary test) — it operates generically on
already-computed ``eta`` / ``thresholds`` / ``y`` arrays, never on raw
feature vectors or a fitted ``OrdinalLogitModel``. The walk-forward
refit-and-collect loop (decision C of the M24 plan) lives in
``drivers/training_data.py``; the two driver scripts and the
``evaluation/temperature_calibration.py`` comparison module complete
the DAG:
``utils/splits, models/_shared -> models/temperature_scaling.py``;
``evaluation/harness, models/ordinal_logit, models/_shared, utils/splits
-> drivers/training_data.py``; drivers import freely.

**Decision F — Grid-search fit (no scipy in this repo; recorded
verbatim).** Reparameterize on a log scale to keep ``T > 0`` by
construction. Coarse grid: ``T_coarse =
concatenate(geomspace(0.05, 20.0, 97), [1.0])`` — ``1.0`` is included
explicitly so the fitted ``T*``'s OOF NLL is *guaranteed* ``<=`` the
uncalibrated (``T=1``) OOF NLL, a checkable invariant. Objective:
``NLL(T) = sum_i -log(clip(P_{y_i}(eta_i, thresholds_i, T)))`` over the
OOF rows. Take ``T0 = argmin`` over the coarse grid, then refine over a
fine grid ``geomspace(T0/1.5, T0*1.5, 61)`` clipped to ``[0.05, 20.0]``,
and return the overall argmin across both grids as ``T*``. Record
``t_grid_min=0.05``, ``t_grid_max=20.0``,
``calibration_nll_at_t1`` (the coarse grid's ``T=1.0`` evaluation) and
``calibration_nll_at_t_star`` in the artifact.

**Invariance is measured, not assumed (decision B of the M24 plan).**
The task text suggests temperature scaling is monotone so
accuracy/RPS-argmax are invariant; that is **not generally true for
this model** and must not be asserted as fact: ``eta / T`` is monotone
in ``eta`` for fixed ``T > 0``, but the marginal A/B decision boundary
is ``theta_2 + eta/T > 0``, i.e. ``eta > -theta_2 * T`` — a boundary
that itself *moves* with ``T`` (unless ``theta_2 == 0``, which it is
not: the M20 artifact's ``thresholds[1]`` is ``-0.0671``). Whether the
binary side call / 4-way argmax happen to stay fixed on the actual v1
test split is an empirical question that
:func:`evaluation.temperature_calibration.build_calibration_comparison_report`
measures and reports; this module only fits ``T`` against NLL and makes
no claim about accuracy/RPS invariance.

**Decision G: cross-region temperature (M48c).** Cross-region predictions
are compressed toward 50% (calibration slope ~3.2), and within-region
predictions are overconfident in the opposite direction, so a single
temperature cannot fix both. The within temperature ``T_w`` stays the
existing :func:`fit_temperature` over *all* OOF rows (so same-region
predictions are unchanged). A separate cross temperature is parametrised
as ``T_c = T_w * exp(delta)`` and fit by MAP over the OOF *cross* rows
only: ``J(delta) = sum_{i in C} -log P_{y_i}(eta_i, theta_i,
T_w * exp(delta)) + delta^2 / (2 * sigma^2)``, where the NLL is a *sum*
over rows (not a mean, so the data outweigh the prior as ``|C|`` grows)
and ``sigma`` is a pre-registered prior SD on ``delta`` (M48c uses
``sigma = 0.5``; ``sigma = inf`` is MLE, allowed for reported
sensitivity only). The grid is ``np.arange(-600, 601) * 0.005``
restricted to temperatures inside ``[t_min, t_max]`` (it contains 0.0
exactly, so ``delta* = 0`` is always reachable); ties go to the first
index. With no cross rows ``delta* = 0`` and ``T_c`` is *exactly*
``T_w``. At prediction time :func:`select_temperature` picks ``T_c`` for
cross rows and ``T_w`` otherwise; the harness applies it now and P35b
will apply the same helper on the serving path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from models._shared import _PROB_CLIP_EPS, _sigmoid

# The four outcome categories in ordinal order, mirroring
# ``models._shared.OUTCOME_LABELS`` (kept in sync, deliberately not
# imported as a name from a sibling models/ module beyond _shared).
_N_CATEGORIES = 4

# Decision G (M48c): the log-offset grid for the cross-region
# temperature, ``np.arange(-HALF, HALF + 1) * STEP`` (contains 0.0
# exactly), and the prior SDs reported in the sensitivity table.
CROSS_LOG_OFFSET_STEP = 0.005
CROSS_LOG_OFFSET_HALF_STEPS = 600
CROSS_SENSITIVITY_PRIOR_SDS = (0.25, 0.5, 1.0, math.inf)

# Decision F's documented grid defaults, recorded verbatim (do not
# re-derive): the coarse grid spans geomspace(0.05, 20.0, 97) plus an
# explicit 1.0; the fine grid is 61 points over [T0/1.5, T0*1.5]
# clipped into [t_min, t_max].
_DEFAULT_T_MIN = 0.05
_DEFAULT_T_MAX = 20.0
_DEFAULT_N_COARSE = 97
_DEFAULT_N_FINE = 61


@dataclass(frozen=True)
class TemperatureScaledModel:
    """A fitted one-parameter temperature-scaled ordinal model.

    Holds the fitted scalar ``temperature`` plus the metadata needed to
    (a) apply the scaling at prediction time via
    :func:`predict_proba_with_temperature`, and (b) serialize/
    deserialize via :func:`to_dict` / :func:`from_dict`.
    ``thresholds`` is a **provenance copy** (decision E of the M24
    plan): the base M20 model's thresholds at calibration-fit time,
    used only as a staleness guard — any consumer must ``np.allclose``-
    check the loaded base model's thresholds against this stored copy
    and raise ``ValueError`` on mismatch rather than silently applying a
    stale ``T`` (that check lives in the consumer,
    :func:`drivers.evaluate._ordinal_logit_temperature_factory`, not
    here). ``oof_coverage`` is the coverage dict from
    :func:`utils.splits.assemble_out_of_fold_predictions` (plain
    int/list fields so it round-trips through JSON). The two NLL fields
    record decision F's checkable invariant
    ``calibration_nll_at_t_star <= calibration_nll_at_t1``.

    Attributes:
        temperature: The fitted scalar ``T > 0`` (the only free
            parameter).
        thresholds: The 3-vector of the base M20 model's thresholds at
            calibration-fit time (provenance copy, strictly increasing
            for the base model; used for the staleness guard).
        n_calibration: Number of OOF calibration rows ``T`` was fit on.
        oof_coverage: The coverage dict from
            :func:`utils.splits.assemble_out_of_fold_predictions`
            (``train_matches``/``covered_matches``/``warmup_excluded_ids``/
            ``warmup_excluded_count``), stored as plain int/list fields.
        t_grid_min: The lower grid bound (``0.05``).
        t_grid_max: The upper grid bound (``20.0``).
        calibration_nll_at_t1: The OOF NLL at ``T = 1`` (the
            uncalibrated baseline, from the coarse grid's explicit
            ``1.0`` point).
        calibration_nll_at_t_star: The OOF NLL at the fitted ``T*``
            (always ``<= calibration_nll_at_t1`` by construction).
        cross_temperature: The optional fitted cross-region temperature
            ``T_c`` (M48c / P35b), or ``None`` when no cross temperature
            is in use (the adopted ``m48_sep_wide`` form). When set, the
            serving path routes cross-region rows to it via
            :func:`select_temperature`.
    """

    temperature: float
    thresholds: np.ndarray
    n_calibration: int
    oof_coverage: dict
    t_grid_min: float
    t_grid_max: float
    calibration_nll_at_t1: float
    calibration_nll_at_t_star: float
    cross_temperature: float | None = None


def predict_proba_with_temperature(
    eta: float,
    thresholds: np.ndarray,
    temperature: float,
) -> tuple[float, float, float, float]:
    """Return the four category probabilities under temperature scaling.

    Implements decision A of the module docstring exactly: with
    ``scaled_eta = eta / T``, ``C_j = sigmoid(theta_j + scaled_eta)``,
    ``P0 = C1``, ``P1 = C2 - C1``, ``P2 = C3 - C2``, ``P3 = 1 - C3``.
    Each probability is clipped into ``[eps, 1 - eps]`` (see
    :data:`models._shared._PROB_CLIP_EPS`) before being returned, so
    the caller can take a log without hitting ``-inf``. At ``T = 1``
    this reproduces ``models.ordinal_logit._category_probabilities``
    exactly (same sigmoid calls, same clip) — locked in by a test.

    Args:
        eta: The scalar linear predictor ``x . beta`` of the base M20
            model (standardized feature vector dotted with the base
            model's coefficients).
        thresholds: The 3-vector of strictly increasing thresholds
            ``(theta_1, theta_2, theta_3)`` — the base M20 model's
            thresholds (decision E: never a fold model's thresholds at
            application time).
        temperature: The positive scalar ``T`` dividing ``eta`` before
            the thresholds are applied.

    Returns:
        A 4-tuple of ``float`` probabilities in
        :data:`models._shared.OUTCOME_LABELS` order, each in
        ``[eps, 1 - eps]``, summing to approximately 1.

    Raises:
        ValueError: If ``temperature <= 0`` (the scaled latent score
            would be undefined/order-inverted for a non-positive
            temperature), or if ``thresholds`` does not have exactly 3
            elements (a wrong threshold count would silently misalign
            the category boundaries).
    """
    if temperature <= 0.0:
        raise ValueError(
            f"temperature must be strictly positive, got {temperature!r}"
        )
    if len(thresholds) != 3:
        raise ValueError(
            f"expected 3 thresholds, got {len(thresholds)}"
        )
    scaled_eta = eta / temperature
    c1 = _sigmoid(float(thresholds[0]) + scaled_eta)
    c2 = _sigmoid(float(thresholds[1]) + scaled_eta)
    c3 = _sigmoid(float(thresholds[2]) + scaled_eta)
    probs = np.clip(
        np.asarray([c1, c2 - c1, c3 - c2, 1.0 - c3], dtype=float),
        _PROB_CLIP_EPS,
        1.0 - _PROB_CLIP_EPS,
    )
    return (
        float(probs[0]),
        float(probs[1]),
        float(probs[2]),
        float(probs[3]),
    )


def _nll_at_temperature(
    etas: np.ndarray,
    thresholds_per_row: np.ndarray,
    y: np.ndarray,
    temperature: float,
) -> float:
    """Return the total OOF negative log-likelihood at one temperature.

    Computes ``NLL(T) = sum_i -log(clip(P_{y_i}(eta_i, thresholds_i,
    T)))`` (decision F's objective) by calling
    :func:`predict_proba_with_temperature` once per row — deliberately
    through the public prediction path so there is exactly one place
    that turns ``(eta, thresholds, T)`` into probabilities, exactly as
    :func:`models.ordinal_logit.total_log_likelihood` does for its own
    model. The caller has already validated the input shapes.

    Args:
        etas: The OOF linear predictors, ``(n,)`` floats.
        thresholds_per_row: The per-row thresholds, ``(n, 3)`` floats
            (each row's own fold model's thresholds during fitting —
            decision C of the M24 plan).
        y: The true outcome ordinals, ``(n,)`` ints in ``{0, 1, 2, 3}``.
        temperature: The candidate ``T > 0``.

    Returns:
        The total NLL as a non-negative ``float``.

    Raises:
        ValueError: If ``temperature <= 0`` or a row's thresholds are
            not length 3 (propagated from
            :func:`predict_proba_with_temperature`); the clip keeps
            every log finite, so no other error is possible.
    """
    total = 0.0
    for i in range(etas.shape[0]):
        probs = predict_proba_with_temperature(
            etas[i], thresholds_per_row[i], temperature
        )
        total += -math.log(probs[y[i]])
    return total


def fit_temperature(
    etas: np.ndarray,
    thresholds_per_row: np.ndarray,
    y: np.ndarray,
    t_min: float = _DEFAULT_T_MIN,
    t_max: float = _DEFAULT_T_MAX,
    n_coarse: int = _DEFAULT_N_COARSE,
    n_fine: int = _DEFAULT_N_FINE,
) -> dict:
    """Fit the one-parameter temperature by two-stage log-scale grid search.

    Implements decision F of the module docstring: builds the coarse
    grid ``concatenate(geomspace(t_min, t_max, n_coarse), [1.0])`` (the
    explicit ``1.0`` guarantees the uncalibrated ``T = 1`` point is
    always evaluated — so the returned ``calibration_nll_at_t_star`` is
    *guaranteed* ``<= calibration_nll_at_t1``, a checkable invariant),
    evaluates the OOF NLL (:func:`_nll_at_temperature`) at every coarse
    point, takes ``T0 = argmin``, refines over the fine grid
    ``clip(geomspace(T0 / 1.5, T0 * 1.5, n_fine), t_min, t_max)``, and
    returns the overall argmin across both grids as ``T*``. The
    returned dict is a plain JSON-serializable structure (no
    dataclass); the calling driver combines it with the base model's
    thresholds and the OOF coverage dict to build the full
    :class:`TemperatureScaledModel`.

    Args:
        etas: The OOF linear predictors, ``(n,)`` floats.
        thresholds_per_row: The per-row thresholds, ``(n, 3)`` floats
            (each row's own fold model's thresholds during fitting —
            decision C of the M24 plan: fold-specific thresholds while
            fitting ``T``, fixed final-model thresholds while applying
            it; this asymmetry is intentional and documented there).
        y: The true outcome ordinals, ``(n,)`` ints in ``{0, 1, 2, 3}``.
        t_min: The lower grid bound (default ``0.05``; strictly
            positive, since the grid is log-spaced).
        t_max: The upper grid bound (default ``20.0``; must exceed
            ``t_min``).
        n_coarse: The number of coarse grid points (default 97).
        n_fine: The number of fine grid points (default 61).

    Returns:
        A dict with keys ``temperature`` (the fitted ``T*``), 
        ``n_calibration`` (the OOF row count ``n``), ``t_grid_min``,
        ``t_grid_max``, ``calibration_nll_at_t1`` (the coarse grid's
        ``T = 1.0`` evaluation) and ``calibration_nll_at_t_star`` (the
        NLL at ``T*``; ``<= calibration_nll_at_t1`` by construction).
        Every value is a plain float/int, directly ``json.dumps``-
        serializable.

    Raises:
        ValueError: If ``etas``/``y`` are empty, if
            ``thresholds_per_row`` is not an ``(n, 3)`` array, if the
            three arrays have inconsistent row counts, if ``y`` contains
            a value outside ``{0, 1, 2, 3}``, if ``t_min``/``t_max``
            are not finite with ``0 < t_min < t_max``, or if either
            grid-point count is below 2 (a grid with fewer than two
            points cannot be searched). Also propagates
            :func:`predict_proba_with_temperature`'s ``ValueError`` for
            a non-positive candidate temperature (cannot occur: every
            candidate is positive by construction).
    """
    etas_arr = np.asarray(etas, dtype=float).ravel()
    thresh_arr = np.asarray(thresholds_per_row, dtype=float)
    y_arr = np.asarray(y, dtype=int).ravel()

    if etas_arr.size == 0:
        raise ValueError(
            "cannot fit a temperature on an empty eta vector"
        )
    if thresh_arr.ndim != 2 or thresh_arr.shape[1] != 3:
        raise ValueError(
            "thresholds_per_row must be an (n, 3) array of per-row "
            f"thresholds, got shape {thresh_arr.shape}"
        )
    if thresh_arr.shape[0] != etas_arr.shape[0] or y_arr.shape[0] != etas_arr.shape[0]:
        raise ValueError(
            f"etas ({etas_arr.shape[0]}), thresholds_per_row "
            f"({thresh_arr.shape[0]}) and y ({y_arr.shape[0]}) must all "
            "have the same row count"
        )
    if set(np.unique(y_arr).tolist()) - set(range(_N_CATEGORIES)):
        raise ValueError(
            f"y must contain only outcome ordinals 0..{_N_CATEGORIES - 1}, "
            f"got values {sorted(set(np.unique(y_arr).tolist()))}"
        )
    try:
        t_min_f = float(t_min)
        t_max_f = float(t_max)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"t_min/t_max must be real numbers, got t_min={t_min!r}, "
            f"t_max={t_max!r}"
        ) from exc
    if (
        not math.isfinite(t_min_f)
        or not math.isfinite(t_max_f)
        or not (0.0 < t_min_f < t_max_f)
    ):
        raise ValueError(
            f"t_min/t_max must be finite with 0 < t_min < t_max, got "
            f"t_min={t_min_f!r}, t_max={t_max_f!r}"
        )
    if int(n_coarse) < 2 or int(n_fine) < 2:
        raise ValueError(
            f"n_coarse ({n_coarse}) and n_fine ({n_fine}) must each be "
            "at least 2 grid points"
        )

    # Coarse grid: geomspace(t_min, t_max, n_coarse) plus the explicit
    # 1.0 appended at the end — the appended point guarantees the
    # uncalibrated NLL is always evaluated, making the returned
    # invariant (nll_at_t_star <= nll_at_t1) structural.
    coarse = np.concatenate(
        [np.geomspace(t_min_f, t_max_f, int(n_coarse)), np.asarray([1.0])]
    )
    coarse_nll = np.asarray(
        [
            _nll_at_temperature(etas_arr, thresh_arr, y_arr, t)
            for t in coarse
        ],
        dtype=float,
    )
    coarse_best_idx = int(np.argmin(coarse_nll))
    t0 = float(coarse[coarse_best_idx])
    # The coarse grid's T=1.0 evaluation: 1.0 was appended explicitly,
    # so this index is exact (a geomspace point that also equals 1.0
    # would only tie at the same value).
    t1_idx = int(np.argmin(np.abs(coarse - 1.0)))
    calibration_nll_at_t1 = float(coarse_nll[t1_idx])

    # Fine grid around T0, clipped back into [t_min, t_max].
    fine = np.clip(
        np.geomspace(t0 / 1.5, t0 * 1.5, int(n_fine)),
        t_min_f,
        t_max_f,
    )
    fine_nll = np.asarray(
        [
            _nll_at_temperature(etas_arr, thresh_arr, y_arr, t)
            for t in fine
        ],
        dtype=float,
    )
    fine_best_idx = int(np.argmin(fine_nll))

    # Overall argmin across both grids.
    if fine_nll[fine_best_idx] < coarse_nll[coarse_best_idx]:
        temperature = float(fine[fine_best_idx])
        calibration_nll_at_t_star = float(fine_nll[fine_best_idx])
    else:
        temperature = float(coarse[coarse_best_idx])
        calibration_nll_at_t_star = float(coarse_nll[coarse_best_idx])

    return {
        "temperature": temperature,
        "n_calibration": int(etas_arr.shape[0]),
        "t_grid_min": t_min_f,
        "t_grid_max": t_max_f,
        "calibration_nll_at_t1": calibration_nll_at_t1,
        "calibration_nll_at_t_star": calibration_nll_at_t_star,
    }


def _row_nll_matrix(
    etas: np.ndarray,
    thresholds_per_row: np.ndarray,
    y: np.ndarray,
    temperatures: np.ndarray,
) -> np.ndarray:
    """Return the per-row NLL of every candidate temperature.

    Vectorised form of :func:`_nll_at_temperature` over a grid of ``G``
    temperatures at once. For each temperature ``T`` it computes
    ``scaled = eta / T``, the three cumulative logits
    ``C_j = sigmoid(theta_j + scaled)`` (stable branch), turns them into
    the four clipped category probabilities ``[C1, C2 - C1, C3 - C2,
    1 - C3]`` and returns ``-log P_y`` per row, so a row's sum over the
    grid equals the scalar path.

    Args:
        etas: The OOF linear predictors, ``(n,)`` floats.
        thresholds_per_row: The per-row thresholds, ``(n, 3)`` floats
            (each row's own fold model's thresholds).
        y: The true outcome ordinals, ``(n,)`` ints in ``{0, 1, 2, 3}``.
        temperatures: The candidate temperatures, ``(G,)`` positive
            floats.

    Returns:
        An ``(G, n)`` float ``ndarray`` of per-row negative
        log-likelihoods (each entry finite because the probabilities
        are clipped into ``[_PROB_CLIP_EPS, 1 - _PROB_CLIP_EPS]``).

    Raises:
        ValueError: If ``y`` contains a value outside ``{0, 1, 2, 3}``,
            or if the input arrays have inconsistent shapes.
    """
    eta_arr = np.asarray(etas, dtype=float).ravel()
    thresh_arr = np.asarray(thresholds_per_row, dtype=float)
    y_arr = np.asarray(y, dtype=int).ravel()
    temps = np.asarray(temperatures, dtype=float).ravel()
    if y_arr.shape[0] != eta_arr.shape[0]:
        raise ValueError(
            f"y has {y_arr.shape[0]} entries but etas has "
            f"{eta_arr.shape[0]}; they must match"
        )
    if (
        thresh_arr.ndim != 2
        or thresh_arr.shape[1] != 3
        or thresh_arr.shape[0] != eta_arr.shape[0]
    ):
        raise ValueError(
            "thresholds_per_row must be an (n, 3) array matching etas, "
            f"got shape {thresh_arr.shape}"
        )
    if set(np.unique(y_arr).tolist()) - set(range(_N_CATEGORIES)):
        raise ValueError(
            f"y must contain only outcome ordinals 0..{_N_CATEGORIES - 1}"
        )
    scaled = eta_arr[None, :] / temps[:, None]
    with np.errstate(over="ignore"):
        cs = []
        for j in range(3):
            x = thresh_arr[None, :, j] + scaled
            cs.append(
                np.where(
                    x >= 0.0,
                    1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)),
                )
            )
    probs = np.stack(
        [cs[0], cs[1] - cs[0], cs[2] - cs[1], 1.0 - cs[2]], axis=-1
    )
    probs = np.clip(probs, _PROB_CLIP_EPS, 1.0 - _PROB_CLIP_EPS)
    n_temp = temps.shape[0]
    chosen = probs[
        np.arange(n_temp)[:, None],
        np.arange(eta_arr.shape[0])[None, :],
        y_arr[None, :],
    ]
    return -np.log(chosen)


def _validate_cross_inputs(
    etas: np.ndarray,
    thresholds_per_row: np.ndarray,
    y: np.ndarray,
    is_cross,
    base_temperature: float,
    t_min: float,
    t_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Validate the shared inputs of the cross-temperature helpers.

    Runs the same array/shape/value checks as :func:`fit_temperature`
    (except that an empty vector is allowed, so ``n = 0`` is valid — a
    corpus with no cross rows must still yield ``T_c = T_w``), plus
    checks that ``is_cross`` is a 1-D bool-coercible flag vector of
    length ``n`` and that ``base_temperature`` is finite and inside
    ``[t_min, t_max]``.

    Args:
        etas: The OOF linear predictors, ``(n,)`` floats.
        thresholds_per_row: The per-row thresholds, ``(n, 3)`` floats.
        y: The true outcome ordinals, ``(n,)`` ints in ``{0, 1, 2, 3}``.
        is_cross: Per-row cross-region flags, ``(n,)`` bool-coercible.
        base_temperature: The within-region temperature ``T_w`` that
            the cross temperature is anchored to.
        t_min: The lower temperature bound (strictly positive).
        t_max: The upper temperature bound (greater than ``t_min``).

    Returns:
        An ``(etas, thresholds, y, is_cross, base)`` tuple of validated
        arrays (etas/thresholds/y/is_cross as ``ndarray``, base as
        ``float``).

    Raises:
        ValueError: If any shape, value or range check fails: mismatched
            row counts, thresholds not ``(n, 3)``, ``y`` outside
            ``{0, 1, 2, 3}``, ``is_cross`` not a 1-D vector of length
            ``n``, ``t_min``/``t_max`` not finite with
            ``0 < t_min < t_max``, or ``base_temperature`` not finite or
            outside ``[t_min, t_max]``.
    """
    etas_arr = np.asarray(etas, dtype=float).ravel()
    thresh_arr = np.asarray(thresholds_per_row, dtype=float)
    y_arr = np.asarray(y, dtype=int).ravel()
    if thresh_arr.ndim != 2 or thresh_arr.shape[1] != 3:
        raise ValueError(
            "thresholds_per_row must be an (n, 3) array of per-row "
            f"thresholds, got shape {thresh_arr.shape}"
        )
    if (
        thresh_arr.shape[0] != etas_arr.shape[0]
        or y_arr.shape[0] != etas_arr.shape[0]
    ):
        raise ValueError(
            f"etas ({etas_arr.shape[0]}), thresholds_per_row "
            f"({thresh_arr.shape[0]}) and y ({y_arr.shape[0]}) must all "
            "have the same row count"
        )
    if set(np.unique(y_arr).tolist()) - set(range(_N_CATEGORIES)):
        raise ValueError(
            f"y must contain only outcome ordinals 0..{_N_CATEGORIES - 1}, "
            f"got values {sorted(set(np.unique(y_arr).tolist()))}"
        )
    cross_raw = np.asarray(is_cross)
    if cross_raw.ndim != 1:
        raise ValueError(
            "is_cross must be a 1-D flag vector, got "
            f"{cross_raw.ndim} dimension(s)"
        )
    if cross_raw.shape[0] != etas_arr.shape[0]:
        raise ValueError(
            f"is_cross has {cross_raw.shape[0]} entries but etas has "
            f"{etas_arr.shape[0]}; they must match"
        )
    is_cross_arr = cross_raw.astype(bool)
    try:
        t_min_f = float(t_min)
        t_max_f = float(t_max)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"t_min/t_max must be real numbers, got t_min={t_min!r}, "
            f"t_max={t_max!r}"
        ) from exc
    if (
        not math.isfinite(t_min_f)
        or not math.isfinite(t_max_f)
        or not (0.0 < t_min_f < t_max_f)
    ):
        raise ValueError(
            f"t_min/t_max must be finite with 0 < t_min < t_max, got "
            f"t_min={t_min_f!r}, t_max={t_max_f!r}"
        )
    if isinstance(base_temperature, bool):
        raise ValueError(  # noqa: TRY004 — D2: ValueError contract
            "base_temperature must be a positive float, got "
            f"{base_temperature!r}"
        )
    try:
        base = float(base_temperature)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "base_temperature must be a positive float, got "
            f"{base_temperature!r}"
        ) from exc
    if (
        not math.isfinite(base)
        or base < t_min_f
        or base > t_max_f
    ):
        raise ValueError(
            "base_temperature must be finite and inside "
            f"[{t_min_f}, {t_max_f}], got {base!r}"
        )
    return etas_arr, thresh_arr, y_arr, is_cross_arr, base


def _cross_offset_grid(
    base: float,
    t_min: float,
    t_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the admissible log-offset grid and its temperatures.

    The grid is ``np.arange(-600, 601) * 0.005`` (which contains 0.0
    exactly), restricted to the offsets whose implied temperature
    ``base * exp(delta)`` lies inside ``[t_min, t_max]``.

    Args:
        base: The validated base (within-region) temperature.
        t_min: The lower admissible temperature.
        t_max: The upper admissible temperature.

    Returns:
        An ``(offsets, temperatures)`` tuple of ``(G,)`` float arrays;
        ``offsets`` always contains ``0.0`` (since ``base`` is inside
        ``[t_min, t_max]``).
    """
    grid = (
        np.arange(
            -CROSS_LOG_OFFSET_HALF_STEPS,
            CROSS_LOG_OFFSET_HALF_STEPS + 1,
            dtype=float,
        )
        * CROSS_LOG_OFFSET_STEP
    )
    temps = base * np.exp(grid)
    keep = (temps >= t_min) & (temps <= t_max)
    return grid[keep], temps[keep]


def _validate_prior_sd(prior_sd) -> float:
    """Validate the Gaussian prior SD on the cross log-offset.

    Args:
        prior_sd: The proposed prior SD; must be a positive float, or
            ``math.inf`` for the unpenalised (MLE) fit. Booleans, NaN,
            non-positive values and non-numeric values are rejected.

    Returns:
        The validated prior SD as a ``float`` (possibly ``math.inf``).

    Raises:
        ValueError: If ``prior_sd`` is a bool, cannot be coerced to a
            float, is NaN, or is not strictly positive (``inf`` is
            accepted).
    """
    if isinstance(prior_sd, bool):
        raise ValueError(  # noqa: TRY004 — D2: ValueError contract
            "prior_sd must be a positive float or math.inf, got "
            f"{prior_sd!r}"
        )
    try:
        value = float(prior_sd)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "prior_sd must be a positive float or math.inf, got "
            f"{prior_sd!r}"
        ) from exc
    if math.isnan(value) or value <= 0.0:
        raise ValueError(
            "prior_sd must be a positive float or math.inf, got "
            f"{prior_sd!r}"
        )
    return value


def _prior_sd_label(sigma: float) -> str:
    """Return the JSON-friendly dict key for a prior SD.

    Args:
        sigma: A positive prior SD (possibly ``math.inf``).

    Returns:
        ``"inf"`` for an infinite SD, else the shortest decimal string
        (``0.25`` -> ``"0.25"``, ``0.5`` -> ``"0.5"``, ``1.0`` ->
        ``"1"``).

    Raises:
        Nothing.
    """
    if math.isinf(sigma):
        return "inf"
    text = str(sigma)
    if text.endswith(".0"):
        return text[:-2]
    return text


def fit_cross_temperature(
    etas: np.ndarray,
    thresholds_per_row: np.ndarray,
    y: np.ndarray,
    is_cross,
    base_temperature: float,
    prior_sd: float,
    t_min: float = _DEFAULT_T_MIN,
    t_max: float = _DEFAULT_T_MAX,
) -> dict:
    """Fit the shrunk cross-region temperature around ``T_w``.

    Decision G (M48c): parametrise ``T_c = base * exp(delta)`` and
    minimise the MAP objective ``J(delta) = sum_{i in C} -log
    P_{y_i}(eta_i, theta_i, base * exp(delta)) + delta^2 / (2 * sigma^2)``
    over the OOF *cross* rows only, with the NLL summed (not averaged)
    and ``sigma = prior_sd``. The search is an exhaustive grid over
    ``np.arange(-600, 601) * 0.005`` restricted to temperatures inside
    ``[t_min, t_max]``; the first index wins ties (``np.argmin``). With
    ``n_cross == 0`` the offset is exactly ``0.0`` and the returned
    ``cross_temperature`` is *exactly* ``base_temperature`` (no
    ``exp(0)`` rounding). ``sigma = math.inf`` means no prior (MLE).

    Args:
        etas: The OOF linear predictors, ``(n,)`` floats (may be empty).
        thresholds_per_row: The per-row thresholds, ``(n, 3)`` floats.
        y: The true outcome ordinals, ``(n,)`` ints in ``{0, 1, 2, 3}``.
        is_cross: Per-row cross-region flags, ``(n,)`` bool-coercible;
            non-cross rows are ignored by the objective.
        base_temperature: The within-region temperature ``T_w`` the
            cross temperature is anchored to; finite and inside
            ``[t_min, t_max]``.
        prior_sd: The prior SD of ``delta``; a positive float, or
            ``math.inf`` for MLE.
        t_min: The lower admissible temperature (default 0.05).
        t_max: The upper admissible temperature (default 20.0).

    Returns:
        A JSON-serializable dict with keys ``cross_temperature``
        (``base * exp(delta*)``, or exactly ``base`` when there are no
        cross rows), ``base_temperature``, ``log_offset`` (``delta*``),
        ``n_cross`` (cross row count), ``prior_sd`` (float, or the
        string ``"inf"`` for an infinite prior SD),
        ``nll_cross_at_base`` (data NLL at ``delta = 0``, 0.0 when no
        cross rows) and ``nll_cross_at_fit`` (data NLL at ``delta*``,
        0.0 when no cross rows).

    Raises:
        ValueError: If the shared input validation fails (shapes,
            ``y`` values, ``is_cross`` length, ``t_min``/``t_max``
            range, or ``base_temperature`` outside ``[t_min, t_max]``),
            or if ``prior_sd`` is not a positive float (booleans and
            NaN included; ``math.inf`` is allowed).
    """
    etas_arr, thresh_arr, y_arr, cross_arr, base = _validate_cross_inputs(
        etas, thresholds_per_row, y, is_cross, base_temperature,
        t_min, t_max,
    )
    t_min_f = float(t_min)
    t_max_f = float(t_max)
    sigma = _validate_prior_sd(prior_sd)
    n_cross = int(cross_arr.sum())
    prior_out = "inf" if math.isinf(sigma) else sigma
    if n_cross == 0:
        return {
            "cross_temperature": base,
            "base_temperature": base,
            "log_offset": 0.0,
            "n_cross": 0,
            "prior_sd": prior_out,
            "nll_cross_at_base": 0.0,
            "nll_cross_at_fit": 0.0,
        }
    offsets, temps = _cross_offset_grid(base, t_min_f, t_max_f)
    data = _row_nll_matrix(
        etas_arr[cross_arr],
        thresh_arr[cross_arr],
        y_arr[cross_arr],
        temps,
    ).sum(axis=1)
    if math.isinf(sigma):
        pen = np.zeros_like(offsets)
    else:
        pen = offsets**2 / (2.0 * sigma**2)
    best_idx = int(np.argmin(data + pen))
    delta_star = float(offsets[best_idx])
    t_cross = base * math.exp(delta_star)
    zero_idx = int(np.where(offsets == 0.0)[0][0])
    return {
        "cross_temperature": float(t_cross),
        "base_temperature": float(base),
        "log_offset": delta_star,
        "n_cross": n_cross,
        "prior_sd": prior_out,
        "nll_cross_at_base": float(data[zero_idx]),
        "nll_cross_at_fit": float(data[best_idx]),
    }


def cross_temperature_sensitivity(
    etas: np.ndarray,
    thresholds_per_row: np.ndarray,
    y: np.ndarray,
    is_cross,
    base_temperature: float,
    t_min: float = _DEFAULT_T_MIN,
    t_max: float = _DEFAULT_T_MAX,
) -> dict[str, float]:
    """Report the fitted cross log-offset for each sensitivity prior SD.

    Recomputes :func:`fit_cross_temperature` for every ``sigma`` in
    ``CROSS_SENSITIVITY_PRIOR_SDS`` (``0.25, 0.5, 1.0, math.inf``)
    reusing one data-NLL grid, so the sensitivity table is measured
    rather than gating (only ``sigma = 0.5`` enters the decision rule).

    Args:
        etas: The OOF linear predictors, ``(n,)`` floats (may be empty).
        thresholds_per_row: The per-row thresholds, ``(n, 3)`` floats.
        y: The true outcome ordinals, ``(n,)`` ints in ``{0, 1, 2, 3}``.
        is_cross: Per-row cross-region flags, ``(n,)`` bool-coercible.
        base_temperature: The within-region temperature ``T_w``; finite
            and inside ``[t_min, t_max]``.
        t_min: The lower admissible temperature (default 0.05).
        t_max: The upper admissible temperature (default 20.0).

    Returns:
        A dict mapping the label ``"0.25"``, ``"0.5"``, ``"1"`` and
        ``"inf"`` to the fitted ``log_offset`` (``delta*``) under that
        prior SD; every value is ``0.0`` when there are no cross rows.

    Raises:
        ValueError: If any input validation in
            :func:`_validate_cross_inputs` fails (shapes, ``y`` values,
            ``is_cross`` length, temperature range or
            ``base_temperature`` outside it).
    """
    etas_arr, thresh_arr, y_arr, cross_arr, base = _validate_cross_inputs(
        etas, thresholds_per_row, y, is_cross, base_temperature,
        t_min, t_max,
    )
    t_min_f = float(t_min)
    t_max_f = float(t_max)
    result: dict[str, float] = {}
    if int(cross_arr.sum()) == 0:
        for sigma in CROSS_SENSITIVITY_PRIOR_SDS:
            result[_prior_sd_label(sigma)] = 0.0
        return result
    offsets, temps = _cross_offset_grid(base, t_min_f, t_max_f)
    data = _row_nll_matrix(
        etas_arr[cross_arr],
        thresh_arr[cross_arr],
        y_arr[cross_arr],
        temps,
    ).sum(axis=1)
    for sigma in CROSS_SENSITIVITY_PRIOR_SDS:
        if math.isinf(sigma):
            pen = np.zeros_like(offsets)
        else:
            pen = offsets**2 / (2.0 * sigma**2)
        best_idx = int(np.argmin(data + pen))
        result[_prior_sd_label(sigma)] = float(offsets[best_idx])
    return result


def select_temperature(
    is_cross,
    temperature: float,
    cross_temperature: float | None,
) -> float:
    """Pick the cross or within temperature for one row.

    Decision G (M48c) prediction-time routing: a cross-region row uses
    ``cross_temperature`` when one was fitted, and every other row (or
    any row when no cross temperature exists) uses ``temperature``.

    Args:
        is_cross: Whether the row is a cross-region match (any truthy
            value).
        temperature: The within-region ``T_w``.
        cross_temperature: The fitted cross-region ``T_c``, or ``None``
            when cross scaling is not in use.

    Returns:
        ``cross_temperature`` when ``bool(is_cross)`` is true and
        ``cross_temperature`` is not ``None``, else ``temperature``.

    Raises:
        Nothing.
    """
    if bool(is_cross) and cross_temperature is not None:
        return cross_temperature
    return temperature


def to_dict(model: TemperatureScaledModel) -> dict:
    """Serialize a temperature-scaled model to a plain JSON-serializable dict.

    Produces the artifact dict the training driver writes:
    ``temperature``, ``thresholds`` (the provenance copy), 
    ``n_calibration``, ``oof_coverage``, ``t_grid_min``,
    ``t_grid_max``, ``calibration_nll_at_t1`` and
    ``calibration_nll_at_t_star``. When ``model.cross_temperature`` is
    not ``None`` a further ``cross_temperature`` key carries the fitted
    cross-region temperature; when it is ``None`` the key is omitted so
    every pre-P35b artifact stays byte-identical. Every value is a plain
    str/int/float/list/dict so ``json.dumps`` accepts the dict directly
    (with ``sort_keys=True`` for deterministic artifacts), mirroring
    ``models.ordinal_logit.to_dict``'s plain-type convention exactly.
    No file I/O happens here.

    Args:
        model: The temperature-scaled model to serialize.

    Returns:
        A plain dict as described, directly ``json.dumps``-serializable.

    Raises:
        Nothing (all fields are already plain types or numpy arrays
            converted here).
    """
    out = {
        "temperature": float(model.temperature),
        "thresholds": [float(t) for t in model.thresholds],
        "n_calibration": int(model.n_calibration),
        "oof_coverage": {
            str(key): value for key, value in model.oof_coverage.items()
        },
        "t_grid_min": float(model.t_grid_min),
        "t_grid_max": float(model.t_grid_max),
        "calibration_nll_at_t1": float(model.calibration_nll_at_t1),
        "calibration_nll_at_t_star": float(model.calibration_nll_at_t_star),
    }
    if model.cross_temperature is not None:
        out["cross_temperature"] = float(model.cross_temperature)
    return out


def from_dict(d: dict) -> TemperatureScaledModel:
    """Deserialize a temperature-scaled model from a to_dict-produced dict.

    Reconstructs a :class:`TemperatureScaledModel` from the plain dict
    :func:`to_dict` produces (or from ``json.loads`` of the artifact
    the training driver writes). Shape/range consistency is validated:
    ``temperature`` must be a positive finite float (a non-positive
    ``T`` would make :func:`predict_proba_with_temperature` raise at
    every call), ``thresholds`` must have exactly 3 entries, and an
    optional ``cross_temperature`` (absent in every pre-P35b artifact)
    must, when present and not ``None``, be a positive finite float. No
    file I/O happens here.

    Args:
        d: The dict to load; must carry the eight historical keys and
            may carry an optional ``cross_temperature`` key.

    Returns:
        A :class:`TemperatureScaledModel` whose fields reproduce the
        serialized ones (``thresholds`` as a numpy array, ``oof_coverage``
        as a plain dict).

    Raises:
        KeyError: If a required key is absent (propagated from dict
            indexing, matching ``ordinal_logit.from_dict``'s error
            style).
        ValueError: If ``temperature`` is not a positive finite float,
            if ``thresholds`` does not have exactly 3 entries (a
            shape or range inconsistency in a hand-built or stale
            artifact), or if a present, non-``None``
            ``cross_temperature`` is not a positive finite float.
    """
    temperature = float(d["temperature"])
    thresholds = np.asarray(d["thresholds"], dtype=float)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(
            f"temperature must be a positive finite float, got "
            f"{temperature!r}"
        )
    if len(thresholds) != 3:
        raise ValueError(
            f"expected 3 thresholds, got {len(thresholds)}"
        )
    cross_raw = d.get("cross_temperature")
    cross_temperature: float | None = None
    if cross_raw is not None:
        cross_temperature = float(cross_raw)
        if (
            not math.isfinite(cross_temperature)
            or cross_temperature <= 0.0
        ):
            raise ValueError(
                "cross_temperature must be a positive finite float, got "
                f"{cross_raw!r}"
            )
    return TemperatureScaledModel(
        temperature=temperature,
        thresholds=thresholds,
        n_calibration=int(d["n_calibration"]),
        oof_coverage=dict(d["oof_coverage"]),
        t_grid_min=float(d["t_grid_min"]),
        t_grid_max=float(d["t_grid_max"]),
        calibration_nll_at_t1=float(d["calibration_nll_at_t1"]),
        calibration_nll_at_t_star=float(d["calibration_nll_at_t_star"]),
        cross_temperature=cross_temperature,
    )
