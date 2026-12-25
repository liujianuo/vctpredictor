"""Fast synthetic tests for the M48c cross-region scale correction."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivers import evaluate_region_splits as driver
from evaluation import region_splits
from models import _shared, ordinal_logit, temperature_scaling
from utils import asof, splits

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_rows(
    n_matches: int = 80,
    maps_per_match: int = 2,
    seed: int = 0,
    width: int = 13,
):
    """Build a synthetic feature-row, match-date and design-matrix fixture.

    Dates are daily from 2026-01-05 (one date per match), teams are
    drawn from 8 ids across 2 regions (so about half the pairs are
    cross-region), outcomes come from a softmax-like rule on a hidden
    team strength so ordinal fits converge, and X is
    ``(n_rows, width)`` with column 0 the hidden strength difference
    plus noise; columns 1..12 are normal noise and any columns past 12
    are extra noise padding.

    Args:
        n_matches: Number of synthetic matches to generate.
        maps_per_match: Number of map rows per matching match.
        seed: Seed for the fixture's random generator.
        width: Number of feature columns in the returned design matrix
            (must be at least 1).

    Returns:
        A ``(feature_rows, match_dates, X)`` tuple where
        ``feature_rows`` has the region-splits feature columns,
        ``match_dates`` has ``match_id``/``date``, and ``X`` is the
        ``(n_rows, width)`` design matrix aligned to ``feature_rows``.

    Raises:
        ValueError: If ``n_matches`` or ``maps_per_match`` is below 1,
            or ``width`` is below 1.
    """
    if n_matches < 1 or maps_per_match < 1:
        raise ValueError("n_matches and maps_per_match must be >= 1")
    if width < 1:
        raise ValueError("width must be >= 1")
    rng = np.random.default_rng(seed)
    strengths = rng.normal(0.0, 1.0, size=8)
    start = pd.Timestamp("2026-01-05")
    match_dates_rows = []
    row_dicts = []
    n_rows = n_matches * maps_per_match
    X = rng.normal(0.0, 1.0, size=(n_rows, width))
    row_index = 0
    for i in range(n_matches):
        match_id = f"m{i:04d}"
        date = (start + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
        team_a = int(rng.integers(0, 8))
        team_b = int(rng.integers(0, 8))
        region_a = team_a // 4
        region_b = team_b // 4
        pair_kind = "cross" if region_a != region_b else "same"
        event_kind = "international" if pair_kind == "cross" else "league"
        diff = strengths[team_a] - strengths[team_b]
        logits = np.asarray(
            [2.0 * diff, diff, -diff, -2.0 * diff], dtype=float
        )
        logits = logits - logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
        match_dates_rows.append({"match_id": match_id, "date": date})
        for map_index in range(maps_per_match):
            outcome = int(rng.choice(4, p=probs))
            row_dicts.append(
                {
                    "match_id": match_id,
                    "map_index": map_index,
                    "date": date,
                    "team1_id": f"t{team_a}",
                    "team2_id": f"t{team_b}",
                    "map_name": f"Map{map_index}",
                    "outcome_ordinal": outcome,
                    "is_played": True,
                    "event_name": (
                        "Synthetic International"
                        if event_kind == "international"
                        else "Synthetic League"
                    ),
                    "event_kind": event_kind,
                    "pair_kind": pair_kind,
                }
            )
            X[row_index, 0] = diff + rng.normal(0.0, 0.2)
            row_index += 1
    # Guarantee the first 8 rows (the earliest walk-forward warm-up
    # block) cover all four categories, so every expanding fold's
    # training set can initialise strictly ordered thresholds.
    head = [row["outcome_ordinal"] for row in row_dicts[:8]]
    counts = {c: head.count(c) for c in range(4)}
    for category in range(4):
        if counts[category] > 0:
            continue
        donor = max(range(8), key=lambda j: counts[head[j]])
        counts[head[donor]] -= 1
        head[donor] = category
        counts[category] += 1
        row_dicts[donor]["outcome_ordinal"] = category
    feature_rows = pd.DataFrame(
        row_dicts, columns=list(region_splits.FEATURE_ROW_COLUMNS)
    )
    match_dates = pd.DataFrame(match_dates_rows)
    return feature_rows, match_dates, X


def _compression_sample(
    n: int = 4000, seed: int = 11, scale: float = 0.3
):
    """Build a synthetic cross-temperature compression sample.

    Latent ``z ~ N(0, 1.5)`` with true thresholds ``(-1.5, 0, 1.5)``
    generates outcomes from the ordinal link with ``eta = z``; the
    stored ``etas`` are ``scale * z`` (compressed), so the fitted
    temperature should recover roughly ``scale``.

    Args:
        n: Number of rows.
        seed: Random-generator seed.
        scale: Multiplicative compression applied to the stored etas.

    Returns:
        An ``(etas, thresholds_per_row, y)`` tuple of numpy arrays.

    Raises:
        Nothing.
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.5, size=n)
    thresholds = np.asarray([-1.5, 0.0, 1.5], dtype=float)
    y = np.empty(n, dtype=int)
    for i in range(n):
        probs = temperature_scaling.predict_proba_with_temperature(
            float(z[i]), thresholds, 1.0
        )
        y[i] = int(rng.choice(4, p=np.asarray(probs, dtype=float)))
    etas = scale * z
    thresholds_per_row = np.tile(thresholds, (n, 1))
    return etas, thresholds_per_row, y


def _world2026_available() -> bool:
    """Report whether the real world2026 tables exist on disk.

    Args:
        Nothing.

    Returns:
        ``True`` when ``data/world2026/matches.parquet`` exists under
        the repo root, else ``False``.

    Raises:
        Nothing.
    """
    return (
        _REPO_ROOT / "data" / "world2026" / "matches.parquet"
    ).exists()


# penalty_weights=None and all-ones produce bit-identical fits.
def test_penalty_weights_none_and_ones_bit_identical():
    feature_rows, _match_dates, X = _synthetic_rows(
        n_matches=40, maps_per_match=2, seed=1
    )
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    fit_none = ordinal_logit.fit(X, y, l2_lambda=1.0)
    fit_ones = ordinal_logit.fit(
        X, y, l2_lambda=1.0, penalty_weights=np.ones(X.shape[1])
    )
    assert np.array_equal(
        fit_none.coefficients, fit_ones.coefficients
    )
    assert np.array_equal(fit_none.thresholds, fit_ones.thresholds)
    assert fit_none.final_loss == fit_ones.final_loss
    assert fit_none.n_iter == fit_ones.n_iter


# A weaker penalty weight on an informative column grows its coefficient.
def test_penalty_weights_weaker_weight_grows_coefficient():
    feature_rows, _match_dates, X = _synthetic_rows(
        n_matches=50, maps_per_match=2, seed=2
    )
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    fit_none = ordinal_logit.fit(X, y, l2_lambda=1.0)
    weights = np.ones(X.shape[1])
    weights[0] = 0.1
    fit_weak = ordinal_logit.fit(
        X, y, l2_lambda=1.0, penalty_weights=weights
    )
    assert abs(fit_weak.coefficients[0]) > abs(
        fit_none.coefficients[0]
    )
    assert np.all(np.isfinite(fit_weak.coefficients))
    assert np.all(np.isfinite(fit_weak.thresholds))


# _loss_and_gradient matches central finite differences with weights.
def test_loss_gradient_with_penalty_weights_finite_difference():
    rng = np.random.default_rng(5)
    n, p = 30, 4
    X = rng.normal(0.0, 1.0, size=(n, p))
    y = rng.integers(0, 4, size=n)
    beta = rng.normal(0.0, 0.5, size=p)
    raw = np.asarray([-0.5, 0.2, 0.8], dtype=float)
    weights = rng.uniform(0.0, 2.0, size=p)
    _loss, grad_beta, _grad_raw = ordinal_logit._loss_and_gradient(
        X, y, beta, raw, 1.0, None, weights
    )
    h = 1e-6
    numeric = np.zeros(p)
    for j in range(p):
        plus = beta.copy()
        minus = beta.copy()
        plus[j] += h
        minus[j] -= h
        loss_plus, _, _ = ordinal_logit._loss_and_gradient(
            X, y, plus, raw, 1.0, None, weights
        )
        loss_minus, _, _ = ordinal_logit._loss_and_gradient(
            X, y, minus, raw, 1.0, None, weights
        )
        numeric[j] = (loss_plus - loss_minus) / (2.0 * h)
    assert np.allclose(grad_beta, numeric, atol=1e-5, rtol=0.0)


# Invalid penalty weight vectors raise ValueError.
@pytest.mark.parametrize(
    "bad_weights",
    [
        np.ones(4),
        np.asarray([1.0, -0.1, 1.0, 1.0, 1.0]),
        np.asarray([1.0, np.nan, 1.0, 1.0, 1.0]),
        np.asarray([1.0, np.inf, 1.0, 1.0, 1.0]),
        np.ones((5, 1)),
        np.asarray([True, True, True, True, True]),
    ],
)
def test_penalty_weights_invalid_raise(bad_weights):
    with pytest.raises(ValueError):
        ordinal_logit._validate_penalty_weights(bad_weights, 5)


# The vectorised NLL matrix agrees with the scalar NLL path.
def test_row_nll_matrix_matches_scalar_path():
    etas, thresholds, y = _compression_sample(n=120, seed=3)
    temperatures = np.asarray([0.2, 0.55, 1.0, 3.0], dtype=float)
    matrix = temperature_scaling._row_nll_matrix(
        etas, thresholds, y, temperatures
    )
    assert matrix.shape == (4, etas.shape[0])
    for row, temperature in enumerate(temperatures):
        scalar = temperature_scaling._nll_at_temperature(
            etas, thresholds, y, float(temperature)
        )
        assert abs(float(matrix[row].sum()) - scalar) <= 1e-9


# No cross rows returns exactly the base temperature and zero offset.
def test_fit_cross_temperature_no_cross_rows_returns_base():
    etas, thresholds, y = _compression_sample(n=50, seed=4)
    is_cross = np.zeros(etas.shape[0], dtype=bool)
    result = temperature_scaling.fit_cross_temperature(
        etas, thresholds, y, is_cross, 0.7, 0.5
    )
    assert result["cross_temperature"] == 0.7
    assert result["log_offset"] == 0.0
    assert result["n_cross"] == 0
    assert result["nll_cross_at_base"] == 0.0
    assert result["nll_cross_at_fit"] == 0.0
    empty = temperature_scaling.fit_cross_temperature(
        np.zeros(0),
        np.zeros((0, 3)),
        np.zeros(0, dtype=int),
        np.zeros(0, dtype=bool),
        0.7,
        0.5,
    )
    assert empty["cross_temperature"] == 0.7
    assert empty["log_offset"] == 0.0
    assert empty["n_cross"] == 0


# MLE cross temperature recovers a known 0.3 compression.
def test_fit_cross_temperature_recovers_compression():
    etas, thresholds, y = _compression_sample(n=4000, seed=7)
    is_cross = np.ones(etas.shape[0], dtype=bool)
    result = temperature_scaling.fit_cross_temperature(
        etas,
        thresholds,
        y,
        is_cross,
        base_temperature=1.0,
        prior_sd=math.inf,
    )
    assert abs(result["log_offset"] - math.log(0.3)) <= 0.15
    assert result["n_cross"] == 4000
    assert result["prior_sd"] == "inf"


# Stronger shrinkage (smaller prior SD) pulls the offset toward zero.
def test_fit_cross_temperature_shrinkage_monotone():
    etas, thresholds, y = _compression_sample(n=60, seed=7)
    is_cross = np.ones(etas.shape[0], dtype=bool)
    offsets = []
    for sigma in (0.25, 0.5, 1.0, math.inf):
        result = temperature_scaling.fit_cross_temperature(
            etas, thresholds, y, is_cross, 1.0, sigma
        )
        offsets.append(float(result["log_offset"]))
    assert all(value <= 0.0 for value in offsets)
    magnitudes = [abs(value) for value in offsets]
    assert magnitudes[0] <= magnitudes[1] + 1e-12
    assert magnitudes[1] <= magnitudes[2] + 1e-12
    assert magnitudes[2] <= magnitudes[3] + 1e-12
    tiny = temperature_scaling.fit_cross_temperature(
        etas, thresholds, y, is_cross, 1.0, 1e-6
    )
    assert tiny["log_offset"] == 0.0


# The grid search matches a brute-force scalar objective loop, and
# non-cross rows are ignored.
def test_fit_cross_temperature_matches_bruteforce_objective():
    etas, thresholds, y = _compression_sample(n=200, seed=9)
    rng = np.random.default_rng(10)
    is_cross = rng.random(etas.shape[0]) < 0.4
    base = 0.8
    sigma = 0.5
    result = temperature_scaling.fit_cross_temperature(
        etas, thresholds, y, is_cross, base, sigma
    )
    grid = np.arange(-600, 601, dtype=float) * 0.005
    temps = base * np.exp(grid)
    keep = (temps >= 0.05) & (temps <= 20.0)
    offsets = grid[keep]
    temps = temps[keep]
    e_c = etas[is_cross]
    th_c = thresholds[is_cross]
    y_c = y[is_cross]
    data = np.asarray(
        [
            temperature_scaling._nll_at_temperature(
                e_c, th_c, y_c, float(t)
            )
            for t in temps
        ],
        dtype=float,
    )
    objective = data + offsets**2 / (2.0 * sigma**2)
    best = float(offsets[int(np.argmin(objective))])
    assert result["log_offset"] == best
    y_flipped = y.copy()
    y_flipped[~is_cross] = (y_flipped[~is_cross] + 1) % 4
    result_flipped = temperature_scaling.fit_cross_temperature(
        etas, thresholds, y_flipped, is_cross, base, sigma
    )
    assert result_flipped["log_offset"] == result["log_offset"]


# Invalid cross-temperature inputs raise ValueError.
@pytest.mark.parametrize(
    "kwargs",
    [
        {"prior_sd": 0.0},
        {"prior_sd": -1.0},
        {"prior_sd": float("nan")},
        {"prior_sd": True},
        {"is_cross": np.ones(3, dtype=bool)},
        {"base_temperature": 0.0},
        {"base_temperature": -1.0},
        {"base_temperature": 21.0},
    ],
)
def test_fit_cross_temperature_invalid_raise(kwargs):
    etas, thresholds, y = _compression_sample(n=10, seed=12)
    is_cross = np.zeros(etas.shape[0], dtype=bool)
    call = {
        "etas": etas,
        "thresholds_per_row": thresholds,
        "y": y,
        "is_cross": is_cross,
        "base_temperature": 1.0,
        "prior_sd": 0.5,
    }
    call.update(kwargs)
    with pytest.raises(ValueError):
        temperature_scaling.fit_cross_temperature(**call)


# Sensitivity keys are the four prior SDs and match direct fits.
def test_cross_temperature_sensitivity_keys_and_consistency():
    etas, thresholds, y = _compression_sample(n=150, seed=13)
    is_cross = np.ones(etas.shape[0], dtype=bool)
    sensitivity = temperature_scaling.cross_temperature_sensitivity(
        etas, thresholds, y, is_cross, 1.0
    )
    assert set(sensitivity.keys()) == {"0.25", "0.5", "1", "inf"}
    direct = temperature_scaling.fit_cross_temperature(
        etas, thresholds, y, is_cross, 1.0, 0.5
    )
    assert sensitivity["0.5"] == direct["log_offset"]


# select_temperature routes cross rows to T_c and others to T_w.
def test_select_temperature_cases():
    assert temperature_scaling.select_temperature(True, 0.5, 0.2) == 0.2
    assert temperature_scaling.select_temperature(False, 0.5, 0.2) == 0.5
    assert (
        temperature_scaling.select_temperature(True, 0.5, None) == 0.5
    )


# The model-form presets have the expected specs and helpers.
def test_model_form_specs_and_penalty_vector():
    assert set(_shared.MODEL_FORM_SPECS.keys()) == {
        "m48_sep_wide",
        "m48c_xtemp",
        "m48c_rsw",
        "m48c_rsw_xtemp",
        "m48c_lam03",
        "m56_l2_0p03",
        "m56_l2_0p1",
        "m56_l2_3",
        "m56_l2_10",
    }
    assert _shared.ADOPTED_MODEL_FORM in _shared.MODEL_FORM_SPECS
    for spec in _shared.MODEL_FORM_SPECS.values():
        assert spec.feature_set in _shared.M48_FEATURE_SPECS
    names = _shared.region_feature_names(
        _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    )
    vector = _shared.model_form_penalty_vector(
        _shared.MODEL_FORM_SPECS["m48c_rsw"], names
    )
    assert vector.shape == (14,)
    assert vector[13] == 0.1
    assert np.all(vector[:13] == 1.0)
    assert (
        _shared.model_form_penalty_vector(
            _shared.MODEL_FORM_SPECS["m48_sep_wide"], names
        )
        is None
    )
    bad_name = _shared.ModelFormSpec(
        "m48_sep_wide", penalty_weights=(("bogus_feature", 0.1),)
    )
    with pytest.raises(ValueError):
        _shared.model_form_penalty_vector(bad_name, names)
    bad_weight = _shared.ModelFormSpec(
        "m48_sep_wide",
        penalty_weights=((_shared.REGION_STRENGTH_FEATURE, -0.1),),
    )
    with pytest.raises(ValueError):
        _shared.model_form_penalty_vector(bad_weight, names)
    for key in _shared.MODEL_FORM_SPECS:
        payload = _shared.model_form_to_dict(key)
        assert json.loads(json.dumps(payload)) == payload
    with pytest.raises(KeyError):
        _shared.model_form_to_dict("bogus_form")


# The M56 research L2 presets equal m48_sep_wide with the lambda set.
def test_m56_research_l2_presets():
    from drivers import train_model_form

    expected = {
        "m56_l2_0p03": 0.03,
        "m56_l2_0p1": 0.1,
        "m56_l2_3": 3.0,
        "m56_l2_10": 10.0,
    }
    for name, value in expected.items():
        assert _shared.MODEL_FORM_SPECS[name] == _shared.ModelFormSpec(
            "m48_sep_wide", l2_lambda=value
        )
        payload = _shared.model_form_to_dict(name)
        assert payload["l2_lambda"] == value
        assert train_model_form.resolve_model_form(name) == name
    assert _shared.ADOPTED_MODEL_FORM == "m48_sep_wide"


# fit_window's default path is unchanged by an ignored row_is_cross.
def test_fit_window_default_path_unchanged():
    feature_rows, match_dates, X = _synthetic_rows(
        n_matches=50, maps_per_match=2, seed=14
    )
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    ids = feature_rows["match_id"].to_numpy()
    mask = np.ones(len(feature_rows), dtype=bool)
    row_is_cross = (
        feature_rows["pair_kind"].to_numpy() == "cross"
    )
    fit_plain = region_splits.fit_window(
        X, y, ids, mask, match_dates, 1.0
    )
    fit_ignored = region_splits.fit_window(
        X,
        y,
        ids,
        mask,
        match_dates,
        1.0,
        row_is_cross=row_is_cross,
    )
    assert fit_plain.temperature == fit_ignored.temperature
    assert np.array_equal(
        fit_plain.model.coefficients,
        fit_ignored.model.coefficients,
    )
    assert fit_plain.cross_temperature is None
    assert fit_ignored.cross_temperature is None


# fit_window fits the cross temperature on the assembled OOF cross rows.
def test_fit_window_cross_temperature_uses_oof_cross_rows():
    feature_rows, match_dates, X = _synthetic_rows(
        n_matches=60, maps_per_match=2, seed=15
    )
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    ids = feature_rows["match_id"].to_numpy()
    mask = np.ones(len(feature_rows), dtype=bool)
    is_cross = feature_rows["pair_kind"].to_numpy() == "cross"
    fit = region_splits.fit_window(
        X,
        y,
        ids,
        mask,
        match_dates,
        1.0,
        row_is_cross=is_cross,
        cross_temperature_prior_sd=0.5,
    )
    fit_plain = region_splits.fit_window(
        X, y, ids, mask, match_dates, 1.0
    )
    fold_predictions = []
    for fold_id, train_ids, val_ids in splits.walk_forward_folds(
        match_dates,
        n_folds=splits.DEFAULT_N_FOLDS,
        min_fold_block=splits.MIN_FOLD_BLOCK_MATCHES,
    ):
        fold_train_mask = np.isin(ids, train_ids)
        fold_val_mask = np.isin(ids, val_ids)
        fold_model = ordinal_logit.fit(
            X[fold_train_mask], y[fold_train_mask], l2_lambda=1.0
        )
        xs = ordinal_logit.apply_standardizer(
            X[fold_val_mask],
            fold_model.standardizer_means,
            fold_model.standardizer_stds,
        )
        etas = xs @ fold_model.coefficients
        fold_predictions.append(
            (
                fold_id,
                pd.DataFrame(
                    {
                        "match_id": ids[fold_val_mask],
                        "eta": etas,
                        "theta1": float(fold_model.thresholds[0]),
                        "theta2": float(fold_model.thresholds[1]),
                        "theta3": float(fold_model.thresholds[2]),
                        "outcome_ordinal": y[fold_val_mask],
                        "is_cross": is_cross[fold_val_mask],
                    }
                ),
            )
        )
    assembled, _coverage = splits.assemble_out_of_fold_predictions(
        match_dates,
        fold_predictions,
        n_folds=splits.DEFAULT_N_FOLDS,
        min_fold_block=splits.MIN_FOLD_BLOCK_MATCHES,
    )
    manual = temperature_scaling.fit_cross_temperature(
        assembled["eta"].to_numpy(dtype=float),
        assembled[["theta1", "theta2", "theta3"]].to_numpy(
            dtype=float
        ),
        assembled["outcome_ordinal"].to_numpy(dtype=int),
        assembled["is_cross"].to_numpy(dtype=bool),
        fit.temperature,
        0.5,
    )
    assert manual["cross_temperature"] == fit.cross_temperature
    assert fit.temperature == fit_plain.temperature
    assert fit.cross_fit is not None
    assert fit.cross_fit["n_cross"] == int(
        assembled["is_cross"].sum()
    )


# fit_window never reads rows outside train_mask when fitting T_c.
def test_fit_window_cross_ignores_rows_outside_mask():
    feature_rows, match_dates, X = _synthetic_rows(
        n_matches=60, maps_per_match=2, seed=16
    )
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    ids = feature_rows["match_id"].to_numpy()
    is_cross = feature_rows["pair_kind"].to_numpy() == "cross"
    mask = np.zeros(len(feature_rows), dtype=bool)
    mask[:80] = True
    subset_ids = set(ids[mask])
    train_matches = match_dates[
        match_dates["match_id"].isin(subset_ids)
    ].reset_index(drop=True)
    X_bad = X.copy()
    X_bad[~mask] = np.nan
    is_cross_bad = is_cross.copy()
    is_cross_bad[~mask] = ~is_cross_bad[~mask]
    y_bad = y.copy()
    y_bad[~mask] = (y_bad[~mask] + 1) % 4
    fit_bad = region_splits.fit_window(
        X_bad,
        y_bad,
        ids,
        mask,
        train_matches,
        1.0,
        row_is_cross=is_cross_bad,
        cross_temperature_prior_sd=0.5,
    )
    ones = np.ones(int(mask.sum()), dtype=bool)
    fit_plain = region_splits.fit_window(
        X[mask],
        y[mask],
        ids[mask],
        ones,
        train_matches,
        1.0,
        row_is_cross=is_cross[mask],
        cross_temperature_prior_sd=0.5,
    )
    assert fit_bad.cross_temperature == fit_plain.cross_temperature
    assert fit_bad.temperature == fit_plain.temperature
    assert np.array_equal(
        fit_bad.model.coefficients,
        fit_plain.model.coefficients,
    )


# fit_window cross configs require aligned row_is_cross flags.
def test_fit_window_cross_requires_row_flags():
    feature_rows, match_dates, X = _synthetic_rows(
        n_matches=40, maps_per_match=2, seed=17
    )
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    ids = feature_rows["match_id"].to_numpy()
    mask = np.ones(len(feature_rows), dtype=bool)
    with pytest.raises(ValueError):
        region_splits.fit_window(
            X,
            y,
            ids,
            mask,
            match_dates,
            1.0,
            row_is_cross=None,
            cross_temperature_prior_sd=0.5,
        )
    with pytest.raises(ValueError):
        region_splits.fit_window(
            X,
            y,
            ids,
            mask,
            match_dates,
            1.0,
            row_is_cross=np.ones(3, dtype=bool),
            cross_temperature_prior_sd=0.5,
        )


# predict_rows routes cross rows to T_c and leaves the rest unchanged.
def test_predict_rows_cross_routing():
    feature_rows, match_dates, X = _synthetic_rows(
        n_matches=50, maps_per_match=2, seed=18
    )
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    ids = feature_rows["match_id"].to_numpy()
    mask = np.ones(len(feature_rows), dtype=bool)
    fit = region_splits.fit_window(
        X, y, ids, mask, match_dates, 1.0
    )
    fit_cross = dataclasses.replace(fit, cross_temperature=0.2)
    is_cross = feature_rows["pair_kind"].to_numpy() == "cross"
    rows = X[:30]
    flags = is_cross[:30]
    ordinal_cross, temperature_cross = region_splits.predict_rows(
        fit_cross, rows, flags
    )
    ordinal_plain, temperature_plain = (
        region_splits.predict_rows(fit, rows)
    )
    assert np.array_equal(ordinal_cross, ordinal_plain)
    same = ~flags
    assert np.array_equal(
        temperature_cross[same], temperature_plain[same]
    )
    standardized = ordinal_logit.apply_standardizer(
        rows,
        fit.model.standardizer_means,
        fit.model.standardizer_stds,
    )
    etas = standardized @ fit.model.coefficients
    for i in np.flatnonzero(flags):
        expected = (
            temperature_scaling.predict_proba_with_temperature(
                float(etas[i]), fit.model.thresholds, 0.2
            )
        )
        assert np.array_equal(temperature_cross[i], expected)
    with pytest.raises(ValueError):
        region_splits.predict_rows(fit_cross, rows)


# Rolling evaluation with cross T keeps same rows bit-identical.
def test_run_rolling_evaluation_cross_same_rows_identical():
    feature_rows, match_dates, X = _synthetic_rows(
        n_matches=80, maps_per_match=2, seed=19
    )
    windows = region_splits.build_windows(
        match_dates, "2026-02-01", 7
    )

    def feature_fn(rows):
        """Return the fixture design matrix.

        Args:
            rows: The feature-row table.

        Returns:
            The synthetic ``(n, 13)`` design matrix.

        Raises:
            Nothing.
        """
        return X

    base_config = region_splits.ModelConfig(
        name="base", feature_fn=feature_fn
    )
    cross_config = region_splits.ModelConfig(
        name="cross",
        feature_fn=feature_fn,
        cross_temperature_prior_sd=0.5,
    )
    base_run = region_splits.run_rolling_evaluation(
        feature_rows, match_dates, windows, base_config
    )
    cross_run = region_splits.run_rolling_evaluation(
        feature_rows, match_dates, windows, cross_config
    )
    base_preds = base_run["predictions"].sort_values(
        ["match_id", "map_index"]
    ).reset_index(drop=True)
    cross_preds = cross_run["predictions"].sort_values(
        ["match_id", "map_index"]
    ).reset_index(drop=True)
    for j in range(4):
        assert np.array_equal(
            base_preds[f"ord_p{j}"].to_numpy(),
            cross_preds[f"ord_p{j}"].to_numpy(),
        )
    merged = cross_preds.merge(
        feature_rows[["match_id", "map_index", "pair_kind"]],
        on=["match_id", "map_index"],
        how="left",
    )
    same = merged["pair_kind"].to_numpy() == "same"
    assert bool(same.any())
    for j in range(4):
        assert np.array_equal(
            base_preds.loc[same, f"tmp_p{j}"].to_numpy(),
            cross_preds.loc[same, f"tmp_p{j}"].to_numpy(),
        )
    assert len(cross_run["windows"]) > 0
    for summary in cross_run["windows"]:
        for key in (
            "cross_temperature",
            "n_cross_oof",
            "cross_log_offset",
            "cross_log_offset_by_prior_sd",
        ):
            assert key in summary
        assert set(
            summary["cross_log_offset_by_prior_sd"].keys()
        ) == {"0.25", "0.5", "1", "inf"}
    for summary in base_run["windows"]:
        assert "cross_temperature" not in summary


# Penalty weights are threaded into every window and fold fit.
def test_run_rolling_evaluation_penalty_weights_threaded(
    monkeypatch,
):
    feature_rows, match_dates, X = _synthetic_rows(
        n_matches=60, maps_per_match=2, seed=20
    )
    windows = region_splits.build_windows(
        match_dates, "2026-02-01", 7
    )
    original_fit = region_splits.ordinal_logit.fit
    recorded: list[object] = []

    def recording_fit(*args, **kwargs):
        """Record penalty_weights and delegate to the real fit.

        Args:
            *args: Positional arguments forwarded to the real fit.
            **kwargs: Keyword arguments forwarded to the real fit.

        Returns:
            The real ``ordinal_logit.fit`` result.

        Raises:
            Whatever the real fit raises.
        """
        recorded.append(kwargs.get("penalty_weights"))
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(
        region_splits.ordinal_logit, "fit", recording_fit
    )
    weights = np.ones(X.shape[1], dtype=float)
    weights[0] = 0.5

    def feature_fn(rows):
        """Return the fixture design matrix.

        Args:
            rows: The feature-row table.

        Returns:
            The synthetic ``(n, 13)`` design matrix.

        Raises:
            Nothing.
        """
        return X

    config = region_splits.ModelConfig(
        name="weighted",
        feature_fn=feature_fn,
        l2_penalty_weights=tuple(weights.tolist()),
    )
    run = region_splits.run_rolling_evaluation(
        feature_rows, match_dates, windows, config
    )
    assert len(recorded) > 0
    for recorded_weights in recorded:
        assert recorded_weights is not None
        assert np.array_equal(recorded_weights, weights)
    ones_config = region_splits.ModelConfig(
        name="ones",
        feature_fn=feature_fn,
        l2_penalty_weights=tuple(
            np.ones(X.shape[1], dtype=float).tolist()
        ),
    )
    monkeypatch.setattr(
        region_splits.ordinal_logit, "fit", original_fit
    )
    base_config = region_splits.ModelConfig(
        name="base", feature_fn=feature_fn
    )
    ones_run = region_splits.run_rolling_evaluation(
        feature_rows, match_dates, windows, ones_config
    )
    base_run = region_splits.run_rolling_evaluation(
        feature_rows, match_dates, windows, base_config
    )
    for j in range(4):
        assert np.array_equal(
            ones_run["predictions"][f"ord_p{j}"].to_numpy(),
            base_run["predictions"][f"ord_p{j}"].to_numpy(),
        )
        assert np.array_equal(
            ones_run["predictions"][f"tmp_p{j}"].to_numpy(),
            base_run["predictions"][f"tmp_p{j}"].to_numpy(),
        )
    bad_config = region_splits.ModelConfig(
        name="bad",
        feature_fn=feature_fn,
        l2_penalty_weights=(1.0, 1.0),
    )
    with pytest.raises(ValueError):
        region_splits.run_rolling_evaluation(
            feature_rows, match_dates, windows, bad_config
        )
    assert run["predictions"].shape[0] > 0


@pytest.mark.slow
@pytest.mark.skipif(
    not _world2026_available(),
    reason="world2026 data not present",
)
# Real world2026 OOF cross-row counts match the PLAN table.
def test_real_world2026_oof_cross_counts():
    matches_df, maps_df, labels_df, _pms_df, veto_df = (
        driver.load_tables(_REPO_ROOT / "data", "world2026")
    )
    feature_rows, _series_rows, _exclusions = (
        driver.build_feature_rows(
            matches_df, maps_df, labels_df, veto_df
        )
    )
    match_dates = matches_df[
        ["match_id", "date"]
    ].reset_index(drop=True)
    windows = region_splits.build_windows(
        match_dates, region_splits.DEFAULT_EVAL_START, 7
    )
    parsed_dates = asof.parse_date_column(feature_rows["date"])
    match_parsed = asof.parse_date_column(match_dates["date"])
    is_played = feature_rows["is_played"].to_numpy(dtype=bool)
    is_cross = feature_rows["pair_kind"].to_numpy() == "cross"
    row_ids = feature_rows["match_id"].to_numpy()
    counts: list[int] = []
    for window in windows:
        window_matches = match_dates.loc[
            match_parsed < window.start
        ].reset_index(drop=True)
        val_ids: set[object] = set()
        for _fold_id, _train_ids, fold_val_ids in (
            splits.walk_forward_folds(window_matches)
        ):
            val_ids.update(fold_val_ids)
        before = (parsed_dates < window.start).to_numpy()
        mask = (
            is_played
            & before
            & is_cross
            & np.isin(row_ids, list(val_ids))
        )
        counts.append(int(mask.sum()))
    assert len(windows) == 22
    assert counts == [
        27, 7, 0, 0, 0, 0, 0, 9, 28, 46, 46,
        46, 46, 46, 46, 46, 46, 46, 46, 64, 93, 108,
    ]
