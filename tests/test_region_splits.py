"""Fast synthetic unit tests for evaluation.region_splits (M49)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluation import region_splits
from models import _shared, ordinal_logit, temperature_scaling
from utils import asof, splits


def _synthetic_rows(
    n_matches: int = 80,
    maps_per_match: int = 2,
    seed: int = 0,
):
    """Build a synthetic feature-row, match-date and design-matrix fixture.

    Dates are daily from 2026-01-05 (one date per match), teams are
    drawn from 8 ids across 2 regions, outcomes come from a
    softmax-like rule on a hidden team strength so ordinal fits
    converge, and X is ``(n_rows, 13)`` with column 0 the hidden
    strength difference plus noise and the other columns normal
    noise.

    Args:
        n_matches: Number of synthetic matches to generate.
        maps_per_match: Number of map rows per matching match.
        seed: Seed for the fixture's random generator.

    Returns:
        A ``(feature_rows, match_dates, X)`` tuple where
        ``feature_rows`` has the region-splits feature columns,
        ``match_dates`` has ``match_id``/``date``, and ``X`` is the
        ``(n_rows, 13)`` design matrix aligned to ``feature_rows``.

    Raises:
        ValueError: If ``n_matches`` or ``maps_per_match`` is below 1.
    """
    if n_matches < 1 or maps_per_match < 1:
        raise ValueError("n_matches and maps_per_match must be >= 1")
    rng = np.random.default_rng(seed)
    strengths = rng.normal(0.0, 1.0, size=8)
    start = pd.Timestamp("2026-01-05")
    match_dates_rows = []
    row_dicts = []
    n_rows = n_matches * maps_per_match
    X = rng.normal(0.0, 1.0, size=(n_rows, 13))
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


def _count_subset(frame: pd.DataFrame, subset: str) -> int:
    """Count rows selected by one subset name.

    Args:
        frame: The themed row frame.
        subset: The subset name accepted by ``subset_mask``.

    Returns:
        The integer number of selected rows.

    Raises:
        ValueError: If ``subset`` is unknown (propagated).
    """
    return int(region_splits.subset_mask(frame, subset).sum())


# tag_pair_kind tags cross only when both regions are known and differ.
def test_tag_pair_kind_cross_same_unknown():
    tags = region_splits.tag_pair_kind(
        ["a", "a", "a"],
        ["b", "a", "x"],
        {"a": "EMEA", "b": "NA"},
    )
    assert tags == ["cross", "same", "same"]


# subset_mask implements the D6 table plus event:<name> and rejects junk.
def test_subset_mask_definitions():
    frame = pd.DataFrame(
        {
            "event_kind": [
                "league",
                "league",
                "international",
                "international",
                "international",
                "international",
            ],
            "pair_kind": [
                "same",
                "cross",
                "same",
                "cross",
                "cross",
                "same",
            ],
            "event_name": [
                "L",
                "L",
                "X",
                "X",
                "Y",
                "Y",
            ],
        }
    )
    expected = {
        "all": 6,
        "within_region": 2,
        "cross_region": 3,
        "international": 4,
        "international_same": 2,
    }
    for subset, count in expected.items():
        assert _count_subset(frame, subset) == count
    event_mask = region_splits.subset_mask(frame, "event:X")
    assert frame.loc[event_mask, "event_name"].tolist() == ["X", "X"]
    with pytest.raises(ValueError):
        region_splits.subset_mask(frame, "bogus")


# build_windows generates exact weekly bounds and skips empty weeks.
def test_build_windows_weekly_skips_empty_weeks():
    pre_dates = pd.date_range("2026-03-01", periods=30, freq="D")
    eval_dates = [
        pd.Timestamp("2026-04-14"),
        pd.Timestamp("2026-04-15"),
        pd.Timestamp("2026-04-28"),
        pd.Timestamp("2026-04-29"),
        pd.Timestamp("2026-04-30"),
    ]
    dates = list(pre_dates) + eval_dates
    match_dates = pd.DataFrame(
        {
            "match_id": [f"m{i}" for i in range(len(dates))],
            "date": [d.strftime("%Y-%m-%d") for d in dates],
        }
    )
    windows = region_splits.build_windows(
        match_dates, "2026-04-13", 7
    )
    assert len(windows) == 2
    assert windows[0].index == 0
    assert windows[0].start == pd.Timestamp("2026-04-13")
    assert windows[0].end == pd.Timestamp("2026-04-20")
    assert windows[0].n_train_matches == 30
    assert windows[0].n_eval_matches == 2
    assert windows[1].index == 1
    assert windows[1].start == pd.Timestamp("2026-04-27")
    assert windows[1].end == pd.Timestamp("2026-05-04")
    assert windows[1].n_train_matches == 32
    assert windows[1].n_eval_matches == 3


# build_windows raises for bad refit days, late starts and tiny train.
def test_build_windows_errors():
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    match_dates = pd.DataFrame(
        {
            "match_id": [f"m{i}" for i in range(len(dates))],
            "date": [d.strftime("%Y-%m-%d") for d in dates],
        }
    )
    with pytest.raises(ValueError):
        region_splits.build_windows(match_dates, "2026-01-10", 0)
    with pytest.raises(ValueError):
        region_splits.build_windows(match_dates, "2026-03-01", 7)
    small = match_dates.copy().iloc[:10]
    with pytest.raises(ValueError):
        region_splits.build_windows(small, "2026-01-11", 7)


# eval_end is an exclusive upper bound on the windows and their rows.
def test_build_windows_eval_end_exclusive():
    pre_dates = pd.date_range("2026-03-01", periods=25, freq="D")
    eval_dates = [
        pd.Timestamp("2026-04-13"),
        pd.Timestamp("2026-04-20"),
        pd.Timestamp("2026-04-22"),
    ]
    dates = list(pre_dates) + eval_dates
    match_dates = pd.DataFrame(
        {
            "match_id": [f"m{i}" for i in range(len(dates))],
            "date": [d.strftime("%Y-%m-%d") for d in dates],
        }
    )
    windows = region_splits.build_windows(
        match_dates, "2026-04-13", 7, eval_end="2026-04-20"
    )
    assert len(windows) == 1
    assert windows[0].start == pd.Timestamp("2026-04-13")
    assert windows[0].end == pd.Timestamp("2026-04-20")
    assert windows[0].n_eval_matches == 1


# fit_window reproduces the hand-rolled OOF loop exactly.
def test_fit_window_matches_manual_oof_loop():
    feature_rows, match_dates, X = _synthetic_rows()
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    ids = feature_rows["match_id"].to_numpy()
    mask = np.ones(len(feature_rows), dtype=bool)
    fit = region_splits.fit_window(
        X,
        y,
        ids,
        mask,
        match_dates,
        1.0,
        n_folds=splits.DEFAULT_N_FOLDS,
        min_fold_block=splits.MIN_FOLD_BLOCK_MATCHES,
    )
    manual_model = ordinal_logit.fit(X, y, l2_lambda=1.0)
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
    manual_temp = temperature_scaling.fit_temperature(
        assembled["eta"].to_numpy(dtype=float),
        assembled[["theta1", "theta2", "theta3"]].to_numpy(
            dtype=float
        ),
        assembled["outcome_ordinal"].to_numpy(dtype=int),
    )
    assert fit.temperature == manual_temp["temperature"]
    assert np.array_equal(
        fit.model.coefficients, manual_model.coefficients
    )


# WindowFit records the OOF calibration row count and the temperature
# grid bounds from fit_temperature.
def test_fit_window_records_temperature_grid():
    feature_rows, match_dates, X = _synthetic_rows()
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    ids = feature_rows["match_id"].to_numpy()
    mask = np.ones(len(feature_rows), dtype=bool)
    fit = region_splits.fit_window(
        X,
        y,
        ids,
        mask,
        match_dates,
        1.0,
        n_folds=splits.DEFAULT_N_FOLDS,
        min_fold_block=splits.MIN_FOLD_BLOCK_MATCHES,
    )
    oof_rows = 0
    for _fold_id, _train_ids, val_ids in splits.walk_forward_folds(
        match_dates,
        n_folds=splits.DEFAULT_N_FOLDS,
        min_fold_block=splits.MIN_FOLD_BLOCK_MATCHES,
    ):
        oof_rows += int(np.isin(ids, val_ids).sum())
    assert oof_rows > 0
    assert fit.n_calibration == oof_rows
    assert fit.t_grid_min == 0.05
    assert fit.t_grid_max == 20.0


# fit_window never reads rows outside train_mask (NaN there is harmless).
def test_fit_window_ignores_rows_outside_train_mask():
    feature_rows, match_dates, X = _synthetic_rows(
        n_matches=60, maps_per_match=2, seed=3
    )
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    ids = feature_rows["match_id"].to_numpy()
    mask = np.zeros(len(feature_rows), dtype=bool)
    mask[:80] = True
    subset_ids = set(ids[mask])
    train_matches = match_dates[
        match_dates["match_id"].isin(subset_ids)
    ].reset_index(drop=True)
    X_nan = X.copy()
    X_nan[~mask] = np.nan
    fit_nan = region_splits.fit_window(
        X_nan, y, ids, mask, train_matches, 1.0
    )
    ones = np.ones(int(mask.sum()), dtype=bool)
    fit_plain = region_splits.fit_window(
        X[mask], y[mask], ids[mask], ones, train_matches, 1.0
    )
    assert fit_nan.temperature == fit_plain.temperature
    assert np.array_equal(
        fit_nan.model.coefficients, fit_plain.model.coefficients
    )


# run_rolling_evaluation calls feature_fn once and covers every eval row.
def test_run_rolling_evaluation_single_feature_call_and_coverage():
    feature_rows, match_dates, X = _synthetic_rows()
    windows = region_splits.build_windows(
        match_dates, "2026-02-01", 7
    )
    calls = {"count": 0}

    # Counting stub returning the synthetic design matrix.
    def feature_fn(rows):
        """Count calls and return the fixture design matrix.

        Args:
            rows: The feature-row table passed by the harness.

        Returns:
            The synthetic ``(n, 13)`` design matrix.

        Raises:
            Nothing.
        """
        calls["count"] += 1
        return X

    config = region_splits.ModelConfig(
        name="stub", feature_fn=feature_fn
    )
    result = region_splits.run_rolling_evaluation(
        feature_rows, match_dates, windows, config
    )
    assert calls["count"] == 1
    preds = result["predictions"]
    parsed = asof.parse_date_column(feature_rows["date"])
    eval_start = pd.Timestamp("2026-02-01")
    expected = feature_rows[parsed >= eval_start]
    assert len(preds) == len(expected)
    before = feature_rows[parsed < eval_start]
    before_keys = set(
        zip(before["match_id"], before["map_index"])
    )
    pred_keys = set(zip(preds["match_id"], preds["map_index"]))
    assert not before_keys.intersection(pred_keys)
    # Every row dated at or after eval_start appears once with the
    # window index whose [start, end) contains its date.
    row_dates = dict(
        zip(feature_rows["match_id"], parsed)
    )
    for row in preds.itertuples(index=False):
        date = row_dates[row.match_id]
        window = windows[row.window_index]
        assert window.start <= date < window.end
    key = list(
        zip(preds["match_id"], preds["map_index"], preds["window_index"])
    )
    assert len(key) == len(set(key))

    # A wrong feature-matrix shape raises ValueError.
    bad_config = region_splits.ModelConfig(
        name="bad",
        feature_fn=lambda rows: np.zeros((len(rows), 12)),
    )
    with pytest.raises(ValueError):
        region_splits.run_rolling_evaluation(
            feature_rows, match_dates, windows, bad_config
        )


# series_probabilities reproduces the hand-computed Bo3 vector.
def test_series_probabilities_bo3_hand_computed():
    probs = region_splits.series_probabilities([0.6, 0.6, 0.6], 3)
    expected = np.asarray([0.36, 0.288, 0.192, 0.16])
    assert np.max(np.abs(probs - expected)) <= 1e-12
    bo5 = region_splits.series_probabilities([0.6] * 5, 5)
    assert len(bo5) == 6
    assert abs(float(np.sum(bo5)) - 1.0) <= 1e-12


# build_series_predictions raises when a sequence position is missing.
def test_build_series_predictions_missing_position_raises():
    predictions = pd.DataFrame(
        {
            "match_id": ["m1", "m1"],
            "map_index": [0, 1],
            "ord_p0": [0.5, 0.5],
            "ord_p1": [0.2, 0.2],
            "ord_p2": [0.2, 0.2],
            "ord_p3": [0.1, 0.1],
            "tmp_p0": [0.5, 0.5],
            "tmp_p1": [0.2, 0.2],
            "tmp_p2": [0.2, 0.2],
            "tmp_p3": [0.1, 0.1],
        }
    )
    series_rows = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "best_of": 3,
                "true_index": 0,
                "event_name": "X",
                "event_kind": "international",
                "pair_kind": "cross",
            }
        ]
    )
    with pytest.raises(ValueError):
        region_splits.build_series_predictions(
            predictions, series_rows, "ordinal"
        )


# map_metrics matches hand-computed values and returns None when empty.
def test_map_metrics_hand_computed():
    probs = np.asarray(
        [
            [0.7, 0.1, 0.1, 0.1],
            [0.1, 0.1, 0.2, 0.6],
        ]
    )
    y = np.asarray([0, 3])
    metrics = region_splits.map_metrics(
        probs, y, ["m1", "m2"]
    )
    expected_rps = (0.14 + 0.21) / 2.0
    expected_ll = (-np.log(0.7) - np.log(0.6)) / 2.0
    expected_binary_ll = -np.log(0.8)
    assert abs(metrics["rps"] - expected_rps) <= 1e-12
    assert abs(metrics["log_loss"] - expected_ll) <= 1e-12
    assert abs(metrics["binary_log_loss"] - expected_binary_ll) <= 1e-12
    assert metrics["binary_accuracy"] == 1.0
    assert metrics["n_maps"] == 2
    assert metrics["n_matches"] == 2
    empty = region_splits.map_metrics(
        np.zeros((0, 4)), np.asarray([], dtype=int), []
    )
    assert empty["n_maps"] == 0
    assert empty["rps"] is None
    assert empty["log_loss"] is None
    assert empty["binary_log_loss"] is None
    assert empty["calibration_slope"] is None


# favourite_reliability matches the two-bin hand computation.
def test_favourite_reliability_hand_computed():
    p = [0.9, 0.8, 0.3, 0.6]
    a = [1, 0, 0, 1]
    result = region_splits.favourite_reliability(p, a, n_bins=2)
    bins = result["bins"]
    assert result["n_bins"] == 2
    assert len(bins) == 2
    assert abs(bins[0]["mean_predicted"] - 0.65) <= 1e-12
    assert abs(bins[0]["observed"] - 1.0) <= 1e-12
    assert abs(bins[0]["gap"] - 0.35) <= 1e-12
    assert abs(bins[1]["mean_predicted"] - 0.85) <= 1e-12
    assert abs(bins[1]["observed"] - 0.5) <= 1e-12
    assert abs(bins[1]["gap"] + 0.35) <= 1e-12
    assert abs(result["ece"] - 0.35) <= 1e-12


# calibration_slope recovers a known slope and rejects tiny samples.
def test_calibration_slope_recovers_known_slope():
    rng = np.random.default_rng(0)
    n = 20000
    z = rng.normal(0.0, 1.5, size=n)
    signal = 0.5 * z
    a = rng.random(n) < 1.0 / (1.0 + np.exp(-signal))
    p = 1.0 / (1.0 + np.exp(-z))
    slope = region_splits.calibration_slope(p, a)
    assert slope is not None
    assert 0.45 <= slope <= 0.55
    assert (
        region_splits.calibration_slope(p[:5], a[:5]) is None
    )


# paired_bootstrap_delta is exact for constant shifts and identical arms.
def test_paired_bootstrap_constant_shift_and_ratio():
    match_ids = ["a", "b", "c", "b", "c"]
    la = np.asarray([0.2, 0.4, 0.1, 0.3, 0.5])
    lb = la + 0.1
    inverse, counts, idx = region_splits.make_cluster_draws(
        match_ids, 200, 7
    )
    shifted = region_splits.paired_bootstrap_delta(
        la, lb, inverse, counts, idx
    )
    assert abs(shifted["point"] + 0.1) <= 1e-12
    assert abs(shifted["mean"] + 0.1) <= 1e-12
    assert abs(shifted["ci95_low"] + 0.1) <= 1e-12
    assert abs(shifted["ci95_high"] + 0.1) <= 1e-12
    same = region_splits.paired_bootstrap_delta(
        la, la, inverse, counts, idx
    )
    assert same["point"] == 0.0
    assert same["ci95_low"] == 0.0
    assert same["ci95_high"] == 0.0
    inverse2, counts2, idx2 = region_splits.make_cluster_draws(
        match_ids, 200, 7
    )
    assert np.array_equal(idx, idx2)
    again = region_splits.paired_bootstrap_delta(
        la, lb, inverse2, counts2, idx2
    )
    assert again == shifted
    inv3, counts3, idx3 = region_splits.make_cluster_draws(
        ["a", "b", "b", "b"], 50, 1
    )
    ratio = region_splits.paired_bootstrap_delta(
        np.asarray([1.0, 2.0, 3.0, 4.0]),
        np.asarray([0.0, 0.0, 0.0, 0.0]),
        inv3,
        counts3,
        idx3,
    )
    assert abs(ratio["point"] - 2.5) <= 1e-12


# decide_prior_sd follows every branch of the D7 decision rule.
def test_decide_prior_sd_rule_cases():
    def inputs(
        cross_ll,
        ci_high=-0.01,
        events=None,
        within=0.0005,
        rps=-0.01,
    ):
        """Assemble plausible decision-rule inputs for one test case.

        Args:
            cross_ll: Mapping SD to cross-region log loss.
            ci_high: Bootstrap ci95_high for the best SD vs baseline.
            events: Mapping event name to cross point delta.
            within: Within-region log loss delta.
            rps: Cross-region RPS delta.

        Returns:
            A kwargs dict for ``decide_prior_sd``.

        Raises:
            Nothing.
        """
        best = min(cross_ll, key=cross_ll.get)
        if events is None:
            events = {"London": -0.01, "Champions": -0.02}
        bootstrap = {
            sd: {"ci95_high": ci_high}
            for sd in cross_ll
            if sd != 50.0
        }
        event_map = {
            sd: dict(events)
            for sd in cross_ll
            if sd != 50.0
        }
        return {
            "cross_ll": cross_ll,
            "bootstrap_vs_50": bootstrap,
            "event_cross_delta": event_map,
            "within_delta": {
                sd: (within if sd == best else 0.0)
                for sd in cross_ll
            },
            "cross_rps_delta": {
                sd: (rps if sd == best else 0.0)
                for sd in cross_ll
            },
            "baseline_sd": 50.0,
        }

    # (a) every check passes: the default changes to SD*.
    passed = region_splits.decide_prior_sd(
        **inputs({12.5: 0.4, 50.0: 0.5})
    )
    assert passed["change_default"] is True
    assert passed["best_observed_sd"] == 12.5
    assert passed["recommended_sd"] == 12.5
    assert passed["reason"] == "change_default"
    # (b) CI crossing 0 keeps the baseline.
    ci_fail = region_splits.decide_prior_sd(
        **inputs({12.5: 0.4, 50.0: 0.5}, ci_high=0.01)
    )
    assert ci_fail["change_default"] is False
    assert ci_fail["recommended_sd"] == 50.0
    # (c) one event's point delta > 0 keeps the baseline.
    event_fail = region_splits.decide_prior_sd(
        **inputs(
            {12.5: 0.4, 50.0: 0.5},
            events={"London": -0.01, "Champions": 0.001},
        )
    )
    assert event_fail["change_default"] is False
    # (d) within-region harm above tolerance keeps the baseline.
    within_fail = region_splits.decide_prior_sd(
        **inputs({12.5: 0.4, 50.0: 0.5}, within=0.0011)
    )
    assert within_fail["change_default"] is False
    # (e) cross-region RPS delta > 0 keeps the baseline.
    rps_fail = region_splits.decide_prior_sd(
        **inputs({12.5: 0.4, 50.0: 0.5}, rps=0.001)
    )
    assert rps_fail["change_default"] is False
    # (f) a tie within 1e-12 goes to the smaller SD.
    tied = region_splits.decide_prior_sd(
        **inputs({12.5: 0.5, 25.0: 0.5, 50.0: 0.6})
    )
    assert tied["best_observed_sd"] == 12.5
    # (g) SD* equal to the baseline keeps it with the special reason.
    baseline_best = region_splits.decide_prior_sd(
        cross_ll={0.0: 0.6, 50.0: 0.4},
        bootstrap_vs_50={},
        event_cross_delta={0.0: {"London": -0.01}},
        within_delta={0.0: 0.0, 50.0: 0.0},
        cross_rps_delta={0.0: 0.0, 50.0: 0.0},
        baseline_sd=50.0,
    )
    assert baseline_best["change_default"] is False
    assert baseline_best["best_observed_sd"] == 50.0
    assert baseline_best["recommended_sd"] == 50.0
    assert baseline_best["reason"] == "best_is_baseline"
    # (h) a missing baseline raises ValueError.
    with pytest.raises(ValueError):
        region_splits.decide_prior_sd(
            cross_ll={0.0: 0.4, 25.0: 0.5},
            bootstrap_vs_50={0.0: {"ci95_high": -0.01}},
            event_cross_delta={0.0: {"London": -0.01}},
            within_delta={0.0: 0.0},
            cross_rps_delta={0.0: 0.0},
            baseline_sd=50.0,
        )


def _region_decision_kwargs(
    candidates=None,
    cross_ll=None,
    ci_high=None,
    rps=None,
    intl=None,
    within=None,
    events=None,
    ece=None,
):
    """Assemble plausible ``decide_region_feature`` inputs for tests.

    Args:
        candidates: Candidate names (default two passing candidates).
        cross_ll: Optional candidate -> cross log loss override.
        ci_high: Optional candidate -> bootstrap ci95_high override.
        rps: Optional candidate -> cross RPS delta override.
        intl: Optional candidate -> international delta override.
        within: Optional candidate -> within delta override.
        events: Optional candidate -> event delta mapping override.
        ece: Optional config -> cross ECE override.

    Returns:
        A kwargs dict for ``region_splits.decide_region_feature``.

    Raises:
        Nothing.
    """
    names = list(candidates) if candidates is not None else ["c1", "c2"]
    cross_map = (
        dict(cross_ll)
        if cross_ll is not None
        else {"c1": 0.91, "c2": 0.92}
    )
    ci_map = (
        dict(ci_high)
        if ci_high is not None
        else {name: -0.01 for name in names}
    )
    rps_map = (
        dict(rps)
        if rps is not None
        else {name: -0.001 for name in names}
    )
    intl_map = (
        dict(intl)
        if intl is not None
        else {name: -0.001 for name in names}
    )
    within_map = (
        dict(within)
        if within is not None
        else {name: 0.0 for name in names}
    )
    events_map = (
        dict(events)
        if events is not None
        else {name: {"London": -0.001} for name in names}
    )
    ece_map = (
        dict(ece)
        if ece is not None
        else {
            "sd50": 0.10,
            **{name: 0.09 for name in names},
        }
    )
    return {
        "candidates": names,
        "baseline_name": "sd50",
        "cross_ll": cross_map,
        "cross_ll_bootstrap": {
            name: {"ci95_high": value}
            for name, value in ci_map.items()
        },
        "cross_rps_delta": rps_map,
        "international_ll_delta": intl_map,
        "within_ll_delta": within_map,
        "event_cross_delta": events_map,
        "cross_ece": ece_map,
    }


# run_rolling_evaluation accepts an extended width and validates it.
def test_run_rolling_evaluation_extended_width():
    feature_rows, match_dates, X = _synthetic_rows()
    windows = region_splits.build_windows(
        match_dates, "2026-02-01", 7
    )
    names14 = _shared.FEATURE_NAMES + ("extra_feature",)
    X14 = np.column_stack([X, np.linspace(0.0, 1.0, len(X))])

    def feature_fn(rows):
        """Return the 14-column synthetic design matrix.

        Args:
            rows: The feature-row table.

        Returns:
            The ``(n, 14)`` matrix.

        Raises:
            Nothing.
        """
        return X14

    config = region_splits.ModelConfig(
        name="wide",
        feature_fn=feature_fn,
        feature_names=names14,
    )
    result = region_splits.run_rolling_evaluation(
        feature_rows, match_dates, windows, config
    )
    assert len(result["windows"]) > 0
    for summary in result["windows"]:
        assert summary["feature_names"] == list(names14)
        assert list(summary["coefficients"]) == list(names14)
        assert list(summary["standardizer_stds"]) == list(names14)
        assert len(summary["coefficients"]) == 14
    bad_config = region_splits.ModelConfig(
        name="bad_wide",
        feature_fn=lambda rows: X,
        feature_names=names14,
    )
    with pytest.raises(ValueError):
        region_splits.run_rolling_evaluation(
            feature_rows, match_dates, windows, bad_config
        )


# region_side_breakdown orients cross rows per region and ignores same.
def test_region_side_breakdown_hand_computed():
    frame = pd.DataFrame(
        [
            {
                "team1_id": "e1",
                "team2_id": "a1",
                "pair_kind": "cross",
            },
            {
                "team1_id": "a1",
                "team2_id": "e1",
                "pair_kind": "cross",
            },
            {
                "team1_id": "e1",
                "team2_id": "a1",
                "pair_kind": "cross",
            },
            {
                "team1_id": "a1",
                "team2_id": "e1",
                "pair_kind": "cross",
            },
            {
                "team1_id": "e1",
                "team2_id": "e2",
                "pair_kind": "same",
            },
        ]
    )
    p_a = np.asarray([0.7, 0.4, 0.2, 0.8, 0.99])
    a_won = np.asarray([True, False, False, True, True])
    team_regions = {
        "e1": "emea",
        "e2": "emea",
        "a1": "americas",
        "a2": "americas",
        "c1": "china",
    }
    block = region_splits.region_side_breakdown(
        frame, p_a, a_won, team_regions
    )
    assert set(block) == {"americas", "china", "emea"}
    emea = block["emea"]
    assert emea["n_maps"] == 4
    assert abs(emea["mean_p"] - 0.425) <= 1e-12
    assert abs(emea["observed"] - 0.5) <= 1e-12
    assert abs(emea["gap"] - 0.075) <= 1e-12
    assert emea["calibration_slope"] is None
    americas = block["americas"]
    assert americas["n_maps"] == 4
    assert abs(americas["mean_p"] - 0.575) <= 1e-12
    assert abs(americas["observed"] - 0.5) <= 1e-12
    assert abs(americas["gap"] + 0.075) <= 1e-12
    china = block["china"]
    assert china["n_maps"] == 0
    assert china["mean_p"] is None
    assert china["observed"] is None
    assert china["gap"] is None
    assert china["binary_log_loss"] is None
    assert china["calibration_slope"] is None


# decide_region_feature implements every D7 rule branch.
def test_decide_region_feature_rule_cases():
    # (a) two pass, lower cross log loss is adopted.
    passed = region_splits.decide_region_feature(
        **_region_decision_kwargs()
    )
    assert passed["passing"] == ["c1", "c2"]
    assert passed["adopted"] == "c1"
    assert passed["reason"] == "adopted:c1"
    # (b) R1 fails when the bootstrap CI crosses zero.
    ci_fail = region_splits.decide_region_feature(
        **_region_decision_kwargs(
            ci_high={"c1": 0.001, "c2": -0.01}
        )
    )
    assert ci_fail["checks"]["c1"]["R1_cross_ci95_high_lt_0"][
        "pass"
    ] is False
    assert ci_fail["passing"] == ["c2"]
    # (c) R4 fails at within delta 0.0011.
    within_fail = region_splits.decide_region_feature(
        **_region_decision_kwargs(
            within={"c1": 0.0011, "c2": 0.0}
        )
    )
    assert within_fail["checks"]["c1"][
        "R4_within_ll_delta_le_tol"
    ]["pass"] is False
    assert within_fail["passing"] == ["c2"]
    # (d) R5 fails when one event delta is +0.0021.
    event_fail = region_splits.decide_region_feature(
        **_region_decision_kwargs(
            events={
                "c1": {"London": -0.001, "Champions": 0.0021},
                "c2": {"London": -0.001, "Champions": -0.001},
            }
        )
    )
    assert event_fail["checks"]["c1"]["R5_event_cross_le_tol"][
        "pass"
    ] is False
    assert event_fail["passing"] == ["c2"]
    # (e) R6 fails when the candidate ECE is higher than baseline.
    ece_fail = region_splits.decide_region_feature(
        **_region_decision_kwargs(
            ece={"sd50": 0.10, "c1": 0.11, "c2": 0.09}
        )
    )
    assert ece_fail["checks"]["c1"][
        "R6_cross_ece_le_baseline"
    ]["pass"] is False
    assert ece_fail["passing"] == ["c2"]
    # (f) an exact tie goes to the earlier candidate.
    tied = region_splits.decide_region_feature(
        **_region_decision_kwargs(
            cross_ll={"c1": 0.92, "c2": 0.92}
        )
    )
    assert tied["adopted"] == "c1"
    # (g) no candidate passes.
    none_pass = region_splits.decide_region_feature(
        **_region_decision_kwargs(
            ci_high={"c1": 0.01, "c2": 0.02}
        )
    )
    assert none_pass["adopted"] is None
    assert none_pass["passing"] == []
    assert none_pass["reason"] == "no_candidate_passed"
    # (h) a None value fails its check.
    none_value = region_splits.decide_region_feature(
        **_region_decision_kwargs(
            rps={"c1": None, "c2": -0.001}
        )
    )
    assert none_value["checks"]["c1"][
        "R2_cross_rps_delta_le_0"
    ]["pass"] is False
    assert none_value["passing"] == ["c2"]
    # (i) empty candidates or baseline among candidates raises.
    with pytest.raises(ValueError):
        region_splits.decide_region_feature(
            **_region_decision_kwargs(candidates=[])
        )
    with pytest.raises(ValueError):
        region_splits.decide_region_feature(
            **_region_decision_kwargs(
                candidates=["c1", "sd50"],
                cross_ll={"c1": 0.91, "sd50": 0.95},
                ci_high={"c1": -0.01, "sd50": -0.01},
                rps={"c1": -0.001, "sd50": -0.001},
                intl={"c1": -0.001, "sd50": -0.001},
                within={"c1": 0.0, "sd50": 0.0},
                events={
                    "c1": {"London": -0.001},
                    "sd50": {"London": -0.001},
                },
                ece={"sd50": 0.10, "c1": 0.09},
            )
        )


# decide_region_feature supports the M48b cross-or-all R1 variant.
def test_decide_region_feature_cross_or_all_r1():
    base = _region_decision_kwargs(
        ci_high={"c1": 0.001, "c2": 0.001}
    )
    # (a) cross CI positive, all CI negative, cross delta <= 0 passes.
    kwargs_a = dict(base)
    kwargs_a["all_ll_bootstrap"] = {
        "c1": {"ci95_high": -0.0005},
        "c2": {"ci95_high": -0.0005},
    }
    kwargs_a["cross_ll_delta"] = {"c1": -0.002, "c2": -0.002}
    res_a = region_splits.decide_region_feature(**kwargs_a)
    check_a = res_a["checks"]["c1"][
        "R1_cross_or_all_ci95_high_lt_0"
    ]
    assert check_a["pass"] is True
    assert check_a["value"] == {
        "cross_ci95_high": 0.001,
        "all_ci95_high": -0.0005,
        "cross_delta": -0.002,
    }
    assert "R1_cross_ci95_high_lt_0" not in res_a["checks"]["c1"]
    # (b) all CI negative but cross delta positive fails.
    kwargs_b = dict(base)
    kwargs_b["all_ll_bootstrap"] = {
        "c1": {"ci95_high": -0.0005},
        "c2": {"ci95_high": -0.0005},
    }
    kwargs_b["cross_ll_delta"] = {"c1": 0.0001, "c2": 0.0001}
    res_b = region_splits.decide_region_feature(**kwargs_b)
    assert res_b["checks"]["c1"][
        "R1_cross_or_all_ci95_high_lt_0"
    ]["pass"] is False
    assert res_b["passing"] == []
    # (c) defaults keep the old R1 key and unchanged fixture results.
    defaults = region_splits.decide_region_feature(
        **_region_decision_kwargs()
    )
    assert defaults["adopted"] == "c1"
    assert defaults["passing"] == ["c1", "c2"]
    assert (
        "R1_cross_or_all_ci95_high_lt_0"
        not in defaults["checks"]["c1"]
    )
    assert defaults["checks"]["c1"][
        "R1_cross_ci95_high_lt_0"
    ] == {"value": -0.01, "pass": True}
    # (d) with both kwargs the new key is present, old key absent.
    assert "R1_cross_or_all_ci95_high_lt_0" in res_a["checks"]["c1"]
    assert "R1_cross_ci95_high_lt_0" not in res_a["checks"]["c1"]
    # (e) None all-CI and cross CI >= 0 fails that branch.
    kwargs_e = _region_decision_kwargs(
        ci_high={"c1": 0.01, "c2": -0.01}
    )
    kwargs_e["all_ll_bootstrap"] = {
        "c1": {"ci95_high": None},
        "c2": {"ci95_high": -0.001},
    }
    kwargs_e["cross_ll_delta"] = {"c1": -0.002, "c2": -0.002}
    res_e = region_splits.decide_region_feature(**kwargs_e)
    assert res_e["checks"]["c1"][
        "R1_cross_or_all_ci95_high_lt_0"
    ]["pass"] is False
    assert res_e["checks"]["c2"][
        "R1_cross_or_all_ci95_high_lt_0"
    ]["pass"] is True
    # (f) providing only one of the two kwargs raises ValueError.
    only_all = dict(base)
    only_all["all_ll_bootstrap"] = {
        "c1": {"ci95_high": -0.001},
        "c2": {"ci95_high": -0.001},
    }
    with pytest.raises(ValueError):
        region_splits.decide_region_feature(**only_all)
    only_delta = dict(base)
    only_delta["cross_ll_delta"] = {"c1": -0.001, "c2": -0.001}
    with pytest.raises(ValueError):
        region_splits.decide_region_feature(**only_delta)


# decide_region_feature marks an empty R5 event mapping vacuous.
def test_decide_region_feature_r5_vacuous():
    res = region_splits.decide_region_feature(
        **_region_decision_kwargs(
            events={
                "c1": {},
                "c2": {"London": -0.001},
            }
        )
    )
    v1 = res["checks"]["c1"]["R5_event_cross_le_tol"]
    assert v1 == {"value": {}, "pass": True, "vacuous": True}
    v2 = res["checks"]["c2"]["R5_event_cross_le_tol"]
    assert v2["pass"] is True
    assert v2["value"] == {"London": -0.001}
    assert "vacuous" not in v2


def test_fit_window_half_life_none_matches_plain_call():
    # With half_life_days=None the kwargs must leave the WindowFit
    # identical to a call without them.
    feature_rows, match_dates, X = _synthetic_rows()
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    ids = feature_rows["match_id"].to_numpy()
    mask = np.ones(len(feature_rows), dtype=bool)
    plain = region_splits.fit_window(
        X, y, ids, mask, match_dates, 1.0
    )
    with_dates = region_splits.fit_window(
        X,
        y,
        ids,
        mask,
        match_dates,
        1.0,
        row_dates=feature_rows["date"],
        half_life_days=None,
    )
    assert ordinal_logit.to_dict(with_dates.model) == (
        ordinal_logit.to_dict(plain.model)
    )
    assert with_dates.temperature == plain.temperature


def test_fit_window_decay_weights_use_own_training_max(
    monkeypatch,
):
    # Every weighted fit (final and each fold) computes its ref_date
    # from its own training subset; a validation-only future date in
    # row_dates outside train_mask cannot influence the weights.
    feature_rows, match_dates, X = _synthetic_rows()
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    ids = feature_rows["match_id"].to_numpy()
    mask = np.ones(len(feature_rows), dtype=bool)
    n_train_matches = 60
    keep_ids = set(
        match_dates["match_id"].iloc[:n_train_matches]
    )
    mask = feature_rows["match_id"].isin(keep_ids).to_numpy()
    train_dates = feature_rows["date"].to_numpy().copy()
    train_dates[~mask] = "2030-01-01"
    original = _shared.decay_weights
    calls = []

    def spy(dates, ref_date, half_life):
        """Record the decay call and delegate to the real helper.

        Args:
            dates: The per-row dates passed by fit_window.
            ref_date: The reference date passed by fit_window.
            half_life: The half-life passed by fit_window.

        Returns:
            The real ``models._shared.decay_weights`` result.

        Raises:
            Nothing (the real helper's errors propagate).
        """
        calls.append((list(dates), ref_date, half_life))
        return original(dates, ref_date, half_life)

    monkeypatch.setattr(_shared, "decay_weights", spy)
    weighted = region_splits.fit_window(
        X,
        y,
        ids,
        mask,
        match_dates[
            match_dates["match_id"].isin(keep_ids)
        ].reset_index(drop=True),
        1.0,
        row_dates=train_dates,
        half_life_days=90.0,
    )
    assert len(calls) >= 2
    expected_max = pd.Timestamp(
        asof.parse_date_column(
            pd.Series(feature_rows.loc[mask, "date"])
        ).max()
    )
    assert calls[0][1] == expected_max
    for dates, ref_date, half_life in calls:
        assert half_life == 90.0
        assert ref_date <= expected_max
        assert len(dates) > 0
    # Out-of-mask 2030 dates never enter any weighted fit's dates.
    for dates, _ref_date, _half_life in calls:
        assert "2030-01-01" not in dates
    # A second call with those out-of-mask dates untouched gives the
    # same fitted model and temperature.
    clean_dates = feature_rows["date"].to_numpy()
    clean = region_splits.fit_window(
        X,
        y,
        ids,
        mask,
        match_dates[
            match_dates["match_id"].isin(keep_ids)
        ].reset_index(drop=True),
        1.0,
        row_dates=clean_dates,
        half_life_days=90.0,
    )
    assert ordinal_logit.to_dict(weighted.model) == (
        ordinal_logit.to_dict(clean.model)
    )
    assert weighted.temperature == clean.temperature


def test_fit_window_half_life_requires_aligned_row_dates():
    # row_dates missing or misaligned is a ValueError when weighting.
    feature_rows, match_dates, X = _synthetic_rows(
        n_matches=40, maps_per_match=2, seed=1
    )
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    ids = feature_rows["match_id"].to_numpy()
    mask = np.ones(len(feature_rows), dtype=bool)
    with pytest.raises(ValueError, match="row_dates is required"):
        region_splits.fit_window(
            X,
            y,
            ids,
            mask,
            match_dates,
            1.0,
            half_life_days=90.0,
        )
    with pytest.raises(ValueError, match="row_dates must be"):
        region_splits.fit_window(
            X,
            y,
            ids,
            mask,
            match_dates,
            1.0,
            row_dates=["2026-01-01"],
            half_life_days=90.0,
        )


def test_run_rolling_evaluation_half_life_none_identical():
    # Configs with half_life_days=None and the default field produce
    # identical predictions and window summaries.
    feature_rows, match_dates, X = _synthetic_rows(
        n_matches=60, maps_per_match=2, seed=2
    )
    windows = region_splits.build_windows(
        match_dates, "2026-02-20", 14
    )

    def feature_fn(rows):
        """Return the fixture design matrix unchanged.

        Args:
            rows: The feature-row table (unused shape check).

        Returns:
            The synthetic ``(n, 13)`` design matrix.

        Raises:
            Nothing.
        """
        return X

    plain = region_splits.ModelConfig(
        name="plain", feature_fn=feature_fn
    )
    explicit = region_splits.ModelConfig(
        name="explicit",
        feature_fn=feature_fn,
        half_life_days=None,
    )
    first = region_splits.run_rolling_evaluation(
        feature_rows, match_dates, windows, plain, X=X
    )
    second = region_splits.run_rolling_evaluation(
        feature_rows, match_dates, windows, explicit, X=X
    )
    pd.testing.assert_frame_equal(
        first["predictions"], second["predictions"]
    )
    for key in first["windows"][0]:
        if key == "fit_seconds":
            continue
        assert [
            window[key] for window in first["windows"]
        ] == [window[key] for window in second["windows"]]


def test_run_rolling_evaluation_half_life_applies_weights():
    # A finite half_life_days reaches fit_window through the config and
    # changes at least one fitted coefficient (smoke check the option
    # is wired).
    feature_rows, match_dates, X = _synthetic_rows(
        n_matches=60, maps_per_match=2, seed=2
    )
    windows = region_splits.build_windows(
        match_dates, "2026-02-20", 14
    )
    config = region_splits.ModelConfig(
        name="weighted",
        feature_fn=lambda rows: X,
        half_life_days=90.0,
    )
    weighted = region_splits.run_rolling_evaluation(
        feature_rows, match_dates, windows, config, X=X
    )
    plain = region_splits.run_rolling_evaluation(
        feature_rows,
        match_dates,
        windows,
        region_splits.ModelConfig(
            name="plain", feature_fn=lambda rows: X
        ),
        X=X,
    )
    assert weighted["windows"][0]["coefficients"] != (
        plain["windows"][0]["coefficients"]
    )
