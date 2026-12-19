"""Tests for drivers.evaluate_full_retrain (M50b)."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivers import evaluate_full_retrain as driver
from drivers import evaluate_region_splits as region_driver
from evaluation import region_splits
from models import _shared, binary_logit, multinomial_logit
from tests.test_region_splits import _synthetic_rows
from utils import asof

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_windows(n_matches: int = 45, maps_per_match: int = 2):
    """Build synthetic rows, match dates, X and weekly windows.

    Args:
        n_matches: Number of synthetic matches.
        maps_per_match: Number of map rows per match.

    Returns:
        A ``(feature_rows, match_dates, X, windows)`` 4-tuple with
        windows starting at ``2026-02-01`` and weekly.

    Raises:
        ValueError: If the synthetic generator or window builder
            rejects its inputs (propagated).
    """
    feature_rows, match_dates, X = _synthetic_rows(
        n_matches=n_matches, maps_per_match=maps_per_match, seed=3
    )
    windows = region_splits.build_windows(
        match_dates, "2026-02-01", 7
    )
    return feature_rows, match_dates, X, windows


def _train_eval_masks(feature_rows, window):
    """Reproduce the M49 window masks for one synthetic window.

    Args:
        feature_rows: The feature-row table.
        window: One ``region_splits.EvalWindow``.

    Returns:
        A ``(train_mask, eval_mask)`` pair of boolean numpy arrays.

    Raises:
        Nothing.
    """
    parsed = asof.parse_date_column(feature_rows["date"])
    is_played = feature_rows["is_played"].to_numpy(dtype=bool)
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    train_mask = (
        is_played
        & (parsed < window.start).to_numpy()
        & (y >= 0)
    )
    eval_mask = (
        (parsed >= window.start) & (parsed < window.end)
    ).to_numpy()
    return train_mask, eval_mask


def _assert_finite_or_none(value, path="root"):
    """Assert every float in a nested JSON value is finite or None.

    Args:
        value: The nested value to inspect.
        path: The dotted-ish path used in failure messages.

    Returns:
        Nothing.

    Raises:
        AssertionError: If a float is NaN/inf, or an unexpected
            non-JSON type is encountered.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        assert math.isfinite(value), f"non-finite float at {path}"
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite_or_none(item, f"{path}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite_or_none(item, f"{path}[{index}]")
        return
    raise AssertionError(
        f"unexpected JSON value type {type(value)!r} at {path}"
    )


def _delta(point=0.0, low=-1.0, high=1.0):
    """Build a hand-made bootstrap delta dict.

    Args:
        point: The point delta.
        low: The 2.5th percentile.
        high: The 97.5th percentile.

    Returns:
        A dict with the ``paired_bootstrap_delta`` keys.

    Raises:
        Nothing.
    """
    return {
        "point": point,
        "mean": point,
        "ci95_low": low,
        "ci95_high": high,
        "p_delta_lt_0": 0.5,
    }


def _part_a_boot(
    t_high=0.5,
    mn_high=0.5,
    mn_rps_point=0.01,
    mn_cross_point=0.01,
    bin_point=0.0,
):
    """Build a hand-made Part A bootstrap mapping for decisions.

    Args:
        t_high: ``ordinal_minus_temperature`` all log-loss CI high.
        mn_high: ``multinomial_minus_temperature`` all CI high.
        mn_rps_point: Multinomial minus temperature RPS point delta
            on every subset.
        mn_cross_point: Multinomial minus temperature cross log-loss
            point delta.
        bin_point: Binary minus ordinal binary log-loss point delta.

    Returns:
        A nested dict matching the Part A bootstrap shape.

    Raises:
        Nothing.
    """
    subsets = (
        "all",
        "within_region",
        "cross_region",
        "international",
    )
    block: dict = {}
    ordinal_t = {}
    multinomial_t = {}
    for subset in subsets:
        ordinal_t[subset] = {
            "map_log_loss": _delta(high=t_high),
            "map_rps": _delta(),
            "map_binary_log_loss": _delta(),
        }
        multinomial_t[subset] = {
            "map_log_loss": _delta(
                point=mn_cross_point
                if subset == "cross_region"
                else 0.0,
                high=mn_high if subset == "all" else 0.5,
            ),
            "map_rps": _delta(point=mn_rps_point),
            "map_binary_log_loss": _delta(),
        }
    block["ordinal_minus_temperature"] = ordinal_t
    block["multinomial_minus_temperature"] = multinomial_t
    block["binary_minus_temperature"] = {
        subset: {"map_binary_log_loss": _delta()}
        for subset in subsets
    }
    block["binary_minus_ordinal"] = {
        subset: {
            "map_binary_log_loss": _delta(point=bin_point)
        }
        for subset in subsets
    }
    return block


def _part_b_boot(world_v1_low=-0.5, world_v1_high=0.5):
    """Build a hand-made Part B bootstrap mapping for decisions.

    Args:
        world_v1_low: ``world2026_minus_v1`` map_log_loss CI low.
        world_v1_high: ``world2026_minus_v1`` map_log_loss CI high.

    Returns:
        A nested dict matching the Part B bootstrap shape.

    Raises:
        Nothing.
    """
    return {
        "temperature": {
            "v2_minus_v1": {
                "map_log_loss": _delta(low=-0.5, high=0.5)
            },
            "world2026_minus_v1": {
                "map_log_loss": _delta(
                    low=world_v1_low, high=world_v1_high
                )
            },
            "world2026_minus_v2": {
                "map_log_loss": _delta(low=-0.5, high=0.5)
            },
        }
    }


def _part_a_metrics(binary_acc=0.5, ordinal_acc=0.5):
    """Build hand-made Part A map metrics for decisions.

    Args:
        binary_acc: Binary arm ``all`` binary accuracy.
        ordinal_acc: Ordinal arm ``all`` binary accuracy.

    Returns:
        A dict arm -> subset -> metric dict.

    Raises:
        Nothing.
    """
    return {
        "binary": {
            "all": {"binary_accuracy": binary_acc},
        },
        "ordinal": {
            "all": {"binary_accuracy": ordinal_acc},
        },
    }


def _real_scopes_available() -> bool:
    """Report whether v1, v2 and world2026 tables exist on disk.

    Args:
        Nothing.

    Returns:
        ``True`` when all three scope directories contain
        ``matches.parquet`` under the repository root, else ``False``.

    Raises:
        Nothing.
    """
    return all(
        (_REPO_ROOT / "data" / version / "matches.parquet").exists()
        for version in ("v1", "v2", "world2026")
    )


def _stub_scope() -> dict:
    """Build a tiny synthetic ``load_scope`` result for stub runs.

    Args:
        Nothing.

    Returns:
        A dict with matches_df, maps_df, pms_df, feature_rows,
        series_rows, team_regions, config and X for 36 synthetic
        EMEA 2026 matches (24 before 2026-04-13 and 12 eval matches
        in four weekly windows).

    Raises:
        Nothing.
    """
    n_pre = 24
    pre_dates = pd.date_range("2026-03-01", periods=n_pre, freq="D")
    eval_dates = pd.to_datetime(
        [
            "2026-04-14",
            "2026-04-15",
            "2026-04-16",
            "2026-04-21",
            "2026-04-22",
            "2026-04-23",
            "2026-04-28",
            "2026-04-29",
            "2026-04-30",
            "2026-05-05",
            "2026-05-06",
            "2026-05-07",
        ]
    )
    dates = list(pre_dates) + list(eval_dates)
    feature_rows = []
    match_rows = []
    series_rows = []
    X_rows = []
    rng = np.random.default_rng(5)
    row_index = 0
    for match_i, date in enumerate(dates):
        match_id = f"s{match_i:03d}"
        date_text = date.strftime("%Y-%m-%d")
        match_rows.append(
            {"match_id": match_id, "date": date_text}
        )
        team1 = f"t{match_i % 4}"
        team2 = f"t{(match_i + 1) % 4}"
        series_rows.append(
            {
                "match_id": match_id,
                "date": date_text,
                "best_of": 3,
                "true_index": 0,
                "event_name": "VCT 2026: EMEA Stage 1",
                "event_kind": "league",
                "pair_kind": "same",
            }
        )
        for map_index in range(3):
            outcome = (match_i * 3 + map_index) % 4
            feature_rows.append(
                {
                    "match_id": match_id,
                    "map_index": map_index,
                    "date": date_text,
                    "team1_id": team1,
                    "team2_id": team2,
                    "map_name": f"Map{map_index}",
                    "outcome_ordinal": outcome,
                    "is_played": True,
                    "event_name": "VCT 2026: EMEA Stage 1",
                    "event_kind": "league",
                    "pair_kind": "same",
                }
            )
            row = rng.normal(0.0, 1.0, size=13)
            row[0] = float(outcome) - 1.5 + 0.05 * map_index
            X_rows.append(row)
            row_index += 1
    feature_df = pd.DataFrame(
        feature_rows,
        columns=list(region_splits.FEATURE_ROW_COLUMNS),
    )
    matches_df = pd.DataFrame(match_rows)
    series_df = pd.DataFrame(
        series_rows,
        columns=list(region_splits.SERIES_ROW_COLUMNS),
    )
    X = np.asarray(X_rows, dtype=float)

    def stub_feature_fn(rows):
        """Return the prebuilt synthetic design matrix.

        Args:
            rows: The feature-row table (unused).

        Returns:
            The ``(n, 13)`` float design matrix.

        Raises:
            Nothing.
        """
        return X

    config = region_splits.ModelConfig(
        name=_shared.ADOPTED_MODEL_FORM,
        feature_fn=stub_feature_fn,
        l2_lambda=1.0,
        feature_names=None,
    )
    return {
        "matches_df": matches_df,
        "maps_df": pd.DataFrame(),
        "pms_df": pd.DataFrame(),
        "feature_rows": feature_df,
        "series_rows": series_df,
        "team_regions": {},
        "config": config,
        "X": X,
    }


# Alternative arm probability layout: binary placeholder is exact.
def test_alternative_arm_binary_layout():
    feature_rows, match_dates, X, windows = _synthetic_windows()
    run = region_splits.run_rolling_alternative_arm(
        feature_rows, match_dates, windows[:1], X, "binary"
    )
    preds = run["predictions"]
    assert len(preds) > 0
    for col_a in ("ord_p0", "ord_p1", "ord_p2", "ord_p3"):
        assert np.array_equal(
            preds[col_a].to_numpy(), preds["tmp_p" + col_a[-1]].to_numpy()
        )
    assert np.all(preds["tmp_p1"].to_numpy() == 0.0)
    assert np.all(preds["tmp_p3"].to_numpy() == 0.0)
    assert np.allclose(
        preds["tmp_p0"].to_numpy() + preds["tmp_p2"].to_numpy(),
        1.0,
        rtol=0.0,
        atol=1e-15,
    )
    p_a = preds["tmp_p0"].to_numpy()
    assert np.all((p_a > 0.0) & (p_a < 1.0))


# Multinomial arm equals a direct multinomial_logit fit per window.
def test_alternative_arm_multinomial_matches_direct_fit():
    feature_rows, match_dates, X, windows = _synthetic_windows()
    window = windows[0]
    run = region_splits.run_rolling_alternative_arm(
        feature_rows, match_dates, [window], X, "multinomial"
    )
    train_mask, eval_mask = _train_eval_masks(
        feature_rows, window
    )
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    model = multinomial_logit.fit(
        X[train_mask], y[train_mask], l2_lambda=1.0
    )
    preds = run["predictions"]
    assert len(preds) == int(eval_mask.sum())
    positions = np.flatnonzero(eval_mask)
    for local_i, row_i in enumerate(positions):
        expected = multinomial_logit.predict_proba(
            X[row_i], model
        )
        got = preds.iloc[local_i]
        for j in range(4):
            assert got[f"tmp_p{j}"] == float(expected[j])
            assert got[f"ord_p{j}"] == float(expected[j])


# Binary arm orientation matches binary_logit.fit(y <= 1) p(A).
def test_alternative_arm_binary_orientation():
    feature_rows, match_dates, X, windows = _synthetic_windows()
    window = windows[0]
    run = region_splits.run_rolling_alternative_arm(
        feature_rows, match_dates, [window], X, "binary"
    )
    train_mask, eval_mask = _train_eval_masks(
        feature_rows, window
    )
    y = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    model = binary_logit.fit(
        X[train_mask],
        (y[train_mask] <= 1).astype(int),
        l2_lambda=1.0,
    )
    preds = run["predictions"]
    positions = np.flatnonzero(eval_mask)
    for local_i, row_i in enumerate(positions):
        p_a = binary_logit.predict_proba(X[row_i], model)[0]
        assert preds.iloc[local_i]["tmp_p0"] == float(p_a)


# Window train/eval counts match run_rolling_evaluation exactly.
def test_alternative_arm_train_counts_match_rolling_evaluation():
    feature_rows, match_dates, X, windows = _synthetic_windows()
    config = region_splits.ModelConfig(
        name="stub",
        feature_fn=lambda rows: X,
        l2_lambda=1.0,
        feature_names=None,
    )
    rolling = region_splits.run_rolling_evaluation(
        feature_rows, match_dates, windows, config, X=X
    )
    for arm in region_splits.ALTERNATIVE_ARMS:
        run = region_splits.run_rolling_alternative_arm(
            feature_rows, match_dates, windows, X, arm
        )
        assert len(run["windows"]) == len(rolling["windows"])
        for alt, base in zip(
            run["windows"], rolling["windows"]
        ):
            assert alt["n_train_maps"] == base["n_train_maps"]
            assert alt["n_eval_maps"] == base["n_eval_maps"]
            assert alt["index"] == base["index"]


# Changing a last-window label leaves earlier windows identical.
def test_alternative_arm_as_of():
    feature_rows, match_dates, X, windows = _synthetic_windows()
    last_window = windows[-1]
    parsed = asof.parse_date_column(feature_rows["date"])
    in_last = (
        (parsed >= last_window.start)
        & (parsed < last_window.end)
    ).to_numpy()
    assert bool(in_last.any())
    last_index = int(np.flatnonzero(in_last)[0])
    modified = feature_rows.copy()
    old_value = int(
        modified.iloc[last_index]["outcome_ordinal"]
    )
    modified.iloc[last_index, modified.columns.get_loc(
        "outcome_ordinal"
    )] = (old_value + 1) % 4
    last_window_index = windows[-1].index
    for arm in region_splits.ALTERNATIVE_ARMS:
        base_run = region_splits.run_rolling_alternative_arm(
            feature_rows, match_dates, windows, X, arm
        )
        mod_run = region_splits.run_rolling_alternative_arm(
            modified, match_dates, windows, X, arm
        )
        base_preds = base_run["predictions"]
        mod_preds = mod_run["predictions"]
        earlier = base_preds["window_index"] != last_window_index
        assert earlier.any()
        prob_cols = [
            f"ord_p{i}" for i in range(4)
        ] + [f"tmp_p{i}" for i in range(4)]
        assert np.array_equal(
            base_preds.loc[earlier, prob_cols].to_numpy(),
            mod_preds.loc[earlier, prob_cols].to_numpy(),
        )


# Unknown arm and bad X shape raise ValueError.
def test_alternative_arm_rejects_unknown_arm_and_bad_shape():
    feature_rows, match_dates, X, windows = _synthetic_windows()
    with pytest.raises(ValueError):
        region_splits.run_rolling_alternative_arm(
            feature_rows, match_dates, windows, X, "ordinal"
        )
    with pytest.raises(ValueError):
        region_splits.run_rolling_alternative_arm(
            feature_rows, match_dates, windows, X[:, :5], "binary"
        )


# evaluate_config with X gives identical probabilities to without X.
def test_evaluate_config_x_passthrough_identical():
    feature_rows, match_dates, X, windows = _synthetic_windows()
    series_rows = pd.DataFrame(
        columns=list(region_splits.SERIES_ROW_COLUMNS)
    )
    config = region_splits.ModelConfig(
        name="stub",
        feature_fn=lambda rows: X,
        l2_lambda=1.0,
        feature_names=None,
    )
    base = region_driver.evaluate_config(
        config,
        feature_rows,
        series_rows,
        match_dates,
        windows[:2],
        False,
    )
    with_x = region_driver.evaluate_config(
        config,
        feature_rows,
        series_rows,
        match_dates,
        windows[:2],
        False,
        X=X,
    )
    prob_cols = [
        f"ord_p{i}" for i in range(4)
    ] + [f"tmp_p{i}" for i in range(4)]
    assert np.array_equal(
        base["_merged"][prob_cols].to_numpy(),
        with_x["_merged"][prob_cols].to_numpy(),
    )
    assert with_x["feature_seconds"] == 0.0
    assert base["feature_seconds"] >= 0.0


# Common start is the first grid date all scopes have min_train history.
def test_common_start_date_rule():
    v1_dates = pd.date_range("2026-03-01", periods=24, freq="D")
    v2_dates = pd.to_datetime(
        list(pd.date_range("2026-04-01", periods=12, freq="D"))
        + list(pd.date_range("2026-04-14", periods=6, freq="D"))
        + list(pd.date_range("2026-04-21", periods=6, freq="D"))
    )
    tables = {
        "v1": pd.DataFrame(
            {"date": v1_dates.strftime("%Y-%m-%d")}
        ),
        "v2": pd.DataFrame(
            {"date": v2_dates.strftime("%Y-%m-%d")}
        ),
        "world2026": pd.DataFrame(
            {"date": v2_dates.strftime("%Y-%m-%d")}
        ),
    }
    assert driver.common_start_date(
        tables, "2026-04-13", 7, 20
    ) == "2026-04-27"
    early_tables = {
        "v1": tables["v1"],
        "v2": tables["v1"],
        "world2026": tables["v1"],
    }
    assert driver.common_start_date(
        early_tables, "2026-04-13", 7, 20
    ) == "2026-04-13"


# Common eval keys filter EMEA/date/played and verify outcomes.
def test_common_eval_keys_filters_and_checks():
    rows = [
        {
            "match_id": "m1",
            "map_index": 0,
            "date": "2026-04-27",
            "is_played": True,
            "outcome_ordinal": 1,
            "event_name": "VCT 2026: EMEA Stage 1",
        },
        {
            "match_id": "m1",
            "map_index": 1,
            "date": "2026-04-27",
            "is_played": True,
            "outcome_ordinal": 3,
            "event_name": "VCT 2026: EMEA Stage 1",
        },
        {
            "match_id": "m2",
            "map_index": 0,
            "date": "2026-04-26",
            "is_played": True,
            "outcome_ordinal": 0,
            "event_name": "VCT 2026: EMEA Stage 1",
        },
        {
            "match_id": "m3",
            "map_index": 0,
            "date": "2026-04-28",
            "is_played": True,
            "outcome_ordinal": 0,
            "event_name": "VCT 2026: Americas Stage 1",
        },
        {
            "match_id": "m4",
            "map_index": 0,
            "date": "2026-04-28",
            "is_played": True,
            "outcome_ordinal": 2,
            "event_name": "VCT 2026: EMEA Stage 2",
        },
        {
            "match_id": "m5",
            "map_index": 0,
            "date": "2026-04-28",
            "is_played": False,
            "outcome_ordinal": -1,
            "event_name": "VCT 2026: EMEA Stage 2",
        },
    ]
    frame = pd.DataFrame(rows)
    extra = pd.DataFrame(
        [
            {
                "match_id": "m4",
                "map_index": 0,
                "date": "2026-04-28",
                "is_played": True,
                "outcome_ordinal": 2,
                "event_name": "VCT 2026: EMEA Stage 2",
            }
        ]
    )
    only_first = pd.DataFrame([rows[0]])
    result = driver.common_eval_keys(
        {"v1": frame, "v2": frame, "world2026": frame},
        "2026-04-27",
    )
    assert result["match_id"].tolist() == ["m1", "m1", "m4"]
    assert result["map_index"].tolist() == [0, 1, 0]
    assert result["outcome_ordinal"].tolist() == [1, 3, 2]
    assert list(result.columns) == [
        "match_id",
        "map_index",
        "outcome_ordinal",
        "date",
    ]
    intersection = driver.common_eval_keys(
        {
            "v1": frame,
            "v2": frame,
            "world2026": extra,
        },
        "2026-04-27",
    )
    assert intersection["match_id"].tolist() == ["m4"]
    mismatch = frame.copy()
    mismatch.loc[
        mismatch["match_id"] == "m1", "outcome_ordinal"
    ] = 0
    with pytest.raises(ValueError):
        driver.common_eval_keys(
            {"v1": frame, "v2": mismatch, "world2026": frame},
            "2026-04-27",
        )
    with pytest.raises(ValueError):
        driver.common_eval_keys(
            {"v1": only_first, "v2": extra},
            "2026-04-27",
        )


# binary_row_losses equals map_row_losses binary loss exactly.
def test_binary_row_losses_match_map_row_losses():
    rng = np.random.default_rng(7)
    probs = rng.dirichlet([1.0, 1.0, 1.0, 1.0], size=40)
    y = rng.integers(0, 4, size=40)
    expected = region_splits.map_row_losses(probs, y)[
        "map_binary_log_loss"
    ]
    got = driver.binary_row_losses(
        probs[:, 0] + probs[:, 1], y
    )
    assert np.array_equal(got, expected)


# _score_arm nulls the binary arm's four-way metrics.
def test_score_arm_binary_nulls_four_way_metrics():
    merged = pd.DataFrame(
        [
            {
                "match_id": f"m{i}",
                "map_index": 0,
                "outcome_ordinal": i % 4,
                "event_kind": "league" if i % 2 else "international",
                "pair_kind": "same",
                "event_name": "VCT 2026: EMEA Stage 1",
                "ord_p0": 0.7,
                "ord_p1": 0.1,
                "ord_p2": 0.1,
                "ord_p3": 0.1,
                "tmp_p0": 0.6,
                "tmp_p1": 0.0,
                "tmp_p2": 0.4,
                "tmp_p3": 0.0,
            }
            for i in range(8)
        ]
    )
    scored = driver._score_arm(merged, "binary")
    for subset in region_splits.SUBSETS:
        assert scored[subset]["rps"] is None
        assert scored[subset]["log_loss"] is None
    for subset in ("all", "within_region", "international"):
        assert scored[subset]["binary_log_loss"] is not None
    assert scored["cross_region"]["binary_log_loss"] is None
    four_way = driver._score_arm(merged, "ordinal")
    assert four_way["all"]["rps"] is not None
    assert four_way["all"]["log_loss"] is not None


# Decision rules fire individually and never change the model form.
def test_decision_block_rules():
    cases = [
        (
            "T",
            {"t_high": -0.1},
            _part_b_boot(),
            "temperature_layer_questioned",
        ),
        (
            "MN",
            {
                "mn_high": -0.1,
                "mn_rps_point": 0.0,
                "mn_cross_point": 0.0,
            },
            _part_b_boot(),
            "multinomial_beats_ordinal",
        ),
        (
            "BIN",
            {"bin_point": -0.1},
            _part_b_boot(),
            "granularity_costs",
        ),
        (
            "SCOPE",
            {},
            _part_b_boot(0.1, 0.2),
            "all_region_hurts_emea",
        ),
    ]
    for _rule, kwargs, boot_b, expected_flag in cases:
        result = driver.decision_block(
            _part_a_boot(**kwargs),
            _part_a_metrics(),
            boot_b,
        )
        assert result["flags"] == [expected_flag], _rule
        final = result["final_model_form"]
        assert final["changed"] is False
        assert final["model_form"] == "m48_sep_wide"
        assert final["user_decision_needed"] is True
        assert len(final["feature_names"]) == 14
        assert final["training_scope"] == "world2026"
    acc_result = driver.decision_block(
        _part_a_boot(),
        _part_a_metrics(binary_acc=0.6, ordinal_acc=0.45),
        _part_b_boot(),
    )
    assert acc_result["flags"] == ["granularity_costs"]
    clean = driver.decision_block(
        _part_a_boot(), _part_a_metrics(), _part_b_boot()
    )
    assert clean["flags"] == []
    assert clean["final_model_form"]["changed"] is False
    assert clean["final_model_form"]["user_decision_needed"] is False
    assert clean["final_model_form"]["model_form"] == "m48_sep_wide"
    assert clean["scope_verdicts"] == {
        "v2_minus_v1": "inconclusive",
        "world2026_minus_v1": "inconclusive",
        "world2026_minus_v2": "inconclusive",
    }
    helps = driver.decision_block(
        _part_a_boot(),
        _part_a_metrics(),
        _part_b_boot(-0.4, -0.1),
    )
    assert helps["scope_verdicts"]["world2026_minus_v1"] == "helps"


# parse_args defaults and guard exits with code 2.
def test_parse_args_defaults_and_guards(tmp_path):
    args = driver.parse_args([])
    assert args.output_dir == "data"
    assert args.corpus == "world2026"
    assert args.scopes == "v1,v2,world2026"
    assert args.eval_start == "2026-04-13"
    assert args.refit_days == 7
    assert args.bootstrap_draws == 2000
    assert args.seed == 116
    assert args.max_windows is None
    assert args.no_series is False
    assert args.report_path == (
        "data/world2026/full_retrain_report.json"
    )
    assert args.dump_predictions is None
    bad_cases = [
        [
            "--output-dir",
            str(tmp_path),
            "--report-path",
            str(tmp_path / "x_model.json"),
        ],
        [
            "--output-dir",
            str(tmp_path),
            "--report-path",
            str(tmp_path / "v1" / "r.json"),
        ],
        [
            "--output-dir",
            str(tmp_path),
            "--report-path",
            str(tmp_path / "v2" / "r.json"),
        ],
        [
            "--output-dir",
            str(tmp_path),
            "--dump-predictions",
            str(tmp_path / "v1" / "dumps"),
        ],
        [
            "--output-dir",
            str(tmp_path),
            "--dump-predictions",
            str(tmp_path / "v2" / "dumps"),
        ],
        ["--scopes", "v1,v2"],
        ["--max-windows", "0"],
        ["--bootstrap-draws", "0"],
    ]
    for argv in bad_cases:
        with pytest.raises(SystemExit) as exc:
            driver.parse_args(argv)
        assert exc.value.code == 2


# End-to-end stub run writes a complete finite report under tmp_path.
def test_main_end_to_end_stub(tmp_path, monkeypatch):
    scope = _stub_scope()
    monkeypatch.setattr(
        driver, "load_scope", lambda output_dir, version: scope
    )
    report_path = tmp_path / "report.json"
    exit_code = driver.main(
        [
            "--output-dir",
            str(tmp_path),
            "--corpus",
            "world2026",
            "--scopes",
            "v1,v2,world2026",
            "--max-windows",
            "2",
            "--bootstrap-draws",
            "20",
            "--seed",
            "7",
            "--report-path",
            str(report_path),
        ]
    )
    assert exit_code == 0
    assert report_path.exists()
    report = json.loads(report_path.read_text())
    for key in (
        "meta",
        "caveats",
        "decision_rules",
        "model_form",
        "part_a",
        "part_b",
        "bootstrap",
        "parity",
        "full_fit",
        "final_model_form",
    ):
        assert key in report
    _assert_finite_or_none(report)
    assert report["part_b"]["n_common_maps"] > 0
    assert report["part_b"]["n_common_matches"] > 0
    assert report["final_model_form"]["changed"] is False
    for scope_name in ("v1", "v2", "world2026"):
        assert scope_name in report["part_b"]["scopes"]
        counts = report["part_b"]["scopes"][scope_name][
            "window_train_counts"
        ]
        assert len(counts) == 2
        for arm in (
            "temperature",
            "ordinal",
            "multinomial",
            "binary",
        ):
            assert arm in report["part_b"]["scopes"][scope_name][
                "arms"
            ]
    assert "all" in report["part_a"]["arms"]["temperature"]["map"]


# Slow real-data smoke: three windows, common start and no data change.
@pytest.mark.slow
@pytest.mark.skipif(
    not _real_scopes_available(),
    reason="v1/v2/world2026 data not present",
)
def test_main_real_data_smoke(tmp_path):
    report_path = tmp_path / "smoke_report.json"
    exit_code = driver.main(
        [
            "--max-windows",
            "3",
            "--bootstrap-draws",
            "50",
            "--report-path",
            str(report_path),
        ]
    )
    assert exit_code == 0
    assert report_path.exists()
    report = json.loads(report_path.read_text())
    for key in (
        "meta",
        "caveats",
        "decision_rules",
        "model_form",
        "part_a",
        "part_b",
        "bootstrap",
        "parity",
        "full_fit",
        "final_model_form",
    ):
        assert key in report
    _assert_finite_or_none(report)
    assert report["part_b"]["common_start"] == "2026-04-27"
    parity = report["parity"]["part_a_b_parity"]
    assert parity["max_abs_diff"] is not None
    assert parity["max_abs_diff"] <= 1e-12
    status = subprocess.run(
        ["git", "status", "--porcelain", "data/"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert status.stdout == ""
