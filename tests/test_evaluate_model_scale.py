"""Fast synthetic tests for drivers.evaluate_model_scale (task 162)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from drivers import evaluate_model_scale as driver
from evaluation import region_splits
from models import _shared
from utils import asof


def _toy_tables():
    """Build a tiny world_multi corpus covering all target periods.

    Args:
        Nothing.

    Returns:
        A five-table ``(matches, maps, labels, pms, veto)`` tuple.

    Raises:
        Nothing.
    """
    rows = []

    def add(mid, date, season, event):
        """Append one match row specification.

        Args:
            mid: Match id string.
            date: ISO date string.
            season: Integer season.
            event: Event name.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        rows.append(
            {
                "match_id": mid,
                "date": date,
                "season": int(season),
                "event_name": event,
                "team1_id": "A",
                "team2_id": "B",
                "team1_name": "A",
                "team2_name": "B",
                "region": "emea",
            }
        )

    for i in range(4):
        add(f"nk24_{i}", f"2024-02-0{i + 1}", 2024, "League 2024")
    for i in range(30):
        day = 10 + i * 7
        month = 1 + (day - 1) // 28
        dom = 1 + (day - 1) % 28
        add(
            f"nk25_{i}",
            f"2025-{month:02d}-{dom:02d}",
            2025,
            "League 2025",
        )
    for i in range(3):
        add(
            f"k25_{i}",
            f"2025-01-0{i + 2}",
            2025,
            "Kickoff 2025",
        )
    for i in range(4):
        add(f"nk26_{i}", f"2026-03-0{i + 1}", 2026, "League 2026")
    for i in range(3):
        add(
            f"k26_{i}",
            f"2026-01-2{i}",
            2026,
            "Kickoff 2026",
        )
    matches = pd.DataFrame(rows)
    maps = matches[["match_id"]].copy()
    maps["map_index"] = 0
    maps["map_name"] = "Haven"
    maps["team1_score"] = 13
    maps["team2_score"] = 8
    maps["winner"] = "A"
    labels = matches[["match_id"]].copy()
    labels["map_index"] = 0
    labels["outcome_ordinal"] = [
        i % 4 for i in range(len(labels))
    ]
    pms = pd.DataFrame(
        {
            "match_id": matches["match_id"],
            "map_index": 0,
            "player_id": "p1",
            "team_name": "A",
            "first_kills": 1,
            "first_deaths": 0,
        }
    )
    veto = matches[["match_id"]].copy()
    return matches, maps, labels, pms, veto


def _toy_world():
    """Build toy live world tables and splits for t26_live.

    Args:
        Nothing.

    Returns:
        A ``(world_tables, world_splits)`` pair.

    Raises:
        Nothing.
    """
    wm = _toy_tables()
    matches = wm[0]
    ids = ["nk26_0", "nk26_1", "nk26_2", "nk26_3"]
    world_tables = driver._filter_tables(wm, set(ids))
    splits_df = pd.DataFrame(
        {
            "match_id": ids,
            "date": [
                str(value)
                for value in matches.set_index("match_id")
                .loc[ids, "date"]
                .tolist()
            ],
            "split": ["train", "train", "test", "test"],
        }
    )
    return world_tables, splits_df


def _toy_feature_rows(matches_df, maps_df, labels_df, veto_df):
    """Build one synthetic feature row per labelled map.

    Args:
        matches_df: Matches table.
        maps_df: Maps table (unused).
        labels_df: Labels table with outcomes.
        veto_df: Veto table (unused).

    Returns:
        A ``(feature_rows, series_rows, exclusions)`` tuple.

    Raises:
        Nothing.
    """
    dates = dict(
        zip(
            matches_df["match_id"].tolist(),
            matches_df["date"].tolist(),
        )
    )
    rows = []
    for row in labels_df.itertuples(index=False):
        rows.append(
            {
                "match_id": row.match_id,
                "map_index": int(row.map_index),
                "date": dates[row.match_id],
                "team1_id": "A",
                "team2_id": "B",
                "map_name": "Haven",
                "outcome_ordinal": int(row.outcome_ordinal),
                "is_played": True,
                "event_name": "League",
                "event_kind": "league",
                "pair_kind": "same",
            }
        )
    frame = pd.DataFrame(
        rows, columns=list(region_splits.FEATURE_ROW_COLUMNS)
    )
    return frame, pd.DataFrame(), {}


def _toy_make_config(
    name,
    form,
    matches_df,
    maps_df,
    pms_df,
    *,
    initial_ratings=None,
    season_policy=None,
    half_life_days=None,
    map_scope_policy=None,
    roster_churn_policy=None,
    churn_elo_policy=None,
    player_continuity_policy=None,
):
    """Return a ModelConfig with a simple toy feature matrix.

    Args:
        name: Config name.
        form: Unused form spec.
        matches_df: Unused matches table.
        maps_df: Unused maps table.
        pms_df: Unused pms table.
        initial_ratings: Unused priors.
        season_policy: Unused policy.
        half_life_days: Unused half-life.
        map_scope_policy: Unused policy.
        roster_churn_policy: Unused policy.
        churn_elo_policy: Unused policy.
        player_continuity_policy: Unused policy.

    Returns:
        A ``ModelConfig`` with a toy feature function.

    Raises:
        Nothing.
    """

    def feature_fn(rows):
        """Build a toy design matrix.

        Args:
            rows: Feature rows.

        Returns:
            An ``(n, 13)`` float matrix.

        Raises:
            Nothing.
        """
        matrix = np.zeros(
            (len(rows), len(_shared.FEATURE_NAMES)), dtype=float
        )
        matrix[:, 0] = np.arange(len(rows), dtype=float)
        return matrix

    return region_splits.ModelConfig(
        name=name, feature_fn=feature_fn, l2_lambda=1.0
    )


def test_p_a_from_binary_loss_round_trips():
    # map_row_losses binary loss reconstructs p_A within 1e-12.
    rng = np.random.default_rng(11)
    raw = rng.random((80, 4))
    probs = raw / raw.sum(axis=1, keepdims=True)
    probs = np.clip(probs, 1e-4, 0.999)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y = np.arange(80) % 4
    losses = region_splits.map_row_losses(probs, y)
    recovered = driver.p_a_from_binary_loss(
        losses["map_binary_log_loss"], y
    )
    original = probs[:, 0] + probs[:, 1]
    assert float(np.max(np.abs(recovered - original))) <= 1e-12


def test_sharpness_summary_values():
    # Sharpness statistics match their definitions.
    p = np.array([0.5, 0.6, 0.8, 0.3])
    summary = driver.sharpness_summary(p)
    dev = np.abs(p - 0.5)
    assert summary["n_rows"] == 4
    assert summary["mean_abs_dev"] == pytest.approx(
        float(np.mean(dev))
    )
    assert summary["p50"] == pytest.approx(
        float(np.percentile(dev, 50))
    )
    assert summary["frac_gt_0_15"] == pytest.approx(0.5)
    assert summary["min_p_a"] == pytest.approx(0.3)
    assert summary["max_p_a"] == pytest.approx(0.8)
    empty = driver.sharpness_summary([])
    assert empty["n_rows"] == 0
    assert empty["mean_abs_dev"] is None


def _synthetic_calibration(flatten: bool):
    """Generate calibrated or flattened synthetic predictions.

    Args:
        flatten: When true halve the logit of the true probabilities.

    Returns:
        A ``(p_model, a_won, match_ids)`` tuple.

    Raises:
        Nothing.
    """
    rng = np.random.default_rng(1234)
    n_clusters = 300
    per_cluster = 4
    n = n_clusters * per_cluster
    eta = rng.normal(0.0, 1.1, size=n)
    p_true = 1.0 / (1.0 + np.exp(-eta))
    a_won = rng.random(n) < p_true
    if flatten:
        p_model = 1.0 / (1.0 + np.exp(-eta / 2.0))
    else:
        p_model = p_true
    match_ids = np.repeat(
        np.arange(n_clusters), per_cluster
    )
    return p_model, a_won, match_ids


def test_bootstrap_deterministic_and_ci_contains_point():
    # Bootstrap is deterministic per seed and its CI brackets the
    # point estimate.
    p, a, ids = _synthetic_calibration(flatten=False)
    first = driver.bootstrap_binary_diagnostics(
        p, a, ids, draws=120, seed=77, reference_p_a=p
    )
    second = driver.bootstrap_binary_diagnostics(
        p, a, ids, draws=120, seed=77, reference_p_a=p
    )
    assert first == second
    for key in ("slope", "ece", "sharpness"):
        summary = first[key]
        assert summary["ci95_low"] <= summary["point"]
        assert summary["point"] <= summary["ci95_high"]
    assert first["delta_slope"] is not None
    assert first["delta_sharpness"]["point"] == pytest.approx(0.0)


def test_bootstrap_calibrated_and_flat_diagnoses():
    # Calibrated synthetic data has slope CI containing 1; a flattened
    # model has slope CI low > 1 and diagnoses too_flat.
    p_cal, a_cal, ids_cal = _synthetic_calibration(
        flatten=False
    )
    cal = driver.bootstrap_binary_diagnostics(
        p_cal, a_cal, ids_cal, draws=200, seed=2026
    )
    low = cal["slope"]["ci95_low"]
    high = cal["slope"]["ci95_high"]
    assert low <= 1.0 <= high
    assert driver.diagnose(cal["slope"]) == (
        "consistent_with_calibrated"
    )
    p_flat, a_flat, ids_flat = _synthetic_calibration(
        flatten=True
    )
    flat = driver.bootstrap_binary_diagnostics(
        p_flat, a_flat, ids_flat, draws=200, seed=2026
    )
    assert flat["slope"]["ci95_low"] > 1.0
    assert driver.diagnose(flat["slope"]) == "too_flat"
    assert driver.diagnose(
        {"ci95_low": 0.5, "ci95_high": 0.9}
    ) == "over_sharp"


def test_decide_lambda_rule_table():
    # Each failed condition yields the pre-registered verdict.
    good = {
        "chosen_config": "l2_3",
        "slope_ci": {"ci95_low": 0.9, "ci95_high": 1.2},
        "sharpness_candidate": 0.2,
        "sharpness_base": 0.1,
        "transfer_t25_late": -0.001,
        "transfer_t26_live": 0.0,
    }
    assert driver.decide_lambda(**good)["verdict"] == (
        "would_adopt_on_world"
    )
    assert driver.decide_lambda(
        **{**good, "transfer_t26_live": 0.001}
    )["verdict"] == "world_multi_only"
    assert driver.decide_lambda(
        **{**good, "chosen_config": "base"}
    )["verdict"] == "BASE"
    assert driver.decide_lambda(
        **{
            **good,
            "slope_ci": {"ci95_low": 1.1, "ci95_high": 1.3},
        }
    )["verdict"] == "BASE"
    assert driver.decide_lambda(
        **{**good, "sharpness_candidate": 0.1}
    )["verdict"] == "BASE"


def test_decide_corpus_rule_table():
    # Each failed condition yields BASE; all pass yields the adopt rule.
    good = {
        "ma_minus_w_point": -0.01,
        "ma_minus_w_se": 0.004,
        "ma_slope_ci": {"ci95_low": 0.9, "ci95_high": 1.2},
        "sharpness_ma": 0.2,
        "sharpness_w": 0.1,
        "t26_live_ma_minus_w_point": -0.001,
    }
    assert driver.decide_corpus(**good)["verdict"] == (
        "would_adopt_world_multi_corpus"
    )
    failed_variants = [
        {"ma_minus_w_point": 0.01},
        {"ma_minus_w_se": 0.02},
        {"ma_slope_ci": {"ci95_low": 0.2, "ci95_high": 0.9}},
        {"sharpness_ma": 0.05},
        {"t26_live_ma_minus_w_point": 0.001},
    ]
    for change in failed_variants:
        params = dict(good)
        params.update(change)
        assert driver.decide_corpus(**params)["verdict"] == "BASE"


def test_diagnosis_headline_rule_table():
    # All 3x3 pooled/cv label pairs follow the pre-registered D9 rule:
    # pooled too_flat -> too flat; both consistent -> honestly
    # uncertain; every other pair is reported as mixed.
    labels = (
        "too_flat",
        "over_sharp",
        "consistent_with_calibrated",
    )
    for pooled in labels:
        for cv in labels:
            headline = driver.diagnosis_headline(pooled, cv)
            if pooled == "too_flat":
                assert headline == (
                    "the live model is too flat (H-T plausible)"
                )
            elif (
                pooled == "consistent_with_calibrated"
                and cv == "consistent_with_calibrated"
            ):
                assert headline == (
                    "honestly uncertain given its data"
                )
            else:
                assert headline == (
                    "mixed: live_like_pooled="
                    f"{pooled}, cv_base={cv}"
                )
    assert driver.diagnosis_headline(
        "consistent_with_calibrated", "too_flat"
    ) == (
        "mixed: live_like_pooled=consistent_with_calibrated, "
        "cv_base=too_flat"
    )


def test_build_targets_toy_invariants():
    # Targets filter K/NK correctly, keep MR inside MA, and set B/END.
    wm = _toy_tables()
    world, splits_df = _toy_world()
    targets = driver.build_targets(
        wm, world, world_splits=splits_df
    )
    assert [target["name"] for target in targets] == [
        "t25_late",
        "t25_kickoff",
        "t26_live",
        "t26_kickoff",
    ]
    by_name = {target["name"]: target for target in targets}
    late = by_name["t25_late"]
    assert late["status"] == "selectable_primary"
    assert set(late["arms"]["W"]["tables"][0]["match_id"]).issubset(
        {
            mid for mid in wm[0]["match_id"] if mid.startswith("nk25_")
        }
    )
    kick25 = by_name["t25_kickoff"]
    assert kick25["status"] == "selectable_secondary"
    w_ids = set(
        kick25["arms"]["W"]["tables"][0]["match_id"].tolist()
    )
    assert "k25_0" in w_ids
    assert not any(mid.startswith("nk25_") for mid in w_ids)
    target_dates = asof.parse_date_column(
        wm[0].loc[
            wm[0]["match_id"].isin(late["target_match_ids"]),
            "date",
        ]
    )
    assert late["boundary"] == (
        target_dates.min().normalize().strftime("%Y-%m-%d")
    )
    assert late["end"] == (
        (target_dates.max().normalize() + pd.Timedelta(days=1))
        .strftime("%Y-%m-%d")
    )
    boundary_ts = asof.parse_query_date(late["boundary"])
    for target in targets:
        mr_train = set(
            target["arms"]["MR"]["train_match_ids"]
        )
        ma_train = set(
            target["arms"]["MA"]["train_match_ids"]
        )
        assert mr_train <= ma_train
        assert target["arms"]["MA"]["dropped_train_matches"] == 0
        target_ts = asof.parse_query_date(target["boundary"])
        for arm in target["arms"].values():
            assert arm["n_train_rows"] >= 0
        for mid in target["target_match_ids"]:
            row = wm[0].loc[wm[0]["match_id"] == mid]
            stamp = asof.parse_date_column(
                pd.Series(row["date"].tolist())
            ).iloc[0]
            assert stamp >= target_ts
    assert boundary_ts <= asof.parse_query_date(late["end"])


def test_build_targets_key_mismatch_raises():
    # S3: differing target outcomes across arms raise ValueError.
    wm = _toy_tables()
    world, splits_df = _toy_world()
    world_matches, world_maps, world_labels, pms, veto = world
    labels = world_labels.copy()
    test_ids = set(
        splits_df.loc[splits_df["split"] == "test", "match_id"]
    )
    mask = labels["match_id"].isin(test_ids)
    labels.loc[mask, "outcome_ordinal"] = (
        labels.loc[mask, "outcome_ordinal"] + 1
    ) % 4
    bad_world = (
        world_matches,
        world_maps,
        labels,
        pms,
        veto,
    )
    with pytest.raises(ValueError):
        driver.build_targets(
            wm, bad_world, world_splits=splits_df
        )


def test_run_generic_arm_toy_single_window(tmp_path, monkeypatch):
    # run_generic_arm writes one window whose eval rows equal the target.
    wm = _toy_tables()
    world, splits_df = _toy_world()
    targets = driver.build_targets(
        wm, world, world_splits=splits_df
    )
    target = {item["name"]: item for item in targets}["t25_late"]
    monkeypatch.setattr(
        driver, "build_feature_rows", _toy_feature_rows
    )
    monkeypatch.setattr(
        driver, "make_model_form_config", _toy_make_config
    )
    prepared = driver.prepare_corpus(
        target["arms"]["W"]["tables"]
    )

    def fake_run(
        feature_rows,
        train_matches_df,
        windows,
        config,
        X=None,
    ):
        """Return deterministic predictions for rows in each window.

        Args:
            feature_rows: Feature rows.
            train_matches_df: Unused match dates.
            windows: Eval windows.
            config: Unused model config.
            X: Unused matrix.

        Returns:
            A run dict with predictions and window summaries.

        Raises:
            Nothing.
        """
        dates = asof.parse_date_column(feature_rows["date"])
        records = []
        summaries = []
        for window in windows:
            mask = (
                (dates >= window.start)
                & (dates < window.end)
            ).to_numpy(dtype=bool)
            for row in feature_rows.loc[mask].itertuples(
                index=False
            ):
                records.append(
                    {
                        "match_id": row.match_id,
                        "map_index": int(row.map_index),
                        "is_played": True,
                        "window_index": int(window.index),
                        "ord_p0": 0.25,
                        "ord_p1": 0.25,
                        "ord_p2": 0.25,
                        "ord_p3": 0.25,
                        "tmp_p0": 0.25,
                        "tmp_p1": 0.25,
                        "tmp_p2": 0.25,
                        "tmp_p3": 0.25,
                    }
                )
            summaries.append(
                {
                    "index": int(window.index),
                    "temperature": 1.0,
                    "n_train_maps": int(
                        (dates < window.start).sum()
                    ),
                    "converged": True,
                    "coefficients": {
                        name: 0.0 for name in _shared.FEATURE_NAMES
                    },
                }
            )
        predictions = pd.DataFrame(
            records,
            columns=list(region_splits.PREDICTION_COLUMNS),
        )
        return {
            "predictions": predictions,
            "windows": summaries,
            "feature_seconds": 0.0,
        }

    monkeypatch.setattr(
        region_splits, "run_rolling_evaluation", fake_run
    )
    checkpoint = driver.run_generic_arm(
        target,
        "W",
        1.0,
        prepared=prepared,
        checkpoint_dir=tmp_path / "ckpt",
        git_head="toy",
        inputs_sha256={"x": "y"},
    )
    assert len(checkpoint["window_detail"]) == 1
    assert list(
        zip(checkpoint["match_ids"], checkpoint["map_indices"])
    ) == [
        (item[0], int(item[1]))
        for item in target["target_keys"]
    ]
    assert checkpoint["outcome_ordinal"] == list(
        target["target_outcome_ordinal"]
    )
    saved = json.loads(
        (tmp_path / "ckpt" / "t25_late__W__l2_1p0.json").read_text()
    )
    assert saved["fingerprint"]["n_target"] == len(
        target["target_keys"]
    )
    assert saved["fingerprint"]["n_train"] > 0


def test_reconstruct_source_subset_from_guarded_checkpoint():
    # MA-WF restricts a larger loss-only checkpoint to target keys.
    checkpoint = {
        "match_ids": ["m1", "m2", "m3"],
        "map_indices": [0, 0, 0],
        "losses": {
            "temperature": {
                "map_log_loss": [1.0, 1.1, 1.2],
                "map_binary_log_loss": [
                    0.5,
                    0.6,
                    0.7,
                ],
                "map_rps": [0.2, 0.25, 0.3],
            },
            "ordinal": {
                "map_log_loss": [1.0, 1.1, 1.2],
                "map_binary_log_loss": [
                    0.5,
                    0.6,
                    0.7,
                ],
                "map_rps": [0.2, 0.25, 0.3],
            },
        },
    }
    labels = {("m2", 0): 0, ("m3", 0): 3}
    out = driver._reconstruct_source_from_losses(
        checkpoint,
        labels,
        [("m3", 0), ("m2", 0)],
        "mawf",
    )
    assert out["keys"] == [("m3", 0), ("m2", 0)]
    assert out["y"].tolist() == [3, 0]
    assert out["temperature"]["losses"]["map_rps"].tolist() == [
        0.3,
        0.25,
    ]


def test_cli_report_path_safety(tmp_path):
    # _model.json and protected data paths are rejected before loading.
    for bad_name in (
        tmp_path / "bad_model.json",
        tmp_path / "world" / "bad.json",
        tmp_path / "v1" / "bad.json",
        tmp_path / "shadow_era_d00" / "bad.json",
    ):
        with pytest.raises(ValueError):
            driver.resolve_report_path(bad_name, tmp_path)
        with pytest.raises(ValueError):
            driver.main(
                [
                    "arms",
                    "--output-dir",
                    str(tmp_path),
                    "--report-path",
                    str(bad_name),
                ]
            )
        with pytest.raises(ValueError):
            driver.main(
                [
                    "report",
                    "--output-dir",
                    str(tmp_path),
                    "--report-path",
                    str(bad_name),
                    "--cv-report",
                    str(tmp_path / "r1.json"),
                    "--cv-base-reference",
                    str(tmp_path / "base.json"),
                    "--f6-checkpoint-dir",
                    str(tmp_path / "f6"),
                ]
            )
