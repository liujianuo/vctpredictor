"""Tests for drivers.evaluate_region_splits (M49)."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivers import evaluate_cross_region, training_data
from drivers import evaluate_region_splits as driver
from evaluation import harness, region_splits
from features import elo
from features.map_win_rate import MapScopePolicy
from features.player_form import PlayerContinuityPolicy
from features.roster_churn import (
    ChurnEloPolicy,
    RosterChurnPolicy,
)
from models import _shared, ordinal_logit, temperature_scaling
from utils import asof, splits

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _base_tables():
    """Build minimal synthetic tables for the known-veto sequence tests.

    Two league matches (one EMEA, one Americas) establish static team
    regions with no map rows. One international cross-region Bo3 won
    2-0 has two played maps (Haven, Pearl) and a valid veto (picks
    Haven and Pearl, decider Abyss).

    Args:
        Nothing.

    Returns:
        A ``(matches_df, maps_df, labels_df, pms_df, veto_df)``
        5-tuple.

    Raises:
        Nothing.
    """
    matches_df = pd.DataFrame(
        [
            {
                "match_id": "L1",
                "date": "2026-01-10",
                "event_name": "League EMEA",
                "team1_id": "A",
                "team2_id": "B",
                "team1_score": 2,
                "team2_score": 1,
                "best_of": "Bo3",
                "status": "completed",
                "region": "emea",
            },
            {
                "match_id": "L2",
                "date": "2026-01-11",
                "event_name": "League NA",
                "team1_id": "C",
                "team2_id": "D",
                "team1_score": 2,
                "team2_score": 1,
                "best_of": "Bo3",
                "status": "completed",
                "region": "americas",
            },
            {
                "match_id": "I1",
                "date": "2026-02-01",
                "event_name": "Valorant Masters London 2026",
                "team1_id": "A",
                "team2_id": "C",
                "team1_score": 2,
                "team2_score": 0,
                "best_of": "Bo3",
                "status": "completed",
                "region": "international",
            },
        ]
    )
    maps_df = pd.DataFrame(
        [
            {"match_id": "I1", "map_index": 0, "map_name": "Haven"},
            {"match_id": "I1", "map_index": 1, "map_name": "Pearl"},
        ]
    )
    labels_df = pd.DataFrame(
        [
            {"match_id": "I1", "map_index": 0, "outcome_ordinal": 0},
            {"match_id": "I1", "map_index": 1, "outcome_ordinal": 0},
        ]
    )
    veto_df = pd.DataFrame(
        [
            {
                "match_id": "I1",
                "step_index": 1,
                "team": "A",
                "action": "pick",
                "map_name": "Haven",
            },
            {
                "match_id": "I1",
                "step_index": 2,
                "team": "C",
                "action": "pick",
                "map_name": "Pearl",
            },
            {
                "match_id": "I1",
                "step_index": 4,
                "team": "A",
                "action": "decider",
                "map_name": "Abyss",
            },
        ]
    )
    return matches_df, maps_df, labels_df, pd.DataFrame(), veto_df


def _add_match(tables, match_id, date, played_maps, veto_rows):
    """Append one international 2-0 match to a synthetic table set.

    Args:
        tables: The 5-tuple from ``_base_tables`` (not mutated).
        match_id: The new match id.
        date: The match date string.
        played_maps: List of played map names in ``map_index`` order.
        veto_rows: List of ``(step_index, action, map_name)`` tuples.

    Returns:
        A new ``(matches_df, maps_df, labels_df, pms_df, veto_df)``
        5-tuple with the match, its maps/labels and its veto rows
        appended.

    Raises:
        ValueError: If ``played_maps`` is empty.
    """
    if not played_maps:
        raise ValueError("played_maps must not be empty")
    matches_df, maps_df, labels_df, pms_df, veto_df = tables
    new_match = pd.DataFrame(
        [
            {
                "match_id": match_id,
                "date": date,
                "event_name": "Valorant Masters London 2026",
                "team1_id": "A",
                "team2_id": "C",
                "team1_score": 2,
                "team2_score": 0,
                "best_of": "Bo3",
                "status": "completed",
                "region": "international",
            }
        ]
    )
    new_maps = pd.DataFrame(
        [
            {
                "match_id": match_id,
                "map_index": index,
                "map_name": map_name,
            }
            for index, map_name in enumerate(played_maps)
        ]
    )
    new_labels = pd.DataFrame(
        [
            {
                "match_id": match_id,
                "map_index": index,
                "outcome_ordinal": 0,
            }
            for index in range(len(played_maps))
        ]
    )
    new_veto = pd.DataFrame(
        [
            {
                "match_id": match_id,
                "step_index": step,
                "team": "A",
                "action": action,
                "map_name": map_name,
            }
            for step, action, map_name in veto_rows
        ],
        columns=["match_id", "step_index", "team", "action", "map_name"],
    )
    return (
        pd.concat([matches_df, new_match], ignore_index=True),
        pd.concat([maps_df, new_maps], ignore_index=True),
        pd.concat([labels_df, new_labels], ignore_index=True),
        pms_df,
        pd.concat([veto_df, new_veto], ignore_index=True),
    )


def _e2e_tables():
    """Build a synthetic table set large enough for an end-to-end run.

    Twenty-five pre-eval matches establish team regions and a training
    set above ``MIN_TRAIN_MATCHES``; nine eval matches sit in the first
    three weekly windows after 2026-04-13 (three per week, including
    cross-region international rows). Every match is a valid 2-0 Bo3
    with a known-veto sequence and cycling outcomes 0..3.

    Args:
        Nothing.

    Returns:
        A ``(matches_df, maps_df, labels_df, pms_df, veto_df)``
        5-tuple.

    Raises:
        Nothing.
    """
    pre_dates = pd.date_range("2026-03-01", periods=25, freq="D")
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
        ]
    )
    dates = list(pre_dates) + list(eval_dates)
    match_rows = []
    map_rows = []
    label_rows = []
    veto_rows = []
    for index, date in enumerate(dates):
        match_id = f"m{index:03d}"
        if index >= 25 and index % 2 == 0:
            team1, team2 = "t0", "t4"
            region = "international"
            event_name = "Valorant Masters London 2026"
        elif index % 2 == 0:
            team1 = f"t{index % 4}"
            team2 = f"t{(index + 1) % 4}"
            region = "emea"
            event_name = "League EMEA"
        else:
            team1 = f"t{4 + index % 4}"
            team2 = f"t{4 + (index + 1) % 4}"
            region = "americas"
            event_name = "League NA"
        match_rows.append(
            {
                "match_id": match_id,
                "date": date.strftime("%Y-%m-%d"),
                "event_name": event_name,
                "team1_id": team1,
                "team2_id": team2,
                "team1_score": 2,
                "team2_score": 0,
                "best_of": "Bo3",
                "status": "completed",
                "region": region,
            }
        )
        for map_index, map_name in enumerate(("Haven", "Pearl")):
            map_rows.append(
                {
                    "match_id": match_id,
                    "map_index": map_index,
                    "map_name": map_name,
                }
            )
            label_rows.append(
                {
                    "match_id": match_id,
                    "map_index": map_index,
                    "outcome_ordinal": (index * 2 + map_index) % 4,
                }
            )
        for step, action, map_name in (
            (1, "pick", "Haven"),
            (2, "pick", "Pearl"),
            (4, "decider", "Abyss"),
        ):
            veto_rows.append(
                {
                    "match_id": match_id,
                    "step_index": step,
                    "team": team1,
                    "action": action,
                    "map_name": map_name,
                }
            )
    return (
        pd.DataFrame(match_rows),
        pd.DataFrame(map_rows),
        pd.DataFrame(label_rows),
        pd.DataFrame(),
        pd.DataFrame(veto_rows),
    )


def _world2026_available() -> bool:
    """Report whether the real world2026 tables exist on disk.

    Args:
        Nothing.

    Returns:
        ``True`` when
        ``data/world2026/matches.parquet`` exists under the repo root,
        else ``False``.

    Raises:
        Nothing.
    """
    return (_REPO_ROOT / "data" / "world2026" / "matches.parquet").exists()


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


# parse_args defaults and the baseline-in-grid and report-path checks.
def test_parse_args_defaults_and_baseline_in_grid():
    args = driver.parse_args([])
    assert args.version == "world2026"
    assert args.output_dir == "data"
    assert args.eval_start == "2026-04-13"
    assert args.eval_end is None
    assert args.refit_days == 7
    assert args.sd_grid == "0,12.5,25,50,100,200,400"
    assert args.baseline_sd == 50.0
    assert args.lambda_diagnostic is False
    assert args.no_series is False
    assert args.max_windows is None
    assert args.bootstrap_draws == 2000
    assert args.seed == 0
    assert args.report_path is None
    with pytest.raises(SystemExit):
        driver.parse_args(
            ["--sd-grid", "0,25", "--baseline-sd", "50"]
        )
    with pytest.raises(SystemExit):
        driver.parse_args(["--report-path", "bad_model.json"])


# build_feature_rows appends unplayed decider rows and true_index 0.
def test_build_feature_rows_known_veto_sequence():
    matches_df, maps_df, labels_df, _pms, veto_df = _base_tables()
    feature_rows, series_rows, exclusions = (
        driver.build_feature_rows(
            matches_df, maps_df, labels_df, veto_df
        )
    )
    assert len(feature_rows) == 3
    played = feature_rows[feature_rows["is_played"]]
    unplayed = feature_rows[~feature_rows["is_played"]]
    assert len(played) == 2
    assert len(unplayed) == 1
    row = unplayed.iloc[0]
    assert int(row["map_index"]) == 2
    assert row["map_name"] == "Abyss"
    assert int(row["outcome_ordinal"]) == -1
    assert len(series_rows) == 1
    assert int(series_rows.iloc[0]["true_index"]) == 0
    assert set(feature_rows["event_kind"]) == {"international"}
    assert set(feature_rows["pair_kind"]) == {"cross"}
    assert series_rows.iloc[0]["pair_kind"] == "cross"
    assert exclusions["no_veto"]["count"] == 0
    assert exclusions["map_mismatch"]["count"] == 0


# Excluded series are counted by reason while their played rows remain.
def test_build_feature_rows_exclusions_counted():
    tables = _base_tables()
    tables = _add_match(
        tables,
        "I2",
        "2026-02-02",
        ["Haven", "Pearl"],
        [],
    )
    tables = _add_match(
        tables,
        "I3",
        "2026-02-03",
        ["Haven", "Split"],
        [
            (1, "pick", "Haven"),
            (2, "pick", "Pearl"),
            (4, "decider", "Abyss"),
        ],
    )
    matches_df, maps_df, labels_df, _pms, veto_df = tables
    feature_rows, series_rows, exclusions = (
        driver.build_feature_rows(
            matches_df, maps_df, labels_df, veto_df
        )
    )
    assert series_rows["match_id"].tolist() == ["I1"]
    assert exclusions["no_veto"] == {
        "count": 1,
        "match_ids": ["I2"],
    }
    assert exclusions["map_mismatch"] == {
        "count": 1,
        "match_ids": ["I3"],
    }
    assert exclusions["score"]["count"] == 0
    assert exclusions["sequence_length"]["count"] == 0
    played_ids = set(
        feature_rows.loc[feature_rows["is_played"], "match_id"]
    )
    assert {"I1", "I2", "I3"}.issubset(played_ids)
    assert (
        feature_rows.loc[
            feature_rows["match_id"] == "I2", "is_played"
        ].sum()
        == 2
    )


# A league row whose teams come from different regions raises ValueError.
def test_build_feature_rows_league_cross_raises():
    matches_df = pd.DataFrame(
        [
            {
                "match_id": "L_EMEA",
                "date": "2026-01-01",
                "event_name": "League EMEA",
                "team1_id": "A",
                "team2_id": "X",
                "team1_score": 2,
                "team2_score": 0,
                "best_of": "Bo3",
                "status": "completed",
                "region": "emea",
            },
            {
                "match_id": "L_NA",
                "date": "2026-01-02",
                "event_name": "League NA",
                "team1_id": "B",
                "team2_id": "Y",
                "team1_score": 2,
                "team2_score": 0,
                "best_of": "Bo3",
                "status": "completed",
                "region": "americas",
            },
            {
                "match_id": "BAD",
                "date": "2026-01-03",
                "event_name": "League EMEA",
                "team1_id": "A",
                "team2_id": "B",
                "team1_score": 2,
                "team2_score": 0,
                "best_of": "Bo3",
                "status": "completed",
                "region": "emea",
            },
        ]
    )
    maps_df = pd.DataFrame(
        [
            {"match_id": "BAD", "map_index": 0, "map_name": "Haven"},
            {"match_id": "BAD", "map_index": 1, "map_name": "Pearl"},
        ]
    )
    labels_df = pd.DataFrame(
        [
            {"match_id": "BAD", "map_index": 0, "outcome_ordinal": 0},
            {"match_id": "BAD", "map_index": 1, "outcome_ordinal": 0},
        ]
    )
    veto_df = pd.DataFrame(
        columns=["match_id", "step_index", "team", "action", "map_name"]
    )
    with pytest.raises(ValueError):
        driver.build_feature_rows(
            matches_df, maps_df, labels_df, veto_df
        )


# config_name formats integer, decimal and lambda-suffixed names.
def test_config_name_formatting():
    assert driver.config_name(50) == "sd50"
    assert driver.config_name(12.5) == "sd12.5"
    assert driver.config_name(50, 0.3) == "sd50_l0.3"
    assert driver.config_name(0.0) == "sd0"


# _resolve_report_path rejects *_model.json paths.
def test_report_path_rejects_model_json(tmp_path):
    import argparse

    args = argparse.Namespace(
        report_path=str(tmp_path / "x_model.json"),
        version="world2026",
    )
    with pytest.raises(ValueError):
        driver._resolve_report_path(args, tmp_path)
    good = argparse.Namespace(
        report_path=None, version="world2026"
    )
    resolved = driver._resolve_report_path(good, tmp_path)
    assert resolved.name == "region_split_evaluation_report.json"


# main runs end to end with stub features and emits a clean report.
def test_main_end_to_end_with_stub_features(tmp_path, monkeypatch):
    tables = _e2e_tables()
    monkeypatch.setattr(
        driver,
        "load_tables",
        lambda output_dir, version: tables,
    )

    # Stub config builder returning deterministic SD-dependent features.
    def stub_make_sd_config(
        sd, l2_lambda, matches_df, maps_df, pms_df
    ):
        """Build a stub SD config with deterministic features.

        Args:
            sd: The region-offset prior SD.
            l2_lambda: The L2 regularization strength.
            matches_df: Unused synthetic matches table.
            maps_df: Unused synthetic maps table.
            pms_df: Unused synthetic player-map-stats table.

        Returns:
            A ``region_splits.ModelConfig`` with a deterministic
            ``(n, 13)`` feature function that depends on ``sd``.

        Raises:
            Nothing.
        """

        # Deterministic SD-dependent feature matrix for stub tests.
        def feature_fn(rows):
            """Return a deterministic SD-dependent design matrix.

            Args:
                rows: The feature-row table.

            Returns:
                An ``(n, 13)`` float design matrix.

            Raises:
                Nothing.
            """
            n_rows = len(rows)
            matrix = np.zeros((n_rows, 13), dtype=float)
            outcomes = rows["outcome_ordinal"].to_numpy(dtype=float)
            matrix[:, 0] = (
                np.clip(outcomes, 0.0, None) - 1.5
            ) + 0.01 * float(sd)
            base = np.arange(n_rows, dtype=float)
            for column in range(1, 13):
                matrix[:, column] = 0.05 * np.sin(
                    base + column + float(sd)
                )
            return matrix

        return region_splits.ModelConfig(
            name=driver.config_name(sd, l2_lambda),
            feature_fn=feature_fn,
            l2_lambda=float(l2_lambda),
            meta={
                "region_offset_prior_sd": float(sd),
                "l2_lambda": float(l2_lambda),
            },
        )

    monkeypatch.setattr(
        driver, "make_sd_config", stub_make_sd_config
    )
    report_path = tmp_path / "report.json"
    exit_code = driver.main(
        [
            "--version",
            "world2026",
            "--output-dir",
            str(tmp_path),
            "--sd-grid",
            "0,50,200",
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
        "version",
        "generated_by",
        "design",
        "data",
        "windows",
        "configs",
        "bootstrap",
        "sd_decision",
        "runtime",
    ):
        assert key in report
    _assert_finite_or_none(report)
    assert report["sd_decision"]["recommended_sd"] in {
        0.0,
        50.0,
        200.0,
    }
    for label in (
        "sd0_minus_sd50",
        "sd200_minus_sd50",
        "sd50_minus_sd0",
    ):
        assert label in report["bootstrap"]
    assert report["data"]["n_series_eval"] > 0


@pytest.mark.slow
@pytest.mark.skipif(
    not _world2026_available(),
    reason="world2026 data not present",
)
# Real-data parity with the evaluate_cross_region recipe and OOF T.
def test_real_world2026_window_parity():
    matches_df, maps_df, labels_df, pms_df, veto_df = (
        driver.load_tables(_REPO_ROOT / "data", "world2026")
    )
    feature_rows, _series_rows, _exclusions = (
        driver.build_feature_rows(
            matches_df, maps_df, labels_df, veto_df
        )
    )
    X_all = _shared.build_feature_matrix(
        feature_rows,
        matches_df,
        maps_df,
        pms_df,
        region_offset_prior_sd=50.0,
    )
    split_df = splits.split_matches_before(
        matches_df, "2026-09-24"
    )
    train_ids = set(
        split_df.loc[split_df["split"] == "train", "match_id"]
    )
    train_rows_harness = harness.build_held_out_maps(
        matches_df,
        maps_df,
        labels_df,
        split_df,
        split="train",
    )
    X_harness = _shared.build_feature_matrix(
        train_rows_harness,
        matches_df,
        maps_df,
        pms_df,
        region_offset_prior_sd=50.0,
    )
    is_played = feature_rows["is_played"].to_numpy(dtype=bool)
    train_row_mask = is_played & feature_rows["match_id"].isin(
        train_ids
    ).to_numpy()
    assert X_all[train_row_mask].shape == X_harness.shape
    assert np.array_equal(X_all[train_row_mask], X_harness)

    match_dates = matches_df[
        ["match_id", "date"]
    ].reset_index(drop=True)
    windows = region_splits.build_windows(
        match_dates, "2026-04-13", 7
    )
    window = next(
        (
            item
            for item in windows
            if item.start == pd.Timestamp("2026-09-21")
        ),
        None,
    )
    assert window is not None
    assert window.n_train_matches == 468

    parsed_dates = asof.parse_date_column(feature_rows["date"])
    match_dates_parsed = asof.parse_date_column(match_dates["date"])
    y_all = feature_rows["outcome_ordinal"].to_numpy(dtype=int)
    row_ids = feature_rows["match_id"].to_numpy()
    train_window_mask = (
        is_played
        & (parsed_dates < window.start).to_numpy()
        & (y_all >= 0)
    )
    window_train_matches = match_dates.loc[
        match_dates_parsed < window.start
    ].reset_index(drop=True)
    fit = region_splits.fit_window(
        X_all,
        y_all,
        row_ids,
        train_window_mask,
        window_train_matches,
        1.0,
    )
    oof_df, _coverage = training_data.assemble_out_of_fold_eta_rows(
        matches_df,
        maps_df,
        labels_df,
        split_df,
        pms_df,
    )
    reference_temp = temperature_scaling.fit_temperature(
        oof_df["eta"].to_numpy(dtype=float),
        oof_df[["theta1", "theta2", "theta3"]].to_numpy(
            dtype=float
        ),
        oof_df["outcome_ordinal"].to_numpy(dtype=int),
    )
    assert (
        abs(fit.temperature - reference_temp["temperature"])
        <= 1e-9
    )
    assert abs(fit.temperature - 0.562584) <= 1e-4

    champions_mask = (
        is_played
        & (parsed_dates >= window.start).to_numpy()
        & (parsed_dates < window.end).to_numpy()
        & (
            feature_rows["event_name"]
            == "Valorant Champions 2026"
        ).to_numpy()
    )
    champions_rows = feature_rows.loc[champions_mask].reset_index(
        drop=True
    )
    y_train = train_rows_harness[
        "outcome_ordinal"
    ].to_numpy(dtype=int)
    recipe_model = ordinal_logit.fit(X_harness, y_train)
    X_eval = _shared.build_feature_matrix(
        champions_rows,
        matches_df,
        maps_df,
        pms_df,
        region_offset_prior_sd=50.0,
    )
    etas = evaluate_cross_region._eval_etas(
        recipe_model, X_eval
    )
    recipe_probs = np.asarray(
        [
            temperature_scaling.predict_proba_with_temperature(
                float(eta),
                recipe_model.thresholds,
                fit.temperature,
            )
            for eta in etas
        ],
        dtype=float,
    )
    _ordinal_probs, temperature_probs = (
        region_splits.predict_rows(fit, X_all[champions_mask])
    )
    assert (
        np.max(np.abs(temperature_probs - recipe_probs)) <= 1e-12
    )


# parse_args exposes the M48 flags and rejects an unknown arm.
def test_parse_args_m48_flags():
    args = driver.parse_args([])
    assert args.m48 is False
    assert args.m48_arms == "m48_sep,m48_both,m48_sep_wide,m48_sep_x"
    assert args.dump_predictions is None
    parsed = driver.parse_args(
        [
            "--m48",
            "--m48-arms",
            "m48_sep,m48_sep_x",
            "--dump-predictions",
            "/tmp/preds",
        ]
    )
    assert parsed.m48 is True
    assert parsed.m48_arms == "m48_sep,m48_sep_x"
    assert parsed.dump_predictions == "/tmp/preds"
    with pytest.raises(SystemExit):
        driver.parse_args(["--m48-arms", "bogus_arm"])


# main runs end to end with M48 stubs and writes the prediction dumps.
def test_main_end_to_end_m48_stub(tmp_path, monkeypatch):
    tables = _e2e_tables()
    monkeypatch.setattr(
        driver,
        "load_tables",
        lambda output_dir, version: tables,
    )

    def stub_make_sd_config(
        sd, l2_lambda, matches_df, maps_df, pms_df
    ):
        """Build a stub SD config with deterministic 13-column features.

        Args:
            sd: The region-offset prior SD.
            l2_lambda: The L2 regularization strength.
            matches_df: Unused synthetic matches table.
            maps_df: Unused synthetic maps table.
            pms_df: Unused synthetic player-map-stats table.

        Returns:
            A ``region_splits.ModelConfig`` with a deterministic
            ``(n, 13)`` feature function.

        Raises:
            Nothing.
        """

        # Deterministic SD-dependent 13-column feature matrix.
        def feature_fn(rows):
            """Return a deterministic SD-dependent 13-column matrix.

            Args:
                rows: The feature-row table.

            Returns:
                An ``(n, 13)`` float design matrix.

            Raises:
                Nothing.
            """
            n_rows = len(rows)
            matrix = np.zeros((n_rows, 13), dtype=float)
            outcomes = rows["outcome_ordinal"].to_numpy(dtype=float)
            matrix[:, 0] = (
                np.clip(outcomes, 0.0, None) - 1.5
            ) + 0.01 * float(sd)
            base = np.arange(n_rows, dtype=float)
            for column in range(1, 13):
                matrix[:, column] = 0.05 * np.sin(
                    base + column + float(sd)
                )
            return matrix

        return region_splits.ModelConfig(
            name=driver.config_name(sd, l2_lambda),
            feature_fn=feature_fn,
            l2_lambda=float(l2_lambda),
            meta={
                "region_offset_prior_sd": float(sd),
                "l2_lambda": float(l2_lambda),
            },
        )

    def stub_make_region_feature_config(
        name, spec, matches_df, maps_df, pms_df
    ):
        """Build a stub M48 config with deterministic wide features.

        Args:
            name: The M48 arm name.
            spec: The region feature spec.
            matches_df: Unused synthetic matches table.
            maps_df: Unused synthetic maps table.
            pms_df: Unused synthetic player-map-stats table.

        Returns:
            A ``region_splits.ModelConfig`` with a deterministic
            ``(n, 14)`` or ``(n, 15)`` feature function.

        Raises:
            Nothing.
        """
        feature_names = _shared.region_feature_names(spec)

        # Deterministic wide feature matrix keyed by the arm name.
        def feature_fn(rows):
            """Return a deterministic wide design matrix.

            Args:
                rows: The feature-row table.

            Returns:
                An ``(n, p)`` float design matrix.

            Raises:
                Nothing.
            """
            n_rows = len(rows)
            width = len(feature_names)
            matrix = np.zeros((n_rows, width), dtype=float)
            outcomes = rows["outcome_ordinal"].to_numpy(dtype=float)
            offset = sum(ord(ch) for ch in name) % 11
            matrix[:, 0] = (
                np.clip(outcomes, 0.0, None) - 1.5
            ) + 0.01 * float(offset)
            base = np.arange(n_rows, dtype=float)
            for column in range(1, width):
                matrix[:, column] = 0.05 * np.sin(
                    base + column + float(offset)
                )
            return matrix

        return region_splits.ModelConfig(
            name=name,
            feature_fn=feature_fn,
            l2_lambda=1.0,
            meta={
                "feature_set": name,
                "fold_prior_sd": float(spec.fold_prior_sd),
                "tau_all": float(spec.tau_all),
                "tau_season": float(spec.tau_season),
                "include_cross_elo": bool(spec.include_cross_elo),
                "l2_lambda": 1.0,
            },
            feature_names=feature_names,
        )

    monkeypatch.setattr(
        driver, "make_sd_config", stub_make_sd_config
    )
    monkeypatch.setattr(
        driver,
        "make_region_feature_config",
        stub_make_region_feature_config,
    )
    report_path = tmp_path / "r.json"
    dump_dir = tmp_path / "dump"
    exit_code = driver.main(
        [
            "--version",
            "world2026",
            "--output-dir",
            str(tmp_path),
            "--sd-grid",
            "0,50",
            "--m48",
            "--max-windows",
            "3",
            "--bootstrap-draws",
            "50",
            "--dump-predictions",
            str(dump_dir),
            "--report-path",
            str(report_path),
        ]
    )
    assert exit_code == 0
    report = json.loads(report_path.read_text())
    _assert_finite_or_none(report)
    decision = report["m48_decision"]
    for key in (
        "adopted",
        "passing",
        "checks",
        "reason",
        "coefficients_last_window",
        "region_side",
    ):
        assert key in decision
    arms = (
        "m48_sep",
        "m48_both",
        "m48_sep_wide",
        "m48_sep_x",
    )
    for arm in arms:
        label = f"{arm}_minus_sd50"
        assert label in report["bootstrap"]
        assert arm in decision["checks"]
        assert arm in decision["coefficients_last_window"]
    assert "sd0_minus_sd50" in report["bootstrap"]
    assert "sd50_minus_sd0" in report["bootstrap"]
    all_names = ("sd0", "sd50", *arms)
    for name in all_names:
        map_csv = dump_dir / f"{name}_maps.csv"
        series_csv = dump_dir / f"{name}_series.csv"
        assert map_csv.exists()
        assert series_csv.exists()
        dumped = pd.read_csv(map_csv)
        assert len(dumped) == report["data"]["n_eval_maps"]
    assert len(list(dump_dir.glob("*_maps.csv"))) == 6
    assert len(list(dump_dir.glob("*_series.csv"))) == 6


# _resolve_dump_dir rejects any path resolving inside data/v1.
def test_dump_dir_rejects_data_v1(tmp_path):
    with pytest.raises(ValueError):
        driver._resolve_dump_dir(_REPO_ROOT / "data" / "v1")
    with pytest.raises(ValueError):
        driver._resolve_dump_dir(
            _REPO_ROOT / "data" / "v1" / "nested" / "preds"
        )
    good = driver._resolve_dump_dir(tmp_path / "preds")
    assert good == (tmp_path / "preds").resolve()


# parse_args exposes the M48b flags and rejects an unknown arm.
def test_parse_args_m48b_flags():
    args = driver.parse_args([])
    assert args.m48b is False
    assert args.m48b_arms == "m48b_resid,m48b_resid_form,m48b_resid_both"
    parsed = driver.parse_args(
        ["--m48b", "--m48b-arms", "m48b_resid"]
    )
    assert parsed.m48b is True
    assert parsed.m48b_arms == "m48b_resid"
    with pytest.raises(SystemExit):
        driver.parse_args(["--m48b-arms", "bogus_arm"])


# build_configs adds m48_sep_wide once for --m48b and both flags.
def test_build_configs_m48b_adds_baseline_once(monkeypatch):
    def stub_sd_config(sd, l2_lambda, matches_df, maps_df, pms_df):
        """Build a stub SD config with a 13-column feature function.

        Args:
            sd: The region-offset prior SD.
            l2_lambda: The L2 regularization strength.
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            pms_df: Unused player-map-stats table.

        Returns:
            A deterministic stub ModelConfig.

        Raises:
            Nothing.
        """
        return region_splits.ModelConfig(
            name=driver.config_name(sd, l2_lambda),
            feature_fn=lambda rows: np.zeros((len(rows), 13)),
            l2_lambda=float(l2_lambda),
        )

    def stub_region_config(name, spec, matches_df, maps_df, pms_df):
        """Build a stub M48 config using the spec's name width.

        Args:
            name: The M48 arm name.
            spec: The region feature spec.
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            pms_df: Unused player-map-stats table.

        Returns:
            A deterministic stub ModelConfig.

        Raises:
            Nothing.
        """
        names = _shared.region_feature_names(spec)
        return region_splits.ModelConfig(
            name=name,
            feature_fn=lambda rows: np.zeros(
                (len(rows), len(names))
            ),
        )

    def stub_opponent_config(name, spec, matches_df, maps_df, pms_df):
        """Build a stub M48b config using the adjusted names width.

        Args:
            name: The M48b arm name.
            spec: The opponent-adjusted spec.
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            pms_df: Unused player-map-stats table.

        Returns:
            A deterministic stub ModelConfig.

        Raises:
            Nothing.
        """
        names = _shared.opponent_adjusted_feature_names(spec)
        return region_splits.ModelConfig(
            name=name,
            feature_fn=lambda rows: np.zeros(
                (len(rows), len(names))
            ),
        )

    monkeypatch.setattr(driver, "make_sd_config", stub_sd_config)
    monkeypatch.setattr(
        driver, "make_region_feature_config", stub_region_config
    )
    monkeypatch.setattr(
        driver, "make_opponent_adjusted_config", stub_opponent_config
    )
    tables = (None, None, None, None, None)
    args = driver.parse_args(["--sd-grid", "0,50", "--m48b"])
    names = [c.name for c in driver.build_configs(args, tables)]
    assert names == [
        "sd0",
        "sd50",
        "m48_sep_wide",
        "m48b_resid",
        "m48b_resid_form",
        "m48b_resid_both",
    ]
    args2 = driver.parse_args(
        [
            "--sd-grid",
            "0,50",
            "--m48",
            "--m48-arms",
            "m48_sep_wide",
            "--m48b",
        ]
    )
    names2 = [c.name for c in driver.build_configs(args2, tables)]
    assert names2 == names


def _fake_decision_result(
    cross_ll=0.92,
    intl_ll=0.91,
    within_ll=1.03,
    rps=0.74,
    ece=0.10,
    events=None,
):
    """Build a minimal evaluate_config-like result for decision tests.

    Args:
        cross_ll: Cross-region log loss.
        intl_ll: International log loss.
        within_ll: Within-region log loss.
        rps: Cross-region RPS.
        ece: Cross-region ECE.
        events: Optional event name -> ``{"n_maps", "log_loss"}`` map
            for the per-event cross block.

    Returns:
        A result dict with ``map["temperature"]``, ``per_event`` and an
        empty ``_windows`` list.

    Raises:
        Nothing.
    """
    event_map = events or {}
    per_event = {}
    for name, spec in event_map.items():
        block = {
            "n_maps": spec.get("n_maps", 0),
            "log_loss": spec.get("log_loss"),
        }
        per_event[name] = {"all": dict(block), "cross": dict(block)}
    return {
        "map": {
            "temperature": {
                "cross_region": {
                    "log_loss": cross_ll,
                    "rps": rps,
                    "ece": ece,
                },
                "international": {"log_loss": intl_ll},
                "within_region": {"log_loss": within_ll},
            }
        },
        "per_event": per_event,
        "_windows": [],
    }


# m48_decision_block skips events with no baseline cross rows (N3 fix).
def test_m48_decision_block_skips_events_without_cross_rows():
    events = {
        "London": {"n_maps": 65, "log_loss": 0.90},
        "Champions": {"n_maps": 0, "log_loss": None},
    }
    results = {
        "m48_sep_wide": _fake_decision_result(
            cross_ll=0.920,
            events=events,
        ),
        "m48b_resid": _fake_decision_result(
            cross_ll=0.918,
            events={
                "London": {"n_maps": 65, "log_loss": 0.899},
                "Champions": {"n_maps": 0, "log_loss": None},
            },
        ),
    }
    bootstrap = {
        "m48b_resid_minus_m48_sep_wide": {
            "map": {
                "cross_region": {
                    "map_log_loss": {"ci95_high": -0.002}
                },
                "all": {
                    "map_log_loss": {"ci95_high": -0.001}
                },
            }
        }
    }
    decision = driver.m48_decision_block(
        results,
        bootstrap,
        "m48_sep_wide",
        ["m48b_resid"],
        r1_cross_or_all=True,
    )
    assert decision["r5_skipped_events"] == ["Champions"]
    r5_value = decision["checks"]["m48b_resid"][
        "R5_event_cross_le_tol"
    ]["value"]
    assert list(r5_value) == ["London"]
    assert abs(r5_value["London"] - (-0.001)) <= 1e-12
    assert decision["checks"]["m48b_resid"][
        "R5_event_cross_le_tol"
    ]["pass"] is True
    assert "R1_cross_or_all_ci95_high_lt_0" in decision["checks"][
        "m48b_resid"
    ]
    legacy = driver.m48_decision_block(
        results,
        bootstrap,
        "m48_sep_wide",
        ["m48b_resid"],
    )
    assert legacy["r5_skipped_events"] == ["Champions"]
    assert "R1_cross_ci95_high_lt_0" in legacy["checks"][
        "m48b_resid"
    ]


# main runs end to end with M48b stubs and writes all decision blocks.
def test_main_end_to_end_m48b_stub(tmp_path, monkeypatch):
    tables = _e2e_tables()
    monkeypatch.setattr(
        driver,
        "load_tables",
        lambda output_dir, version: tables,
    )

    def stub_make_sd_config(
        sd, l2_lambda, matches_df, maps_df, pms_df
    ):
        """Build a stub SD config with deterministic 13-column features.

        Args:
            sd: The region-offset prior SD.
            l2_lambda: The L2 regularization strength.
            matches_df: Unused synthetic matches table.
            maps_df: Unused synthetic maps table.
            pms_df: Unused synthetic player-map-stats table.

        Returns:
            A ``region_splits.ModelConfig`` with a deterministic
            ``(n, 13)`` feature function.

        Raises:
            Nothing.
        """

        # Deterministic SD-dependent 13-column feature matrix.
        def feature_fn(rows):
            """Return a deterministic SD-dependent 13-column matrix.

            Args:
                rows: The feature-row table.

            Returns:
                An ``(n, 13)`` float design matrix.

            Raises:
                Nothing.
            """
            n_rows = len(rows)
            matrix = np.zeros((n_rows, 13), dtype=float)
            outcomes = rows["outcome_ordinal"].to_numpy(dtype=float)
            matrix[:, 0] = (
                np.clip(outcomes, 0.0, None) - 1.5
            ) + 0.01 * float(sd)
            base = np.arange(n_rows, dtype=float)
            for column in range(1, 13):
                matrix[:, column] = 0.05 * np.sin(
                    base + column + float(sd)
                )
            return matrix

        return region_splits.ModelConfig(
            name=driver.config_name(sd, l2_lambda),
            feature_fn=feature_fn,
            l2_lambda=float(l2_lambda),
            meta={
                "region_offset_prior_sd": float(sd),
                "l2_lambda": float(l2_lambda),
            },
        )

    def stub_make_region_feature_config(
        name, spec, matches_df, maps_df, pms_df
    ):
        """Build a stub M48 config with deterministic wide features.

        Args:
            name: The M48 arm name.
            spec: The region feature spec.
            matches_df: Unused synthetic matches table.
            maps_df: Unused synthetic maps table.
            pms_df: Unused synthetic player-map-stats table.

        Returns:
            A ``region_splits.ModelConfig`` with a deterministic wide
            feature function.

        Raises:
            Nothing.
        """
        feature_names = _shared.region_feature_names(spec)

        # Deterministic wide feature matrix keyed by the arm name.
        def feature_fn(rows):
            """Return a deterministic wide design matrix.

            Args:
                rows: The feature-row table.

            Returns:
                An ``(n, p)`` float design matrix.

            Raises:
                Nothing.
            """
            n_rows = len(rows)
            width = len(feature_names)
            matrix = np.zeros((n_rows, width), dtype=float)
            outcomes = rows["outcome_ordinal"].to_numpy(dtype=float)
            offset = sum(ord(ch) for ch in name) % 11
            matrix[:, 0] = (
                np.clip(outcomes, 0.0, None) - 1.5
            ) + 0.01 * float(offset)
            base = np.arange(n_rows, dtype=float)
            for column in range(1, width):
                matrix[:, column] = 0.05 * np.sin(
                    base + column + float(offset)
                )
            return matrix

        return region_splits.ModelConfig(
            name=name,
            feature_fn=feature_fn,
            l2_lambda=1.0,
            meta={
                "feature_set": name,
                "fold_prior_sd": float(spec.fold_prior_sd),
                "tau_all": float(spec.tau_all),
                "tau_season": float(spec.tau_season),
                "include_cross_elo": bool(spec.include_cross_elo),
                "l2_lambda": 1.0,
            },
            feature_names=feature_names,
        )

    def stub_make_opponent_adjusted_config(
        name, spec, matches_df, maps_df, pms_df
    ):
        """Build a stub M48b config with deterministic wide features.

        Args:
            name: The M48b arm name.
            spec: The opponent-adjusted spec.
            matches_df: Unused synthetic matches table.
            maps_df: Unused synthetic maps table.
            pms_df: Unused synthetic player-map-stats table.

        Returns:
            A ``region_splits.ModelConfig`` with a deterministic
            ``(n, p)`` feature function.

        Raises:
            Nothing.
        """
        feature_names = _shared.opponent_adjusted_feature_names(
            spec
        )

        # Deterministic wide feature matrix keyed by the arm name.
        def feature_fn(rows):
            """Return a deterministic opponent-adjusted matrix.

            Args:
                rows: The feature-row table.

            Returns:
                An ``(n, p)`` float design matrix.

            Raises:
                Nothing.
            """
            n_rows = len(rows)
            width = len(feature_names)
            matrix = np.zeros((n_rows, width), dtype=float)
            outcomes = rows["outcome_ordinal"].to_numpy(dtype=float)
            offset = sum(ord(ch) for ch in name) % 13
            matrix[:, 0] = (
                np.clip(outcomes, 0.0, None) - 1.5
            ) + 0.02 * float(offset)
            base = np.arange(n_rows, dtype=float)
            for column in range(1, width):
                matrix[:, column] = 0.04 * np.sin(
                    base + column + float(offset)
                )
            return matrix

        return region_splits.ModelConfig(
            name=name,
            feature_fn=feature_fn,
            l2_lambda=1.0,
            meta={
                "feature_set": name,
                "base_feature_set": "m48_sep_wide",
                "mode": spec.mode,
                "include_resid_form": bool(spec.include_resid_form),
                "l2_lambda": 1.0,
            },
            feature_names=feature_names,
        )

    monkeypatch.setattr(
        driver, "make_sd_config", stub_make_sd_config
    )
    monkeypatch.setattr(
        driver,
        "make_region_feature_config",
        stub_make_region_feature_config,
    )
    monkeypatch.setattr(
        driver,
        "make_opponent_adjusted_config",
        stub_make_opponent_adjusted_config,
    )
    report_path = tmp_path / "r.json"
    dump_dir = tmp_path / "dump"
    exit_code = driver.main(
        [
            "--version",
            "world2026",
            "--output-dir",
            str(tmp_path),
            "--sd-grid",
            "0,50",
            "--m48",
            "--m48-arms",
            "m48_sep_wide",
            "--m48b",
            "--max-windows",
            "3",
            "--bootstrap-draws",
            "50",
            "--dump-predictions",
            str(dump_dir),
            "--report-path",
            str(report_path),
        ]
    )
    assert exit_code == 0
    report = json.loads(report_path.read_text())
    _assert_finite_or_none(report)
    decision = report["m48b_decision"]
    for key in (
        "adopted",
        "passing",
        "checks",
        "reason",
        "baseline",
        "coefficients_last_window",
        "coefficients_last_window_full",
        "region_side",
        "china_americas_gaps",
        "r5_skipped_events",
    ):
        assert key in decision
    assert decision["baseline"] == "m48_sep_wide"
    arms = ("m48b_resid", "m48b_resid_form", "m48b_resid_both")
    for arm in arms:
        assert arm in decision["checks"]
        assert "R1_cross_or_all_ci95_high_lt_0" in decision[
            "checks"
        ][arm]
        assert "R1_cross_ci95_high_lt_0" not in decision[
            "checks"
        ][arm]
        assert arm in decision["coefficients_last_window_full"]
    assert set(report["bootstrap_m48b"].keys()) == {
        f"{arm}_minus_m48_sep_wide" for arm in arms
    }
    assert "R1_cross_ci95_high_lt_0" in report["m48_decision"][
        "checks"
    ]["m48_sep_wide"]
    all_names = ("sd0", "sd50", "m48_sep_wide", *arms)
    for name in all_names:
        assert (dump_dir / f"{name}_maps.csv").exists()
        assert (dump_dir / f"{name}_series.csv").exists()
    assert len(list(dump_dir.glob("*_maps.csv"))) == 6
    assert len(list(dump_dir.glob("*_series.csv"))) == 6


# parse_args exposes the M48c flags and rejects bad M48c arms.
def test_parse_args_m48c_flags():
    args = driver.parse_args([])
    assert args.m48c is False
    assert args.m48c_arms == (
        "m48c_xtemp,m48c_rsw,m48c_rsw_xtemp,m48c_lam03"
    )
    assert args.watch_matches == "753454"
    parsed = driver.parse_args(
        ["--m48c", "--m48c-arms", "m48c_xtemp"]
    )
    assert parsed.m48c is True
    assert parsed.m48c_arms == "m48c_xtemp"
    with pytest.raises(SystemExit):
        driver.parse_args(["--m48c-arms", "bogus"])
    with pytest.raises(SystemExit):
        driver.parse_args(["--m48c-arms", "m48_sep_wide"])


# build_configs appends the M48c arms after the m48_sep_wide baseline.
def test_build_configs_m48c(monkeypatch):
    def stub_sd_config(sd, l2_lambda, matches_df, maps_df, pms_df):
        """Build a stub SD config with a 13-column feature function.

        Args:
            sd: The region-offset prior SD.
            l2_lambda: The L2 regularization strength.
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            pms_df: Unused player-map-stats table.

        Returns:
            A deterministic stub ModelConfig.

        Raises:
            Nothing.
        """
        return region_splits.ModelConfig(
            name=driver.config_name(sd, l2_lambda),
            feature_fn=lambda rows: np.zeros((len(rows), 13)),
            l2_lambda=float(l2_lambda),
        )

    def stub_region_config(name, spec, matches_df, maps_df, pms_df):
        """Build a stub M48 config using the spec's name width.

        Args:
            name: The M48 arm name.
            spec: The region feature spec.
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            pms_df: Unused player-map-stats table.

        Returns:
            A deterministic stub ModelConfig.

        Raises:
            Nothing.
        """
        names = _shared.region_feature_names(spec)
        return region_splits.ModelConfig(
            name=name,
            feature_fn=lambda rows: np.zeros(
                (len(rows), len(names))
            ),
        )

    def stub_opponent_config(name, spec, matches_df, maps_df, pms_df):
        """Build a stub M48b config using the adjusted names width.

        Args:
            name: The M48b arm name.
            spec: The opponent-adjusted spec.
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            pms_df: Unused player-map-stats table.

        Returns:
            A deterministic stub ModelConfig.

        Raises:
            Nothing.
        """
        names = _shared.opponent_adjusted_feature_names(spec)
        return region_splits.ModelConfig(
            name=name,
            feature_fn=lambda rows: np.zeros(
                (len(rows), len(names))
            ),
        )

    monkeypatch.setattr(driver, "make_sd_config", stub_sd_config)
    monkeypatch.setattr(
        driver, "make_region_feature_config", stub_region_config
    )
    monkeypatch.setattr(
        driver, "make_opponent_adjusted_config", stub_opponent_config
    )
    tables = (None, None, None, None, None)
    args = driver.parse_args(["--sd-grid", "0,50", "--m48c"])
    configs = driver.build_configs(args, tables)
    names = [config.name for config in configs]
    assert names == [
        "sd0",
        "sd50",
        "m48_sep_wide",
        "m48c_xtemp",
        "m48c_rsw",
        "m48c_rsw_xtemp",
        "m48c_lam03",
    ]
    args2 = driver.parse_args(
        [
            "--sd-grid",
            "0,50",
            "--m48b",
            "--m48b-arms",
            "m48b_resid",
            "--m48c",
        ]
    )
    names2 = [config.name for config in driver.build_configs(args2, tables)]
    assert names2.count("m48_sep_wide") == 1
    by_name = {config.name: config for config in configs}
    wide_names = _shared.region_feature_names(
        _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    )
    rsw = by_name["m48c_rsw"]
    assert rsw.l2_penalty_weights is not None
    assert len(rsw.l2_penalty_weights) == 14
    assert rsw.l2_penalty_weights[13] == 0.1
    assert by_name["m48c_lam03"].l2_lambda == 0.3
    assert by_name["m48c_xtemp"].cross_temperature_prior_sd == 0.5
    for name in ("m48c_xtemp", "m48c_rsw", "m48c_rsw_xtemp", "m48c_lam03"):
        config = by_name[name]
        assert config.feature_names == wide_names
        assert config.meta["name"] == name


# watch_match_block reports p_team1 and matches int/str match ids.
def test_watch_match_block_values():
    merged = pd.DataFrame(
        [
            {
                "match_id": "123",
                "map_index": 0,
                "map_name": "Lotus",
                "team1_id": 731,
                "team2_id": 11058,
                "outcome_ordinal": 3,
                "tmp_p0": 0.2,
                "tmp_p1": 0.3,
                "tmp_p2": 0.1,
                "tmp_p3": 0.4,
            },
            {
                "match_id": 456,
                "map_index": 1,
                "map_name": "Sunset",
                "team1_id": 731,
                "team2_id": 11058,
                "outcome_ordinal": 2,
                "tmp_p0": 0.1,
                "tmp_p1": 0.4,
                "tmp_p2": 0.2,
                "tmp_p3": 0.3,
            },
        ]
    )
    results = {"cfg": {"_merged": merged}}
    watch = driver.watch_match_block(
        results, ["123", "456", "999"]
    )
    assert watch["cfg"]["123"][0]["p_team1"] == 0.2 + 0.3
    assert len(watch["cfg"]["456"]) == 1
    assert watch["cfg"]["456"][0]["p_team1"] == 0.1 + 0.4
    assert watch["cfg"]["999"] == []


# main runs end to end with M48c stubs and writes all decision blocks.
def test_main_end_to_end_m48c_stub(tmp_path, monkeypatch):
    tables = _e2e_tables()
    monkeypatch.setattr(
        driver,
        "load_tables",
        lambda output_dir, version: tables,
    )

    def stub_make_sd_config(
        sd, l2_lambda, matches_df, maps_df, pms_df
    ):
        """Build a stub SD config with deterministic 13-column features.

        Args:
            sd: The region-offset prior SD.
            l2_lambda: The L2 regularization strength.
            matches_df: Unused synthetic matches table.
            maps_df: Unused synthetic maps table.
            pms_df: Unused synthetic player-map-stats table.

        Returns:
            A ``region_splits.ModelConfig`` with a deterministic
            ``(n, 13)`` feature function.

        Raises:
            Nothing.
        """

        def feature_fn(rows):
            """Return a deterministic SD-dependent 13-column matrix.

            Args:
                rows: The feature-row table.

            Returns:
                An ``(n, 13)`` float design matrix.

            Raises:
                Nothing.
            """
            n_rows = len(rows)
            matrix = np.zeros((n_rows, 13), dtype=float)
            outcomes = rows["outcome_ordinal"].to_numpy(dtype=float)
            matrix[:, 0] = (
                np.clip(outcomes, 0.0, None) - 1.5
            ) + 0.01 * float(sd)
            base = np.arange(n_rows, dtype=float)
            for column in range(1, 13):
                matrix[:, column] = 0.05 * np.sin(
                    base + column + float(sd)
                )
            return matrix

        return region_splits.ModelConfig(
            name=driver.config_name(sd, l2_lambda),
            feature_fn=feature_fn,
            l2_lambda=float(l2_lambda),
            meta={
                "region_offset_prior_sd": float(sd),
                "l2_lambda": float(l2_lambda),
            },
        )

    def stub_make_region_feature_config(
        name, spec, matches_df, maps_df, pms_df
    ):
        """Build a stub M48 config with deterministic wide features.

        Args:
            name: The M48 arm name.
            spec: The region feature spec.
            matches_df: Unused synthetic matches table.
            maps_df: Unused synthetic maps table.
            pms_df: Unused synthetic player-map-stats table.

        Returns:
            A ``region_splits.ModelConfig`` with a deterministic wide
            feature function.

        Raises:
            Nothing.
        """
        feature_names = _shared.region_feature_names(spec)

        def feature_fn(rows):
            """Return a deterministic wide design matrix.

            Args:
                rows: The feature-row table.

            Returns:
                An ``(n, p)`` float design matrix.

            Raises:
                Nothing.
            """
            n_rows = len(rows)
            width = len(feature_names)
            matrix = np.zeros((n_rows, width), dtype=float)
            outcomes = rows["outcome_ordinal"].to_numpy(dtype=float)
            offset = sum(ord(ch) for ch in name) % 11
            matrix[:, 0] = (
                np.clip(outcomes, 0.0, None) - 1.5
            ) + 0.01 * float(offset)
            base = np.arange(n_rows, dtype=float)
            for column in range(1, width):
                matrix[:, column] = 0.05 * np.sin(
                    base + column + float(offset)
                )
            return matrix

        return region_splits.ModelConfig(
            name=name,
            feature_fn=feature_fn,
            l2_lambda=1.0,
            meta={
                "feature_set": name,
                "fold_prior_sd": float(spec.fold_prior_sd),
                "tau_all": float(spec.tau_all),
                "tau_season": float(spec.tau_season),
                "include_cross_elo": bool(spec.include_cross_elo),
                "l2_lambda": 1.0,
            },
            feature_names=feature_names,
        )

    real_make_model_form = driver.make_model_form_config

    def stub_make_model_form_config(
        name, form, matches_df, maps_df, pms_df
    ):
        """Wrap the real M48c factory with deterministic features.

        Args:
            name: The M48c arm name.
            form: The model form spec.
            matches_df: Unused synthetic matches table.
            maps_df: Unused synthetic maps table.
            pms_df: Unused synthetic player-map-stats table.

        Returns:
            The real ``ModelConfig`` with a deterministic width-14
            ``feature_fn`` substituted.

        Raises:
            Nothing (the real factory's ``ValueError`` propagates).
        """
        config = real_make_model_form(
            name, form, matches_df, maps_df, pms_df
        )

        def feature_fn(rows):
            """Return a deterministic 14-column design matrix.

            Args:
                rows: The feature-row table.

            Returns:
                An ``(n, 14)`` float design matrix.

            Raises:
                Nothing.
            """
            n_rows = len(rows)
            matrix = np.zeros((n_rows, 14), dtype=float)
            outcomes = rows["outcome_ordinal"].to_numpy(dtype=float)
            offset = sum(ord(ch) for ch in name) % 7
            matrix[:, 0] = (
                np.clip(outcomes, 0.0, None) - 1.5
            ) + 0.01 * float(offset)
            base = np.arange(n_rows, dtype=float)
            for column in range(1, 14):
                matrix[:, column] = 0.05 * np.sin(
                    base + column + float(offset)
                )
            return matrix

        return dataclasses.replace(config, feature_fn=feature_fn)

    monkeypatch.setattr(
        driver, "make_sd_config", stub_make_sd_config
    )
    monkeypatch.setattr(
        driver,
        "make_region_feature_config",
        stub_make_region_feature_config,
    )
    monkeypatch.setattr(
        driver,
        "make_model_form_config",
        stub_make_model_form_config,
    )
    report_path = tmp_path / "r.json"
    dump_dir = tmp_path / "d"
    exit_code = driver.main(
        [
            "--version",
            "world2026",
            "--output-dir",
            str(tmp_path),
            "--sd-grid",
            "0,50",
            "--m48c",
            "--max-windows",
            "3",
            "--bootstrap-draws",
            "50",
            "--dump-predictions",
            str(dump_dir),
            "--report-path",
            str(report_path),
        ]
    )
    assert exit_code == 0
    report = json.loads(report_path.read_text())
    _assert_finite_or_none(report)
    arms = (
        "m48c_xtemp",
        "m48c_rsw",
        "m48c_rsw_xtemp",
        "m48c_lam03",
    )
    assert set(report["bootstrap_m48c"].keys()) == {
        f"{arm}_minus_m48_sep_wide" for arm in arms
    }
    decision = report["m48c_decision"]
    for key in (
        "adopted",
        "passing",
        "checks",
        "reason",
        "baseline",
        "region_side",
        "china_americas_gaps",
        "r5_skipped_events",
        "coefficients_last_window_full",
        "calibration",
        "cross_temperatures",
        "watch_matches",
        "adopted_model_form",
    ):
        assert key in decision
    assert decision["baseline"] == "m48_sep_wide"
    assert set(decision["cross_temperatures"].keys()) == {
        "m48c_xtemp",
        "m48c_rsw_xtemp",
    }
    assert decision["adopted_model_form"] in _shared.MODEL_FORM_SPECS
    for arm in arms:
        assert arm in decision["checks"]
        assert "R1_cross_or_all_ci95_high_lt_0" in decision[
            "checks"
        ][arm]
        assert "R1_cross_ci95_high_lt_0" not in decision[
            "checks"
        ][arm]
    all_names = ("sd0", "sd50", "m48_sep_wide", *arms)
    for name in all_names:
        assert (dump_dir / f"{name}_maps.csv").exists()
        assert (dump_dir / f"{name}_series.csv").exists()
    assert len(list(dump_dir.glob("*_maps.csv"))) == 7
    assert len(list(dump_dir.glob("*_series.csv"))) == 7


def test_make_model_form_config_initial_ratings_hook(monkeypatch):
    # The D8 hook: a non-None initial_ratings mapping is closed over and
    # passed into build_region_feature_matrix and adds
    # "cold_start_prior": true to meta; None keeps meta identical to
    # the pre-hook meta and passes initial_ratings=None.
    calls = []

    def fake_build(rows, matches, maps, pms, spec, *,
                   initial_ratings=None,
                   cold_impute_policy=None):
        """Record the mapping and return a dummy matrix.

        Args:
            rows: Unused row table.
            matches: Unused matches table.
            maps: Unused maps table.
            pms: Unused player-map-stats table.
            spec: Unused region spec.
            initial_ratings: The recorded cold-start mapping.
            cold_impute_policy: Unused cold-impute policy.

        Returns:
            A ``(len(rows), p)`` zero matrix.

        Raises:
            Nothing.
        """
        calls.append(initial_ratings)
        width = len(_shared.region_feature_names(spec))
        return np.zeros((len(rows), width), dtype=float)

    monkeypatch.setattr(
        _shared, "build_region_feature_matrix", fake_build
    )
    form = _shared.MODEL_FORM_SPECS["m48_sep_wide"]
    rows = pd.DataFrame({"x": [1, 2]})
    plain = driver.make_model_form_config(
        "m48_sep_wide", form, None, None, None,
        cold_impute_policy=None,
    )
    without = plain.feature_fn(rows)
    assert without.shape == (2, 14)
    assert calls[-1] is None
    expected_keys = set(_shared.model_form_to_dict("m48_sep_wide"))
    expected_keys |= {"fold_prior_sd", "tau_all", "tau_season"}
    assert set(plain.meta) == expected_keys
    assert "cold_start_prior" not in plain.meta
    mapping = {"k1": 1620.0}
    hooked = driver.make_model_form_config(
        "m48_sep_wide", form, None, None, None,
        initial_ratings=mapping,
        cold_impute_policy=None,
    )
    hooked.feature_fn(rows)
    assert calls[-1] == mapping
    assert hooked.meta["cold_start_prior"] is True
    assert set(hooked.meta) == expected_keys | {"cold_start_prior"}
    assert {
        key: value for key, value in hooked.meta.items()
        if key != "cold_start_prior"
    } == plain.meta


def test_make_model_form_config_season_policy_and_half_life(
    monkeypatch,
):
    # Both None leaves meta/penalty/features unchanged; set values are
    # closed over into build_region_feature_matrix and recorded in meta.
    calls = []

    def fake_build(
        rows,
        matches,
        maps,
        pms,
        spec,
        *,
        initial_ratings=None,
        season_policy=None,
        cold_impute_policy=None,
    ):
        """Record closed-over kwargs and return a dummy matrix.

        Args:
            rows: Unused row table.
            matches: Unused matches table.
            maps: Unused maps table.
            pms: Unused player-map-stats table.
            spec: The region spec (used for output width).
            initial_ratings: Recorded cold-start mapping.
            season_policy: Recorded season policy.
            cold_impute_policy: Unused cold-impute policy.

        Returns:
            A ``(len(rows), p)`` zero matrix.

        Raises:
            Nothing.
        """
        calls.append(
            {
                "initial_ratings": initial_ratings,
                "season_policy": season_policy,
            }
        )
        width = len(_shared.region_feature_names(spec))
        return np.zeros((len(rows), width), dtype=float)

    monkeypatch.setattr(
        _shared, "build_region_feature_matrix", fake_build
    )
    form = _shared.MODEL_FORM_SPECS["m48_sep_wide"]
    rows = pd.DataFrame({"x": [1, 2, 3]})
    plain = driver.make_model_form_config(
        "m48_sep_wide", form, None, None, None
    )
    none_kwargs = driver.make_model_form_config(
        "m48_sep_wide",
        form,
        None,
        None,
        None,
        season_policy=None,
        half_life_days=None,
    )
    assert none_kwargs.meta == plain.meta
    assert none_kwargs.l2_penalty_weights == plain.l2_penalty_weights
    assert none_kwargs.half_life_days is None
    assert np.array_equal(
        none_kwargs.feature_fn(rows), plain.feature_fn(rows)
    )
    assert calls[-1]["season_policy"] is None
    policy = elo.SeasonPolicy(
        regress_fraction=0.25, boost_k_multiplier=1.5, boost_maps=6
    )
    set_kwargs = driver.make_model_form_config(
        "m48_sep_wide",
        form,
        None,
        None,
        None,
        season_policy=policy,
        half_life_days=90.0,
    )
    assert set_kwargs.l2_penalty_weights == plain.l2_penalty_weights
    assert set_kwargs.half_life_days == 90.0
    assert set_kwargs.meta["season_policy"] == {
        "regress_fraction": 0.25,
        "boost_k_multiplier": 1.5,
        "boost_maps": 6,
    }
    assert set_kwargs.meta["half_life_days"] == 90.0
    expected_keys = set(plain.meta) | {
        "season_policy",
        "half_life_days",
    }
    assert set(set_kwargs.meta) == expected_keys
    set_kwargs.feature_fn(rows)
    assert calls[-1]["season_policy"] == policy
    with pytest.raises(ValueError):
        driver.make_model_form_config(
            "m48_sep_wide",
            form,
            None,
            None,
            None,
            season_policy={"regress_fraction": 0.1},
        )


def test_make_model_form_config_map_scope_policy(monkeypatch):
    # None leaves meta and the call kwarg-free; a policy is closed over
    # into build_region_feature_matrix and recorded in meta; invalid
    # policies raise ValueError.
    calls = []

    def fake_build(
        rows,
        matches,
        maps,
        pms,
        spec,
        *,
        initial_ratings=None,
        season_policy=None,
        map_scope_policy=None,
        cold_impute_policy=None,
    ):
        """Record closed-over kwargs and return a dummy matrix.

        Args:
            rows: Unused row table.
            matches: Unused matches table.
            maps: Unused maps table.
            pms: Unused player-map-stats table.
            spec: The region spec (used for output width).
            initial_ratings: Recorded cold-start mapping.
            season_policy: Recorded Elo season policy.
            map_scope_policy: Recorded map-scope policy.
            cold_impute_policy: Unused cold-impute policy.

        Returns:
            A ``(len(rows), p)`` zero matrix.

        Raises:
            Nothing.
        """
        calls.append(
            {
                "initial_ratings": initial_ratings,
                "season_policy": season_policy,
                "map_scope_policy": map_scope_policy,
            }
        )
        width = len(_shared.region_feature_names(spec))
        return np.zeros((len(rows), width), dtype=float)

    monkeypatch.setattr(
        _shared, "build_region_feature_matrix", fake_build
    )
    form = _shared.MODEL_FORM_SPECS["m48_sep_wide"]
    rows = pd.DataFrame({"x": [1, 2]})
    plain = driver.make_model_form_config(
        "m48_sep_wide", form, None, None, None
    )
    none_policy = driver.make_model_form_config(
        "m48_sep_wide",
        form,
        None,
        None,
        None,
        map_scope_policy=None,
    )
    assert none_policy.meta == plain.meta
    assert "map_scope_policy" not in none_policy.meta
    none_policy.feature_fn(rows)
    assert calls[-1]["map_scope_policy"] is None
    policy = MapScopePolicy("stint", 0.25)
    with_policy = driver.make_model_form_config(
        "m48_sep_wide",
        form,
        None,
        None,
        None,
        map_scope_policy=policy,
    )
    assert with_policy.meta["map_scope_policy"] == {
        "scope": "stint",
        "discount": 0.25,
    }
    assert set(with_policy.meta) == set(plain.meta) | {
        "map_scope_policy"
    }
    with_policy.feature_fn(rows)
    assert calls[-1]["map_scope_policy"] == policy
    for bad in ("era", {"scope": "era"}):
        with pytest.raises(ValueError):
            driver.make_model_form_config(
                "m48_sep_wide",
                form,
                None,
                None,
                None,
                map_scope_policy=bad,
            )


def test_make_model_form_config_roster_churn_policy(monkeypatch):
    # None leaves meta and the call kwarg-free; a policy is closed over
    # into build_region_feature_matrix and recorded in meta; invalid
    # policies raise ValueError.
    calls = []

    def fake_build(
        rows,
        matches,
        maps,
        pms,
        spec,
        *,
        initial_ratings=None,
        season_policy=None,
        map_scope_policy=None,
        roster_churn_policy=None,
        cold_impute_policy=None,
    ):
        """Record closed-over kwargs and return a dummy matrix.

        Args:
            rows: Unused row table.
            matches: Unused matches table.
            maps: Unused maps table.
            pms: Unused player-map-stats table.
            spec: The region spec (used for output width).
            initial_ratings: Recorded cold-start mapping.
            season_policy: Recorded Elo season policy.
            map_scope_policy: Recorded map-scope policy.
            roster_churn_policy: Recorded roster-churn policy.
            cold_impute_policy: Unused cold-impute policy.

        Returns:
            A ``(len(rows), p)`` zero matrix.

        Raises:
            Nothing.
        """
        calls.append(
            {
                "initial_ratings": initial_ratings,
                "season_policy": season_policy,
                "map_scope_policy": map_scope_policy,
                "roster_churn_policy": roster_churn_policy,
            }
        )
        width = len(_shared.region_feature_names(spec))
        return np.zeros((len(rows), width), dtype=float)

    monkeypatch.setattr(
        _shared, "build_region_feature_matrix", fake_build
    )
    form = _shared.MODEL_FORM_SPECS["m48_sep_wide"]
    rows = pd.DataFrame({"x": [1, 2]})
    plain = driver.make_model_form_config(
        "m48_sep_wide", form, None, None, None
    )
    none_policy = driver.make_model_form_config(
        "m48_sep_wide",
        form,
        None,
        None,
        None,
        roster_churn_policy=None,
    )
    assert none_policy.meta == plain.meta
    assert "roster_churn_policy" not in none_policy.meta
    none_policy.feature_fn(rows)
    assert calls[-1]["roster_churn_policy"] is None
    policy = RosterChurnPolicy(
        30.0,
        roster_overrides=(("m1", 1, ("a", "b", "c", "d", "e")),),
    )
    with_policy = driver.make_model_form_config(
        "m48_sep_wide",
        form,
        None,
        None,
        None,
        roster_churn_policy=policy,
    )
    assert with_policy.meta["roster_churn_policy"] == {
        "half_life_days": 30.0,
        "strict_opener": False,
        "n_roster_overrides": 1,
    }
    assert set(with_policy.meta) == set(plain.meta) | {
        "roster_churn_policy"
    }
    with_policy.feature_fn(rows)
    assert calls[-1]["roster_churn_policy"] == policy
    inf_policy = RosterChurnPolicy(math.inf, strict_opener=True)
    with_inf = driver.make_model_form_config(
        "m48_sep_wide",
        form,
        None,
        None,
        None,
        roster_churn_policy=inf_policy,
    )
    assert with_inf.meta["roster_churn_policy"] == {
        "half_life_days": "inf",
        "strict_opener": True,
        "n_roster_overrides": 0,
    }
    for bad in ("churn", {"half_life_days": 30.0}):
        with pytest.raises(ValueError):
            driver.make_model_form_config(
                "m48_sep_wide",
                form,
                None,
                None,
                None,
                roster_churn_policy=bad,
            )


def test_make_model_form_config_churn_elo_policy(monkeypatch):
    # None leaves meta and the call kwarg-free; a policy is closed over
    # into build_region_feature_matrix and recorded in meta; invalid
    # policies raise ValueError.
    calls = []

    def fake_build(
        rows,
        matches,
        maps,
        pms,
        spec,
        *,
        initial_ratings=None,
        season_policy=None,
        map_scope_policy=None,
        roster_churn_policy=None,
        churn_elo_policy=None,
        cold_impute_policy=None,
    ):
        """Record closed-over kwargs and return a dummy matrix.

        Args:
            rows: Unused row table.
            matches: Unused matches table.
            maps: Unused maps table.
            pms: Unused player-map-stats table.
            spec: The region spec (used for output width).
            initial_ratings: Recorded cold-start mapping.
            season_policy: Recorded Elo season policy.
            map_scope_policy: Recorded map-scope policy.
            roster_churn_policy: Recorded roster-churn policy.
            churn_elo_policy: Recorded churn-Elo policy.
            cold_impute_policy: Unused cold-impute policy.

        Returns:
            A ``(len(rows), p)`` zero matrix.

        Raises:
            Nothing.
        """
        calls.append(
            {
                "initial_ratings": initial_ratings,
                "season_policy": season_policy,
                "map_scope_policy": map_scope_policy,
                "roster_churn_policy": roster_churn_policy,
                "churn_elo_policy": churn_elo_policy,
            }
        )
        width = len(_shared.region_feature_names(spec))
        return np.zeros((len(rows), width), dtype=float)

    monkeypatch.setattr(
        _shared, "build_region_feature_matrix", fake_build
    )
    form = _shared.MODEL_FORM_SPECS["m48_sep_wide"]
    rows = pd.DataFrame({"x": [1, 2]})
    plain = driver.make_model_form_config(
        "m48_sep_wide", form, None, None, None
    )
    none_policy = driver.make_model_form_config(
        "m48_sep_wide",
        form,
        None,
        None,
        None,
        churn_elo_policy=None,
    )
    assert none_policy.meta == plain.meta
    assert "churn_elo_policy" not in none_policy.meta
    none_policy.feature_fn(rows)
    assert calls[-1]["churn_elo_policy"] is None
    policy = ChurnEloPolicy(
        0.5,
        roster_overrides=(("m1", 1, ("a", "b", "c", "d", "e")),),
    )
    with_policy = driver.make_model_form_config(
        "m48_sep_wide",
        form,
        None,
        None,
        None,
        churn_elo_policy=policy,
    )
    assert with_policy.meta["churn_elo_policy"] == {
        "rho": 0.5,
        "n_roster_overrides": 1,
    }
    assert set(with_policy.meta) == set(plain.meta) | {
        "churn_elo_policy"
    }
    with_policy.feature_fn(rows)
    assert calls[-1]["churn_elo_policy"] == policy
    for bad in ("churn", {"rho": 0.5}):
        with pytest.raises(ValueError):
            driver.make_model_form_config(
                "m48_sep_wide",
                form,
                None,
                None,
                None,
                churn_elo_policy=bad,
            )


def test_make_model_form_config_player_continuity_policy(monkeypatch):
    # None leaves meta and the call kwarg-free; a policy is closed over
    # into build_region_feature_matrix and recorded in meta; an invalid
    # policy raises ValueError.
    calls = []

    def fake_build(
        rows,
        matches,
        maps,
        pms,
        spec,
        *,
        initial_ratings=None,
        season_policy=None,
        map_scope_policy=None,
        roster_churn_policy=None,
        churn_elo_policy=None,
        player_continuity_policy=None,
        cold_impute_policy=None,
    ):
        """Record closed-over kwargs and return a dummy matrix.

        Args:
            rows: Unused row table.
            matches: Unused matches table.
            maps: Unused maps table.
            pms: Unused player-map-stats table.
            spec: The region spec (used for output width).
            initial_ratings: Recorded cold-start mapping.
            season_policy: Recorded Elo season policy.
            map_scope_policy: Recorded map-scope policy.
            roster_churn_policy: Recorded roster-churn policy.
            churn_elo_policy: Recorded churn-Elo policy.
            player_continuity_policy: Recorded player-continuity policy.
            cold_impute_policy: Unused cold-impute policy.

        Returns:
            A ``(len(rows), p)`` zero matrix.

        Raises:
            Nothing.
        """
        calls.append(
            {
                "initial_ratings": initial_ratings,
                "season_policy": season_policy,
                "map_scope_policy": map_scope_policy,
                "roster_churn_policy": roster_churn_policy,
                "churn_elo_policy": churn_elo_policy,
                "player_continuity_policy": player_continuity_policy,
            }
        )
        width = len(_shared.region_feature_names(spec))
        return np.zeros((len(rows), width), dtype=float)

    monkeypatch.setattr(
        _shared, "build_region_feature_matrix", fake_build
    )
    form = _shared.MODEL_FORM_SPECS["m48_sep_wide"]
    rows = pd.DataFrame({"x": [1, 2]})
    plain = driver.make_model_form_config(
        "m48_sep_wide", form, None, None, None
    )
    none_policy = driver.make_model_form_config(
        "m48_sep_wide",
        form,
        None,
        None,
        None,
        player_continuity_policy=None,
    )
    assert none_policy.meta == plain.meta
    assert "player_continuity_policy" not in none_policy.meta
    none_policy.feature_fn(rows)
    assert calls[-1]["player_continuity_policy"] is None
    policy = PlayerContinuityPolicy("young", "previous_match")
    with_policy = driver.make_model_form_config(
        "m48_sep_wide",
        form,
        None,
        None,
        None,
        player_continuity_policy=policy,
    )
    assert with_policy.meta["player_continuity_policy"] == {
        "scope": "young",
        "roster_source": "previous_match",
    }
    assert set(with_policy.meta) == set(plain.meta) | {
        "player_continuity_policy"
    }
    with_policy.feature_fn(rows)
    assert calls[-1]["player_continuity_policy"] == policy
    for bad in ("all", {"scope": "all"}, 3):
        with pytest.raises(ValueError):
            driver.make_model_form_config(
                "m48_sep_wide",
                form,
                None,
                None,
                None,
                player_continuity_policy=bad,
            )


def test_make_model_form_config_cold_impute_hook(monkeypatch):
    # Task 160: a non-None cold_impute_policy is closed over and
    # forwarded to build_region_feature_matrix and adds a "cold_impute"
    # meta list; None leaves meta identical and forwards None. A
    # non-policy object raises TypeError.
    from features import cold_impute

    calls = []

    def fake_build(
        rows,
        matches,
        maps,
        pms,
        spec,
        *,
        initial_ratings=None,
        cold_impute_policy=None,
    ):
        """Record the closed-over cold-impute policy and return zeros.

        Args:
            rows: Unused row table.
            matches: Unused matches table.
            maps: Unused maps table.
            pms: Unused player-map-stats table.
            spec: Unused region spec.
            initial_ratings: The forwarded priors mapping.
            cold_impute_policy: The recorded cold-impute policy.

        Returns:
            A ``(len(rows), width)`` zero float matrix.

        Raises:
            Nothing.
        """
        calls.append(
            {
                "initial_ratings": initial_ratings,
                "cold_impute_policy": cold_impute_policy,
            }
        )
        width = len(_shared.region_feature_names(spec))
        return np.zeros((len(rows), width), dtype=float)

    monkeypatch.setattr(
        _shared, "build_region_feature_matrix", fake_build
    )
    form = _shared.MODEL_FORM_SPECS["m48_sep_wide"]
    rows = pd.DataFrame({"x": [1, 2]})
    plain = driver.make_model_form_config(
        "m48_sep_wide", form, None, None, None,
        cold_impute_policy=None,
    )
    plain.feature_fn(rows)
    assert calls[-1]["cold_impute_policy"] is None
    expected_keys = set(_shared.model_form_to_dict("m48_sep_wide"))
    expected_keys |= {"fold_prior_sd", "tau_all", "tau_season"}
    assert set(plain.meta) == expected_keys
    assert "cold_impute" not in plain.meta
    policy = cold_impute.ColdImputePolicy.from_mapping(
        {"map_win_rate_diff": 0.0123, "first_blood_diff": -0.004}
    )
    hooked = driver.make_model_form_config(
        "m48_sep_wide",
        form,
        None,
        None,
        None,
        cold_impute_policy=policy,
    )
    hooked.feature_fn(rows)
    assert calls[-1]["cold_impute_policy"] is policy
    assert hooked.meta["cold_impute"] == [
        ["map_win_rate_diff", 0.0123],
        ["first_blood_diff", -0.004],
    ]
    assert set(hooked.meta) == expected_keys | {"cold_impute"}
    with pytest.raises(TypeError):
        driver.make_model_form_config(
            "m48_sep_wide",
            form,
            None,
            None,
            None,
            cold_impute_policy="not-a-policy",
        )
