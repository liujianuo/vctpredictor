"""Tests for the M47.1b cross-region evaluation driver.

Builds a synthetic two-region dataset (emea + americas) with 28 train
matches before a cutoff and two international events after it, writes
it under ``tmp_path`` as a version directory, and exercises the driver
end to end: report keys, finite arm metrics, cross+same=all counts,
bootstrap determinism, event-only eval rows, and no ``*_model.json``
artifact creation.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas import Timedelta, Timestamp

from drivers import evaluate_cross_region as driver
from tests._shared import write_identity_table_1to1
from utils import splits

_CUTOFF = "2026-02-01T00:00:00"
_CHAMPIONS_EVENT = "Valorant Champions 2026"
_VALIDATION_EVENT = "Valorant Masters London 2026"

_TEAMS = {
    "E1": ("EchoOne", "emea"),
    "E2": ("EchoTwo", "emea"),
    "A1": ("AtlasOne", "americas"),
    "A2": ("AtlasTwo", "americas"),
}
_PLAYER = {"E1": "pE1", "E2": "pE2", "A1": "pA1", "A2": "pA2"}

_MATCH_COLUMNS = [
    "match_id",
    "url",
    "event_name",
    "date",
    "team1_name",
    "team1_id",
    "team2_name",
    "team2_id",
    "team1_score",
    "team2_score",
    "best_of",
    "status",
    "season",
    "region",
]
_MAP_COLUMNS = [
    "match_id",
    "map_index",
    "map_name",
    "team1_score",
    "team2_score",
    "winner",
    "team1_first_half_rounds",
    "team1_second_half_rounds",
    "team1_atk_rounds",
    "team1_def_rounds",
    "team2_first_half_rounds",
    "team2_second_half_rounds",
    "team2_atk_rounds",
    "team2_def_rounds",
]
_LABEL_COLUMNS = [
    "match_id",
    "map_index",
    "outcome_label",
    "outcome_ordinal",
]
_PMS_COLUMNS = [
    "match_id",
    "map_index",
    "player_name",
    "team_name",
    "rating",
    "acs",
    "first_kills",
    "first_deaths",
]


def _map_outcome(kind):
    """Return one map's score, round-detail and ordinal row fields.

    Args:
        kind: An integer modulo 4 selecting regulation/OT, team1/team2
            win and the matching four-way outcome ordinal.

    Returns:
        A dict with the map score/winner/round columns and the label
        ``outcome_ordinal``.

    Raises:
        Nothing.
    """
    if kind == 0:
        return {
            "team1_score": 13,
            "team2_score": 8,
            "winner": "team1",
            "t1_atk": 7,
            "t1_def": 6,
            "t2_atk": 3,
            "t2_def": 5,
            "outcome_ordinal": 0,
        }
    if kind == 1:
        return {
            "team1_score": 8,
            "team2_score": 13,
            "winner": "team2",
            "t1_atk": 3,
            "t1_def": 5,
            "t2_atk": 7,
            "t2_def": 6,
            "outcome_ordinal": 3,
        }
    if kind == 2:
        return {
            "team1_score": 14,
            "team2_score": 12,
            "winner": "team1",
            "t1_atk": 6,
            "t1_def": 6,
            "t2_atk": 6,
            "t2_def": 6,
            "outcome_ordinal": 1,
        }
    return {
        "team1_score": 12,
        "team2_score": 14,
        "winner": "team2",
        "t1_atk": 6,
        "t1_def": 6,
        "t2_atk": 6,
        "t2_def": 6,
        "outcome_ordinal": 2,
    }


def _synthetic_tables():
    """Build the synthetic two-region dataset for the driver tests.

    Returns:
        A ``(matches_df, maps_df, labels_df, pms_df)`` tuple: 24 league
        matches, 4 international warm-up matches before the cutoff, then
        4 Champions matches and 2 London validation matches after it.

    Raises:
        Nothing.
    """
    match_rows = []
    map_rows = []
    label_rows = []
    pms_rows = []
    specs = []
    base = Timestamp("2026-01-01T00:00:00")
    for i in range(12):
        specs.append(
            {
                "event": "VCT 2026: EMEA Stage 1",
                "date": (base + Timedelta(hours=i)).isoformat(),
                "t1": "E1",
                "t2": "E2",
                "region": "emea",
            }
        )
        specs.append(
            {
                "event": "VCT 2026: Americas Stage 1",
                "date": (base + Timedelta(hours=i + 12)).isoformat(),
                "t1": "A1",
                "t2": "A2",
                "region": "americas",
            }
        )
    specs.extend(
        [
            {
                "event": "Valorant Masters Santiago 2026",
                "date": "2026-01-20T10:00:00",
                "t1": "E1",
                "t2": "A1",
                "region": "international",
            },
            {
                "event": "Valorant Masters Santiago 2026",
                "date": "2026-01-20T12:00:00",
                "t1": "E2",
                "t2": "A2",
                "region": "international",
            },
            {
                "event": "Valorant Masters Santiago 2026",
                "date": "2026-01-21T10:00:00",
                "t1": "E1",
                "t2": "A2",
                "region": "international",
            },
            {
                "event": "Valorant Masters Santiago 2026",
                "date": "2026-01-21T12:00:00",
                "t1": "A1",
                "t2": "E2",
                "region": "international",
            },
            {
                "event": _CHAMPIONS_EVENT,
                "date": "2026-02-01T10:00:00",
                "t1": "E1",
                "t2": "A1",
                "region": "international",
            },
            {
                "event": _CHAMPIONS_EVENT,
                "date": "2026-02-01T12:00:00",
                "t1": "E2",
                "t2": "A2",
                "region": "international",
            },
            {
                "event": _CHAMPIONS_EVENT,
                "date": "2026-02-02T10:00:00",
                "t1": "E1",
                "t2": "E2",
                "region": "international",
            },
            {
                "event": _CHAMPIONS_EVENT,
                "date": "2026-02-02T12:00:00",
                "t1": "A1",
                "t2": "A2",
                "region": "international",
            },
            {
                "event": _VALIDATION_EVENT,
                "date": "2026-02-03T10:00:00",
                "t1": "E1",
                "t2": "A2",
                "region": "international",
            },
            {
                "event": _VALIDATION_EVENT,
                "date": "2026-02-03T12:00:00",
                "t1": "E1",
                "t2": "E2",
                "region": "international",
            },
        ]
    )
    specs = sorted(specs, key=lambda spec: spec["date"])
    for i, spec in enumerate(specs):
        match_id = f"m{i:03d}"
        t1, t2 = spec["t1"], spec["t2"]
        n1, _r1 = _TEAMS[t1]
        n2, _r2 = _TEAMS[t2]
        match_rows.append(
            {
                "match_id": match_id,
                "url": f"https://example.invalid/{match_id}",
                "event_name": spec["event"],
                "date": spec["date"],
                "team1_name": n1,
                "team1_id": t1,
                "team2_name": n2,
                "team2_id": t2,
                "team1_score": 2,
                "team2_score": 0,
                "best_of": "Bo3",
                "status": "completed",
                "season": 2026,
                "region": spec["region"],
            }
        )
        outcome = _map_outcome(i % 4)
        map_rows.append(
            {
                "match_id": match_id,
                "map_index": 0,
                "map_name": "Haven" if i % 2 == 0 else "Bind",
                "team1_score": outcome["team1_score"],
                "team2_score": outcome["team2_score"],
                "winner": (
                    n1
                    if outcome["winner"] == "team1"
                    else n2
                ),
                "team1_first_half_rounds": 0.0,
                "team1_second_half_rounds": 0.0,
                "team1_atk_rounds": outcome["t1_atk"],
                "team1_def_rounds": outcome["t1_def"],
                "team2_first_half_rounds": 0.0,
                "team2_second_half_rounds": 0.0,
                "team2_atk_rounds": outcome["t2_atk"],
                "team2_def_rounds": outcome["t2_def"],
            }
        )
        label_rows.append(
            {
                "match_id": match_id,
                "map_index": 0,
                "outcome_label": f"cat{outcome['outcome_ordinal']}",
                "outcome_ordinal": outcome["outcome_ordinal"],
            }
        )
        pms_rows.append(
            {
                "match_id": match_id,
                "map_index": 0,
                "player_name": _PLAYER[t1],
                "team_name": n1,
                "rating": 1.10,
                "acs": 210.0,
                "first_kills": 11,
                "first_deaths": 10,
            }
        )
        pms_rows.append(
            {
                "match_id": match_id,
                "map_index": 0,
                "player_name": _PLAYER[t2],
                "team_name": n2,
                "rating": 0.95,
                "acs": 180.0,
                "first_kills": 10,
                "first_deaths": 11,
            }
        )
    matches_df = pd.DataFrame(match_rows, columns=_MATCH_COLUMNS)
    maps_df = pd.DataFrame(map_rows, columns=_MAP_COLUMNS)
    labels_df = pd.DataFrame(label_rows, columns=_LABEL_COLUMNS)
    pms_df = pd.DataFrame(pms_rows, columns=_PMS_COLUMNS)
    return matches_df, maps_df, labels_df, pms_df


def _write_fixture(tmp_path):
    """Write the synthetic version directory under ``tmp_path``.

    Args:
        tmp_path: The pytest temporary directory.

    Returns:
        A ``(version_dir, matches_df, maps_df, labels_df, pms_df)``
        tuple.

    Raises:
        Nothing.
    """
    matches_df, maps_df, labels_df, pms_df = _synthetic_tables()
    version_dir = tmp_path / "world2026"
    version_dir.mkdir(parents=True, exist_ok=True)
    matches_df.to_parquet(version_dir / "matches.parquet", index=False)
    maps_df.to_parquet(version_dir / "maps.parquet", index=False)
    labels_df.to_parquet(version_dir / "labels.parquet", index=False)
    pms_df.to_parquet(
        version_dir / "player_map_stats.parquet", index=False
    )
    write_identity_table_1to1(version_dir, matches_df)
    return version_dir, matches_df, maps_df, labels_df, pms_df


def _run_driver(tmp_path, draws=50, seed=0):
    """Run the driver main against the synthetic fixture.

    Args:
        tmp_path: The fixture parent directory.
        draws: The bootstrap draw count.
        seed: The bootstrap RNG seed.

    Returns:
        The parsed JSON report dict.

    Raises:
        AssertionError: If the driver does not return 0.
    """
    _write_fixture(tmp_path)
    rc = driver.main(
        [
            "--output-dir",
            str(tmp_path),
            "--version",
            "world2026",
            "--cutoff",
            _CUTOFF,
            "--event-name",
            _CHAMPIONS_EVENT,
            "--validation-cutoff",
            _CUTOFF,
            "--validation-event",
            _VALIDATION_EVENT,
            "--bootstrap-draws",
            str(draws),
            "--seed",
            str(seed),
        ]
    )
    assert rc == 0
    report_path = (
        tmp_path
        / "world2026"
        / "cross_region_evaluation_report.json"
    )
    return json.loads(report_path.read_text(encoding="utf-8"))


def _assert_finite_metrics(metrics):
    """Assert every non-count metric value is finite or None.

    Args:
        metrics: A metrics dict.

    Returns:
        None.

    Raises:
        AssertionError: If a numeric value is non-finite.
    """
    for key, value in metrics.items():
        if key in ("n_maps", "n_matches"):
            assert isinstance(value, int)
        elif value is not None:
            assert np.isfinite(value), f"{key} is not finite: {value!r}"


def test_main_report_keys_metrics_and_counts(tmp_path):
    # The report has every top-level key, finite metrics, cross+same ==
    # all counts, expected arm sets, and no *_model.json artifacts.
    report = _run_driver(tmp_path)
    assert {
        "version",
        "config",
        "champions",
        "validation",
        "connectivity",
        "offset_trajectory",
        "runtime",
    }.issubset(report.keys())
    champs = report["champions"]
    validation = report["validation"]
    assert champs["event_name"] == _CHAMPIONS_EVENT
    assert validation["event_name"] == _VALIDATION_EVENT
    assert champs["n_eval_maps"] == 4
    assert champs["n_eval_matches"] == 4
    assert validation["n_eval_maps"] == 2
    assert validation["n_eval_matches"] == 2
    assert champs["n_train_matches"] >= 20
    assert validation["n_train_matches"] >= 20

    for window in (champs, validation):
        counts = window["subset_counts"]
        assert (
            counts["cross"]["n_maps"] + counts["same"]["n_maps"]
            == counts["all"]["n_maps"]
        )
        assert (
            counts["cross"]["n_matches"] + counts["same"]["n_matches"]
            == counts["all"]["n_matches"]
        )
        assert counts["cross"]["n_maps"] > 0
        assert counts["same"]["n_maps"] > 0
        assert set(counts.keys()) == {"all", "cross", "same"}

    four_way_arms = {
        "four_way_baseline",
        "ordinal_no_offset",
        "ordinal_offset",
        "ordinal_offset_temperature",
    }
    assert four_way_arms.issubset(champs["arms"].keys())
    assert "pure_elo" in champs["arms"]
    for arm in (
        "four_way_baseline",
        "ordinal_no_offset",
        "ordinal_offset",
        "ordinal_offset_temperature",
    ):
        for subset in ("all", "cross", "same"):
            _assert_finite_metrics(
                champs["arms"][arm]["metrics"][subset]
            )
    for sd_arm in champs["arms"]["pure_elo"].values():
        for subset in ("all", "cross", "same"):
            metrics = sd_arm["metrics"][subset]
            _assert_finite_metrics(metrics)
            assert metrics["binary_log_loss"] is not None
            assert metrics["binary_accuracy"] is not None
    for arm in ("ordinal_no_offset", "ordinal_offset"):
        assert set(champs["p_a_spread"][arm]) == {
            "min",
            "median",
            "max",
            "std",
        }
    assert (
        "ordinal_offset_temperature" in champs["p_a_spread"]
    )
    assert "ordinal_offset_lambda_grid" in validation["arms"]
    grid = validation["arms"]["ordinal_offset_lambda_grid"]
    assert grid["diagnostic_only"] is True
    assert set(grid["lambdas"].keys()) == {"1.0", "0.3", "0.1", "0.03"}
    for entry in grid["lambdas"].values():
        for subset in ("all", "cross", "same"):
            _assert_finite_metrics(entry["metrics"][subset])
    assert "ordinal_offset_lambda_grid" not in champs["arms"]

    for label in (
        "ordinal_offset_minus_ordinal_no_offset",
        "ordinal_offset_temperature_minus_ordinal_no_offset",
    ):
        assert label in champs["bootstrap"]
        for subset in ("all", "cross"):
            result = champs["bootstrap"][label][subset]
            for metric in ("log_loss", "rps"):
                assert np.isfinite(result[metric]["mean"])
                assert np.isfinite(result[metric]["ci95_low"])
                assert np.isfinite(result[metric]["ci95_high"])
                assert (
                    result[metric]["ci95_low"]
                    <= result[metric]["ci95_high"]
                )

    assert set(report["connectivity"].keys()) == {
        "champions",
        "validation",
    }
    for block in report["connectivity"].values():
        offsets = block["region_offsets"]
        assert offsets["n_cross_maps"] == 4
        assert offsets["n_cross_matches"] == 4
        assert offsets["is_connected"] is True
        assert set(offsets["offsets"].keys()) == {
            "americas",
            "emea",
        }
        team_graph = block["team_graph"]
        assert team_graph["n_components"] == 1
        assert team_graph["largest_component_size"] == 4

    trajectory = report["offset_trajectory"]
    assert [entry["date"] for entry in trajectory] == [
        "2026-02-01",
        "2026-02-02",
    ]
    for entry in trajectory:
        assert set(entry.keys()) == {"date", "offsets", "n_cross_maps"}

    runtime = report["runtime"]
    fit_cost = runtime["champions_fit_as_of_seconds"]
    assert fit_cost["total"] > 0.0
    assert set(fit_cost.keys()) == {
        "total",
        "splits",
        "train_matrix",
        "ordinal_fit",
        "oof_temperature",
    }
    single = runtime["single_row_feature_vector_seconds"]
    assert single["n_rows"] == 2
    for key in ("default_sd", "sd_zero"):
        assert single[key]["first_call_mean_seconds"] > 0.0
        assert single[key]["memoised_call_mean_seconds"] > 0.0

    assert not list(Path(tmp_path).rglob("*_model.json"))


def test_eval_rows_are_only_the_requested_event(tmp_path):
    # The window's eval rows are exactly the requested event's maps in
    # the test split, with tags applied.
    _, matches_df, maps_df, labels_df, _pms = _write_fixture(tmp_path)
    splits_df = splits.split_matches_before(matches_df, _CUTOFF)
    _train_rows, eval_rows = driver._build_window_rows(
        matches_df,
        maps_df,
        labels_df,
        splits_df,
        _CUTOFF,
        _CHAMPIONS_EVENT,
    )
    expected_ids = set(
        matches_df.loc[
            (matches_df["event_name"] == _CHAMPIONS_EVENT)
            & (matches_df["date"] >= _CUTOFF),
            "match_id",
        ]
    )
    assert set(eval_rows["match_id"]) == expected_ids
    assert len(eval_rows) == 4
    assert set(eval_rows["region_tag"]) == {"cross", "same"}
    assert list(eval_rows["region_tag"]).count("cross") == 2


def test_bootstrap_deterministic_for_fixed_seed(tmp_path):
    # The paired match-level bootstrap returns identical numbers for
    # the same seed and different numbers for a different seed.
    _, matches_df, maps_df, labels_df, _pms = _write_fixture(tmp_path)
    splits_df = splits.split_matches_before(matches_df, _CUTOFF)
    _train, eval_rows = driver._build_window_rows(
        matches_df,
        maps_df,
        labels_df,
        splits_df,
        _CUTOFF,
        _CHAMPIONS_EVENT,
    )
    n = len(eval_rows)
    losses_a = {
        "log_loss": np.linspace(0.5, 1.5, n),
        "rps": np.linspace(0.2, 0.8, n),
    }
    losses_b = {
        "log_loss": np.linspace(0.4, 1.4, n),
        "rps": np.linspace(0.1, 0.7, n),
    }
    comparisons = {"offset_minus_no_offset": ("a", "b")}
    arm_losses = {"a": losses_a, "b": losses_b}
    first = driver._bootstrap_block(
        eval_rows, arm_losses, comparisons, 200, 7
    )
    second = driver._bootstrap_block(
        eval_rows, arm_losses, comparisons, 200, 7
    )
    third = driver._bootstrap_block(
        eval_rows, arm_losses, comparisons, 200, 8
    )
    assert first == second
    assert first != third


def test_invalid_report_path_ending_model_json_raises(tmp_path):
    # A report path ending in _model.json is rejected before writing.
    _write_fixture(tmp_path)
    bad_path = tmp_path / "oops_model.json"
    with pytest.raises(ValueError, match="_model.json"):
        driver.main(
            [
                "--output-dir",
                str(tmp_path),
                "--version",
                "world2026",
                "--cutoff",
                _CUTOFF,
                "--event-name",
                _CHAMPIONS_EVENT,
                "--validation-cutoff",
                _CUTOFF,
                "--validation-event",
                _VALIDATION_EVENT,
                "--bootstrap-draws",
                "10",
                "--report-path",
                str(bad_path),
            ]
        )
    assert not bad_path.exists()
