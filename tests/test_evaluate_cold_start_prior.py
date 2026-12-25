"""Tests for the cold-start prior backtest driver (M55c1, task 143).

Fast tests cover the pre-registered adoption rule truth table, the
five subset masks, the report-path guard, and a synthetic end-to-end
smoke run (stubbed feature matrix, ``--no-exploratory``, small draws)
that asserts the report keys and that the flat arm equals a plain
``make_model_form_config`` run. The slow real-data test checks that
``compute_cold_start_priors`` on the world tables + ``data/tier2``
yields 15 finite priors and that every used appearance/map date is
strictly before its key's ``t_k``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivers import audit_tier2_coverage as audit
from drivers import cold_start_priors as dsp
from drivers import evaluate_cold_start_prior as driver
from drivers import tier2_data
from evaluation import region_splits
from models import _shared
from utils import asof

_REPO_ROOT = Path(__file__).resolve().parents[1]

_T2_MATCH_COLS = [
    "match_id", "event_id", "date", "region", "team1_id", "team1_name",
    "team2_id", "team2_name",
]
_T2_MAP_COLS = ["match_id", "map_index", "team1_score", "team2_score"]
_T2_ROSTER_COLS = ["match_id", "team_id", "player_id"]


def _real_world_tier2_available() -> bool:
    """Report whether the real world tables and tier-2 artifact exist.

    Args:
        Nothing.

    Returns:
        ``True`` when ``data/world/matches.parquet`` and
        ``data/tier2/tier2_manifest.json`` exist under the repo root,
        else ``False``.

    Raises:
        Nothing.
    """
    return (
        (_REPO_ROOT / "data" / "world" / "matches.parquet").exists()
        and (
            _REPO_ROOT / "data" / "tier2" / "tier2_manifest.json"
        ).exists()
    )


def _assert_finite_or_none(value, path="root"):
    """Assert every float in a nested JSON value is finite or None.

    Args:
        value: The nested value to inspect.
        path: The dotted path used in failure messages.

    Returns:
        Nothing.

    Raises:
        AssertionError: If a float is NaN/inf or a non-JSON type is
            encountered.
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


def test_decide_adoption_truth_table():
    # reject iff ci95_low > 0 on P (clearly worse) or on O (overall
    # regression); a CI spanning or below 0 adopts; 0.0 is not > 0.
    both_above = driver.decide_adoption(
        {"ci95_low": 0.01, "ci95_high": 0.02},
        {"ci95_low": 0.01, "ci95_high": 0.03},
    )
    assert both_above["clearly_worse"] is True
    assert both_above["overall_regression"] is True
    assert both_above["verdict"] == "reject"
    assert both_above["primary"]["ci95_low"] == 0.01
    primary_only = driver.decide_adoption(
        {"ci95_low": 0.005, "ci95_high": 0.02},
        {"ci95_low": -0.01, "ci95_high": 0.0},
    )
    assert primary_only["clearly_worse"] is True
    assert primary_only["overall_regression"] is False
    assert primary_only["verdict"] == "reject"
    overall_only = driver.decide_adoption(
        {"ci95_low": -0.02, "ci95_high": 0.01},
        {"ci95_low": 0.002, "ci95_high": 0.01},
    )
    assert overall_only["clearly_worse"] is False
    assert overall_only["overall_regression"] is True
    assert overall_only["verdict"] == "reject"
    spanning = driver.decide_adoption(
        {"ci95_low": -0.01, "ci95_high": 0.02},
        {"ci95_low": -0.01, "ci95_high": 0.02},
    )
    assert spanning["verdict"] == "adopt"
    below = driver.decide_adoption(
        {"ci95_low": -0.03, "ci95_high": -0.01},
        {"ci95_low": -0.02, "ci95_high": -0.001},
    )
    assert below["verdict"] == "adopt"
    zero_low = driver.decide_adoption(
        {"ci95_low": 0.0, "ci95_high": 0.01},
        {"ci95_low": 0.0, "ci95_high": 0.01},
    )
    assert zero_low["verdict"] == "adopt"
    with pytest.raises(ValueError):
        driver.decide_adoption({}, {"ci95_low": 0.0})
    with pytest.raises(ValueError):
        driver.decide_adoption(
            {"ci95_low": None}, {"ci95_low": 0.0}
        )


def _subset_frame():
    """Build a small played-row frame for subset-mask tests.

    Returns:
        A ``DataFrame`` with ``match_id``, ``date``, ``team1_id`` and
        ``team2_id``; 11 rows exercising both-promoted, Trace, filler,
        and fourth-match rows.

    Raises:
        Nothing.
    """
    rows = [
        ("m0", "2026-07-01", "20603", "t0"),
        ("m1", "2026-07-02", "20603", "t0"),
        ("m2", "2026-07-03", "20603", "t0"),
        ("m3", "2026-07-04", "20603", "t0"),
        ("m4", "2026-07-05", "12784", "t1"),
        ("m5", "2026-07-06", "12784", "t1"),
        ("m6", "2026-07-07", "12784", "t1"),
        ("m7", "2026-07-08", "12784", "t1"),
        ("m8", "2026-07-09", "12685@701027", "t1"),
        ("m9", "2026-07-10", "t0", "t1"),
        ("m10", "2026-07-11", "20603", "12784"),
    ]
    return pd.DataFrame(
        rows, columns=["match_id", "date", "team1_id", "team2_id"]
    )


def test_subset_masks():
    # P = exactly one promoted side (both-promoted and Trace rows are
    # excluded); S1 = any D2 key; S2 = Trace; S3 = each promoted key's
    # first three matches (m0-m2 and m4-m6, not the 4th or m10).
    frame = _subset_frame()
    masks = driver.subset_masks(frame)
    assert set(masks) == {"P", "O", "S1", "S2", "S3"}
    p_indices = np.flatnonzero(masks["P"]).tolist()
    assert p_indices == [0, 1, 2, 3, 4, 5, 6, 7]
    assert masks["O"].tolist() == [True] * len(frame)
    s1_indices = np.flatnonzero(masks["S1"]).tolist()
    assert s1_indices == [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
    s2_indices = np.flatnonzero(masks["S2"]).tolist()
    assert s2_indices == [8]
    s3_indices = np.flatnonzero(masks["S3"]).tolist()
    assert s3_indices == [0, 1, 2, 4, 5, 6]


def test_report_path_guard(tmp_path):
    # The default path is the gitignored report name; an explicit path
    # ending in _model.json is rejected by resolve_report_path and by
    # main before any loading happens.
    default_path = driver.resolve_report_path(
        None, tmp_path, "world"
    )
    assert default_path == (
        tmp_path
        / "world"
        / "cold_start_prior_evaluation_report.json"
    )
    explicit = tmp_path / "custom.json"
    assert driver.resolve_report_path(
        explicit, tmp_path, "world"
    ) == explicit
    with pytest.raises(ValueError, match="_model.json"):
        driver.resolve_report_path(
            tmp_path / "x_model.json", tmp_path, "world"
        )
    with pytest.raises(ValueError, match="_model.json"):
        driver.main(
            ["--report-path", str(tmp_path / "x_model.json")]
        )


def _smoke_tables():
    """Build synthetic world tables for the driver smoke test.

    Twenty-five pre-eval matches (June 2026, the last an
    international cross-region map) establish team regions and a
    training set; five July eval matches (July 7-9 and 14-15)
    include the promoted keys ``20603``/``12784`` and Trace
    ``12685@701027`` as debut sides. Every match is a valid 2-0 Bo3
    with a known-veto sequence and cycling outcomes 0..3.

    Returns:
        A ``(matches_df, maps_df, labels_df, pms_df, veto_df)``
        5-tuple.

    Raises:
        Nothing.
    """
    pre_dates = pd.date_range("2026-06-01", periods=25, freq="D")
    eval_specs = [
        ("2026-07-07", "20603", "t0"),
        ("2026-07-08", "12784", "t2"),
        ("2026-07-09", "12685@701027", "t1"),
        ("2026-07-14", "20603", "t0"),
        ("2026-07-15", "12784", "t2"),
    ]
    match_rows = []
    map_rows = []
    label_rows = []
    veto_rows = []

    def _add(index, date, team1, team2, region, event_name):
        """Append one synthetic 2-0 Bo3 match and its rows.

        Args:
            index: Row index used for match id and outcome cycling.
            date: The ISO date string.
            team1: Team 1's id.
            team2: Team 2's id.
            region: The match region label.
            event_name: The event name.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        match_id = f"m{index:03d}"
        match_rows.append(
            {
                "match_id": match_id,
                "date": date,
                "event_name": event_name,
                "team1_id": team1,
                "team2_id": team2,
                "team1_name": f"Name {team1}",
                "team2_name": f"Name {team2}",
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
                    "team1_score": 13,
                    "team2_score": 8,
                    "winner": team1,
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

    for index, date in enumerate(pre_dates):
        if index == 24:
            _add(
                index,
                date.strftime("%Y-%m-%d"),
                "t0",
                "t4",
                "international",
                "Valorant Masters London 2026",
            )
        elif index % 2 == 0:
            _add(
                index,
                date.strftime("%Y-%m-%d"),
                f"t{index % 4}",
                f"t{(index + 1) % 4}",
                "emea",
                "League EMEA",
            )
        else:
            _add(
                index,
                date.strftime("%Y-%m-%d"),
                f"t{4 + index % 4}",
                f"t{4 + (index + 1) % 4}",
                "americas",
                "League NA",
            )
    for offset, (date, team1, team2) in enumerate(eval_specs):
        _add(
            25 + offset, date, team1, team2, "emea", "League EMEA"
        )
    return (
        pd.DataFrame(match_rows),
        pd.DataFrame(map_rows),
        pd.DataFrame(label_rows),
        pd.DataFrame(
            columns=[
                "match_id", "map_index", "player_id", "team_name",
            ]
        ),
        pd.DataFrame(veto_rows),
    )


def _empty_compact():
    """Build an empty valid-shaped compact tier-2 artifact.

    Returns:
        A :class:`drivers.tier2_data.Tier2Compact` with zero rows.

    Raises:
        Nothing.
    """
    return tier2_data.Tier2Compact(
        matches=pd.DataFrame(columns=_T2_MATCH_COLS),
        maps=pd.DataFrame(columns=_T2_MAP_COLS),
        rosters=pd.DataFrame(columns=_T2_ROSTER_COLS),
        manifest={"schema_version": 1, "scope": "tier2"},
    )


def test_main_end_to_end_smoke(tmp_path, monkeypatch):
    # Synthetic end-to-end run with a stubbed feature matrix: asserts
    # every report key, non-empty priors/subsets, that only
    # elo_differential differs between flat and prior before the
    # debut cutoff, and that the report's flat arm equals a plain
    # make_model_form_config rolling run.
    tables = _smoke_tables()

    def fake_region_matrix(rows_df, matches_df, maps_df, pms_df, spec,
                           *, initial_ratings=None,
                           cold_impute_policy=None):
        """Return a deterministic initial_ratings-dependent matrix.

        Args:
            rows_df: The row table.
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            pms_df: Unused player-map-stats table.
            spec: The region feature spec (sets the column count).
            initial_ratings: Optional cold-start per-key mapping.
            cold_impute_policy: Unused (shifts strength columns only;
                this fake matrix is prior-independent outside column
                1).

        Returns:
            An ``(n, p)`` float matrix where column 1
            (``elo_differential``) depends on ``initial_ratings`` and
            every other column is deterministic and prior-independent.

        Raises:
            Nothing.
        """
        # The policy only shifts strength columns; the fake matrix is
        # deterministic and prior-independent outside column 1.
        del cold_impute_policy
        names = _shared.region_feature_names(spec)
        n_rows = len(rows_df)
        base = np.arange(n_rows, dtype=float)
        matrix = np.zeros((n_rows, len(names)), dtype=float)
        matrix[:, 0] = 0.05 * np.sin(base)
        mapping = initial_ratings or {}
        team1 = rows_df["team1_id"].astype(str).tolist()
        team2 = rows_df["team2_id"].astype(str).tolist()
        matrix[:, 1] = (
            np.array(
                [
                    mapping.get(a, 1500.0) - mapping.get(b, 1500.0)
                    for a, b in zip(team1, team2)
                ],
                dtype=float,
            )
            / 400.0
            + 0.01 * np.sin(base)
        )
        for column in range(2, len(names) - 1):
            matrix[:, column] = 0.05 * np.sin(base + column)
        return matrix

    monkeypatch.setattr(
        driver, "load_tables", lambda output_dir, version: tables
    )
    monkeypatch.setattr(
        driver, "load_compact", lambda tier2_dir: _empty_compact()
    )
    monkeypatch.setattr(
        _shared, "build_region_feature_matrix", fake_region_matrix
    )
    report_path = tmp_path / "report.json"
    exit_code = driver.main(
        [
            "--version",
            "world",
            "--output-dir",
            str(tmp_path),
            "--tier2-dir",
            str(tmp_path / "tier2"),
            "--prior-from",
            "2026-07-01",
            "--eval-start",
            "2026-07-06",
            "--bootstrap-draws",
            "50",
            "--report-path",
            str(report_path),
            "--no-exploratory",
        ]
    )
    assert exit_code == 0
    report = json.loads(report_path.read_text())
    for key in (
        "schema_version",
        "params",
        "prior_from",
        "eval_start",
        "n_windows",
        "priors",
        "priors_d4",
        "prior_change",
        "cohort",
        "subsets",
        "arms",
        "bootstrap",
        "per_team",
        "adoption",
        "feature_diff_check",
        "runtime_seconds",
        "caveats",
    ):
        assert key in report
    _assert_finite_or_none(report)
    assert report["n_windows"] == 2
    assert set(report["priors"]) == {
        "20603", "12784", "12685@701027",
    }
    assert report["subsets"]["P"] == {"n_maps": 8, "n_matches": 4}
    assert report["subsets"]["O"] == {"n_maps": 10, "n_matches": 5}
    assert report["subsets"]["S1"] == {"n_maps": 10, "n_matches": 5}
    assert report["subsets"]["S2"] == {"n_maps": 2, "n_matches": 1}
    assert report["subsets"]["S3"] == {"n_maps": 8, "n_matches": 4}
    assert set(report["priors_d4"]) == {
        "20603", "12784", "12685@701027",
    }
    change = report["prior_change"]
    assert set(change) == {
        "n_keys", "n_changed", "max_abs_diff", "per_key",
    }
    assert change["n_keys"] == 3
    assert len(change["per_key"]) == 3
    for entry in change["per_key"]:
        assert set(entry) == {"key", "prior_d4", "prior", "diff"}
        assert entry["diff"] == pytest.approx(
            entry["prior"] - entry["prior_d4"], abs=1e-12
        )
    assert set(report["arms"]) == {"flat", "prior", "prior_d4"}
    assert set(report["bootstrap"]) == {
        "prior_minus_flat",
        "prior_d4_minus_flat",
        "prior_minus_prior_d4",
    }
    assert report["adoption"]["verdict"] in {"adopt", "reject"}
    diff = report["feature_diff_check"]
    assert diff["early_rows_identical"] is True
    assert "elo_differential" in diff["differing_columns"]
    assert set(diff["differing_columns"]) <= {
        "elo_differential", "region_strength_diff",
    }
    assert len(diff["example_row"]["flat"]) == 14
    assert len(diff["example_row"]["prior"]) == 14
    # flat equals a plain make_model_form_config run over the same
    # windows, rows and features.
    matches_df, maps_df, labels_df, pms_df, veto_df = tables
    from drivers.evaluate_region_splits import (
        _align_map_predictions,
        _window_mask,
        build_feature_rows,
        make_model_form_config,
    )

    feature_rows, _series, _exc = build_feature_rows(
        matches_df, maps_df, labels_df, veto_df
    )
    played = feature_rows.loc[
        feature_rows["is_played"].to_numpy(dtype=bool)
    ].reset_index(drop=True)
    match_dates = matches_df[["match_id", "date"]].reset_index(
        drop=True
    )
    windows = region_splits.build_windows(
        match_dates, "2026-07-06", 7
    )
    parsed = asof.parse_date_column(played["date"])
    eval_rows = played[_window_mask(parsed, windows)].reset_index(
        drop=True
    )
    form = _shared.MODEL_FORM_SPECS[driver.ADOPTED_FORM]
    plain = make_model_form_config(
        driver.ADOPTED_FORM, form, matches_df, maps_df, pms_df
    )
    X_plain = plain.feature_fn(played)
    run = region_splits.run_rolling_evaluation(
        played, match_dates, windows, plain, X=X_plain
    )
    merged = _align_map_predictions(run["predictions"], eval_rows)
    probs = merged[
        [f"tmp_p{i}" for i in range(4)]
    ].to_numpy(dtype=float)
    y_values = merged["outcome_ordinal"].to_numpy(dtype=int)
    losses = region_splits.map_row_losses(probs, y_values)
    masks = driver.subset_masks(eval_rows)
    p_mean = float(losses["map_log_loss"][masks["P"]].mean())
    reported = report["arms"]["flat"]["P"]["temperature"][
        "map_log_loss"
    ]
    assert reported == pytest.approx(p_mean, abs=1e-12)
    # The prior arm's bootstrap point equals the reported arm mean
    # difference on P.
    point = report["bootstrap"]["prior_minus_flat"]["P"][
        "temperature"
    ]["map_log_loss"]["point"]
    prior_mean = report["arms"]["prior"]["P"]["temperature"][
        "map_log_loss"
    ]
    assert point == pytest.approx(prior_mean - p_mean, abs=1e-12)


@pytest.mark.slow
@pytest.mark.skipif(
    not _real_world_tier2_available(),
    reason="world tables or tier-2 compact artifact not present",
)
def test_real_world_priors_finite_and_as_of_clean():
    # On the real world + data/tier2 inputs, compute_cold_start_priors
    # yields 15 finite priors, and every used appearance and map date
    # is strictly before its key's t_k.
    from drivers.evaluate_region_splits import load_tables

    matches_df, maps_df, _labels_df, pms_df, _veto_df = load_tables(
        _REPO_ROOT / "data", "world"
    )
    compact = dsp.load_compact(_REPO_ROOT / "data" / "tier2")
    requests = dsp.debut_requests(
        matches_df, pms_df, dsp.COLD_START_PRIOR_FROM
    )
    assert len(requests) == 15
    priors = dsp.compute_cold_start_priors(
        requests, matches_df, maps_df, pms_df, compact
    )
    assert set(priors) == {request.key for request in requests}
    for prior in priors.values():
        assert math.isfinite(prior.prior)
        assert prior.region is not None
        assert prior.anchor - 200.0 <= prior.prior <= (
            prior.anchor + 200.0
        )
    appearances = dsp.build_appearances(
        matches_df, pms_df, compact
    )
    tier2_matches, tier2_maps, _dropped = dsp.tier2_elo_frames(
        compact
    )
    league_dates = asof.parse_date_column(matches_df["date"])
    tier2_dates = asof.parse_date_column(tier2_matches["date"])
    for request in requests:
        before = request.as_of
        last = audit.last_appearances(
            appearances, list(request.starters), before
        )
        for appearance in last.values():
            if appearance is None:
                continue
            assert pd.Timestamp(appearance["date"]) < before
        league_map_dates = dsp._map_dates_by_key(
            matches_df, maps_df, league_dates, before
        )
        for dates in league_map_dates.values():
            assert all(date < before for date in dates)
        tier2_map_dates = dsp._map_dates_by_key(
            tier2_matches, tier2_maps, tier2_dates, before
        )
        for dates in tier2_map_dates.values():
            assert all(date < before for date in dates)
