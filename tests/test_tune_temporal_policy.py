"""Fast synthetic tests for drivers.tune_temporal_policy (task 147)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivers import tune_temporal_policy as driver
from evaluation import region_splits
from features.elo import SeasonPolicy
from models import _shared
from utils import asof


def _toy_tables(
    *,
    mutate_2026: bool = False,
    extra_2026: int = 0,
):
    """Build a tiny five-table corpus with 2025 warm-up/eval and 2026 rows.

    Args:
        mutate_2026: Whether to flip the 2026 outcomes (they must never
            affect any tuning output after truncation).
        extra_2026: Number of extra 2026 matches to append.

    Returns:
        A ``(matches, maps, labels, pms, veto)`` 5-tuple of DataFrames.

    Raises:
        Nothing.
    """
    dates = []
    start = pd.Timestamp("2025-11-01")
    for offset in range(30):
        dates.append(start + pd.Timedelta(days=offset))
    eval_start = pd.Timestamp("2025-12-01")
    for offset in range(28):
        dates.append(eval_start + pd.Timedelta(days=offset))
    for offset in range(4 + int(extra_2026)):
        dates.append(
            pd.Timestamp("2026-01-05") + pd.Timedelta(days=offset)
        )
    match_rows = []
    map_rows = []
    label_rows = []
    for index, date in enumerate(dates):
        match_id = f"m{index:03d}"
        team1 = f"T{index % 5}"
        team2 = f"T{(index + 1 + index // 7) % 5}"
        if team1 == team2:
            team2 = f"T{(index % 5 + 1) % 5}"
        match_rows.append(
            {
                "match_id": match_id,
                "date": date.strftime("%Y-%m-%d"),
                "team1_id": team1,
                "team2_id": team2,
                "status": "completed",
                "region": "emea",
            }
        )
        map_rows.append(
            {
                "match_id": match_id,
                "map_index": 0,
                "map_name": "Haven",
                "team1_score": 13,
                "team2_score": 8,
                "winner": team1,
            }
        )
        outcome = index % 4
        if mutate_2026 and date >= pd.Timestamp("2026-01-01"):
            outcome = (outcome + 1) % 4
        label_rows.append(
            {
                "match_id": match_id,
                "map_index": 0,
                "outcome_ordinal": outcome,
            }
        )
    matches = pd.DataFrame(match_rows)
    maps = pd.DataFrame(map_rows)
    labels = pd.DataFrame(label_rows)
    pms = pd.DataFrame(
        columns=[
            "match_id",
            "map_index",
            "first_kills",
            "first_deaths",
        ]
    )
    veto = pd.DataFrame(columns=["match_id"])
    return matches, maps, labels, pms, veto


def _fake_build_feature_rows(
    matches_df, maps_df, labels_df, veto_df
):
    """Build one feature row per truncated match from its label row.

    Args:
        matches_df: The truncated matches table.
        maps_df: The truncated maps table (unused).
        labels_df: The truncated labels table (outcome lookup).
        veto_df: The truncated veto table (unused).

    Returns:
        A ``(feature_rows, series_rows, exclusions)`` tuple.

    Raises:
        Nothing.
    """
    outcomes = {
        (row.match_id, int(row.map_index)): int(row.outcome_ordinal)
        for row in labels_df.itertuples(index=False)
    }
    rows = []
    for row in matches_df.itertuples(index=False):
        rows.append(
            {
                "match_id": row.match_id,
                "map_index": 0,
                "date": row.date,
                "team1_id": row.team1_id,
                "team2_id": row.team2_id,
                "map_name": "Haven",
                "outcome_ordinal": outcomes.get(
                    (row.match_id, 0), 0
                ),
                "is_played": True,
                "event_name": "Synthetic League",
                "event_kind": "league",
                "pair_kind": "same",
            }
        )
    feature_rows = pd.DataFrame(
        rows, columns=list(region_splits.FEATURE_ROW_COLUMNS)
    )
    return feature_rows, pd.DataFrame(), {}


def _toy_feature_matrix(
    rows, season_policy: SeasonPolicy | None = None
) -> np.ndarray:
    """Return a deterministic 13-column design matrix for toy rows.

    Args:
        rows: The toy feature rows.
        season_policy: Optional policy whose parameters perturb column 0
            so different Elo configs see different matrices.

    Returns:
        An ``(n, 13)`` float numpy array.

    Raises:
        Nothing.
    """
    n_rows = len(rows)
    if n_rows == 0:
        return np.zeros((0, len(_shared.FEATURE_NAMES)), dtype=float)
    team1 = (
        rows["team1_id"].astype(str).str[1:].astype(float).to_numpy()
    )
    team2 = (
        rows["team2_id"].astype(str).str[1:].astype(float).to_numpy()
    )
    positions = np.arange(n_rows, dtype=float)
    matrix = np.zeros(
        (n_rows, len(_shared.FEATURE_NAMES)), dtype=float
    )
    for column in range(matrix.shape[1]):
        matrix[:, column] = (
            ((positions * (column + 1)) % 7.0)
            + team1 * (column + 1) * 0.1
            - team2 * (column + 2) * 0.05
        )
    if season_policy is not None:
        matrix[:, 0] += (
            season_policy.regress_fraction * 0.5
            + season_policy.boost_maps * 0.01
            + season_policy.boost_k_multiplier * 0.02
        )
    return matrix


def _fake_make_model_form_config(
    name,
    form,
    matches_df,
    maps_df,
    pms_df,
    *,
    initial_ratings=None,
    season_policy=None,
    half_life_days=None,
):
    """Return a lightweight config with the toy feature builder.

    Args:
        name: Config name.
        form: Unused model form spec.
        matches_df: Unused matches table.
        maps_df: Unused maps table.
        pms_df: Unused player-map-stats table.
        initial_ratings: Unused priors.
        season_policy: Optional season policy closed over.
        half_life_days: Optional decay half-life stored on the config.

    Returns:
        A ``region_splits.ModelConfig`` using the toy feature matrix.

    Raises:
        Nothing.
    """

    def feature_fn(rows):
        """Build the toy design matrix for ``rows``.

        Args:
            rows: The toy feature rows.

        Returns:
            The ``(n, 13)`` float matrix.

        Raises:
            Nothing.
        """
        return _toy_feature_matrix(rows, season_policy)

    return region_splits.ModelConfig(
        name=name,
        feature_fn=feature_fn,
        l2_lambda=1.0,
        meta={},
        half_life_days=half_life_days,
    )


def _install_toy(monkeypatch):
    """Monkeypatch the driver's feature/rows builders with toy versions.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    monkeypatch.setattr(
        driver, "build_feature_rows", _fake_build_feature_rows
    )
    monkeypatch.setattr(
        driver,
        "make_model_form_config",
        _fake_make_model_form_config,
    )


def _strip_runtime(value):
    """Recursively drop runtime-only fields from a report-like object.

    Args:
        value: A report dict/list/scalar.

    Returns:
        A copy with ``runtime_seconds``, ``feature_seconds`` and
        ``total_runtime_seconds`` removed.

    Raises:
        Nothing.
    """
    if isinstance(value, dict):
        return {
            key: _strip_runtime(item)
            for key, item in value.items()
            if key
            not in (
                "runtime_seconds",
                "feature_seconds",
                "total_runtime_seconds",
                "baseline_runtime_seconds",
            )
        }
    if isinstance(value, list):
        return [_strip_runtime(item) for item in value]
    return value


def _small_run_kwargs(tmp_path, name="c"):
    """Return the shared run_tune kwargs for a small toy run.

    Args:
        tmp_path: Pytest temporary directory.
        name: Checkpoint subdirectory name.

    Returns:
        A dict of keyword arguments for ``driver.run_tune``.

    Raises:
        Nothing.
    """
    return {
        "half_life_grid": (300.0, math.inf),
        "elo_policy_grid": (
            ("elo_fixed", SeasonPolicy()),
            ("elo_r50", SeasonPolicy(regress_fraction=0.5)),
        ),
        "families": ("half_life", "elo_season"),
        "tune_end": driver.TUNE_END,
        "eval_start": "2025-12-01",
        "refit_days": 7,
        "guarded_refit_days": 14,
        "runtime_guard_seconds": 1e9,
        "bootstrap_draws": 25,
        "seed": 2026,
        "checkpoint_dir": tmp_path / name,
        "git_head": "toy-head",
    }


def test_truncate_tables_drops_all_tune_end_rows():
    # Every table keeps only rows whose match is dated before TUNE_END.
    tables = _toy_tables()
    truncated, counts = driver.truncate_tables(
        tables, driver.TUNE_END
    )
    matches, maps, labels, _pms, _veto = truncated
    parsed = asof.parse_date_column(matches["date"])
    assert parsed.max() < asof.parse_query_date(driver.TUNE_END)
    assert counts["before"]["matches"] == 62
    assert counts["after"]["matches"] == 58
    assert counts["before"]["maps"] == 62
    assert counts["after"]["maps"] == 58
    assert counts["before"]["labels"] == 62
    assert counts["after"]["labels"] == 58
    kept = set(matches["match_id"])
    assert set(maps["match_id"]) <= kept
    assert set(labels["match_id"]) <= kept
    assert not any(
        mid.startswith("m06") for mid in labels["match_id"]
    )


def test_toy_run_ignores_2026_rows_and_outcomes(
    tmp_path, monkeypatch
):
    # Truncation happens before features/windows, so mutating or
    # adding 2026 rows leaves every non-runtime report field unchanged.
    _install_toy(monkeypatch)
    base_tables = _toy_tables()
    mutated_tables = _toy_tables(mutate_2026=True)
    extra_tables = _toy_tables(
        mutate_2026=True, extra_2026=3
    )
    first = driver.run_tune(
        base_tables, **_small_run_kwargs(tmp_path, "first")
    )
    second = driver.run_tune(
        mutated_tables,
        **_small_run_kwargs(tmp_path, "second"),
    )
    assert _strip_runtime(first) == _strip_runtime(second)
    third = driver.run_tune(
        extra_tables,
        **_small_run_kwargs(tmp_path, "third"),
    )
    assert third["truncation"]["after"] == first["truncation"][
        "after"
    ]
    assert third["truncation"]["before"] != first["truncation"][
        "before"
    ]
    third_trimmed = _strip_runtime(third)
    third_trimmed["truncation"] = {
        key: value
        for key, value in third_trimmed["truncation"].items()
        if key != "before"
    }
    first_trimmed = _strip_runtime(first)
    first_trimmed["truncation"] = {
        key: value
        for key, value in first_trimmed["truncation"].items()
        if key != "before"
    }
    assert third_trimmed == first_trimmed


def test_one_se_rule_base_within_noise_and_clear_win():
    # A small improvement not exceeding one SE picks BASE; a clear
    # improvement beyond one SE picks the candidate.
    base = {
        "config": "base",
        "label": "inf",
        "params": {"half_life_days": None, "season_policy": None},
        "point_loss": 0.50,
        "delta": {"point": 0.0, "ci95_low": 0.0, "ci95_high": 0.0},
    }
    noise = {
        "config": "hl60",
        "label": 60.0,
        "params": {
            "half_life_days": 60.0,
            "season_policy": None,
        },
        "point_loss": 0.499,
        "delta": {
            "point": -0.001,
            "ci95_low": -0.001 - 1.959964 * 0.01,
            "ci95_high": -0.001 + 1.959964 * 0.01,
        },
    }
    noisy = driver.decide_family_choice(
        [base, noise], "half_life"
    )
    assert noisy["raw_argmin"]["config"] == "hl60"
    assert noisy["chosen"]["config"] == "base"
    assert noisy["chosen"]["note"] == "not supported by CV"
    assert noisy["rule"]["threshold_met"] is False
    assert noisy["rule"]["se"] == pytest.approx(0.01)
    clear_candidate = {
        **noise,
        "point_loss": 0.45,
        "delta": {
            "point": -0.05,
            "ci95_low": -0.05 - 1.959964 * 0.01,
            "ci95_high": -0.05 + 1.959964 * 0.01,
        },
    }
    clear = driver.decide_family_choice(
        [base, clear_candidate], "half_life"
    )
    assert clear["raw_argmin"]["config"] == "hl60"
    assert clear["chosen"]["config"] == "hl60"
    assert clear["chosen"]["supported_by_cv"] is True
    assert clear["rule"]["threshold_met"] is True
    assert clear["rule"]["neg_delta_point"] == pytest.approx(0.05)


def test_selection_tie_break_order():
    # Base wins ties; longer half-life wins; regress beats boost.
    zero = {
        "point": 0.0,
        "ci95_low": 0.0,
        "ci95_high": 0.0,
    }
    base = {
        "config": "base",
        "label": "inf",
        "params": {"half_life_days": None, "season_policy": None},
        "point_loss": 0.50,
        "delta": zero,
    }
    near = {
        "config": "hl60",
        "label": 60.0,
        "params": {
            "half_life_days": 60.0,
            "season_policy": None,
        },
        "point_loss": 0.50 + 1e-13,
        "delta": zero,
    }
    assert driver.decide_family_choice(
        [base, near], "half_life"
    )["raw_argmin"]["config"] == "base"
    hl60 = {
        **near,
        "point_loss": 0.50,
        "delta": {
            "point": -0.10,
            "ci95_low": -0.12,
            "ci95_high": -0.08,
        },
    }
    hl730 = {
        **hl60,
        "config": "hl730",
        "label": 730.0,
        "params": {
            "half_life_days": 730.0,
            "season_policy": None,
        },
        "point_loss": 0.50 + 1e-13,
    }
    high_base = {**base, "point_loss": 0.60}
    assert driver.decide_family_choice(
        [high_base, hl60, hl730], "half_life"
    )["raw_argmin"]["config"] == "hl730"
    elo_base = {
        "config": "base",
        "label": "elo_fixed",
        "params": {"half_life_days": None, "season_policy": None},
        "point_loss": 0.60,
        "delta": zero,
    }
    regress = {
        "config": "elo_r25",
        "label": "elo_r25",
        "params": {
            "half_life_days": None,
            "season_policy": {
                "regress_fraction": 0.25,
                "boost_k_multiplier": 1.0,
                "boost_maps": 0,
            },
        },
        "point_loss": 0.50,
        "delta": {
            "point": -0.10,
            "ci95_low": -0.12,
            "ci95_high": -0.08,
        },
    }
    boost = {
        "config": "elo_b15n6",
        "label": "elo_b15n6",
        "params": {
            "half_life_days": None,
            "season_policy": {
                "regress_fraction": 0.0,
                "boost_k_multiplier": 1.5,
                "boost_maps": 6,
            },
        },
        "point_loss": 0.50 + 1e-13,
        "delta": {
            "point": -0.10,
            "ci95_low": -0.12,
            "ci95_high": -0.08,
        },
    }
    assert driver.decide_family_choice(
        [elo_base, regress, boost], "elo_season"
    )["raw_argmin"]["config"] == "elo_r25"


def test_standard_error_formula():
    # SE = (ci95_high - ci95_low) / (2 * 1.959964).
    bootstrap = {"ci95_low": -0.02, "ci95_high": 0.018}
    expected = (0.018 - (-0.02)) / (2.0 * 1.959964)
    assert driver._standard_error(bootstrap) == expected
    with pytest.raises(ValueError):
        driver._standard_error(
            {"ci95_low": float("nan"), "ci95_high": 0.0}
        )


def test_identical_v_row_set_assertion():
    # The alignment assertion passes for equal key lists and fails on
    # a mismatched or shorter list.
    keys = [("m1", 0), ("m2", 0)]
    driver._assert_same_v_rows(keys, [("m1", 0), ("m2", 0)], "c")
    with pytest.raises(ValueError):
        driver._assert_same_v_rows(
            keys, [("m1", 0), ("m2", 1)], "c"
        )
    with pytest.raises(ValueError):
        driver._assert_same_v_rows(keys, [("m1", 0)], "c")


def test_checkpoint_resume_skips_and_recomputes_on_mismatch(
    tmp_path, monkeypatch
):
    # Matching fingerprints skip every config; a changed git HEAD
    # invalidates the fingerprint and reruns.
    _install_toy(monkeypatch)
    original = region_splits.run_rolling_evaluation
    calls = {"count": 0}

    def counting_run(*args, **kwargs):
        """Count rolling-evaluation calls and delegate to the real one.

        Args:
            *args: Positional args for run_rolling_evaluation.
            **kwargs: Keyword args for run_rolling_evaluation.

        Returns:
            The real function's result.

        Raises:
            Nothing (errors propagate).
        """
        calls["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(
        region_splits, "run_rolling_evaluation", counting_run
    )
    tables = _toy_tables()
    kwargs = _small_run_kwargs(tmp_path, "c")
    kwargs["families"] = ("half_life",)
    kwargs["git_head"] = "head-a"
    driver.run_tune(tables, **kwargs)
    first_calls = calls["count"]
    assert first_calls >= 2
    calls["count"] = 0
    driver.run_tune(tables, **kwargs)
    assert calls["count"] == 0
    mismatched = dict(kwargs)
    mismatched["git_head"] = "head-b"
    driver.run_tune(tables, **mismatched)
    assert calls["count"] == first_calls


def test_report_has_documented_keys(tmp_path, monkeypatch):
    # The report contains the protocol, truncation/window/V records,
    # per-config metrics and per-family curves/decisions.
    _install_toy(monkeypatch)
    report = driver.run_tune(
        _toy_tables(), **_small_run_kwargs(tmp_path, "r")
    )
    for key in (
        "schema_version",
        "git_head",
        "tune_end",
        "protocol",
        "truncation",
        "windows",
        "validation_set",
        "configs",
        "families",
        "combined",
        "caveats",
        "total_runtime_seconds",
    ):
        assert key in report
    for key in (
        "tune_end",
        "eval_start",
        "refit_days_default",
        "refit_days_guarded",
        "refit_days_used",
        "runtime_guard_seconds",
        "form_name",
        "half_life_grid",
        "elo_policy_grid",
        "primary",
        "bootstrap",
        "se_formula",
        "selection_rule",
        "subsets",
    ):
        assert key in report["protocol"]
    assert report["windows"]["runtime_guard"]["triggered"] is False
    assert report["validation_set"]["n_rows"] > 0
    config = report["configs"]["base"]
    for key in (
        "params",
        "primary",
        "metrics",
        "window_curve",
        "runtime_seconds",
    ):
        assert key in config
    family = report["families"]["half_life"]
    for key in (
        "grid",
        "curve",
        "raw_argmin",
        "chosen",
        "rule",
    ):
        assert key in family
    assert set(family["chosen"]) == {
        "config",
        "label",
        "supported_by_cv",
        "note",
    }
    assert len(family["curve"]) == 2


def test_report_path_rejects_model_json(tmp_path):
    # A _model.json report path is rejected; defaults are as specified.
    with pytest.raises(ValueError):
        driver.resolve_report_path(
            tmp_path / "foo_model.json", tmp_path, "world_multi"
        )
    path = driver.resolve_report_path(
        None, tmp_path, "world_multi"
    )
    assert path == (
        tmp_path
        / "world_multi"
        / "temporal_policy_selection.json"
    )
    assert driver.resolve_checkpoint_dir(None, path) == Path(
        str(path) + ".d"
    )
    args = driver.parse_args([])
    assert args.version == "world_multi"
    assert args.bootstrap_draws == 10000
    assert args.seed == 2026
    assert args.families == "half_life,elo_season"


def test_runtime_guard_switches_refit_days(tmp_path, monkeypatch):
    # A negative threshold forces the guard: every config uses the
    # guarded window length and the report records the decision.
    _install_toy(monkeypatch)
    kwargs = _small_run_kwargs(tmp_path, "guard")
    kwargs["families"] = ("half_life",)
    kwargs["runtime_guard_seconds"] = -1.0
    report = driver.run_tune(_toy_tables(), **kwargs)
    assert report["windows"]["runtime_guard"]["triggered"] is True
    assert report["windows"]["refit_days"] == 14
    assert report["protocol"]["refit_days_default"] == 7
    assert report["protocol"]["refit_days_used"] == 14
    assert report["windows"]["runtime_guard"][
        "final_refit_days"
    ] == 14
    base_path = Path(kwargs["checkpoint_dir"]) / "base.json"
    saved = json.loads(base_path.read_text())
    assert saved["fingerprint"]["refit_days"] == 14
    assert saved["runtime_guard"]["triggered"] is True
