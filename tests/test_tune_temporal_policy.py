"""Fast synthetic tests for drivers.tune_temporal_policy (147, 149)."""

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


def _synthetic_eval_rows(dates):
    """Build a minimal V-shaped frame for subset and date tests.

    Args:
        dates: ISO date strings, one per synthetic map row.

    Returns:
        A DataFrame with ``match_id``, ``map_index``, ``date``,
        ``team1_id`` and ``team2_id`` columns.

    Raises:
        Nothing.
    """
    rows = []
    for index, date in enumerate(dates):
        rows.append(
            {
                "match_id": f"m{index:03d}",
                "map_index": 0,
                "date": date,
                "team1_id": f"T{index % 3}",
                "team2_id": f"T{(index + 1) % 3}",
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "match_id",
            "map_index",
            "date",
            "team1_id",
            "team2_id",
        ],
    )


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


def test_cli_defaults_for_eval_start_and_pin_refit_days():
    # The CLI defaults keep task 147's eval start and leave the guard on.
    args = driver.parse_args([])
    assert args.eval_start == "2025-01-01"
    assert args.pin_refit_days is False
    pinned = driver.parse_args(
        ["--eval-start", "2024-01-01", "--pin-refit-days"]
    )
    assert pinned.eval_start == "2024-01-01"
    assert pinned.pin_refit_days is True


def test_eval_start_validation_and_report_path_safety(
    tmp_path, monkeypatch
):
    # Invalid or non-earlier eval starts raise; a non-default eval start
    # without --report-path raises before any table is loaded.
    assert driver.validate_eval_start("2024-01-01") == "2024-01-01"
    for bad in ("not-a-date", driver.TUNE_END, "2027-01-01"):
        with pytest.raises(ValueError):
            driver.validate_eval_start(bad)

    def fail_load(*args, **kwargs):
        """Fail the test if load_tables is ever called.

        Args:
            *args: Positional args (ignored).
            **kwargs: Keyword args (ignored).

        Returns:
            Nothing; always raises.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("load_tables must not be called")

    hash_calls = []

    def stub_inputs_sha256(*args, **kwargs):
        """Return a stub input-hash map without reading any files.

        Args:
            *args: Positional args (ignored).
            **kwargs: Keyword args (ignored).

        Returns:
            A dict with one dummy input hash entry.

        Raises:
            Nothing.
        """
        hash_calls.append((args, kwargs))
        return {"matches": "0" * 64}

    monkeypatch.setattr(driver, "load_tables", fail_load)
    monkeypatch.setattr(
        driver, "compute_inputs_sha256", stub_inputs_sha256
    )
    with pytest.raises(ValueError):
        driver.main(["--eval-start", "2024-01-01"])
    with pytest.raises(ValueError):
        driver.main(["--eval-start", "2026-01-01"])
    assert hash_calls == []
    with pytest.raises(AssertionError):
        driver.main(
            [
                "--eval-start",
                "2024-01-01",
                "--report-path",
                str(tmp_path / "r.json"),
            ]
        )
    assert len(hash_calls) == 1


def test_pinned_refit_disables_runtime_guard(tmp_path, monkeypatch):
    # With the guard disabled, a negative threshold never switches:
    # refit stays 7 everywhere and the guard record says disabled.
    _install_toy(monkeypatch)
    kwargs = _small_run_kwargs(tmp_path, "pin")
    kwargs["families"] = ("half_life",)
    kwargs["runtime_guard_seconds"] = -1.0
    kwargs["runtime_guard_enabled"] = False
    report = driver.run_tune(_toy_tables(), **kwargs)
    assert report["windows"]["refit_days"] == 7
    assert report["protocol"]["refit_days_used"] == 7
    assert report["protocol"]["runtime_guard_enabled"] is False
    guard = report["windows"]["runtime_guard"]
    assert guard["enabled"] is False
    assert guard["triggered"] is False
    assert guard["initial_refit_days"] == 7
    assert guard["final_refit_days"] == 7
    assert guard["baseline_runtime_seconds"] is not None
    assert "pinned" in guard["rule"]
    base_path = Path(kwargs["checkpoint_dir"]) / "base.json"
    saved = json.loads(base_path.read_text())
    assert saved["fingerprint"]["refit_days"] == 7
    assert saved["fingerprint"]["runtime_guard_enabled"] is False
    assert saved["runtime_guard"]["enabled"] is False
    assert saved["runtime_guard"]["triggered"] is False


def test_pinned_resume_does_not_adopt_triggered_guard(
    tmp_path, monkeypatch
):
    # A triggered-guard checkpoint is not adopted by a pinned resume:
    # the fingerprint mismatches, so it recomputes at refit 7.
    _install_toy(monkeypatch)
    kwargs = _small_run_kwargs(tmp_path, "adopt")
    kwargs["families"] = ("half_life",)
    kwargs["runtime_guard_seconds"] = -1.0
    triggered_report = driver.run_tune(_toy_tables(), **kwargs)
    assert triggered_report["windows"]["refit_days"] == 14
    assert (
        triggered_report["windows"]["runtime_guard"]["triggered"]
        is True
    )
    pinned = dict(kwargs)
    pinned["runtime_guard_enabled"] = False
    resumed = driver.run_tune(_toy_tables(), **pinned)
    assert resumed["windows"]["refit_days"] == 7
    guard = resumed["windows"]["runtime_guard"]
    assert guard["enabled"] is False
    assert guard["triggered"] is False
    base_path = Path(kwargs["checkpoint_dir"]) / "base.json"
    saved = json.loads(base_path.read_text())
    assert saved["fingerprint"]["refit_days"] == 7
    assert saved["fingerprint"]["runtime_guard_enabled"] is False


def test_subsets_per_season_masks_and_offsets():
    # A 2025-only V has early_season == date < 2025-03-03 at offset 1.
    rows_2025 = _synthetic_eval_rows(
        [
            "2025-02-01",
            "2025-03-02",
            "2025-03-03",
            "2025-06-01",
        ]
    )
    masks = driver._subset_masks(rows_2025)
    parsed = asof.parse_date_column(rows_2025["date"])
    expected = (
        parsed < asof.parse_query_date("2025-03-03")
    ).to_numpy(dtype=bool)
    assert np.array_equal(masks["early_season"], expected)
    assert list(masks) == [
        "all",
        "early_season",
        "rest_season",
        "first_n",
        "season_2025",
        "early_2025",
    ]
    offsets = driver._subset_offsets(
        driver._scored_years(rows_2025)
    )
    assert offsets == {
        "all": 0,
        "early_season": 1,
        "rest_season": 2,
        "first_n": 3,
        "season_2025": 4,
        "early_2025": 5,
    }
    draws = driver._draw_matrices(rows_2025, masks, 25, 2026)
    expected_draws = region_splits.make_cluster_draws(
        rows_2025["match_id"].to_numpy()[expected], 25, 2027
    )
    assert np.array_equal(draws["early_season"][2], expected_draws[2])

    # A 2024+2025 V: per-year names/offsets and the 2024 cutoff.
    rows = _synthetic_eval_rows(
        [
            "2024-02-20",
            "2024-03-31",
            "2024-04-01",
            "2024-06-01",
            "2025-02-01",
            "2025-03-03",
        ]
    )
    masks = driver._subset_masks(rows)
    parsed = asof.parse_date_column(rows["date"])
    years = parsed.dt.year.to_numpy()
    early_2024 = (
        years == 2024
    ) & (parsed < asof.parse_query_date("2024-04-01")).to_numpy(
        dtype=bool
    )
    assert np.array_equal(masks["early_2024"], early_2024)
    assert list(masks) == [
        "all",
        "early_season",
        "rest_season",
        "first_n",
        "season_2024",
        "early_2024",
        "season_2025",
        "early_2025",
    ]
    offsets = driver._subset_offsets(driver._scored_years(rows))
    assert offsets["season_2024"] == 4
    assert offsets["early_2024"] == 5
    assert offsets["season_2025"] == 6
    assert offsets["early_2025"] == 7

    # A V year missing from EARLY_SEASON_CUTOFFS raises.
    rows_2023 = _synthetic_eval_rows(["2023-06-01"])
    with pytest.raises(ValueError):
        driver._subset_masks(rows_2023)


def test_holdout_cost_caveat_lists_scored_boundaries(
    tmp_path, monkeypatch
):
    # The computed caveat names every scored boundary that exists.
    text = driver._holdout_cost_caveat([2024, 2025], [2023])
    assert "2023->2024" in text
    assert "2024->2025" in text
    assert "2 season boundaries" in text
    assert "power" in text
    single = driver._holdout_cost_caveat([2025], [])
    assert "no season boundaries" in single.lower()
    assert "power" in single
    one = driver._holdout_cost_caveat([2025], [2024])
    assert "one season boundary" in one.lower()
    assert "(2024->2025) informs" in one
    _install_toy(monkeypatch)
    report = driver.run_tune(
        _toy_tables(), **_small_run_kwargs(tmp_path, "cav")
    )
    assert report["caveats"]["holdout_cost"] == (
        driver._holdout_cost_caveat([2025], [2025])
    )


def test_changed_inputs_hash_forces_recompute(tmp_path, monkeypatch):
    # Identical input hashes skip every config; a changed hash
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
    kwargs = _small_run_kwargs(tmp_path, "hash")
    kwargs["families"] = ("half_life",)
    kwargs["inputs_sha256"] = {
        "data/world_multi/matches.parquet": "aaa",
        "config.json": "bbb",
    }
    driver.run_tune(tables, **kwargs)
    first_calls = calls["count"]
    assert first_calls >= 2
    calls["count"] = 0
    driver.run_tune(tables, **kwargs)
    assert calls["count"] == 0
    changed = dict(kwargs)
    changed["inputs_sha256"] = {
        "data/world_multi/matches.parquet": "ccc",
        "config.json": "bbb",
    }
    driver.run_tune(tables, **changed)
    assert calls["count"] == first_calls


def test_report_contains_inputs_eval_start_and_guard_switch(
    tmp_path, monkeypatch
):
    # The report carries the input hashes, eval_start and the guard
    # switch, and the protocol subsets describe the dynamic names.
    _install_toy(monkeypatch)
    kwargs = _small_run_kwargs(tmp_path, "inp")
    kwargs["families"] = ("half_life",)
    kwargs["inputs_sha256"] = {
        "data/world_multi/matches.parquet": "h1"
    }
    kwargs["runtime_guard_enabled"] = False
    report = driver.run_tune(_toy_tables(), **kwargs)
    assert report["inputs"] == {
        "data/world_multi/matches.parquet": "h1"
    }
    assert report["protocol"]["eval_start"] == "2025-12-01"
    assert report["protocol"]["runtime_guard_enabled"] is False
    assert report["protocol"]["subsets"]["first_n"].endswith(
        "of its season"
    )
    offsets = report["protocol"]["bootstrap"][
        "subset_seed_offsets"
    ]
    assert offsets["early_season"] == 1
    assert offsets["season_2025"] == 4
    assert offsets["early_2025"] == 5
    assert report["validation_set"]["subsets"]["early_season"] == 0
    default = driver.run_tune(
        _toy_tables(), **_small_run_kwargs(tmp_path, "noinp")
    )
    assert default["inputs"] is None
    assert default["protocol"]["runtime_guard_enabled"] is True
