"""Fast synthetic tests for drivers.tune_temporal_policy (147, 149)."""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivers import tune_temporal_policy as driver
from evaluation import region_splits
from features.elo import SeasonPolicy
from features.map_win_rate import MapScopePolicy
from models import _shared
from utils import asof

# Policies passed to the toy feature_fn by the most recent toy run.
_FAKE_FEATURE_CALLS: list = []
_FAKE_ROSTER_CHURN_CALLS: list = []
_FAKE_CHURN_ELO_CALLS: list = []
_FAKE_PLAYER_CONTINUITY_CALLS: list = []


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
                "season": int(date.year),
                "team1_id": team1,
                "team2_id": team2,
                "team1_name": team1,
                "team2_name": team2,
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
            "player_id",
            "team_name",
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
    rows,
    season_policy: SeasonPolicy | None = None,
    map_scope_policy: MapScopePolicy | None = None,
    roster_churn_policy=None,
    churn_elo_policy=None,
    player_continuity_policy=None,
) -> np.ndarray:
    """Return a deterministic 13-column design matrix for toy rows.

    Args:
        rows: The toy feature rows.
        season_policy: Optional policy whose parameters perturb column 0
            so different Elo configs see different matrices.
        map_scope_policy: Optional map-scope policy whose scope and
            discount perturb column 0 so different map-scope configs
            see different matrices.
        roster_churn_policy: Optional roster-churn policy whose
            half-life, strict flag and override count perturb column 9
            so different churn configs see different matrices.
        churn_elo_policy: Optional churn-Elo policy whose rho perturbs
            column 1 so different churn-Elo configs see different
            matrices.
        player_continuity_policy: Optional player-continuity policy
            whose scope and roster source perturb columns 4 and 5
            so different continuity configs see different
            matrices.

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
    if map_scope_policy is not None:
        scope_shift = 1.7 if map_scope_policy.scope == "stint" else 0.6
        matrix[:, 0] += (
            scope_shift
            * (1.0 + float(map_scope_policy.discount))
            * ((positions % 3.0) - 1.0)
        )
    if roster_churn_policy is not None:
        half_life = float(roster_churn_policy.half_life_days)
        scale = 1.0 if math.isinf(half_life) else 1.0 / half_life
        strict_shift = (
            0.3 if roster_churn_policy.strict_opener else 0.0
        )
        matrix[:, 9] += (
            0.5
            + scale
            + strict_shift
            + 0.05 * len(roster_churn_policy.roster_overrides)
        ) * ((positions % 4.0) - 1.5)
    if churn_elo_policy is not None:
        matrix[:, 1] += (
            1.0 + float(churn_elo_policy.rho)
        ) * ((positions % 5.0) - 2.0)
    if player_continuity_policy is not None:
        scope_shift = (
            0.4
            if player_continuity_policy.scope == "all"
            else 0.15
        )
        source_shift = (
            0.05
            if player_continuity_policy.roster_source
            == "previous_match"
            else 0.0
        )
        matrix[:, 4] += (
            1.0 + scope_shift + source_shift
        ) * ((positions % 3.0) - 1.0)
        matrix[:, 5] += (
            0.5 + scope_shift + source_shift
        ) * ((positions % 4.0) - 1.5)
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
    map_scope_policy=None,
    roster_churn_policy=None,
    churn_elo_policy=None,
    player_continuity_policy=None,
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
        map_scope_policy: Optional map-scope policy closed over.
        roster_churn_policy: Optional roster-churn policy closed over
            and perturbing column 9 of the toy matrix.
        churn_elo_policy: Optional churn-Elo policy closed over and
            perturbing column 1 of the toy matrix.
        player_continuity_policy: Optional player-continuity policy
            closed over and perturbing columns 4 and 5 of the toy
            matrix.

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
        _FAKE_FEATURE_CALLS.append(map_scope_policy)
        _FAKE_ROSTER_CHURN_CALLS.append(roster_churn_policy)
        _FAKE_CHURN_ELO_CALLS.append(churn_elo_policy)
        _FAKE_PLAYER_CONTINUITY_CALLS.append(
            player_continuity_policy
        )
        return _toy_feature_matrix(
            rows,
            season_policy,
            map_scope_policy,
            roster_churn_policy,
            churn_elo_policy,
            player_continuity_policy,
        )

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


def test_family_scoped_caveats_and_winners_curse(
    tmp_path, monkeypatch
):
    # Caveats are scoped to the families that ran and winners_curse
    # is computed from actual candidate counts.
    _install_toy(monkeypatch)
    default_report = driver.run_tune(
        _toy_tables(),
        **_small_run_kwargs(tmp_path, "caveats_def"),
    )
    assert set(default_report["caveats"]) == {
        "flat_priors",
        "winners_curse",
        "bo5_gf_exceptions",
        "holdout_cost",
        "boost_not_zero_sum",
        "region_offset_not_threaded",
        "m43_5a_comparison",
    }
    winners = default_report["caveats"]["winners_curse"]
    for family, family_report in (
        default_report["families"].items()
    ):
        count = sum(
            1
            for entry in family_report["curve"]
            if entry["config"] != "base"
        )
        assert f"{family} {count}" in winners
    assert "eight" not in winners
    with pytest.raises(ValueError):
        driver._winners_curse_caveat({})
    map_kwargs = _small_run_kwargs(tmp_path, "caveats_map")
    map_kwargs["families"] = ("map_scope",)
    map_kwargs["map_scope_grid"] = (
        ("era_d00", MapScopePolicy("era", 0.0)),
        ("stint_d50", MapScopePolicy("stint", 0.5)),
    )
    map_report = driver.run_tune(_toy_tables(), **map_kwargs)
    for key in (
        "boost_not_zero_sum",
        "region_offset_not_threaded",
        "m43_5a_comparison",
    ):
        assert key not in map_report["caveats"]
    assert "Elo" not in map_report["caveats"]["holdout_cost"]
    assert "map_scope 2" in map_report["caveats"]["winners_curse"]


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


def _synthetic_prior_report():
    """Build a minimal parsed prior report for validation/choices tests.

    Args:
        Nothing.

    Returns:
        A dict with protocol, windows, validation_set, inputs, families
        (both BASE choices) and configs for ``base``, ``hl300`` and
        ``elo_r50``.

    Raises:
        Nothing.
    """
    return {
        "git_head": "old-head",
        "protocol": {
            "eval_start": "2025-12-01",
            "tune_end": driver.TUNE_END,
            "runtime_guard_enabled": True,
        },
        "windows": {
            "starts": ["2025-12-01"],
            "ends": ["2025-12-08"],
            "refit_days": 7,
        },
        "validation_set": {"n_rows": 10, "n_matches": 5},
        "inputs": {"matches": "h1"},
        "families": {
            "half_life": {
                "chosen": {
                    "config": "base",
                    "label": "inf",
                    "supported_by_cv": False,
                    "note": "not supported by CV",
                }
            },
            "elo_season": {
                "chosen": {
                    "config": "base",
                    "label": "elo_fixed",
                    "supported_by_cv": False,
                    "note": "not supported by CV",
                }
            },
        },
        "configs": {
            "base": {
                "params": {
                    "half_life_days": None,
                    "season_policy": None,
                    "map_scope_policy": None,
                },
                "primary": {
                    "point": 1.0,
                    "delta_vs_base": {
                        "point": 0.0,
                        "ci95_low": 0.0,
                        "ci95_high": 0.0,
                    },
                },
            },
            "hl300": {
                "params": {
                    "half_life_days": 300.0,
                    "season_policy": None,
                    "map_scope_policy": None,
                },
                "primary": {
                    "point": 0.99,
                    "delta_vs_base": {
                        "point": -0.01,
                        "ci95_low": -0.02,
                        "ci95_high": 0.0,
                    },
                },
            },
            "elo_r50": {
                "params": {
                    "half_life_days": None,
                    "season_policy": {
                        "regress_fraction": 0.5,
                        "boost_k_multiplier": 1.0,
                        "boost_maps": 0,
                    },
                    "map_scope_policy": None,
                },
                "primary": {
                    "point": 0.995,
                    "delta_vs_base": {
                        "point": -0.005,
                        "ci95_low": -0.01,
                        "ci95_high": 0.0,
                    },
                },
            },
        },
    }


def _prior_windows():
    """Build the one synthetic EvalWindow matching the prior fixture.

    Args:
        Nothing.

    Returns:
        A list with one :class:`evaluation.region_splits.EvalWindow`.

    Raises:
        Nothing.
    """
    return [
        region_splits.EvalWindow(
            index=0,
            start=pd.Timestamp("2025-12-01"),
            end=pd.Timestamp("2025-12-08"),
            n_train_matches=4,
            n_eval_matches=1,
        )
    ]


def test_map_scope_constants_grid_and_family_defaults():
    # Default families are unchanged; map_scope is opt-in; the grid
    # order and discount-1.0 rejection match the pre-registration.
    assert driver.FAMILIES == ("half_life", "elo_season")
    assert driver.parse_args([]).families == "half_life,elo_season"
    assert "map_scope" in driver.KNOWN_FAMILIES
    assert driver.parse_families("map_scope") == ("map_scope",)
    with pytest.raises(ValueError):
        driver.parse_families("unknown")
    specs, entries = driver.build_config_specs(
        driver.HALF_LIFE_GRID,
        driver.ELO_POLICY_GRID,
        ("map_scope",),
    )
    expected_names = [
        "era_d00",
        "era_d25",
        "era_d50",
        "era_d75",
        "stint_d00",
        "stint_d25",
        "stint_d50",
        "stint_d75",
    ]
    assert list(specs) == ["base"] + expected_names
    curve = entries["map_scope"]
    assert [spec.name for spec in curve] == ["base"] + expected_names
    assert curve[0] is specs["base"]
    for (name, policy), spec in zip(
        driver.MAP_SCOPE_GRID, curve[1:]
    ):
        assert spec.name == name
        assert spec.family == "map_scope"
        assert spec.label == name
        assert spec.map_scope_policy == policy
    with pytest.raises(ValueError):
        driver.build_config_specs(
            driver.HALF_LIFE_GRID,
            driver.ELO_POLICY_GRID,
            ("map_scope",),
            map_scope_grid=(
                ("era_d100", MapScopePolicy("era", 1.0)),
            ),
        )
    with pytest.raises(ValueError):
        driver.build_config_specs(
            driver.HALF_LIFE_GRID,
            driver.ELO_POLICY_GRID,
            ("unknown",),
        )


def test_map_scope_tie_break_order():
    # BASE beats every candidate; stint beats era; larger lambda wins.
    zero = {"point": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    def entry(config, label, scope, discount, point):
        """Build one map-scope curve entry for tie-break tests.

        Args:
            config: Config name.
            label: Display label.
            scope: Policy scope name.
            discount: Policy discount value.
            point: Point loss value.

        Returns:
            A curve-entry dict with the map-scope params.

        Raises:
            Nothing.
        """
        return {
            "config": config,
            "label": label,
            "params": {
                "half_life_days": None,
                "season_policy": None,
                "map_scope_policy": {
                    "scope": scope,
                    "discount": discount,
                },
            },
            "point_loss": point,
            "delta": zero,
        }

    base = entry("base", "lambda_1", None, None, 0.5)  # type: ignore
    base["params"]["map_scope_policy"] = None
    era75 = entry("era_d75", "era_d75", "era", 0.75, 0.5)
    era25 = entry("era_d25", "era_d25", "era", 0.25, 0.5)
    stint25 = entry("stint_d25", "stint_d25", "stint", 0.25, 0.5)
    assert driver.decide_family_choice(
        [base, era75, era25, stint25], "map_scope"
    )["raw_argmin"]["config"] == "base"
    no_base = entry("base", "lambda_1", None, None, 0.6)
    no_base["params"]["map_scope_policy"] = None
    assert driver.decide_family_choice(
        [no_base, era75, era25, stint25], "map_scope"
    )["raw_argmin"]["config"] == "stint_d25"
    assert driver.decide_family_choice(
        [no_base, era75, era25], "map_scope"
    )["raw_argmin"]["config"] == "era_d75"


def test_tie_key_requires_map_scope_discount():
    # A map_scope candidate missing discount raises KeyError.
    with pytest.raises(KeyError):
        driver._tie_key(
            {
                "config": "era_d00",
                "label": "era_d00",
                "params": {
                    "map_scope_policy": {"scope": "era"}
                },
            },
            "map_scope",
        )


def test_map_scope_candidates_rebuild_their_own_matrix(
    tmp_path, monkeypatch
):
    # Every map-scope candidate calls the feature builder with its own
    # policy (no shared BASE matrix reuse), and its losses differ from
    # BASE.
    _install_toy(monkeypatch)
    _FAKE_FEATURE_CALLS.clear()
    grid = (
        ("era_d00", MapScopePolicy("era", 0.0)),
        ("stint_d50", MapScopePolicy("stint", 0.5)),
    )
    kwargs = _small_run_kwargs(tmp_path, "scope_x")
    kwargs["families"] = ("map_scope",)
    kwargs["map_scope_grid"] = grid
    report = driver.run_tune(_toy_tables(), **kwargs)
    non_none_calls = [
        call for call in _FAKE_FEATURE_CALLS if call is not None
    ]
    assert [call for call in non_none_calls] == [
        policy for _name, policy in grid
    ]
    assert list(report["families"]["map_scope"]["grid"]) == [
        {"config": "base", "label": "lambda_1"},
        {"config": "era_d00", "label": "era_d00"},
        {"config": "stint_d50", "label": "stint_d50"},
    ]
    base_loss = report["configs"]["base"]["primary"]["point"]
    for config_name in ("era_d00", "stint_d50"):
        point = report["configs"][config_name]["primary"]["point"]
        assert point != base_loss
    assert report["families"]["map_scope"]["chosen"][
        "config"
    ] in ("base", "era_d00", "stint_d50")


def test_legacy_families_never_receive_map_scope_kwarg(
    tmp_path, monkeypatch
):
    # Existing half-life/Elo toy runs still pass and never send a
    # map_scope_policy keyword to the config builder.
    _install_toy(monkeypatch)
    original = _fake_make_model_form_config
    received = []

    def spy(*args, **kwargs):
        """Record whether map_scope_policy appeared, then delegate.

        Args:
            *args: Positional args for the toy config builder.
            **kwargs: Keyword args for the toy config builder.

        Returns:
            The toy config returned by the original builder.

        Raises:
            Nothing (errors propagate).
        """
        received.append("map_scope_policy" in kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(driver, "make_model_form_config", spy)
    kwargs = _small_run_kwargs(tmp_path, "legacy_no_scope")
    report = driver.run_tune(_toy_tables(), **kwargs)
    assert report["families"].keys() == {
        "half_life",
        "elo_season",
    }
    assert received and not any(received)
    assert report["combined_three_family"] is None


def test_validate_prior_report_and_load_prior_choices():
    # Protocol/windows/V/inputs mismatches raise; git_head is ignored;
    # base choices map to None and non-base choices rebuild values.
    report = _synthetic_prior_report()
    windows = _prior_windows()
    common = {
        "eval_start": "2025-12-01",
        "tune_end": driver.TUNE_END,
        "refit_days": 7,
        "runtime_guard_enabled": True,
        "windows": windows,
        "eval_row_count": 10,
        "eval_match_count": 5,
        "inputs_sha256": {"matches": "h1"},
    }
    driver.validate_prior_report(report, **common)
    changed = copy.deepcopy(report)
    changed["git_head"] = "new-head"
    driver.validate_prior_report(changed, **common)
    changed = copy.deepcopy(report)
    changed["protocol"]["eval_start"] = "2024-01-01"
    with pytest.raises(ValueError):
        driver.validate_prior_report(changed, **common)
    changed = copy.deepcopy(report)
    changed["windows"]["refit_days"] = 14
    with pytest.raises(ValueError):
        driver.validate_prior_report(changed, **common)
    changed = copy.deepcopy(report)
    changed["protocol"]["runtime_guard_enabled"] = False
    with pytest.raises(ValueError):
        driver.validate_prior_report(changed, **common)
    for key, value in (
        ("starts", ["2025-12-02"]),
        ("ends", ["2025-12-09"]),
    ):
        changed = copy.deepcopy(report)
        changed["windows"][key] = value
        with pytest.raises(ValueError):
            driver.validate_prior_report(changed, **common)
    for key, value in (("n_rows", 11), ("n_matches", 6)):
        changed = copy.deepcopy(report)
        changed["validation_set"][key] = value
        with pytest.raises(ValueError):
            driver.validate_prior_report(changed, **common)
    changed = copy.deepcopy(report)
    changed["inputs"] = {"matches": "other"}
    with pytest.raises(ValueError):
        driver.validate_prior_report(changed, **common)
    changed = copy.deepcopy(report)
    del changed["families"]["half_life"]
    with pytest.raises(ValueError):
        driver.validate_prior_report(changed, **common)
    base_choices = driver.load_prior_choices(report)
    assert base_choices["half_life"]["config"] == "base"
    assert base_choices["half_life"]["half_life_days"] is None
    assert base_choices["elo_season"]["config"] == "base"
    assert base_choices["elo_season"]["season_policy"] is None
    assert base_choices["half_life"]["supported_by_cv"] is False
    non_base = copy.deepcopy(report)
    non_base["families"]["half_life"]["chosen"] = {
        "config": "hl300",
        "label": 300.0,
        "supported_by_cv": True,
        "note": "selected",
    }
    non_base["families"]["elo_season"]["chosen"] = {
        "config": "elo_r50",
        "label": "elo_r50",
        "supported_by_cv": True,
        "note": "selected",
    }
    choices = driver.load_prior_choices(non_base)
    assert choices["half_life"]["half_life_days"] == 300.0
    policy = choices["elo_season"]["season_policy"]
    assert isinstance(policy, SeasonPolicy)
    assert policy.regress_fraction == 0.5
    assert choices["elo_season"]["supported_by_cv"] is True


def test_combined_three_family_plan_cases():
    # 0 -> none, 1 -> reference, >=2 -> run with a combined3 spec.
    report = _synthetic_prior_report()
    base_choices = driver.load_prior_choices(report)
    base_map = {
        "config": "base",
        "label": "lambda_1",
        "supported_by_cv": False,
        "map_scope_policy": None,
    }
    none_plan = driver.combined_three_family_plan(
        base_choices, base_map
    )
    assert none_plan["status"] == "none"
    assert none_plan["non_base_families"] == []
    assert none_plan["config_spec"] is None
    hl_only_choices = copy.deepcopy(base_choices)
    hl_only_choices["half_life"]["config"] = "hl300"
    hl_only_choices["half_life"]["half_life_days"] = 300.0
    ref_hl = driver.combined_three_family_plan(
        hl_only_choices, base_map
    )
    assert ref_hl["status"] == "reference"
    assert ref_hl["reference_config"] == "hl300"
    assert ref_hl["non_base_families"] == ["half_life"]
    map_policy = MapScopePolicy("stint", 0.5)
    map_only = {
        "config": "stint_d50",
        "label": "stint_d50",
        "supported_by_cv": True,
        "map_scope_policy": map_policy,
    }
    ref_map = driver.combined_three_family_plan(
        base_choices, map_only
    )
    assert ref_map["status"] == "reference"
    assert ref_map["reference_config"] == "stint_d50"
    both_choices = copy.deepcopy(hl_only_choices)
    both_choices["elo_season"]["config"] = "elo_r50"
    both_choices["elo_season"]["season_policy"] = SeasonPolicy(
        regress_fraction=0.5
    )
    run_plan = driver.combined_three_family_plan(
        both_choices, map_only
    )
    assert run_plan["status"] == "run"
    assert run_plan["non_base_families"] == [
        "half_life",
        "elo_season",
        "map_scope",
    ]
    spec = run_plan["config_spec"]
    assert spec.name == "combined3"
    assert spec.family == "combined3"
    assert spec.half_life_days == 300.0
    assert spec.season_policy.regress_fraction == 0.5
    assert spec.map_scope_policy == map_policy


def test_combined3_end_to_end_resume_and_prior_sha(
    tmp_path, monkeypatch
):
    # A prior report with non-BASE half-life and Elo builds a combined3
    # checkpoint carrying all params; a rerun skips it and a changed
    # prior sha forces a recompute.
    _install_toy(monkeypatch)
    prior_kwargs = _small_run_kwargs(tmp_path, "prior_ckpt")
    prior_kwargs["inputs_sha256"] = {"matches": "h1"}
    prior_report = driver.run_tune(_toy_tables(), **prior_kwargs)
    chosen_prior = copy.deepcopy(prior_report)
    chosen_prior["families"]["half_life"]["chosen"] = {
        "config": "hl300",
        "label": 300.0,
        "supported_by_cv": True,
        "note": "selected",
    }
    chosen_prior["families"]["elo_season"]["chosen"] = {
        "config": "elo_r50",
        "label": "elo_r50",
        "supported_by_cv": True,
        "note": "selected",
    }
    map_kwargs = _small_run_kwargs(tmp_path, "map_ckpt")
    map_kwargs["families"] = ("map_scope",)
    map_kwargs["map_scope_grid"] = (
        ("era_d00", MapScopePolicy("era", 0.0)),
        ("stint_d50", MapScopePolicy("stint", 0.5)),
    )
    map_kwargs["inputs_sha256"] = {"matches": "h1"}
    map_kwargs["prior_report"] = {
        "path": "synthetic_prior.json",
        "sha256": "a" * 64,
        "report": chosen_prior,
    }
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
    report = driver.run_tune(_toy_tables(), **map_kwargs)
    assert calls["count"] == 4
    combined = report["combined_three_family"]
    assert combined["status"] == "run"
    assert combined["non_base_families"][:2] == [
        "half_life",
        "elo_season",
    ]
    assert combined["prior_report"]["path"] == (
        "synthetic_prior.json"
    )
    assert combined["prior_report"]["sha256"] == "a" * 64
    assert combined["primary"]["point"] is not None
    combined_path = (
        Path(map_kwargs["checkpoint_dir"]) / "combined3.json"
    )
    saved = json.loads(combined_path.read_text())
    assert saved["params"]["half_life_days"] == 300.0
    assert saved["params"]["season_policy"]["regress_fraction"] == 0.5
    chosen_map_name = report["families"]["map_scope"]["chosen"][
        "config"
    ]
    assert saved["params"]["map_scope_policy"] == (
        report["configs"][chosen_map_name]["params"][
            "map_scope_policy"
        ]
    )
    assert saved["fingerprint"]["prior_report_sha256"] == "a" * 64
    assert "combined_params" in saved["fingerprint"]
    calls["count"] = 0
    driver.run_tune(_toy_tables(), **map_kwargs)
    assert calls["count"] == 0
    changed = copy.deepcopy(map_kwargs)
    changed["prior_report"] = dict(map_kwargs["prior_report"])
    changed["prior_report"]["sha256"] = "b" * 64
    driver.run_tune(_toy_tables(), **changed)
    assert calls["count"] == 1


def test_map_scope_main_cli_safety(monkeypatch, tmp_path):
    # Every CLI safety check raises ValueError before inputs are hashed
    # or tables are loaded.
    def fail_load(*args, **kwargs):
        """Fail the test if load_tables is ever called.

        Args:
            *args: Expected match_id values (ignored).
            **kwargs: Number of maps (ignored).

        Returns:
            Nothing; always raises.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("load_tables must not be called")

    def fail_hash(*args, **kwargs):
        """Fail the test if compute_inputs_sha256 is ever called.

        Args:
            *args: Positional args (ignored).
            **kwargs: Keyword args (ignored).

        Returns:
            Nothing; always raises.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError(
            "compute_inputs_sha256 must not be called"
        )

    monkeypatch.setattr(driver, "load_tables", fail_load)
    monkeypatch.setattr(
        driver, "compute_inputs_sha256", fail_hash
    )
    prior_path = tmp_path / "prior.json"
    prior_path.write_text("{}\n")
    existing_report = tmp_path / "existing.json"
    existing_report.write_text("{}\n")
    new_report = tmp_path / "new.json"
    with pytest.raises(ValueError):
        driver.main(["--families", "map_scope"])
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "map_scope",
                "--report-path",
                str(new_report),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "map_scope",
                "--report-path",
                str(new_report),
                "--prior-report",
                str(tmp_path / "missing.json"),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "map_scope",
                "--report-path",
                str(existing_report),
                "--prior-report",
                str(prior_path),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "map_scope",
                "--report-path",
                str(new_report),
                "--prior-report",
                str(prior_path),
                "--checkpoint-dir",
                str(prior_path) + ".d",
            ]
        )


def test_map_scope_fingerprint_protocol_and_caveats(
    tmp_path, monkeypatch
):
    # Fingerprint/protocol carry map_scope_grid and the tie-break; the
    # map-scope caveats appear only when the family ran.
    _install_toy(monkeypatch)
    grid = (
        ("era_d00", MapScopePolicy("era", 0.0)),
        ("stint_d50", MapScopePolicy("stint", 0.5)),
    )
    map_kwargs = _small_run_kwargs(tmp_path, "scope_meta")
    map_kwargs["families"] = ("map_scope",)
    map_kwargs["map_scope_grid"] = grid
    map_report = driver.run_tune(_toy_tables(), **map_kwargs)
    assert map_report["protocol"]["map_scope_grid"] == [
        {"name": "era_d00", "scope": "era", "discount": 0.0},
        {"name": "stint_d50", "scope": "stint", "discount": 0.5},
    ]
    assert map_report["protocol"]["tie_break_map_scope"] == (
        "BASE, then stint before era, then larger discount"
    )
    for key in (
        "map_scope_p0_unweighted",
        "map_scope_out_of_pool_events",
        "map_scope_serving_not_wired",
    ):
        assert key in map_report["caveats"]
    saved = json.loads(
        (
            Path(map_kwargs["checkpoint_dir"]) / "base.json"
        ).read_text()
    )
    assert saved["fingerprint"]["map_scope_grid"] == (
        map_report["protocol"]["map_scope_grid"]
    )
    legacy_kwargs = _small_run_kwargs(tmp_path, "legacy_meta")
    legacy_kwargs["families"] = ("half_life",)
    legacy_report = driver.run_tune(
        _toy_tables(), **legacy_kwargs
    )
    assert "map_scope_grid" in legacy_report["protocol"]
    assert "map_scope_p0_unweighted" not in legacy_report["caveats"]
    assert "map_scope_out_of_pool_events" not in (
        legacy_report["caveats"]
    )


def _force_roster_decision(monkeypatch, chosen_config="churn_h014"):
    """Force the roster_churn family decision for follow-up tests.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        chosen_config: ``"base"`` or a candidate config name to force as
            the roster_churn family's chosen value.

    Returns:
        Nothing (patches ``driver.decide_family_choice``).

    Raises:
        Nothing.
    """
    real = driver.decide_family_choice

    def forced(curve, family):
        """Force only the roster_churn chosen block.

        Args:
            curve: Family curve entries.
            family: Family name.

        Returns:
            The real decision with the roster_churn chosen block
            overridden.

        Raises:
            StopIteration: If ``chosen_config`` is absent from ``curve``.
        """
        result = real(curve, family)
        if family != "roster_churn":
            return result
        if chosen_config == "base":
            base_entry = next(
                entry
                for entry in curve
                if entry["config"] == "base"
            )
            result["chosen"] = {
                "config": "base",
                "label": base_entry["label"],
                "supported_by_cv": False,
                "note": "not supported by CV",
            }
            result["rule"]["threshold_met"] = False
        else:
            candidate = next(
                entry
                for entry in curve
                if entry["config"] == chosen_config
            )
            result["raw_argmin"] = {
                "config": candidate["config"],
                "label": candidate["label"],
                "point_loss": float(candidate["point_loss"]),
            }
            result["chosen"] = {
                "config": candidate["config"],
                "label": candidate["label"],
                "supported_by_cv": True,
                "note": "selected",
            }
            result["rule"]["threshold_met"] = True
        return result

    monkeypatch.setattr(driver, "decide_family_choice", forced)


def _toy_map_scope_report(
    tmp_path, name="ms_fixture", choose="era_d00"
):
    """Build a validated task-150-style report from a toy map_scope run.

    Args:
        tmp_path: Pytest temporary directory.
        name: Checkpoint subdirectory stem for the fixture run.
        choose: ``"era_d00"`` or ``"base"`` chosen config override.

    Returns:
        A dict with ``path``, ``sha256`` and the parsed ``report``.

    Raises:
        Nothing (toy runs propagate any driver error).
    """
    kwargs = _small_run_kwargs(tmp_path, name)
    kwargs["families"] = ("map_scope",)
    kwargs["map_scope_grid"] = (
        ("era_d00", MapScopePolicy("era", 0.0)),
    )
    report = driver.run_tune(_toy_tables(), **kwargs)
    report = copy.deepcopy(report)
    if choose == "era_d00":
        report["families"]["map_scope"]["chosen"] = {
            "config": "era_d00",
            "label": "era_d00",
            "supported_by_cv": True,
            "note": "selected",
        }
    else:
        report["families"]["map_scope"]["chosen"] = {
            "config": "base",
            "label": "lambda_1",
            "supported_by_cv": False,
            "note": "not supported by CV",
        }
    return {
        "path": f"{name}.json",
        "sha256": "a" * 64,
        "report": report,
    }


def test_roster_churn_constants_grid_and_defaults():
    # Default families and CLI default are unchanged; roster_churn is
    # opt-in with BASE plus the five pre-registered names in order; bad
    # half-lives raise ValueError.
    assert driver.FAMILIES == ("half_life", "elo_season")
    assert driver.parse_args([]).families == "half_life,elo_season"
    assert "roster_churn" in driver.KNOWN_FAMILIES
    assert driver.parse_families("roster_churn") == ("roster_churn",)
    assert driver.ROSTER_CHURN_GRID == (
        ("churn_h014", 14.0),
        ("churn_h030", 30.0),
        ("churn_h060", 60.0),
        ("churn_h120", 120.0),
        ("churn_hinf", math.inf),
    )
    overrides = (("m1", 1, ("p1", "p2", "p3", "p4", "p5")),)
    specs, entries = driver.build_config_specs(
        driver.HALF_LIFE_GRID,
        driver.ELO_POLICY_GRID,
        ("roster_churn",),
        roster_overrides=overrides,
    )
    expected = [
        "churn_h014",
        "churn_h030",
        "churn_h060",
        "churn_h120",
        "churn_hinf",
    ]
    assert list(specs) == ["base"] + expected
    curve = entries["roster_churn"]
    assert [spec.name for spec in curve] == ["base"] + expected
    assert curve[0] is specs["base"]
    for (name, half_life), spec in zip(
        driver.ROSTER_CHURN_GRID, curve[1:]
    ):
        assert spec.family == "roster_churn"
        assert spec.label == name
        assert spec.roster_churn_policy is not None
        assert spec.roster_churn_policy.half_life_days == half_life
        assert spec.roster_churn_policy.strict_opener is False
        assert spec.roster_churn_policy.roster_overrides == (
            ("m1", 1, ("p1", "p2", "p3", "p4", "p5")),
        )
    for bad_grid in (
        (("bad", 0.0),),
        (("bad", -14.0),),
        (("bad", float("nan")),),
        (("bad", True),),
    ):
        with pytest.raises(ValueError):
            driver.build_config_specs(
                driver.HALF_LIFE_GRID,
                driver.ELO_POLICY_GRID,
                ("roster_churn",),
                roster_churn_grid=bad_grid,
            )


def test_roster_churn_tie_break_order():
    # BASE beats all; among candidates the longer half-life wins.
    zero = {"point": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    def entry(config, half_life, point):
        """Build one roster-churn curve entry for tie tests.

        Args:
            config: Config name.
            half_life: Half-life value (float or ``"inf"``).
            point: Point loss.

        Returns:
            A curve-entry dict carrying roster_churn params.

        Raises:
            Nothing.
        """
        return {
            "config": config,
            "label": config,
            "params": {
                "half_life_days": None,
                "season_policy": None,
                "map_scope_policy": None,
                "roster_churn_policy": {
                    "half_life_days": half_life,
                    "strict_opener": False,
                    "n_roster_overrides": 0,
                },
            },
            "point_loss": point,
            "delta": zero,
        }

    base = entry("base", None, 0.5)
    base["label"] = "roster_decay"
    base["params"]["roster_churn_policy"] = None
    hinf = entry("churn_hinf", "inf", 0.5)
    h120 = entry("churn_h120", 120.0, 0.5)
    h14 = entry("churn_h014", 14.0, 0.5)
    assert driver.decide_family_choice(
        [base, h14, h120, hinf], "roster_churn"
    )["raw_argmin"]["config"] == "base"
    no_base = copy.deepcopy(base)
    no_base["point_loss"] = 0.6
    assert driver.decide_family_choice(
        [no_base, h14, h120, hinf], "roster_churn"
    )["raw_argmin"]["config"] == "churn_hinf"
    assert driver.decide_family_choice(
        [no_base, h14, h120], "roster_churn"
    )["raw_argmin"]["config"] == "churn_h120"
    assert driver.decide_family_choice(
        [no_base, h14], "roster_churn"
    )["raw_argmin"]["config"] == "churn_h014"


def test_roster_churn_candidates_rebuild_own_matrix(tmp_path, monkeypatch):
    # Each churn candidate receives its own feature-matrix build (no
    # BASE X reuse), and every candidate loss differs from BASE's.
    _install_toy(monkeypatch)
    _force_roster_decision(monkeypatch, "base")
    map_scope_report = _toy_map_scope_report(
        tmp_path, "ms_xreuse", choose="era_d00"
    )
    _FAKE_ROSTER_CHURN_CALLS.clear()
    _FAKE_FEATURE_CALLS.clear()
    kwargs = _small_run_kwargs(tmp_path, "rc_xreuse")
    kwargs["families"] = ("roster_churn",)
    kwargs["map_scope_report"] = map_scope_report
    report = driver.run_tune(_toy_tables(), **kwargs)
    non_none = [
        policy
        for policy in _FAKE_ROSTER_CHURN_CALLS
        if policy is not None
    ]
    assert [
        (
            policy.half_life_days,
            policy.strict_opener,
            policy.roster_overrides,
        )
        for policy in non_none
    ] == [
        (half_life, False, ())
        for _name, half_life in driver.ROSTER_CHURN_GRID
    ]
    base_loss = report["configs"]["base"]["primary"]["point"]
    for name, _half_life in driver.ROSTER_CHURN_GRID:
        point = report["configs"][name]["primary"]["point"]
        assert point != base_loss
    assert report["roster_churn_followups"]["status"] == "not_run"
    assert report["families"]["roster_churn"]["grid"] == [
        {"config": "base", "label": "roster_decay"}
    ] + [
        {"config": name, "label": name}
        for name, _half_life in driver.ROSTER_CHURN_GRID
    ]


def test_roster_churn_base_choice_followups_not_run(
    tmp_path, monkeypatch
):
    # Forcing BASE produces not_run, no follow-up checkpoints or calls.
    _install_toy(monkeypatch)
    _force_roster_decision(monkeypatch, "base")
    map_scope_report = _toy_map_scope_report(
        tmp_path, "ms_base_choice", choose="era_d00"
    )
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
    kwargs = _small_run_kwargs(tmp_path, "rc_base_choice")
    kwargs["families"] = ("roster_churn",)
    kwargs["map_scope_report"] = map_scope_report
    report = driver.run_tune(_toy_tables(), **kwargs)
    followups = report["roster_churn_followups"]
    assert followups["status"] == "not_run"
    assert followups["reason"] == "roster_churn chose BASE"
    assert followups["configs"] == {}
    assert followups["strict_reading"] is None
    assert calls["count"] == 6
    ckpt_dir = Path(kwargs["checkpoint_dir"])
    assert not (ckpt_dir / "churn_h014_strict.json").exists()
    assert not (ckpt_dir / "churn_h014_x_era_d00.json").exists()


def test_roster_churn_followups_params_rerun_and_sha(
    tmp_path, monkeypatch
):
    # A non-BASE choice evaluates strict and churn x era_d00 follow-ups
    # with the D11 params; reruns skip all checkpoints; a changed
    # map-scope report sha recomputes only the two follow-ups.
    _install_toy(monkeypatch)
    _force_roster_decision(monkeypatch, "churn_h014")
    map_scope_report = _toy_map_scope_report(
        tmp_path, "ms_followup", choose="era_d00"
    )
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
    overrides = (("m000", 1, ("p1", "p2", "p3", "p4", "p5")),)
    kwargs = _small_run_kwargs(tmp_path, "rc_followup")
    kwargs["families"] = ("roster_churn",)
    kwargs["map_scope_report"] = map_scope_report
    kwargs["roster_overrides"] = overrides
    kwargs["identity_overrides_sha256"] = "b" * 64
    kwargs["identity_overrides_path"] = "overrides.json"
    report = driver.run_tune(_toy_tables(), **kwargs)
    assert calls["count"] == 8
    followups = report["roster_churn_followups"]
    assert followups["status"] == "run"
    assert followups["chosen"] == "churn_h014"
    strict = followups["configs"]["churn_h014_strict"]
    combo = followups["configs"]["churn_h014_x_era_d00"]
    assert strict["params"]["roster_churn_policy"] == {
        "half_life_days": 14.0,
        "strict_opener": True,
        "n_roster_overrides": 1,
    }
    assert strict["params"]["map_scope_policy"] is None
    assert combo["params"]["roster_churn_policy"] == {
        "half_life_days": 14.0,
        "strict_opener": False,
        "n_roster_overrides": 1,
    }
    assert combo["params"]["map_scope_policy"] == {
        "scope": "era",
        "discount": 0.0,
    }
    for name in ("churn_h014_strict", "churn_h014_x_era_d00"):
        assert "delta_vs_base" in followups["configs"][name]
        assert "delta_vs_chosen" in followups["configs"][name]
    assert followups["map_scope_report"]["chosen_config"] == (
        "era_d00"
    )
    assert followups["map_scope_report"]["chosen_policy"] == {
        "scope": "era",
        "discount": 0.0,
    }
    assert followups["strict_reading"] in (
        "own-match roster does not drive the gain",
        (
            "gain depends on the opener lineup; adoption must source "
            "the roster ex-ante"
        ),
    )
    assert report["identity_overrides"] == {
        "path": "overrides.json",
        "sha256": "b" * 64,
        "n_player_id_overrides": 1,
    }
    calls["count"] = 0
    driver.run_tune(_toy_tables(), **kwargs)
    assert calls["count"] == 0
    changed = dict(kwargs)
    changed["map_scope_report"] = dict(map_scope_report)
    changed["map_scope_report"]["sha256"] = "c" * 64
    driver.run_tune(_toy_tables(), **changed)
    assert calls["count"] == 2


def test_map_scope_report_validation_and_choice():
    # Mismatches raise ValueError; git_head is ignored; a synthetic
    # report rebuilds MapScopePolicy("era", 0.0).
    prior = _synthetic_prior_report()
    report = copy.deepcopy(prior)
    report["families"] = {
        "map_scope": {
            "chosen": {
                "config": "era_d00",
                "label": "era_d00",
                "supported_by_cv": True,
                "note": "selected",
            }
        }
    }
    report["configs"]["era_d00"] = {
        "params": {
            "half_life_days": None,
            "season_policy": None,
            "map_scope_policy": {
                "scope": "era",
                "discount": 0.0,
            },
            "roster_churn_policy": None,
        },
        "primary": {
            "point": 0.9,
            "delta_vs_base": {
                "point": -0.1,
                "ci95_low": -0.2,
                "ci95_high": 0.0,
            },
        },
    }
    windows = _prior_windows()
    common = {
        "eval_start": "2025-12-01",
        "tune_end": driver.TUNE_END,
        "refit_days": 7,
        "runtime_guard_enabled": True,
        "windows": windows,
        "eval_row_count": 10,
        "eval_match_count": 5,
        "inputs_sha256": {"matches": "h1"},
    }
    driver.validate_map_scope_report(report, **common)
    changed = copy.deepcopy(report)
    changed["git_head"] = "new-head"
    driver.validate_map_scope_report(changed, **common)
    changed = copy.deepcopy(report)
    changed["protocol"]["eval_start"] = "2024-01-01"
    with pytest.raises(ValueError):
        driver.validate_map_scope_report(changed, **common)
    changed = copy.deepcopy(report)
    changed["windows"]["refit_days"] = 14
    with pytest.raises(ValueError):
        driver.validate_map_scope_report(changed, **common)
    changed = copy.deepcopy(report)
    changed["protocol"]["runtime_guard_enabled"] = False
    with pytest.raises(ValueError):
        driver.validate_map_scope_report(changed, **common)
    for key, value in (
        ("starts", ["2025-12-02"]),
        ("ends", ["2025-12-09"]),
    ):
        changed = copy.deepcopy(report)
        changed["windows"][key] = value
        with pytest.raises(ValueError):
            driver.validate_map_scope_report(changed, **common)
    for key, value in (("n_rows", 11), ("n_matches", 6)):
        changed = copy.deepcopy(report)
        changed["validation_set"][key] = value
        with pytest.raises(ValueError):
            driver.validate_map_scope_report(changed, **common)
    changed = copy.deepcopy(report)
    changed["inputs"] = {"matches": "other"}
    with pytest.raises(ValueError):
        driver.validate_map_scope_report(changed, **common)
    changed = copy.deepcopy(report)
    del changed["families"]["map_scope"]
    with pytest.raises(ValueError):
        driver.validate_map_scope_report(changed, **common)
    name, policy, supported = driver.load_map_scope_choice(report)
    assert name == "era_d00"
    assert policy == MapScopePolicy("era", 0.0)
    assert supported is True
    base_report = copy.deepcopy(report)
    base_report["families"]["map_scope"]["chosen"] = {
        "config": "base",
        "label": "lambda_1",
        "supported_by_cv": False,
    }
    base_report["configs"]["base"]["params"][
        "map_scope_policy"
    ] = None
    base_name, base_policy, base_supported = (
        driver.load_map_scope_choice(base_report)
    )
    assert base_name == "base"
    assert base_policy is None
    assert base_supported is False


def test_roster_churn_main_cli_safety(monkeypatch, tmp_path):
    # Every D14 CLI violation raises ValueError before inputs are hashed
    # or tables are loaded.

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

    def fail_hash(*args, **kwargs):
        """Fail the test if compute_inputs_sha256 is ever called.

        Args:
            *args: Positional args (ignored).
            **kwargs: Keyword args (ignored).

        Returns:
            Nothing; always raises.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError(
            "compute_inputs_sha256 must not be called"
        )

    monkeypatch.setattr(driver, "load_tables", fail_load)
    monkeypatch.setattr(
        driver, "compute_inputs_sha256", fail_hash
    )
    map_scope_path = tmp_path / "map_scope.json"
    map_scope_path.write_text("{}\n")
    overrides_path = tmp_path / "overrides.json"
    overrides_path.write_text(
        '{"schema_version": 1, "overrides": []}\n'
    )
    existing_report = tmp_path / "existing.json"
    existing_report.write_text("{}\n")
    new_report = tmp_path / "new_roster.json"
    base_args = [
        "--families",
        "roster_churn",
        "--report-path",
        str(new_report),
        "--map-scope-report",
        str(map_scope_path),
        "--identity-overrides",
        str(overrides_path),
    ]
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "roster_churn,map_scope",
                "--report-path",
                str(new_report),
                "--map-scope-report",
                str(map_scope_path),
                "--identity-overrides",
                str(overrides_path),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "roster_churn",
                "--map-scope-report",
                str(map_scope_path),
                "--identity-overrides",
                str(overrides_path),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "roster_churn",
                "--report-path",
                str(existing_report),
                "--map-scope-report",
                str(map_scope_path),
                "--identity-overrides",
                str(overrides_path),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "roster_churn",
                "--report-path",
                str(new_report),
                "--identity-overrides",
                str(overrides_path),
            ]
        )
    missing_map = tmp_path / "missing_map.json"
    missing_args = list(base_args)
    missing_args[
        missing_args.index("--map-scope-report") + 1
    ] = str(missing_map)
    with pytest.raises(ValueError):
        driver.main(missing_args)
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "roster_churn",
                "--report-path",
                str(new_report),
                "--map-scope-report",
                str(map_scope_path),
            ]
        )
    missing_over = tmp_path / "missing_over.json"
    missing_over_args = list(base_args)
    missing_over_args[
        missing_over_args.index("--identity-overrides") + 1
    ] = str(missing_over)
    with pytest.raises(ValueError):
        driver.main(missing_over_args)
    with pytest.raises(ValueError):
        driver.main(
            base_args
            + [
                "--checkpoint-dir",
                str(map_scope_path) + ".d",
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "half_life",
                "--report-path",
                str(new_report),
                "--map-scope-report",
                str(map_scope_path),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "half_life",
                "--report-path",
                str(new_report),
                "--identity-overrides",
                str(overrides_path),
            ]
        )


def test_roster_churn_fingerprint_protocol_and_caveats(
    tmp_path, monkeypatch
):
    # Fingerprint and protocol carry roster_churn_grid and the
    # tie-break; identity_overrides is present only when the family
    # ran; the roster-churn caveats appear only when the family ran.
    _install_toy(monkeypatch)
    _force_roster_decision(monkeypatch, "base")
    map_scope_report = _toy_map_scope_report(
        tmp_path, "ms_meta", choose="era_d00"
    )
    overrides = (("m000", 1, ("p1", "p2", "p3", "p4", "p5")),)
    kwargs = _small_run_kwargs(tmp_path, "rc_meta")
    kwargs["families"] = ("roster_churn",)
    kwargs["map_scope_report"] = map_scope_report
    kwargs["roster_overrides"] = overrides
    kwargs["identity_overrides_sha256"] = "d" * 64
    kwargs["identity_overrides_path"] = "overrides.json"
    report = driver.run_tune(_toy_tables(), **kwargs)
    expected_grid = [
        {
            "name": name,
            "half_life_days": (
                "inf" if math.isinf(half_life) else half_life
            ),
        }
        for name, half_life in driver.ROSTER_CHURN_GRID
    ]
    assert report["protocol"]["roster_churn_grid"] == expected_grid
    assert report["protocol"]["tie_break_roster_churn"] == (
        "BASE, then longer half-life"
    )
    saved = json.loads(
        (
            Path(kwargs["checkpoint_dir"]) / "base.json"
        ).read_text()
    )
    assert saved["fingerprint"]["roster_churn_grid"] == (
        expected_grid
    )
    assert saved["fingerprint"]["identity_overrides_sha256"] == (
        "d" * 64
    )
    assert report["identity_overrides"] == {
        "path": "overrides.json",
        "sha256": "d" * 64,
        "n_player_id_overrides": 1,
    }
    for key in (
        "roster_churn_own_match_opener",
        "roster_churn_new_identity_zero",
        "roster_churn_serving_not_wired",
        "roster_churn_2026_unused",
    ):
        assert key in report["caveats"]
    legacy_kwargs = _small_run_kwargs(tmp_path, "rc_meta_legacy")
    legacy_kwargs["families"] = ("half_life",)
    legacy_report = driver.run_tune(
        _toy_tables(), **legacy_kwargs
    )
    assert "roster_churn_own_match_opener" not in (
        legacy_report["caveats"]
    )
    assert "identity_overrides" not in legacy_report
    assert legacy_report["protocol"]["roster_churn_grid"] == (
        expected_grid
    )
    legacy_saved = json.loads(
        (
            Path(legacy_kwargs["checkpoint_dir"]) / "base.json"
        ).read_text()
    )
    assert legacy_saved["fingerprint"][
        "identity_overrides_sha256"
    ] is None


def _force_churn_elo_decision(
    monkeypatch, chosen_config="churn_elo_r025"
):
    """Force the churn_elo family decision for follow-up tests.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        chosen_config: ``"base"`` or a candidate config name.

    Returns:
        Nothing (patches ``driver.decide_family_choice``).

    Raises:
        Nothing.
    """
    real = driver.decide_family_choice

    def forced(curve, family):
        """Force only the churn_elo chosen block.

        Args:
            curve: Family curve entries.
            family: Family name.

        Returns:
            The real decision with the churn_elo chosen block
            overridden.

        Raises:
            StopIteration: If ``chosen_config`` is absent from
                ``curve``.
        """
        result = real(curve, family)
        if family != "churn_elo":
            return result
        if chosen_config == "base":
            base_entry = next(
                entry
                for entry in curve
                if entry["config"] == "base"
            )
            result["chosen"] = {
                "config": "base",
                "label": base_entry["label"],
                "supported_by_cv": False,
                "note": "not supported by CV",
            }
            result["rule"]["threshold_met"] = False
        else:
            candidate = next(
                entry
                for entry in curve
                if entry["config"] == chosen_config
            )
            result["raw_argmin"] = {
                "config": candidate["config"],
                "label": candidate["label"],
                "point_loss": float(candidate["point_loss"]),
            }
            result["chosen"] = {
                "config": candidate["config"],
                "label": candidate["label"],
                "supported_by_cv": True,
                "note": "selected",
            }
            result["rule"]["threshold_met"] = True
        return result

    monkeypatch.setattr(driver, "decide_family_choice", forced)


def _toy_roster_churn_report(
    tmp_path, name="rc_fixture", choose="base"
):
    """Build a validated task-152-style roster-churn report.

    Args:
        tmp_path: Pytest temporary directory.
        name: Checkpoint subdirectory stem for the fixture run.
        choose: ``"base"`` or a candidate config name override.

    Returns:
        A dict with ``path``, ``sha256`` and the parsed ``report``.

    Raises:
        Nothing (toy runs propagate any driver error).
    """
    kwargs = _small_run_kwargs(tmp_path, name)
    kwargs["families"] = ("roster_churn",)
    kwargs["map_scope_report"] = _toy_map_scope_report(
        tmp_path, f"{name}_ms", choose="era_d00"
    )
    report = copy.deepcopy(driver.run_tune(_toy_tables(), **kwargs))
    if choose == "base":
        report["families"]["roster_churn"]["chosen"] = {
            "config": "base",
            "label": "roster_decay",
            "supported_by_cv": False,
            "note": "not supported by CV",
        }
    else:
        report["families"]["roster_churn"]["chosen"] = {
            "config": choose,
            "label": choose,
            "supported_by_cv": True,
            "note": "selected",
        }
    return {
        "path": f"{name}.json",
        "sha256": "e" * 64,
        "report": report,
    }


def _churn_elo_run_kwargs(
    tmp_path, name="ce", choose="base"
):
    """Return toy run_tune kwargs for a churn_elo family run.

    Args:
        tmp_path: Pytest temporary directory.
        name: Checkpoint subdirectory name.
        choose: Task-152 report chosen config (``"base"`` or other).

    Returns:
        A dict of keyword arguments for ``driver.run_tune``.

    Raises:
        Nothing (toy report helpers propagate errors).
    """
    kwargs = _small_run_kwargs(tmp_path, name)
    kwargs["families"] = ("churn_elo",)
    kwargs["map_scope_report"] = _toy_map_scope_report(
        tmp_path, f"{name}_ms", choose="era_d00"
    )
    kwargs["roster_churn_report"] = _toy_roster_churn_report(
        tmp_path, f"{name}_rc", choose=choose
    )
    return kwargs


def test_churn_elo_constants_grid_and_defaults():
    # Default families and CLI default are unchanged; churn_elo is
    # opt-in with BASE plus the three pre-registered rhos in order; a
    # bad rho raises ValueError.
    assert driver.FAMILIES == ("half_life", "elo_season")
    assert driver.parse_args([]).families == "half_life,elo_season"
    assert "churn_elo" in driver.KNOWN_FAMILIES
    assert driver.parse_families("churn_elo") == ("churn_elo",)
    assert driver.CHURN_ELO_GRID == (
        ("churn_elo_r025", 0.25),
        ("churn_elo_r050", 0.5),
        ("churn_elo_r100", 1.0),
    )
    overrides = (("m1", 1, ("p1", "p2", "p3", "p4", "p5")),)
    specs, entries = driver.build_config_specs(
        driver.HALF_LIFE_GRID,
        driver.ELO_POLICY_GRID,
        ("churn_elo",),
        roster_overrides=overrides,
    )
    expected = [
        "churn_elo_r025",
        "churn_elo_r050",
        "churn_elo_r100",
    ]
    assert list(specs) == ["base"] + expected
    curve = entries["churn_elo"]
    assert [spec.name for spec in curve] == ["base"] + expected
    assert curve[0] is specs["base"]
    for (name, rho), spec in zip(
        driver.CHURN_ELO_GRID, curve[1:]
    ):
        assert spec.family == "churn_elo"
        assert spec.label == name
        assert spec.churn_elo_policy is not None
        assert spec.churn_elo_policy.rho == rho
        assert spec.churn_elo_policy.roster_overrides == (
            ("m1", 1, ("p1", "p2", "p3", "p4", "p5")),
        )
    for bad_grid in (
        (("bad", 0.0),),
        (("bad", -0.25),),
        (("bad", 1.5),),
        (("bad", float("nan")),),
        (("bad", True),),
    ):
        with pytest.raises(ValueError):
            driver.build_config_specs(
                driver.HALF_LIFE_GRID,
                driver.ELO_POLICY_GRID,
                ("churn_elo",),
                churn_elo_grid=bad_grid,
            )


def test_churn_elo_tie_break_order():
    # BASE beats all on ties; then smaller rho wins.
    zero = {"point": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    def entry(config, rho, point):
        """Build one churn_elo curve entry for tie tests.

        Args:
            config: Config name.
            rho: Rho value or ``None`` for BASE.
            point: Point loss.

        Returns:
            A curve-entry dict with churn_elo params.

        Raises:
            Nothing.
        """
        return {
            "config": config,
            "label": (
                "no_churn_regression" if rho is None else config
            ),
            "params": {
                "half_life_days": None,
                "season_policy": None,
                "map_scope_policy": None,
                "roster_churn_policy": None,
                "churn_elo_policy": (
                    None
                    if rho is None
                    else {"rho": rho, "n_roster_overrides": 0}
                ),
            },
            "point_loss": point,
            "delta": zero,
        }

    base = entry("base", None, 0.5)
    r025 = entry("churn_elo_r025", 0.25, 0.5)
    r050 = entry("churn_elo_r050", 0.5, 0.5)
    r100 = entry("churn_elo_r100", 1.0, 0.5)
    assert driver.decide_family_choice(
        [base, r025, r050, r100], "churn_elo"
    )["raw_argmin"]["config"] == "base"
    no_base = copy.deepcopy(base)
    no_base["point_loss"] = 0.6
    assert driver.decide_family_choice(
        [no_base, r100, r050, r025], "churn_elo"
    )["raw_argmin"]["config"] == "churn_elo_r025"
    assert driver.decide_family_choice(
        [no_base, r100, r050], "churn_elo"
    )["raw_argmin"]["config"] == "churn_elo_r050"
    assert driver.decide_family_choice(
        [no_base, r100], "churn_elo"
    )["raw_argmin"]["config"] == "churn_elo_r100"


def test_churn_elo_candidates_rebuild_own_matrix(
    tmp_path, monkeypatch
):
    # Each churn-Elo candidate builds its own X (no BASE reuse) and has
    # losses different from BASE.
    _install_toy(monkeypatch)
    _force_churn_elo_decision(monkeypatch, "base")
    _FAKE_CHURN_ELO_CALLS.clear()
    _FAKE_FEATURE_CALLS.clear()
    kwargs = _churn_elo_run_kwargs(tmp_path, "ce_xreuse")
    report = driver.run_tune(_toy_tables(), **kwargs)
    non_none = [
        policy
        for policy in _FAKE_CHURN_ELO_CALLS
        if policy is not None
    ]
    assert [policy.rho for policy in non_none] == [
        rho for _name, rho in driver.CHURN_ELO_GRID
    ]
    base_loss = report["configs"]["base"]["primary"]["point"]
    for name, _rho in driver.CHURN_ELO_GRID:
        point = report["configs"][name]["primary"]["point"]
        assert point != base_loss
    assert report["families"]["churn_elo"]["grid"] == [
        {"config": "base", "label": "no_churn_regression"}
    ] + [
        {"config": name, "label": name}
        for name, _rho in driver.CHURN_ELO_GRID
    ]
    assert report["churn_elo_followups"]["status"] == "not_run"


def test_churn_elo_base_choice_followups_not_run(
    tmp_path, monkeypatch
):
    # Forcing BASE yields not_run, no follow-up checkpoint or calls.
    _install_toy(monkeypatch)
    _force_churn_elo_decision(monkeypatch, "base")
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
    kwargs = _churn_elo_run_kwargs(tmp_path, "ce_base_choice")
    calls["count"] = 0
    report = driver.run_tune(_toy_tables(), **kwargs)
    followups = report["churn_elo_followups"]
    assert followups["status"] == "not_run"
    assert followups["reason"] == "churn_elo chose BASE"
    assert followups["configs"] == {}
    assert followups["roster_churn_followup"] == {
        "status": "not_applicable",
        "reason": "task 152 roster_churn chose BASE",
        "report_sha256": "e" * 64,
    }
    assert calls["count"] == 4
    ckpt_dir = Path(kwargs["checkpoint_dir"])
    assert not (
        ckpt_dir / "churn_elo_r025_x_era_d00.json"
    ).exists()


def test_churn_elo_followup_params_rerun_and_sha(
    tmp_path, monkeypatch
):
    # A non-BASE choice runs one chosen x era_d00 follow-up with
    # checkpoints; reruns skip it; a changed map-scope report sha
    # recomputes only the follow-up.
    _install_toy(monkeypatch)
    _force_churn_elo_decision(monkeypatch, "churn_elo_r025")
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
    overrides = (("m000", 1, ("p1", "p2", "p3", "p4", "p5")),)
    kwargs = _churn_elo_run_kwargs(tmp_path, "ce_followup")
    kwargs["roster_overrides"] = overrides
    kwargs["identity_overrides_sha256"] = "b" * 64
    kwargs["identity_overrides_path"] = "overrides.json"
    calls["count"] = 0
    report = driver.run_tune(_toy_tables(), **kwargs)
    assert calls["count"] == 5
    followups = report["churn_elo_followups"]
    assert followups["status"] == "run"
    assert followups["chosen"] == "churn_elo_r025"
    combo_name = "churn_elo_r025_x_era_d00"
    assert list(followups["configs"]) == [combo_name]
    combo = followups["configs"][combo_name]
    assert combo["params"]["churn_elo_policy"] == {
        "rho": 0.25,
        "n_roster_overrides": 1,
    }
    assert combo["params"]["map_scope_policy"] == {
        "scope": "era",
        "discount": 0.0,
    }
    assert "delta_vs_base" in combo
    assert "delta_vs_chosen" in combo
    assert combo["primary"]["metric"] == "map_log_loss"
    assert followups["map_scope_report"]["chosen_config"] == (
        "era_d00"
    )
    assert followups["map_scope_report"]["chosen_policy"] == {
        "scope": "era",
        "discount": 0.0,
    }
    assert followups["roster_churn_followup"]["status"] == (
        "not_applicable"
    )
    assert report["identity_overrides"] == {
        "path": "overrides.json",
        "sha256": "b" * 64,
        "n_player_id_overrides": 1,
    }
    ckpt_dir = Path(kwargs["checkpoint_dir"])
    assert (ckpt_dir / f"{combo_name}.json").exists()
    calls["count"] = 0
    driver.run_tune(_toy_tables(), **kwargs)
    assert calls["count"] == 0
    changed = dict(kwargs)
    changed["map_scope_report"] = dict(
        kwargs["map_scope_report"]
    )
    changed["map_scope_report"]["sha256"] = "c" * 64
    driver.run_tune(_toy_tables(), **changed)
    assert calls["count"] == 1


def test_churn_elo_run_tune_refuses_non_base_152_choice(
    tmp_path, monkeypatch
):
    # A task-152 roster report choosing a non-BASE config raises in
    # run_tune before any fit.
    _install_toy(monkeypatch)
    kwargs = _churn_elo_run_kwargs(
        tmp_path, "ce_nonbase", choose="churn_h014"
    )

    def fail_fit(*args, **kwargs):
        """Fail if any fit is attempted.

        Args:
            *args: Positional args (unused).
            **kwargs: Keyword args (unused).

        Returns:
            Never returns.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("fit must not run")

    monkeypatch.setattr(
        region_splits, "run_rolling_evaluation", fail_fit
    )
    with pytest.raises(ValueError, match="152-chosen"):
        driver.run_tune(_toy_tables(), **kwargs)


def test_roster_churn_report_validation_and_choice():
    # Matching reports pass; git_head is ignored; every protocol/window/
    # V/input mismatch and a missing family raise ValueError.
    report = copy.deepcopy(_synthetic_prior_report())
    report["families"] = {
        "roster_churn": {
            "chosen": {
                "config": "base",
                "label": "roster_decay",
                "supported_by_cv": False,
                "note": "not supported by CV",
            }
        }
    }
    common = {
        "eval_start": "2025-12-01",
        "tune_end": driver.TUNE_END,
        "refit_days": 7,
        "runtime_guard_enabled": True,
        "windows": _prior_windows(),
        "eval_row_count": 10,
        "eval_match_count": 5,
        "inputs_sha256": {"matches": "h1"},
    }
    driver.validate_roster_churn_report(report, **common)
    changed = copy.deepcopy(report)
    changed["git_head"] = "different-head"
    driver.validate_roster_churn_report(changed, **common)
    changed = copy.deepcopy(report)
    changed["protocol"]["eval_start"] = "2024-01-01"
    with pytest.raises(ValueError):
        driver.validate_roster_churn_report(changed, **common)
    changed = copy.deepcopy(report)
    changed["windows"]["refit_days"] = 14
    with pytest.raises(ValueError):
        driver.validate_roster_churn_report(changed, **common)
    changed = copy.deepcopy(report)
    changed["protocol"]["runtime_guard_enabled"] = False
    with pytest.raises(ValueError):
        driver.validate_roster_churn_report(changed, **common)
    for key, value in (
        ("starts", ["2025-12-02"]),
        ("ends", ["2025-12-09"]),
    ):
        changed = copy.deepcopy(report)
        changed["windows"][key] = value
        with pytest.raises(ValueError):
            driver.validate_roster_churn_report(changed, **common)
    for key, value in (("n_rows", 11), ("n_matches", 6)):
        changed = copy.deepcopy(report)
        changed["validation_set"][key] = value
        with pytest.raises(ValueError):
            driver.validate_roster_churn_report(changed, **common)
    changed = copy.deepcopy(report)
    changed["inputs"] = {"matches": "other"}
    with pytest.raises(ValueError):
        driver.validate_roster_churn_report(changed, **common)
    changed = copy.deepcopy(report)
    del changed["families"]["roster_churn"]
    with pytest.raises(ValueError):
        driver.validate_roster_churn_report(changed, **common)
    missing = copy.deepcopy(report)
    del missing["families"]
    with pytest.raises(ValueError):
        driver.validate_roster_churn_report(missing, **common)


def test_churn_elo_main_cli_safety(monkeypatch, tmp_path):
    # Every churn_elo CLI violation raises ValueError before inputs are
    # hashed or tables are loaded.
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

    def fail_hash(*args, **kwargs):
        """Fail the test if compute_inputs_sha256 is ever called.

        Args:
            *args: Positional args (ignored).
            **kwargs: Keyword args (ignored).

        Returns:
            Nothing; always raises.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError(
            "compute_inputs_sha256 must not be called"
        )

    monkeypatch.setattr(driver, "load_tables", fail_load)
    monkeypatch.setattr(
        driver, "compute_inputs_sha256", fail_hash
    )
    map_scope_path = tmp_path / "map_scope.json"
    map_scope_path.write_text("{}\n")
    roster_path = tmp_path / "roster.json"
    roster_path.write_text(
        json.dumps(
            {
                "families": {
                    "roster_churn": {
                        "chosen": {"config": "base"}
                    }
                }
            }
        )
        + "\n"
    )
    nonbase_path = tmp_path / "roster_nonbase.json"
    nonbase_path.write_text(
        json.dumps(
            {
                "families": {
                    "roster_churn": {
                        "chosen": {"config": "churn_h014"}
                    }
                }
            }
        )
        + "\n"
    )
    overrides_path = tmp_path / "overrides.json"
    overrides_path.write_text(
        '{"schema_version": 1, "overrides": []}\n'
    )
    existing_report = tmp_path / "existing.json"
    existing_report.write_text("{}\n")
    new_report = tmp_path / "new_churn_elo.json"
    base_args = [
        "--families",
        "churn_elo",
        "--report-path",
        str(new_report),
        "--map-scope-report",
        str(map_scope_path),
        "--roster-churn-report",
        str(roster_path),
        "--identity-overrides",
        str(overrides_path),
    ]
    with pytest.raises(
        ValueError, match="churn_elo must be the only requested family"
    ):
        driver.main(
            [
                "--families",
                "churn_elo,map_scope",
                "--report-path",
                str(new_report),
                "--map-scope-report",
                str(map_scope_path),
                "--roster-churn-report",
                str(roster_path),
                "--identity-overrides",
                str(overrides_path),
            ]
        )
    with pytest.raises(
        ValueError,
        match="churn_elo requires an explicit --report-path",
    ):
        driver.main(
            [
                "--families",
                "churn_elo",
                "--map-scope-report",
                str(map_scope_path),
                "--roster-churn-report",
                str(roster_path),
                "--identity-overrides",
                str(overrides_path),
            ]
        )
    with pytest.raises(ValueError, match="already exists"):
        driver.main(
            [
                "--families",
                "churn_elo",
                "--report-path",
                str(existing_report),
                "--map-scope-report",
                str(map_scope_path),
                "--roster-churn-report",
                str(roster_path),
                "--identity-overrides",
                str(overrides_path),
            ]
        )
    for flag in (
        "--map-scope-report",
        "--roster-churn-report",
        "--identity-overrides",
    ):
        trimmed = list(base_args)
        idx = trimmed.index(flag)
        del trimmed[idx : idx + 2]
        with pytest.raises(
            ValueError,
            match=re.escape(f"churn_elo requires {flag}"),
        ):
            driver.main(trimmed)
    for flag, key in (
        ("--map-scope-report", "map_scope"),
        ("--roster-churn-report", "roster"),
        ("--identity-overrides", "overrides"),
    ):
        missing_args = list(base_args)
        idx = missing_args.index(flag)
        missing_args[idx + 1] = str(
            tmp_path / f"missing_{key}.json"
        )
        with pytest.raises(
            ValueError,
            match=f"{re.escape(flag)} .*does not exist",
        ):
            driver.main(missing_args)
    nonbase_args = list(base_args)
    nonbase_args[
        nonbase_args.index("--roster-churn-report") + 1
    ] = str(nonbase_path)
    with pytest.raises(ValueError, match="152-chosen"):
        driver.main(nonbase_args)
    with pytest.raises(
        ValueError, match=re.escape("<map-scope-report>.d")
    ):
        driver.main(
            base_args
            + ["--checkpoint-dir", str(map_scope_path) + ".d"]
        )
    with pytest.raises(
        ValueError, match=re.escape("<roster-churn-report>.d")
    ):
        driver.main(
            base_args
            + ["--checkpoint-dir", str(roster_path) + ".d"]
        )
    with pytest.raises(
        ValueError,
        match="--roster-churn-report requires --families churn_elo",
    ):
        driver.main(
            [
                "--families",
                "half_life",
                "--report-path",
                str(new_report),
                "--roster-churn-report",
                str(roster_path),
            ]
        )
    with pytest.raises(
        ValueError,
        match="--map-scope-report requires --families",
    ):
        driver.main(
            [
                "--families",
                "half_life",
                "--report-path",
                str(new_report),
                "--map-scope-report",
                str(map_scope_path),
            ]
        )


def test_churn_elo_fingerprint_protocol_and_caveats(
    tmp_path, monkeypatch
):
    # Fingerprint/protocol carry churn_elo_grid and the tie-break;
    # roster_churn_report sha is in the fingerprint; churn-Elo caveats
    # and report keys appear only when the family ran.
    _install_toy(monkeypatch)
    _force_churn_elo_decision(monkeypatch, "base")
    overrides = (("m000", 1, ("p1", "p2", "p3", "p4", "p5")),)
    kwargs = _churn_elo_run_kwargs(tmp_path, "ce_meta")
    kwargs["roster_overrides"] = overrides
    kwargs["identity_overrides_sha256"] = "d" * 64
    kwargs["identity_overrides_path"] = "overrides.json"
    report = driver.run_tune(_toy_tables(), **kwargs)
    expected_grid = [
        {"name": name, "rho": float(rho)}
        for name, rho in driver.CHURN_ELO_GRID
    ]
    assert report["protocol"]["churn_elo_grid"] == expected_grid
    assert report["protocol"]["tie_break_churn_elo"] == (
        "BASE, then smaller rho"
    )
    saved = json.loads(
        (
            Path(kwargs["checkpoint_dir"]) / "base.json"
        ).read_text()
    )
    assert saved["fingerprint"]["churn_elo_grid"] == (
        expected_grid
    )
    assert saved["fingerprint"][
        "roster_churn_report_sha256"
    ] == "e" * 64
    assert saved["fingerprint"][
        "identity_overrides_sha256"
    ] == "d" * 64
    assert report["roster_churn_report"] == {
        "path": kwargs["roster_churn_report"]["path"],
        "sha256": "e" * 64,
        "chosen_config": "base",
    }
    assert report["identity_overrides"] == {
        "path": "overrides.json",
        "sha256": "d" * 64,
        "n_player_id_overrides": 1,
    }
    for key in (
        "n_events_by_season",
        "n_nonzero_by_season",
        "churn_value_counts_by_season",
    ):
        assert key in report["churn_elo_events"]
    for key in (
        "churn_elo_own_match_opener",
        "churn_elo_new_identity_none",
        "churn_elo_event_definition",
        "churn_elo_target_global_initial",
        "churn_elo_exclusive_with_season_policy",
        "churn_elo_serving_not_wired",
        "churn_elo_2026_unused",
        "churn_elo_three_candidates",
    ):
        assert key in report["caveats"]
    legacy_kwargs = _small_run_kwargs(tmp_path, "ce_meta_legacy")
    legacy_kwargs["families"] = ("half_life",)
    legacy_report = driver.run_tune(
        _toy_tables(), **legacy_kwargs
    )
    assert "churn_elo_own_match_opener" not in (
        legacy_report["caveats"]
    )
    assert "churn_elo_three_candidates" not in (
        legacy_report["caveats"]
    )
    assert "roster_churn_report" not in legacy_report
    assert "churn_elo_events" not in legacy_report
    assert "identity_overrides" not in legacy_report
    assert legacy_report["churn_elo_followups"] is None
    assert legacy_report["protocol"]["churn_elo_grid"] == (
        expected_grid
    )
    legacy_saved = json.loads(
        (
            Path(legacy_kwargs["checkpoint_dir"]) / "base.json"
        ).read_text()
    )
    assert legacy_saved["fingerprint"][
        "roster_churn_report_sha256"
    ] is None


def _force_player_continuity_decision(
    monkeypatch, chosen_config="pc_young"
):
    """Force the player_continuity family decision for tests.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        chosen_config: ``"base"``, ``"pc_young"`` or ``"pc_all"``.

    Returns:
        Nothing (patches ``driver.decide_family_choice``).

    Raises:
        Nothing.
    """
    real = driver.decide_family_choice

    def forced(curve, family):
        """Force only the player_continuity chosen block.

        Args:
            curve: Family curve entries.
            family: Family name.

        Returns:
            The real decision with the player_continuity chosen block
            overridden.

        Raises:
            StopIteration: If ``chosen_config`` is absent from
                ``curve``.
        """
        result = real(curve, family)
        if family != "player_continuity":
            return result
        if chosen_config == "base":
            base_entry = next(
                entry
                for entry in curve
                if entry["config"] == "base"
            )
            result["chosen"] = {
                "config": "base",
                "label": base_entry["label"],
                "supported_by_cv": False,
                "note": "not supported by CV",
            }
            result["rule"]["threshold_met"] = False
        else:
            candidate = next(
                entry
                for entry in curve
                if entry["config"] == chosen_config
            )
            result["raw_argmin"] = {
                "config": candidate["config"],
                "label": candidate["label"],
                "point_loss": float(candidate["point_loss"]),
            }
            result["chosen"] = {
                "config": candidate["config"],
                "label": candidate["label"],
                "supported_by_cv": True,
                "note": "selected",
            }
            result["rule"]["threshold_met"] = True
        return result

    monkeypatch.setattr(driver, "decide_family_choice", forced)


def _player_continuity_run_kwargs(tmp_path, name="pc"):
    """Return toy run_tune kwargs for a player_continuity run.

    Args:
        tmp_path: Pytest temporary directory.
        name: Checkpoint subdirectory name.

    Returns:
        A dict of keyword arguments for ``driver.run_tune``.

    Raises:
        Nothing (toy report helpers propagate errors).
    """
    kwargs = _small_run_kwargs(tmp_path, name)
    kwargs["families"] = ("player_continuity",)
    kwargs["map_scope_report"] = _toy_map_scope_report(
        tmp_path, f"{name}_ms", choose="era_d00"
    )
    return kwargs


def test_player_continuity_constants_grid_and_defaults():
    # Default families and CLI default are unchanged; player_continuity
    # is opt-in with BASE plus the two pre-registered scopes in order; a
    # bad scope raises ValueError.
    assert driver.FAMILIES == ("half_life", "elo_season")
    assert driver.parse_args([]).families == "half_life,elo_season"
    assert "player_continuity" in driver.KNOWN_FAMILIES
    assert driver.parse_families("player_continuity") == (
        "player_continuity",
    )
    assert driver.PLAYER_CONTINUITY_GRID == (
        ("pc_young", "young"),
        ("pc_all", "all"),
    )
    specs, entries = driver.build_config_specs(
        driver.HALF_LIFE_GRID,
        driver.ELO_POLICY_GRID,
        ("player_continuity",),
    )
    expected = ["pc_young", "pc_all"]
    assert list(specs) == ["base"] + expected
    curve = entries["player_continuity"]
    assert [spec.name for spec in curve] == ["base"] + expected
    assert curve[0] is specs["base"]
    for (name, scope), spec in zip(
        driver.PLAYER_CONTINUITY_GRID, curve[1:]
    ):
        assert spec.family == "player_continuity"
        assert spec.label == name
        assert spec.player_continuity_policy is not None
        assert spec.player_continuity_policy.scope == scope
        assert spec.player_continuity_policy.roster_source == (
            "own_match"
        )
    with pytest.raises(ValueError):
        driver.build_config_specs(
            driver.HALF_LIFE_GRID,
            driver.ELO_POLICY_GRID,
            ("player_continuity",),
            player_continuity_grid=(("bad", "weird"),),
        )


def test_player_continuity_tie_break_order():
    # BASE beats all on ties; then pc_young beats pc_all.
    zero = {"point": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    def entry(config, scope, point):
        """Build one player_continuity curve entry for tie tests.

        Args:
            config: Config name.
            scope: Scope or ``None`` for BASE.
            point: Point loss.

        Returns:
            A curve-entry dict with player-continuity params.

        Raises:
            Nothing.
        """
        return {
            "config": config,
            "label": "team_form" if scope is None else config,
            "params": {
                "half_life_days": None,
                "season_policy": None,
                "map_scope_policy": None,
                "roster_churn_policy": None,
                "churn_elo_policy": None,
                "player_continuity_policy": (
                    None
                    if scope is None
                    else {
                        "scope": scope,
                        "roster_source": "own_match",
                    }
                ),
            },
            "point_loss": point,
            "delta": zero,
        }

    base = entry("base", None, 0.5)
    young = entry("pc_young", "young", 0.5)
    all_entry = entry("pc_all", "all", 0.5)
    assert driver.decide_family_choice(
        [base, young, all_entry], "player_continuity"
    )["raw_argmin"]["config"] == "base"
    no_base = copy.deepcopy(base)
    no_base["point_loss"] = 0.6
    assert driver.decide_family_choice(
        [no_base, all_entry, young], "player_continuity"
    )["raw_argmin"]["config"] == "pc_young"
    lower_all = entry("pc_all", "all", 0.4)
    assert driver.decide_family_choice(
        [no_base, young, lower_all], "player_continuity"
    )["raw_argmin"]["config"] == "pc_all"


def test_player_continuity_candidates_rebuild_own_matrix(
    tmp_path, monkeypatch
):
    # Each player-continuity candidate builds its own X (no BASE reuse)
    # and has losses different from BASE's.
    _install_toy(monkeypatch)
    _force_player_continuity_decision(monkeypatch, "base")
    _FAKE_PLAYER_CONTINUITY_CALLS.clear()
    kwargs = _player_continuity_run_kwargs(tmp_path, "pc_xreuse")
    report = driver.run_tune(_toy_tables(), **kwargs)
    non_none = [
        policy
        for policy in _FAKE_PLAYER_CONTINUITY_CALLS
        if policy is not None
    ]
    assert [policy.scope for policy in non_none] == [
        scope for _name, scope in driver.PLAYER_CONTINUITY_GRID
    ]
    base_loss = report["configs"]["base"]["primary"]["point"]
    for name, _scope in driver.PLAYER_CONTINUITY_GRID:
        point = report["configs"][name]["primary"]["point"]
        assert point != base_loss
    assert report["families"]["player_continuity"]["grid"] == [
        {"config": "base", "label": "team_form"}
    ] + [
        {"config": name, "label": name}
        for name, _scope in driver.PLAYER_CONTINUITY_GRID
    ]
    assert report["player_continuity_followups"]["status"] == "not_run"


def test_player_continuity_base_choice_followups_not_run(
    tmp_path, monkeypatch
):
    # Forcing BASE yields not_run, no follow-up checkpoint or calls.
    _install_toy(monkeypatch)
    _force_player_continuity_decision(monkeypatch, "base")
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
    kwargs = _player_continuity_run_kwargs(tmp_path, "pc_base_choice")
    calls["count"] = 0
    report = driver.run_tune(_toy_tables(), **kwargs)
    followups = report["player_continuity_followups"]
    assert followups["status"] == "not_run"
    assert followups["reason"] == "player_continuity chose BASE"
    assert followups["configs"] == {}
    assert followups["strict_reading"] is None
    assert followups["chosen"] == "base"
    assert calls["count"] == 3
    ckpt_dir = Path(kwargs["checkpoint_dir"])
    assert not (ckpt_dir / "pc_young_strict.json").exists()
    assert not (ckpt_dir / "pc_young_x_era_d00.json").exists()


def test_player_continuity_followups_params_rerun_sha_and_reading(
    tmp_path, monkeypatch
):
    # A non-BASE choice runs the strict and x_era_d00 follow-ups with
    # checkpoints; reruns skip them; a changed map-scope sha recomputes
    # only the follow-ups; the strict reading follows the 0.5 rule.
    _install_toy(monkeypatch)
    _force_player_continuity_decision(monkeypatch, "pc_young")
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
    kwargs = _player_continuity_run_kwargs(tmp_path, "pc_followup")
    calls["count"] = 0
    report = driver.run_tune(_toy_tables(), **kwargs)
    assert calls["count"] == 5
    followups = report["player_continuity_followups"]
    assert followups["status"] == "run"
    assert followups["chosen"] == "pc_young"
    strict_name = "pc_young_strict"
    combo_name = "pc_young_x_era_d00"
    assert list(followups["configs"]) == [strict_name, combo_name]
    strict = followups["configs"][strict_name]
    assert strict["params"]["player_continuity_policy"] == {
        "scope": "young",
        "roster_source": "previous_match",
    }
    assert strict["params"]["map_scope_policy"] is None
    combo = followups["configs"][combo_name]
    assert combo["params"]["player_continuity_policy"] == {
        "scope": "young",
        "roster_source": "own_match",
    }
    assert combo["params"]["map_scope_policy"] == {
        "scope": "era",
        "discount": 0.0,
    }
    for block in (strict, combo):
        assert "delta_vs_base" in block
        assert "delta_vs_chosen" in block
        assert "metrics" in block
        assert block["primary"]["metric"] == "map_log_loss"
    assert followups["map_scope_report"]["chosen_config"] == (
        "era_d00"
    )
    assert followups["map_scope_report"]["chosen_policy"] == {
        "scope": "era",
        "discount": 0.0,
    }
    chosen_delta = report["configs"]["pc_young"]["primary"][
        "delta_vs_base"
    ]["point"]
    expected_reading = (
        driver._player_continuity_strict_reading(
            strict["delta_vs_base"]["point"], chosen_delta
        )
    )
    assert followups["strict_reading"] == expected_reading
    ckpt_dir = Path(kwargs["checkpoint_dir"])
    assert (ckpt_dir / f"{strict_name}.json").exists()
    assert (ckpt_dir / f"{combo_name}.json").exists()
    calls["count"] = 0
    driver.run_tune(_toy_tables(), **kwargs)
    assert calls["count"] == 0
    changed = dict(kwargs)
    changed["map_scope_report"] = dict(
        kwargs["map_scope_report"]
    )
    changed["map_scope_report"]["sha256"] = "c" * 64
    driver.run_tune(_toy_tables(), **changed)
    assert calls["count"] == 2
    # The 0.5 rule on both sides of the threshold.
    assert driver._player_continuity_strict_reading(
        -0.01, -0.02
    ) == "own-match lineup does not drive the gain"
    assert driver._player_continuity_strict_reading(
        -0.011, -0.02
    ) == "own-match lineup does not drive the gain"
    assert driver._player_continuity_strict_reading(
        -0.009, -0.02
    ) == (
        "gain depends on the own-match lineup; adoption must "
        "source the roster ex-ante"
    )


def test_player_continuity_requires_map_scope_report(
    tmp_path, monkeypatch
):
    # run_tune without map_scope_report raises ValueError before any
    # config is evaluated.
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
    kwargs = _small_run_kwargs(tmp_path, "pc_no_ms")
    kwargs["families"] = ("player_continuity",)
    with pytest.raises(ValueError):
        driver.run_tune(_toy_tables(), **kwargs)
    assert calls["count"] == 0


def test_player_continuity_main_cli_safety(monkeypatch, tmp_path):
    # Every player_continuity CLI violation raises ValueError before
    # inputs are hashed or tables are loaded.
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

    def fail_hash(*args, **kwargs):
        """Fail the test if compute_inputs_sha256 is ever called.

        Args:
            *args: Positional args (ignored).
            **kwargs: Keyword args (ignored).

        Returns:
            Nothing; always raises.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError(
            "compute_inputs_sha256 must not be called"
        )

    monkeypatch.setattr(driver, "load_tables", fail_load)
    monkeypatch.setattr(
        driver, "compute_inputs_sha256", fail_hash
    )
    map_scope_path = tmp_path / "map_scope.json"
    map_scope_path.write_text("{}\n")
    overrides_path = tmp_path / "overrides.json"
    overrides_path.write_text(
        '{"schema_version": 1, "overrides": []}\n'
    )
    roster_path = tmp_path / "roster.json"
    roster_path.write_text("{}\n")
    existing_report = tmp_path / "existing.json"
    existing_report.write_text("{}\n")
    new_report = tmp_path / "new_pc.json"
    base_args = [
        "--families",
        "player_continuity",
        "--report-path",
        str(new_report),
        "--map-scope-report",
        str(map_scope_path),
    ]
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "player_continuity,map_scope",
                "--report-path",
                str(new_report),
                "--map-scope-report",
                str(map_scope_path),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "player_continuity",
                "--map-scope-report",
                str(map_scope_path),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "player_continuity",
                "--report-path",
                str(existing_report),
                "--map-scope-report",
                str(map_scope_path),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "player_continuity",
                "--report-path",
                str(new_report),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "player_continuity",
                "--report-path",
                str(new_report),
                "--map-scope-report",
                str(tmp_path / "missing_ms.json"),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            base_args
            + ["--checkpoint-dir", str(map_scope_path) + ".d"]
        )
    with pytest.raises(ValueError):
        driver.main(
            base_args + ["--identity-overrides", str(overrides_path)]
        )
    with pytest.raises(ValueError):
        driver.main(
            base_args + ["--roster-churn-report", str(roster_path)]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "half_life",
                "--report-path",
                str(new_report),
                "--identity-overrides",
                str(overrides_path),
            ]
        )
    with pytest.raises(ValueError):
        driver.main(
            [
                "--families",
                "half_life",
                "--report-path",
                str(new_report),
                "--map-scope-report",
                str(map_scope_path),
            ]
        )


def test_player_continuity_fingerprint_protocol_and_caveats(
    tmp_path, monkeypatch
):
    # Fingerprint/protocol carry the player-continuity grid and the
    # tie-break; the caveats and player_continuity_followups appear
    # only when the family ran (null otherwise).
    _install_toy(monkeypatch)
    _force_player_continuity_decision(monkeypatch, "base")
    kwargs = _player_continuity_run_kwargs(tmp_path, "pc_meta")
    report = driver.run_tune(_toy_tables(), **kwargs)
    expected_grid = [
        {
            "name": name,
            "scope": scope,
            "roster_source": "own_match",
        }
        for name, scope in driver.PLAYER_CONTINUITY_GRID
    ]
    assert report["protocol"]["player_continuity_grid"] == (
        expected_grid
    )
    assert report["protocol"]["tie_break_player_continuity"] == (
        "BASE, then pc_young, then pc_all"
    )
    saved = json.loads(
        (
            Path(kwargs["checkpoint_dir"]) / "base.json"
        ).read_text()
    )
    assert saved["fingerprint"]["player_continuity_grid"] == (
        expected_grid
    )
    for key in (
        "player_continuity_own_match_lineup",
        "player_continuity_overrides_not_applied",
        "player_continuity_unknown_players_dropped",
        "player_continuity_identity_agnostic_history",
        "player_continuity_m55_interaction_unmeasured",
        "player_continuity_rating_nulls",
        "player_continuity_untuned_window",
        "player_continuity_serving_not_wired",
        "player_continuity_2026_unused",
        "player_continuity_two_candidates",
    ):
        assert key in report["caveats"]
    legacy_kwargs = _small_run_kwargs(tmp_path, "pc_meta_legacy")
    legacy_kwargs["families"] = ("half_life",)
    legacy_report = driver.run_tune(
        _toy_tables(), **legacy_kwargs
    )
    assert "player_continuity_own_match_lineup" not in (
        legacy_report["caveats"]
    )
    assert (
        "player_continuity_two_candidates"
        not in legacy_report["caveats"]
    )
    assert legacy_report["player_continuity_followups"] is None
    assert legacy_report["protocol"]["player_continuity_grid"] == (
        expected_grid
    )
    legacy_saved = json.loads(
        (
            Path(legacy_kwargs["checkpoint_dir"]) / "base.json"
        ).read_text()
    )
    assert legacy_saved["fingerprint"][
        "player_continuity_grid"
    ] == expected_grid


def test_l2_lambda_grid_and_specs():
    # The M56 grid is fixed and build_config_specs turns it into BASE
    # plus one l2_lambda spec per grid entry.
    assert driver.L2_LAMBDA_GRID == (
        ("l2_0p03", 0.03),
        ("l2_0p1", 0.1),
        ("l2_0p3", 0.3),
        ("l2_3", 3.0),
        ("l2_10", 10.0),
    )
    assert "l2_lambda" in driver.KNOWN_FAMILIES
    specs, entries = driver.build_config_specs(
        (math.inf,), (("elo_fixed", SeasonPolicy()),),
        ("l2_lambda",),
    )
    family = entries["l2_lambda"]
    assert family[0].name == "base"
    assert family[0].l2_lambda is None
    assert [spec.name for spec in family[1:]] == [
        name for name, _value in driver.L2_LAMBDA_GRID
    ]
    for spec, (name, value) in zip(
        family[1:], driver.L2_LAMBDA_GRID
    ):
        assert spec.family == "l2_lambda"
        assert spec.label == name
        assert spec.l2_lambda == value
        assert spec.half_life_days is None
        assert spec.season_policy is None
        assert spec.map_scope_policy is None
        assert spec.roster_churn_policy is None
        assert spec.churn_elo_policy is None
        assert spec.player_continuity_policy is None
        assert specs[name] is spec


@pytest.mark.parametrize(
    "grid",
    [
        (("x", 1.0),),
        (("x", 0.0),),
        (("x", -1.0),),
        (("x", float("nan")),),
        (("x", float("inf")),),
        (("x", True),),
        (("a", 0.1), ("a", 0.3)),
    ],
)
def test_l2_lambda_validation_errors(grid):
    # Invalid lambdas (BASE, non-positive, non-finite, bool) and
    # duplicate names raise ValueError.
    with pytest.raises(ValueError):
        driver.build_config_specs(
            (math.inf,), (("elo_fixed", SeasonPolicy()),),
            ("l2_lambda",), l2_lambda_grid=grid,
        )


def test_params_dict_base_unchanged_and_lambda_key():
    # BASE keeps the existing six params keys; a lambda spec adds one.
    specs, _entries = driver.build_config_specs(
        (math.inf,), (("elo_fixed", SeasonPolicy()),),
        ("l2_lambda",),
    )
    base = driver._params_dict(specs["base"])
    assert set(base.keys()) == {
        "half_life_days",
        "season_policy",
        "map_scope_policy",
        "roster_churn_policy",
        "churn_elo_policy",
        "player_continuity_policy",
    }
    assert "l2_lambda" not in base
    candidate = driver._params_dict(specs["l2_3"])
    assert candidate["l2_lambda"] == 3.0
    assert set(candidate.keys()) == set(base.keys()) | {"l2_lambda"}


def test_l2_lambda_tie_break_order():
    # BASE sorts first; among candidates the larger lambda wins.
    def entry(name, lam):
        """Build a tie-break entry with a lambda param.

        Args:
            name: Config name.
            lam: The lambda value.

        Returns:
            A curve-entry mapping.

        Raises:
            Nothing.
        """
        return {
            "config": name,
            "label": name,
            "params": {"l2_lambda": lam},
        }

    assert driver._tie_key(entry("base", 1.0), "l2_lambda") == (
        0,
        0.0,
    )
    assert driver._tie_key(entry("l2_10", 10.0), "l2_lambda") == (
        1,
        -10.0,
    )
    entries = [
        {
            "config": "base",
            "label": "l2_1p0",
            "params": {},
            "point_loss": 1.0,
            "delta": {
                "point": 0.0,
                "ci95_low": -1.0,
                "ci95_high": 1.0,
            },
        }
    ]
    for name, lam in (("l2_0p1", 0.1), ("l2_3", 3.0), ("l2_10", 10.0)):
        entries.append(
            {
                "config": name,
                "label": name,
                "params": {"l2_lambda": lam},
                "point_loss": 0.5,
                "delta": {
                    "point": -0.5,
                    "ci95_low": -0.9,
                    "ci95_high": -0.1,
                },
            }
        )
    decision = driver.decide_family_choice(entries, "l2_lambda")
    assert decision["raw_argmin"]["config"] == "l2_10"


def test_l2_lambda_reaches_model_config(tmp_path, monkeypatch):
    # The spec lambda is applied to the ModelConfig on the exact path
    # and BASE gets lambda 1.0.
    _install_toy(monkeypatch)
    original = region_splits.run_rolling_evaluation
    seen = []

    def capture_run(*args, **kwargs):
        """Record the ModelConfig lambda and meta then delegate.

        Args:
            *args: Positional args for run_rolling_evaluation.
            **kwargs: Keyword args for run_rolling_evaluation.

        Returns:
            The real function's result.

        Raises:
            Nothing (errors propagate).
        """
        config = (
            kwargs["config"] if "config" in kwargs else args[3]
        )
        seen.append((config.l2_lambda, dict(config.meta)))
        return original(*args, **kwargs)

    monkeypatch.setattr(
        region_splits, "run_rolling_evaluation", capture_run
    )
    kwargs = _small_run_kwargs(tmp_path, "l2_capture")
    kwargs["families"] = ("l2_lambda",)
    kwargs["l2_lambda_grid"] = (("l2_0p3", 0.3),)
    driver.run_tune(_toy_tables(), **kwargs)
    assert sorted(item[0] for item in seen) == [0.3, 1.0]
    meta_by_lambda = {lam: meta for lam, meta in seen}
    assert meta_by_lambda[1.0] == {}
    assert meta_by_lambda[0.3] == {"l2_lambda": 0.3}


def test_l2_lambda_checkpoints_and_detail(tmp_path, monkeypatch):
    # Default checkpoints keep the exact old key set and losses; the
    # l2_lambda run adds the D4 detail keys with aligned shapes and
    # identical losses.
    _install_toy(monkeypatch)
    default_kwargs = _small_run_kwargs(tmp_path, "l2_default")
    default_report = driver.run_tune(
        _toy_tables(), **default_kwargs
    )
    default_dir = Path(default_kwargs["checkpoint_dir"])
    candidate = json.loads(
        (default_dir / "hl300.json").read_text()
    )
    assert set(candidate.keys()) == {
        "config",
        "family",
        "label",
        "params",
        "fingerprint",
        "runtime_seconds",
        "feature_seconds",
        "match_ids",
        "map_indices",
        "window_indices",
        "losses",
    }
    l2_kwargs = _small_run_kwargs(tmp_path, "l2_detail")
    l2_kwargs["families"] = ("l2_lambda",)
    l2_kwargs["l2_lambda_grid"] = (("l2_0p3", 0.3),)
    l2_report = driver.run_tune(_toy_tables(), **l2_kwargs)
    l2_dir = Path(l2_kwargs["checkpoint_dir"])
    for name in ("base", "l2_0p3"):
        saved = json.loads((l2_dir / f"{name}.json").read_text())
        n = len(saved["match_ids"])
        assert set(saved.keys()) == {
            "config",
            "family",
            "label",
            "params",
            "fingerprint",
            "runtime_seconds",
            "feature_seconds",
            "match_ids",
            "map_indices",
            "window_indices",
            "losses",
            "probs",
            "outcome_ordinal",
            "dates",
            "window_detail",
        } | ({"runtime_guard"} if name == "base" else set())
        assert set(saved["probs"].keys()) == {
            "ordinal",
            "temperature",
        }
        for kind in ("ordinal", "temperature"):
            assert len(saved["probs"][kind]) == n
            assert all(
                len(row) == 4 for row in saved["probs"][kind]
            )
        assert len(saved["outcome_ordinal"]) == n
        assert len(saved["dates"]) == n
        assert saved["window_detail"]
        for window_entry in saved["window_detail"]:
            assert set(window_entry.keys()) == {
                "index",
                "temperature",
                "n_train_maps",
                "converged",
                "coefficients",
            }
            assert isinstance(window_entry["converged"], bool)
            assert window_entry["coefficients"]
    base_saved = json.loads(
        (l2_dir / "base.json").read_text()
    )
    default_base = json.loads(
        (default_dir / "base.json").read_text()
    )
    assert base_saved["losses"] == default_base["losses"]
    assert (
        l2_report["configs"]["base"]["primary"]["point"]
        == default_report["configs"]["base"]["primary"]["point"]
    )


def test_l2_lambda_toy_report_protocol_and_caveats(
    tmp_path, monkeypatch
):
    # A toy l2_lambda run carries the family curve, grid, caveats and
    # record_detail fingerprint; a default run carries none of them.
    _install_toy(monkeypatch)
    l2_kwargs = _small_run_kwargs(tmp_path, "l2_report")
    l2_kwargs["families"] = ("l2_lambda",)
    l2_kwargs["l2_lambda_grid"] = (
        ("l2_0p3", 0.3),
        ("l2_3", 3.0),
    )
    report = driver.run_tune(_toy_tables(), **l2_kwargs)
    family = report["families"]["l2_lambda"]
    assert family["family"] == "l2_lambda"
    assert family["grid"] == [
        {"config": "base", "label": "l2_1p0"},
        {"config": "l2_0p3", "label": "l2_0p3"},
        {"config": "l2_3", "label": "l2_3"},
    ]
    assert family["curve"][0]["label"] == "l2_1p0"
    assert report["protocol"]["l2_lambda_grid"] == [
        {"config": "l2_0p3", "l2_lambda": 0.3},
        {"config": "l2_3", "l2_lambda": 3.0},
    ]
    for key in (
        "l2_lambda_world_multi_only",
        "l2_lambda_temperature_interaction",
        "l2_lambda_serving",
        "l2_lambda_t_grid_bounds",
    ):
        assert key in report["caveats"]
    saved = json.loads(
        (Path(l2_kwargs["checkpoint_dir"]) / "base.json").read_text()
    )
    assert saved["fingerprint"]["record_detail"] is True
    assert saved["params"] == driver._params_dict(
        driver.ConfigSpec(
            name="base",
            family=None,
            label=None,
            half_life_days=None,
            season_policy=None,
        )
    )
    default_kwargs = _small_run_kwargs(tmp_path, "l2_default_meta")
    default_report = driver.run_tune(
        _toy_tables(), **default_kwargs
    )
    assert "l2_lambda_grid" not in default_report["protocol"]
    assert not any(
        key.startswith("l2_") for key in default_report["caveats"]
    )
    default_saved = json.loads(
        (Path(default_kwargs["checkpoint_dir"]) / "base.json").read_text()
    )
    assert "record_detail" not in default_saved["fingerprint"]
    assert "l2_lambda" not in default_saved["params"]


def test_l2_lambda_cli_accepts_family():
    # --families l2_lambda parses without any new flag.
    assert driver.parse_families("l2_lambda") == ("l2_lambda",)
    args = driver.parse_args(["--families", "l2_lambda"])
    assert args.families == "l2_lambda"
