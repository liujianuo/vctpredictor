"""Fast synthetic tests for drivers.evaluate_season_holdout (151)."""

from __future__ import annotations

import dataclasses
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivers import evaluate_season_holdout as driver
from drivers import tune_temporal_policy as tune_driver
from evaluation import region_splits
from features.map_win_rate import MapScopePolicy
from models import _shared
from utils import asof

_MISSING = object()
_FAKE_FEATURE_CALLS: list = []
_FAKE_CONFIG_CALLS: list = []


def _toy_tables(*, extra_post_holdout: int = 2):
    """Build a tiny five-table corpus with 2025 rows and 2026 holdout.

    Args:
        extra_post_holdout: Number of matches dated on/after the toy
            ``holdout_end`` (2026-03-01) to append after the holdout.

    Returns:
        A ``(matches, maps, labels, pms, veto)`` 5-tuple of DataFrames.

    Raises:
        Nothing.
    """
    dates = []
    start = pd.Timestamp("2025-11-01")
    for offset in range(60):
        dates.append(start + pd.Timedelta(days=offset))
    for week in range(6):
        day = pd.Timestamp("2026-01-05") + pd.Timedelta(
            days=7 * week
        )
        for _ in range(4):
            dates.append(day)
    for offset in range(int(extra_post_holdout)):
        dates.append(
            pd.Timestamp("2026-03-10")
            + pd.Timedelta(days=7 * offset)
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
        label_rows.append(
            {
                "match_id": match_id,
                "map_index": 0,
                "outcome_ordinal": index % 4,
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
    rows,
    season_policy=None,
    map_scope_policy=None,
) -> np.ndarray:
    """Return a deterministic outcome-free toy design matrix.

    Args:
        rows: The toy feature rows.
        season_policy: Optional Elo policy (unused perturbation).
        map_scope_policy: Optional map-scope policy perturbing column 0
            so map-scope configs see a different matrix.

    Returns:
        An ``(n, 13)`` float numpy array.

    Raises:
        Nothing.
    """
    n_rows = len(rows)
    if n_rows == 0:
        return np.zeros(
            (0, len(_shared.FEATURE_NAMES)), dtype=float
        )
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
        )
    if map_scope_policy is not None:
        scope_shift = (
            1.7 if map_scope_policy.scope == "stint" else 0.6
        )
        matrix[:, 0] += (
            scope_shift
            * (1.0 + float(map_scope_policy.discount))
            * ((positions % 3.0) - 1.0)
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
    map_scope_policy=_MISSING,
):
    """Return a lightweight config with the toy feature builder.

    Args:
        name: Config name.
        form: Unused model form spec.
        matches_df: Unused matches table.
        maps_df: Unused maps table.
        pms_df: Unused player-map-stats table.
        initial_ratings: Unused priors.
        season_policy: Optional Elo policy closed over.
        half_life_days: Optional decay half-life stored on the config.
        map_scope_policy: Optional map-scope policy; the ``_MISSING``
            sentinel records whether the keyword was passed.

    Returns:
        A ``region_splits.ModelConfig`` using the toy feature matrix.

    Raises:
        Nothing.
    """
    policy_present = map_scope_policy is not _MISSING
    policy = None if not policy_present else map_scope_policy
    _FAKE_CONFIG_CALLS.append(
        {
            "name": name,
            "season_policy": season_policy,
            "half_life_days": half_life_days,
            "map_scope_policy_present": bool(policy_present),
            "map_scope_policy": policy,
        }
    )

    def feature_fn(rows):
        """Build the toy design matrix and record the policy given.

        Args:
            rows: The toy feature rows.

        Returns:
            The ``(n, 13)`` float matrix.

        Raises:
            Nothing.
        """
        _FAKE_FEATURE_CALLS.append(
            {
                "name": name,
                "map_scope_policy": policy,
            }
        )
        return _toy_feature_matrix(rows, season_policy, policy)

    return region_splits.ModelConfig(
        name=name,
        feature_fn=feature_fn,
        l2_lambda=1.0,
        meta={},
        half_life_days=half_life_days,
    )


def _install_toy(monkeypatch):
    """Monkeypatch both drivers' feature and config builders.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    _FAKE_FEATURE_CALLS.clear()
    _FAKE_CONFIG_CALLS.clear()
    for module in (driver, tune_driver):
        monkeypatch.setattr(
            module,
            "build_feature_rows",
            _fake_build_feature_rows,
        )
        monkeypatch.setattr(
            module,
            "make_model_form_config",
            _fake_make_model_form_config,
        )


def _toy_tail_start(tables) -> str:
    """Compute the toy tail start by the P3 rule.

    Args:
        tables: The toy five-table tuple.

    Returns:
        The computed ISO tail start date string.

    Raises:
        Nothing (errors propagate from compute_tail_start).
    """
    matches = tables[0]
    return driver.compute_tail_start(
        matches[["match_id", "date"]],
        driver.HOLDOUT_START,
        "2026-03-01",
        driver.TAIL_TEST_FRAC,
    )


def _run_kwargs(tmp_path, name="c", draws=200):
    """Return shared run_holdout kwargs for a toy run.

    Args:
        tmp_path: Pytest temporary directory.
        name: Checkpoint subdirectory name.
        draws: Bootstrap draw count.

    Returns:
        A dict of keyword arguments for ``driver.run_holdout``.

    Raises:
        Nothing.
    """
    tables = _toy_tables()
    return {
        "holdout_end": "2026-03-01",
        "tail_start": _toy_tail_start(tables),
        "bootstrap_draws": int(draws),
        "seed": 2026,
        "inputs_sha256": {"toy": "abc"},
        "checkpoint_dir": tmp_path / name,
        "git_head": "toy-head",
    }


def _checkpoint_keys(checkpoint_dir, name) -> list:
    """Load a checkpoint JSON and return its row keys.

    Args:
        checkpoint_dir: The checkpoint directory.
        name: The checkpoint file stem.

    Returns:
        A list of ``(match_id, map_index)`` tuples in row order.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
    """
    path = Path(checkpoint_dir) / f"{name}.json"
    payload = json.loads(path.read_text())
    return list(
        zip(
            payload["match_ids"],
            [int(value) for value in payload["map_indices"]],
        )
    )


def _mutate_outcomes(tables, match_ids):
    """Return a copy of the tables with flipped outcomes for ids.

    Args:
        tables: The toy five-table tuple.
        match_ids: Iterable of match ids whose label outcome flips.

    Returns:
        A new five-table tuple with the selected outcomes changed.

    Raises:
        Nothing.
    """
    matches, maps, labels, pms, veto = tables
    ids = set(match_ids)
    new_labels = labels.copy()
    flip = new_labels["match_id"].isin(ids)
    new_labels.loc[flip, "outcome_ordinal"] = (
        new_labels.loc[flip, "outcome_ordinal"] + 1
    ) % 4
    return matches, maps, new_labels, pms, veto


def test_constants_match_preregistration():
    # Every pre-registered constant matches the plan (P1-P6).
    assert driver.HOLDOUT_START == "2026-01-01"
    assert driver.HOLDOUT_END == "2027-01-01"
    assert driver.REFIT_DAYS == 7
    assert driver.TAIL_START == "2026-08-19"
    assert driver.EARLY_2026_CUTOFF == "2026-03-16"
    assert driver.BOOTSTRAP_DRAWS == 10000
    assert driver.SEED == 2026
    arm_names = [name for name, _params in driver.ARMS]
    assert arm_names == ["base", "era_d00", "hl730"]
    arm_params = dict(driver.ARMS)
    expected_policy = dict(tune_driver.MAP_SCOPE_GRID)[
        "era_d00"
    ]
    assert (
        arm_params["era_d00"]["map_scope_policy"] == expected_policy
    )
    assert isinstance(
        arm_params["era_d00"]["map_scope_policy"], MapScopePolicy
    )
    assert arm_params["hl730"]["half_life_days"] == 730.0
    assert 730.0 in tune_driver.HALF_LIFE_GRID
    assert driver.SUBSET_OFFSETS == {
        "all": 0,
        "early_2026": 1,
        "rest_2026": 2,
        "first_n": 3,
        "within_region": 4,
        "cross_region": 5,
        "international": 6,
        "tail": 7,
    }


def test_compute_tail_start_day_floor_and_same_day_ties():
    # The tail starts on the day of the earliest test match; same-day
    # matches all fall on the tail side of the calendar cutoff.
    dates = [
        (
            pd.Timestamp("2026-01-01")
            + pd.Timedelta(days=offset)
        ).strftime("%Y-%m-%d")
        for offset in range(19)
    ]
    dates += ["2026-02-01"] * 4
    frame = pd.DataFrame(
        {
            "match_id": [f"m{i:03d}" for i in range(len(dates))],
            "date": dates,
        }
    )
    tail = driver.compute_tail_start(
        frame, "2026-01-01", "2026-03-01", 0.15
    )
    assert tail == "2026-02-01"
    assert driver.compute_tail_start(
        frame,
        "2026-01-01",
        "2026-03-01",
        driver.TAIL_TEST_FRAC,
    ) == "2026-02-01"


def test_build_mode_windows_and_frozen_split_assertion():
    # WF is weekly from holdout_start; frozen and within_tail are one
    # window ending at holdout_end; the frozen split assertion checks
    # split_matches_before and rejects a tampered window.
    matches = _toy_tables()[0]
    parsed = asof.parse_date_column(matches["date"])
    keep = (
        parsed < asof.parse_query_date("2026-03-01")
    ).to_numpy(dtype=bool)
    match_dates = matches.loc[keep, ["match_id", "date"]]
    tail_start = _toy_tail_start((matches,))
    wf = driver.build_mode_windows(
        match_dates,
        "walk_forward",
        holdout_start="2026-01-01",
        holdout_end="2026-03-01",
        tail_start=tail_start,
        refit_days=7,
    )
    assert len(wf) == 6
    assert wf[0].start.strftime("%Y-%m-%d") == "2026-01-01"
    for first, second in itertools.pairwise(wf):
        assert (
            second.start - first.start
        ) == pd.Timedelta(days=7)
    frozen = driver.build_mode_windows(
        match_dates,
        "frozen",
        holdout_start="2026-01-01",
        holdout_end="2026-03-01",
        tail_start=tail_start,
        refit_days=7,
    )
    assert len(frozen) == 1
    assert frozen[0].start.strftime("%Y-%m-%d") == "2026-01-01"
    assert frozen[0].end.strftime("%Y-%m-%d") == "2026-03-01"
    tail = driver.build_mode_windows(
        match_dates,
        "within_tail",
        holdout_start="2026-01-01",
        holdout_end="2026-03-01",
        tail_start=tail_start,
        refit_days=7,
    )
    assert len(tail) == 1
    assert tail[0].start.strftime("%Y-%m-%d") == tail_start
    assert tail[0].end.strftime("%Y-%m-%d") == "2026-03-01"
    driver.assert_frozen_matches_season_split(
        match_dates, frozen, "2026-01-01"
    )
    tampered = [
        dataclasses.replace(
            frozen[0],
            start=frozen[0].start + pd.Timedelta(days=6),
        )
    ]
    with pytest.raises(ValueError):
        driver.assert_frozen_matches_season_split(
            match_dates, tampered, "2026-01-01"
        )


def test_end_to_end_toy_report_keys_rows_and_resume(
    tmp_path, monkeypatch
):
    # A full toy run writes 9 checkpoints with aligned V rows, the
    # documented D4 report keys, excludes rows >= holdout_end, and a
    # rerun skips all checkpoints until inputs_sha256 changes.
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
    kwargs = _run_kwargs(tmp_path, "first")
    report = driver.run_holdout(tables, **kwargs)
    checkpoint_dir = Path(kwargs["checkpoint_dir"])
    files = sorted(p.name for p in checkpoint_dir.glob("*.json"))
    assert len(files) == 9
    assert calls["count"] == 9
    expected_keys = {
        f"{mode}__{arm}"
        for mode in driver.MODES
        for arm, _params in driver.ARMS
    }
    assert {name[:-5] for name in files} == expected_keys
    wf_base = _checkpoint_keys(
        checkpoint_dir, "walk_forward__base"
    )
    for mode in ("walk_forward", "frozen"):
        for arm, _params in driver.ARMS:
            keys = _checkpoint_keys(
                checkpoint_dir, f"{mode}__{arm}"
            )
            assert keys == wf_base
    parsed_matches = asof.parse_date_column(tables[0]["date"])
    in_holdout = (
        parsed_matches
        < asof.parse_query_date("2026-03-01")
    ).to_numpy(dtype=bool)
    tail_mask = in_holdout & (
        parsed_matches
        >= asof.parse_query_date(kwargs["tail_start"])
    ).to_numpy(dtype=bool)
    expected_tail = list(
        zip(
            tables[0].loc[tail_mask, "match_id"].tolist(),
            [0] * int(tail_mask.sum()),
        )
    )
    wt_keys = _checkpoint_keys(
        checkpoint_dir, "within_tail__base"
    )
    assert wt_keys == expected_tail
    post_ids = set(
        tables[0].loc[
            tables[0]["date"] >= "2026-03-01", "match_id"
        ].tolist()
    )
    assert post_ids
    assert not (post_ids & {key[0] for key in wf_base})
    for key in (
        "schema_version",
        "git_head",
        "inputs",
        "form_name",
        "protocol",
        "truncation",
        "excluded_maps",
        "rows",
        "windows",
        "losses",
        "comparisons",
        "gaps",
        "decision",
        "window_curve",
        "per_era",
        "runtime",
        "caveats",
    ):
        assert key in report
    assert report["decision"] is not None
    assert report["decision"]["protocol_is_preregistered"] is False
    assert report["rows"]["h26"]["n_rows"] == 24
    assert report["rows"]["h26"]["n_matches"] == 24
    calls["count"] = 0
    driver.run_holdout(_toy_tables(), **kwargs)
    assert calls["count"] == 0
    changed = dict(kwargs)
    changed["inputs_sha256"] = {"toy": "changed"}
    driver.run_holdout(_toy_tables(), **changed)
    assert calls["count"] == 9


def test_leakage_mutations_do_not_touch_past_or_frozen_rows(
    tmp_path, monkeypatch
):
    # Outcome mutations in the last holdout week leave earlier WF
    # windows and non-mutated FZ rows bit-identical; mutating rows on
    # or after holdout_end changes nothing.
    _install_toy(monkeypatch)
    tables = _toy_tables()
    base_kwargs = _run_kwargs(tmp_path, "base", draws=100)
    driver.run_holdout(tables, **base_kwargs)
    base_dir = Path(base_kwargs["checkpoint_dir"])
    last_week_ids = tables[0].loc[
        tables[0]["date"] == "2026-02-09", "match_id"
    ].tolist()
    mutated = _mutate_outcomes(tables, last_week_ids)
    mut_kwargs = _run_kwargs(tmp_path, "mut", draws=100)
    driver.run_holdout(mutated, **mut_kwargs)
    mut_dir = Path(mut_kwargs["checkpoint_dir"])
    for arm, _params in driver.ARMS:
        name = f"walk_forward__{arm}"
        base_cp = json.loads(
            (base_dir / f"{name}.json").read_text()
        )
        mut_cp = json.loads(
            (mut_dir / f"{name}.json").read_text()
        )
        window_indices = np.asarray(
            base_cp["window_indices"], dtype=int
        )
        last_window = int(window_indices.max())
        earlier = window_indices != last_window
        for kind in tune_driver.KINDS:
            for metric in tune_driver.METRICS:
                base_arr = np.asarray(
                    base_cp["losses"][kind][metric], dtype=float
                )
                mut_arr = np.asarray(
                    mut_cp["losses"][kind][metric], dtype=float
                )
                assert np.array_equal(
                    base_arr[earlier], mut_arr[earlier]
                )
        fz_name = f"frozen__{arm}"
        base_fz = json.loads(
            (base_dir / f"{fz_name}.json").read_text()
        )
        mut_fz = json.loads(
            (mut_dir / f"{fz_name}.json").read_text()
        )
        non_mutated = np.asarray(
            [
                mid not in set(last_week_ids)
                for mid in base_fz["match_ids"]
            ],
            dtype=bool,
        )
        for kind in tune_driver.KINDS:
            for metric in tune_driver.METRICS:
                base_arr = np.asarray(
                    base_fz["losses"][kind][metric], dtype=float
                )
                mut_arr = np.asarray(
                    mut_fz["losses"][kind][metric], dtype=float
                )
                assert np.array_equal(
                    base_arr[non_mutated], mut_arr[non_mutated]
                )
    post_ids = tables[0].loc[
        tables[0]["date"] >= "2026-03-01", "match_id"
    ].tolist()
    post_mutated = _mutate_outcomes(tables, post_ids)
    post_kwargs = _run_kwargs(tmp_path, "post", draws=100)
    post_report = driver.run_holdout(post_mutated, **post_kwargs)
    base_report = driver.run_holdout(
        tables, **_run_kwargs(tmp_path, "base2", draws=100)
    )
    assert post_report["losses"] == base_report["losses"]


def test_no_x_reuse_and_arm_parameters(tmp_path, monkeypatch):
    # era_d00 builds its own X once, hl730 shares BASE's X with
    # half_life_days=730, and BASE never receives map_scope_policy.
    _install_toy(monkeypatch)
    original = driver._ensure_checkpoint
    seen: dict = {}

    def spy_ensure(spec, **kwargs):
        """Record each spec's X and params then delegate.

        Args:
            spec: The config spec.
            **kwargs: Forwarded to _ensure_checkpoint.

        Returns:
            The delegated ``(checkpoint, X_used)`` tuple.

        Raises:
            Nothing (errors propagate).
        """
        seen[spec.name] = {
            "X": kwargs.get("X"),
            "half_life_days": spec.half_life_days,
            "map_scope_policy": spec.map_scope_policy,
        }
        return original(spec, **kwargs)

    monkeypatch.setattr(driver, "_ensure_checkpoint", spy_ensure)
    driver.run_holdout(
        _toy_tables(), **_run_kwargs(tmp_path, "x", draws=50)
    )
    base_x = seen["walk_forward__base"]["X"]
    assert seen["walk_forward__hl730"]["X"] is base_x
    assert seen["walk_forward__hl730"]["half_life_days"] == 730.0
    era_x = seen["walk_forward__era_d00"]["X"]
    assert era_x is not base_x
    assert not np.array_equal(era_x, base_x)
    assert seen["frozen__era_d00"]["X"] is era_x
    assert seen["within_tail__era_d00"]["X"] is era_x
    expected_policy = dict(tune_driver.MAP_SCOPE_GRID)[
        "era_d00"
    ]
    era_calls = [
        call
        for call in _FAKE_FEATURE_CALLS
        if call["map_scope_policy"] is not None
    ]
    assert len(era_calls) == 1
    assert era_calls[0]["map_scope_policy"] == expected_policy
    policy_kwarg_calls = [
        call
        for call in _FAKE_CONFIG_CALLS
        if call["map_scope_policy_present"]
    ]
    assert policy_kwarg_calls
    assert all(
        call["map_scope_policy"] == expected_policy
        for call in policy_kwarg_calls
    )
    base_calls = [
        call
        for call in _FAKE_CONFIG_CALLS
        if call["half_life_days"] is None
        and not call["map_scope_policy_present"]
    ]
    assert base_calls
    for call in _FAKE_CONFIG_CALLS:
        if call["half_life_days"] == 730.0:
            assert call["map_scope_policy_present"] is False


def test_decide_holdout_rule_grades_and_protocol_flag():
    # PASS requires all three hypotheses with strict H1 bounds; fail
    # grades follow the pre-registered precedence.
    good = {
        "point": -0.01,
        "ci95_low": -0.02,
        "ci95_high": -0.001,
    }
    good_rps = {"point": 0.0}
    good_fz = {"point": 0.0}
    passed = driver.decide_holdout(good, good_rps, good_fz)
    assert passed["verdict"] == "pass"
    assert passed["grade"] == "pass"
    assert passed["H1"]["pass"] is True
    assert passed["H2"]["pass"] is True
    assert passed["H3"]["pass"] is True
    assert passed["protocol_is_preregistered"] is True
    zero_point = {"point": 0.0, "ci95_high": 0.5}
    contradicted = driver.decide_holdout(
        zero_point, good_rps, good_fz
    )
    assert contradicted["verdict"] == "fail"
    assert contradicted["grade"] == "fail_contradicted"
    positive = {"point": 0.01, "ci95_high": 0.5}
    assert (
        driver.decide_holdout(positive, good_rps, good_fz)[
            "grade"
        ]
        == "fail_contradicted"
    )
    touching = {
        "point": -0.01,
        "ci95_low": -0.02,
        "ci95_high": 0.0,
    }
    inconclusive = driver.decide_holdout(
        touching, good_rps, good_fz
    )
    assert inconclusive["verdict"] == "fail"
    assert inconclusive["grade"] == "fail_inconclusive"
    assert inconclusive["H1"]["pass"] is False
    rps_guard = driver.decide_holdout(
        good, {"point": 0.001}, good_fz
    )
    assert rps_guard["grade"] == "fail_guard"
    assert rps_guard["H2"]["pass"] is False
    fz_guard = driver.decide_holdout(
        good, good_rps, {"point": 0.001}
    )
    assert fz_guard["grade"] == "fail_guard"
    assert fz_guard["H3"]["pass"] is False
    protocol = driver._preregistered_protocol()
    protocol["bootstrap"] = {
        **protocol["bootstrap"],
        "draws": 500,
    }
    not_prereg = driver.decide_holdout(
        good, good_rps, good_fz, protocol=protocol
    )
    assert not_prereg["protocol_is_preregistered"] is False
    bad_seed = driver._preregistered_protocol()
    bad_seed["bootstrap"] = {
        **bad_seed["bootstrap"],
        "seed": 1,
    }
    assert (
        driver.decide_holdout(
            good, good_rps, good_fz, protocol=bad_seed
        )["protocol_is_preregistered"]
        is False
    )


def test_gaps_comparisons_shared_draws_and_empty_subsets(
    tmp_path, monkeypatch
):
    # gap_tail has the FZ-WT sign convention; one draw matrix per
    # non-empty subset is reused across comparisons; an empty subset
    # yields None.
    _install_toy(monkeypatch)
    original_make = region_splits.make_cluster_draws
    seeds: list[int] = []

    def spy_make(match_ids, draws, seed):
        """Record each draw-matrix seed then delegate.

        Args:
            match_ids: Subset match ids.
            draws: Draw count.
            seed: RNG seed.

        Returns:
            The delegated ``(inverse, counts, idx)`` tuple.

        Raises:
            Nothing (errors propagate).
        """
        seeds.append(int(seed))
        return original_make(match_ids, draws, seed)

    monkeypatch.setattr(
        region_splits, "make_cluster_draws", spy_make
    )
    original_boot = region_splits.paired_bootstrap_delta
    idx_ids: set = set()

    def spy_boot(loss_a, loss_b, inverse, counts, idx):
        """Record the draw-matrix identity then delegate.

        Args:
            loss_a: Candidate losses.
            loss_b: Base losses.
            inverse: Cluster inverse indices.
            counts: Cluster row counts.
            idx: Draw index matrix.

        Returns:
            The delegated bootstrap result dict.

        Raises:
            Nothing (errors propagate).
        """
        idx_ids.add(id(idx))
        return original_boot(loss_a, loss_b, inverse, counts, idx)

    monkeypatch.setattr(
        region_splits, "paired_bootstrap_delta", spy_boot
    )
    report = driver.run_holdout(
        _toy_tables(), **_run_kwargs(tmp_path, "g", draws=100)
    )
    nonempty_offsets = [0, 1, 3, 4, 7]
    assert sorted(seeds) == sorted(
        2026 + offset for offset in nonempty_offsets
    )
    assert len(idx_ids) == len(nonempty_offsets)
    losses = report["losses"]
    gap = report["gaps"]["gap_tail"]["base"]["temperature"][
        "map_log_loss"
    ]
    expected_gap = (
        losses["frozen"]["base"]["tail"]["temperature"][
            "map_log_loss"
        ]
        - losses["within_tail"]["base"]["all"]["temperature"][
            "map_log_loss"
        ]
    )
    assert gap["point"] == pytest.approx(expected_gap, abs=1e-12)
    wt_comp = report["comparisons"]["within_tail"][
        "era_d00_vs_base"
    ]
    assert wt_comp["all"] == wt_comp["tail"]
    assert (
        losses["frozen"]["base"]["international"]["temperature"][
            "map_log_loss"
        ]
        is None
    )
    assert (
        report["comparisons"]["frozen"]["era_d00_vs_base"][
            "international"
        ]["temperature"]["map_log_loss"]
        is None
    )
    assert driver.compare(
        [0.1, 0.2], [0.2, 0.3], np.zeros(2, dtype=bool), None
    ) is None
    draws = driver.draw_matrices(
        _toy_tables()[0].head(0).assign(map_index=0),
        {"all": np.zeros(0, dtype=bool)},
        10,
        2026,
    )
    assert draws["all"] is None


def test_main_safety_checks_before_data_read(
    tmp_path, monkeypatch
):
    # Missing report path, existing path, _model.json, protected
    # world/v1 paths and protected checkpoint dirs all raise before
    # hashing inputs or loading tables.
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
    out_dir = tmp_path / "data"
    version_dir = out_dir / "world_multi"
    version_dir.mkdir(parents=True)
    with pytest.raises(SystemExit):
        driver.main([])
    existing = tmp_path / "existing.json"
    existing.write_text("{}\n")
    with pytest.raises(ValueError):
        driver.main(["--report-path", str(existing)])
    with pytest.raises(ValueError):
        driver.main(
            ["--report-path", str(tmp_path / "x_model.json")]
        )
    world_dir = out_dir / "world"
    world_dir.mkdir(parents=True)
    with pytest.raises(ValueError):
        driver.main(
            [
                "--output-dir",
                str(out_dir),
                "--report-path",
                str(world_dir / "r.json"),
            ]
        )
    v1_dir = out_dir / "v1"
    v1_dir.mkdir(parents=True)
    with pytest.raises(ValueError):
        driver.main(
            [
                "--output-dir",
                str(out_dir),
                "--report-path",
                str(v1_dir / "r.json"),
            ]
        )
    protected_ckpt = (
        version_dir
        / "temporal_policy_selection_m43_5b_2023_2025.json.d"
    )
    protected_ckpt.mkdir()
    report_path = tmp_path / "fresh.json"
    with pytest.raises(ValueError):
        driver.main(
            [
                "--output-dir",
                str(out_dir),
                "--version",
                "world_multi",
                "--report-path",
                str(report_path),
                "--checkpoint-dir",
                str(protected_ckpt),
            ]
        )


def test_tail_start_mismatch_raises(tmp_path, monkeypatch):
    # A tail_start differing from the computed rule raises when
    # within_tail runs; a mismatch is ignored when it is not requested.
    _install_toy(monkeypatch)
    kwargs = _run_kwargs(tmp_path, "bad")
    kwargs["tail_start"] = "2026-02-10"
    with pytest.raises(ValueError):
        driver.run_holdout(_toy_tables(), **kwargs)
    no_tail = dict(kwargs)
    no_tail["checkpoint_dir"] = tmp_path / "no_tail"
    no_tail["modes"] = ("walk_forward", "frozen")
    report = driver.run_holdout(_toy_tables(), **no_tail)
    assert report["gaps"] is None
    assert report["decision"] is not None
    assert "within_tail" not in report["windows"]


def test_frozen_split_assertion_runs_before_any_fit(
    tmp_path, monkeypatch
):
    # A frozen split mismatch raises before any run_mode fit call.
    _install_toy(monkeypatch)
    calls = []

    def forced_assert(*args, **kwargs):
        """Raise a forced frozen mismatch.

        Args:
            *args: Positional args (unused).
            **kwargs: Keyword args (unused).

        Returns:
            Never returns.

        Raises:
            ValueError: Always, with the forced message.
        """
        raise ValueError("forced frozen mismatch")

    def record_run_mode(*args, **kwargs):
        """Record a fit call that must not happen.

        Args:
            *args: Positional args (unused).
            **kwargs: Keyword args (unused).

        Returns:
            An empty checkpoint mapping.

        Raises:
            Nothing.
        """
        calls.append((args, kwargs))
        return {}

    monkeypatch.setattr(
        driver,
        "assert_frozen_matches_season_split",
        forced_assert,
    )
    monkeypatch.setattr(driver, "run_mode", record_run_mode)
    kwargs = _run_kwargs(tmp_path, "preassert")
    kwargs["modes"] = ("walk_forward", "frozen")
    with pytest.raises(
        ValueError, match="forced frozen mismatch"
    ):
        driver.run_holdout(_toy_tables(), **kwargs)
    assert calls == []
