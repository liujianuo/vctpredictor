"""Tests for the model-form-aware evaluation harness resolver.

Covers :func:`drivers.evaluate.harness_map_model_fn` (the historical
no-sidecar path and the ``model_form.json`` serving path), the
bootstrap driver's clean skip on a model-form version, a static guard
that the five scoring drivers route their map model through the
resolver, and read-only real-data parity checks for v1 and world.
"""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from drivers import evaluate
from drivers import evaluate_bootstrap_intervals as ebi
from evaluation import series_evaluation
from models import ordinal_logit

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_DATA = REPO_ROOT / "data"


def _write_model_form(version_dir: Path, name: str = "stub_wide") -> Path:
    """Write a minimal valid schema-1 ``model_form.json`` sidecar.

    Args:
        version_dir: The version directory to create the sidecar in.
        name: The ``model_form.name`` string to store.

    Returns:
        The path of the written ``model_form.json`` file.

    Raises:
        OSError: If the directory or file cannot be created.
    """
    version_dir.mkdir(parents=True, exist_ok=True)
    path = version_dir / "model_form.json"
    artifact = {
        "artifact": "model_form",
        "schema": 1,
        "feature_names": ["map_win_rate_diff", "region_strength_diff"],
        "region_spec": {"tau_all": 160.0},
        "model_form": {"name": name},
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def _world_available() -> bool:
    """Report whether the real world tables and model files exist.

    Uses absolute paths under the repository root so the guard is
    independent of the current working directory.

    Returns:
        ``True`` iff every required world table and model file exists.

    Raises:
        Nothing.
    """
    world = REPO_DATA / "world"
    names = (
        "matches.parquet",
        "maps.parquet",
        "labels.parquet",
        "splits.parquet",
        "player_map_stats.parquet",
        "team_identities.parquet",
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        "model_form.json",
    )
    return all((world / name).exists() for name in names)


def _v1_available() -> bool:
    """Report whether the real v1 tables and ordinal model exist.

    Uses absolute paths under the repository root so the guard is
    independent of the current working directory.

    Returns:
        ``True`` iff every required v1 table and ordinal model exists.

    Raises:
        Nothing.
    """
    v1 = REPO_DATA / "v1"
    names = (
        "matches.parquet",
        "maps.parquet",
        "labels.parquet",
        "splits.parquet",
        "player_map_stats.parquet",
        "team_identities.parquet",
        "ordinal_logit_model.json",
    )
    return all((v1 / name).exists() for name in names)


def test_harness_map_model_fn_without_sidecar_uses_raw_factory(
    tmp_path, monkeypatch
):
    # No model_form.json sidecar: the resolver returns the raw ordinal
    # make_model_fn closure and None, passing through the ordinal model
    # and player_map_stats table unchanged.
    (tmp_path / "v1").mkdir()
    ordinal_model = object()
    pms = object()
    sentinel_fn = object()
    recorded = []

    def fake_factory(model, player_map_stats_df):
        """Record the raw factory arguments and return a sentinel fn.

        Args:
            model: The ordinal model passed by the resolver.
            player_map_stats_df: The player-map-stats table passed.

        Returns:
            The sentinel function object.
        """
        recorded.append((model, player_map_stats_df))
        return sentinel_fn

    monkeypatch.setattr(
        evaluate.ordinal_logit, "make_model_fn", fake_factory
    )
    model_fn, form_name = evaluate.harness_map_model_fn(
        tmp_path, "v1", ordinal_model, pms
    )
    assert model_fn is sentinel_fn
    assert form_name is None
    assert recorded == [(ordinal_model, pms)]


def test_harness_map_model_fn_with_sidecar_uses_form_loader(
    tmp_path, monkeypatch
):
    # With a valid sidecar: the resolver delegates to
    # model_form_model_fn_from_dir for <output_dir>/<version>, returns
    # its closure plus the sidecar form name, and never calls the raw
    # ordinal factory.
    world_dir = tmp_path / "world"
    _write_model_form(world_dir, name="m48_sep_wide")
    pms = object()
    sentinel_fn = object()
    recorded = []

    def fake_form_loader(model_dir, player_map_stats_df):
        """Record the form-loader arguments and return a sentinel fn.

        Args:
            model_dir: The version model directory passed to the loader.
            player_map_stats_df: The player-map-stats table passed.

        Returns:
            The sentinel function object.
        """
        recorded.append((model_dir, player_map_stats_df))
        return sentinel_fn

    def fail_raw_factory(model, player_map_stats_df):
        """Fail if the raw ordinal factory is reached on the form path.

        Args:
            model: The ordinal model (unused).
            player_map_stats_df: The player-map-stats table (unused).

        Raises:
            AssertionError: Always, because the form path must not use
                the raw ordinal factory.
        """
        raise AssertionError("raw ordinal factory must not be called")

    monkeypatch.setattr(
        evaluate, "model_form_model_fn_from_dir", fake_form_loader
    )
    monkeypatch.setattr(
        evaluate.ordinal_logit, "make_model_fn", fail_raw_factory
    )
    model_fn, form_name = evaluate.harness_map_model_fn(
        tmp_path, "world", object(), pms
    )
    assert model_fn is sentinel_fn
    assert form_name == "m48_sep_wide"
    assert recorded == [(world_dir, pms)]


def test_bootstrap_main_delegates_model_form_to_coverage(
    tmp_path, monkeypatch
):
    # M52: a valid sidecar makes the bootstrap driver delegate to the
    # model-form coverage path instead of skipping (the tiny synthetic
    # coverage run lives in tests/test_evaluate_bootstrap_intervals.py).
    world_dir = tmp_path / "world"
    _write_model_form(world_dir, name="m48_sep_wide")
    recorded = {}

    def fake_coverage(args, output_dir, form_artifact):
        """Record the delegation call and return 0.

        Args:
            args: The parsed CLI namespace.
            output_dir: The resolved output directory path.
            form_artifact: The validated sidecar dict.

        Returns:
            ``0``.

        Raises:
            Nothing.
        """
        recorded["args"] = args
        recorded["output_dir"] = output_dir
        recorded["form"] = form_artifact["model_form"]["name"]
        return 0

    monkeypatch.setattr(ebi, "_run_model_form_coverage", fake_coverage)
    rc = ebi.main(
        ["--output-dir", str(tmp_path), "--version", "world"]
    )
    assert rc == 0
    assert recorded["output_dir"] == tmp_path
    assert recorded["form"] == "m48_sep_wide"


def test_scoring_drivers_use_harness_resolver_statically():
    # Static guard: in each of the five scoring drivers, main() contains
    # no direct ordinal_logit.make_model_fn call and does call
    # evaluate.harness_map_model_fn.
    drivers = (
        "evaluate_series.py",
        "evaluate_reliability_diagrams.py",
        "evaluate_compounding_diagnostics.py",
        "evaluate_veto_conditional_variance.py",
        "evaluate_stage_isolation.py",
    )
    for driver in drivers:
        path = REPO_ROOT / "drivers" / driver
        tree = ast.parse(path.read_text(encoding="utf-8"))
        main_def = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        raw_calls = []
        resolver_calls = []
        for node in ast.walk(main_def):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute):
                continue
            owner = func.value
            if not isinstance(owner, ast.Name):
                continue
            if (
                owner.id == "ordinal_logit"
                and func.attr == "make_model_fn"
            ):
                raw_calls.append(node)
            if (
                owner.id == "evaluate"
                and func.attr == "harness_map_model_fn"
            ):
                resolver_calls.append(node)
        assert raw_calls == [], driver
        assert len(resolver_calls) == 1, driver


@pytest.mark.skipif(
    not _world_available(),
    reason="real world tables/models not present",
)
def test_real_world_harness_resolver_matches_serving_closure():
    # Real world read-only regression (task 122 review N1): the resolver
    # returns the m48_sep_wide form name, and its closure matches
    # model_form_model_fn_from_dir on a real held-out map without raising
    # the 13-vs-14 feature mismatch.
    matches_df = evaluate.load_feature_matches_table(REPO_DATA, "world")
    maps_df = evaluate.load_maps_table(REPO_DATA, "world")
    splits_df = evaluate.load_splits_table(REPO_DATA, "world")
    pms = evaluate.load_player_map_stats_table(REPO_DATA, "world")
    held_out = series_evaluation.build_held_out_series(
        matches_df, maps_df, splits_df, split="test"
    )
    row = held_out.iloc[0]
    match_maps = maps_df[maps_df["match_id"] == row["match_id"]]
    map_row = match_maps.sort_values("map_index").iloc[0]
    ordinal_path = REPO_DATA / "world" / "ordinal_logit_model.json"
    ordinal_model = ordinal_logit.from_dict(
        json.loads(ordinal_path.read_text(encoding="utf-8"))
    )

    model_fn, form_name = evaluate.harness_map_model_fn(
        REPO_DATA, "world", ordinal_model, pms
    )
    assert form_name == "m48_sep_wide"
    inputs = (
        row["team1_id"],
        row["team2_id"],
        map_row["map_name"],
        row["date"],
        matches_df,
        maps_df,
    )
    got = model_fn(*inputs)
    expected_fn = evaluate.model_form_model_fn_from_dir(
        REPO_DATA / "world", pms
    )
    expected = expected_fn(*inputs)
    assert tuple(got) == pytest.approx(tuple(expected))
    assert float(np.sum(got)) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.skipif(
    not _v1_available(),
    reason="real v1 tables/model not present",
)
def test_real_v1_harness_resolver_matches_raw_closure():
    # Real v1 read-only parity: no sidecar means form_name is None and
    # the resolver's closure matches ordinal_logit.make_model_fn on a
    # held-out map.
    matches_df = evaluate.load_feature_matches_table(REPO_DATA, "v1")
    maps_df = evaluate.load_maps_table(REPO_DATA, "v1")
    splits_df = evaluate.load_splits_table(REPO_DATA, "v1")
    pms = evaluate.load_player_map_stats_table(REPO_DATA, "v1")
    held_out = series_evaluation.build_held_out_series(
        matches_df, maps_df, splits_df, split="test"
    )
    row = held_out.iloc[0]
    match_maps = maps_df[maps_df["match_id"] == row["match_id"]]
    map_row = match_maps.sort_values("map_index").iloc[0]
    ordinal_path = REPO_DATA / "v1" / "ordinal_logit_model.json"
    ordinal_model = ordinal_logit.from_dict(
        json.loads(ordinal_path.read_text(encoding="utf-8"))
    )

    model_fn, form_name = evaluate.harness_map_model_fn(
        REPO_DATA, "v1", ordinal_model, pms
    )
    assert form_name is None
    inputs = (
        row["team1_id"],
        row["team2_id"],
        map_row["map_name"],
        row["date"],
        matches_df,
        maps_df,
    )
    got = model_fn(*inputs)
    raw_fn = ordinal_logit.make_model_fn(ordinal_model, pms)
    expected = raw_fn(*inputs)
    assert tuple(got) == pytest.approx(tuple(expected))
