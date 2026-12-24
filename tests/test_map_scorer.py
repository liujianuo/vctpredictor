"""Synthetic tests for drivers.predict.make_map_scorer (M45, task 153).

Covers live-arm parity with :class:`drivers.predict.Predictor`, the
scoped arm's equality with the batched scoped matrix for the same row,
the missing-``model_form.json`` guard, and arm/map ordering. Uses the
in-memory six-team league from ``tests.test_map_scope_serving`` and
synthetic model directories under ``tmp_path``; no ``data/`` reads and
no network.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from drivers import predict as pred
from drivers import train_model_form
from features import map_win_rate
from models import _shared, ordinal_logit, temperature_scaling
from tests.test_map_scope_serving import _SPEC, _league

_TEMPERATURE = 0.5
_THRESHOLDS = np.asarray([-0.5, 0.0, 0.6])
_MEANS = np.linspace(-1.0, 1.0, 14)
_STDS = np.linspace(1.0, 2.0, 14)
_COEFS = np.linspace(-0.3, 0.4, 14)
_POOL = (
    "Abyss",
    "Ascent",
    "Bind",
    "Breeze",
    "Corrode",
    "Haven",
    "Pearl",
)


def _write_arm_dir(version_dir, policy=None):
    """Write a flat 14-feature model directory for one arm.

    Args:
        version_dir: The flat directory to create/write into.
        policy: Optional :class:`features.map_win_rate.MapScopePolicy`
            recorded in ``model_form.json``.

    Returns:
        The version directory path.

    Raises:
        Nothing.
    """
    version_dir.mkdir(parents=True, exist_ok=True)
    names = _shared.region_feature_names(_SPEC)
    model = ordinal_logit.OrdinalLogitModel(
        coefficients=_COEFS,
        thresholds=_THRESHOLDS,
        standardizer_means=_MEANS,
        standardizer_stds=_STDS,
        feature_names=names,
        converged=True,
        n_iter=1,
        final_loss=1.0,
        n_train=10,
        l2_lambda=1.0,
    )
    (version_dir / "ordinal_logit_model.json").write_text(
        json.dumps(ordinal_logit.to_dict(model), indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    temp_model = temperature_scaling.TemperatureScaledModel(
        temperature=_TEMPERATURE,
        thresholds=_THRESHOLDS,
        n_calibration=2,
        oof_coverage={},
        t_grid_min=0.05,
        t_grid_max=20.0,
        calibration_nll_at_t1=1.0,
        calibration_nll_at_t_star=0.9,
    )
    (version_dir / "temperature_scaling_model.json").write_text(
        json.dumps(
            temperature_scaling.to_dict(temp_model),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (version_dir / "model_form.json").write_text(
        json.dumps(
            train_model_form.model_form_artifact(
                "m48_sep_wide", map_scope_policy=policy
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return version_dir


def _install_league(monkeypatch, tables):
    """Stub the table loaders and identity lookup for one league.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        tables: The ``(rows_df, matches_df, maps_df, pms_df)`` tuple
            from :func:`tests.test_map_scope_serving._league`.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    _rows, matches_df, maps_df, pms_df = tables
    identities = pd.DataFrame(
        columns=[
            "match_id", "side", "team_id", "team_name",
            "team_identity_id", "decision", "retained",
        ]
    )
    monkeypatch.setattr(
        pred.evaluate,
        "load_feature_matches_table",
        lambda output_dir, version: matches_df,
    )
    monkeypatch.setattr(
        pred.evaluate,
        "load_matches_table",
        lambda output_dir, version: matches_df,
    )
    monkeypatch.setattr(
        pred.evaluate,
        "load_maps_table",
        lambda output_dir, version: maps_df,
    )
    monkeypatch.setattr(
        pred.evaluate,
        "load_player_map_stats_table",
        lambda output_dir, version: pms_df,
    )
    monkeypatch.setattr(
        pred.evaluate,
        "load_identities_table",
        lambda output_dir, version: identities,
    )
    monkeypatch.setattr(
        pred.identity_keys,
        "build_page_key_lookup",
        lambda raw_matches_df, identities_df: {},
    )


def _uniform_veto_predictor(model):
    """Build a deterministic uniform veto-step predictor closure.

    Args:
        model: The ignored loaded veto model.

    Returns:
        A closure returning a uniform probability list over the
        remaining maps.

    Raises:
        Nothing.
    """

    def step_fn(
        acting_team, action, remaining_maps, date, matches_df, maps_df
    ):
        """Return a uniform distribution over the remaining maps.

        Args:
            acting_team: Unused acting team id.
            action: Unused veto action.
            remaining_maps: The remaining map names.
            date: Unused as-of date.
            matches_df: Unused matches table.
            maps_df: Unused maps table.

        Returns:
            A list of ``len(remaining_maps)`` equal probabilities.

        Raises:
            Nothing.
        """
        count = len(remaining_maps)
        return [1.0 / count] * count

    return step_fn


def _install_veto_stubs(monkeypatch):
    """Stub the veto-model loader and both veto-step factories.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    monkeypatch.setattr(
        pred, "_load_veto_models", lambda output_dir, version: (None, None)
    )
    monkeypatch.setattr(
        pred.conditional_logit_ban,
        "make_veto_step_predictor_fn",
        _uniform_veto_predictor,
    )
    monkeypatch.setattr(
        pred.conditional_logit_pick,
        "make_veto_step_predictor_fn",
        _uniform_veto_predictor,
    )


def _expected_probs(x):
    """Compute temperature-scaled probabilities from a feature vector.

    Args:
        x: The 14-feature raw vector.

    Returns:
        The 4-tuple of probabilities.

    Raises:
        Nothing.
    """
    xs = (x - _MEANS) / _STDS
    eta = float(np.dot(xs, _COEFS))
    return temperature_scaling.predict_proba_with_temperature(
        eta, _THRESHOLDS, _TEMPERATURE
    )


# Live arm equals Predictor.predict(...).per_map probabilities on every
# greedy map, for a future fixture and a historical anchor, with and
# without cold-start priors.
@pytest.mark.parametrize(
    "priors",
    [None, {"A": 1650.0, "D": 1450.0, "F": 1550.0}],
)
def test_live_arm_matches_predictor_predict(
    tmp_path, monkeypatch, priors
):
    tables = _league()
    _install_league(monkeypatch, tables)
    _install_veto_stubs(monkeypatch)
    live_dir = _write_arm_dir(tmp_path / "live")
    shadow_dir = _write_arm_dir(
        tmp_path / "shadow",
        map_win_rate.MapScopePolicy("era", 0.0),
    )
    kwargs = {}
    if priors is not None:
        kwargs["cold_start_priors"] = priors
    predictor = pred.Predictor(
        tmp_path,
        "live",
        n_samples=1,
        bootstrap_models=(),
        **kwargs,
    )
    scorer = pred.make_map_scorer(
        tmp_path,
        "live",
        {"live": live_dir, "era_d00": shadow_dir},
        **kwargs,
    )
    cases = [
        (
            "A",
            "B",
            "2027-01-10T12:00:00",
            "VCT 2027: Pacific Stage 1",
        ),
        ("B", "C", "2026-08-25T10:00:00", None),
    ]
    for team_a, team_b, as_of, event_name in cases:
        result = predictor.predict(
            team_a,
            team_b,
            "Bo3",
            _POOL,
            as_of,
            top_n=1,
            event_name=event_name,
        )
        scored = scorer(
            team_a,
            team_b,
            "Bo3",
            _POOL,
            as_of,
            event_name=event_name,
        )
        live_by_map = dict(scored["live"])
        for per_map in result.per_map:
            assert (
                live_by_map[per_map.map_name]
                == per_map.probabilities
            )


# The era arm equals the batched scoped-matrix computation for the same
# rows, using the pending placeholder table.
def test_era_arm_equals_batched_scoped_matrix(tmp_path, monkeypatch):
    tables = _league()
    _rows, matches_df, maps_df, pms_df = tables
    _install_league(monkeypatch, tables)
    _install_veto_stubs(monkeypatch)
    live_dir = _write_arm_dir(tmp_path / "live")
    policy = map_win_rate.MapScopePolicy("era", 0.0)
    shadow_dir = _write_arm_dir(tmp_path / "shadow", policy)
    priors = {"A": 1650.0, "D": 1450.0}
    scorer = pred.make_map_scorer(
        tmp_path,
        "live",
        {"live": live_dir, "era_d00": shadow_dir},
        cold_start_priors=priors,
    )
    as_of = "2027-01-10T12:00:00"
    event_name = "VCT 2027: Pacific Stage 1"
    scored = scorer(
        "A", "B", "Bo3", _POOL, as_of, event_name=event_name
    )
    call_matches = pred._matches_with_pending_fixture(
        matches_df, "A", "B", "Bo3", as_of, event_name
    )
    rows_df = pd.DataFrame(
        [
            {
                "team1_id": "A",
                "team2_id": "B",
                "map_name": map_name,
                "date": as_of,
                "match_id": f"pending:A:B:{as_of}",
            }
            for map_name in _POOL
        ]
    )
    batched = _shared.build_region_feature_matrix(
        rows_df,
        call_matches,
        maps_df,
        pms_df,
        _SPEC,
        initial_ratings=priors,
        map_scope_policy=policy,
    )
    era_by_map = dict(scored["era_d00"])
    for idx, map_name in enumerate(_POOL):
        assert era_by_map[map_name] == _expected_probs(batched[idx])


# An arm directory without model_form.json raises ValueError.
def test_missing_model_form_raises_value_error(tmp_path, monkeypatch):
    tables = _league()
    _install_league(monkeypatch, tables)
    live_dir = _write_arm_dir(tmp_path / "live")
    no_form = tmp_path / "noform"
    no_form.mkdir()
    (no_form / "ordinal_logit_model.json").write_text(
        "{}", encoding="utf-8"
    )
    (no_form / "temperature_scaling_model.json").write_text(
        "{}", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="lacks model_form.json"):
        pred.make_map_scorer(
            tmp_path, "live", {"live": live_dir, "era_d00": no_form}
        )


# Arm order and map order are preserved in the returned mapping.
def test_arm_and_map_order_preserved(tmp_path, monkeypatch):
    tables = _league()
    _install_league(monkeypatch, tables)
    _install_veto_stubs(monkeypatch)
    live_dir = _write_arm_dir(tmp_path / "live")
    shadow_dir = _write_arm_dir(
        tmp_path / "shadow",
        map_win_rate.MapScopePolicy("era", 0.0),
    )
    scorer = pred.make_map_scorer(
        tmp_path,
        "live",
        {"era_d00": shadow_dir, "live": live_dir},
    )
    maps = ["Split", "Abyss", "Haven"]
    scored = scorer(
        "B",
        "C",
        "Bo3",
        maps,
        "2026-08-25T10:00:00",
    )
    assert list(scored.keys()) == ["era_d00", "live"]
    for arm in scored:
        assert [name for name, _ in scored[arm]] == maps
