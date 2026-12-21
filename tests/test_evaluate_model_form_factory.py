"""Tests for the P35b model-form serving path (task 117).

Builds tiny hand-made version directories (ordinal + temperature +
optional ``model_form.json``) and checks that
:func:`drivers.evaluate._ordinal_logit_temperature_factory` keeps the
13-feature path when the sidecar is absent, serves the extended region
feature vector when it is present, routes the optional cross
temperature, and rejects mismatched feature names.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from drivers import evaluate, train_model_form
from models import _shared, ordinal_logit, temperature_scaling

_REPO_ROOT = Path(__file__).resolve().parents[1]

_MEANS_14 = np.linspace(-1.0, 1.0, 14)
_STDS_14 = np.linspace(1.0, 2.0, 14)
_COEFS_14 = np.linspace(-0.3, 0.4, 14)
_THRESHOLDS = np.asarray([-0.5, 0.0, 0.6])
_X14 = np.linspace(-2.0, 3.0, 14)
_X13 = np.linspace(-1.5, 2.5, 13)


def _write_model(
    version_dir: Path,
    n_features: int,
    cross_temperature: float | None = None,
    write_model_form: bool = True,
) -> None:
    """Write a tiny ordinal/temperature (and optional form) artifact set.

    Args:
        version_dir: The version directory to create/write into.
        n_features: ``13`` for the historical path or ``14`` for the
            model-form path.
        cross_temperature: Optional cross temperature to write into the
            temperature artifact.
        write_model_form: Whether to write ``model_form.json``.

    Returns:
        Nothing.

    Raises:
        Nothing (the known inputs are well-formed).
    """
    version_dir.mkdir(parents=True, exist_ok=True)
    if n_features == 14:
        names = _shared.region_feature_names(
            _shared.M48_FEATURE_SPECS["m48_sep_wide"]
        )
        means = _MEANS_14
        stds = _STDS_14
        coefs = _COEFS_14
    else:
        names = _shared.FEATURE_NAMES
        means = np.linspace(-1.0, 1.0, 13)
        stds = np.linspace(1.0, 2.0, 13)
        coefs = np.linspace(-0.3, 0.4, 13)
    model = ordinal_logit.OrdinalLogitModel(
        coefficients=coefs,
        thresholds=_THRESHOLDS,
        standardizer_means=means,
        standardizer_stds=stds,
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
        temperature=0.5,
        thresholds=_THRESHOLDS,
        n_calibration=2,
        oof_coverage={},
        t_grid_min=0.05,
        t_grid_max=20.0,
        calibration_nll_at_t1=1.0,
        calibration_nll_at_t_star=0.9,
        cross_temperature=cross_temperature,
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
    if write_model_form:
        (version_dir / "model_form.json").write_text(
            json.dumps(
                train_model_form.model_form_artifact("m48_sep_wide"),
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )


def _expected_proba(x: np.ndarray, temperature: float):
    """Return the hand-computed temperature-scaled probabilities.

    Args:
        x: The raw feature vector.
        temperature: The scalar temperature to divide ``eta`` by.

    Returns:
        The 4-tuple of probabilities.

    Raises:
        Nothing.
    """
    if x.shape[0] == 14:
        means, stds, coefs = _MEANS_14, _STDS_14, _COEFS_14
    else:
        means = np.linspace(-1.0, 1.0, 13)
        stds = np.linspace(1.0, 2.0, 13)
        coefs = np.linspace(-0.3, 0.4, 13)
    xs = (x - means) / stds
    eta = float(np.dot(xs, coefs))
    return temperature_scaling.predict_proba_with_temperature(
        eta, _THRESHOLDS, temperature
    )


def _stub_pms(monkeypatch) -> None:
    """Replace the player_map_stats loader with an empty frame.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    import pandas as pd

    monkeypatch.setattr(
        evaluate,
        "load_player_map_stats_table",
        lambda output_dir, version: pd.DataFrame(),
    )


# without model_form.json the factory keeps the 13-feature path.
def test_factory_without_model_form_uses_13_feature_path(
    tmp_path, monkeypatch
):
    _stub_pms(monkeypatch)
    _write_model(tmp_path / "vtest", 13, write_model_form=False)
    calls = []

    def fake_build(
        team1_id, team2_id, map_name, date,
        matches_df, maps_df, pms_df, **kwargs,
    ):
        """Return the known 13-vector and count calls.

        Args:
            team1_id: Unused team1 id.
            team2_id: Unused team2 id.
            map_name: Unused map name.
            date: Unused date.
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            pms_df: Unused player-map-stats table.
            **kwargs: Unused keyword arguments.

        Returns:
            A copy of the known 13-vector.

        Raises:
            Nothing.
        """
        calls.append(1)
        return _X13.copy()

    def fail_region_vector(*args, **kwargs):
        """Fail loudly if the extended builder is called.

        Args:
            *args: Unused positional arguments.
            **kwargs: Unused keyword arguments.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("build_region_feature_vector must not run")

    monkeypatch.setattr(_shared, "build_feature_vector", fake_build)
    monkeypatch.setattr(
        _shared, "build_region_feature_vector", fail_region_vector
    )
    model_fn = evaluate.MODEL_REGISTRY["ordinal_logit_temperature"](
        tmp_path, "vtest"
    )
    result = model_fn(
        "a", "b", "Ascent", "2026-09-24T00:00:00", None, None
    )
    assert len(calls) == 1
    assert result == _expected_proba(_X13, 0.5)


# with model_form.json the factory serves the 14-feature vector at T=0.5.
def test_factory_model_form_path_hand_computed(tmp_path, monkeypatch):
    _stub_pms(monkeypatch)
    _write_model(tmp_path / "wtest", 14)
    monkeypatch.setattr(
        _shared,
        "build_region_feature_vector",
        lambda *args, **kwargs: _X14.copy(),
    )
    model_fn = evaluate.MODEL_REGISTRY["ordinal_logit_temperature"](
        tmp_path, "wtest"
    )
    result = model_fn(
        "a", "b", "Ascent", "2026-09-24T00:00:00", None, None
    )
    assert result == _expected_proba(_X14, 0.5)


# the cross temperature routes cross-region rows to T_c and never
# queries the mask when the artifact carries no cross temperature.
def test_factory_model_form_cross_temperature_routing(tmp_path, monkeypatch):
    _stub_pms(monkeypatch)
    _write_model(tmp_path / "xtest", 14, cross_temperature=2.0)
    monkeypatch.setattr(
        _shared,
        "build_region_feature_vector",
        lambda *args, **kwargs: _X14.copy(),
    )
    flag = {"value": True}
    mask_calls = []

    def fake_mask(rows_df, matches_df):
        """Return the configured cross-region mask.

        Args:
            rows_df: Unused one-row pair table.
            matches_df: Unused matches table.

        Returns:
            A one-element boolean array holding the configured value.

        Raises:
            Nothing.
        """
        mask_calls.append(rows_df)
        return np.asarray([flag["value"]], dtype=bool)

    monkeypatch.setattr(evaluate.elo, "cross_region_pair_mask", fake_mask)
    model_fn = evaluate.MODEL_REGISTRY["ordinal_logit_temperature"](
        tmp_path, "xtest"
    )
    assert model_fn(
        "a", "b", "Ascent", "2026-09-24T00:00:00", None, None
    ) == _expected_proba(_X14, 2.0)
    assert len(mask_calls) == 1
    flag["value"] = False
    assert model_fn(
        "a", "b", "Ascent", "2026-09-24T00:00:00", None, None
    ) == _expected_proba(_X14, 0.5)

    _write_model(tmp_path / "notemp", 14, cross_temperature=None)
    mask_calls.clear()
    model_fn2 = evaluate.MODEL_REGISTRY["ordinal_logit_temperature"](
        tmp_path, "notemp"
    )
    assert model_fn2(
        "a", "b", "Ascent", "2026-09-24T00:00:00", None, None
    ) == _expected_proba(_X14, 0.5)
    assert mask_calls == []


# a 13-feature base model with a 14-feature model_form.json raises.
def test_factory_model_form_feature_name_mismatch_raises(
    tmp_path, monkeypatch
):
    _stub_pms(monkeypatch)
    _write_model(tmp_path / "bad", 13, write_model_form=True)
    with pytest.raises(ValueError, match="feature_names"):
        evaluate.MODEL_REGISTRY["ordinal_logit_temperature"](
            tmp_path, "bad"
        )


# load_model_form_artifact returns None when missing and rejects
# malformed sidecars.
def test_load_model_form_artifact_validation(tmp_path):
    assert evaluate.load_model_form_artifact(tmp_path, "vtest") is None
    version_dir = tmp_path / "vtest"
    version_dir.mkdir()
    good = train_model_form.model_form_artifact("m48_sep_wide")
    path = version_dir / "model_form.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    assert evaluate.load_model_form_artifact(tmp_path, "vtest") == good
    path.write_text(
        json.dumps({**good, "artifact": "other"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="artifact"):
        evaluate.load_model_form_artifact(tmp_path, "vtest")
    path.write_text(json.dumps({**good, "schema": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        evaluate.load_model_form_artifact(tmp_path, "vtest")


# v1 carries no model_form.json sidecar.
def test_v1_has_no_model_form_artifact():
    assert not (_REPO_ROOT / "data" / "v1" / "model_form.json").exists()


# make_predictor rejects a non-empty bootstrap_models sequence when a
# model_form.json sidecar is present, and accepts the empty sequence.
def test_make_predictor_rejects_replicates_with_model_form(
    tmp_path, monkeypatch
):
    import pandas as pd

    from drivers import predict

    _write_model(tmp_path / "mtest", 14)
    _stub_pms(monkeypatch)
    empty = pd.DataFrame()
    monkeypatch.setattr(
        evaluate,
        "load_feature_matches_table",
        lambda output_dir, version: empty,
    )
    monkeypatch.setattr(
        evaluate, "load_maps_table", lambda output_dir, version: empty
    )
    monkeypatch.setattr(
        evaluate, "load_matches_table", lambda output_dir, version: empty
    )
    monkeypatch.setattr(
        evaluate,
        "load_identities_table",
        lambda output_dir, version: empty,
    )
    monkeypatch.setattr(
        predict.identity_keys,
        "build_page_key_lookup",
        lambda raw_matches_df, identities_df: {},
    )
    monkeypatch.setattr(
        predict,
        "_load_veto_models",
        lambda output_dir, version: (None, None),
    )
    tiny = ordinal_logit.OrdinalLogitModel(
        coefficients=np.zeros(14, dtype=float),
        thresholds=_THRESHOLDS,
        standardizer_means=_MEANS_14,
        standardizer_stds=_STDS_14,
        feature_names=_shared.region_feature_names(
            _shared.M48_FEATURE_SPECS["m48_sep_wide"]
        ),
        converged=True,
        n_iter=1,
        final_loss=1.0,
        n_train=10,
        l2_lambda=1.0,
    )
    with pytest.raises(ValueError, match="model_form"):
        predict.make_predictor(
            tmp_path, "mtest", bootstrap_models=[tiny]
        )
    factory = predict.make_predictor(
        tmp_path, "mtest", bootstrap_models=()
    )
    assert callable(factory)


# model_form_model_fn_from_dir returns a callable for a model-form dir.
def test_model_form_model_fn_from_dir_returns_callable(tmp_path):
    import pandas as pd

    model_dir = tmp_path / "world"
    _write_model(model_dir, 14)
    model_fn = evaluate.model_form_model_fn_from_dir(
        model_dir, pd.DataFrame()
    )
    assert callable(model_fn)


# model_form_model_fn_from_dir returns None without the sidecar.
def test_model_form_model_fn_from_dir_without_sidecar_is_none(tmp_path):
    import pandas as pd

    model_dir = tmp_path / "world"
    _write_model(model_dir, 13, write_model_form=False)
    assert (
        evaluate.model_form_model_fn_from_dir(model_dir, pd.DataFrame())
        is None
    )


# mismatched thresholds raise ValueError in the flat-dir helper.
def test_model_form_model_fn_from_dir_mismatched_thresholds_raises(
    tmp_path,
):
    import pandas as pd

    model_dir = tmp_path / "world"
    _write_model(model_dir, 14)
    temp_path = model_dir / "temperature_scaling_model.json"
    artifact = json.loads(temp_path.read_text(encoding="utf-8"))
    artifact["thresholds"] = [9.0, 9.5, 10.0]
    temp_path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(ValueError, match="calibrated against"):
        evaluate.model_form_model_fn_from_dir(
            model_dir, pd.DataFrame()
        )


def _run_stubbed_evaluate_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_name: str = "ordinal_logit_temperature",
) -> dict:
    """Run ``drivers.evaluate.main`` with table/harness stubs.

    Stubs the four table loaders, the named model factory, the three
    harness scoring functions, and the predictions-table writer so the
    only real work ``main`` does is build and write the report JSON
    under ``tmp_path/<version>``; then reads that report back.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.
        tmp_path: Temporary root holding the version subdirectory and
            the written ``eval_report_<model>.json``.
        model_name: The registered ``--model`` value to run.

    Returns:
        The parsed report dict written by ``main``.

    Raises:
        AssertionError: If ``main`` does not return exit code ``0``.
    """
    version = "mtest"
    sentinel = object()

    def _loader(output_dir, version_name):
        """Return a sentinel table for a stubbed loader.

        Args:
            output_dir: The stubbed output root (unused).
            version_name: The stubbed version name (unused).

        Returns:
            A shared ``object()`` sentinel.

        Raises:
            Nothing.
        """
        del output_dir, version_name
        return sentinel

    monkeypatch.setattr(evaluate, "load_feature_matches_table", _loader)
    monkeypatch.setattr(evaluate, "load_maps_table", _loader)
    monkeypatch.setattr(evaluate, "load_labels_table", _loader)
    monkeypatch.setattr(evaluate, "load_splits_table", _loader)
    monkeypatch.setitem(
        evaluate.MODEL_REGISTRY,
        model_name,
        lambda output_dir, version_name: None,
    )
    monkeypatch.setattr(
        evaluate.harness, "build_held_out_maps", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        evaluate.harness, "score_held_out_maps", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        evaluate.harness,
        "build_evaluation_report",
        lambda scored: {
            "n_eval": 1,
            "mean_rps": 0.5,
            "mean_log_loss": 1.0,
            "marginal_binary_accuracy": 0.5,
            "most_miscalibrated_category": "A",
        },
    )
    monkeypatch.setattr(
        evaluate, "write_predictions_table", lambda *args, **kwargs: None
    )
    rc = evaluate.main(
        [
            "--model",
            model_name,
            "--version",
            version,
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    report_path = (
        tmp_path / version / f"eval_report_{model_name}.json"
    )
    return json.loads(report_path.read_text(encoding="utf-8"))


# main stamps map_model_form on the temperature report when the sidecar
# exists.
def test_main_adds_map_model_form_key_when_sidecar_present(
    tmp_path, monkeypatch
):
    _write_model(tmp_path / "mtest", 14, write_model_form=True)
    report = _run_stubbed_evaluate_main(monkeypatch, tmp_path)
    assert report["map_model_form"] == "m48_sep_wide"


# main leaves map_model_form absent when there is no model_form sidecar.
def test_main_omits_map_model_form_key_without_sidecar(tmp_path, monkeypatch):
    _write_model(tmp_path / "mtest", 13, write_model_form=False)
    report = _run_stubbed_evaluate_main(monkeypatch, tmp_path)
    assert "map_model_form" not in report


# main does not stamp map_model_form on other models even with a sidecar.
def test_main_omits_map_model_form_key_for_four_way_baseline(
    tmp_path, monkeypatch
):
    _write_model(tmp_path / "mtest", 14, write_model_form=True)
    report = _run_stubbed_evaluate_main(
        monkeypatch, tmp_path, model_name="four_way_baseline"
    )
    assert "map_model_form" not in report
