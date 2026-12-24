"""Fast (and one slow) tests for drivers/train_model_form.py (task 117).

Covers form-name resolution, the deterministic ``model_form.json``
description, the ``fit_window`` argument wiring for the adopted form and
a penalised/cross-temperature arm, the three-artifact CLI output, and a
slow real-world2026 check that the trainer's rows equal the rows the
M49/M50b harness evaluated.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivers import train_model_form
from evaluation import region_splits
from models import _shared, ordinal_logit

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _world2026_available() -> bool:
    """Report whether the real world2026 tables exist on disk.

    Args:
        Nothing.

    Returns:
        ``True`` when ``data/world2026/matches.parquet`` exists under
        the repo root, else ``False``.

    Raises:
        Nothing.
    """
    return (_REPO_ROOT / "data" / "world2026" /
            "matches.parquet").exists()


def _tiny_model(n_features: int) -> ordinal_logit.OrdinalLogitModel:
    """Build a tiny valid ordinal model with ``n_features`` columns.

    Args:
        n_features: The number of feature columns.

    Returns:
        An :class:`models.ordinal_logit.OrdinalLogitModel` with zero
        coefficients, thresholds ``(-1, 0, 1)`` and unit standardizers.

    Raises:
        Nothing.
    """
    names = _shared.region_feature_names(
        _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    )
    return ordinal_logit.OrdinalLogitModel(
        coefficients=np.zeros(n_features, dtype=float),
        thresholds=np.asarray([-1.0, 0.0, 1.0]),
        standardizer_means=np.zeros(n_features, dtype=float),
        standardizer_stds=np.ones(n_features, dtype=float),
        feature_names=names[:n_features],
        converged=True,
        n_iter=3,
        final_loss=1.0,
        n_train=10,
        l2_lambda=1.0,
    )


# "adopted" resolves to ADOPTED_MODEL_FORM; a known key returns itself;
# an unknown name raises ValueError.
def test_resolve_model_form_adopted_and_errors():
    assert (
        train_model_form.resolve_model_form("adopted")
        == _shared.ADOPTED_MODEL_FORM
    )
    assert train_model_form.resolve_model_form("m48c_xtemp") == "m48c_xtemp"
    with pytest.raises(ValueError, match="unknown model form"):
        train_model_form.resolve_model_form("nope")


# model_form_artifact("m48_sep_wide") matches the D2 dict exactly.
def test_model_form_artifact_m48_sep_wide():
    artifact = train_model_form.model_form_artifact("m48_sep_wide")
    region = _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    assert artifact == {
        "artifact": "model_form",
        "schema": 1,
        "model_form": _shared.model_form_to_dict("m48_sep_wide"),
        "region_spec": {
            "fold_prior_sd": 0.0,
            "tau_all": 160.0,
            "tau_season": 120.0,
            "include_cross_elo": False,
        },
        "feature_names": list(_shared.region_feature_names(region)),
    }
    assert len(artifact["feature_names"]) == 14
    assert artifact["feature_names"][-1] == "region_strength_diff"


# fit_model_form forwards the expected feature names, penalty vector,
# cross flags and fold table to fit_window for the adopted form and a
# penalised cross-temperature arm.
def test_fit_model_form_uses_fit_window_args(monkeypatch):
    from evaluation import harness

    rows = pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m2"],
            "map_index": [0, 1, 0],
            "date": ["2026-01-01", "2026-01-01", "2026-01-02"],
            "team1_id": ["a", "a", "c"],
            "team2_id": ["b", "b", "d"],
            "map_name": ["Ascent", "Bind", "Ascent"],
            "outcome_ordinal": [0, 3, 1],
        }
    )
    matches_df = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "date": ["2026-01-01", "2026-01-02"],
            "team1_id": ["a", "c"],
            "team2_id": ["b", "d"],
        }
    )
    splits_df = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "split": ["train", "train", "test"],
        }
    )
    recorded: dict[str, object] = {}

    def fake_held_out(matches_df, maps_df, labels_df, splits_df, split="test"):
        """Return the three synthetic trainer rows.

        Args:
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            labels_df: Unused labels table.
            splits_df: Unused splits table.
            split: Unused split name.

        Returns:
            The synthetic three-row frame.

        Raises:
            Nothing.
        """
        return rows

    def fake_matrix(rows_df, matches_df, maps_df, pms_df, spec):
        """Return a known (3, 14) design matrix.

        Args:
            rows_df: The synthetic row table.
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            pms_df: Unused player-map-stats table.
            spec: The requested region spec.

        Returns:
            A ``(3, 14)`` array of zeros with column 13 set to 1.

        Raises:
            Nothing.
        """
        out = np.zeros((len(rows_df), 14), dtype=float)
        out[:, 13] = 1.0
        return out

    def fake_fit_window(
        X, y, ids, mask, train_matches_df, l2_lambda, **kwargs
    ):
        """Record the call arguments and return a stub WindowFit.

        Args:
            X: The design matrix.
            y: The outcome ordinals.
            ids: The row match ids.
            mask: The train mask.
            train_matches_df: The fold match table.
            l2_lambda: The L2 strength.
            **kwargs: The remaining keyword arguments.

        Returns:
            A stub :class:`evaluation.region_splits.WindowFit`.

        Raises:
            Nothing.
        """
        recorded["X"] = X
        recorded["y"] = y
        recorded["ids"] = ids
        recorded["mask"] = mask
        recorded["train_matches_df"] = train_matches_df
        recorded["l2_lambda"] = l2_lambda
        recorded.update(kwargs)
        return region_splits.WindowFit(
            model=_tiny_model(len(kwargs.get("feature_names", ())) or 14),
            temperature=0.5,
            calibration_nll_at_t1=10.0,
            calibration_nll_at_t_star=9.0,
            oof_coverage={},
        )

    monkeypatch.setattr(harness, "build_held_out_maps", fake_held_out)
    monkeypatch.setattr(
        _shared, "build_region_feature_matrix", fake_matrix
    )
    monkeypatch.setattr(
        region_splits, "fit_window", fake_fit_window
    )

    empty_df = pd.DataFrame()
    train_model_form.fit_model_form(
        "m48_sep_wide",
        matches_df,
        empty_df,
        labels_df=empty_df,
        splits_df=splits_df,
        player_map_stats_df=None,
    )
    assert len(recorded["feature_names"]) == 14
    assert recorded["penalty_weights"] is None
    assert recorded["row_is_cross"] is None
    assert recorded["cross_temperature_prior_sd"] is None
    assert recorded["l2_lambda"] == 1.0
    assert np.all(recorded["mask"])
    fold_table = recorded["train_matches_df"]
    assert list(fold_table.columns) == ["match_id", "date"]
    assert sorted(fold_table["match_id"]) == ["m1", "m2"]

    train_model_form.fit_model_form(
        "m48c_rsw_xtemp",
        matches_df,
        empty_df,
        labels_df=empty_df,
        splits_df=splits_df,
        player_map_stats_df=None,
    )
    penalty = recorded["penalty_weights"]
    index = recorded["feature_names"].index("region_strength_diff")
    assert penalty[index] == pytest.approx(0.1)
    for i, weight in enumerate(penalty):
        if i != index:
            assert weight == pytest.approx(1.0)
    assert recorded["row_is_cross"].dtype == bool
    assert recorded["cross_temperature_prior_sd"] == 0.5


# main() writes the three artifacts with the expected keys and shapes.
def test_main_writes_three_artifacts(tmp_path, monkeypatch):
    stub_fit = region_splits.WindowFit(
        model=_tiny_model(14),
        temperature=0.5,
        calibration_nll_at_t1=10.0,
        calibration_nll_at_t_star=9.0,
        oof_coverage={"covered_matches": 2},
        cross_temperature=None,
        n_calibration=2,
        t_grid_min=0.05,
        t_grid_max=20.0,
    )

    def fake_load(*args, **kwargs):
        """Return an empty placeholder table for any loader call.

        Args:
            *args: Unused loader arguments.
            **kwargs: Unused loader keyword arguments.

        Returns:
            An empty ``pandas.DataFrame``.

        Raises:
            Nothing.
        """
        return pd.DataFrame()

    monkeypatch.setattr(
        train_model_form.evaluate,
        "load_feature_matches_table",
        fake_load,
    )
    monkeypatch.setattr(
        train_model_form.evaluate, "load_maps_table", fake_load
    )
    monkeypatch.setattr(
        train_model_form.evaluate, "load_labels_table", fake_load
    )
    monkeypatch.setattr(
        train_model_form.evaluate, "load_splits_table", fake_load
    )
    monkeypatch.setattr(
        train_model_form.evaluate,
        "load_player_map_stats_table",
        fake_load,
    )
    monkeypatch.setattr(
        train_model_form,
        "fit_model_form",
        lambda *args, **kwargs: stub_fit,
    )

    out = tmp_path / "out"
    rc = train_model_form.main(
        [
            "--version",
            "world2026",
            "--output-dir",
            str(out),
            "--model-form",
            "m48_sep_wide",
        ]
    )
    assert rc == 0
    version_dir = out / "world2026"
    ordinal_text = (version_dir / "ordinal_logit_model.json").read_text(
        encoding="utf-8"
    )
    temp_path = version_dir / "temperature_scaling_model.json"
    form_path = version_dir / "model_form.json"
    assert temp_path.exists()
    assert form_path.exists()
    ordinal_artifact = json.loads(ordinal_text)
    assert len(ordinal_artifact["feature_names"]) == 14
    temp_artifact = json.loads(
        temp_path.read_text(encoding="utf-8")
    )
    assert "cross_temperature" not in temp_artifact
    assert json.loads(
        form_path.read_text(encoding="utf-8")
    ) == train_model_form.model_form_artifact("m48_sep_wide")

    # Re-run with a cross temperature present: the key is written.
    stub_xtemp = region_splits.WindowFit(
        model=_tiny_model(14),
        temperature=0.5,
        calibration_nll_at_t1=10.0,
        calibration_nll_at_t_star=9.0,
        oof_coverage={"covered_matches": 2},
        cross_temperature=0.8,
        n_calibration=2,
        t_grid_min=0.05,
        t_grid_max=20.0,
    )
    monkeypatch.setattr(
        train_model_form,
        "fit_model_form",
        lambda *args, **kwargs: stub_xtemp,
    )
    out2 = tmp_path / "out2"
    rc = train_model_form.main(
        [
            "--version",
            "world2026",
            "--output-dir",
            str(out2),
            "--model-form",
            "m48c_xtemp",
        ]
    )
    assert rc == 0
    temp_artifact2 = json.loads(
        (out2 / "world2026" / "temperature_scaling_model.json").read_text(
            encoding="utf-8"
        )
    )
    assert temp_artifact2["cross_temperature"] == pytest.approx(0.8)


@pytest.mark.slow
@pytest.mark.skipif(
    not _world2026_available(),
    reason="world2026 data not present",
)
# the trainer's train rows equal the rows the M49/M50b harness evaluated
# before 2026-09-24 (1182 played maps).
def test_trainer_rows_match_m49_rows_world2026():
    from drivers import evaluate
    from drivers import evaluate_region_splits as region_driver
    from evaluation import harness
    from utils import asof, splits

    matches_df = evaluate.load_feature_matches_table(
        _REPO_ROOT / "data", "world2026"
    )
    maps_df = evaluate.load_maps_table(_REPO_ROOT / "data", "world2026")
    labels_df = evaluate.load_labels_table(_REPO_ROOT / "data", "world2026")
    veto_df = evaluate.load_veto_actions_table(
        _REPO_ROOT / "data", "world2026"
    )
    day = "2026-09-24"
    splits_df = splits.split_matches_before(matches_df, day)
    trainer_rows = harness.build_held_out_maps(
        matches_df, maps_df, labels_df, splits_df, split="train"
    )
    feature_rows, _series, _exclusions = region_driver.build_feature_rows(
        matches_df, maps_df, labels_df, veto_df
    )
    cutoff = asof.parse_query_date(day)
    parsed_dates = asof.parse_date_column(feature_rows["date"])
    m49_rows = feature_rows[
        feature_rows["is_played"]
        & (feature_rows["outcome_ordinal"] >= 0)
        & (parsed_dates < cutoff)
    ]
    trainer_keys = set(
        zip(
            trainer_rows["match_id"].astype(str),
            trainer_rows["map_index"].astype(int),
        )
    )
    m49_keys = set(
        zip(
            m49_rows["match_id"].astype(str),
            m49_rows["map_index"].astype(int),
        )
    )
    assert trainer_keys == m49_keys
    assert len(trainer_keys) == 1182


def _model_form_league_tables():
    """Build the synthetic league tables plus labels and splits.

    Uses the existing four-match synthetic league from
    ``tests/test_build_feature_matrix.py`` and adds a deterministic
    label table (one outcome ordinal per map) and an all-train splits
    table.

    Args:
        Nothing.

    Returns:
        A ``(matches_df, maps_df, labels_df, splits_df, pms_df)`` tuple.

    Raises:
        Nothing.
    """
    from tests.test_build_feature_matrix import _synthetic_league

    _rows, matches_df, maps_df, pms_df = _synthetic_league()
    labels_df = pd.DataFrame(
        {
            "match_id": maps_df["match_id"].tolist(),
            "map_index": maps_df["map_index"].tolist(),
            "outcome_ordinal": [3, 0, 1, 2][: len(maps_df)],
        }
    )
    splits_df = pd.DataFrame(
        {
            "match_id": matches_df["match_id"].tolist(),
            "split": ["train"] * len(matches_df),
        }
    )
    return matches_df, maps_df, labels_df, splits_df, pms_df


# fit_model_form gives identical output through the design builder.
def test_fit_model_form_identical_via_design_builder(monkeypatch):
    matches_df, maps_df, labels_df, splits_df, pms_df = (
        _model_form_league_tables()
    )
    calls = []

    def fake_fit_window(
        X, y, ids, mask, train_matches_df, l2_lambda, **kwargs
    ):
        """Record arguments and return a stub WindowFit encoding them.

        Args:
            X: Design matrix.
            y: Outcome ordinals.
            ids: Row match ids.
            mask: Train mask.
            train_matches_df: Train match table.
            l2_lambda: L2 strength.
            **kwargs: Remaining kwargs.

        Returns:
            A stub WindowFit.

        Raises:
            Nothing.
        """
        calls.append((X.copy(), y.copy(), list(ids), l2_lambda, kwargs))
        return region_splits.WindowFit(
            model=_tiny_model(X.shape[1]),
            temperature=0.75,
            calibration_nll_at_t1=10.0,
            calibration_nll_at_t_star=9.0,
            oof_coverage={},
        )

    from evaluation import region_splits as rs

    monkeypatch.setattr(rs, "fit_window", fake_fit_window)
    fit_model_form_result = train_model_form.fit_model_form(
        "m48_sep_wide",
        matches_df,
        maps_df,
        labels_df,
        splits_df,
        pms_df,
    )
    first = calls[-1]
    design = train_model_form.build_model_form_design(
        "m48_sep_wide",
        matches_df,
        maps_df,
        labels_df,
        splits_df,
        pms_df,
    )
    second = rs.fit_window(
        design.X,
        design.y,
        design.rows["match_id"].to_numpy(),
        np.ones(len(design.rows), dtype=bool),
        design.train_matches_df,
        design.l2_lambda,
        feature_names=design.feature_names,
        penalty_weights=design.penalty_weights,
        row_is_cross=design.row_is_cross,
        cross_temperature_prior_sd=design.cross_temperature_prior_sd,
    )
    assert ordinal_logit.to_dict(
        fit_model_form_result.model
    ) == ordinal_logit.to_dict(second.model)
    assert fit_model_form_result.temperature == second.temperature
    assert calls[-1][3] == first[3]
    assert np.array_equal(calls[-1][0], first[0])
    assert np.array_equal(calls[-1][1], first[1])


# indexing the prebuilt matrix equals rebuilding over the resampled rows.
def test_indexing_design_matrix_equals_rebuilding():
    from evaluation import bootstrap_intervals

    matches_df, maps_df, labels_df, splits_df, pms_df = (
        _model_form_league_tables()
    )
    design = train_model_form.build_model_form_design(
        "m48_sep_wide",
        matches_df,
        maps_df,
        labels_df,
        splits_df,
        pms_df,
    )
    idx = bootstrap_intervals.block_bootstrap_row_indices(
        design.rows["match_id"].to_numpy(),
        np.random.default_rng(2026),
    )
    resampled = design.rows.iloc[idx].reset_index(drop=True)
    region = _shared.M48_FEATURE_SPECS[
        _shared.MODEL_FORM_SPECS["m48_sep_wide"].feature_set
    ]
    rebuilt = _shared.build_region_feature_matrix(
        resampled, matches_df, maps_df, pms_df, region
    )
    assert np.array_equal(design.X[idx], rebuilt)
    assert np.array_equal(design.y[idx], resampled["outcome_ordinal"])


# fit_model_form_replicates is deterministic per seed and returns K models
# of the right width.
def test_fit_model_form_replicates_deterministic_and_width(monkeypatch):
    matches_df, maps_df, labels_df, splits_df, pms_df = (
        _model_form_league_tables()
    )
    design = train_model_form.build_model_form_design(
        "m48_sep_wide",
        matches_df,
        maps_df,
        labels_df,
        splits_df,
        pms_df,
    )
    seen = []

    def fake_fit(X, y, **kwargs):
        """Record inputs and return a fixed-width stub model.

        Args:
            X: Resampled design matrix.
            y: Resampled labels.
            **kwargs: Fit keyword arguments.

        Returns:
            A stub model of width ``X.shape[1]``.

        Raises:
            Nothing.
        """
        seen.append((X.copy(), y.copy(), kwargs))
        return _tiny_model(X.shape[1])

    from models import ordinal_logit as ol

    monkeypatch.setattr(ol, "fit", fake_fit)
    first = train_model_form.fit_model_form_replicates(
        design, 2, np.random.default_rng(2026)
    )
    first_seen = len(seen)
    second = train_model_form.fit_model_form_replicates(
        design, 2, np.random.default_rng(2026)
    )
    assert len(first) == len(second) == 2
    for model in first:
        assert len(model.coefficients) == 14
        assert model.feature_names == design.feature_names
    assert first_seen == 2
    for i in range(2):
        assert np.array_equal(seen[i][0], seen[2 + i][0])
        assert np.array_equal(seen[i][1], seen[2 + i][1])
        assert seen[i][2]["l2_lambda"] == design.l2_lambda
        assert seen[i][2]["feature_names"] == design.feature_names
        assert seen[i][2]["penalty_weights"] is design.penalty_weights
    with pytest.raises(ValueError, match="positive"):
        train_model_form.fit_model_form_replicates(
            design, 0, np.random.default_rng(2026)
        )


# D8: build_model_form_design(initial_ratings=None) equals today and
# forwards a non-empty mapping.
def test_build_model_form_design_initial_ratings_threading(monkeypatch):
    from evaluation import harness

    rows = pd.DataFrame(
        {
            "match_id": ["m1"], "map_index": [0],
            "date": ["2026-01-01"], "team1_id": ["a"],
            "team2_id": ["b"], "map_name": ["Ascent"],
            "outcome_ordinal": [0],
        }
    )
    matches_df = pd.DataFrame(
        {
            "match_id": ["m1"], "date": ["2026-01-01"],
            "team1_id": ["a"], "team2_id": ["b"],
        }
    )
    splits_df = pd.DataFrame(
        {"match_id": ["m1"], "split": ["train"]}
    )
    seen = []

    def fake_held_out(*args, **kwargs):
        """Return the one-row training table.

        Args:
            *args: Unused positional arguments.
            **kwargs: Unused keyword arguments.

        Returns:
            The one-row frame.

        Raises:
            Nothing.
        """
        return rows

    def fake_matrix(
        rows_df, matches_df, maps_df, pms_df, spec, **kwargs
    ):
        """Record the forwarded initial_ratings and return a matrix.

        Args:
            rows_df: The row table.
            matches_df: Unused matches table.
            maps_df: Unused maps table.
            pms_df: Unused player-map-stats table.
            spec: The requested region spec.
            **kwargs: Builder keyword arguments.

        Returns:
            A one-row zero matrix.

        Raises:
            Nothing.
        """
        seen.append(kwargs.get("initial_ratings"))
        return np.zeros((len(rows_df), 14), dtype=float)

    monkeypatch.setattr(harness, "build_held_out_maps", fake_held_out)
    monkeypatch.setattr(
        _shared, "build_region_feature_matrix", fake_matrix
    )
    base = train_model_form.build_model_form_design(
        "m48_sep_wide", matches_df, pd.DataFrame(), pd.DataFrame(),
        splits_df, pd.DataFrame(),
    )
    with_none = train_model_form.build_model_form_design(
        "m48_sep_wide", matches_df, pd.DataFrame(), pd.DataFrame(),
        splits_df, pd.DataFrame(), initial_ratings=None,
    )
    with_empty = train_model_form.build_model_form_design(
        "m48_sep_wide", matches_df, pd.DataFrame(), pd.DataFrame(),
        splits_df, pd.DataFrame(), initial_ratings={},
    )
    with_mapping = train_model_form.build_model_form_design(
        "m48_sep_wide", matches_df, pd.DataFrame(), pd.DataFrame(),
        splits_df, pd.DataFrame(), initial_ratings={"a": 1700.0},
    )
    assert np.array_equal(base.X, with_none.X)
    assert np.array_equal(base.X, with_empty.X)
    assert np.array_equal(base.X, with_mapping.X)
    assert seen[:3] == [None, None, None]
    assert seen[3] == {"a": 1700.0}


# D8: a missing tier-2 dir with D2 keys logs WARNING and trains flat,
# exit 0.
def test_main_missing_tier2_dir_with_d2_keys_warns_and_flat(
    tmp_path, monkeypatch, caplog
):
    from evaluation import region_splits
    from tests.test_cold_start_priors import _synthetic_tables

    matches_df, maps_df, pms_df, _compact = _synthetic_tables()
    recorded = {}

    def fake_fit(*args, **kwargs):
        """Record initial_ratings and return a stub WindowFit.

        Args:
            *args: Unused positional arguments.
            **kwargs: Forwarded keyword arguments.

        Returns:
            A stub :class:`WindowFit`.

        Raises:
            Nothing.
        """
        recorded["initial_ratings"] = kwargs.get("initial_ratings")
        return region_splits.WindowFit(
            model=_tiny_model(14),
            temperature=0.5,
            calibration_nll_at_t1=10.0,
            calibration_nll_at_t_star=9.0,
            oof_coverage={"covered_matches": 2},
            cross_temperature=None,
            n_calibration=2,
            t_grid_min=0.05,
            t_grid_max=20.0,
        )

    empty = pd.DataFrame()
    monkeypatch.setattr(
        train_model_form.evaluate, "load_feature_matches_table",
        lambda *a, **k: matches_df,
    )
    monkeypatch.setattr(
        train_model_form.evaluate, "load_maps_table",
        lambda *a, **k: maps_df,
    )
    monkeypatch.setattr(
        train_model_form.evaluate, "load_labels_table",
        lambda *a, **k: empty,
    )
    monkeypatch.setattr(
        train_model_form.evaluate, "load_splits_table",
        lambda *a, **k: empty,
    )
    monkeypatch.setattr(
        train_model_form.evaluate, "load_player_map_stats_table",
        lambda *a, **k: pms_df,
    )
    monkeypatch.setattr(train_model_form, "fit_model_form", fake_fit)
    out = tmp_path / "out"
    with caplog.at_level("WARNING"):
        rc = train_model_form.main(
            [
                "--version", "world", "--output-dir", str(out),
                "--tier2-dir", str(tmp_path / "missing_tier2"),
            ]
        )
    assert rc == 0
    assert recorded["initial_ratings"] is None
    assert "train_model_form: cold-start priors unavailable" in (
        caplog.text
    )
    assert "using the flat default" in caplog.text


# D8: --no-cold-start-prior equals the default on a corpus with no D2
# keys (both flat, identical artifacts).
def test_main_no_cold_start_prior_equals_default_no_d2_keys(
    tmp_path, monkeypatch
):
    from evaluation import region_splits

    recorded = []

    def fake_fit(*args, **kwargs):
        """Record initial_ratings and return a stub WindowFit.

        Args:
            *args: Unused positional arguments.
            **kwargs: Forwarded keyword arguments.

        Returns:
            A stub :class:`WindowFit`.

        Raises:
            Nothing.
        """
        recorded.append(kwargs.get("initial_ratings"))
        return region_splits.WindowFit(
            model=_tiny_model(14),
            temperature=0.5,
            calibration_nll_at_t1=10.0,
            calibration_nll_at_t_star=9.0,
            oof_coverage={"covered_matches": 2},
            cross_temperature=None,
            n_calibration=2,
            t_grid_min=0.05,
            t_grid_max=20.0,
        )

    def fake_load(*args, **kwargs):
        """Return an empty placeholder table.

        Args:
            *args: Unused positional arguments.
            **kwargs: Unused keyword arguments.

        Returns:
            An empty frame.

        Raises:
            Nothing.
        """
        return pd.DataFrame()

    for name in (
        "load_feature_matches_table", "load_maps_table",
        "load_labels_table", "load_splits_table",
        "load_player_map_stats_table",
    ):
        monkeypatch.setattr(
            train_model_form.evaluate, name, fake_load
        )
    monkeypatch.setattr(train_model_form, "fit_model_form", fake_fit)
    out_default = tmp_path / "default"
    out_flat = tmp_path / "flat"
    assert train_model_form.main(
        ["--version", "world", "--output-dir", str(out_default)]
    ) == 0
    assert train_model_form.main(
        [
            "--version", "world", "--output-dir", str(out_flat),
            "--no-cold-start-prior",
        ]
    ) == 0
    assert recorded[0] in (None, {})
    assert recorded[1] is None
    for name in (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        "model_form.json",
    ):
        assert (
            out_default / "world" / name
        ).read_text(encoding="utf-8") == (
            out_flat / "world" / name
        ).read_text(encoding="utf-8")


# --map-scope parses SCOPE:LAMBDA into a MapScopePolicy; malformed
# values are argparse errors.
def test_parse_map_scope_accepts_and_rejects():
    from features.map_win_rate import MapScopePolicy

    args = train_model_form.parse_args(
        ["--version", "world", "--map-scope", "era:0"]
    )
    assert args.map_scope == MapScopePolicy("era", 0.0)
    assert args.artifact_dir is None
    for bad in ("era:x", "foo:0", "era:2", "era", "era:0:1"):
        with pytest.raises(SystemExit):
            train_model_form.parse_args(
                ["--version", "world", "--map-scope", bad]
            )


# With a policy model_form_artifact adds only the map_scope_policy key.
def test_model_form_artifact_with_policy_adds_only_key():
    from features.map_win_rate import MapScopePolicy

    base = train_model_form.model_form_artifact("m48_sep_wide")
    with_policy = train_model_form.model_form_artifact(
        "m48_sep_wide",
        map_scope_policy=MapScopePolicy("era", 0.0),
    )
    assert with_policy == {
        **base,
        "map_scope_policy": {"scope": "era", "discount": 0.0},
    }
    assert set(with_policy) - set(base) == {"map_scope_policy"}


# --artifact-dir writes the three artifacts there and never into
# <output>/<version>; --map-scope reaches fit_model_form and the
# sidecar.
def test_main_artifact_dir_and_map_scope(tmp_path, monkeypatch):
    capture = {}

    def fake_fit(*args, **kwargs):
        """Capture map_scope_policy and return a stub WindowFit.

        Args:
            *args: Unused positional arguments.
            **kwargs: Forwarded keyword arguments.

        Returns:
            A stub :class:`WindowFit`.

        Raises:
            Nothing.
        """
        capture.update(kwargs)
        return region_splits.WindowFit(
            model=_tiny_model(14),
            temperature=0.5,
            calibration_nll_at_t1=10.0,
            calibration_nll_at_t_star=9.0,
            oof_coverage={"covered_matches": 2},
            cross_temperature=None,
            n_calibration=2,
            t_grid_min=0.05,
            t_grid_max=20.0,
        )

    def fake_load(*args, **kwargs):
        """Return an empty placeholder table for any loader call.

        Args:
            *args: Unused loader arguments.
            **kwargs: Unused loader keyword arguments.

        Returns:
            An empty ``pandas.DataFrame``.

        Raises:
            Nothing.
        """
        return pd.DataFrame()

    for name in (
        "load_feature_matches_table",
        "load_maps_table",
        "load_labels_table",
        "load_splits_table",
        "load_player_map_stats_table",
    ):
        monkeypatch.setattr(
            train_model_form.evaluate, name, fake_load
        )
    monkeypatch.setattr(train_model_form, "fit_model_form", fake_fit)
    out = tmp_path / "out"
    art = tmp_path / "artifacts" / "flat"
    rc = train_model_form.main(
        [
            "--version",
            "world",
            "--output-dir",
            str(out),
            "--artifact-dir",
            str(art),
            "--map-scope",
            "era:0",
        ]
    )
    assert rc == 0
    for name in (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        "model_form.json",
    ):
        assert (art / name).exists()
        assert not (out / "world" / name).exists()
    artifact = json.loads(
        (art / "model_form.json").read_text(encoding="utf-8")
    )
    assert artifact["map_scope_policy"] == {
        "scope": "era",
        "discount": 0.0,
    }
    assert capture["map_scope_policy"].scope == "era"
    assert capture["map_scope_policy"].discount == 0.0


# A synthetic design built with a policy differs from the no-policy
# design only in column 0.
def test_model_form_design_policy_changes_only_column_zero(monkeypatch):
    from features.map_win_rate import MapScopePolicy
    from tests.test_map_scope_serving import _league

    rows_df, matches_df, maps_df, pms_df = _league()
    design_rows = rows_df.copy()
    design_rows["outcome_ordinal"] = 0
    splits_df = pd.DataFrame(
        {
            "match_id": design_rows["match_id"].tolist(),
            "split": ["train"] * len(design_rows),
        }
    )
    monkeypatch.setattr(
        train_model_form.harness,
        "build_held_out_maps",
        lambda *args, **kwargs: design_rows,
    )
    base = train_model_form.build_model_form_design(
        "m48_sep_wide",
        matches_df,
        maps_df,
        pd.DataFrame(),
        splits_df,
        pms_df,
    )
    scoped = train_model_form.build_model_form_design(
        "m48_sep_wide",
        matches_df,
        maps_df,
        pd.DataFrame(),
        splits_df,
        pms_df,
        map_scope_policy=MapScopePolicy("era", 0.0),
    )
    assert base.X.shape == scoped.X.shape
    assert np.array_equal(base.X[:, 1:], scoped.X[:, 1:])
    assert not np.array_equal(base.X[:, 0], scoped.X[:, 0])
