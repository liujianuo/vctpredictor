"""Fast synthetic tests for ``drivers/check_live_switch.py`` (P38)."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from drivers import check_live_switch as gate


def _common_keys():
    """Build a small common-key frame for smoke tests.

    Returns:
        A DataFrame with two matches and four map rows.

    Raises:
        Nothing.
    """
    return pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m2", "m2"],
            "map_index": [0, 1, 0, 1],
            "outcome_ordinal": [0, 1, 2, 3],
        }
    )


def _loss_frame(loss):
    """Build a synthetic merged eval frame with a constant loss.

    Args:
        loss: The per-row loss value to assign.

    Returns:
        A four-row DataFrame with match ids, map indices, outcomes and
        a ``loss`` column equal to ``loss``.

    Raises:
        Nothing.
    """
    return pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m2", "m2"],
            "map_index": [0, 1, 0, 1],
            "outcome_ordinal": [0, 1, 2, 3],
            "loss": [loss] * 4,
        }
    )


def _patch_smoke(monkeypatch, *, candidate_loss):
    """Patch the gate's seams for an end-to-end synthetic main run.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        candidate_loss: The constant per-row loss for the candidate
            scope (baseline uses 1.0).

    Returns:
        The common-key frame returned by the patched helper.

    Raises:
        Nothing.
    """
    common_keys = _common_keys()
    base_frame = _loss_frame(1.0)
    cand_frame = _loss_frame(candidate_loss)

    def fake_build_scope(output_dir, version, *, baseline):
        """Return a minimal scope with a prebuilt arm frame.

        Args:
            output_dir: The output root passed by main.
            version: The dataset version name.
            baseline: Whether this is the baseline scope.

        Returns:
            A scope dict with the minimal keys main reads.

        Raises:
            Nothing.
        """
        frame = base_frame if baseline else cand_frame
        matches = pd.DataFrame(
            {"match_id": ["m1", "m2"], "date": ["2026-05-01",
                                               "2026-05-02"]}
        )
        return {
            "matches_df": matches,
            "feature_rows": pd.DataFrame(),
            "series_rows": pd.DataFrame(),
            "_frame": frame,
        }

    def fake_common_start(match_tables, eval_start, refit_days):
        """Return a fixed common start date.

        Args:
            match_tables: Mapping of scope to matches table.
            eval_start: The grid start string.
            refit_days: The window length in days.

        Returns:
            The fixed date string ``"2026-04-27"``.

        Raises:
            Nothing.
        """
        return "2026-04-27"

    def fake_build_windows(matches, eval_start, refit_days):
        """Return one synthetic window starting at the common date.

        Args:
            matches: The matches table (ignored).
            eval_start: The grid start string (ignored).
            refit_days: The window length in days (ignored).

        Returns:
            A one-window list with a pandas Timestamp start.

        Raises:
            Nothing.
        """
        return [
            SimpleNamespace(start=pd.Timestamp("2026-04-27"))
        ]

    def fake_common_eval_keys(feature_rows_by_scope, common_start):
        """Return the fixed common-key frame.

        Args:
            feature_rows_by_scope: Mapping of scope to feature rows.
            common_start: The common start date string.

        Returns:
            The fixed common-key DataFrame.

        Raises:
            Nothing.
        """
        return common_keys

    def fake_common_series_ids(scope_data, keys):
        """Return two fixed common series match ids.

        Args:
            scope_data: Mapping of scope to scope dict.
            keys: The common-key frame.

        Returns:
            The list ``["m1", "m2"]``.

        Raises:
            Nothing.
        """
        return ["m1", "m2"]

    def fake_run_arms(scope, windows, with_series):
        """Return one temperature arm carrying the scope's frame.

        Args:
            scope: The scope dict built by the fake builder.
            windows: The evaluation windows.
            with_series: Whether series scoring was requested.

        Returns:
            A dict with one ``temperature`` arm result.

        Raises:
            Nothing.
        """
        return {
            "temperature": {
                "merged": scope["_frame"],
                "series": pd.DataFrame(),
                "series_eval_rows": pd.DataFrame(),
            }
        }

    def fake_restrict(merged, keys, label, arm):
        """Return the merged frame unchanged.

        Args:
            merged: The merged eval frame.
            keys: The common-key frame.
            label: The scope label.
            arm: The arm name.

        Returns:
            ``merged`` unchanged.

        Raises:
            Nothing.
        """
        return merged

    def fake_filter_series(preds, rows, ids):
        """Return empty series frames.

        Args:
            preds: Series predictions.
            rows: Series rows.
            ids: Common series ids.

        Returns:
            A pair of empty DataFrames.

        Raises:
            Nothing.
        """
        return pd.DataFrame(), pd.DataFrame()

    def fake_score_arm(merged, arm):
        """Return a placeholder map-metrics dict.

        Args:
            merged: The merged eval frame.
            arm: The arm name.

        Returns:
            A dict with an ``all`` metrics block.

        Raises:
            Nothing.
        """
        return {"all": {"map_log_loss": float(merged["loss"].mean())}}

    def fake_score_series(preds, rows):
        """Return a placeholder series-metrics dict.

        Args:
            preds: Series predictions.
            rows: Series rows.

        Returns:
            A dict with an ``all`` metrics block.

        Raises:
            Nothing.
        """
        return {"all": {"series_log_loss": 1.0}}

    def fake_losses(merged, arm):
        """Build per-row loss arrays from the frame's loss column.

        Args:
            merged: The merged eval frame.
            arm: The arm name.

        Returns:
            A dict with the three bootstrap metric loss arrays.

        Raises:
            Nothing.
        """
        base = merged["loss"].to_numpy(dtype=float)
        return {
            "map_log_loss": base,
            "map_rps": base / 2.0,
            "map_binary_log_loss": base / 3.0,
        }

    monkeypatch.setattr(gate, "build_scope", fake_build_scope)
    monkeypatch.setattr(gate, "common_start_date", fake_common_start)
    monkeypatch.setattr(
        gate.region_splits, "build_windows", fake_build_windows
    )
    monkeypatch.setattr(gate, "common_eval_keys", fake_common_eval_keys)
    monkeypatch.setattr(
        gate, "_common_series_ids", fake_common_series_ids
    )
    monkeypatch.setattr(gate, "run_arms", fake_run_arms)
    monkeypatch.setattr(gate, "_restrict_to_common", fake_restrict)
    monkeypatch.setattr(gate, "_filter_series_common", fake_filter_series)
    monkeypatch.setattr(gate, "_score_arm", fake_score_arm)
    monkeypatch.setattr(gate, "_score_series", fake_score_series)
    monkeypatch.setattr(gate, "_arm_row_losses", fake_losses)
    monkeypatch.setattr(gate, "_git_head", lambda: "abc123")
    return common_keys


def test_decide_truth_table():
    # Point > tolerance blocks; CI low > 0 blocks; boundaries pass.
    cases = [
        (-0.035, -0.060, 0.005, "PASS"),
        (0.005, -0.010, 0.005, "PASS"),
        (0.006, -0.010, 0.005, "BLOCK"),
        (0.004, 0.001, 0.005, "BLOCK"),
        (0.004, 0.0, 0.005, "PASS"),
        (0.0, 0.0, 0.005, "PASS"),
        (0.010, -0.020, 0.005, "BLOCK"),
    ]
    for point, ci_low, tolerance, expected in cases:
        status, reason = gate.decide(point, ci_low, tolerance)
        assert status == expected
        assert reason


def test_parse_args_defaults_and_guards(tmp_path):
    # Defaults match the plan; guarded report paths are usage errors.
    args = gate.parse_args([])
    assert args.output_dir == "data"
    assert args.baseline == "v1"
    assert args.candidate == "world"
    assert args.bootstrap_draws == 2000
    assert args.seed == 120
    assert args.tolerance == 0.005
    assert args.report_path == "data/world/live_switch_gate.json"

    bad_cases = [
        [
            "--output-dir", str(tmp_path),
            "--report-path", str(tmp_path / "v1" / "r.json"),
        ],
        [
            "--output-dir", str(tmp_path),
            "--report-path", str(tmp_path / "x_model.json"),
        ],
    ]
    for bad in bad_cases:
        with pytest.raises(SystemExit) as excinfo:
            gate.parse_args(bad)
        assert excinfo.value.code == 2


def test_main_pass_writes_report(tmp_path, monkeypatch):
    # A candidate with lower loss passes and writes the JSON report.
    _patch_smoke(monkeypatch, candidate_loss=0.9)
    out = tmp_path / "data"
    report_path = tmp_path / "report.json"
    rc = gate.main(
        [
            "--output-dir", str(out),
            "--report-path", str(report_path),
            "--bootstrap-draws", "50",
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["baseline"] == "v1"
    assert report["candidate"] == "world"
    assert report["common_start"] == "2026-04-27"
    assert report["n_maps"] == 4
    assert report["n_matches"] == 2
    assert report["n_series"] == 2
    assert report["decision"] == "PASS"
    assert "BLOCK if map_log_loss point delta" in report["decision_rule"]
    assert report["bootstrap"]["n_draws"] == 50
    assert report["bootstrap"]["n_rows"] == 4
    assert report["bootstrap"]["n_clusters"] == 2
    assert (
        report["bootstrap"]["map_log_loss"]["point"]
        == pytest.approx(-0.1)
    )
    assert report["git_head"] == "abc123"
    assert report["elapsed_seconds"] >= 0.0
    assert set(report["metrics"]) == {"v1", "world"}
    assert "map" in report["metrics"]["world"]
    assert "series" in report["metrics"]["v1"]


def test_main_block_exits_4_and_writes_report(tmp_path, monkeypatch):
    # A candidate with materially worse map log loss blocks with exit 4.
    _patch_smoke(monkeypatch, candidate_loss=1.1)
    report_path = tmp_path / "report.json"
    rc = gate.main(
        [
            "--output-dir", str(tmp_path / "data"),
            "--report-path", str(report_path),
            "--bootstrap-draws", "50",
            "--tolerance", "0.005",
        ]
    )
    assert rc == 4
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["decision"] == "BLOCK"
    assert report["decision"] == report["decision_detail"]["status"]
    assert report["bootstrap"]["map_log_loss"]["point"] == pytest.approx(
        0.1
    )


def test_build_scope_baseline_override(tmp_path, monkeypatch):
    # baseline=True replaces config and X with the 13-feature recipe;
    # the candidate scope is returned unchanged.
    matches = pd.DataFrame(
        {"match_id": ["m1"], "date": ["2026-05-01"]}
    )
    maps = pd.DataFrame()
    pms = pd.DataFrame()
    features = pd.DataFrame({"date": ["2026-05-01"]})
    base_scope = {
        "matches_df": matches,
        "maps_df": maps,
        "pms_df": pms,
        "feature_rows": features,
        "series_rows": pd.DataFrame(),
        "team_regions": {},
        "config": "adopted",
        "X": np.zeros((1, 14)),
    }
    calls = []

    def fake_load_scope(output_dir, version):
        """Return the synthetic scope dict.

        Args:
            output_dir: The output root.
            version: The dataset version name.

        Returns:
            The synthetic scope dict.

        Raises:
            Nothing.
        """
        return dict(base_scope)

    class _Config:
        """A minimal stand-in for a ModelConfig."""

        def feature_fn(self, rows):
            """Return a fixed design matrix.

            Args:
                rows: The feature rows.

            Returns:
                A ``(1, 13)`` array.

            Raises:
                Nothing.
            """
            return np.ones((1, 13))

    def fake_make_sd_config(sd, l2, matches_df, maps_df, pms_df):
        """Record the recipe arguments and return a stub config.

        Args:
            sd: The region-offset prior SD.
            l2: The L2 lambda.
            matches_df: The matches table.
            maps_df: The maps table.
            pms_df: The player-map-stats table.

        Returns:
            A ``_Config`` instance.

        Raises:
            Nothing.
        """
        calls.append((sd, l2))
        return _Config()

    monkeypatch.setattr(gate, "load_scope", fake_load_scope)
    monkeypatch.setattr(
        gate.region_driver, "make_sd_config", fake_make_sd_config
    )
    candidate = gate.build_scope(
        tmp_path, "world", baseline=False
    )
    assert candidate["config"] == "adopted"
    assert candidate["X"].shape == (1, 14)
    assert calls == []
    baseline = gate.build_scope(tmp_path, "v1", baseline=True)
    assert isinstance(baseline["config"], _Config)
    assert baseline["X"].shape == (1, 13)
    assert calls == [(50.0, 1.0)]
