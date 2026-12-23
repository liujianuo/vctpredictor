"""Tests for ``drivers/check_model_promotion.py`` (P31 follow-up, D1/D2/D5).

Pure ``compute_paired`` / ``decide`` tests on hand-built per-map frames,
synthetic-file tests for ``check_convergence`` and the ``main`` exit
codes, and slow real-v1 smoke tests for the full scoring path.
"""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from drivers.check_model_promotion import (
    LOG_LOSS_FLOOR,
    RPS_FLOOR,
    Z,
    check_convergence,
    compute_paired,
    decide,
    main,
    required_candidate_filenames,
    score_model_dir,
)
from tests._shared import _real_v1_available

REPO_ROOT = Path(__file__).resolve().parents[1]

CONVERGED_NAMES = (
    "ordinal_logit_model.json",
    "conditional_logit_ban_model.json",
    "conditional_logit_pick_model.json",
)
ALL_NAMES = (
    *CONVERGED_NAMES,
    "temperature_scaling_model.json",
    "ordinal_bootstrap_replicates.json",
)


def _write_model_files(tmp_path, converged, subdir="."):
    """Write the five candidate model files into ``tmp_path/<subdir>``.

    Args:
        tmp_path: The pytest temporary directory.
        converged: The boolean ``converged`` value to put in each of the
            three fitted models.
        subdir: The subdirectory of ``tmp_path`` to write into (default
            ``"."``, i.e. ``tmp_path`` itself).

    Returns:
        None.

    Raises:
        OSError: If a file cannot be written.
    """
    model_dir = tmp_path / subdir
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in CONVERGED_NAMES:
        (model_dir / name).write_text(
            json.dumps({"converged": converged}), encoding="utf-8"
        )
    (model_dir / "temperature_scaling_model.json").write_text(
        "{}", encoding="utf-8"
    )
    (model_dir / "ordinal_bootstrap_replicates.json").write_text(
        "{}", encoding="utf-8"
    )


def _frame(rows):
    """Build a per-map score frame from (match_id, map_index, log_loss, rps).

    Args:
        rows: An iterable of ``(match_id, map_index, log_loss, rps)``
            tuples.

    Returns:
        A ``pandas.DataFrame`` with the identifying columns plus the two
        metric columns.

    Raises:
        Nothing.
    """
    return pd.DataFrame(
        [
            {"match_id": m, "map_index": i, "log_loss": ll, "rps": r}
            for m, i, ll, r in rows
        ]
    )


def test_compute_paired_noise_below_threshold():
    # A small, noisy mean difference below max(floor, 2*SE) passes.
    baseline = _frame([("m1", 0, 0.5, 0.2), ("m1", 1, 0.5, 0.2)])
    candidate = _frame([("m1", 0, 0.51, 0.21), ("m1", 1, 0.49, 0.19)])
    paired = compute_paired(baseline, candidate)
    assert paired["log_loss"]["mean_diff"] == pytest.approx(0.0)
    assert paired["rps"]["mean_diff"] == pytest.approx(0.0)
    assert decide(paired) == (True, [])


def test_compute_paired_regression_fails_with_floor():
    # A uniform regression collapses the SE to 0, so the floor applies
    # and the candidate fails.
    baseline = _frame([("m1", 0, 0.5, 0.2), ("m1", 1, 0.5, 0.2)])
    candidate = _frame([("m1", 0, 0.55, 0.25), ("m1", 1, 0.55, 0.25)])
    paired = compute_paired(baseline, candidate)
    assert paired["log_loss"]["se"] == 0.0
    assert paired["log_loss"]["threshold"] == LOG_LOSS_FLOOR
    assert paired["log_loss"]["mean_diff"] == pytest.approx(0.05)
    passed, reasons = decide(paired)
    assert passed is False
    assert any("log_loss" in reason for reason in reasons)


def test_compute_paired_rps_regression_fails():
    # An RPS-only regression fails on the rps metric.
    baseline = _frame([("m1", 0, 0.5, 0.2), ("m1", 1, 0.5, 0.2)])
    candidate = _frame([("m1", 0, 0.5, 0.21), ("m1", 1, 0.5, 0.21)])
    paired = compute_paired(baseline, candidate)
    passed, reasons = decide(paired)
    assert passed is False
    assert any("rps" in reason for reason in reasons)


def test_compute_paired_n_1_gives_zero_se():
    # A single map has no paired SE, so the threshold is the floor.
    baseline = _frame([("m1", 0, 0.5, 0.2)])
    candidate = _frame([("m1", 0, 0.51, 0.2)])
    paired = compute_paired(baseline, candidate)
    assert paired["log_loss"]["se"] == 0.0
    assert paired["log_loss"]["threshold"] == LOG_LOSS_FLOOR
    assert paired["rps"]["threshold"] == RPS_FLOOR


def test_compute_paired_mismatched_keys_raise():
    # Different (match_id, map_index) key sets are rejected, never joined
    # by row order.
    baseline = _frame([("m1", 0, 0.5, 0.2)])
    candidate = _frame([("m2", 0, 0.5, 0.2)])
    with pytest.raises(ValueError, match="key sets"):
        compute_paired(baseline, candidate)


def test_decide_none_baseline_passes():
    # No baseline -> the comparison is skipped and passes.
    assert decide(None) == (True, [])


def test_check_convergence_flags_unconverged_models(tmp_path):
    # Each of the three fitted models with converged=false is flagged.
    _write_model_files(tmp_path, converged=False)
    reasons = check_convergence(tmp_path)
    assert len(reasons) == 3
    assert all("converged=false" in reason for reason in reasons)


def test_check_convergence_flags_missing_artifacts(tmp_path):
    # Missing temperature/replicates files are each flagged.
    for name in CONVERGED_NAMES:
        (tmp_path / name).write_text(
            json.dumps({"converged": True}), encoding="utf-8"
        )
    reasons = check_convergence(tmp_path)
    assert len(reasons) == 2
    assert any("temperature_scaling_model.json" in r for r in reasons)
    assert any("ordinal_bootstrap_replicates.json" in r for r in reasons)


def test_main_missing_candidate_file_returns_2(tmp_path):
    # A missing required candidate file is a usage-style error (exit 2).
    model_dir = tmp_path / "v1"
    model_dir.mkdir()
    (model_dir / "ordinal_logit_model.json").write_text(
        json.dumps({"converged": True}), encoding="utf-8"
    )
    argv = [
        "--version",
        "v1",
        "--output-dir",
        str(tmp_path),
        "--baseline-dir",
        str(tmp_path),
    ]
    assert main(argv) == 2


def test_main_non_convergence_returns_4(tmp_path):
    # Non-convergence rejects before scoring, exit 4, no real tables.
    _write_model_files(tmp_path, converged=False, subdir="v1")
    argv = [
        "--version",
        "v1",
        "--output-dir",
        str(tmp_path),
        "--baseline-dir",
        str(tmp_path),
    ]
    assert main(argv) == 4
    report = json.loads(
        (tmp_path / "v1" / "promotion_report.json").read_text(encoding="utf-8")
    )
    assert report["passed"] is False
    assert report["candidate"] is None
    assert report["baseline"] is None
    assert report["paired"] is None
    assert report["forced"] is False
    assert report["rule"] == {
        "z": Z,
        "floors": {"log_loss": LOG_LOSS_FLOOR, "rps": RPS_FLOOR},
    }


def test_main_force_with_convergence_failure_returns_4(tmp_path):
    # --force never overrides a convergence failure.
    _write_model_files(tmp_path, converged=False, subdir="v1")
    argv = [
        "--version",
        "v1",
        "--output-dir",
        str(tmp_path),
        "--baseline-dir",
        str(tmp_path),
        "--force",
    ]
    assert main(argv) == 4


@pytest.mark.slow
def test_real_v1_identical_baseline_and_candidate_passes(tmp_path):
    # The committed v1 ordinal model as both baseline and candidate must
    # pass with identical metrics (the full scoring path on real tables).
    if not _real_v1_available():
        pytest.skip(
            "materialised v1 dataset not present (run materialize.py first)"
        )

    scratch_v1 = tmp_path / "v1"
    shutil.copytree(REPO_ROOT / "data" / "v1", scratch_v1)
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    shutil.copy(
        scratch_v1 / "ordinal_logit_model.json",
        baseline_dir / "ordinal_logit_model.json",
    )
    argv = [
        "--version",
        "v1",
        "--output-dir",
        str(tmp_path),
        "--baseline-dir",
        str(baseline_dir),
    ]
    assert main(argv) == 0
    report = json.loads(
        (scratch_v1 / "promotion_report.json").read_text(encoding="utf-8")
    )
    assert report["passed"] is True
    assert report["forced"] is False
    assert report["baseline"]["log_loss"] == pytest.approx(
        report["candidate"]["log_loss"]
    )
    assert report["baseline"]["rps"] == pytest.approx(
        report["candidate"]["rps"]
    )
    assert report["paired"]["log_loss"]["mean_diff"] == pytest.approx(0.0)
    assert report["paired"]["rps"]["mean_diff"] == pytest.approx(0.0)


@pytest.mark.slow
def test_real_v1_force_overrides_metric_failure(tmp_path):
    # A deliberately regressed candidate (flipped coefficients) fails the
    # metric gate, but --force overrides it and exits 0 with forced true.
    if not _real_v1_available():
        pytest.skip(
            "materialised v1 dataset not present (run materialize.py first)"
        )

    scratch_v1 = tmp_path / "v1"
    shutil.copytree(REPO_ROOT / "data" / "v1", scratch_v1)
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    shutil.copy(
        scratch_v1 / "ordinal_logit_model.json",
        baseline_dir / "ordinal_logit_model.json",
    )
    cand_path = scratch_v1 / "ordinal_logit_model.json"
    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    # A confidently-wrong model: every coefficient forced to a large
    # positive value. This deterministically regresses both metrics.
    cand["coefficients"] = [5.0] * len(cand["coefficients"])
    cand_path.write_text(json.dumps(cand), encoding="utf-8")

    argv = [
        "--version",
        "v1",
        "--output-dir",
        str(tmp_path),
        "--baseline-dir",
        str(baseline_dir),
        "--force",
    ]
    assert main(argv) == 0
    report = json.loads(
        (scratch_v1 / "promotion_report.json").read_text(encoding="utf-8")
    )
    assert report["forced"] is True
    assert report["passed"] is True
    assert report["reasons"]


# --------------------------------------------------------------------------
# model-form promotion gate (P37)
# --------------------------------------------------------------------------


def _write_model_form_files(tmp_path, converged, subdir=".", sidecar=True):
    """Write a synthetic model-form directory for gate tests.

    Args:
        tmp_path: The pytest temporary directory.
        converged: The boolean ``converged`` value in each fitted model.
        subdir: Subdirectory of ``tmp_path`` to write into.
        sidecar: Whether to write ``model_form.json``.

    Returns:
        The model directory path.

    Raises:
        OSError: If a file cannot be written.
    """
    from drivers import train_model_form

    model_dir = tmp_path / subdir
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "ordinal_logit_model.json").write_text(
        json.dumps({"converged": converged, "n_train": 10}),
        encoding="utf-8",
    )
    for name in CONVERGED_NAMES[1:]:
        (model_dir / name).write_text(
            json.dumps({"converged": converged}), encoding="utf-8"
        )
    (model_dir / "temperature_scaling_model.json").write_text(
        "{}", encoding="utf-8"
    )
    if sidecar:
        (model_dir / "model_form.json").write_text(
            json.dumps(
                train_model_form.model_form_artifact("m48_sep_wide")
            ),
            encoding="utf-8",
        )
    return model_dir


def test_required_candidate_filenames_model_form_mode(tmp_path):
    # Model-form directories require the sidecar instead of replicates.
    raw = tmp_path / "raw"
    raw.mkdir()
    assert "ordinal_bootstrap_replicates.json" in (
        required_candidate_filenames(raw)
    )
    form_dir = _write_model_form_files(tmp_path, True, subdir="world")
    names = required_candidate_filenames(form_dir)
    assert "model_form.json" in names
    assert "ordinal_bootstrap_replicates.json" not in names


def test_check_convergence_model_form_skips_replicates(tmp_path):
    # A model-form directory without replicates has no missing-file reason.
    form_dir = _write_model_form_files(tmp_path, True, subdir="world")
    assert check_convergence(form_dir) == []


def test_main_model_form_without_replicates_is_not_exit_2(tmp_path):
    # A non-converged model-form candidate (no replicates) exits 4, not 2,
    # and the report carries model_form.
    _write_model_form_files(tmp_path, False, subdir="world")
    argv = [
        "--version",
        "world",
        "--output-dir",
        str(tmp_path),
        "--baseline-dir",
        str(tmp_path / "baseline"),
    ]
    assert main(argv) == 4
    report = json.loads(
        (tmp_path / "world" / "promotion_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["model_form"] == "m48_sep_wide"


def test_main_missing_sidecar_treated_as_raw_needs_replicates(tmp_path):
    # Without model_form.json the directory is a raw candidate and needs
    # ordinal_bootstrap_replicates.json, so the missing replicates file
    # returns exit 2.
    model_dir = _write_model_form_files(
        tmp_path, True, subdir="world", sidecar=False
    )
    assert not (model_dir / "ordinal_bootstrap_replicates.json").exists()
    argv = [
        "--version",
        "world",
        "--output-dir",
        str(tmp_path),
        "--baseline-dir",
        str(tmp_path / "baseline"),
    ]
    assert main(argv) == 2


def test_main_model_form_scores_both_dirs_through_helper(
    tmp_path, monkeypatch
):
    # Both candidate and baseline model-form directories go through
    # evaluate.model_form_model_fn_from_dir; the report records the form.
    from drivers import evaluate
    from evaluation import harness

    candidate_dir = _write_model_form_files(
        tmp_path, True, subdir="world"
    )
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    for name in ("ordinal_logit_model.json",):
        (baseline_dir / name).write_text(
            json.dumps({"converged": True, "n_train": 9}),
            encoding="utf-8",
        )
    (baseline_dir / "model_form.json").write_text(
        (candidate_dir / "model_form.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    called = []

    def fake_from_dir(model_dir, player_map_stats_df):
        """Record the model directory and return a dummy model fn.

        Args:
            model_dir: The flat directory passed by the gate.
            player_map_stats_df: Unused player-map-stats table.

        Returns:
            A callable dummy model function.

        Raises:
            Nothing.
        """
        called.append(Path(model_dir))
        return lambda *args, **kwargs: (0.25, 0.25, 0.25, 0.25)

    def fake_held_out(*args, **kwargs):
        """Return a dummy held-out map table.

        Args:
            *args: Unused positional arguments.
            **kwargs: Unused keyword arguments.

        Returns:
            An empty :class:`pandas.DataFrame`.

        Raises:
            Nothing.
        """
        return pd.DataFrame()

    def fake_score(model_fn, held_out, matches_df, maps_df):
        """Return a fixed per-map score frame.

        Args:
            model_fn: Unused model function.
            held_out: Unused held-out frame.
            matches_df: Unused matches table.
            maps_df: Unused maps table.

        Returns:
            A one-row score :class:`pandas.DataFrame`.

        Raises:
            Nothing.
        """
        return _frame([("m1", 0, 0.5, 0.2)])

    monkeypatch.setattr(
        evaluate, "model_form_model_fn_from_dir", fake_from_dir
    )
    monkeypatch.setattr(harness, "build_held_out_maps", fake_held_out)
    monkeypatch.setattr(harness, "score_held_out_maps", fake_score)
    empty = pd.DataFrame()
    for name in (
        "load_feature_matches_table",
        "load_maps_table",
        "load_labels_table",
        "load_splits_table",
        "load_player_map_stats_table",
    ):
        monkeypatch.setattr(evaluate, name, lambda *a, **k: empty)
    argv = [
        "--version",
        "world",
        "--output-dir",
        str(tmp_path),
        "--baseline-dir",
        str(baseline_dir),
    ]
    assert main(argv) == 0
    assert Path(candidate_dir) in called
    assert baseline_dir in called
    report = json.loads(
        (tmp_path / "world" / "promotion_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["model_form"] == "m48_sep_wide"
    assert report["passed"] is True


def test_score_model_dir_raw_dispatch(tmp_path, monkeypatch):
    # A directory without the sidecar uses score_ordinal.
    from drivers import check_model_promotion

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "ordinal_logit_model.json").write_text(
        json.dumps({"converged": True, "n_train": 1}), encoding="utf-8"
    )
    sentinel = {
        "log_loss": 0.5,
        "rps": 0.2,
        "n_test_maps": 1,
        "frame": _frame([("m1", 0, 0.5, 0.2)]),
    }
    calls = []

    def fake_score_ordinal(model_dict, tables):
        """Record the raw dispatch and return the sentinel score.

        Args:
            model_dict: Parsed ordinal model dict.
            tables: Unused tables tuple.

        Returns:
            The configured sentinel score dict.

        Raises:
            Nothing.
        """
        calls.append(model_dict)
        return sentinel

    monkeypatch.setattr(
        check_model_promotion, "score_ordinal", fake_score_ordinal
    )
    assert score_model_dir(raw, None) == sentinel
    assert len(calls) == 1


# D8: the gate scores candidate and baseline with the same mapping and
# reports cold_start_priors.
def test_main_passes_same_priors_to_candidate_and_baseline(
    tmp_path, monkeypatch
):
    from drivers import check_model_promotion, evaluate
    from evaluation import harness

    candidate_dir = _write_model_form_files(
        tmp_path, True, subdir="world"
    )
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    (baseline_dir / "ordinal_logit_model.json").write_text(
        json.dumps({"converged": True, "n_train": 9}),
        encoding="utf-8",
    )
    (baseline_dir / "model_form.json").write_text(
        (candidate_dir / "model_form.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    seen = []

    def fake_from_dir(
        model_dir, player_map_stats_df, *, initial_ratings=None
    ):
        """Record the directory and mapping and return a stub fn.

        Args:
            model_dir: The flat model directory.
            player_map_stats_df: Unused table.
            initial_ratings: Forwarded cold-start prior mapping.

        Returns:
            A dummy model function.

        Raises:
            Nothing.
        """
        seen.append((Path(model_dir), initial_ratings))
        return lambda *args, **kwargs: (0.25, 0.25, 0.25, 0.25)

    monkeypatch.setattr(
        evaluate, "model_form_model_fn_from_dir", fake_from_dir
    )
    monkeypatch.setattr(
        harness, "build_held_out_maps", lambda *a, **k: pd.DataFrame()
    )
    monkeypatch.setattr(
        harness,
        "score_held_out_maps",
        lambda *a, **k: _frame([("m1", 0, 0.5, 0.2)]),
    )
    empty = pd.DataFrame()
    for name in (
        "load_feature_matches_table", "load_maps_table",
        "load_labels_table", "load_splits_table",
        "load_player_map_stats_table",
    ):
        monkeypatch.setattr(evaluate, name, lambda *a, **k: empty)
    priors = {"k1": 1700.0}
    monkeypatch.setattr(
        check_model_promotion.cold_start_priors,
        "in_corpus_initial_ratings_soft",
        lambda *a, **k: priors,
    )
    argv = [
        "--version", "world", "--output-dir", str(tmp_path),
        "--baseline-dir", str(baseline_dir),
    ]
    assert main(argv) == 0
    dirs = {path for path, _mapping in seen}
    assert dirs == {candidate_dir, baseline_dir}
    assert all(mapping == priors for _path, mapping in seen)
    report = json.loads(
        (tmp_path / "world" / "promotion_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["cold_start_priors"] == {
        "applied": True, "n_keys": 1,
    }


# D8: a missing tier-2 dir with D2 keys logs a WARNING and leaves the
# gate decision unchanged (flat scoring, report applied=False).
def test_main_missing_tier2_dir_with_d2_keys_warns_and_flat(
    tmp_path, monkeypatch, caplog
):
    from drivers import evaluate
    from evaluation import harness
    from tests.test_cold_start_priors import _synthetic_tables

    matches_df, maps_df, pms_df, _compact = _synthetic_tables()
    candidate_dir = _write_model_form_files(
        tmp_path, True, subdir="world"
    )
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    (baseline_dir / "ordinal_logit_model.json").write_text(
        json.dumps({"converged": True, "n_train": 9}),
        encoding="utf-8",
    )
    (baseline_dir / "model_form.json").write_text(
        (candidate_dir / "model_form.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    seen = []

    def fake_from_dir(model_dir, player_map_stats_df, **kwargs):
        """Record whether priors were forwarded and return a stub fn.

        Args:
            model_dir: The flat model directory.
            player_map_stats_df: Unused table.
            **kwargs: Extra keyword arguments (should be empty).

        Returns:
            A dummy model function.

        Raises:
            Nothing.
        """
        seen.append(kwargs)
        return lambda *args, **kwargs: (0.25, 0.25, 0.25, 0.25)

    monkeypatch.setattr(
        evaluate, "model_form_model_fn_from_dir", fake_from_dir
    )
    monkeypatch.setattr(
        harness, "build_held_out_maps", lambda *a, **k: pd.DataFrame()
    )
    monkeypatch.setattr(
        harness,
        "score_held_out_maps",
        lambda *a, **k: _frame([("m1", 0, 0.5, 0.2)]),
    )
    empty = pd.DataFrame()
    monkeypatch.setattr(
        evaluate, "load_feature_matches_table", lambda *a, **k: matches_df
    )
    monkeypatch.setattr(
        evaluate, "load_maps_table", lambda *a, **k: maps_df
    )
    monkeypatch.setattr(
        evaluate, "load_labels_table", lambda *a, **k: empty
    )
    monkeypatch.setattr(
        evaluate, "load_splits_table", lambda *a, **k: empty
    )
    monkeypatch.setattr(
        evaluate, "load_player_map_stats_table",
        lambda *a, **k: pms_df,
    )
    argv = [
        "--version", "world", "--output-dir", str(tmp_path),
        "--baseline-dir", str(baseline_dir),
        "--tier2-dir", str(tmp_path / "missing_tier2"),
    ]
    with caplog.at_level("WARNING"):
        assert main(argv) == 0
    assert all(kwargs == {} for kwargs in seen)
    assert "check_model_promotion: cold-start priors unavailable" in (
        caplog.text
    )
    report = json.loads(
        (tmp_path / "world" / "promotion_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["passed"] is True
    assert report["cold_start_priors"] == {
        "applied": False, "n_keys": 0,
    }
