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
