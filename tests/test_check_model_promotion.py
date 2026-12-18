"""Tests for ``drivers/check_model_promotion.py`` (P31, D4).

Pure ``decide`` tests plus synthetic-file tests for ``check_convergence``
and the ``main`` exit codes. One slow real-v1 smoke test (guarded by the
shared availability helper) exercises the full scoring path against the
committed tables/models.
"""

import json
import shutil
from pathlib import Path

import pytest

from drivers.check_model_promotion import (
    LOG_LOSS_TOLERANCE,
    RPS_TOLERANCE,
    check_convergence,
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


def test_decide_passes_within_tolerance():
    # A small log-loss/RPS regression within tolerance passes.
    baseline = {"log_loss": 0.5, "rps": 0.2, "n_test_maps": 10}
    candidate = {"log_loss": 0.51, "rps": 0.204, "n_test_maps": 10}
    passed, reasons = decide(baseline, candidate)
    assert passed is True
    assert reasons == []


def test_decide_fails_on_log_loss_regression():
    # A log-loss regression > 0.02 fails.
    baseline = {"log_loss": 0.5, "rps": 0.2}
    candidate = {"log_loss": 0.5 + LOG_LOSS_TOLERANCE + 0.01, "rps": 0.2}
    passed, reasons = decide(baseline, candidate)
    assert passed is False
    assert any("log_loss" in reason for reason in reasons)


def test_decide_fails_on_rps_regression():
    # An RPS regression > 0.005 fails.
    baseline = {"log_loss": 0.5, "rps": 0.2}
    candidate = {"log_loss": 0.5, "rps": 0.2 + RPS_TOLERANCE + 0.001}
    passed, reasons = decide(baseline, candidate)
    assert passed is False
    assert any("rps" in reason for reason in reasons)


def test_decide_passes_with_none_baseline():
    # First-ever retrain (no baseline) always passes the comparison.
    assert decide(None, {"log_loss": 0.5, "rps": 0.2}) == (True, [])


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
    assert report["baseline"]["log_loss"] == pytest.approx(
        report["candidate"]["log_loss"]
    )
    assert report["baseline"]["rps"] == pytest.approx(
        report["candidate"]["rps"]
    )
